"""Exclusive GPU/CPU KV tiers for vLLM 0.34: each cached block lives in one tier, not both.

Built on vLLM's SimpleCPUOffloadConnector in lazy mode, which already demotes on eviction: it copies a cached GPU
block to the CPU tier only when the block nears the eviction end of the GPU free queue (stock OffloadingConnector
instead stores every block to CPU when it is computed, so hot blocks sit in both tiers). Lazy mode still keeps a CPU
copy after the block is used on the GPU again. This subclass removes that copy:

  promote   when a CPU->GPU load completes, the CPU copies of the loaded blocks are dropped from the CPU prefix cache
            (their CPU blocks become free); the blocks now live on the GPU and are demoted again if evicted there.
  GPU hit   when a request hits blocks on the GPU that also have a CPU copy (stored shortly before eviction, then
            used again), the CPU copies are dropped.

A CPU block still pinned by another request's pending load is left alone. The CPU tier evicts LRU.

Diagnostics (counts only; behavior unchanged), on the same log line: CPU blocks holding a hash (the CPU tier's real
content; "CPU free" also counts evictable cached blocks), lazy stores issued and completed in the interval (blocks;
the difference is held out of the GPU free queue while in flight), and GPU evictions of hashed blocks in the interval,
of which without a CPU copy (blocks lost from both tiers, recomputed if asked again).

It also widens lazy mode's safety margin and keeps each step's allocations inside what is actually safe. vLLM
allocates from the head of the GPU free queue; a popped block that is hashed and has no CPU copy is lost (with
exclusive tiers there is no other copy; it is recomputed later, not corrupted). Lazy mode's walk (end of each step)
stores the hashed blocks among the first `target` free blocks, but a block being stored is taken out of the free
queue until its copy completes, so until then the head is the unstored blocks behind the walk's window: the safe
room is the run of free blocks at the head that are unhashed or already on the CPU, not `target`. A step allocates
its prefill (at most cdiv(max_num_batched_tokens, block size) blocks) plus, all at once, the blocks of every CPU-hit
admission (about 970 for a 15.5K-token window; kv_exclusive_sliding adds its relocations). So a load is admitted
only if its blocks fit in that safe run (measured at the step's first load lookup) minus one step's prefill minus the
loads already admitted in the step; otherwise get_num_new_matched_tokens returns None and vLLM asks again next step,
from the head of the waiting queue (lazy stores complete and refill the safe run meanwhile). A request deferred
KV_EXCLUSIVE_MAX_DEFER steps in a row (default 8) is admitted anyway as the step's first load, so none starves.
The margin defaults to max(vLLM's, one max-length request). Deferred and forced admissions are counted in the log.

Two switches (kv_connector_extra_config; both off by default):
  soft_exclusive  promote / GPU hit keep the CPU copy, moved to the CPU eviction head, instead of dropping it; the
                  lazy walk does not store a block again that still has its CPU copy (vLLM's walk skips those) and
                  moves that copy to the CPU's most-recent end instead. Duplicates are evicted first, so the CPU tier
                  still favors blocks that exist only there, without a GPU->CPU copy per revisit.
  sync_loads      CPU-hit loads are synchronous: get_num_new_matched_tokens returns load_kv_async=False, the worker
                  copies the blocks before the forward on the CPU tier's load stream and the compute stream waits
                  for them; no finished_recving. The loads' pins and holds are released (and the exclusive promote
                  applied) when the step's output arrives, from the load events the worker lists in its metadata.
                  Saves the 2-3 scheduler steps an async load costs (about a second each on an L4), at the price of
                  the copy time on that step (about 70 ms for a 15.5K-token window on an L4).

The class keeps the name SimpleCPUOffloadConnector because the engine looks the connector up by name to pass the
workers' CPU block count to the scheduler (vllm/v1/engine/core.py). Load it with
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_connector_module_path":"kv_exclusive",
                         "kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":<bytes>,
                         "lazy_offload":true,"exclusive":true}}'
with common/vllm_ext on PYTHONPATH (serve.sh does this) and without --kv-offloading-size, which would overwrite the
connector name. extra_config: exclusive (default true; false = plain lazy mode with the wider margin),
lazy_target_blocks (override the margin). Counters are logged every KV_EXCLUSIVE_LOG_S seconds (default 30;
"kv_exclusive: ...").
"""
import os
import time
from dataclasses import dataclass, field

import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import simple_cpu_offload_connector as _base
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata
from vllm.v1.outputs import KVConnectorOutput
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

logger = init_logger("vllm.ext." + __name__)   # under vllm.*: only that tree has a handler


@dataclass
class ExWorkerMeta(KVConnectorWorkerMetadata):
    """sync_loads: the CPU tier's worker meta plus the load events the worker ran before a forward."""
    base: KVConnectorWorkerMetadata | None
    sync_load_events: list[int] = field(default_factory=list)

    def aggregate(self, other):
        base = self.base if other.base is None else other.base if self.base is None else \
            self.base.aggregate(other.base)
        return ExWorkerMeta(base, sorted(set(self.sync_load_events) | set(other.sync_load_events)))


class ExclusiveScheduler(SimpleCPUOffloadScheduler):
    """SimpleCPUOffloadScheduler (lazy mode) that drops CPU copies of blocks in use on the GPU."""

    def _ex_init(self, exclusive: bool, target_blocks: int | None, soft: bool = False, sync: bool = False) -> None:
        assert self._lazy_mode, "kv_exclusive needs lazy_offload=true"
        default = self._target_free
        max_len = self.vllm_config.model_config.max_model_len
        self._target_free = int(target_blocks) if target_blocks else max(default, cdiv(max_len, self.block_size))
        self._ex_exclusive = exclusive
        self._ex_soft = soft                      # keep dropped CPU copies, at the CPU eviction head
        self._ex_sync = sync                      # CPU-hit loads run before the step's forward
        self._ex_local: dict[str, int] = {}
        self._ex_stats = dict(promoted=0, promote_dropped=0, gpu_hit_dropped=0, pinned_kept=0, refreshed=0,
                              sync_loads=0)
        self._ex_iv = dict(stores_issued=0, stores_done=0, evict_hashed=0, evict_no_cpu_copy=0, deferred=0,
                           forced=0)
        sc = self.vllm_config.scheduler_config
        self._ex_prefill_blocks = cdiv(sc.max_num_batched_tokens, self.block_size)
        self._ex_step_blocks = 0                  # load blocks admitted in the current scheduler step
        self._ex_step_safe: int | None = None     # safe run at the GPU free queue's head, measured once per step
        self._ex_waits: dict[str, int] = {}       # request id -> consecutive deferrals
        self._ex_max_defer = int(os.environ.get("KV_EXCLUSIVE_MAX_DEFER", "8"))
        self._ex_iv_start = time.monotonic()
        self._ex_t: dict[str, float] = {}         # seconds spent in this scheduler's hooks in the interval
        self._ex_steps = 0
        self._ex_refreshed: dict[int, tuple] = {}    # CPU block id -> (hash, step) of its last refresh
        self._ex_step_no = 0                      # scheduler steps since start (refresh spacing)
        self._ex_refresh_every = int(os.environ.get("KV_EXCLUSIVE_REFRESH_STEPS", "32"))
        self._ex_in_flight = 0
        self._ex_last_log = time.monotonic()
        logger.info("kv_exclusive: exclusive=%s, soft_exclusive=%s, sync_loads=%s, lazy target %d blocks (vLLM "
                    "default %d), CPU pool %d blocks", exclusive, soft, sync, self._target_free, default,
                    self.num_cpu_blocks)

    def _ex_drop(self, cpu_blocks, key: str) -> None:
        """Drop the CPU prefix-cache entries of these blocks, unless another request pins them. soft_exclusive:
        keep them, moved to the CPU eviction head (evicted before any block that exists only on the CPU)."""
        ids, keep = set(), []
        for blk in cpu_blocks:
            if blk.is_null or blk.block_hash is None:
                continue
            if blk.ref_cnt > 0:
                self._ex_stats["pinned_kept"] += 1
                continue
            if blk.block_id not in ids:
                ids.add(blk.block_id)
                keep.append(blk)
        if not ids:
            return
        if self._ex_soft:
            self.cpu_block_pool.touch(keep)
            self.cpu_block_pool.free_blocks(keep, evict_first=True)
            for blk in keep:                      # at the eviction head again: refresh it once more if needed
                self._ex_refreshed.pop(blk.block_id, None)
        else:
            self.cpu_block_pool.evict_blocks(ids)
        self._ex_stats[key] += len(ids)

    def _ex_maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._ex_last_log >= float(os.environ.get("KV_EXCLUSIVE_LOG_S", "30")):
            self._ex_last_log = now
            iv = self._ex_iv
            logger.info("kv_exclusive: %s, CPU free %d / %d, CPU cached %d; last %.0f s: lazy stores issued %d, "
                        "completed %d (in flight %d), GPU evictions of hashed blocks %d, without a CPU copy %d, "
                        "loads deferred to keep inside the safe run %d, admitted anyway after waiting %d; "
                        "scheduler hooks %d steps, %s",
                        self._ex_stats, self.cpu_block_pool.get_num_free_blocks(), self.num_cpu_blocks,
                        len(self.cpu_block_pool.cached_block_hash_to_block), now - self._ex_iv_start,
                        iv["stores_issued"], iv["stores_done"], self._ex_in_flight, iv["evict_hashed"],
                        iv["evict_no_cpu_copy"], iv["deferred"], iv["forced"], self._ex_steps,
                        ", ".join(f"{k} {1e3 * v / max(1, self._ex_steps):.2f} ms/step" for k, v in
                                  sorted(self._ex_t.items())))
            self._ex_iv = dict.fromkeys(iv, 0)
            self._ex_t, self._ex_steps = {}, 0
            self._ex_iv_start = now

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        super().bind_gpu_block_pool(gpu_block_pool)
        self._ex_iv_start = time.monotonic()
        evict = gpu_block_pool._maybe_evict_cached_block
        cpu_map = self.cpu_block_pool.cached_block_hash_to_block

        def counted_evict(block):
            # Same key as the lazy store walk uses to check for a CPU copy (_prepare_lazy_store_specs)
            if block.block_hash is not None:
                self._ex_iv["evict_hashed"] += 1
                if cpu_map.get_one_block(block.block_hash) is None:
                    self._ex_iv["evict_no_cpu_copy"] += 1
            return evict(block)

        gpu_block_pool._maybe_evict_cached_block = counted_evict

    def _ex_time(self, key: str, t0: float) -> None:
        self._ex_t[key] = self._ex_t.get(key, 0.0) + time.perf_counter() - t0

    def _prepare_lazy_store_specs(self):
        if self._ex_soft:
            t0 = time.perf_counter()
            self._ex_refresh_cpu_copies()
            self._ex_time("refresh", t0)
        t0 = time.perf_counter()
        out = super()._prepare_lazy_store_specs()
        self._ex_time("lazy_walk", t0)
        self._ex_iv["stores_issued"] += len(out[0])
        self._ex_in_flight += len(out[0])
        return out

    def _ex_refresh_cpu_copies(self) -> None:
        """soft_exclusive: a GPU block nearing eviction whose CPU copy was kept (at the CPU eviction head) is not
        stored again (the walk skips blocks with a CPU copy); its CPU copy moves to the CPU's most-recent end
        instead, as a fresh store would. A copy is refreshed at most once per KV_EXCLUSIVE_REFRESH_STEPS steps (32): it
        stays near the CPU's most-recent end without the walk re-touching the same copies on every step."""
        cpu_map = self.cpu_block_pool.cached_block_hash_to_block
        found, now = [], self._ex_step_no
        for covered, node in enumerate(self._gpu_block_pool.free_block_queue.iter_blocks_after(None)):
            if covered >= self._target_free:
                break
            if node.block_hash is not None and not node.is_null:
                c = cpu_map.get_one_block(node.block_hash)
                if c is not None and c.ref_cnt == 0:
                    last = self._ex_refreshed.get(c.block_id)
                    if last is None or last[0] != c.block_hash or now - last[1] >= self._ex_refresh_every:
                        found.append(c)
        if found:
            for c in found:
                self._ex_refreshed[c.block_id] = (c.block_hash, now)
            self.cpu_block_pool.touch(found)
            self.cpu_block_pool.free_blocks(found)
            self._ex_stats["refreshed"] += len(found)

    def _process_store_completion(self, gpu_block_ids, cpu_block_ids, block_meta=None):
        self._ex_iv["stores_done"] += len(gpu_block_ids)
        self._ex_in_flight -= len(gpu_block_ids)
        return super()._process_store_completion(gpu_block_ids, cpu_block_ids, block_meta)

    def _ex_lookup(self, request, num_computed_tokens):
        """The CPU tier's prefix hit, unbounded (pins the hit; kv_exclusive_sliding compares it with its own)."""
        self._ex_local[request.request_id] = num_computed_tokens        # the request's GPU prefix hit
        n, load_async = super().get_num_new_matched_tokens(request, num_computed_tokens)
        return n, load_async and not self._ex_sync

    def _ex_safe_head(self) -> int:
        """Free GPU blocks at the head of the free queue (where vLLM allocates) that are safe to evict: unhashed or
        with a CPU copy. Stops at the first unsafe block or at the lazy target."""
        cpu_map = self.cpu_block_pool.cached_block_hash_to_block
        n = 0
        for node in self._gpu_block_pool.free_block_queue.iter_blocks_after(None):
            if n >= self._target_free:
                break
            if node.block_hash is not None and not node.is_null and cpu_map.get_one_block(node.block_hash) is None:
                break
            n += 1
        return n

    def _ex_try_admit(self, req_id: str, num_tokens: int) -> bool:
        """Admit a load of num_tokens in this step if its blocks fit in the safe run at the head of the GPU free
        queue, after one step's prefill and the loads already admitted."""
        blocks = cdiv(num_tokens, self.block_size)
        if self._ex_step_safe is None:
            t0 = time.perf_counter()
            self._ex_step_safe = self._ex_safe_head()
            self._ex_time("safe_head", t0)
        room = self._ex_step_safe - self._ex_prefill_blocks - self._ex_step_blocks
        if blocks > room:
            waits = self._ex_waits.get(req_id, 0)
            if self._ex_step_blocks or waits < self._ex_max_defer:
                self._ex_waits[req_id] = waits + 1
                self._ex_iv["deferred"] += 1
                return False
            self._ex_iv["forced"] += 1
        self._ex_waits.pop(req_id, None)
        self._ex_step_blocks += blocks
        return True

    def _ex_release_hit(self, req_id: str) -> None:
        """Release a looked-up CPU hit that will not be loaded (its pins)."""
        pending = self._pending_cpu_hits.pop(req_id, None)
        if pending is not None:
            self._free_pending_cpu_hit(pending)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        n, load_async = self._ex_lookup(request, num_computed_tokens)
        if n and not self._ex_try_admit(request.request_id, n):
            self._ex_release_hit(request.request_id)
            self._ex_local.pop(request.request_id, None)
            return None, False                    # asked again next step, from the head of the queue
        return n, load_async

    def build_connector_meta(self, scheduler_output):
        self._ex_step_blocks = 0                  # a new scheduler step starts after this one
        self._ex_step_safe = None
        self._ex_steps += 1
        self._ex_step_no += 1
        t0 = time.perf_counter()
        out = super().build_connector_meta(scheduler_output)
        self._ex_time("build_meta", t0)
        return out

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        n_local = self._ex_local.pop(request.request_id, 0)
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if self._ex_exclusive and n_local:
            pool = self.cpu_block_pool.cached_block_hash_to_block
            found = []
            for h in request.block_hashes[: n_local // self.hash_block_size]:
                blk = pool.get_one_block(make_block_hash_with_group_id(h, self.fa_gidx))
                if blk is not None:
                    found.append(blk)
            self._ex_drop(found, "gpu_hit_dropped")
        self._ex_maybe_log()

    def update_connector_output(self, connector_output) -> None:
        wm = connector_output.kv_connector_worker_meta
        done = []
        if isinstance(wm, ExWorkerMeta):
            # sync_loads: these loads ran before a forward whose output this is. Release them as vLLM's own path
            # does for finished_recving, without reporting them to the scheduler (the requests are running).
            connector_output.kv_connector_worker_meta = wm.base
            for ev in wm.sync_load_events:
                done += self._load_event_to_reqs.get(ev, [])
        self._ex_update(connector_output)
        if done:
            self._ex_stats["sync_loads"] += len(done)
            self._ex_update(KVConnectorOutput(finished_recving=set(done)))

    def _ex_update(self, connector_output) -> None:
        loaded = []
        if self._ex_exclusive:
            for req_id in connector_output.finished_recving or []:
                st = self._reqs_to_load.get(req_id)          # abandoned loads keep their CPU copy
                if st is not None and st.transfer_meta is not None and st.load_event is not None:
                    loaded.extend(st.transfer_meta.cpu_block_ids)
        super().update_connector_output(connector_output)   # releases the load's pins
        if loaded:
            self._ex_stats["promoted"] += len(loaded)
            self._ex_drop([self.cpu_block_pool.blocks[b] for b in loaded], "promote_dropped")

    def request_finished(self, request, *args, **kwargs):
        self._ex_local.pop(request.request_id, None)
        self._ex_waits.pop(request.request_id, None)
        return super().request_finished(request, *args, **kwargs)


class SimpleCPUOffloadConnector(_base.SimpleCPUOffloadConnector):
    """vLLM's SimpleCPUOffloadConnector with an exclusive scheduler side (see the module docstring)."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self._ex_sync = bool(extra.get("sync_loads", False))
        self._ex_sync_done: list[int] = []
        if self.scheduler_manager is not None:
            self.scheduler_manager.__class__ = ExclusiveScheduler
            self.scheduler_manager._ex_init(bool(extra.get("exclusive", True)), extra.get("lazy_target_blocks"),
                                            bool(extra.get("soft_exclusive", False)), self._ex_sync)

    def start_load_kv(self, forward_context, **kwargs):
        wh = self.worker_handler
        if not self._ex_sync or wh is None:
            return super().start_load_kv(forward_context, **kwargs)
        meta = wh._connector_metadata
        if meta is not None and meta.load_cpu_blocks:
            self._ex_sync_load(meta)

    def _ex_sync_load(self, meta) -> None:
        """sync_loads: copy this step's CPU-hit blocks on the CPU tier's load stream (its own batched block copy),
        after the compute stream's earlier work, and make the compute stream wait for it before the forward. Called
        before the forward (the scheduler marks these steps has_sync_kv_loads). Only sync loads exist in this mode,
        so the copy thread never uses the load parameters concurrently."""
        from vllm.v1.simple_kv_offload.cuda_mem_ops import copy_blocks
        wh = self.worker_handler
        cur = torch.cuda.current_stream()
        before = torch.Event()
        before.record(cur)
        wh.load_stream.wait_event(before)
        copy_blocks(meta.load_cpu_blocks, meta.load_gpu_blocks, wh._backend._load_params)
        done = torch.Event()
        done.record(wh.load_stream)
        cur.wait_event(done)
        wh._pending_load_event_indices.discard(meta.load_event)     # never reported as finished_recving
        self._ex_sync_done.append(meta.load_event)

    def build_connector_worker_meta(self):
        base = super().build_connector_worker_meta()
        if not self._ex_sync_done:
            return base
        meta = ExWorkerMeta(base, list(self._ex_sync_done))
        self._ex_sync_done.clear()
        return meta
