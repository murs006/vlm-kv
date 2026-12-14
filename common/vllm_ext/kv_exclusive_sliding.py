"""Exclusive GPU/CPU KV tiers (kv_exclusive.py) plus sliding chunk KV (sliding_kv.py) in one connector, with
relocation sources in either tier. Design: sliding_design.md, section 7b.

Why one connector: vLLM gives a request's external hit to one connector, and the sliding lookup must see the CPU
tier's pool to find sources there; MultiConnector would hide it. The class keeps the name SimpleCPUOffloadConnector
because the engine finds the CPU block count by connector name (vllm/v1/engine/core.py).

Scheduler side: the exclusive tier's scheduler (ExclusiveScheduler) and a SlidingPlanner on the same GPU block pool,
whose lookup also finds source blocks in the CPU tier's pool by the same hash. For each request both are asked; the
longer claim wins and the other releases its pins:
  exact     the CPU tier's prefix hit (async load, unchanged), or nothing
  sliding   header + the longest run of the previous window's units, from the GPU prefix cache or the CPU tier
            (opted-in requests only; see sliding_kv.py). All sources on the GPU: a sync load before the forward, as
            in sliding_kv. Any source on the CPU: an async load; the request waits (WAITING_FOR_REMOTE_KVS) and
            its destination blocks are held until the worker reports it in finished_recving. With sync_loads
            (kv_exclusive.py), CPU-sourced relocations are sync too: the staging rounds run before the forward,
            relocating on the compute stream, released on the step echo like GPU-only ones.
Pins and old-window drops (GPU and CPU copies) are released on the worker's step echo for sync loads and on
finished_recving for async ones. A doomed block that an in-flight lazy CPU store still holds is dropped when the
store completes, and so is the CPU copy that store made.

Worker side, async loads: on a side stream, after an event recorded on the compute stream, GPU sources are relocated
directly; CPU sources are copied block by block into a fixed staging area of STAGING blocks (two halves, double
buffered: the H2D copy of one half overlaps the relocation of the other) with the CPU tier's own batched block copy
(cuMemcpyBatchAsync, vllm/v1/simple_kv_offload/cuda_mem_ops.py), then relocated from there. The staging area is
STAGING blocks reserved from vLLM's own GPU block pool at startup (64 x 16 tokens, ~115 MB for the 2B), so it
comes out of the GPU KV budget: total memory stays equal. No forward waits for these copies.

Load it with
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_connector_module_path":"kv_exclusive_sliding",
                         "kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":<bytes>,
                         "lazy_offload":true,"exclusive":true,"soft_exclusive":true,"sync_loads":true}}'
(common/vllm_ext on PYTHONPATH; serve.sh does this) with --enable-prefix-caching. soft_exclusive and sync_loads are
kv_exclusive.py's switches (both default false; the example shows the setup rvs.sh uses). Sliding requests opt in with
"cache_salt": "sliding_kv...". Counters: "kv_exclusive: ..." and "sliding_kv: ..." (async_plans, sync_plans,
cpu_source_blocks, dropped_cpu_blocks, ...); env vars as in both modules, plus SLIDING_KV_STAGING_BLOCKS.
"""
import os
import queue
import threading
import time
from dataclasses import dataclass, field, fields

import torch

import kv_exclusive as _ex
import sliding_kv as sk
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole, KVConnectorWorkerMetadata
from vllm.logger import init_logger
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

logger = init_logger("vllm.ext." + __name__)   # under vllm.*: only that tree has a handler

STAGING = int(os.environ.get("SLIDING_KV_STAGING_BLOCKS", "64"))


def _timed(sm, key: str, t0: float) -> None:
    """Add the time since t0 to the exclusive scheduler's hook timers (logged with its counters)."""
    f = getattr(sm, "_ex_time", None)
    if f is not None:
        f(key, t0)


@dataclass
class TieredMeta(SimpleCPUOffloadMetadata):
    sliding: sk.SlidingMeta | None = None
    staging: list[int] = field(default_factory=list)


@dataclass
class TieredWorkerMeta(KVConnectorWorkerMetadata):
    base: KVConnectorWorkerMetadata | None
    step: int | None

    def aggregate(self, other):
        base = self.base if other.base is None else other.base if self.base is None else \
            self.base.aggregate(other.base)
        steps = [s for s in (self.step, other.step) if s is not None]
        return TieredWorkerMeta(base, min(steps) if steps else None)


@dataclass
class _Job:
    ld: sk.RequestLoad
    staging: list[int]
    start: torch.Event
    done: torch.Event | None = None
    error: BaseException | None = None


def staged_chunks(src: torch.Tensor, on_cpu: torch.Tensor, staging: list[int], bs: int):
    """Split the CPU-sourced tokens of a load into staging rounds: yields (half, CPU blocks to copy, staging blocks
    they go to, mask of the tokens they hold, those tokens' source slots in the staging blocks). Halves alternate,
    so one half's copy can overlap the other's relocation."""
    cpu_blocks = torch.unique(src[on_cpu] // bs)                  # sorted
    half = len(staging) // 2
    for n, a in enumerate(range(0, len(cpu_blocks), half)):
        k = n % 2
        chunk = cpu_blocks[a:a + half]
        stage = torch.tensor(staging[k * half:k * half + len(chunk)], dtype=torch.int64)
        sel = on_cpu & torch.isin(src // bs, chunk)
        s = src[sel]
        yield k, chunk, stage, sel, stage[torch.searchsorted(chunk, s // bs)] * bs + s % bs


class _Sliding(sk.SlidingChunkConnector):
    """sliding_kv's connector with async, CPU-sourced loads through the staging area (worker side)."""

    _sync = False                                       # sync_loads: CPU-sourced relocations before the forward

    def init_async(self, cpu_caches, gpu_caches, device) -> None:
        from vllm.v1.simple_kv_offload.cuda_mem_ops import build_params
        self._dev = device
        self._copy_stream = torch.cuda.Stream(device)
        self._reloc_stream = torch.cuda.Stream(device)
        self._h2d = build_params(cpu_caches, gpu_caches, self._copy_stream)
        self._staging: list[int] = []
        self._jobs: list[_Job] = []
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _submit_async(self, ld: sk.RequestLoad) -> None:
        if self._sync:
            # sync_loads: the same staging rounds, now, with the compute stream as the relocation stream (before
            # the forward; the scheduler marked the step has_sync_kv_loads).
            start = torch.Event()
            start.record(torch.cuda.current_stream())
            self._run(_Job(ld, list(self._staging), start), torch.cuda.current_stream())
            self._wstats["sync_cpu_requests"] += 1
            return
        assert len(self._staging) >= 2, "kv_exclusive_sliding: no staging blocks"
        start = torch.Event()
        start.record(torch.cuda.current_stream())          # everything enqueued so far wrote the GPU sources
        job = _Job(ld, list(self._staging), start)
        self._jobs.append(job)
        self._queue.put(job)
        self._wstats["async_requests"] += 1

    def _loop(self) -> None:
        torch.cuda.set_device(self._dev)
        while True:
            job = self._queue.get()
            if job is None:
                return
            try:
                self._run(job, self._reloc_stream)
            except BaseException as e:                     # reported (and raised) by poll_finished
                job.error = e

    def _run(self, job: _Job, rs) -> None:
        """Relocate a load with CPU sources, with `rs` as the relocation stream (a side stream for async loads, the
        compute stream for sync ones)."""
        from vllm.v1.simple_kv_offload.cuda_mem_ops import copy_blocks
        ld, bs, dev = job.ld, self._block_size, self._dev
        src, dst, cos, sin = sk.expand_load(ld, self._inv_freq)
        on_cpu = torch.repeat_interleave(torch.tensor(ld.src_cpu, dtype=torch.bool),
                                         torch.tensor(ld.lens, dtype=torch.int64))
        self._copy_stream.wait_event(job.start)
        # Every job uses the same staging blocks: its first copy into them must wait for the previous job's
        # relocations (queued on rs) to finish reading them. The freed[] events below order the rounds within a job
        # only. (A blocking .to() used to drain rs here by accident; the non-blocking copies do not.)
        self._copy_stream.wait_stream(rs)
        rs.wait_event(job.start)
        with torch.cuda.stream(rs):
            g = ~on_cpu
            if bool(g.any()):
                sk.relocate(self._kv_caches, sk.to_device(src[g], dev), sk.to_device(dst[g], dev),
                            sk.to_device(cos[g], dev), sk.to_device(sin[g], dev), self._head_size)
        freed = [None, None]
        for k, chunk, stage, sel, s in staged_chunks(src, on_cpu, job.staging, bs):
            if freed[k] is not None:
                self._copy_stream.wait_event(freed[k])     # the relocation reading this half is done
            copy_blocks(chunk.tolist(), stage.tolist(), self._h2d)
            ready = torch.Event()
            ready.record(self._copy_stream)
            rs.wait_event(ready)
            with torch.cuda.stream(rs):
                sk.relocate(self._kv_caches, sk.to_device(s, dev), sk.to_device(dst[sel], dev),
                            sk.to_device(cos[sel], dev), sk.to_device(sin[sel], dev), self._head_size)
            freed[k] = torch.Event()
            freed[k].record(rs)
        done = torch.Event()
        done.record(rs)
        job.done = done

    def poll_finished(self) -> set[str]:
        """Request ids of async loads that completed (non-blocking)."""
        out, left = set(), []
        for job in self._jobs:
            if job.error is not None:
                raise RuntimeError(f"kv_exclusive_sliding: async relocation of {job.ld.req_id} failed") from job.error
            if job.done is not None and job.done.query():
                out.add(job.ld.req_id)
                self._wstats["async_done"] += 1
            else:
                left.append(job)
        self._jobs = left
        return out

    def flush(self) -> None:
        """Wait for every async load (before preempted requests' blocks are reused)."""
        for job in self._jobs:
            while job.done is None and job.error is None:
                time.sleep(0.0005)
            if job.done is not None:
                job.done.synchronize()

    def stop(self) -> None:
        if getattr(self, "_queue", None) is not None:
            self._queue.put(None)


class SimpleCPUOffloadConnector(_ex.SimpleCPUOffloadConnector):
    """kv_exclusive's exclusive tiers + sliding chunk KV with sources in either tier (see the module docstring)."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self._sl = _Sliding(vllm_config, role, kv_cache_config)
        sync = bool((self._kv_transfer_config.kv_connector_extra_config or {}).get("sync_loads", False))
        self._sl._sync = sync
        self._choice: dict[str, str] = {}                   # request id -> "slide" or "exact"
        self._staging: list[int] = []

    # -- scheduler side --
    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)    # calls bind_gpu_block_pool
        self._sl._kv_cache_manager = kv_cache_manager

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        super().bind_gpu_block_pool(gpu_block_pool)
        self._sl.bind_gpu_block_pool(gpu_block_pool)
        sm = self.scheduler_manager
        p = self._sl._planner
        p.cpu_pool, p.gid, p.cpu_gid = sm.cpu_block_pool, sm.fa_gidx, sm.fa_gidx
        p.sync_cpu_loads = self._sl._sync
        # The staging area: blocks taken from the GPU pool for good (never freed, never hashed).
        self._staging = [b.block_id for b in gpu_block_pool.get_new_blocks(STAGING)]
        logger.info("kv_exclusive_sliding: %d staging blocks reserved from the GPU pool", len(self._staging))

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        t0 = time.perf_counter()
        try:
            return self._get_num_new_matched_tokens(request, num_computed_tokens)
        finally:
            _timed(self.scheduler_manager, "lookup", t0)

    def _get_num_new_matched_tokens(self, request, num_computed_tokens):
        sm, rid = self.scheduler_manager, request.request_id
        n_ex, async_ex = sm._ex_lookup(request, num_computed_tokens)         # unbounded; bounded below
        n_sl, async_sl = self._sl.get_num_new_matched_tokens(request, num_computed_tokens)
        if n_sl and n_sl > (n_ex or 0):
            sm._ex_release_hit(rid)
            self._choice[rid], n, load_async = "slide", n_sl, async_sl
        else:
            self._sl._planner.release_pending(rid)
            self._choice[rid], n, load_async = "exact", n_ex, async_ex
        # Either way the claim's blocks are allocated at once: keep the step inside the safe run (kv_exclusive).
        if n and not sm._ex_try_admit(rid, n):
            sm._ex_release_hit(rid)
            self._sl._planner.release_pending(rid)
            sm._ex_local.pop(rid, None)
            return None, False
        return n, load_async

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        t0 = time.perf_counter()
        try:
            self._update_state_after_alloc(request, blocks, num_external_tokens)
        finally:
            _timed(self.scheduler_manager, "after_alloc", t0)

    def _update_state_after_alloc(self, request, blocks, num_external_tokens):
        slide = self._choice.get(request.request_id) == "slide"
        super().update_state_after_alloc(request, blocks, 0 if slide else num_external_tokens)
        self._sl.update_state_after_alloc(request, blocks, num_external_tokens if slide else 0)

    def build_connector_meta(self, scheduler_output):
        base = super().build_connector_meta(scheduler_output)
        t0 = time.perf_counter()
        sl = self._sl.build_connector_meta(scheduler_output)
        _timed(self.scheduler_manager, "sliding_meta", t0)
        return TieredMeta(**{f.name: getattr(base, f.name) for f in fields(base)}, sliding=sl,
                          staging=self._staging)

    def update_connector_output(self, connector_output):
        t0 = time.perf_counter()
        try:
            self._update_connector_output(connector_output)
        finally:
            _timed(self.scheduler_manager, "update_output", t0)

    def _update_connector_output(self, connector_output):
        wm = connector_output.kv_connector_worker_meta
        step = None
        if isinstance(wm, TieredWorkerMeta):
            connector_output.kv_connector_worker_meta, step = wm.base, wm.step
        super().update_connector_output(connector_output)
        planner = self._sl._planner
        if step is not None:
            planner.processed(step)
        if connector_output.finished_recving:
            planner.load_finished(connector_output.finished_recving)

    def request_finished(self, request, block_ids):
        self._choice.pop(request.request_id, None)
        self._sl.request_finished(request, block_ids)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(self, request, block_ids):
        self._choice.pop(request.request_id, None)
        self._sl.request_finished(request, block_ids[0] if block_ids else [])
        return super().request_finished_all_groups(request, block_ids)

    # -- worker side --
    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        self._sl.register_kv_caches(kv_caches)
        wh = self.worker_handler
        self._sl.init_async(wh.cpu_kv_caches, wh.gpu_kv_caches, wh.device)

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        self._sl.bind_connector_metadata(connector_metadata.sliding)
        self._sl._staging = connector_metadata.staging

    def clear_connector_metadata(self):
        super().clear_connector_metadata()
        self._sl.clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata):
        super().handle_preemptions(kv_connector_metadata)
        if kv_connector_metadata.need_flush:
            self._sl.flush()

    def start_load_kv(self, forward_context, **kwargs):
        super().start_load_kv(forward_context, **kwargs)
        self._sl.start_load_kv(forward_context, **kwargs)

    def wait_for_save(self):
        super().wait_for_save()
        self._sl.wait_for_save()

    def get_finished(self, finished_req_ids):
        sending, recving = super().get_finished(finished_req_ids)
        mine = self._sl.poll_finished()
        if mine:
            recving = set(recving or ()) | mine
        return sending, recving

    def build_connector_worker_meta(self):
        base = super().build_connector_worker_meta()
        step = self._sl._step
        return TieredWorkerMeta(base, step) if base is not None or step is not None else None

    def shutdown(self):
        if self._role == KVConnectorRole.WORKER:
            self._sl.stop()
        self._sl.shutdown()
        super().shutdown()
