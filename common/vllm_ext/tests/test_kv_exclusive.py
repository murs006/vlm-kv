"""CPU tests of kv_exclusive's per-step load bound with vLLM's real SimpleCPUOffload scheduler (exclusive, lazy):
CPU-hit admissions in one step must not evict GPU blocks that have no CPU copy (counted by kv_exclusive's eviction
wrapper on the GPU pool), whether the lazy stores are still in flight or completed; deferred requests are admitted
in later steps and never starve.

usage: timeout 600 .venv/bin/python -m pytest common/vllm_ext/tests -q
"""
import types

import pytest
import torch

from test_sliding_kv import BS  # noqa: F401  (sets the CPU-only env and sys.path)

import kv_exclusive as kx
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor

WINDOW = 966                                                     # blocks of one 15.5K-token window
GPU_BLOCKS = 5000


def make_cfg(**extra):
    from vllm.engine.arg_utils import EngineArgs
    return EngineArgs(model="Qwen/Qwen3-VL-2B-Instruct", max_model_len=32768, block_size=16,
                      enable_prefix_caching=True, max_num_batched_tokens=8192,
                      kv_transfer_config={"kv_connector": "SimpleCPUOffloadConnector",
                                          "kv_connector_module_path": "kv_exclusive", "kv_role": "kv_both",
                                          "kv_connector_extra_config": {"cpu_bytes_to_use": 12 << 30,
                                                                        "lazy_offload": True, "exclusive": True,
                                                                        **extra}}).create_engine_config()


@pytest.fixture(scope="module")
def cfg():
    return make_cfg()


def h(tag, i):
    return BlockHash(f"{tag}-{i}".encode())


class Step:
    """vLLM's scheduler loop around the real ExclusiveScheduler: lookups and allocations in FIFO order, then
    build_connector_meta (the lazy walk), then the worker's store completions."""

    def __init__(self, cfg):
        spec = FullAttentionSpec(16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
        page = spec.page_size_bytes
        layers = [f"l{i}" for i in range(28)]
        kcc = KVCacheConfig(num_blocks=GPU_BLOCKS,
                            kv_cache_tensors=[KVCacheTensor(size=page * GPU_BLOCKS * 28, layers=layers,
                                                            layer_stride=page * GPU_BLOCKS, block_stride=page)],
                            kv_cache_groups=[KVCacheGroupSpec(layers, spec)])
        self.con = kx.SimpleCPUOffloadConnector(cfg, KVConnectorRole.SCHEDULER, kcc)
        self.sm = self.con.scheduler_manager
        self.gpu = BlockPool(GPU_BLOCKS, True, 16)
        self.con.bind_gpu_block_pool(self.gpu)
        self.cpu = self.sm.cpu_block_pool
        # The GPU pool is full of other sessions' cached windows, none on the CPU yet.
        blocks = self.gpu.get_new_blocks(GPU_BLOCKS - 1)
        for i, b in enumerate(blocks):
            self.gpu._insert_block_hash(make_block_hash_with_group_id(h("other", i), 0), b, num_tokens=16)
        self.gpu.free_blocks(blocks)
        self.in_flight = []
        self.loading, self.held = set(), []

    def put_on_cpu(self, tag, n):
        blocks = self.cpu.get_new_blocks(n)
        for i, b in enumerate(blocks):
            self.cpu._insert_block_hash(make_block_hash_with_group_id(h(tag, i), 0), b, num_tokens=16)
        self.cpu.free_blocks(blocks)

    def request(self, tag, n):
        return types.SimpleNamespace(request_id=tag, block_hashes=[h(tag, i) for i in range(n)], num_tokens=n * 16 + 5,
                                     skip_reading_external_kv=False, num_computed_tokens=0)

    def end_step(self, complete_stores):
        from vllm.v1.outputs import KVConnectorOutput
        so = types.SimpleNamespace(preempted_req_ids=set(), finished_req_ids=set(), num_scheduled_tokens={})
        meta = self.sm.build_connector_meta(so)
        if meta.store_gpu_blocks:
            self.in_flight.append((list(meta.store_gpu_blocks), list(meta.store_cpu_blocks)))
        if complete_stores:
            for g, c in self.in_flight:
                self.sm._process_store_completion(g, c)
            self.in_flight.clear()
        # The step's loads complete (the exclusive promote drops their CPU copies) and its requests finish.
        if self.loading:
            self.sm.update_connector_output(KVConnectorOutput(finished_recving=set(self.loading)))
            self.loading.clear()
        self.gpu.free_blocks(self.held)
        self.held = []

    def schedule(self, reqs, prefill_blocks=512):
        """One step: the waiting requests in FIFO order, then a step's prefill. Returns the admitted ones."""
        admitted = []
        for r in reqs:
            n, load_async = self.sm.get_num_new_matched_tokens(r, 0)
            if n is None:
                continue                                         # asked again next step
            blocks = self.gpu.get_new_blocks(-(-n // 16))        # vLLM allocates the loaded prefix at once
            self.sm.update_state_after_alloc(r, types.SimpleNamespace(get_block_ids=lambda: ([b.block_id for b in blocks],)), n)
            admitted.append(r)
            self.loading.add(r.request_id)
            self.held += blocks
        self.held += self.gpu.get_new_blocks(prefill_blocks)    # the step's prefill
        return admitted

    def lost(self):
        return self.sm._ex_iv["evict_no_cpu_copy"]


@pytest.mark.parametrize("stores_complete", [True, False])
def test_three_cpu_hits_in_one_step_lose_nothing(cfg, stores_complete):
    """Three returning sessions whose windows are on the CPU arrive in one step. Loads are admitted only within the
    safe run at the head of the GPU free queue, so they evict nothing that lacks a CPU copy. If the walk's stores
    are still in flight (the head is then the unstored blocks behind them), no load is admitted; the step's
    prefill, which the connector cannot defer, is the only loss."""
    s = Step(cfg)
    reqs = [s.request(f"s{i}", WINDOW) for i in range(3)]
    for r in reqs:
        s.put_on_cpu(r.request_id, WINDOW)
    s.end_step(stores_complete)                                  # the walk before the step
    waiting, steps = list(reqs), 0
    while waiting:
        before = s.lost()
        admitted = s.schedule(waiting)
        waiting = [r for r in waiting if r not in admitted]
        if steps == 0 and not stores_complete:
            assert admitted == [] and s.lost() - before <= 512
        else:
            assert admitted and s.lost() == before, (steps, s.sm._ex_iv)
        s.end_step(True)                                         # stores complete within a step from here on
        steps += 1
        assert steps < 12
    assert s.sm._ex_iv["deferred"] >= 2 and s.sm._ex_iv["forced"] == 0
    assert s.sm._ex_step_blocks == 0 and not s.sm._ex_waits


def test_without_the_bound_blocks_are_lost(cfg, monkeypatch):
    """The same step with every load admitted: blocks without a CPU copy are evicted (the leak the bound stops)."""
    s = Step(cfg)
    monkeypatch.setattr(s.sm, "_ex_try_admit", lambda req_id, n: True)
    reqs = [s.request(f"s{i}", WINDOW) for i in range(3)]
    for r in reqs:
        s.put_on_cpu(r.request_id, WINDOW)
    s.end_step(True)
    assert len(s.schedule(reqs)) == 3 and s.lost() > 0


def test_a_load_larger_than_the_room_is_not_starved(cfg, monkeypatch):
    s = Step(cfg)
    s.sm._ex_max_defer = 3
    r = s.request("big", 2900)                                   # larger than any safe run here
    s.put_on_cpu("big", 2900)
    steps = 0
    while not s.schedule([r], prefill_blocks=0):
        s.end_step(True)
        steps += 1
    assert steps == 3 and s.sm._ex_iv["forced"] == 1


def cpu_queue(pool):
    """Block ids of a pool's free queue, head (evicted first) to tail."""
    out, node = [], pool.free_block_queue.fake_free_list_head.next_free_block
    while node is not None and node.block_id != -1:
        out.append(node.block_id)
        node = node.next_free_block
    return out


@pytest.mark.parametrize("soft", [True, False])
def test_soft_exclusive_keeps_the_copy_and_does_not_store_again(soft):
    """soft_exclusive: after a load (promote) the CPU copies stay, at the CPU eviction head; when the GPU copies
    near eviction again, the walk stores none of them (no D2H) and moves their CPU copies to the most-recent end.
    Without it the copies are dropped and the walk stores every block again."""
    s = Step(make_cfg(soft_exclusive=soft))
    s.end_step(True)                                             # make the head safe
    r = s.request("r", WINDOW)
    s.put_on_cpu("r", WINDOW)
    cpu_blocks = [s.cpu.cached_block_hash_to_block.get_one_block(make_block_hash_with_group_id(h, 0))
                  for h in r.block_hashes]
    n, load_async = s.sm.get_num_new_matched_tokens(r, 0)
    assert n == WINDOW * 16 and load_async
    gpu_blocks = s.gpu.get_new_blocks(WINDOW)
    s.sm.update_state_after_alloc(r, types.SimpleNamespace(get_block_ids=lambda: ([b.block_id for b in gpu_blocks],)), n)
    s.loading.add("r")
    s.end_step(True)                                             # the load completes: promote
    if soft:
        assert all(c.block_hash is not None for c in cpu_blocks)
        head = cpu_queue(s.cpu)[:WINDOW]
        assert set(head) == {c.block_id for c in cpu_blocks}     # duplicates are evicted first
    else:
        assert all(c.block_hash is None for c in cpu_blocks)
    # vLLM caches the loaded blocks; the request finishes; its blocks drift to the GPU eviction end
    for h, b in zip(r.block_hashes, gpu_blocks):
        s.gpu._insert_block_hash(make_block_hash_with_group_id(h, 0), b, num_tokens=16)
    s.gpu.free_blocks(gpu_blocks, evict_first=True)
    so = types.SimpleNamespace(preempted_req_ids=set(), finished_req_ids=set(), num_scheduled_tokens={})
    meta = s.sm.build_connector_meta(so)                         # the walk
    stored = set(meta.store_gpu_blocks) & {b.block_id for b in gpu_blocks}
    if soft:
        assert not stored and s.sm._ex_stats["refreshed"] >= WINDOW
        q = cpu_queue(s.cpu)                                     # refreshed copies went to the most-recent end
        tail = set(q[len(q) - s.sm._ex_stats["refreshed"]:])
        assert {c.block_id for c in cpu_blocks} <= tail
    else:
        assert len(stored) == min(WINDOW, s.sm._target_free)


@pytest.mark.parametrize("soft", [True, False])
def test_sync_loads_release_without_finished_recving(soft):
    """sync_loads: the lookup is not async; the pins and holds of the load are released when the step's output
    lists its load event (worker metadata), with the exclusive promote, and nothing is reported as received."""
    from vllm.v1.outputs import KVConnectorOutput
    s = Step(make_cfg(sync_loads=True, soft_exclusive=soft))
    s.end_step(True)
    r = s.request("r", WINDOW)
    s.put_on_cpu("r", WINDOW)
    cpu_blocks = [s.cpu.cached_block_hash_to_block.get_one_block(make_block_hash_with_group_id(h, 0))
                  for h in r.block_hashes]
    n, load_async = s.sm.get_num_new_matched_tokens(r, 0)
    assert n == WINDOW * 16 and load_async is False
    gpu_blocks = s.gpu.get_new_blocks(WINDOW)
    s.sm.update_state_after_alloc(r, types.SimpleNamespace(get_block_ids=lambda: ([b.block_id for b in gpu_blocks],)), n)
    so = types.SimpleNamespace(preempted_req_ids=set(), finished_req_ids=set(), num_scheduled_tokens={})
    meta = s.sm.build_connector_meta(so)
    assert meta.load_event >= 0 and len(meta.load_cpu_blocks) == WINDOW
    assert all(c.ref_cnt == 1 for c in cpu_blocks) and all(b.ref_cnt == 2 for b in gpu_blocks)
    out = KVConnectorOutput(kv_connector_worker_meta=kx.ExWorkerMeta(None, [meta.load_event]))
    s.sm.update_connector_output(out)
    assert out.finished_recving is None and out.kv_connector_worker_meta is None
    assert not s.sm._reqs_to_load and s.sm._ex_stats["sync_loads"] == 1
    assert all(c.ref_cnt == 0 for c in cpu_blocks) and all(b.ref_cnt == 1 for b in gpu_blocks)
    assert all((c.block_hash is not None) == soft for c in cpu_blocks)       # promote: kept (soft) or dropped
