"""CPU tests of kv_exclusive_sliding (sliding chunk KV with sources in the exclusive CPU tier): lookups over mixed
GPU/CPU sources with a real GPU and a real CPU BlockPool, async plans, pins and doomed blocks in both tiers
(including a block held by an in-flight lazy CPU store), no leaks after many relocations, the staging-area rounds
against a direct relocation, and the choice between the exact CPU-tier claim and the sliding claim.

usage: timeout 600 .venv/bin/python -m pytest common/vllm_ext/tests -q
"""
import types

import pytest
import torch

from test_sliding_kv import BS, D, NKV, THETA, U, W, Engine, Prompts, key   # sets CPU-only env, sys.path

import kv_exclusive_sliding as kxs  # noqa: E402
import sliding_kv as sk             # noqa: E402
from vllm.v1.core.block_pool import BlockPool   # noqa: E402


@pytest.fixture(scope="module")
def P():
    return Prompts()


class TierEngine(Engine):
    """Engine with the exclusive CPU tier's pool: demotions move a cached GPU block's hash to a CPU block."""

    def __init__(self, num_blocks=4000, num_cpu=4000):
        super().__init__(num_blocks)
        self.cpu = BlockPool(num_cpu, True, BS)
        self.planner = sk.SlidingPlanner(self.pool, BS, debug=True, cpu_pool=self.cpu)

    def gpu_block(self, h):
        return self.pool.cached_block_hash_to_block.get_one_block(key(h))

    def cpu_block(self, h):
        return self.cpu.cached_block_hash_to_block.get_one_block(key(h))

    def store(self, h, complete=True):
        """A lazy CPU store of the GPU block holding h: in flight (GPU block held) or completed (CPU copy, GPU
        block freed with its hash, as the lazy offloader does)."""
        g = self.gpu_block(h)
        if not complete:
            self.pool.touch([g])
            return g
        c = self.cpu.get_new_blocks(1)[0]
        self.cpu._insert_block_hash(key(h), c, num_tokens=BS)
        self.cpu.free_blocks([c])
        if g.ref_cnt:
            self.pool.free_blocks([g], evict_first=True)
        return c

    def demote(self, hashes):
        """Exclusive demotion: the CPU tier gets the copy, the GPU block is evicted."""
        for h in hashes:
            g = self.gpu_block(h)
            self.store(h)
            self.pool.evict_blocks({g.block_id})

    def admit_async(self, req, lay):
        """Admit a request whose claim has CPU sources: allocated, parked until load_done (blocks not cached)."""
        n_ext = self.planner.lookup(req.request_id, lay, req.num_tokens, 0, req.arrival_time)
        blocks = self.pool.get_new_blocks(-(-req.num_tokens // BS))
        req.num_computed_tokens = n_ext
        plan = self.planner.allocated(req.request_id, lay, req, [b.block_id for b in blocks], n_ext)
        self.live[req.request_id] = [req, lay, blocks]
        return n_ext, plan, self.planner.end_step()

    def load_done(self, rid):
        """The worker reported the async load; vLLM caches the loaded blocks and prefills the rest."""
        self.planner.load_finished([rid])
        meta = self.schedule(rid)
        self.run(meta, finishing=[rid])

    def cpu_hashed(self):
        return {b.block_id for b in self.cpu.blocks if b.block_hash is not None}


def test_mixed_sources_load_async_and_drop_both_tiers(P):
    e = TierEngine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    tail = r0.block_hashes[600:]                                  # evicted tail first, demoted to the CPU tier
    e.demote(tail)
    old_gpu = [e.gpu_block(h) for h in r0.block_hashes[:600]]
    old_cpu = [e.cpu_block(h) for h in tail]
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, plan, meta = e.admit_async(r1, lay1)
    assert n == lay1.header_len + 27 * U and plan.is_async
    (ld,) = meta.loads
    # every claimed token's source is the block holding its hash, in its tier
    got = {}
    for s, d, ln, dl, cpu in zip(ld.src, ld.dst, ld.lens, ld.deltas, ld.src_cpu):
        for i in range(ln):
            got[d + i] = (s + i, cpu)
    dst_blocks = [b.block_id for b in e.live["r1"][2]]
    for j, u in enumerate(lay1.units[:27]):
        o = lay0.units[j + 1]
        for t in (u.start, u.start + 300, u.end - 1):
            st = o.start + t - u.start
            h = r0.block_hashes[st // BS]
            tier, blk = ("c", e.cpu_block(h)) if st // BS >= 600 else ("g", e.gpu_block(h))
            assert got[dst_blocks[t // BS] * BS + t % BS] == (blk.block_id * BS + st % BS, int(tier == "c"))
    # until the worker reports the load: sources pinned in both tiers, destinations held, old window cached
    assert all(b.ref_cnt >= 1 for b in old_cpu) and any(b.ref_cnt >= 1 for b in old_gpu)
    assert all(b.ref_cnt == 2 for b in plan.dst_blocks)                   # the request's ref + the load's
    assert "r1" in e.planner.async_plans and not e.planner.fences
    assert e.planner.sessions[lay0.session_key][-1].ready(e.planner.done) == 0   # loading
    e.load_done("r1")
    assert not e.planner.pins and not e.planner.async_plans and not e.planner.doomed
    assert all(b.block_hash is None and b.ref_cnt == 0 for b in old_gpu + old_cpu)
    assert e.cpu_hashed() == set()
    assert e.hashed() == {e.gpu_block(h).block_id for h in r1.block_hashes}
    assert e.pool.get_num_free_blocks() == e.pool.num_gpu_blocks - 1
    assert e.cpu.get_num_free_blocks() == e.cpu.num_gpu_blocks - 1
    assert e.planner.stats["async_plans"] == 1 and e.planner.stats["cpu_source_blocks"] > 0


def test_gpu_only_sources_stay_sync(P):
    e = TierEngine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, plan = e.serve(r1, lay1)
    assert n > 0 and not plan.is_async and e.planner.stats["sync_plans"] == 1
    assert not e.planner.pins and not e.planner.doomed and e.cpu_hashed() == set()


def test_lazy_store_in_flight_is_doomed_then_both_copies_dropped(P):
    """A source block with an in-flight lazy CPU store must not be un-hashed (the store asserts the GPU hash when it
    completes): it is doomed; when the store completes, the GPU block and the store's new CPU copy are dropped."""
    e = TierEngine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    h = r0.block_hashes[0]                                         # the header block, a source
    g = e.store(h, complete=False)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, plan = e.serve(r1, lay1)
    assert n > 0 and g.block_hash is not None and g.ref_cnt == 1   # held by the store: kept, hashed
    assert h in e.planner.doomed and len(e.planner.doomed) == 1
    c = e.store(h)                                                 # the store completes
    assert e.cpu_block(h) is c
    e.run(e.planner.end_step())
    assert g.block_hash is None and c.block_hash is None and not e.planner.doomed
    assert e.planner.stats["dropped_cpu_blocks"] == 1


def test_no_leaks_after_many_tiered_relocations(P):
    e = TierEngine(num_blocks=3000, num_cpu=3000)
    lo, t = 0, 1.0
    for i, (s, demoted) in enumerate([(0, 0), (1, 0), (1, 1.0), (3, 0.5), (1, 0.2), (1, 1.0), (3, 0), (1, 0.7)]):
        lo += s
        r, lay = P.request(f"r{i}", "Camera smoke-0.", "v", lo, t)
        t += 1
        if i:
            prev = e.planner.sessions[lay.session_key][-1].block_hashes
            e.demote(prev[int(len(prev) * (1 - demoted)):])
        if i and demoted:
            n, plan, _ = e.admit_async(r, lay)
            assert n == 8 + (W - s) * U and plan.is_async
            e.load_done(r.request_id)
        else:
            n, plan = e.serve(r, lay)
            assert (n > 0) == (i > 0)
        p = e.planner
        assert not p.pins and not p.fences and not p.async_plans and not p.doomed and not p.pending
        assert e.hashed() == {e.gpu_block(h).block_id for h in r.block_hashes}
        assert e.cpu_hashed() == set()
        assert all(c == 0 for c in e.refs()[1:]) and all(b.ref_cnt == 0 for b in e.cpu.blocks[1:])
    assert e.planner.stats["plans"] == 7 and e.planner.stats["async_plans"] == 5


def test_staged_rounds_equal_direct_relocation(P):
    """The worker's async path on the CPU: CPU sources copied into a small staging area round by round (halves
    alternating) and relocated from there give the same KV as relocating from the sources directly."""
    e = TierEngine(num_blocks=2200, num_cpu=2200)
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    e.demote(r0.block_hashes[::3])                                 # a third of the blocks, interleaved
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, plan, meta = e.admit_async(r1, lay1)
    (ld,) = meta.loads
    torch.manual_seed(0)
    gpu = [torch.randn(2200, BS, NKV, 2 * D).to(torch.bfloat16).permute(0, 2, 1, 3) for _ in range(2)]
    cpu = [torch.randn(2200, BS, NKV, 2 * D).to(torch.bfloat16).permute(0, 2, 1, 3) for _ in range(2)]
    staging = list(range(2100, 2106))                              # 6 blocks: halves of 3, many rounds
    src, dst, cos, sin = sk.expand_load(ld, sk.rope_inv_freq(THETA, D))
    on_cpu = torch.repeat_interleave(torch.tensor(ld.src_cpu, dtype=torch.bool), torch.tensor(ld.lens))
    # reference: read each source from its own tier
    ref = [g.clone() for g in gpu]
    for r, c in zip(ref, cpu):
        k_g, v_g = r.transpose(1, 2).split(D, -1)
        k_c, v_c = c.transpose(1, 2).split(D, -1)
        k = torch.where(on_cpu[:, None, None], k_c[src // BS, src % BS].float(), k_g[src // BS, src % BS].float())
        v = torch.where(on_cpu[:, None, None], v_c[src // BS, src % BS], v_g[src // BS, src % BS])
        k_g[dst // BS, dst % BS] = sk.rotate_neox(k, cos[:, None], sin[:, None]).to(r.dtype)
        v_g[dst // BS, dst % BS] = v
    # staged, as the worker's _run does
    g = ~on_cpu
    sk.relocate(gpu, src[g], dst[g], cos[g], sin[g], D)
    rounds = 0
    for k, chunk, stage, sel, s in kxs.staged_chunks(src, on_cpu, staging, BS):
        assert set(stage.tolist()) <= set(staging[k * 3:k * 3 + 3])
        for gl, cl in zip(gpu, cpu):                               # the H2D block copy
            gl[stage] = cl[chunk]
        sk.relocate(gpu, s, dst[sel], cos[sel], sin[sel], D)
        rounds += 1
    assert rounds > 2
    keep = torch.ones(2200, dtype=torch.bool)
    keep[staging] = False                                          # staging content differs by design
    for a, b in zip(gpu, ref):
        assert torch.equal(a[keep], b[keep])


class FakeExclusive:
    """The exclusive tier's scheduler as the combined connector sees it."""

    def __init__(self, cpu_pool, claim):
        self.cpu_block_pool, self.fa_gidx, self.claim = cpu_pool, 0, claim
        self._pending_cpu_hits, self.freed, self.allocs, self._ex_local = {}, [], [], {}

    def bind_gpu_block_pool(self, pool):
        pass

    def _ex_lookup(self, request, n_local):
        if self.claim:
            self._pending_cpu_hits[request.request_id] = "pins"
        return self.claim, bool(self.claim)

    def _ex_release_hit(self, req_id):
        pending = self._pending_cpu_hits.pop(req_id, None)
        if pending is not None:
            self.freed.append(pending)

    def _ex_try_admit(self, req_id, n):
        return True

    def update_state_after_alloc(self, request, blocks, n_ext):
        self.allocs.append((request.request_id, n_ext))


@pytest.mark.parametrize("exact_claim,winner", [(15000, "exact"), (1000, "slide")])
def test_longer_claim_wins(P, exact_claim, winner):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.engine.arg_utils import EngineArgs
    cfg = EngineArgs(model="Qwen/Qwen3-VL-2B-Instruct", max_model_len=16384, block_size=BS,
                     enable_prefix_caching=True,
                     kv_transfer_config={"kv_connector": "SlidingChunkConnector",
                                         "kv_connector_module_path": "sliding_kv",
                                         "kv_role": "kv_both"}).create_engine_config()
    e = TierEngine()
    con = object.__new__(kxs.SimpleCPUOffloadConnector)
    con.scheduler_manager = FakeExclusive(e.cpu, exact_claim)
    con._sl = kxs._Sliding(cfg, KVConnectorRole.SCHEDULER, types.SimpleNamespace(kv_cache_groups=[object()]))
    con._choice, con._staging = {}, []
    con.bind_gpu_block_pool(e.pool)
    assert len(con._staging) == kxs.STAGING and all(e.pool.blocks[i].ref_cnt == 1 for i in con._staging)
    planner = con._sl._planner
    planner.debug = True
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.planner = planner                                            # serve r0 through the connector's planner
    e.serve(r0, lay0)
    e.demote(r0.block_hashes[700:])
    r1, _ = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, is_async = con.get_num_new_matched_tokens(r1, 0)
    slide_claim = 8 + 27 * U
    blocks = types.SimpleNamespace(get_block_ids=lambda: ([b.block_id for b in e.pool.get_new_blocks(966)],))
    con.update_state_after_alloc(r1, blocks, n)
    if winner == "exact":
        assert (n, is_async) == (exact_claim, True) and con._choice["r1"] == "exact"
        assert not planner.pending and not planner.pins and con.scheduler_manager.freed == []
        assert con.scheduler_manager.allocs == [("r1", exact_claim)] and not planner.scheduled
    else:
        assert (n, is_async) == (slide_claim, True) and con._choice["r1"] == "slide"
        assert con.scheduler_manager.freed == ["pins"] and "r1" not in con.scheduler_manager._pending_cpu_hits
        assert con.scheduler_manager.allocs == [("r1", 0)] and planner.scheduled[0].req_id == "r1"
    planner.end_step()


def test_sync_cpu_sourced_relocation_is_fenced_by_step(P):
    """sync_loads in kv_exclusive_sliding: a plan with CPU sources is a sync load (released on the step echo, no
    destination hold), still marked per run as CPU-sourced for the worker's staging rounds."""
    e = TierEngine()
    e.planner.sync_cpu_loads = True
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    e.demote(r0.block_hashes[500:])
    old_cpu = [e.cpu_block(h) for h in r0.block_hashes[500:]]
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, plan, meta = e.admit(r1, lay1)
    (ld,) = meta.loads
    assert n == 8 + 27 * U and not plan.is_async and not plan.dst_blocks and any(ld.src_cpu)
    assert e.planner.fences and not e.planner.async_plans and e.planner.stats["sync_cpu_plans"] == 1
    assert all(c.ref_cnt >= 1 for c in old_cpu if any(c is b for _, b in plan.src_blocks.values()))
    e.run(meta, finishing=["r1"])
    assert not e.planner.pins and not e.planner.fences and not e.planner.doomed
    assert e.cpu_hashed() == set() and all(c.ref_cnt == 0 for c in old_cpu)
