"""CPU tests of sliding_kv (design section 5, tests 1-4 and the review's b, c, d, f, g), plus the connector's
scheduler and worker sides together.

Prompts are built here in the serving layout (header, 28 video items with restarting timestamps, question) and hashed
with vLLM's own block hasher (mm hashes and cache salt included); one test checks the layout against vLLM's renderer
on real chunk files when they are available. The Engine class below stands in for vLLM's scheduler around a real
BlockPool: local prefix hits, allocation, caching of scheduled blocks, steps, worker reports, tail-first frees.

usage: timeout 600 .venv/bin/python -m pytest common/vllm_ext/tests -q
"""
import os
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""                       # CPU only
os.environ.setdefault("HF_HOME", os.path.expanduser("~/vlm-kv-data/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pytest        # noqa: E402
import torch         # noqa: E402

import sliding_kv as sk                                           # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name                # noqa: E402
from vllm.v1.core.block_pool import BlockPool                     # noqa: E402
from vllm.v1.core.kv_cache_utils import (get_request_block_hasher, init_none_hash,   # noqa: E402
                                         make_block_hash_with_group_id)
from vllm.v1.token_buffer import TokenBuffer                      # noqa: E402

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DATA = os.path.expanduser("~/vlm-kv-data/data")
BS, W, U, SPAN = 16, 28, 551, 151                                 # block size, window, unit tokens, unit positions
THETA, D, NKV = 5e6, 128, 8
SALT = "sliding_kv"
_hash_fn = get_hash_fn_by_name("sha256_cbor")
init_none_hash(_hash_fn)
HASHER = get_request_block_hasher(BS, _hash_fn)


# ---- prompts in the serving layout -----------------------------------------------------------------------------

class Prompts:
    def __init__(self):
        from transformers import AutoConfig, AutoTokenizer
        from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.cfg = AutoConfig.from_pretrained(MODEL)
        self.model_cls = Qwen3VLForConditionalGeneration
        self.vs, self.ve = self.cfg.vision_start_token_id, self.cfg.vision_end_token_id
        self.pad = self.cfg.video_token_id
        self.ts = [self.enc(f"<{t:.1f} seconds>") for t in (1, 5, 9, 13, 17, 21, 25, 29)]

    def enc(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def feature(self, off, length, mm_hash):
        return types.SimpleNamespace(modality="video", identifier=mm_hash,
                                     mm_position=types.SimpleNamespace(offset=off, length=length),
                                     data={"video_grid_thw": types.SimpleNamespace(data=torch.tensor([8, 12, 20]))})

    def make(self, header, video, lo, n=W, question="Is there a cup? Answer briefly.", names=None):
        """Token ids and features of header + chunks [lo, lo + n) of `video` + question; names maps a chunk
        index to its mm hash (default f"{video}-{k}")."""
        ids = self.enc(f"<|im_start|>user\n{header}")
        feats = []
        for k in range(lo, lo + n):
            ids.append(self.vs)
            off = len(ids)
            for ts in self.ts:
                ids += ts + [self.vs] + [self.pad] * 60 + [self.ve]
            feats.append(self.feature(off, len(ids) - off, (names or {}).get(k, f"{video}-{k}")))
            ids.append(self.ve)
        ids += self.enc(f"{question}<|im_end|>\n<|im_start|>assistant\n")
        return ids, feats

    def positions(self, ids, feats):
        return self.model_cls._get_mrope_input_positions(input_tokens=ids, mm_features=feats, config=self.cfg)[0].numpy()

    def layout(self, header, video, lo, salt=SALT, **kw):
        ids, feats = self.make(header, video, lo, **kw)
        return sk.build_layout(ids, feats, self.vs, self.ve, self.positions, salt), ids, feats

    def request(self, rid, header, video, lo, arrival, salt=SALT, **kw):
        """A stand-in for vllm.v1.request.Request with real block hashes, and its layout (None if not opted in)."""
        ids, feats = self.make(header, video, lo, **kw)
        r = types.SimpleNamespace(request_id=rid, prompt_token_ids=ids, mm_features=feats, cache_salt=salt,
                                  arrival_time=arrival, num_tokens=len(ids), skip_reading_external_kv=False,
                                  num_prompt_tokens=len(ids), num_computed_tokens=0, num_in_flight_tokens=0,
                                  block_hashes=[],
                                  _all_token_ids=TokenBuffer(ids), all_token_ids=ids, lora_request=None,
                                  prompt_embeds=None)
        r.block_hashes = HASHER(r)
        lay = sk.build_layout(ids, feats, self.vs, self.ve, self.positions, salt) if sk.opted_in(salt) else None
        return r, lay


@pytest.fixture(scope="module")
def P():
    return Prompts()


def key(h):
    return make_block_hash_with_group_id(h, 0)


class Engine:
    """Just enough of vLLM's scheduler around a real BlockPool."""

    def __init__(self, num_blocks=4000):
        self.pool = BlockPool(num_blocks, True, BS)
        self.planner = sk.SlidingPlanner(self.pool, BS, debug=True)
        self.live = {}                                            # rid -> [request, layout, blocks]

    def local_hit(self, req):
        """Longest cached prefix of the request's blocks, as vLLM's local lookup (keeps >= 1 token to compute)."""
        hit = []
        for h in req.block_hashes[:(req.num_tokens - 1) // BS]:
            b = self.pool.cached_block_hash_to_block.get_one_block(key(h))
            if b is None:
                break
            hit.append(b)
        return hit

    def admit(self, req, lay, budget=None, allocate=True):
        """One scheduler step admitting `req`: local hit, connector lookup, allocation, scheduling, build meta."""
        hit = self.local_hit(req)
        n_local = len(hit) * BS
        n_ext = self.planner.lookup(req.request_id, lay, req.num_tokens, n_local, req.arrival_time) if lay else 0
        if not allocate:
            return n_ext, None, self.planner.end_step()
        self.pool.touch(hit)
        blocks = hit + self.pool.get_new_blocks(-(-req.num_tokens // BS) - len(hit))
        req.num_computed_tokens = n_local + n_ext
        plan = self.planner.allocated(req.request_id, lay, req, [b.block_id for b in blocks], n_ext) if lay else None
        self.live[req.request_id] = [req, lay, blocks]
        return n_ext, plan, self.schedule(req.request_id, budget)

    def schedule(self, rid, budget=None):
        """Schedule up to `budget` prompt tokens of `rid` in a new step; cache the blocks they complete."""
        req, _, blocks = self.live[rid]
        n = min(budget or req.num_tokens, req.num_tokens - req.num_computed_tokens)
        req.num_computed_tokens += n
        req.num_in_flight_tokens += n
        for i in range(req.num_computed_tokens // BS):
            if blocks[i].block_hash is None:
                self.pool._insert_block_hash(key(req.block_hashes[i]), blocks[i], num_tokens=BS)
        return self.planner.end_step()

    def run(self, meta, finishing=()):
        """The worker ran the step; the scheduler processes its output (finished requests first, as vLLM does)."""
        for req, _, _ in self.live.values():
            req.num_in_flight_tokens = 0
        for rid in finishing:
            self.finish(rid)
        self.planner.processed(meta.step)

    def finish(self, rid):
        req, lay, blocks = self.live.pop(rid)
        if lay is not None:
            self.planner.finished(rid, lay, req)
        self.pool.free_blocks(reversed(blocks))

    def serve(self, req, lay, budget=None):
        """Admit, run every step, finish."""
        n_ext, plan, meta = self.admit(req, lay, budget)
        while req.num_computed_tokens < req.num_tokens:
            self.run(meta)
            meta = self.schedule(req.request_id, budget)
        self.run(meta, finishing=[req.request_id])
        return n_ext, plan

    def refs(self):
        return [b.ref_cnt for b in self.pool.blocks]

    def hashed(self):
        return {b.block_id for b in self.pool.blocks if b.block_hash is not None}


# ---- 1. rotation vs vLLM's MRotaryEmbedding ----------------------------------------------------------------------

def mrope(dtype):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    with set_current_vllm_config(VllmConfig()):
        return MRotaryEmbedding(D, D, 262144, THETA, True, dtype, mrope_section=[24, 20, 20], mrope_interleaved=True)


@pytest.mark.parametrize("s", [0, 1, 3, 27])
def test_rotation_matches_mrope(P, s):
    lay, ids, feats = P.layout("Camera smoke-0.", "v", 0)
    pos = torch.from_numpy(P.positions(ids, feats)).long()
    u = lay.units[27]
    p_old = pos[:, u.start:u.end]
    d = -SPAN * s
    torch.manual_seed(s)
    cos, sin = sk.rope_cos_sin(torch.tensor([d]), sk.rope_inv_freq(THETA, D))
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
        rope = mrope(dtype)
        k = torch.randn(u.end - u.start, NKV * D, dtype=dtype)
        q = torch.randn(u.end - u.start, 16 * D, dtype=dtype)
        _, k_old = rope.forward_native(p_old, q.clone(), k.clone())
        _, k_new = rope.forward_native(p_old + d, q.clone(), k.clone())
        rot = sk.rotate_neox(k_old.view(-1, NKV, D).float(), cos, sin).to(dtype).view(k_old.shape)
        if s == 0:
            assert torch.equal(rot, k_old)
        rel = ((rot.float() - k_new.float()).norm() / k_new.float().norm()).item()
        assert rel < tol, (dtype, s, rel)


def test_inv_freq_matches_vllm():
    assert torch.equal(sk.rope_inv_freq(THETA, D), mrope(torch.float32)._compute_inv_freq(THETA))


def test_drift_of_27_bf16_rotations():
    """(d) A chunk slid one step at a time is rotated up to 27 times, rounded to bf16 each time. Compare with one
    rotation by the total from the original key, and with the bf16 rounding of a single step."""
    torch.manual_seed(0)
    inv = sk.rope_inv_freq(THETA, D)
    k0 = mrope(torch.float32).forward_native(torch.full((3, 4096), 4085), torch.zeros(4096, 16 * D),
                                             torch.randn(4096, NKV * D))[1].view(-1, NKV, D).to(torch.bfloat16)
    c1, s1 = sk.rope_cos_sin(torch.tensor([-SPAN]), inv)
    k = k0
    for _ in range(27):
        k = sk.rotate_neox(k.float(), c1, s1).to(torch.bfloat16)
    c27, s27 = sk.rope_cos_sin(torch.tensor([-SPAN * 27]), inv)
    once = sk.rotate_neox(k0.float(), c27, s27)
    drift = ((k.float() - once).norm() / once.norm()).item()
    one_step = ((once.to(torch.bfloat16).float() - once).norm() / once.norm()).item()
    print(f"\n27 cumulative bf16 rotations vs one: rel {drift:.2e}; one bf16 rounding: {one_step:.2e}")
    assert drift < 12 * one_step and drift < 3e-2


# ---- 2. layout and planner on serving layouts --------------------------------------------------------------------

@pytest.mark.parametrize("header", ["Camera smoke-0.", "Camera lru-7.", "Camera sliding-123."])
def test_layout(P, header):
    lay, ids, feats = P.layout(header, "v", 5)
    h = len(P.enc(f"<|im_start|>user\n{header}"))
    assert lay.header_len == h and len(lay.units) == W
    for j, u in enumerate(lay.units):
        assert (u.start, u.end, u.pos_start) == (h + U * j, h + U * (j + 1), h + SPAN * j)
        assert u.sig == lay.units[0].sig                   # same ids and relative positions at every index
    assert sk.build_layout(ids, feats[:1], P.vs, P.ve, P.positions) is None          # one video item
    ids2 = list(ids)
    ids2[feats[3].mm_position.offset - 1] = P.pad                                     # no outer marker
    assert sk.build_layout(ids2, feats, P.vs, P.ve, P.positions) is None


@pytest.mark.skipif(not os.path.isdir(f"{DATA}/windows/rvs32"), reason="chunk files not available")
def test_layout_matches_vllm_renderer(P):
    """The prompts built here equal vLLM's renderer + processor output on real chunk files (3 chunks)."""
    import json
    from vllm.engine.arg_utils import EngineArgs
    from vllm.renderers.params import ChatParams
    from vllm.renderers.registry import renderer_from_config
    cfg = EngineArgs(model=MODEL, max_model_len=16384, block_size=16, allowed_local_media_path=f"{DATA}/windows",
                     limit_mm_per_prompt={"video": 32, "image": 0}, media_io_kwargs={"video": {"fps": 8}},
                     mm_processor_cache_gb=0).create_engine_config()
    r = renderer_from_config(cfg)
    o = sorted(json.load(open(f"{DATA}/windows/rvs_sessions.json")))[0]
    q = "Is there a cup? Answer briefly."
    content = [{"type": "text", "text": "Camera smoke-0."}]
    content += [{"type": "video_url", "video_url": {"url": f"file://{DATA}/windows/rvs32/{o}_{k}.mp4"}}
                for k in range(3)]
    content += [{"type": "text", "text": q}]
    _, prompt = r.render_messages([{"role": "user", "content": content}],
                                  ChatParams(mm_processor_kwargs={"fps": 0.5}, media_io_kwargs={"video": {"fps": 8}},
                                             chat_template_kwargs={"add_generation_prompt": True}))
    out = r._process_tokens(r.tokenize_prompt(prompt, r.default_chat_tok_params))
    ids, feats = P.make("Camera smoke-0.", o, 0, n=3, question=q)
    assert out["prompt_token_ids"] == ids
    assert [(p.offset, p.length) for p in out["mm_placeholders"]["video"]] == \
        [(f.mm_position.offset, f.mm_position.length) for f in feats]


def expected_sources(old_lay, new_lay, s, n_units):
    """dst token -> (src token, delta) for the header and the first n_units units of new_lay (old unit j + s)."""
    m = {t: (t, 0) for t in range(new_lay.header_len)}
    for j, u in enumerate(new_lay.units[:n_units]):
        o = old_lay.units[j + s]
        for t in range(u.start, u.end):
            m[t] = (o.start + t - u.start, u.pos_start - o.pos_start)
    return m


def check_loads(ld, want, old_blocks, new_blocks):
    got = {}
    for src, dst, n, d in zip(ld.src, ld.dst, ld.lens, ld.deltas):
        for i in range(n):
            got[dst + i] = (src + i, d)
    assert len(got) == len(want)
    for t, (st, d) in want.items():
        assert got[new_blocks[t // BS] * BS + t % BS] == (old_blocks[st // BS] * BS + st % BS, d)


@pytest.mark.parametrize("header", ["Camera smoke-0.", "Camera lru-7.", "Camera sliding-123."])
@pytest.mark.parametrize("s", [1, 2, 3, 7, 27])
def test_plan_maps_every_token(P, header, s):
    e = Engine()
    r0, lay0 = P.request("r0", header, "v", 10, 1.0)
    _, _, m0 = e.admit(r0, lay0)
    old_blocks = [b.block_id for b in e.live["r0"][2]]
    e.run(m0, finishing=["r0"])
    r1, lay1 = P.request("r1", header, "v", 10 + s, 2.0)
    n_ext, plan, meta = e.admit(r1, lay1)
    h = lay1.header_len
    assert n_ext == h + (W - s) * U == r1.mm_features[W - s].mm_position.offset - 1   # ends before the next item
    assert (plan.slide, plan.n_units, plan.stop) == (s, W - s, "new")
    assert set(meta.loads[0].deltas) <= {0, -SPAN * s}
    check_loads(meta.loads[0], expected_sources(lay0, lay1, s, W - s), old_blocks,
                [b.block_id for b in e.live["r1"][2]])


def test_local_hit_trims_the_claim(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n = e.planner.lookup("r1", lay1, r1.num_tokens, 32, 2.0)
    assert n == lay1.header_len + 27 * U - 32
    assert all(dst >= 32 for _, dst, _, _ in e.planner.pending["r1"].segments)
    e.planner.end_step()
    assert e.planner.lookup("r2", lay1, r1.num_tokens, lay1.header_len + 27 * U + 5, 2.0) == 0
    e.planner.end_step()


# ---- 3. gather-rotate-scatter on a paged cache with the FlashAttention view -------------------------------------

@pytest.mark.parametrize("kernel_block,tile", [(16, sk.TILE), (8, 1000)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_relocate_paged_cache(P, kernel_block, tile, dtype):
    e = Engine(num_blocks=2200)
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    _, _, m0 = e.admit(r0, lay0)
    old_blocks = [b.block_id for b in e.live["r0"][2]]
    e.run(m0, finishing=["r0"])
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 3, 2.0)
    n_ext, plan, meta = e.admit(r1, lay1)
    new_blocks = [b.block_id for b in e.live["r1"][2]]
    # Physical layout LBNHC: per layer (blocks, tokens, heads, 2D); the backend's logical view is (B, H, N, 2D).
    nb = e.pool.num_gpu_blocks * BS // kernel_block
    layers = [torch.zeros(nb, kernel_block, NKV, 2 * D, dtype=dtype).permute(0, 2, 1, 3) for _ in range(2)]
    rope = mrope(dtype)
    pos_old = torch.from_numpy(P.positions(r0.prompt_token_ids, r0.mm_features)).long()
    pos_new = torch.from_numpy(P.positions(r1.prompt_token_ids, r1.mm_features)).long()
    torch.manual_seed(0)
    n_old = r0.num_tokens
    pre_k = [torch.randn(n_old, NKV * D, dtype=dtype) for _ in layers]
    vals = [torch.randn(n_old, NKV, D, dtype=dtype) for _ in layers]

    def view(kv, slots):
        k, v = kv.transpose(1, 2).split(D, dim=-1)
        return k, v, slots // kernel_block, slots % kernel_block

    old_slots = torch.tensor([old_blocks[t // BS] * BS + t % BS for t in range(n_old)])
    for kv, pk, v in zip(layers, pre_k, vals):
        _, k_old = rope.forward_native(pos_old, torch.zeros(n_old, 16 * D, dtype=dtype), pk.clone())
        kview, vview, b, o = view(kv, old_slots)
        kview[b, o] = k_old.view(n_old, NKV, D)
        vview[b, o] = v
    before = [kv.clone() for kv in layers]
    src, dst, cos, sin = sk.expand_load(meta.loads[0], sk.rope_inv_freq(THETA, D))
    sk.relocate_torch(layers, src, dst, cos, sin, D, tile=tile)
    want = expected_sources(lay0, lay1, 3, W - 3)
    t_new = torch.tensor(sorted(want))
    t_src = torch.tensor([want[t][0] for t in sorted(want)])
    new_slots = torch.tensor([new_blocks[t // BS] * BS + t % BS for t in t_new.tolist()])
    tol = 1e-4 if dtype == torch.float32 else 1e-2
    for kv, kv0, pk, v in zip(layers, before, pre_k, vals):
        _, k_fresh = rope.forward_native(pos_new[:, t_new], torch.zeros(len(t_new), 16 * D, dtype=dtype),
                                         pk[t_src].clone())
        kview, vview, b, o = view(kv, new_slots)
        got = kview[b, o].float().reshape(len(t_new), -1)
        rel = ((got - k_fresh.float()).norm() / k_fresh.float().norm()).item()
        assert rel < tol, rel
        assert torch.equal(vview[b, o], v[t_src])                               # values bitwise
        touched = torch.zeros(kv.shape[0], kv.shape[2], dtype=torch.bool)
        touched[b, o] = True
        mask = ~touched[:, None, :, None].expand_as(kv)
        assert torch.equal(kv[mask], kv0[mask])                                 # nothing else written


# ---- 4. invariants on a real BlockPool --------------------------------------------------------------------------

def test_pins_fenced_until_processed_then_old_window_dropped(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    old = [e.pool.cached_block_hash_to_block.get_one_block(key(h)) for h in r0.block_hashes]
    base = e.refs()
    # allocation fails: nothing will read the sources, so the pins go at the end of the step
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, _, _ = e.admit(r1, lay1, allocate=False)
    assert n > 0 and e.refs() == base and not e.planner.pins
    # allocated: the pins outlive the step that carries the copy, until the worker reports it
    n, plan, meta = e.admit(r1, lay1)
    nxt = e.planner.end_step()                                    # a later step built before the report
    assert e.planner.pins and all(t == "g" and b.ref_cnt == 1 for t, b in plan.src_blocks.values())
    assert all(b.block_hash is not None for b in old)
    e.run(meta)
    assert not e.planner.pins and not e.planner.fences
    # every block of the old window (head unit 0 and the question too) is un-hashed and at the head of the free queue
    assert all(b.block_hash is None and b.ref_cnt == 0 for b in old)
    head, node = [], e.pool.free_block_queue.fake_free_list_head.next_free_block
    while node is not None and len(head) < len(old):
        head.append(node.block_id)
        node = node.next_free_block
    assert set(head) == {b.block_id for b in old}
    assert not e.planner.doomed
    e.run(nxt, finishing=["r1"])


def test_blocks_held_by_others_are_doomed_then_dropped(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    old = [e.pool.cached_block_hash_to_block.get_one_block(key(h)) for h in r0.block_hashes]
    e.pool.touch(old[:5])                                         # e.g. still read by another request
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    e.serve(r1, lay1)
    assert all(b.block_hash is not None and b.ref_cnt == 1 for b in old[:5])
    assert all(b.block_hash is None for b in old[5:])
    assert len(e.planner.doomed) == 5
    e.pool.free_blocks(old[:5])
    e.run(e.planner.end_step())
    assert all(b.block_hash is None and b.ref_cnt == 0 for b in old[:5]) and not e.planner.doomed


def test_evicted_sources_shorten_the_claim(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    u = lay0.units[20]                                            # evict one block inside old unit 20
    blk = e.pool.cached_block_hash_to_block.get_one_block(key(r0.block_hashes[(u.start + 100) // BS]))
    e.pool.evict_blocks({blk.block_id})
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)    # old unit 20 is new unit 19
    n, plan, _ = e.admit(r1, lay1)
    assert n == lay1.units[19].start and plan.stop == "evicted" and plan.n_units == 19


def test_no_entry_cold_and_other_session(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    assert e.serve(r0, lay0)[0] == 0
    rb, lay_b = P.request("rb", "Camera smoke-1.", "v", 1, 2.0)   # same video, other session
    assert e.serve(rb, lay_b)[0] == 0
    assert e.planner.stats["no_entry"] == 2


def test_unsalted_requests_never_relocate_or_hit_relocated_blocks(P):
    """(b) Exact requests (no salt), e.g. an anchored client and its re-anchor, are not opted in, and their block
    hashes differ from the salted ones from the first block on, so they cannot hit relocated KV."""
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    assert e.serve(r1, lay1)[0] > 0                               # relocated: approximate KV, salted hashes
    exact, lay_x = P.request("x", "Camera smoke-0.", "v", 1, 3.0, salt=None)
    assert lay_x is None and not sk.opted_in(None) and not sk.opted_in("other")
    assert all(a != b for a, b in zip(exact.block_hashes, r1.block_hashes))
    assert e.local_hit(exact) == []
    reanchor, lay_a = P.request("a", "Camera smoke-0.", "v", 1, 4.0, salt=None, n=W + 2)
    assert lay_a is None and e.local_hit(reanchor) == []


def test_block_accounting_after_many_relocations(P):
    """(c) After N relocations (slides of 1 and 3), only the newest window stays cached: no leaked pins, fences,
    doomed hashes or blocks."""
    e = Engine(num_blocks=3000)
    lo, t = 0, 1.0
    for i, s in enumerate([0, 1, 1, 3, 1, 3, 1, 1, 3, 1, 1, 1]):
        lo += s
        r, lay = P.request(f"r{i}", "Camera smoke-0.", "v", lo, t)
        n, _ = e.serve(r, lay, budget=4096)
        assert (n > 0) == (i > 0)
        t += 1
        assert not e.planner.pins and not e.planner.fences and not e.planner.doomed and not e.planner.pending
        assert e.pool.get_num_free_blocks() == e.pool.num_gpu_blocks - 1
        newest = {e.pool.cached_block_hash_to_block.get_one_block(key(h)).block_id for h in r.block_hashes}
        assert e.hashed() == newest
        assert all(c == 0 for c in e.refs()[1:])
    assert e.planner.stats["plans"] == 11 and e.planner.stats["dropped_blocks"] == 11 * len(r.block_hashes)


def test_duplicate_chunks_map_by_index(P):
    """(f) Identical chunks (same mm hash) at several places in a window: units are matched as old j + s, never by
    mm hash alone."""
    names = {3: "dup", 10: "dup", 17: "dup"}
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0, names=names)
    _, _, m0 = e.admit(r0, lay0)
    old_blocks = [b.block_id for b in e.live["r0"][2]]
    e.run(m0, finishing=["r0"])
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 3, 2.0, names=names)    # first unit is a duplicate
    n, plan, meta = e.admit(r1, lay1)
    assert plan.slide == 3 and plan.n_units == W - 3 and n == lay1.units[W - 3].start
    check_loads(meta.loads[0], expected_sources(lay0, lay1, 3, W - 3), old_blocks,
                [b.block_id for b in e.live["r1"][2]])


def test_tail_prefill_over_several_steps(P):
    """(g) A relocated request whose tail is prefilled over several steps (small token budget): a later question of
    the session uses the previous entry while the newest has written nothing, then the newest's units as the steps
    that wrote them are processed."""
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n1, _, meta = e.admit(r1, lay1, budget=200)                  # tail of 569 tokens: 3 steps
    r2, lay2 = P.request("r2", "Camera smoke-0.", "v", 2, 3.0)
    n2 = e.planner.lookup("r2", lay2, r2.num_tokens, 0, 3.0)    # r1's copy not processed: fall back to r0
    plan = e.planner.pending["r2"]
    assert plan.entry.req_id == "r0" and plan.slide == 2 and n2 == lay2.header_len + 26 * U
    e.planner.end_step()                                          # r2 not allocated in this step
    e.run(meta)                                                   # r1's copy processed: r0's window dropped
    assert [x.req_id for x in e.planner.sessions[lay0.session_key]] == ["r1"]
    n2 = e.planner.lookup("r2", lay2, r2.num_tokens, 0, 3.0)
    plan = e.planner.pending["r2"]
    assert plan.entry.req_id == "r1" and n2 == lay2.units[26].start and plan.stop == "not_ready"   # r1's unit 27
    e.planner.end_step()
    for _ in range(2):
        e.run(e.schedule("r1", 200))
    assert r1.num_computed_tokens == r1.num_tokens
    n2, plan, meta = e.admit(r2, lay2)                            # r1 still running, all written: full claim
    assert n2 == lay2.header_len + 27 * U and plan.entry.req_id == "r1"
    e.run(meta)
    old1 = [e.pool.cached_block_hash_to_block.get_one_block(key(h)) for h in r1.block_hashes]
    assert all(b is not None and b.ref_cnt >= 1 for b in old1)   # held by r1: doomed, not dropped
    assert len(e.planner.doomed) == len(r1.block_hashes)
    e.finish("r1")
    e.run(e.planner.end_step(), finishing=["r2"])
    assert not e.planner.doomed and all(b.block_hash is None for b in old1)
    assert e.pool.get_num_free_blocks() == e.pool.num_gpu_blocks - 1


def test_newest_entries_kept(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    r2, lay2 = P.request("r2", "Camera smoke-0.", "v", 2, 3.0)
    _, _, m2 = e.admit(r2, lay2)
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)    # older, allocated later
    _, _, m1 = e.admit(r1, lay1)
    e.run(m2)
    e.run(m1, finishing=["r1", "r2"])
    entries = e.planner.sessions[lay0.session_key]
    assert [x.req_id for x in entries] == ["r1", "r2"] and all(x.request is None for x in entries)
    old, _ = P.request("old", "Camera smoke-0.", "v", 0, 0.5)    # older than both kept entries
    e.planner.register("old", lay0, old)
    assert [x.req_id for x in entries] == ["r1", "r2"] and e.planner.stats["stale_register"] == 1


@pytest.mark.parametrize("sessions,windows,relocates", [(6, 2.5, False), (3, 5.0, True)])
def test_eviction_between_a_sessions_requests(P, sessions, windows, relocates):
    """The stress run's 0 relocations: with 6 sessions taking turns on a pool of 2.5 windows, each session's
    previous window is evicted (tail first, the header last) before its next request: every lookup reports
    header_evicted. With 3 sessions on 5 windows the windows survive and relocate."""
    e = Engine(num_blocks=int(windows * 15453 / BS) + 1)
    lo = [0] * sessions
    t = 1.0
    claims = []
    for rnd in range(4):
        for c in range(sessions):
            r, lay = P.request(f"s{c}-{rnd}", f"Camera stress-{c}.", "v", lo[c], t)
            n = e.serve(r, lay)[0]
            claims.append(n if rnd else None)
            lo[c] += 1
            t += 1
    claims = [x for x in claims if x is not None]
    if relocates:
        assert all(x == 8 + 27 * U for x in claims) and e.planner.stats["plans"] == len(claims)
    else:
        assert claims == [0] * len(claims) and e.planner.stats["header_evicted"] == len(claims)


def test_release_on_finish_while_pending(P):
    e = Engine()
    r0, lay0 = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(r0, lay0)
    base = e.refs()
    r1, lay1 = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    assert e.planner.lookup("r1", lay1, r1.num_tokens, 0, 2.0) > 0
    e.planner.finished("r1", lay1, r1)                            # aborted before allocation
    assert e.refs() == base and not e.planner.pins


# ---- the connector class: scheduler and worker sides on CPU -----------------------------------------------------

@pytest.fixture(scope="module")
def vllm_config():
    from vllm.engine.arg_utils import EngineArgs
    return EngineArgs(model=MODEL, max_model_len=16384, block_size=BS, enable_prefix_caching=True,
                      kv_transfer_config={"kv_connector": "SlidingChunkConnector",
                                          "kv_connector_module_path": "sliding_kv",
                                          "kv_role": "kv_both"}).create_engine_config()


def test_connector_end_to_end_cpu(P, vllm_config):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.outputs import KVConnectorOutput
    kcc = types.SimpleNamespace(kv_cache_groups=[object()])
    sched = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.SCHEDULER, kcc)
    worker = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.WORKER, kcc)
    pool = BlockPool(2200, True, BS)
    sched.bind_gpu_block_pool(pool)
    sched._planner.debug = True
    caches = {f"l{i}": torch.zeros(2200, BS, NKV, 2 * D, dtype=torch.bfloat16).permute(0, 2, 1, 3) for i in range(2)}
    worker.register_kv_caches(caches)
    torch.manual_seed(0)
    for kv in caches.values():
        kv.normal_()

    def step(req):
        n, is_async = sched.get_num_new_matched_tokens(req, 0)
        blocks = pool.get_new_blocks(-(-req.num_tokens // BS))
        for b, h in zip(blocks, req.block_hashes):
            pool._insert_block_hash(key(h), b, num_tokens=BS)
        req.num_computed_tokens = req.num_tokens
        ids = [b.block_id for b in blocks]
        sched.update_state_after_alloc(req, types.SimpleNamespace(get_block_ids=lambda: (ids,)), n)
        meta = sched.build_connector_meta(None)
        worker.bind_connector_metadata(meta)                     # the worker's step
        worker.start_load_kv(None)
        worker.wait_for_save()
        out = KVConnectorOutput(kv_connector_worker_meta=worker.build_connector_worker_meta())
        worker.clear_connector_metadata()
        return n, is_async, meta, blocks, out

    r0, _ = P.request("r0", "Camera smoke-0.", "v", 0, 1.0)
    n, is_async, meta, b0, out = step(r0)
    assert (n, is_async, meta.loads) == (0, False, [])
    sched.update_connector_output(out)
    sched.request_finished(r0, [b.block_id for b in b0])
    pool.free_blocks(reversed(b0))
    before = {k: v.clone() for k, v in caches.items()}
    r1, _ = P.request("r1", "Camera smoke-0.", "v", 1, 2.0)
    n, is_async, meta, b1, out = step(r1)
    assert n == 8 + 27 * U and not is_async and len(meta.loads) == 1
    assert sched._planner.pins                                    # held until the worker's report is processed
    sched.update_connector_output(out)
    assert not sched._planner.pins and not sched._planner.fences
    t_new, t_old = 8 + 5 * U + 40, 8 + 6 * U + 40                 # a token of new unit 5 (old unit 6)
    sn = b1[t_new // BS].block_id * BS + t_new % BS
    so = b0[t_old // BS].block_id * BS + t_old % BS
    cos, sin = sk.rope_cos_sin(torch.tensor([-SPAN]), sk.rope_inv_freq(THETA, D))
    for name, kv in caches.items():
        after, prev = kv.transpose(1, 2), before[name].transpose(1, 2)
        k_want = sk.rotate_neox(prev[so // BS, so % BS, :, :D].float(), cos, sin).to(torch.bfloat16)
        assert torch.equal(after[sn // BS, sn % BS, :, :D], k_want)
        assert torch.equal(after[sn // BS, sn % BS, :, D:], prev[so // BS, so % BS, :, D:])
    assert worker._wstats["requests"] == 1 and worker._wstats["tokens"] == n
    assert sched._planner.stats["plans"] == 1 and sched._planner.stats["claimed_tokens"] == n
    # not opted in: no lookup, no index entry
    x, _ = P.request("x", "Camera smoke-0.", "v", 2, 3.0, salt=None)
    assert sched.get_num_new_matched_tokens(x, 0) == (0, False) and sched._layouts["x"] is None


class Manager:
    """Stand-in for vLLM's KVCacheManager as the connector sees it: the block pool and each request's blocks."""

    def __init__(self, pool):
        self.block_pool = pool
        self.ids = {}

    def get_block_ids(self, request_id):
        return (self.ids[request_id],)


def test_test_hooks_cpu(P, vllm_config, tmp_path, monkeypatch):
    """The GPU tests' hooks: block-size check, "#" sessions (delta-0 relocation), KV dumps, the debug checksum."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.outputs import KVConnectorOutput
    for name, val in (("TEST_HOOKS", True), ("DEBUG", True), ("DUMP_DIR", str(tmp_path)), ("DUMP_LAYERS", [0, 1])):
        monkeypatch.setattr(sk, name, val)
    kcc = types.SimpleNamespace(kv_cache_groups=[object()])
    sched = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.SCHEDULER, kcc)
    worker = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.WORKER, kcc)
    pool = BlockPool(2200, True, BS)
    mgr = Manager(pool)
    sched.bind_kv_cache_manager(mgr)
    with pytest.raises(AssertionError, match="tokens per block"):
        worker.register_kv_caches({"model.layers.0.self_attn.attn":
                                   torch.zeros(4400, 8, NKV, 2 * D, dtype=torch.bfloat16).permute(0, 2, 1, 3)})
    caches = {f"model.layers.{i}.self_attn.attn": torch.randn(2200, BS, NKV, 2 * D).to(torch.bfloat16).permute(0, 2, 1, 3)
              for i in range(2)}
    worker.register_kv_caches(caches)

    def step(req, finished=()):
        n, _ = sched.get_num_new_matched_tokens(req, 0)
        blocks = pool.get_new_blocks(-(-req.num_tokens // BS))
        for b, h in zip(blocks, req.block_hashes):
            pool._insert_block_hash(key(h), b, num_tokens=BS)
        req.num_computed_tokens = n
        ids = [b.block_id for b in blocks]
        mgr.ids[req.request_id] = ids
        sched.update_state_after_alloc(req, types.SimpleNamespace(get_block_ids=lambda: (ids,)), n)
        so = types.SimpleNamespace(num_scheduled_tokens={req.request_id: req.num_tokens - n},
                                   finished_req_ids=set(finished), preempted_req_ids=None)
        meta = sched.build_connector_meta(so)
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(None, scheduler_output=so)
        worker.wait_for_save()
        out = KVConnectorOutput(kv_connector_worker_meta=worker.build_connector_worker_meta())
        worker.clear_connector_metadata()
        sched.update_connector_output(out)
        req.num_computed_tokens = req.num_tokens
        sched.request_finished(req, ids)
        pool.free_blocks(reversed(blocks))
        return n, blocks

    a, _ = P.request("a", "Camera smoke-0.", "v", 0, 1.0, salt="sliding_kv-dump#a")
    b, _ = P.request("b", "Camera smoke-0.", "v", 0, 2.0, salt="sliding_kv-dump#b")
    assert a.block_hashes[0] != b.block_hashes[0]                 # two namespaces ...
    assert step(a)[0] == 0
    n, b_blocks = step(b)
    assert n == 8 + W * U                                          # ... one session: relocated with delta 0
    da, db = (torch.load(tmp_path / f) for f in ("sliding_kv-dump#a-0.pt", "sliding_kv-dump#b-0.pt"))
    assert da["n"] == a.num_tokens and set(da["k"]) == {0, 1}
    for x in ("k", "v"):
        for li in (0, 1):
            assert torch.equal(da[x][li][:n], db[x][li][:n])
    # the checksum of b's copy is verified at the next step; tamper with one copied slot to see it caught
    slot = b_blocks[0].block_id * BS + 3
    for kv in caches.values():
        kv.transpose(1, 2)[slot // BS, slot % BS] += 1
    c, _ = P.request("c", "Camera smoke-1.", "v", 0, 3.0)
    _, c_blocks = step(c)
    assert worker._wstats["checksums"] == 1 and worker._wstats["checksum_mismatch"] == 1
    monkeypatch.setattr(sk, "NO_ROTATE", True)                      # negative control: copy without rotating
    d, _ = P.request("d", "Camera smoke-1.", "v", 1, 4.0)
    n, d_blocks = step(d)
    t_new, t_old = 8 + 5 * U + 40, 8 + 6 * U + 40
    sn = d_blocks[t_new // BS].block_id * BS + t_new % BS
    so = c_blocks[t_old // BS].block_id * BS + t_old % BS
    kv = caches["model.layers.0.self_attn.attn"].transpose(1, 2)
    assert n > 0 and torch.equal(kv[sn // BS, sn % BS], kv[so // BS, so % BS])


def test_dump_after_chunked_prefill(P, vllm_config, tmp_path, monkeypatch):
    """The GPU run's crash: a cold 15.4K-token prompt is prefilled in two 8192-token steps, so its first allocation
    holds only the first step's blocks. The dump must use the blocks the request has when its prefill ends, and a
    failing test hook must log, not raise."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    for name, val in (("DUMP_DIR", str(tmp_path)), ("DUMP_LAYERS", [0])):
        monkeypatch.setattr(sk, name, val)
    kcc = types.SimpleNamespace(kv_cache_groups=[object()])
    sched = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.SCHEDULER, kcc)
    worker = sk.SlidingChunkConnector(vllm_config, KVConnectorRole.WORKER, kcc)
    pool = BlockPool(2200, True, BS)
    mgr = Manager(pool)
    sched.bind_kv_cache_manager(mgr)
    caches = {"model.layers.0.self_attn.attn": torch.randn(2200, BS, NKV, 2 * D).to(torch.bfloat16).permute(0, 2, 1, 3)}
    worker.register_kv_caches(caches)

    def step(req, n_sched):
        so = types.SimpleNamespace(num_scheduled_tokens={req.request_id: n_sched}, finished_req_ids=set(),
                                   preempted_req_ids=None)
        meta = sched.build_connector_meta(so)
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(None, scheduler_output=so)
        worker.wait_for_save()
        worker.clear_connector_metadata()
        req.num_computed_tokens += n_sched
        return meta

    for rid, short in (("a", False), ("b", True)):
        r, _ = P.request(rid, "Camera smoke-0.", "v", 0, 1.0, salt="sliding_kv-dump")
        assert sched.get_num_new_matched_tokens(r, 0) == (0, False)
        first = pool.get_new_blocks(8192 // BS)                  # step 1 allocates blocks for 8192 tokens only
        mgr.ids[rid] = [b.block_id for b in first]
        sched.update_state_after_alloc(r, types.SimpleNamespace(get_block_ids=lambda: (mgr.ids[rid],)), 0)
        assert step(r, 8192).dumps == []
        rest = pool.get_new_blocks(-(-r.num_tokens // BS) - len(first))   # step 2: the rest
        mgr.ids[rid] = [b.block_id for b in first + rest] if not short else mgr.ids[rid] + [rest[0].block_id]
        meta = step(r, r.num_tokens - 8192)                     # prefill ends: dump (or, if short, log and skip)
        sched.request_finished(r, mgr.ids[rid])
        pool.free_blocks(first + rest)
        if short:
            assert meta.dumps == [] and not (tmp_path / "sliding_kv-dump-1.pt").exists()
        else:
            (name, ids, n), = meta.dumps
            assert n == r.num_tokens and len(ids) == -(-n // BS)
            d = torch.load(tmp_path / "sliding_kv-dump-0.pt")
            kv = caches["model.layers.0.self_attn.attn"].transpose(1, 2)
            t = 9000                                             # a token of the second prefill step
            slot = ids[t // BS] * BS + t % BS
            assert torch.equal(d["k"][0][t], kv[slot // BS, slot % BS, :, :D])
    # a dump that fails in the worker is logged, not raised
    monkeypatch.setattr(sk, "DUMP_LAYERS", [5])                  # no such layer
    worker.bind_connector_metadata(sk.SlidingMeta(99, [], [("x", ids, n)]))
    worker.wait_for_save()
    worker.clear_connector_metadata()


def test_same_window_entries_all_dropped(P):
    """Two entries for the same window (a stock prefix hit after a cold request): relocating from the newest drops
    both, so no stale copy of the old window stays cached."""
    e = Engine()
    a, lay = P.request("a", "Camera smoke-0.", "v", 0, 1.0)
    e.serve(a, lay)
    c, _ = P.request("c", "Camera smoke-0.", "v", 0, 2.0)
    assert e.serve(c, lay)[0] == 0                                # the same prompt: a stock prefix hit on a's blocks
    assert [x.req_id for x in e.planner.sessions[lay.session_key]] == ["a", "c"]
    old = {e.pool.cached_block_hash_to_block.get_one_block(key(h)).block_id for h in a.block_hashes + c.block_hashes}
    b, lay_b = P.request("b", "Camera smoke-0.", "v", 1, 3.0)
    n, plan = e.serve(b, lay_b)
    assert n > 0 and plan.entry.req_id == "c"
    assert [x.req_id for x in e.planner.sessions[lay.session_key]] == ["b"]
    assert not old & e.hashed() and not e.planner.doomed
