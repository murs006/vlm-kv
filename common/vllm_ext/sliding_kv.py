"""Sliding chunk KV for vLLM 0.34: reuse each video chunk's KV after a session's window slides, keys rotated to the
chunk's new position. Design and file:line references: sliding_design.md (next to this file).

Workload: a sliding-window client (replay.py --sliding) sends a per-session text header, then the last 28 video chunks
as separate video items, then a question. When the window slides by s chunks, stock prefix caching misses everything
after the header (block hashes are chained over the prefix), so the whole window is recomputed. Here each chunk is a
"unit" of tokens (<|vision_start|> + the item's placeholder + <|vision_end|>; 551 tokens for 32 s at 0.5 fps,
320x192). A unit has the same token ids at every position and its MRoPE positions all move by the same amount in t, h
and w, so moving it by d positions is a plain NeoX RoPE rotation of its keys by d (values are unchanged). What is
approximate is the content: a reused unit's KV was computed with older chunks in context.

Opt-in: only requests whose cache_salt starts with "sliding_kv" (e.g. "cache_salt": "sliding_kv" in the chat request)
are relocated or indexed. The salt is part of vLLM's block hashes, so relocated (approximate) KV and everything computed
on top of it live in their own prefix-cache namespace: an exact (unsalted) request, e.g. an anchored client, can never
hit them, and is never relocated. A session must use the same salt on every request.

How (scheduler side):
  index      when a request is allocated, the connector records it as one of its session's two newest requests
             (session = hash of the header token ids and the salt): per unit, by index, its mm hash, token offset,
             start position and a signature of its token ids and relative positions; plus the request's block
             hashes. A unit is usable as a source only once the step that wrote it has been processed
             (num_computed - num_in_flight tokens), so while the newest request is in flight the one before it
             still serves. A lookup that claims nothing is logged once per request with its reason.
  lookup     get_num_new_matched_tokens matches the new request's units to the indexed request's units j + s for
             one slide s (never by mm hash alone: identical chunks would alias) and claims the header plus the
             longest run whose source blocks are still in the GPU prefix cache (found by hash, so evicted blocks are
             never read). The claim ends at a unit boundary, before the next item, so claimed items are not encoded
             and only the new chunk(s) and the question are prefilled. Source blocks are pinned.
  plan       update_state_after_alloc maps each claimed token to (source slot, destination slot, delta) runs, split
             at the 16-token block boundaries of either side (units are not block-aligned).
  fence      build_connector_meta sends the runs to the worker with a step number. The pins are released, and every
             block of the old window (sources, slid-out units, question) is un-hashed and freed to the head of the
             free queue, only when the worker reports (through its connector output) that it ran that step, as vLLM
             defers its own frees under async scheduling. Blocks someone else still holds are "doomed": dropped once
             their last holder lets go. One copy of each chunk is kept, as in the simulator.
Worker side: before the forward (a sync load), for every layer and in tiles of TILE tokens: gather the source slots,
rotate the keys in fp32 by the delta (inv_freq exactly as vLLM's rotary embedding), cast back, scatter keys and values
into the destination slots.

Load it with
  --kv-transfer-config '{"kv_connector":"SlidingChunkConnector","kv_connector_module_path":"sliding_kv",
                         "kv_role":"kv_both"}'
with common/vllm_ext on PYTHONPATH (serve.sh does this), prefix caching on, and the FLASH_ATTN backend (checked).
Only Qwen3-VL-style models (static _get_mrope_input_positions, interleaved MRoPE, full rotary dim) are supported;
other opted-in requests (images, a single video, text between items) are left to vLLM.

Claimed tokens are counted by vLLM as external prefix-cache hits (vllm:external_prefix_cache_hits, separate from
vllm:prefix_cache_hits) and in this module's counters, logged every SLIDING_KV_LOG_S seconds (default 30) as
"sliding_kv: ..."; with SLIDING_KV_LOG_REQUESTS=1 (default) each plan and each request's copy time is logged too.
SLIDING_KV_DEBUG=1 checks pin and refcount invariants on every step, and that the layer-0 KV written by each copy is
unchanged one step later (a checksum; logged as "checksum mismatch"); slow, for tests and smoke runs.

Test hooks (experiments/kv_serve/sliding_tests), off unless set:
  SLIDING_KV_TEST_HOOKS=1     the session key uses the cache salt only up to "#", so "sliding_kv-x#a" and
                              "sliding_kv-x#b" are one session in two prefix-cache namespaces (relocation with
                              delta 0); SLIDING_KV_TEST_NO_ROTATE=1 then copies without rotating (a negative control)
  SLIDING_KV_DUMP=<dir>       for requests whose salt contains "dump": save the KV of their prompt tokens in the layers
                              SLIDING_KV_DUMP_LAYERS (default "0") to <dir>/<salt>-<n>.pt when their prefill ends
                              (n counts the salt's requests in allocation order)
"""
import hashlib
import os
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (KVConnectorBase_V1, KVConnectorMetadata,
                                                               KVConnectorRole, KVConnectorWorkerMetadata)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_block_hash, make_block_hash_with_group_id

logger = init_logger("vllm.ext." + __name__)   # under vllm.*: only that tree has a handler

DEBUG = os.environ.get("SLIDING_KV_DEBUG", "0") == "1"
LOG_REQUESTS = os.environ.get("SLIDING_KV_LOG_REQUESTS", "1") == "1"
TEST_HOOKS = os.environ.get("SLIDING_KV_TEST_HOOKS", "0") == "1"
NO_ROTATE = TEST_HOOKS and os.environ.get("SLIDING_KV_TEST_NO_ROTATE", "0") == "1"
DUMP_DIR = os.environ.get("SLIDING_KV_DUMP", "")
DUMP_LAYERS = [int(x) for x in os.environ.get("SLIDING_KV_DUMP_LAYERS", "0").split(",")]
SALT_PREFIX = "sliding_kv"
KEEP = 2              # index entries per session: the newest, and the one before (usable while the newest is in flight)
RETRY_OLDER = {"not_ready", "header_not_ready", "evicted", "header_evicted", "header_differs"}   # see lookup()
TILE = 2048           # tokens per gather/rotate/scatter: bounds the fp32 temporaries (8 MB for 8 x 128 heads)
FUSED = os.environ.get("SLIDING_KV_FUSED", "1") == "1"   # relocate with the fused Triton kernel (reloc_triton.py)
PINNED = os.environ.get("SLIDING_KV_PINNED", "1") == "1"  # index copies from pinned memory, non-blocking


# ---- rotation ----------------------------------------------------------------------------------------------------

def rope_inv_freq(theta: float, rotary_dim: int) -> torch.Tensor:
    """Inverse frequencies exactly as vLLM computes them (rotary_embedding/base.py _compute_inv_freq), fp32."""
    return 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))


def rope_cos_sin(deltas: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of delta * inv_freq, (len(deltas), rotary_dim / 2), angles in fp64, returned in fp32."""
    ang = deltas.double()[:, None] * inv_freq.double()[None, :]
    return ang.cos().float(), ang.sin().float()


def rotate_neox(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """NeoX RoPE rotation of fp32 keys (..., D) over the full head dim: pairs (i, i + D/2) by angle i."""
    half = k.shape[-1] // 2
    k1, k2 = k[..., :half], k[..., half:]
    return torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)


def relocate(kv_caches, src_slots: torch.Tensor, dst_slots: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
             head_size: int) -> None:
    """Copy the KV of src_slots to dst_slots in every layer, keys rotated by (cos, sin) per token (T, D/2): the
    fused Triton kernel (reloc_triton.py, one launch per layer) on CUDA, else relocate_torch (same semantics)."""
    if FUSED and kv_caches and kv_caches[0].is_cuda:
        from reloc_triton import relocate_fused
        relocate_fused(kv_caches, src_slots, dst_slots, cos, sin, head_size)
    else:
        relocate_torch(kv_caches, src_slots, dst_slots, cos, sin, head_size)


def to_device(x: torch.Tensor, dev) -> torch.Tensor:
    """Host-to-device copy that never blocks the CPU: from pinned memory, non_blocking (a plain .to() from pageable
    memory synchronizes the current stream, i.e. waits for the previous forward)."""
    return x.pin_memory().to(dev, non_blocking=True) if PINNED and dev.type == "cuda" else x.to(dev)


def relocate_torch(kv_caches, src_slots: torch.Tensor, dst_slots: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   head_size: int, tile: int = TILE) -> None:
    """Reference implementation of relocate in PyTorch indexing ops (about 10 small kernels per layer and tile).

    Each layer's cache is the attention backend's logical view (blocks, kv heads, tokens per block, 2 * head_size),
    keys then values in the last dim, split as FlashAttention does (flash_attn.py: kv.transpose(1, 2).split(D)).
    Indexing (block, offset) works for any physical stride order; slots are block_id * block_size + offset with the
    view's own tokens per block (which may be a kernel block smaller than the scheduler's block). Sources and
    destinations must not overlap (the planner guarantees it).
    """
    for kv in kv_caches:
        n = kv.shape[2]
        k_view, v_view = kv.transpose(1, 2).split(head_size, dim=-1)        # (blocks, n, heads, D) each
        for a in range(0, len(src_slots), tile):
            s, d = src_slots[a:a + tile], dst_slots[a:a + tile]
            sb, so, db, do = s // n, s % n, d // n, d % n
            k = rotate_neox(k_view[sb, so].float(), cos[a:a + tile, None, :], sin[a:a + tile, None, :])
            k_view[db, do] = k.to(kv.dtype)
            v_view[db, do] = v_view[sb, so]


def expand_load(ld, inv_freq: torch.Tensor):
    """Per-token source slots, destination slots, cos and sin (CPU tensors) of a request's runs."""
    lens = torch.tensor(ld.lens, dtype=torch.int64)
    within = torch.arange(int(lens.sum())) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
    src = torch.repeat_interleave(torch.tensor(ld.src, dtype=torch.int64), lens) + within
    dst = torch.repeat_interleave(torch.tensor(ld.dst, dtype=torch.int64), lens) + within
    uniq, inv = torch.unique(torch.tensor(ld.deltas, dtype=torch.int64), return_inverse=True)
    cos, sin = rope_cos_sin(uniq, inv_freq)
    tok = torch.repeat_interleave(inv, lens)
    return src, dst, cos[tok], sin[tok]


# ---- prompt layout -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Unit:
    start: int            # first token (the outer <|vision_start|>)
    end: int              # one past the outer <|vision_end|>
    mm_hash: str
    pos_start: int        # MRoPE position of the first token (equal in t, h, w)
    sig: bytes            # token ids and relative positions (all three components)


@dataclass(frozen=True)
class Layout:
    header_len: int
    session_key: bytes    # header token ids and cache salt
    units: tuple[Unit, ...]


def _digest(*parts: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p)
    return h.digest()


def opted_in(cache_salt) -> bool:
    return bool(cache_salt) and cache_salt.startswith(SALT_PREFIX)


def build_layout(token_ids, mm_features, vs_id: int, ve_id: int, positions_fn, salt: str | None = None):
    """The header and units of a prompt, or None if it is not a run of >= 2 video items each wrapped in
    <|vision_start|> ... <|vision_end|>. positions_fn(token_ids, mm_features) -> (3, N) MRoPE positions."""
    feats = sorted(mm_features, key=lambda f: f.mm_position.offset)
    if len(feats) < 2 or any(f.modality != "video" for f in feats):
        return None
    ids = np.asarray(token_ids, dtype=np.int64)
    for f in feats:
        off, ln = f.mm_position.offset, f.mm_position.length
        if off < 1 or off + ln >= len(ids) or ids[off - 1] != vs_id or ids[off + ln] != ve_id:
            return None
    pos = np.asarray(positions_fn(token_ids, feats), dtype=np.int64)
    units = []
    for f in feats:
        s, e = f.mm_position.offset - 1, f.mm_position.offset + f.mm_position.length + 1
        p = pos[:, s:e]
        if not p[0, 0] == p[1, 0] == p[2, 0]:
            return None
        units.append(Unit(s, e, f.identifier, int(p[0, 0]), _digest(ids[s:e].tobytes(), (p - p[0, 0]).tobytes())))
    h = units[0].start
    return Layout(h, _digest(ids[:h].tobytes(), (salt or "").encode()), tuple(units))


# ---- scheduler side ----------------------------------------------------------------------------------------------

@dataclass
class _Entry:
    """A session's newest request: where its KV lies and how much of it is written."""
    req_id: str
    arrival: float
    layout: Layout
    block_hashes: list                   # the request's full blocks (prompt at allocation; all at finish)
    request: object | None               # live request (readiness is read from it); None once finished
    ready_tokens: int = 0                # frozen at finish
    load_step: int = 0                   # the step carrying its own relocation, if any
    loading: bool = False                # its own relocation is an async load still running

    def ready(self, done_step: int) -> int:
        """Tokens whose KV is written by steps the scheduler has processed."""
        if self.load_step > done_step or self.loading:
            return 0
        if self.request is None:
            return self.ready_tokens
        return max(0, self.request.num_computed_tokens - self.request.num_in_flight_tokens)


@dataclass
class _Plan:
    req_id: str
    key: bytes
    entry: _Entry
    n_local: int
    end: int
    segments: list[tuple[int, int, int, int]]      # (source token, destination token, length, delta)
    src_blocks: dict[int, tuple[str, object]]      # source block index -> (tier "g"/"c", pinned KVCacheBlock)
    n_units: int
    slide: int
    stop: str
    arrival: float
    runs: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # (src slot, dst slot, length, delta,
    #                                                                            source on CPU)
    dst_blocks: list = field(default_factory=list)  # async loads: destination blocks held until the load finishes
    sync: bool = False                               # CPU sources loaded before the forward (sync_loads)

    @property
    def is_async(self) -> bool:
        """A source in the CPU tier makes the load asynchronous (through the worker's staging area), unless the
        planner runs CPU-sourced loads synchronously."""
        return not self.sync and any(t == "c" for t, _ in self.src_blocks.values())


@dataclass
class RequestLoad:
    req_id: str
    src: list[int]
    dst: list[int]
    lens: list[int]
    deltas: list[int]
    src_cpu: list[int] = field(default_factory=list)   # per run, 1 if the source slot is a CPU-tier block (async)


@dataclass
class SlidingMeta(KVConnectorMetadata):
    step: int
    loads: list[RequestLoad]
    dumps: list[tuple[str, list[int], int]] = field(default_factory=list)   # (name, block ids, tokens): test hook


@dataclass
class SlidingWorkerMeta(KVConnectorWorkerMetadata):
    step: int                            # the newest step whose loads the worker has enqueued and run

    def aggregate(self, other):
        return SlidingWorkerMeta(min(self.step, other.step))


class SlidingPlanner:
    """Index, lookup, pins, fences and stale-block drops on a vLLM BlockPool (pure Python; tested without the
    engine)."""

    def __init__(self, pool, block_size: int, group_id: int = 0, debug: bool = DEBUG, cpu_pool=None,
                 cpu_group_id: int = 0):
        self.pool = pool
        self.cpu_pool = cpu_pool                       # the exclusive CPU tier's pool, if any (kv_exclusive_sliding)
        self.bs = block_size
        self.gid = group_id
        self.cpu_gid = cpu_group_id
        self.debug = debug
        self.async_plans: dict[str, _Plan] = {}        # allocated async loads, until the worker reports them
        self.sync_cpu_loads = False                    # kv_exclusive_sliding with sync_loads
        self.sessions: dict[bytes, list[_Entry]] = {}    # the session's newest entries, oldest first
        self._missed: dict[str, str] = {}               # request id -> last logged miss reason
        self.pending: dict[str, _Plan] = {}            # looked up this step; holds pins
        self.scheduled: list[_Plan] = []               # allocated this step
        self.fences: deque = deque()                   # (step, plans): pins and old windows released when processed
        self.doomed: dict[bytes, _Entry] = {}          # old-window block hash -> its entry, dropped at ref 0
        self.pins: Counter = Counter()                 # (tier, block id) -> pins held by this planner
        self.step = 0                                  # steps built
        self.done = 0                                  # newest step the worker has reported
        self.stats = Counter()

    def _key(self, h, tier: str = "g"):
        return make_block_hash_with_group_id(h, self.gid if tier == "g" else self.cpu_gid)

    def _pool(self, tier: str):
        return self.pool if tier == "g" else self.cpu_pool

    def _cached(self, h, tier: str = "g"):
        pool = self._pool(tier)
        return None if pool is None else pool.cached_block_hash_to_block.get_one_block(self._key(h, tier))

    def _find(self, h):
        """(tier, block) holding hash h: the GPU prefix cache first, then the CPU tier."""
        for tier in ("g", "c"):
            blk = self._cached(h, tier)
            if blk is not None:
                return tier, blk
        return None

    def _touch(self, held) -> None:
        """Pin (tier, block) pairs."""
        for tier in ("g", "c"):
            blocks = [b for t, b in held if t == tier]
            if blocks:
                self._pool(tier).touch(blocks)
            for b in blocks:
                self.pins[(tier, b.block_id)] += 1

    # lookup ------------------------------------------------------------------------------------------------------
    def _match(self, entry: _Entry, layout: Layout, num_tokens: int):
        """The longest run of the new request's units found in `entry` (as old units j + s for one s):
        (units, end token, stop reason, slide, segments, resolved source blocks)."""
        old, ready, h = entry.layout, entry.ready(self.done), layout.header_len
        resolved: dict[int, object] = {}

        def resolve(lo, hi):
            for bi in range(lo // self.bs, (hi - 1) // self.bs + 1):
                if bi not in resolved:
                    found = self._find(entry.block_hashes[bi]) if bi < len(entry.block_hashes) else None
                    if found is None:
                        return False
                    resolved[bi] = found
            return True

        if old.header_len != h:
            return 0, h, "header_differs", None, [], resolved
        if h > ready:
            return 0, h, "header_not_ready", None, [], resolved
        if not resolve(0, h):
            return 0, h, "header_evicted", None, [], resolved
        best = (0, h, "new", None, [], resolved)
        first = layout.units[0].mm_hash
        for s in [i for i, u in enumerate(old.units) if u.mm_hash == first]:
            segs, end, stop = [], h, "all"
            for j, u in enumerate(layout.units):
                i = j + s
                o = old.units[i] if i < len(old.units) else None
                if o is None:
                    stop = "new"
                elif u.start != end or (j > 0 and o.start != old.units[i - 1].end):
                    stop = "gap"
                elif o.mm_hash != u.mm_hash or o.sig != u.sig:
                    stop = "differs"
                elif u.end > num_tokens - 1:
                    stop = "last"
                elif o.end > ready:
                    stop = "not_ready"
                elif not resolve(o.start, o.end):
                    stop = "evicted"
                else:
                    segs.append((o.start, u.start, u.end - u.start, u.pos_start - o.pos_start))
                    end = u.end
                    continue
                break
            if len(segs) > best[0] or best[3] is None:
                best = (len(segs), end, stop, s, segs, resolved)
        return best

    def lookup(self, req_id: str, layout: Layout, num_tokens: int, n_local: int, arrival: float = 0.0) -> int:
        """Tokens beyond n_local whose KV can be relocated; pins their source blocks. Tries the session's newest
        entries (an in-flight request may not have written its units yet) and takes the longest run."""
        self.release_pending(req_id)
        self.stats["lookups"] += 1
        entries = [e for e in self.sessions.get(layout.session_key, []) if e.req_id != req_id]
        if not entries:
            self._miss(req_id, "no_entry", "")
            return 0
        tried = []
        best, best_entry = None, None
        for entry in reversed(entries):                # newest first; ties go to the newest
            m = self._match(entry, layout, num_tokens)
            tried.append((entry, m))
            if best is None or m[0] > best[0]:
                best, best_entry = m, entry
            # An older window lies further back, so it can only win where the newest one was not usable yet (in
            # flight) or partly evicted: skip its match (~1K block lookups) otherwise.
            if m[2] not in RETRY_OLDER:
                break
        n_units, end, stop, slide, segs, resolved = best
        if n_units == 0 or end <= n_local:
            self._miss(req_id, stop if n_units == 0 else "local_covers",
                       lambda: f"header {layout.header_len}, local {n_local}; " + "; ".join(
                           f"{e.req_id}: {m[2]}, {m[0]} units, ready {e.ready(self.done)}, "
                           f"{'live' if e.request is not None else 'finished'}" for e, m in tried))
            return 0
        self._missed.pop(req_id, None)
        h = layout.header_len
        trimmed = []
        for src, dst, ln, d in [(0, 0, h, 0)] + segs:  # drop what the local prefix hit already covers
            if dst + ln <= n_local:
                continue
            cut = max(0, n_local - dst)
            trimmed.append((src + cut, dst + cut, ln - cut, d))
        need = {bi: resolved[bi] for src, _, ln, _ in trimmed
                for bi in range(src // self.bs, (src + ln - 1) // self.bs + 1)}
        self._touch(need.values())
        self.pending[req_id] = _Plan(req_id, layout.session_key, best_entry, n_local, end, trimmed, need, n_units,
                                     slide, stop, arrival, sync=self.sync_cpu_loads)
        return end - n_local

    def _miss(self, req_id: str, reason: str, detail) -> None:
        """Count a lookup that claims nothing; log it once per request and reason (a waiting request is looked
        up every step). detail: a string, or a callable building it (only called when logged)."""
        self.stats[reason] += 1
        if LOG_REQUESTS and self._missed.get(req_id) != reason:
            self._missed[req_id] = reason
            logger.info("sliding_kv: lookup %s claims nothing: %s (%s)", req_id, reason,
                        detail() if callable(detail) else detail)

    # allocation --------------------------------------------------------------------------------------------------
    def allocated(self, req_id: str, layout: Layout, request, dst_block_ids: list[int], n_ext: int):
        """Index the request as its session's newest; if it claimed tokens, turn its plan into slot runs."""
        self.register(req_id, layout, request)
        plan = self.pending.get(req_id)
        if plan is None or n_ext == 0:
            return None
        if n_ext != plan.end - plan.n_local:        # not expected with block-aligned local hits; load what was accepted
            logger.warning("sliding_kv: %s: scheduler accepted %d of %d tokens", req_id, n_ext, plan.end - plan.n_local)
            plan.end = plan.n_local + n_ext
            plan.segments = [(s, d, min(ln, plan.end - d), dl) for s, d, ln, dl in plan.segments if d < plan.end]
        bs, runs = self.bs, []
        for src, dst, ln, d in plan.segments:
            t = 0
            while t < ln:
                s_tok, d_tok = src + t, dst + t
                n = min(ln - t, bs - s_tok % bs, bs - d_tok % bs)
                tier, blk = plan.src_blocks[s_tok // bs]
                s_slot = blk.block_id * bs + s_tok % bs
                d_slot = dst_block_ids[d_tok // bs] * bs + d_tok % bs
                cpu = int(tier == "c")
                if runs and runs[-1][3] == d and runs[-1][4] == cpu and runs[-1][0] + runs[-1][2] == s_slot \
                        and runs[-1][1] + runs[-1][2] == d_slot:
                    runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + n, d, cpu)
                else:
                    runs.append((s_slot, d_slot, n, d, cpu))
                t += n
        plan.runs = runs
        if self.debug:
            src_ids = {b.block_id for t, b in plan.src_blocks.values() if t == "g"}
            assert not src_ids & set(dst_block_ids), (req_id, sorted(src_ids & set(dst_block_ids))[:8])
            for bi, (tier, blk) in plan.src_blocks.items():
                assert blk.ref_cnt >= self.pins[(tier, blk.block_id)] >= 1 and \
                    self._pool(tier).cached_block_hash_to_block.contain(
                        self._key(plan.entry.block_hashes[bi], tier), blk.block_id), (req_id, bi, tier, blk.block_id)
        self.pending.pop(req_id)
        self.scheduled.append(plan)
        if plan.is_async:
            # The destination blocks are written by the worker's side stream: hold them until the load finishes,
            # even if the request is aborted meanwhile (as the CPU tier's own loads do).
            ids = sorted({dst_block_ids[t // bs] for _, dst, ln, _ in plan.segments for t in range(dst, dst + ln, bs)}
                         | {dst_block_ids[(dst + ln - 1) // bs] for _, dst, ln, _ in plan.segments})
            plan.dst_blocks = [self.pool.blocks[i] for i in ids]
            self.pool.touch(plan.dst_blocks)
        for e in self.sessions.get(plan.key, []):
            if e.req_id == req_id:
                e.load_step = self.step + 1             # the step end_step() is about to build
                e.loading = plan.is_async
        st = self.stats
        st["plans"] += 1
        st["claimed_tokens"] += n_ext
        st["claimed_units"] += plan.n_units
        st[f"slide_{plan.slide}"] += 1
        st[f"stop_{plan.stop}"] += 1
        st["async_plans" if plan.is_async else "sync_plans"] += 1
        st["cpu_source_blocks"] += sum(t == "c" for t, _ in plan.src_blocks.values())
        if plan.sync and any(t == "c" for t, _ in plan.src_blocks.values()):
            st["sync_cpu_plans"] += 1
        return plan

    def register(self, req_id: str, layout: Layout, request) -> None:
        """An allocated request becomes one of its session's index entries. The KEEP newest by arrival are kept:
        a newer request still in flight has not written its units yet, so the one before it stays usable."""
        entries = [e for e in self.sessions.get(layout.session_key, []) if e.req_id != req_id]
        if len(entries) >= KEEP and all(e.arrival > request.arrival_time for e in entries):
            self.stats["stale_register"] += 1
            return
        entries.append(_Entry(req_id, request.arrival_time, layout, list(request.block_hashes), request))
        entries.sort(key=lambda e: e.arrival)
        self.sessions[layout.session_key] = entries[-KEEP:]

    # end of step / fences -----------------------------------------------------------------------------------------
    def end_step(self) -> SlidingMeta:
        """This step's loads. Lookups that were not allocated release their pins now (nothing reads them); the
        pins of allocated plans and their old windows wait for the worker to report this step (processed())."""
        self.step += 1
        for req_id in [r for r, p in self.pending.items() if not p.is_async]:
            # An async lookup stays pinned: vLLM may hand its allocation to update_state_after_alloc in a later
            # step (deferred async loads); it is released by the request's next lookup or its finish.
            self.release_pending(req_id)
        loads = [RequestLoad(p.req_id, [r[0] for r in p.runs], [r[1] for r in p.runs], [r[2] for r in p.runs],
                             [r[3] for r in p.runs], [r[4] for r in p.runs] if any(r[4] for r in p.runs) else [])
                 for p in self.scheduled]
        sync = [p for p in self.scheduled if not p.is_async]
        if sync:
            self.fences.append((self.step, sync))
        for p in self.scheduled:
            if p.is_async:
                self.async_plans[p.req_id] = p
        self.scheduled.clear()
        self._finish_doomed()
        if self.debug:
            plans = [p for _, ps in self.fences for p in ps] + list(self.async_plans.values()) + \
                list(self.pending.values())
            held = Counter((t, b.block_id) for p in plans for t, b in p.src_blocks.values())
            assert held == self.pins, (dict(list(held.items())[:4]), dict(list(self.pins.items())[:4]))
        return SlidingMeta(self.step, loads)

    def processed(self, step: int) -> None:
        """The worker has run every load up to `step` (its connector output arrived): drop old windows, unpin."""
        self.done = max(self.done, step)
        while self.fences and self.fences[0][0] <= step:
            _, plans = self.fences.popleft()
            self._complete(plans)
        self._finish_doomed()

    def load_finished(self, req_ids) -> None:
        """The worker reports these async loads finished (finished_recving): release them like a processed step."""
        done = [self.async_plans.pop(r) for r in req_ids if r in self.async_plans]
        if not done:
            return
        for p in done:
            for e in self.sessions.get(p.key, []):
                if e.req_id == p.req_id:
                    e.loading = False
        self._complete(done)
        for p in done:
            self.pool.free_blocks(p.dst_blocks)
        self._finish_doomed()

    def _complete(self, plans) -> None:
        """The loads of `plans` have run: drop the old windows they superseded and release their pins."""
        for p in plans:
            # The source entry and any older entry of the session are stale now: drop their windows, except
            # blocks a newer entry uses.
            entries = self.sessions.get(p.key, [])
            rest = [e for e in entries if e.arrival > p.entry.arrival]
            stale = [e for e in entries if e not in rest]
            if p.entry not in stale:
                stale.append(p.entry)
            if p.key in self.sessions:
                self.sessions[p.key] = rest
            keep = {h for e in rest for h in e.block_hashes}
            for e in stale:
                for h in e.block_hashes:
                    if h not in keep:
                        self.doomed[h] = e
        # Un-hash the old windows' blocks that only these pins hold before unpinning, so they are freed uncached
        # (to the head of the free queue).
        for p in plans:
            self._drop_now(p.src_blocks.values())
        for p in plans:
            self._unpin(p)

    def _drop_now(self, held) -> None:
        """Un-hash doomed (tier, block) pairs that only this planner's pins hold, before unpinning them, so they
        are freed uncached (to the head of their free queue)."""
        for tier in ("g", "c"):
            stale = [b for t, b in held if t == tier and b.block_hash is not None
                     and b.ref_cnt == self.pins.get((tier, b.block_id), 0)
                     and get_block_hash(b.block_hash) in self.doomed]
            if stale:
                self._pool(tier).evict_blocks({b.block_id for b in stale})
                self.stats["dropped_blocks" if tier == "g" else "dropped_cpu_blocks"] += len(stale)

    def _finish_doomed(self) -> None:
        """Drop doomed blocks nobody holds any more, in both tiers. A hash is forgotten once no copy is held and
        its owner has finished (a live owner may still cache it). A GPU block held by an in-flight lazy CPU store
        is held, so it waits; when the store completes, both it and the new CPU copy are dropped here."""
        if not self.doomed:
            return
        free = {"g": [], "c": []}
        for h, entry in list(self.doomed.items()):
            held = False
            for tier in ("g", "c"):
                blk = self._cached(h, tier)
                if blk is None:
                    continue
                if blk.ref_cnt == 0:
                    free[tier].append(blk)
                else:
                    held = True
            if not held and entry.request is None:
                del self.doomed[h]
        for tier, blocks in free.items():
            if blocks:
                pool = self._pool(tier)
                pool.touch(blocks)                         # out of the free queue, un-hash, back at its head
                pool.evict_blocks({b.block_id for b in blocks})
                pool.free_blocks(blocks, evict_first=True)
                self.stats["dropped_blocks" if tier == "g" else "dropped_cpu_blocks"] += len(blocks)

    def _unpin(self, plan: _Plan) -> None:
        for tier in ("g", "c"):
            blocks = [b for t, b in plan.src_blocks.values() if t == tier]
            for blk in blocks:
                self.pins[(tier, blk.block_id)] -= 1
                if self.pins[(tier, blk.block_id)] == 0:
                    del self.pins[(tier, blk.block_id)]
            if blocks:
                self._pool(tier).free_blocks(blocks)       # un-hashed ones go to the head, cached ones to the tail
            if self.debug:
                for blk in blocks:
                    assert blk.ref_cnt >= 0, (plan.req_id, tier, blk.block_id, blk.ref_cnt)

    def release_pending(self, req_id: str) -> None:
        plan = self.pending.pop(req_id, None)
        if plan is not None:
            self._unpin(plan)

    # finish --------------------------------------------------------------------------------------------------------
    def finished(self, req_id: str, layout: Layout, request) -> None:
        """Freeze the request's entry (if its session still keeps it) with what it wrote."""
        self.release_pending(req_id)
        self._missed.pop(req_id, None)
        for entry in self.sessions.get(layout.session_key, []):
            if entry.req_id == req_id and entry.request is not None:
                entry.ready_tokens = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
                entry.block_hashes = list(request.block_hashes)
                entry.request = None
        for e in self.doomed.values():
            if e.req_id == req_id:
                e.request = None


# ---- connector ---------------------------------------------------------------------------------------------------

class SlidingChunkConnector(KVConnectorBase_V1):
    """Relocates chunk KV within the GPU prefix cache after a session's window slides (see the module docstring)."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        mc = vllm_config.model_config
        self._block_size = vllm_config.cache_config.block_size
        self._log_s = float(os.environ.get("SLIDING_KV_LOG_S", "30"))
        self._last_log = time.monotonic()
        if role == KVConnectorRole.SCHEDULER:
            assert vllm_config.cache_config.enable_prefix_caching, "sliding_kv needs prefix caching"
            assert len(kv_cache_config.kv_cache_groups) == 1, "sliding_kv supports one KV cache group"
            from vllm.model_executor.model_loader.utils import get_model_architecture
            model_cls, _ = get_model_architecture(mc)
            assert hasattr(model_cls, "_get_mrope_input_positions"), f"{model_cls.__name__}: no MRoPE positions"
            hf = mc.hf_config
            self._vs, self._ve = hf.vision_start_token_id, hf.vision_end_token_id
            self._positions = lambda ids, feats: model_cls._get_mrope_input_positions(
                input_tokens=ids, mm_features=feats, config=hf)[0].numpy()
            self._layouts: dict[str, Layout | None] = {}
            self._planner: SlidingPlanner | None = None
            self._dumps: dict[str, tuple] = {}                 # test hook: request id -> (request, name)
            self._dump_count: Counter = Counter()
        else:
            tc = mc.hf_text_config
            rp = getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {}
            self._head_size = tc.head_dim
            rotary_dim = int(self._head_size * rp.get("partial_rotary_factor", 1.0))
            assert rotary_dim == self._head_size, "sliding_kv rotates the full head dim only"
            assert rp.get("rope_type", "default") == "default", rp
            assert sum(rp.get("mrope_section", [])) == rotary_dim // 2, rp
            self._inv_freq = rope_inv_freq(float(rp.get("rope_theta", getattr(tc, "rope_theta", 10000))), rotary_dim)
            self._kv_caches: list[torch.Tensor] = []
            self._by_layer: dict[int, torch.Tensor] = {}
            self._step: int | None = None
            self._dumped_step: int | None = None
            self._checks: list = []                            # debug: (req id, dst slots, layer-0 checksum)
            self._timings: list = []
            self._wstats = Counter()

    # -- scheduler side --
    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        self._planner = SlidingPlanner(gpu_block_pool, self._block_size)

    def _layout(self, request) -> Layout | None:
        rid = request.request_id
        if rid not in self._layouts:
            lay = None
            if opted_in(request.cache_salt) and request.mm_features and request.prompt_token_ids is not None:
                try:
                    salt = request.cache_salt.split("#")[0] if TEST_HOOKS else request.cache_salt
                    lay = build_layout(request.prompt_token_ids, request.mm_features, self._vs, self._ve,
                                       self._positions, salt)
                except (AssertionError, KeyError, TypeError, ValueError) as e:   # e.g. feature data missing
                    self._planner.stats["no_positions"] += 1
                    logger.warning("sliding_kv: no layout for %s: %r", rid, e)
            self._layouts[rid] = lay
        return self._layouts[rid]

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        lay = self._layout(request)
        if lay is None or request.skip_reading_external_kv:
            return 0, False
        n = self._planner.lookup(request.request_id, lay, request.num_tokens, num_computed_tokens,
                                 request.arrival_time)
        plan = self._planner.pending.get(request.request_id)
        return n, bool(n and plan is not None and plan.is_async)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        lay = self._layout(request)
        if lay is None:
            return
        plan = self._planner.allocated(request.request_id, lay, request, blocks.get_block_ids()[0],
                                       num_external_tokens)
        if DUMP_DIR and "dump" in request.cache_salt and request.request_id not in self._dumps:
            name = f"{request.cache_salt}-{self._dump_count[request.cache_salt]}"
            self._dump_count[request.cache_salt] += 1
            self._dumps[request.request_id] = (request, name)
        if plan is not None and LOG_REQUESTS:
            logger.info("sliding_kv: plan %s claimed %d tokens (local %d, header + %d units, slide %d, stop %s, "
                        "%d runs)", request.request_id, num_external_tokens, plan.n_local, plan.n_units,
                        plan.slide, plan.stop, len(plan.runs))

    def build_connector_meta(self, scheduler_output):
        meta = self._planner.end_step()
        if self._dumps:
            self._plan_dumps(scheduler_output, meta)
        self._maybe_log(self._planner.stats)
        return meta

    def update_connector_output(self, connector_output):
        wm = connector_output.kv_connector_worker_meta
        if isinstance(wm, SlidingWorkerMeta):
            self._planner.processed(wm.step)
        if connector_output.finished_recving:
            self._planner.load_finished(connector_output.finished_recving)

    def _plan_dumps(self, scheduler_output, meta) -> None:
        """Test hook: dump the requests whose prefill ends in this step. Their block ids are read now, not at
        their first allocation: a chunked prefill gets more blocks in later steps. Errors are logged, never raised."""
        for rid, (req, name) in list(self._dumps.items()):
            try:
                n = scheduler_output.num_scheduled_tokens.get(rid, 0)
                if not n or req.num_computed_tokens + n < req.num_prompt_tokens:
                    continue
                del self._dumps[rid]
                ids = list(self._kv_cache_manager.get_block_ids(rid)[0])
                if len(ids) * self._block_size < req.num_prompt_tokens:
                    raise ValueError(f"{len(ids)} blocks for {req.num_prompt_tokens} tokens")
                meta.dumps.append((name, ids, req.num_prompt_tokens))
            except Exception as e:
                self._dumps.pop(rid, None)
                logger.error("sliding_kv: test hook: no dump for %s (%s): %r", rid, name, e)

    def request_finished(self, request, block_ids):
        lay = self._layouts.pop(request.request_id, None)
        self._dumps.pop(request.request_id, None)
        if lay is not None:
            self._planner.finished(request.request_id, lay, request)
        return False, None

    def _maybe_log(self, stats, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_log >= self._log_s:
            self._last_log = now
            extra = ""
            if self._role == KVConnectorRole.SCHEDULER:
                p = self._planner
                extra = f", sessions {len(p.sessions)}, pinned {len(p.pins)}, doomed {len(p.doomed)}"
            logger.info("sliding_kv: %s%s", dict(sorted(stats.items())), extra)

    # -- worker side --
    def register_kv_caches(self, kv_caches):
        seen = set()
        for name, t in kv_caches.items():
            if isinstance(t, torch.Tensor) and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                assert t.dim() == 4 and t.shape[-1] == 2 * self._head_size, \
                    f"sliding_kv expects FlashAttention's (blocks, heads, tokens, 2*head) view, got {tuple(t.shape)}"
                # Slots are block_id * block_size + offset in the scheduler's blocks; the view must use the same
                # blocks (a backend splitting them into smaller kernel blocks would need the slots re-mapped).
                assert t.shape[2] == self._block_size, \
                    f"sliding_kv: {name} has {t.shape[2]} tokens per block, the scheduler uses {self._block_size}"
                self._kv_caches.append(t)
                m = re.search(r"layers\.(\d+)\.", name)
                if m:
                    self._by_layer[int(m.group(1))] = t

    def start_load_kv(self, forward_context, **kwargs) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, SlidingMeta)
        if DEBUG:
            try:
                self._verify_checksums(kwargs.get("scheduler_output"))
            except Exception as e:                             # a debug check must not kill the engine
                self._checks.clear()
                logger.error("sliding_kv: checksum check failed: %r", e)
        for ld in meta.loads:
            if any(ld.src_cpu):
                self._submit_async(ld)
            else:
                self._load(ld)
        self._step = meta.step

    def _submit_async(self, ld: RequestLoad) -> None:
        """Loads with CPU-tier sources need the staging area of kv_exclusive_sliding; the GPU-only connector never
        plans them (it has no CPU pool)."""
        raise NotImplementedError("sliding_kv: CPU-sourced relocation needs kv_exclusive_sliding")

    def build_connector_worker_meta(self):
        return SlidingWorkerMeta(self._step) if self._step is not None else None

    def _load(self, ld: RequestLoad) -> None:
        dev = self._kv_caches[0].device
        src, dst, cos, sin = expand_load(ld, self._inv_freq)
        if DEBUG:
            n_slots = self._kv_caches[0].shape[0] * self._kv_caches[0].shape[2]
            assert int(src.max()) < n_slots and int(dst.max()) < n_slots and int(min(src.min(), dst.min())) >= 0
            assert not set(src.tolist()) & set(dst.tolist()), ld.req_id
        timed = dev.type == "cuda"
        if timed:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        if NO_ROTATE:
            cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        relocate(self._kv_caches, to_device(src, dev), to_device(dst, dev), to_device(cos, dev), to_device(sin, dev),
                 self._head_size)
        if timed:
            stop.record()
            self._timings.append((ld.req_id, len(src), len(ld.lens), start, stop))
        if DEBUG:
            try:
                d = dst.to(dev)
                self._checks.append((ld.req_id, d, self._checksum(d)))
            except Exception as e:                             # a debug check must not kill the engine
                logger.error("sliding_kv: checksum failed for %s: %r", ld.req_id, e)
        self._wstats["requests"] += 1
        self._wstats["tokens"] += len(src)

    def _poll_timings(self) -> None:
        """Log copy times of finished copies (events are read without blocking)."""
        left = []
        for req_id, total, runs, start, stop in self._timings:
            if not stop.query():
                left.append((req_id, total, runs, start, stop))
                continue
            ms = start.elapsed_time(stop)
            self._wstats["copy_ms"] += ms
            if LOG_REQUESTS:
                logger.info("sliding_kv: copied %s: %d tokens, %d runs, %.2f ms", req_id, total, runs, ms)
        self._timings = left
        if self._wstats:
            self._maybe_log({k: round(v, 1) for k, v in self._wstats.items()})

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        return

    def _layer0(self) -> torch.Tensor:
        return self._by_layer.get(0, self._kv_caches[0])

    def _checksum(self, slots: torch.Tensor) -> torch.Tensor:
        kv = self._layer0()
        n = kv.shape[2]
        return kv.transpose(1, 2)[slots // n, slots % n].float().sum()

    def _verify_checksums(self, scheduler_output) -> None:
        """Debug: the layer-0 KV a copy wrote must be unchanged one step later, unless its request has since
        finished or been preempted (its blocks may then be reused)."""
        if scheduler_output is None or not self._checks:
            return
        gone = set(scheduler_output.finished_req_ids) | set(scheduler_output.preempted_req_ids or ())
        for req_id, slots, ck in self._checks:
            if req_id in gone:
                continue
            now = self._checksum(slots)
            self._wstats["checksums"] += 1
            if not torch.equal(now, ck):
                self._wstats["checksum_mismatch"] += 1
                logger.error("sliding_kv: checksum mismatch for %s: %r after the copy, %r one step later",
                             req_id, ck.item(), now.item())
        self._checks.clear()

    def _dump(self) -> None:
        """Test hook: save the prompt KV of requests whose prefill ended in this step (after the forward)."""
        meta = self._get_connector_metadata()
        if not isinstance(meta, SlidingMeta) or not meta.dumps or self._dumped_step == meta.step:
            return
        self._dumped_step = meta.step
        bs = self._block_size
        for name, ids, n_tok in meta.dumps:
            slots = torch.tensor([ids[t // bs] * bs + t % bs for t in range(n_tok)], device=self._layer0().device)
            out = {"n": n_tok, "k": {}, "v": {}}
            for li in DUMP_LAYERS:
                k, v = self._by_layer[li].transpose(1, 2).split(self._head_size, dim=-1)
                out["k"][li], out["v"][li] = k[slots // bs, slots % bs].cpu(), v[slots // bs, slots % bs].cpu()
            torch.save(out, os.path.join(DUMP_DIR, f"{name}.pt"))

    def wait_for_save(self):
        if DUMP_DIR:
            try:
                self._dump()
            except Exception as e:                             # a test hook must not kill the engine
                logger.error("sliding_kv: test hook: dump failed: %r", e)
        self._poll_timings()

    def shutdown(self):
        if self._role == KVConnectorRole.SCHEDULER and self._planner is not None:
            self._maybe_log(self._planner.stats, force=True)
        elif self._role == KVConnectorRole.WORKER and self._wstats:
            self._maybe_log({k: round(v, 1) for k, v in self._wstats.items()}, force=True)
