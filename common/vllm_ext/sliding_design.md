# Sliding chunk KV and exclusive KV tiers for vLLM 0.34: current design

This directory holds four vLLM 0.34 connectors, loaded with `kv_connector_module_path` /
`ec_connector_module_path`. `common/serve.sh` puts the directory on `PYTHONPATH`. The servers import the modules
when they start, so any edit to a file here must replace it atomically (write a temp file, then `os.replace`).
Each module's docstring gives its exact load flags and counters.

| module | what it does |
|---|---|
| `sliding_kv.py` | Sliding chunk KV with GPU sources: when a session's window slides, reuse each chunk's KV at its new position, keys rotated |
| `kv_exclusive.py` | Exclusive GPU/CPU KV tiers on vLLM's SimpleCPUOffloadConnector (lazy mode), with a per-step load bound and two switches |
| `kv_exclusive_sliding.py` | Both in one connector: relocation sources in the GPU prefix cache or the CPU tier |
| `ec_counted.py` | vLLM's ECCPUConnector (encoder outputs in CPU memory) with hit counters |

## Workload and layout

A sliding-window client (`experiments/kv_serve/replay.py --sliding`) sends three things in each request:
- a per-session text header ("Camera <tag>-<c>.", 8–10 tokens);
- the last 28 video chunks, as separate video items (32 s at 0.5 fps, 320x192);
- the question.

Each chunk is a unit of 551 tokens: `<|vision_start|>` + the 549-token item placeholder + `<|vision_end|>`. Its
timestamps restart in every item, so a unit has the same token ids at any position. It spans 151 MRoPE positions,
and its start position is equal in t, h and w. Unit j starts at token H + 551j and position H + 151j. A slide by s
chunks therefore moves a unit by −551·s tokens and −151·s positions in every component. For Qwen3-VL (interleaved
MRoPE [24,20,20], NeoX pairs, full rotary dim, θ = 5e6), that is a plain RoPE rotation of the stored keys by δ;
values are unchanged.

Units are not block-aligned (551 = 34·16 + 7), and the header never fills a block. After a slide, the local prefix
hit is therefore 0, and the connector supplies the header too (δ = 0).

What is approximate is the content, not the positions: a reused unit's KV was computed with older chunks in
context. Measured in HF (`experiments/kv_serve/sliding_accuracy.py`) and on vLLM (see Tests).

## sliding_kv.py

**Opt-in.** Only requests whose `cache_salt` starts with `sliding_kv` are indexed or relocated. vLLM folds the salt
into the first block's hash, so relocated KV, and everything computed on top of it, sits in its own prefix-cache
namespace. Exact (unsalted) requests, such as anchored clients and their re-anchors, never hit it and are never
relocated. A session must use the same salt on every request. The session key is the header token ids plus the
salt.

**Index.** When a request is allocated (`update_state_after_alloc`), it becomes one of its session's two newest
entries, ordered by arrival. An entry records, per unit by index:
- its mm hash;
- its token offset and start position;
- a signature of its token ids and relative positions (all three components).

It also records the request's block hashes. A unit is usable as a source only once a processed step has written
it: `num_computed_tokens − num_in_flight_tokens`, and, for a relocated entry, its own copy must be processed. While
the newest entry is still in flight, the one before it serves.

**Lookup** (`get_num_new_matched_tokens`).
- New unit j must equal old unit j+s for a single slide s: same mm hash, same signature, contiguous. Identical
  chunks cannot alias, and among candidate slides the longest run wins.
- The claim is the header plus that run. Every source block must still be in the GPU prefix cache, found by hash,
  so a block that was evicted and reused is never read.
- The claim ends at a unit boundary, one token before the next item, so claimed items are neither encoded nor
  prefilled.
- Source blocks are pinned.
- A lookup that claims nothing is logged once per request, with its reason (no_entry, header_evicted,
  header_not_ready, local_covers, ...).
- Layout and positions come from the model's static `_get_mrope_input_positions` (about 3 ms per request on the
  scheduler, cached).

**Plan.** `update_state_after_alloc` turns the claim into (source slot, destination slot, length, δ) runs, split at
the 16-token block boundaries of either side.

**Fences.** The scheduler sends the runs to the worker with a step number. The worker echoes the newest step it ran
in its connector metadata (`build_connector_worker_meta`). Only when that echo arrives does the scheduler:
- release the source pins;
- un-hash every block of the superseded window (slid-out units, sources, question) and free it to the head of the
  free queue.

This mirrors vLLM's deferred frees under async scheduling. Lookups that were not allocated release their pins at
the end of their step. The result is one copy per chunk, as in the simulator.

**Doomed blocks.** An old-window block that someone else still holds (a running request, an in-flight store) is
kept on a list by hash. It is dropped when its last holder lets go. A session's current entries are never doomed.

**Worker.** Before the forward (a sync load), for each layer in tiles of 2,048 tokens:
1. gather the source slots from FlashAttention's view (`kv.transpose(1,2).split(head_dim)`);
2. rotate the keys in fp32, using `inv_freq` exactly as vLLM computes it;
3. cast back to bf16;
4. scatter keys and values into the destination slots.

The worker asserts the FlashAttention view and that the view's tokens per block equal the scheduler's block size.
Copy times are logged per request, measured with CUDA events read without blocking.

**Debug and test hooks** (environment variables, off by default):
- `SLIDING_KV_DEBUG=1`: checks the pin and refcount invariants on every step. It also re-sums each copy's layer-0
  destination KV one step later and logs a mismatch as "checksum mismatch".
- `SLIDING_KV_TEST_HOOKS=1`: the salt up to "#" is the session key (relocation with δ = 0 across two namespaces).
  `SLIDING_KV_TEST_NO_ROTATE=1` copies without rotating.
- `SLIDING_KV_DUMP=<dir>`: dumps the prompt KV of requests whose salt contains "dump".

Hook errors are logged, never raised.

## kv_exclusive.py

vLLM's SimpleCPUOffloadConnector in lazy mode copies a cached GPU block to the CPU only when the block nears the
eviction end of the GPU free queue (the "walk" at the end of each step). The connector keeps that class name,
because the engine looks it up by name.

- **Exclusive.** When a CPU→GPU load completes (promote), or a request hits GPU blocks that also have a CPU copy, the
  CPU copy is dropped. Pinned CPU blocks are kept.
- **Margin.** The lazy target is max(vLLM's, one max-length request) = 2,048 blocks at 32K tokens.
- **Load bound.** vLLM allocates from the head of the GPU free queue. A popped block that is hashed and has no CPU
  copy is lost; it is recomputed later, not corrupted. A block being stored is held out of the free queue until its
  copy completes, so the safe room is the run of free blocks at the head that are unhashed or already on the CPU,
  measured once per step.
  - A CPU-hit admission allocates its whole loaded prefix at once (about 966 blocks for a window).
  - A load is admitted only if its blocks fit in that safe run, minus one step's prefill (`cdiv(max_num_batched_tokens,
    16)`), minus the loads already admitted this step.
  - Otherwise the lookup returns `None`; vLLM puts the request back at the head of the waiting queue and asks again
    next step.
  - After `KV_EXCLUSIVE_MAX_DEFER` (default 8) deferrals, the request is admitted anyway as the step's first load.
- **`soft_exclusive`** (extra config). Promote and GPU hits keep the CPU copy, moved to the front of the CPU eviction
  queue, instead of dropping it. Before the walk, CPU copies whose GPU block is in the walk window move to the
  most-recent end; vLLM's walk then skips them, so no second GPU→CPU copy is made. Duplicates are evicted first.
- **`sync_loads`** (extra config). CPU-hit loads are synchronous: the lookup returns `load_kv_async=False`. Before
  the forward, the worker copies the blocks on the tier's load stream, after an event from the compute stream, and
  the compute stream waits on the copy.
  - The worker lists the step's load events in its metadata (`ExWorkerMeta`). The scheduler releases the pins and
    holds and applies the promote when that output arrives. Nothing is reported as `finished_recving`.
  - This avoids the 2–3 scheduler steps an async load costs, at the cost of the copy time on that step.
- **Diagnostics** on the "kv_exclusive:" line:
  - CPU blocks holding a hash;
  - lazy stores issued, completed and in flight;
  - GPU evictions of hashed blocks, and how many of them had no CPU copy;
  - loads deferred, and loads admitted anyway;
  - refreshed copies and sync loads.

## kv_exclusive_sliding.py

One connector, the kv_exclusive class plus a sliding planner on the same GPU pool. One connector is needed because
vLLM gives a request's external hit to a single connector, and the sliding lookup must also see the CPU pool.

- **Lookup.** The planner resolves each source block in the GPU pool first, then in the CPU pool, under the same
  hash. For every request, both the exact CPU-tier claim and the sliding claim are computed, unbounded. The longer
  one wins; the other releases its pins. The load bound is then applied to the winner.
- **GPU-only sources** give a sync load, as in sliding_kv.
- **Any CPU source** gives an async load. The request waits (`WAITING_FOR_REMOTE_KVS`) and its destination blocks
  are held. A worker thread then:
  1. waits on an event from the compute stream;
  2. relocates GPU sources directly;
  3. copies CPU source blocks into a staging area with the tier's own batched block copy (cuMemcpyBatchAsync), on a
     copy stream;
  4. relocates from the staging area on a second stream, alternating its two halves so one half's copy overlaps the
     other's relocation.

  The request is reported in `finished_recving` when done. Pins, old-window drops (both tiers) and destination
  holds are released then.
- **Staging area.** 64 blocks taken from vLLM's GPU block pool at startup (`SLIDING_KV_STAGING_BLOCKS`), never freed
  or hashed, so it comes out of the GPU KV budget.
- **With `sync_loads`**, CPU-sourced relocations run the same staging rounds before the forward, with the compute
  stream as the relocation stream. They are released on the step echo, with no destination hold.
- **Lazy-store hazard.** A doomed block held by an in-flight lazy store is not un-hashed (vLLM asserts its hash when
  the store completes). When the store finishes, both that block and the new CPU copy are dropped.

## ec_counted.py

vLLM's ECCPUConnector keeps vision-encoder outputs (deepstack included) in CPU memory, keyed by the media hash. On a
hit, the scheduler loads them instead of running the encoder. This subclass counts hits and misses, which vLLM does
not report. It is independent of the KV connectors and combines with any of them through `--ec-transfer-config`.

## Tests

**CPU** (`timeout 600 .venv/bin/python -m pytest common/vllm_ext/tests -q`; 62 tests, about 2.5 min). All CPU tests
use real vLLM `BlockPool`s, and vLLM's block hasher with salt and mm keys.
- `test_sliding_kv.py`:
  - rotation vs vLLM's `MRotaryEmbedding` (δ = 0 bitwise);
  - layout vs vLLM's renderer on real chunk files;
  - token-by-token plan mapping for H = 8/9/10 and s = 1–27;
  - paged-cache relocation (LBNHC, kernel blocks, tiles);
  - fences, doomed blocks, eviction, salt namespaces, duplicate chunks, tail prefill over several steps, entry
    lists, test hooks;
  - the connector's scheduler and worker sides end to end.
- `test_kv_exclusive.py`, with vLLM's real SimpleCPUOffload scheduler:
  - three CPU hits in one step lose no block (and do lose blocks without the bound);
  - no starvation;
  - `soft_exclusive` makes no second GPU→CPU copy;
  - `sync_loads` releases pins and holds without `finished_recving`.
- `test_kv_exclusive_sliding.py`:
  - mixed GPU/CPU sources;
  - async and sync CPU-sourced plans;
  - the lazy-store case;
  - no leaks over many relocations;
  - staging rounds equal direct relocation;
  - the longer-claim choice.

**GPU** (`experiments/kv_serve/sliding_tests/run.py <test> --gpu N`; each starts its own server at
`GPU_MEM=0.42`):
- `rotation`: real layer-0 keys relocated vs vLLM's Triton MRoPE at p+δ.
- `correctness`: three tests on one server.
  - `delta0`: relocated KV equals a stock prefix hit bitwise.
  - `layer0`: relocated layer-0 K and V vs a fresh compute.
  - `answers`: 20 RVS-Ego and 40 LVBench questions vs recompute. Letters are scored by summed probability, and the
    noise floor is recompute vs batched recompute. `--negative-control` adds a run without rotation.
- `stress`: async scheduling, debug checks, 3 then 6 concurrent sessions.
- `tiered [--soft-sync]`: CPU-sourced relocations on a 2.5-window GPU pool.

Results so far (H200, 2B):
- rotation: 3.6e-4 relative error;
- delta0: bitwise;
- layer0: K 4e-4 (V 0);
- answers vs recompute: 1/20 (RVS) and 2/40 (LVBench) flips, with a noise floor of 0;
- tiered: 36/36 full claims from the CPU tier, and 1/12 and 0/24 flips, for both the async and the `--soft-sync`
  variants;
- negative control: answers barely change without rotation at slides of 151–453 positions.

## Known limits

- **Approximation.** Reused units carry KV computed with older context. Keys rotated 27 times in single-chunk steps
  drift 1.5e-2 (relative) from one rotation, because each step rounds to bf16 (one rounding is 1.6e-3).
  Accuracy has to be measured on the serving schedule (replay answers).
- **Scope.**
  - Qwen3-VL-style models only: a static positions function, full-dim interleaved MRoPE.
  - One KV cache group, FlashAttention, and the KV view's block size equal to the scheduler's.
  - Tensor parallelism 1 (the worker metadata aggregates, but this is not tested).
  - Only runs of video items wrapped in vision markers; text between items ends the claim.
- **Memory transient.** A relocation holds the old window's sources and the new window together until its fence is
  processed, as stock vLLM holds a stale window.
- **Exclusive tiers under load.**
  - The step's prefill cannot be deferred. While lazy stores are still in flight, it can evict up to one step's
    prefill of unstored blocks; this is counted as "without a CPU copy".
  - Async CPU hits cost 2–3 scheduler steps, about 1 s each on an L4 when the steps prefill; `sync_loads` trades
    that for a stall of the batch.
  - On an L4 the PCIe link is not the limit (about 2–3 GB/s of about 25).
- **Scheduler cost.** About 3 ms per opted-in request for positions. The debug mode syncs the GPU every step.
