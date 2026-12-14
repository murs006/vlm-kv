# Keeping each camera's KV: how much does careful memory management gain?

> **Superseded (2026-11-09) by measurements on stock vLLM: `../kv_serve/RESULTS.md`.** This simulator counts only
> GPU time, treats CPU→GPU loads as free (measured: 2–2.6× a cache hit, `offload.py`), and reserves room for 32
> requests in flight. Its capacities for the reuse policies are 1.7–3.5× too high, and "the link saturates" is wrong
> (vLLM's loads ran at 0.8–4.9 GB/s). The oracle's edge in the sessions table needs future knowledge that no online
> policy has (`../kv_serve/cachesim.py`).

**Question** (from Francisco). If each camera keeps its KV between windows and only appends new frames, GPU memory
for that state becomes the limit. How much would an oracle that knows when each camera's KV is needed next gain over
simple policies (LRU, a CPU-memory tier), and in which settings does memory bind at all?

**Setup.** `sim.py` simulates N cameras on one H200 with the 2B, alerts at 2 fps (86 tokens per second of video). Each
camera asks a question every h s over its last W s, with random phases. Between questions a camera's KV stays on the
GPU (append the new frames), sits in CPU memory (copy back), or is gone (re-prefill the window). Output: the most
cameras the GPU serves. Costs are measured (`calib.py`):

- Fresh prefill vs. appending 136 tokens to a cached context: 4.2 vs. 1.3 ms at 738 tokens; 36.6 vs. 5.8 ms at 5,600.
  The append's wall time is mostly host work at long contexts; the simulator charges only GPU time.
- CPU→GPU copy: 58 GB/s in one copy, 50 GB/s for vLLM-sized 64 KB blocks gathered first, 10 GB/s copied one by one.
- Encoder 0.52 ms per frame pair, set so that recomputing every 8 s window gives the measured 916 cameras.
- KV pool 1.06M tokens, minus room for 32 queries in flight. FP8 KV doubles it.
- A miss re-encodes the window (stock vLLM keeps no encoder outputs across sliding windows). `grid_enc` keeps old
  frames' encoder outputs instead, which makes misses cheaper and the oracle's edge smaller (`results/grid_enc.txt`;
  an earlier version of this file used that setting and wrongly called it favourable to keeping KV).

The simulator favours keeping KV in three ways. Reuse across sliding windows is exact and free; copies overlap fully
with compute; and the host cost per context token is not counted. Real gains would be smaller.

**Check against stock vLLM** (`calib.py apc`, `results/calib_apc.txt`, `results/validate.txt`). 40–200 cameras
query every 8 s over their own growing context (32–64 s; prefix caching gives exact reuse), with the pool capped at
320K tokens:

| Contexts / pool | 0.52 | 0.77 | 1.03 | 1.29 | ≥ 1.55 |
|---|---|---|---|---|---|
| Tokens from cache, vLLM | 67% | 62% | 28% | 9% | 0% |
| Tokens from cache, simulator | 72% | 67% | 27% | 9% | 0% |

LRU under round-robin queries evicts exactly the camera that is needed next. Once the cameras' contexts exceed the
pool, the cache stops helping at all. The simulator reproduces the cliff.

## Results: cameras (`results/grid.txt`, `results/fig_capacity.png`)

Cameras per H200:

| Policy | h = 8: W = 8 / 16 / 32 / 64 s | h = 2: W = 8 / 16 / 32 / 64 s |
|---|---|---|
| Recompute every window | 913 / 470 / 234 / 114 | 229 / 117 / 58 / 27 |
| LRU, GPU only (stock vLLM) | 913 / 726 / 351 / 161 | 750 / 732 / 351 / 161 |
| LRU + CPU memory (LMCache-like) | 913 / 895 / 860 / 576 | 750 / 732 / 444 / 213 |
| Oracle evict, GPU only | 913 / 813 / 491 / 249 | 750 / 732 / 386 / 185 |
| Oracle evict + CPU memory + prefetch | 913 / 895 / 860 / 585 | 750 / 732 / 703 / 357 |
| LRU, FP8 KV | 913 / 895 / 726 / 348 | 750 / 732 / 703 / 351 |
| LRU, FP8 KV, 50% of tokens kept | 1,182 / 1,171 / 1,159 / 726 | 925 / 919 / 907 / 732 |
| Unlimited memory | 913 / 895 / 860 / 801 | 750 / 732 / 703 / 656 |

- **Memory binds only past about 13 s of video per camera** (2B, bf16 KV): the KV pool divided by (cameras the
  compute allows × 86 tokens/s). This does not depend on frame rate.
  - FP8 KV moves it to about 27 s; the 8B binds at about 28 s.
  - On the L4 it is about 17 s (2B: 116K-token pool, 79 cameras by compute), so smaller GPUs do not make memory bind
    earlier.
- **The oracle beats stock LRU**: 491 vs. 351 at W = 32 s, h = 8. That is the textbook result for LRU under cyclic
  access.
- **The oracle beats simple fixes only where the CPU–GPU link saturates.**
  - With a question every 8 s, LRU plus CPU memory matches the oracle: equal up to 32 s, 1.02× at 64 s.
  - With a question every 2 s, the oracle gains 1.6–1.7×: 703 vs. 444 at W = 32, 357 vs. 213 at W = 64.
- **FP8 KV alone matches the oracle in that regime** (703 vs. 703; 351 vs. 357). It costs no alert AUROC at W = 32
  on UCF-Crime.
- **Uneven demand** (`results/uneven.txt`: 10% of cameras ask every 2 s, the rest every 8 s, W = 32): LRU plus CPU
  memory, the oracle and unlimited memory all reach 843 cameras.

## Results: long-memory sessions (`sim.py sessions`, `results/sessions.txt`)

This is the workload where memory binds by design: live assistants, or interactive questions on a camera.
- Each session keeps the last M tokens of its video (6K ≈ 70 s, 16K ≈ 3 min; the budgets of streaming-memory methods).
- Questions arrive at random (Poisson) times, and each needs the whole memory.
- With KV kept, only the frames since the last question are encoded and appended; otherwise the memory is re-encoded
  and re-prefilled.
- Each answer decodes 50 tokens.
- The oracle knows each session's next question time.

Sessions per H200 (2B):

| Policy | 6K, 1 question/min | 6K, 6/min | 16K, 1/min | 16K, 6/min |
|---|---|---|---|---|
| Recompute every question | 766 | 127 | 259 | 42 |
| LRU, GPU only (stock vLLM) | 902 | 261 | 293 | 76 |
| LRU + CPU memory | 1,015 | 551 | 378 | 202 |
| Oracle + CPU memory | 1,190 | 590 | 449 | 218 |
| LRU + CPU memory, FP8 KV | 1,210 | 785 | 508 | 388 |
| Oracle + CPU memory, FP8 KV | 1,269 | 785 | 590 | 402 |
| Unlimited memory | 1,269 | 785 | 756 | 620 |

- Memory binds hard here: unlimited memory would serve 1.4–8× what stock LRU does.
- **The oracle adds at most 1.2× over LRU with CPU memory, and 1.0–1.16× once KV is FP8.**
- **With 16K tokens a gap remains** (590–402 vs. 756–620 for unlimited memory). A quarter to two-thirds of the questions reload KV over
  the CPU–GPU link, and the link saturates. Better eviction decisions do not remove that.

**So:** careful keep/evict/load decisions gain a lot over stock vLLM, but little over simple, existing fixes (a CPU
tier and FP8 KV). That holds both for camera alerts and for long-memory sessions with unpredictable questions. Where
memory still binds, the limit is the CPU–GPU link's bandwidth, not the choice of what to evict. Camera alerts do not
need long context anyway: AUROC on UCF-Crime is flat from 4 to 32 s, as in the streaming-video literature.

**Limits.** 2B only; throughput only (no latency targets); idealized reuse; text tokens stand in for visual tokens in
`calib.py` (same KV size and language-model cost); question arrivals are Poisson (bursty arrivals not tested).
