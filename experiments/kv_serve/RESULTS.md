# KV management for many long-memory video sessions in vLLM 0.34 (H200 and L4)

**Question.** One GPU serves many video sessions; each question needs the last 15 min of the session's video. At
equal GPU and CPU memory, how many sessions do KV setups implemented inside vLLM sustain compared with stock vLLM, what
limits each, and do they change the answers?

## Workload

- Each question needs the last 15 min: 28 chunks of 32 s at 0.5 fps, 320×192, sent as 28 video items (about 15.5K
  prompt tokens; KV 112 KB per token, about 1.73 GB per window). Qwen3-VL-2B.
- **RVS-Ego** (10 Ego4D videos, real questions and their times): a question every ~11 s per session; 56% of questions
  use the same window as the session's previous one, 43% slide it by 1–3 chunks. Accuracy is scored on the "did X
  happen" yes/no questions.
- **LVBench** (103 videos, 1,548 four-option questions, `../lvbench/RESULTS.md`): a question every ~2 min per session
  (median gap; mean ~4 min, and the replay offers about one question per session every 4.5 min); half of the slides
  are 4–27 chunks.
- `replay.py` replays many sessions in real time against one server (stock OpenAI API, 8 API servers, open loop) and
  records every answer (`--answers`). Per-session text prefixes and media uuids prevent sharing between sessions.
  RVS-Ego: 300 s warm-up, 180 s measured; LVBench: 480 s each (grid 8-96), and 30 min measured for confirmations;
  LVBench on the H200: 300 s each (about 1,000-1,500 questions per point at 900-1,375 sessions).
- **Capacity** = most sessions with ≥ 99% of questions finished and p95 latency ≤ 5 s. `search.py` searches (4 points)
  or runs a fixed grid and stops at the first failure. A range a–b below means a sustained and b + 1 failed; ≥ a means
  a was the largest count tried. Boundary points were repeated or measured longer (below).

## Setups (`rvs.sh SETUPS=...`; connectors in `../../common/vllm_ext/`, design in `sliding_design.md`)

| Setup | What |
|---|---|
| recompute | no prefix cache; the client sends exactly the last 15 min |
| lru | stock GPU prefix cache. Stock vLLM reuses KV only for a shared prefix, so the client anchors its context and lets it grow to 1.5 windows before restarting it (up to ~21K tokens) |
| offload | lru + vLLM's native CPU tier (every block is also stored on the CPU when computed). The stock baseline |
| lazy | CPU tier that stores a block only when it nears GPU eviction (`kv_exclusive.py`, exclusive off) |
| excl | exclusive tiers, first design: the CPU copy is dropped when a block is used on the GPU again, asynchronous CPU loads |
| excl_ss | exclusive tiers, final design: the CPU copy is kept but evicted first ("soft"), CPU loads are synchronous, and admissions are bounded so no block is evicted before its CPU copy lands |
| slide | sliding chunk KV (`sliding_kv.py`): each chunk's KV is computed once; when the window slides, the chunks are relocated to earlier positions with their keys rotated, and only new chunks and the question are prefilled. GPU memory only |
| slide_ec | slide + the whole CPU budget as an encoder-output tier (`ec_counted.py`, vLLM's ECCPUConnector): a miss costs an LLM prefill instead of encoder + prefill |
| slide_excl | sliding chunk KV with relocation sources in the exclusive CPU tier too (`kv_exclusive_sliding.py`, soft, synchronous loads) |
| slide_excl_ec | slide_excl with part of the CPU budget as an encoder-output tier. **The full system** (all three parts) |
| slide_excl(_ec)_async | the same with CPU-tier loads overlapping the forward (asynchronous); used on the H200 |
| offload_ec | stock vLLM with vLLM's own encoder-output tier (ECCPUConnector, with our race fix) beside its CPU KV tier |
| lru_ec | stock GPU prefix cache + the whole CPU budget as vLLM's encoder-output tier (no CPU KV tier). Tuned stock for LVBench on the H200, where a CPU KV tier gets no hits |

**Stock tuning.** The anchored client restarts its context when it exceeds a factor times the window (`REANCHOR`,
default 1.5). Stock is reported at its best factor (1.25 best or tied everywhere: 1.1 tied it on the H200, 1.7 was
tried on LVBench only) and with vLLM's encoder tier at that factor. **Encoder-tier sizing**, the same rule for stock and the full system: 0.22 GB
per session at the largest count of each setup's own grid, the rest of the CPU budget as KV (the GPU KV pool is the
same for every setup: 1.05M tokens on the H200, 117K on the L4; checked in the server logs).

Qwen3-VL gives all three MRoPE components of a token the same offset (time is in the "<t seconds>" text), so moving
a chunk is a plain RoPE rotation of its keys. The approximation is that a reused chunk was computed with frames now
outside the window in context.

Memory configurations:
- **H200, capped** (the controlled comparison): 1.05M-token GPU KV pool, CPU budget 96 GB, server in a systemd
  scope (48 cores; 220 GB, raised from 170 GB on 12-02: below), media cache 1 GB (`OUTSUB=cap96`). Full system:
  66 GB encoder outputs / 30 GB KV, asynchronous CPU loads.
- **H200, LVBench** (12-09): the capped configuration (the same 1,053,184-token pool, checked in the server
  logs). At ~1,000+ sessions the 0.22 GB-per-session rule asks for more than the 96 GB budget, so both sides put all
  CPU memory into encoder outputs where they can: tuned stock is `lru_ec` (factor 1.25), ours `slide_ec`. The full
  system was run with the H200 RVS-Ego split (66 GB encoder outputs / 30 GB KV).
- **H200, uncapped** (earlier, busy machine): the same GPU pool, CPU budget 190 GB.
- **L4**: GCP g2-standard-16, 117K-token GPU KV pool (about 7 windows), CPU budget 24 GB. Full system: encoder
  outputs 7 GB (RVS-Ego, grid to 30) or 14 GB (LVBench, grid to 64), synchronous CPU loads (an asynchronous load
  waits 2-3 scheduler steps, about 1 s each on an L4).

## Results

### Sessions sustained (p95 <= 5 s, >= 99% finished)

| | stock vLLM, default | stock vLLM, tuned | **full system** | best of ours |
|---|---|---|---|---|
| H200 RVS-Ego, 96 GB | 100-124 | 200-224 (factor 1.25 + encoder tier; 150-174 without it) | **225-249** (200 and 225 pass, final code; 250 passed 2 of 4 runs) | 250-274, sliding + encoder tier (250 passed 4 of 5) |
| L4 RVS-Ego, 24 GB | 14-15 | 18-21 (factor 1.25; twice) | **22-25** (twice) | the same |
| L4 LVBench, 24 GB | 16-23 | 48-63 (factor 1.25 + encoder tier; 30-min runs) | **64-79** (30-min runs at 48, 64) | the same |
| H200 LVBench, 96 GB | 900-999 | 1250-1311 (factor 1.25 + all CPU memory as encoder tier; 1250 passed 2 of 2, 1312 0 of 3) | **1125-1249** (66 GB encoder outputs / 30 GB KV) | 1312-1374, sliding + encoder tier (1312 passed 3 of 3) |

Multipliers are ratios of the sustained counts (the lower ends of the ranges). Against stock vLLM as shipped, the
full system sustains 2.3x the sessions on the H200, 1.6x on the L4 and 4.0x on LVBench. Against the best stock
configuration we found (client restart factor 1.25, plus vLLM's own encoder-output tier, which runs under load only
with our race fix), 1.1x on the H200 (1.25x with all CPU memory as encoder outputs), 1.2x on the L4 and 1.3x on
LVBench. Tuning stock mattered: its best restart factor lifted it 1.3-1.5x on every panel, and vLLM's encoder tier
another 1.3x on the H200 and 2x on LVBench (it did not help stock on the memory-bound L4 RVS-Ego panel). Most of the
H200 gain over stock as shipped therefore comes from the encoder-output tier, which both sides use; sliding chunk KV
adds 1.25x on top of it there. The LVBench gain is one grid step that rests on a ~0.5 s difference in p95 between two 30-min
runs at 64 sessions (4.50 s ours, 5.06 s tuned stock); at a 4.5 s target the order reverses (tuned stock 48-63, the
full system below 48).

LVBench on the H200 (12-09): sliding + encoder tier sustains 1.05x tuned stock and 1.46x stock as shipped; the full
system with the RVS-Ego split sustains 0.9x tuned stock (1.25x as shipped). The 1312 point separates the first two
reproducibly (ours p95 4.59 / 3.03 / 2.99 s; tuned stock 17.6 / 17.2 / 17.6 s, GPU 100% busy), but it is one bisection
step of ~5%, and at a 4 s target the 1312 point passes for ours in 2 of 3 runs.

Ablations (one run per point unless noted; the H200 column is from 12-01 code with synchronous loads, the PyTorch
relocation kernel and the 170 GB cap, except slide_ec):

| Setup | H200, 96 GB | L4, RVS-Ego | L4, LVBench |
|---|---|---|---|
| recompute | | 2-3 | < 8 |
| lru | | 10-11 | |
| excl_ss (exclusive tiers, sync loads) | 125-149 | 18-21 | |
| slide (GPU only) | | 14-17 | 16-23 |
| slide_ec | 250-274 | 18-21 | >= 48 |
| slide_excl (sync loads) | 150-174 | 22-25 | |
| stock + encoder tier, factor 1.5 | | | 24-31 |
| stock + encoder tier, factor 1.25 | 200-224 | 16-17 | 48-63 |

(Earlier uncapped H200 runs, 190 GB, default stock: offload 150-167, slide 183-199, slide_ec 220-329.)

### What limits each setup

- **H200: GPU time on misses.** Stock and our setups fail with the GPU 77-100% busy. Stock spends it on
  recomputes after context restarts and evictions; sliding chunk KV prefills about one chunk and the question
  (~570 tokens) after a slide and never restarts; the encoder tier turns a miss into an LLM prefill without the
  vision encoder. At 250 sessions KV demand (250 x 1.73 GB) is 3x the GPU + CPU memory, so most windows are
  recomputed either way, and the encoder tier (7.9x denser) is the better use of CPU memory: a 30 GB KV tier holds
  ~17 windows and churns every few seconds. The full system is within one grid step of sliding + encoder tier.
- **L4: memory.** Stock fails with the GPU 37-41% busy. Exclusive tiers store each block once (about 30 GB effective
  against 24 GB for stock's inclusive tier) and sliding chunk KV needs ~11% less KV per session than an anchored
  context, which together give 22-25 against 18-21 for tuned stock.
- **LVBench: misses.** Sessions ask every ~2 min and slide far, so 67-82% of questions recompute their window on an
  L4 whatever the setup. What helps is a cheaper recompute (the encoder tier, which tuned stock gets too) and fewer of
  them (exclusive tiers and sliding keep the windows of sessions that ask again soon). The capacity is set by the
  tail of recompute latency (~4-5 s on an L4) rather than by queueing, so it is sensitive to the 5 s target (above).
  The full system's 80-session failure (p95 5.02 s) used a different split (21 GB encoder outputs / 3 GB KV, sized
  for a grid to 96).
- **LVBench on the H200: GPU time per question.** At ~1,000+ sessions asking every few minutes almost no window
  survives until its session's next question: 3-10% of prompt tokens come from cache in every setup, and the CPU KV
  tier of stock as shipped got no hits at 400-900 sessions (the full system's 30 GB exclusive tier served 3-5% of the
  tokens it was asked for). Every setup fails with the GPU 94-100% busy, so capacity follows the work per question:
  stock as shipped sends ~19.0K prompt tokens per question, nearly all prefilled (its context grows to 1.5 windows),
  tuned stock 16.6K, sliding chunk KV exactly 15.5K; and the encoder tier skips the vision encoder for 31-32% of video
  items with 96 GB (hit rates over each server's runs), but 23% with the full system's 66 GB, which is why the full
  system falls behind tuned stock here. Sliding's edge is the shorter prompt (no growing context, no restarts), not KV
  reuse. As on RVS-Ego, the right KV/encoder split depends on the load: here all CPU memory as encoder outputs.
- **Near capacity, runs flip.** At the boundary, a run either keeps up or builds a backlog it never clears (p95
  30-75 s, finished < 99%); requests waiting in the backlog hold their decoded video, so server memory grows until it
  hits the scope cap. Boundary points were therefore repeated (H200 at 250: full system 2 of 4, sliding + encoder
  tier 4 of 5; L4 RVS-Ego at 22/26 and stock at 18/22: same outcome twice). LVBench points hold only 20-68 questions
  each, so its boundaries were confirmed with 30-min runs (~4x the questions). The host was shared: the two failed
  full-system runs at 250 coincided with load peaks of 128 and 229 on 128 cores (log mean 80-98, 54-63 during the stock
  runs), which if anything penalises our setups. H200 LVBench (12-09): host load median 35 (max 68); the full system's
  server was OOM-killed by the 220 GB cap at 1500 sessions (an overloaded point that the other setups also failed),
  after which the capacity search was restarted with fixed session lists so no point ran against a dead server.

### Fixes found on 12-02

- **Sync CPU-tier loads stalled the H200.** Sliding + exclusive with synchronous loads (the right trade on an L4)
  ran CPU-sourced relocations before the forward, in ~30 small staging rounds each blocked on pageable `.to()`
  copies: the GPU sat 44% idle and even full cache hits took 1.9 s. Fixes: asynchronous loads on the H200; a fused
  Triton relocation kernel (`reloc_triton.py`: 2.4 ms instead of 30 ms per window on the H200, 15 vs 75 ms on the L4;
  values bitwise equal, keys within one bf16 rounding); pinned non-blocking index copies. An A/B of slide_ec at 225
  sessions (old vs new code, alternated twice) showed no regression (p95 3.52/2.81 s old, 2.86/2.75 s new).
- **A staging race in the asynchronous path** (found by an independent code review): consecutive CPU-sourced loads
  share the staging blocks, and only the blocking copies had kept one load's copy from overwriting blocks the previous
  load was still reading. Fixed (`copy_stream.wait_stream`); recorded accuracy shows no effect. The H200 full-system
  numbers are from the fixed code (tags `_h2h*`, `_v4*`, `_v4c` for 200 and 225); rows tagged `_v2`, `_v3`, `_final`
  and `_sync_v1` are superseded. The L4 full-system runs use synchronous loads, which the race did not affect.
- **Scheduler overhead.** At 250 sessions the exclusive tier's scheduler hooks took 15-18 ms of each ~100 ms engine
  step, mostly sliding lookups (every waiting request is looked up every step); a lookup now skips the older window
  unless the newest is unusable, and soft-exclusive refreshes are spaced to once per 32 steps.
- **Server memory cap.** The 170 GB scope cap OOM-killed servers at 175-250 sessions (96 GB pinned or shared CPU tier
  plus 8 API servers and the backlog); it is 220 GB now. Points that were killed were rerun.
- **Leaked shared memory.** vLLM leaves its `/dev/shm` regions behind when a server stops (209 GB of RAM on the H200
  host; on an L4 the next server found `/dev/shm` full and died). `common/serve.sh` / `stop.sh` remove them.
- **ECCPUConnector race (vLLM 0.34).** When the CPU encoder cache is full, an item the scheduler decided to load can
  be evicted by the same request's own saves before it is loaded ("Encoder cache miss", the engine dies).
  `ec_counted.py` pins an entry on a hit until its load is allocated (`tests/test_ec_counted.py`; upstream note
  `upstream_ec_race.md`). Stock's `offload_ec` runs use the same fix.
- Stock vLLM 0.34 matches 0.29 on the H200 (100 / 120 / 150) and for L4 offload (14); L4 lru rose from 5 to 10 with
  the same KV pool, cause unknown.

### Do the setups change answers?

Answers recorded during the capacity runs, scored by `answers.py <file> --ref offload`. Runs with different session
counts ask different subsets of questions, so raw accuracies are not comparable across setups; each setup is compared
with offload on the questions both answered (accuracy averaged per question; 95% CI, bootstrap over videos).

| Setup − offload | H200, 190 GB | H200, 96 GB | L4, RVS-Ego | L4, LVBench |
|---|---|---|---|---|
| recompute | −0.015 [−0.033, −0.002] (174) | | −0.083 [−0.231, 0.000] (12) | 0.000 (6) |
| lru | −0.012 [−0.030, −0.001] (154) | | 0.000 (27) | |
| lazy | −0.011 [−0.019, −0.003] (179) | | 0.000 (69) | |
| excl | −0.012 [−0.024, −0.003] (177) | | 0.000 (23) | |
| excl_ss | | +0.003 [−0.007, +0.016] (161) | +0.007 [−0.057, +0.064] (51) | |
| slide | −0.005 [−0.025, +0.009] (179) | | 0.000 (42) | 0.000 (55) |
| slide_ec | −0.013 [−0.036, 0.000] (155) | 0.000 [−0.018, +0.013] (161) | −0.020 [−0.075, 0.000] (51) | −0.015 [−0.051, +0.008] (55) |
| slide_excl | | +0.003 [−0.006, +0.012] (161) | −0.009 [−0.037, 0.000] (54) | |
| slide_excl_ec | | | 0.000 [−0.064, +0.053] (54) | |

Against **tuned stock** (the comparison behind the headline). Runs are pooled into groups (`answer_groups.py`):
tuned = the best stock variant behind each capacity (factor 1.25 with vLLM's encoder tier on the H200 and LVBench,
factor 1.25 on the L4), full = the full system's final-code runs, slenc = sliding + encoder tier; then
`answers.py --ref <group>`.

| ours - tuned stock | H200 RVS-Ego | L4 RVS-Ego | L4 LVBench | H200 LVBench |
|---|---|---|---|---|
| full system | +0.003 [-0.013, +0.018] (174) | -0.002 [-0.046, +0.027] (75) | -0.015 [-0.033, +0.001] (408) | -0.002 [-0.012, +0.007] (726) |
| sliding + encoder tier | +0.003 [-0.010, +0.014] (193) | -0.011 [-0.079, +0.021] (89) | -0.020 [-0.050, +0.009] (133) | -0.003 [-0.013, +0.006] (766) |
| default stock | +0.003 [-0.018, +0.029] (159) | -0.009 [-0.028, 0.000] (53) | -0.030 [-0.075, 0.000] (55) | -0.003 [-0.014, +0.009] (689) |

No difference on RVS-Ego, nor on LVBench on the H200, where ~700-770 shared questions give intervals of about ±1 point
(H200 LVBench groups: tuned = `lru_ec` factor 1.25, slenc = `slide_ec`, full = `slide_excl_ec_async`, default =
`offload`; `answer_groups.py` on `cap96/lvb_answers.jsonl`). On the L4 LVBench our setups answer about 1.5-2 points
below tuned stock, consistently but within the intervals. Tuned stock sees 15-19 min of video per question (its
context grows to 1.25 windows before restarting) while sliding chunk KV sees exactly the last 15 min, and LVBench is
the task where history matters (`../lvbench/RESULTS.md`), so part of the gap may be the extra video rather than the
approximation. On the H200 tuned stock sees the same extra video and the difference is −0.002 to −0.003 on ~700
questions, so the extra video does not by itself produce a 1.5-point gap; the L4 gap stays within its interval and may
be noise.


(Shared questions in brackets.) In the table against offload, lru, lazy and excl compute the same KV as offload, yet differ from it by
−0.011 to −0.012 in the uncapped H200 runs, so about ±0.015 is the variation between runs, which the bootstrap over
videos does not cover. Every setup lies within that band on the H200 and within the (wide) L4 intervals: no setup
changes accuracy measurably. The L4 comparisons rest on 12–69 questions.

**GPU correctness tests** (`sliding_tests/run.py`, H200; logs in `results/NVIDIA_H200/sliding_*.log`):
- Relocated KV equals the original bitwise at zero shift (layers 0 and 27 checked). After a slide, relocated layer-0 keys are
  within 4e-4 (relative) of a fresh computation and values are identical; the last layer differs by 10% (keys) and 33%
  (values), which is the context approximation.
- Answers after a 1- or 3-chunk slide vs. recomputing the same prompt: 1 of 20 RVS-Ego and 2 of 40 LVBench answers
  change (5%; two recomputes agree on all); correct answers 16 vs. 17 and 18 vs. 18.
- Stress test with asynchronous scheduling and a 5-window pool: 72 requests, 51 relocations, 0 checksum mismatches,
  no errors.
- The correctness test on the final code (12-02 10:16, `results/sliding_tests/1202-1016`) passes: 1 of 20 RVS-Ego and
  2 of 40 LVBench answers change after a slide.
- Fused relocation kernel vs. the PyTorch reference (`common/vllm_ext/tests/gpu_check_reloc.py`, H200 and L4): values
  bitwise equal; keys differ in 0.0006% of elements by one bf16 rounding (fused multiply-add). Rotation, stress and
  tiered (asynchronous CPU-sourced relocation, after the staging-race fix) tests pass with it.
- CPU unit tests of the connectors: `pytest common/vllm_ext/tests` (65).

### The 8B (Qwen3-VL-8B, H200, 96 GB CPU; `results/NVIDIA_H200/cap96_8b/`)

Does sliding chunk KV change the 8B's answers? (In Hugging Face it cost the 8B −0.024 [−0.048, 0.000] on slid windows;
see below.)
- GPU correctness test on the 8B (final code): relocated KV bitwise equal at zero shift; after a slide, layer-0 keys
  within 5.8e-4 and values identical; answers after a 1- or 3-chunk slide vs. recompute: 0 of 20 RVS-Ego and 2 of 40
  LVBench answers change, correct answers 19 vs. 19 on both.
- Under load, paired with stock vLLM (default) on the same questions: RVS-Ego 0.000 (56 questions, sliding + encoder
  tier at 100–125 sessions; stock overloaded at 100); LVBench at 40 sessions −0.015 [−0.062, +0.034] (65 questions).
- Capacity (RVS-Ego, not tuned for stock): stock as shipped fails at 100 (p95 107 s, GPU 99% busy); sliding + encoder
  tier sustains 100–124.

As with the 2B: no measurable change on RVS-Ego, and LVBench about 1.5 points lower within the interval (stock at the
default factor sees up to 22.5 min of video).

## Earlier measurements and the model (vLLM 0.29, `../kv_sim`, simulator)

**Stock vLLM on 0.29** (sessions or cameras sustained; recompute / GPU prefix cache / + CPU tier). RVS-Ego: H200 100 /
120 / 150, L4 2 / 5 / 14. Camera alerts (a yes/no question every 8 s over the last 32 s at 2 fps, 2.9K tokens): H200
225 / 212 / 249, a tie within run-to-run noise (a repeat of the 249 point failed); L4 18 / 22 / 29. Short contexts
gain little from keeping KV. A load from the CPU tier costs 2–2.6× a cache hit; a recompute costs 6.6× (H200) and
12× (L4) (`../kv_sim/offload.py`).

**What the simulator predicted** (`cachesim.py`, `whatif.py`: vLLM's two tiers replayed on the exact request schedule,
with vLLM's eviction order; it reproduced the measured cached share within 0.01 on both GPUs). Online per-session
eviction policies add ≤ 0.03 of cached tokens over LRU; even an oracle that knows every next question adds 2–4 L4
sessions. Estimated L4 sessions (most sessions whose memory-caused recompute share stays within 2 points; this rule
reproduced the measured stock 14 and GPU-only 5): stock 14, oracle eviction 17, no duplicate GPU/CPU copies 23, no
duplicates + sliding chunk KV 29. The measured counterparts on 0.34 are lower (excl_ss 18–21, slide_excl 22–25): the
model counts memory only, not the latency of CPU loads and misses, which is what binds on the L4.

**Encoder outputs, measured on an L4** (`rebuild.py`, `embeds.py`; one cold 28-chunk window, medians of 6). A full
recompute splits into CPU decode and preprocessing (17%), vision encoder (43%) and LLM prefill (40%). Stored encoder
outputs (deepstack levels included) take 16 KB per visual token, about 220 MB per window (7.9× less than its KV), do
not depend on position, and so slide exactly. Served from them, a cold request takes 1.79 s instead of 3.62 s from
raw frames (LLM prefill alone 1.62 s), with identical prompt tokens and matching answers; a new question on a cached
window takes 0.21 s.

**Sliding chunk KV accuracy in Hugging Face** (`sliding_accuracy.py`, `sliding_check_slid.py`; bf16; all 327 RVS-Ego
"did X happen" questions, first-token P(yes)). On the 252 questions whose window has slid:

| | 8B | 2B |
|---|---|---|
| Accuracy, full recompute / sliding chunk KV | 0.841 / 0.817 | 0.794 / 0.802 |
| Difference [95% CI, bootstrap over videos] | −0.024 [−0.048, 0.000] | +0.008 [−0.014, +0.030] |
| Answers changed (right → wrong / wrong → right) | 10 (8 / 2) | 14 (6 / 8) |
| Answers changed by bf16 noise alone | 0 | 1 |

Sliding chunk KV changes 4–6% of the answers on slid windows and none on the 75 unslid ones; the net effect is within
noise and not consistent across the two models. In fp32, rotated keys equal keys computed at the shifted position to
1e-6 in every layer.

## Limits

- Qwen3-VL-2B (8B for accuracy only, against stock as shipped); one server configuration (8 API servers, block size 16).
- Grids give ranges, not exact capacities. Boundary points were repeated (H200 250, L4 RVS-Ego 18-26, H200 LVBench
  1250 and 1312) or measured for 30 min (L4 LVBench 48, 64); other points ran once. H200 LVBench points were found by
  bisection (search.py from 1000, then fixed lists), so its ranges sit on a ~5-10% grid.
- The H200 host is shared and was oversubscribed during some runs (load 85-150 on 128 cores, logged every 30 s); setups compared at the boundary were run alternately.
- The CPU-memory split (0.22 GB per session of encoder outputs, rest KV) is one fixed rule; on the H200 all CPU memory
  as encoder outputs does one grid step better on RVS-Ego and two bisection steps better on LVBench (1312-1374 vs
  1125-1249).
- RVS-Ego has 10 videos, and its question times are placed at random within 270 s after the evidence. Answers are
  scored only for finished requests; L4 RVS-Ego accuracy comparisons rest on 50-75 questions.

## Files

| File | What |
|---|---|
| `replay.py`, `search.py` | real-time replay (records answers with `--answers`) and capacity search / fixed grid |
| `rvs.sh` | RVS-Ego and LVBench runs per setup (`TASK`, `SETUPS`, `NS`, `CPU_GB`, `EC_GB`, `OUTSUB`) |
| `answers.py` | accuracy of the recorded answers, paired by question against a reference setup |
| `capacity.py` | capacity ranges a-b per setup from the summary rows (`--slo` re-judges at another target) |
| `smoke.py` | one-server smoke test of a setup (cold, hit, eviction, return, slide); `results/smoke_034.jsonl` |
| `sliding_tests/run.py` | GPU correctness tests of sliding chunk KV (rotation, correctness, stress, tiered); `results/sliding_tests/` |
| `chunks.py` | 2 s camera chunks; RVS-Ego 32 s chunks and question schedule |
| `figures.py` | RVS-Ego capacity and cached-share figures (`--version rvs|rvs034`) |
| `analyze.py` | tables of the vLLM 0.29 runs |
| `run.sh`, `profile.sh`, `repeat.sh` | vLLM 0.29 camera/session grids, mixed-configuration profiles, repeats |
| `cachesim.py`, `whatif.py` | exact-schedule cache model; what-if setups and L4 estimates (`results/whatif_l4_grid.jsonl`) |
| `sliding_accuracy.py`, `sliding_check_slid.py` | accuracy of sliding chunk KV in Hugging Face (`results/sliding_{8B,2B}.jsonl`) |
| `rebuild.py`, `embeds.py` | where a full recompute goes; prefill from stored encoder outputs (L4) |
| `results/NVIDIA_H200/rvs.jsonl` | every run point; rows `rvs034.*` are vLLM 0.34 (uncapped), `rvs.*` vLLM 0.29 |
| `results/NVIDIA_H200/cap96/` | capped H200 runs (`rvs.jsonl`; `lvb.jsonl`: LVBench, 12-09; `scout/`: stock at 400) |
| `results/NVIDIA_L4/v034/` | L4 runs on vLLM 0.34: `rvs.jsonl`, `lvb.jsonl` (first runs), `rvs_d.jsonl` (stock tuning, full system and repeats), `lvb_c.jsonl` (full system, 30-min runs), `lvb_e.jsonl` (stock tuning, 30-min runs), `diag/` |
| `results/NVIDIA_{H200,L4}/*.jsonl` | vLLM 0.29 runs (camera8, camera2, session, rvs, profile, repeat) |

Per-request answers (`*_answers.jsonl`, scored by `answers.py`) and server logs are not in git: they sit next to each
`rvs.jsonl` locally and in `$ROOT/raw_results/kv_serve/`.
