# Findings: profiling and KV management for small video VLMs

Results of the two lines of work kept in this repository: where GPU time goes when a small video VLM serves many
camera streams (profiling), and how to keep the KV of many long-memory video sessions in a fixed memory budget (KV
management). Details, confidence intervals and scripts are in each `experiments/<name>/RESULTS.md`.

## Setting

- **Models:** Qwen3-VL 2B / 4B / 8B and Qwen2.5-VL 3B / 7B for profiling; Qwen3-VL-2B (8B for accuracy) for KV.
- **GPUs:** H200 (4.8 TB/s) and L4 (0.3 TB/s; a GCP g2-standard-16 with 62 GB of host memory).
- **Profiling workload:** many fixed cameras, each sending a clip ("window", W seconds, usually 8) to one GPU. Two
  tasks: *alerts* (a yes/no question, 1–13 output tokens) and *descriptions* (free text, up to 512 tokens). Clips are
  UCF-Crime test videos at 320×240; at 2 fps an 8 s alert is 738 prompt tokens, 640 of them visual. vLLM 0.29 with
  CUDA graphs and async scheduling. Cameras per GPU = saturation throughput of a closed loop with 256 requests in
  flight × W.
- **KV workload:** long-memory sessions. Each question needs the last 15 min of video, sent as 28 chunks of 32 s at
  0.5 fps, 320×192 (about 15.5K tokens). Tasks: RVS-Ego (10 Ego4D videos with real questions, a question every ~11 s
  per session) and LVBench (103 videos, 1,548 four-option questions asked 1–14 min after their evidence). Capacity =
  most sessions sustained with ≥ 99% of questions finished and p95 latency ≤ 5 s. Stock vLLM was measured on 0.29 and
  0.34; the KV setups are vLLM 0.34 connectors.

## 1. Where GPU time goes (`decode_anatomy`, `exp3_capacity`)

- **A decode step = memory traffic + a roughly fixed overhead.** step ≈ 1.12 × bytes / bandwidth + 52 µs × layers on
  the H200 (1.22 and 28 µs on the L4; median error ~1%). The overhead (hundreds of small kernels, host work; about 1 ms)
  is similar in ms on both GPUs, so it dominates small models on the H200 (2B batch 1: 2.2 ms vs. a 0.74 ms floor,
  2.9×) and is minor on the L4 (15.2 vs. 11.9 ms, 1.3×). Without CUDA graphs the 2B step is 6.8× slower on the H200;
  async scheduling hides 1.4–3.8 ms of host work per step.
- **With large KV, attention dominates and runs near its floor** (1.1×): 65–78% of the step once batch × context is
  large (2B: B × L ≈ 30K tokens). FP8 weights cut the L4 step as the step model predicts (35–42%) and barely move the
  H200's; FP8 KV cuts attention only 24% (−19% step) on the H200.
- **The task decides the work.** Alerts: decode-only steps are 1–8% of GPU time (2B; 11–22% for the 8B); the encoder
  is about half of the 2B's busy GPU time (14–20% for the 8B, where prefill dominates). Descriptions: decode-only steps
  are 60–77% of GPU time. At high request rates, alert tokens wait on other cameras' encoder and prefill work in the
  same steps (2B: token gap about 10× a decode-only step already at 50% load). The isolated step model predicts
  decode-only steps under load (measured / predicted 0.96–1.09).
- **Capacity** follows visual tokens per camera-second while the GPU is the limit. 2B at 2 fps, W = 8: 877–918 alert
  cameras per H200, 79 per L4; descriptions 432 / 28. H200 / L4: 8–11× for alerts, 13–20× for descriptions. Streaming
  validation puts the real limit at 1.0–1.2× the measured capacity. On the L4, descriptions are bound by KV memory
  (FP8 weights + KV: 1.5–1.7× the cameras); on the H200, FP8 lowers capacity everywhere (0.57–0.86×).
- **Host work limits the fastest configurations.** The 2B at 0.5 fps (about 300 requests/s) falls 15–20% short of
  token scaling because of front-end and engine-core work, and its capacity varies with host load. Token pruning that
  needs the encoder output to build the prompt (EVS) makes every encoding step wait for the GPU: EVS 75% gives the 2B
  1.0× the cameras on the H200 (GPU 70–78% busy) and 1.3× on the L4.

## 2. KV for long-memory sessions (`kv_serve`, `kv_sim`, `long_memory`, `lvbench`)

**Why memory binds.** One token's KV is 112 KB (2B), so a 15-min window is about 1.73 GB. The H200 holds 1.05M tokens
of KV (about 68 windows), the L4 117K (about 7). Camera alerts, with short contexts, gain little from keeping KV: at
most 1.1× on the H200 (within run-to-run noise) and 1.6× from vLLM's CPU tier on the L4.

**Stock vLLM** (RVS-Ego, sessions sustained, recompute / GPU prefix cache / + CPU tier): H200 100 / 120 / 150, L4
2 / 5 / 14, the same on vLLM 0.29 and 0.34 except the L4 prefix cache (10 on 0.34, cause unknown). A load from the
CPU tier costs 2–2.6× a cache hit; a recompute costs 6.6× (H200) and 12× (L4). On the H200 stock vLLM is bound by GPU
time spent on misses (full recomputes of 15–21K tokens).

**Eviction policy does not close the gap.** An exact-schedule cache model reproduces the measured share of cached
tokens within 0.01. In it, online per-session policies add ≤ 0.03 of cached tokens over LRU, and an oracle that knows
every next question adds 2–4 sessions on the L4. Less KV per session closes more of the gap: the model estimated 23
L4 sessions without duplicate GPU/CPU copies and 29 with sliding chunk KV as well, against 14 for stock vLLM. The
measured counterparts below are lower (18–21 and 22–25), because the model counts memory but not the latency of CPU
loads and misses.

**Sliding chunk KV** (`common/vllm_ext/sliding_kv.py`). Each 32 s chunk's KV is computed once and reused while the
chunk stays in the window; when the window slides, chunks move to earlier positions and their keys are rotated
(Qwen3-VL gives all three MRoPE components the same offset, so the move is a plain RoPE rotation). A question after
a slide prefills about one chunk and the question (~570 tokens) instead of the whole window, and windows never
restart. The approximation is that a reused chunk was computed with frames now outside the window in context. In
Hugging Face it changes 4–6% of answers on slid windows (bf16 noise: at most 1 of 252), with a net accuracy change
of −0.024 [−0.048, 0.000] (8B) and +0.008 [−0.014, +0.030] (2B). In vLLM, relocated KV is bitwise equal at zero shift
and layer-0 keys are within 4e-4 after a slide.

**Encoder outputs as a cheaper tier.** Stored vision-encoder outputs take 16 KB per visual token (7.9× less than the
KV) and do not depend on position, so they slide exactly. On the L4, a miss served from them costs 1.8 s instead of
3.6 s (prefill only). vLLM 0.34's ECCPUConnector keeps them in CPU memory; it has a race that kills the engine when
its cache is full, worked around in `common/vllm_ext/ec_counted.py`.

**Exclusive GPU/CPU tiers** (`common/vllm_ext/kv_exclusive.py`) store each block once. They gained only after two
fixes: blocks evicted from the GPU before their CPU copy landed were lost from both tiers, and a CPU hit waited 2–3
scheduler steps (about 1 s each on an L4). The final design keeps the CPU copy but evicts it first, and loads
synchronously on the L4 and asynchronously on the H200 (where synchronous loads of CPU-sourced windows left the GPU
44% idle).

**The full system** is all three in one connector (`kv_exclusive_sliding.py`): sliding chunk KV with relocation
sources in either tier, exclusive tiers, and an encoder-output tier of 0.22 GB per session (at the largest count
tried) with the rest of the CPU budget as KV. Relocation uses a fused Triton kernel (2.4 ms per window on the H200
instead of 30 ms for the PyTorch version).

**Measured capacity** (vLLM 0.34, Qwen3-VL-2B, sessions sustained at p95 ≤ 5 s and ≥ 99% finished; a–b: a sustained,
b + 1 failed; boundary points repeated or measured for 30 min). Stock vLLM is shown as shipped and tuned: its client
can only reuse KV through a shared prefix, so it anchors its context and restarts it at a factor of the window (1.5
by default; 1.25 was best everywhere), and it can use vLLM's own encoder-output tier (with our race fix).

| | Stock vLLM, default | Stock vLLM, tuned | Full system | Gain vs tuned (vs default) |
|---|---|---|---|---|
| H200, RVS-Ego, CPU 96 GB | 100–124 | 200–224 (150–174 without its encoder tier) | 225–249 (250–274 with all CPU memory as encoder outputs) | 1.1×, 1.25× with all CPU memory as encoder outputs (2.3×) |
| L4, RVS-Ego, CPU 24 GB | 14–15 | 18–21 | 22–25 | 1.2× (1.6×) |
| L4, LVBench, CPU 24 GB | 16–23 | 48–63 | 64–79 | 1.3× (4.0×) |
| H200, LVBench, CPU 96 GB | 900–999 | 1250–1311 (all CPU memory as encoder outputs) | 1125–1249 (1312–1374 with all CPU memory as encoder outputs) | 0.9×, 1.05× with all CPU memory as encoder outputs (1.25×, 1.46×) |

Gains are ratios of the sustained counts (the lower ends of the ranges). Tuned stock uses restart factor 1.25 and,
where it helps, vLLM's own encoder-output tier, which runs under load only with our race fix; on the H200 that tier
is most of the gain over stock as shipped, and sliding chunk KV adds 1.25× on top of it. The LVBench gain is one grid step resting on
a ~0.5 s difference in p95 between two 30-min runs at 64 sessions; at a 4.5 s target the order reverses. On the H200,
LVBench is bound by GPU time per question (3–10% of prompt tokens cached in every setup): sliding chunk KV wins only
through its shorter prompt (15.5K tokens against 16.6K for tuned stock, no restarts), one ~5% bisection step that
held in 3 of 3 runs against 0 of 3, and the full system's 30 GB KV share is better spent as encoder outputs.

What limits each: on the H200, GPU time on misses (every setup fails with the GPU 85–100% busy); sliding chunk KV
avoids most recomputes and the encoder tier makes the rest cheaper, and at this scale the encoder tier is the better
use of CPU memory (a 30 GB KV tier holds ~17 windows). On the L4, memory (stock fails with the GPU ~40% busy):
exclusive tiers and sliding chunk KV hold more windows in the same bytes. On LVBench (a question every ~2 min, long
slides) most questions recompute their window on an L4 whatever the setup; the gain comes from cheaper and fewer
recomputes, and is sensitive to the 5 s target. Answers: against tuned stock on the same questions, +0.003 (H200,
174 questions) and −0.002 (L4, 75) on RVS-Ego; on L4 LVBench −0.015 [−0.033, +0.001] (408), consistently 1.5–2 points
lower but within the intervals (tuned stock sees 15–19 min of video against exactly 15 min for sliding chunk KV); on
H200 LVBench −0.002 [−0.012, +0.007] (726), no measurable change. On
the 8B, sliding chunk KV changes 0 of 20 RVS-Ego and 2 of 40 LVBench answers in the GPU test and, under load, 0.000 (56
questions) and −0.015 [−0.062, +0.034] (65) against stock.

Several problems found on the way changed the numbers and are fixed: an encoder-cache race in vLLM 0.34 (the engine
died when the cache was full), synchronous CPU loads stalling the H200, a staging race in the asynchronous path,
scheduler overhead from per-step lookups, leaked `/dev/shm` regions, and a server memory cap that killed servers
near capacity (`kv_serve/RESULTS.md`, "Fixes found on 12-02").

**Does the task need 15 min of history?** On RVS-Ego, "did X happen" questions tie between the last 16 s and the last
15 min for both models, and order questions are mostly guessed. On LVBench the last 15 min beat the last 1 min by 18
(2B) and 19 (8B) points, and the question alone is at chance, so LVBench is the task on which lost history is
measurable.

## 3. Measurement caveats

- Capacity points where the GPU is not fully busy are limited by CPU-side work (front end, load client, host) and vary
  20–40% between sessions; 0.5 fps capacities are host-sensitive (2B 2,035–2,965). Control runs come first and last.
- Short runs overestimate capacity (a backlog grows slowly); the profiler counts completions over ≥ 60 s after warmup.
- Nsight inflates host time when CUDA graphs or async scheduling are off and backs up the engine under load; totals
  use client timings, latencies the untraced part of runs. Decode cells above batch 64 (256 outputs) are invalid.
- The 8B on the L4 is its FP8 checkpoint; on the H200 it is bf16.
- KV capacities are one run per point on a shared machine. L4 points (2–30 sessions) are noisy, and a fixed grid of
  session counts gives ranges, not exact capacities. RVS-Ego has 10 videos, and its question times are placed at
  random within 270 s after the evidence.
- The oracle and no-duplicate setups are simulated; their session counts come from a recompute-share rule calibrated
  on two measured L4 capacities, not from a latency model.

## 4. Directions

- **KV for many long-memory sessions (current).** Prior work keeps long visual memory for one stream (ReKV,
  InfiniPot-V, StreamMem, StreamingVLM, LiveVLM) or manages KV for text sessions (LMCache, CachedAttention, KVFlow,
  Continuum). Serving many long video sessions from scarce memory, with KV that slides with the window, appears open.
  Capacities are reported as ranges of session grids (boundary points repeated or measured longer). Open: the
  limit of the encoder-output tier on the H200 beyond 250 sessions, larger models (8B), and CodecSight's
  comparison point (sliding KV refresh for short windows) on these tasks.
- **Fallback: a measurement study of serving small video VLMs.** The step model, the task-dependent split of GPU
  time, and host work that takes back savings on fast GPUs. It would fit IISWC, ISPASS or a workshop; "Before the
  First Token" (EuroMLSys'26) covers decoding and preprocessing.
- Not done: encoder disaggregation, a test of the step model on a third GPU type, FlashInfer and DeepGEMM on the H200.

## Where things are

| Directory | What |
|---|---|
| `experiments/decode_anatomy` | decode step anatomy, ablations, SGLang check, step model, FP8 (H200, L4); figures |
| `experiments/exp3_capacity` | capacity, decode under load, host cost, validation; UCF-Crime windows (`prepare_data.py`) |
| `experiments/kv_serve` | KV setups under load (RVS-Ego, LVBench; H200, L4), cache model, what-if, sliding-KV accuracy |
| `experiments/kv_sim` | load vs. hit vs. recompute cost per question (`offload.py`); early simulator |
| `experiments/long_memory` | RVS-Ego accuracy vs. visual history (2B, 8B); guessing, labels, reasoning |
| `experiments/lvbench` | LVBench as a streaming long-memory task; pilot accuracy |
| `common/vllm_ext` | vLLM 0.34 connectors: exclusive tiers, sliding chunk KV, encoder-output tier; CPU tests |
| `common/vllm_patches` | vLLM 0.29 patches for the profiling runs: NVTX step markers, EVS fixes |
| `docs/figures` | decode-anatomy figures (`experiments/decode_anatomy/figures.py`) |
