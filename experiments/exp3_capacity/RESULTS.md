# Exp3 results: decode under multi-camera load (D3) and capacity (Q4) (H200 and L4, vLLM 0.29)

Scripts: `run_under_load.sh` + `load_analyze.py` (C3), `run_profile.sh` (C4), `run_frontend_check.sh` /
`run_host_check.sh` (Q4 follow-ups), `run_validation.sh` (P1), `run_profile_evs.sh` (pruning arm), `run_evs_overhead.sh`
(EVS host cost), `run_evs_nosync.sh` (EVS with one wait per step), `run_profile_fp8.sh` (FP8 arm), `step_check.py`
(step model vs. decode steps under load).
Summaries: `results/NVIDIA_H200/`; traces, server and per-request logs: `$ROOT/raw_results/` (same paths).

## C3 (D3): decode under streaming load (Qwen3-VL 2B/8B, 2 fps; Nsight + NVTX step/encoder ranges)

Load is cameras / measured capacity for that model and prompt (alerts W=8: 2B 877, 8B 297; 2B descriptions W=32: 432).
"Decode-only" counts only steps in which every scheduled request generates one token; decode rows that ride along in a step
carrying prefill are counted under "LM forward with prefill", so the decode share is a lower bound.

| Cell | Cameras (load) | Vision encoder | LM forward with prefill | Decode-only steps | Token gap, clean, p50 (mean) | p50 vs. decode-only step |
|---|---|---|---|---|---|---|
| 2B alerts, W=8 | 438 (50%) | 23% | 22% | 8% | 23 ms (17) | 10× |
| 2B alerts, W=8 | 789 (90%) | 37% | 35% | 1% | 32 ms (32) | 11× |
| 2B descriptions, W=32 | 143 (33%) | 8% | 7% | 70% | 2.7 ms (3.2) | 0.9× |
| 2B descriptions, W=32 | 257 (59%) | 15% | 15% | 61% | 3.8 ms (5.1) | 1.0× |
| 8B alerts, W=8 | 148 (50%) | 14% | 37% | 22% | 5.3 ms (9.0) | 1.0× |
| 8B alerts, W=8 | 267 (90%) | 20% | 52% | 11% | 35 ms (31) | 6.4× |

- **For alerts, decode-only steps are 1–8% of GPU time (2B; 11–22% for 8B).** Alerts are 2–11 output tokens against about 740
  prefill tokens per request, so even counting the decode rows inside mixed steps, decode is a small part of alert work and
  speeding up decode kernels cannot raise alert capacity much (Amdahl). For the 2B the vision encoder is about half of the busy
  GPU time, matching its 46% FLOP share; for the 8B it is 14–20% (FLOP share 19%) and LM prefill dominates.
- **How late alert tokens arrive depends on the request rate, not only the load.** For the 2B, the median gap between tokens is
  about 10× a decode-only step already at 50% load: 55 requests/s means nearly every step also carries another camera's encoder
  or prefill work (the encoder is about 40% of the excess). The 8B at 50% load gets 18.5 requests/s and its tokens arrive at the
  decode-only rate; only near saturation (90%) does the gap grow to about 6×. Either way alerts are short, so this barely affects
  alert latency (2B p95 0.53 s at 50% load, 1.2 s at 90%).
- **For descriptions, decode-only steps are 61–70% of GPU time** and tokens arrive at the decode-only rate (median), with a
  tail (mean 1.1–1.4×). Decode speed sets description capacity. These two cells ran at 33% and 59% of the remeasured capacity
  (they were sized from the old, undercounted capacity of 286), so this does not cover descriptions near saturation.
- **Which D1 regime the server is in.** The decode-only step under load is 2.3–2.9 ms for 2B alerts (decode batch about 5–19,
  contexts about 0.8K tokens: D1's small-batch, fixed-cost regime) and 2.9–3.8 ms for 2B descriptions (batch about 7–17 with
  about 3K-token contexts, B × L up to about 50K: entering the large-KV regime). Both match the isolated C1 steps.
- **The isolated-step model predicts decode-only steps under load** (`step_check.py`, `results/step_check.txt`; 14 C3 cells on
  both GPUs, each step predicted from its own decode batch and a typical context): median measured / predicted step is
  0.96–1.09, and GPU kernel time / predicted 0.78–0.98 (the rest is idle time between steps).
- **Measurement caveat:** Nsight capture slows the engine, and the system backs up during the traced window (this produced
  bogus "18–24% late" and p95 of 20–60 s). Kernel durations and the work split are valid; latency and token gaps are taken from
  the untraced first 26 s of each run (0% late in every cell).

## C4 (Q4): saturation capacity (alert, W=8 s; cameras per H200 = windows/s × 8)

| Model | 0.5 fps | 1 fps | 2 fps | 4 fps | Tokens/s at 2 fps |
|---|---|---|---|---|---|
| Qwen3-VL-2B | 2,261–2,965 (host-sensitive) | 1,696–1,749 | 871–908 | 418 | 81K |
| Qwen3-VL-4B | 1,788–1,794 | 1,002 | 507–543 | 237 | 47K |
| Qwen3-VL-8B | 790–1,108 (host-sensitive) | 596 | 297–301 | 133 | 27K |
| Qwen2.5-VL-3B | 1,092–1,105 | 585 | 281–315 | 125 | 29K |
| Qwen2.5-VL-7B | 746–751 | 396 | 190 | 81 | 20K |

Ranges = repeated measurements (main profile, the 16K-budget controls, the quiet-host rerun). Detailed descriptions (W=32 s, 100–400
output tokens, remeasured with the fixed counter): 2B 1,330 (0.5 fps) / 432 (2 fps); 4B 774 / 265; 8B 618 / 188; Qwen2.5-VL-3B 1,045 / 296;
7B 603 / 194, about 1.5–3× fewer cameras than alerts at the same frame rate.

- **Q4: fewer tokens → proportionally more cameras, as long as the GPU stays the bottleneck.** Each model runs at a constant
  number of tokens/s. 4B: 0.5 fps gives 3.5× the cameras of 2 fps; Qwen2.5-VL-3B 3.9×; 7B 4.0×.
- **The exception is the fastest config, Qwen3-VL-2B at 0.5 fps (about 280–370 requests/s): it is host-sensitive.** Its measured capacity
  varies with host load: 2,261 / 2,245 cams (GPU 63–70% busy) while other jobs loaded the host, and 2,785 / 2,965 (GPU 87–90%) with a quieter host. GPU-bound settings (1, 2 fps) reproduce within ±3% across
  the same runs. Streaming validation agrees with the quiet-host numbers: 0% late at 2,713, 56% late at 3,165.
  - So on a quiet host the 2B reaches about 2,800–3,000 cameras at 0.5 fps, about 15–20% short of pure 1/tokens scaling (about 3,500). The gap is host-side
    work per request (front-end video decode about 16–19 cores, engine core about 1.3 cores), which starts to matter at about 350 requests/s.
  - **Not the front end's process count:** 16 instead of 8 API processes changed nothing (2,245 vs. 2,261, same session conditions).
    Not the load generator (14% of one core). Not "too many requests in flight": closed-loop throughput *rises* with concurrency
    (64 → 1,164; 128 → 2,014; 192 → 2,558; 256 → 2,965 cams).
  - Shared-memory tensor transport (`--mm-tensor-ipc torch_shm`) is far worse (573 cams; front end about 101 cores). py-spy: about 60% of
    the engine core's Python time is deserializing incoming requests (video tensors); scheduling is about 3%.
  - **Validation of the other configs:** the knee is at 1.0–1.2× of the profile for 2B at 2 fps, 8B at 2 fps and Qwen2.5-VL-7B at 0.5 fps.
    The 30-min profile predicts capacity.
- Content-aware dropping costs the same per token as uniform (same tokens/s), so its capacity just follows its token count.
- **Post-encoder pruning and capacity**, all points on the same server settings (16K step budget, media never split
  across chunks; tag `ctl16k` for the uniform points; 7B at 85% GPU memory). Cameras per H200, 2 fps unless stated:

  | Model, task | 2 fps | EVS 25% | 50% | 75% | 90% | VidCom2 50% | 75% | 90% | 1 fps | 0.5 fps |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Qwen3-VL-2B alerts | 915 | 754 | 878 | 928 | 960 | 806 | 918 | 994 | 1,733 | 2,490 |
  | Qwen3-VL-8B alerts | 332 | 364 | 442 | 554 | 596 | 428 | 516 | 590 | 634 | 1,138 |
  | Qwen2.5-VL-7B alerts | 223 | 251 | 292 | 339 | 374 | | | | 429 | 779 |
  | Qwen3-VL-2B descriptions | 437 | 488 | 538 | 640 | 612 | 575 | 703 | 677 | 840 | 1,206 |
  | Qwen3-VL-8B descriptions | 191 | 223 | 274 | 358 | 422 | 270 | 341 | 408 | 354 | 613 |
  | Qwen2.5-VL-7B descriptions | 192 | 211 | 246 | 293 | OOM | | | | 345 | 597 |

  Earlier runs (Qwen3-VL-4B: 543 / EVS 50% 658 / 75% 780 / 0.5 fps 1,788; Qwen2.5-VL-3B: 315 / 364 / 409 / 1,092) agree.
  Repeats: 7B EVS 50% descriptions 244 and 246.
- **EVS 75% gives 1.0× (2B), 1.67× (8B) and 1.52× (7B) the alert cameras of 2 fps (at most 1.8× at 90%; descriptions
  up to 2.2×). 0.5 fps, which gives the LM the same token count as EVS 75%, buys 2.7–3.5×**, because the vision encoder
  still runs on every frame with EVS. Against C3's GPU-time split (2 fps alerts at 50% load), cutting the
  prefill-carrying forward 4× should give about 1.6× for the 8B (measured 1.67×) and about 1.45× for the 2B (measured
  1.0×). Per accuracy point (UCF-Crime alerts): 1 fps gives 1.9× at −0.006 to −0.014 AUROC, more cameras than EVS 75% at a
  similar loss.
- **Why the 2B gets less (phase D, `run_evs_overhead.sh`, `run_evs_nosync.sh`, `results/NVIDIA_H200/host_check/`):**
  with EVS the GPU is busy 70–77% of the time (alerts) instead of 98–100%. EVS decides per video how many tokens each
  frame keeps, and the CPU needs those counts to build the step's prompt, so every step that encodes video waits for the
  encoder. vLLM's `_postprocess_video_embeds_evs` waits several times per video (boolean-mask indexing, pageable
  copies); py-spy put 27% of the engine core's samples on its first wait (`emb = emb[retention_mask]`).
  `common/vllm_patches/evs_nosync.py` (`EVS_NOSYNC=1`) waits once per encoder batch with identical output (2,704 videos
  compared at full load). Same session:

  | Qwen3-VL-2B, H200 | 2 fps | EVS 75% (vLLM) | EVS 75% (one wait) | EVS 50% (one wait) |
  |---|---|---|---|---|
  | Alerts, cameras (GPU busy) | 912 (100%) | 979 (78%) | 1,030 (77%) | 942 (80%) |
  | Descriptions, cameras (GPU busy) | 426 (100%) | 667 (88%) | 699 (87%) | |

  One wait instead of several adds about 5% (about the run-to-run spread) and leaves the GPU as idle; py-spy then puts
  35% of the engine core's samples on the one wait. So the cost is not the number of syncs. A later
  check (`TAGS=cost_evs run_evs_overhead.sh`, `common/vllm_patches/select_cost.py`) separated the wait from the rest
  by computing EVS's mask and waiting for it while keeping every token: on the H200 that alone costs 8% of capacity (GPU 87% busy), and real EVS idles the GPU twice as much,
  so both the wait and the host work after it (building the shortened prompt) cost; on the L4 the wait alone costs
  nothing. Avoiding both needs the prompt to be known before the encoder runs, for example by choosing tokens from
  pixels in the front end, which cost nothing on either GPU. The 8B's longer steps hide most of this, so it tracks the encoder
  bound.
- **EVS needs memory the scheduler does not budget:** videos are admitted by their pruned token count while the encoder runs
  on every frame, so encoder batches grow with the pruning rate. The 7B with EVS 90% ran out of memory in the encoder on
  descriptions (85% GPU memory); see the L4 arm below for the same failure on the 3B.
- Descriptions follow the same pattern: EVS 75% gives 1.5–1.9×, 0.5 fps 2.8–3.2×. For the 2B, EVS also makes
  descriptions loop, which costs decode time.
- Measurement caveats (counting fix, why runs are long, host sensitivity): `docs/findings.md`, measurement caveats.

## L4 (raw: `results/NVIDIA_L4/`; Qwen3-VL 2B / 4B, Qwen2.5-VL-3B)

The L4 runs at its 72 W power cap under load (SM clock median 1.14 of 2.04 GHz during the capacity profile).

**C4 capacity** (cameras per L4; ratio = H200 / L4 for the same configuration):

| | 0.5 fps | 1 fps | 2 fps | 4 fps | dd50 | dd25 | Tokens/s | H200 / L4 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-2B alerts | 295 | 157 | 79 | 39 | 121 | 170 | 7.0–7.7K | 10.7–11.1× (7.7–10× at 0.5 fps, H200 host-limited) |
| Qwen3-VL-4B alerts | 158 | 88 | 45 | 23 | 68 | 95 | 4.1–4.2K | 10.2–11.4× |
| Qwen2.5-VL-3B alerts | 123 | 63 | 32 | 16 | 52 | 76 | 3.3–3.7K | 7.7–9.3× |
| Qwen3-VL-2B descriptions | 104 | | 28 | | | | 2.4–2.5K | 12.9–15.3× |
| Qwen3-VL-4B descriptions | 44 | | 13 | | | | 1.0–1.2K | 17.7–19.9× |
| Qwen2.5-VL-3B descriptions | 77 | | 22 | | | | 2.0–2.2K | 13.6× |

- Cameras scale with 1 / tokens (0.5 fps gives 3.5–3.8× the cameras of 2 fps); no L4 configuration is host-limited
  (at most 37 requests/s, front end ≤ 1.5 cores).
- Alerts (encoder + prefill work) land at 8–11× the H200 gap, descriptions (decode work) at 13–15×: 16× bandwidth, 8×
  peak compute at spec clocks. The 4B's descriptions go beyond 16× because its 58K-token KV cache holds only about 17
  description requests (about 3.3K tokens each).

**P1 validation** (late = answer after W):

| Configuration | 0.6× | 0.8× | 1.0× | 1.2× |
|---|---|---|---|---|
| 2B 2 fps, W=8 (capacity 79) | 0% (p95 0.58 s) | 0% (0.91 s) | 0% (2.5 s) | 29% (11 s) |
| 2B 0.5 fps, W=8 (capacity 294) | 0% (0.58 s) | 0% (0.93 s) | 0% (3.6 s) | 46% (12.6 s) |
| 4B 2 fps, W=8 (capacity 45) | 0% (1.6 s) | 0% (2.3 s) | 1.1% (6.8 s) | 68% (14.9 s) |

The knee is between 1.0× and 1.2× of the profile, as on the H200.

**C3 under load** (2 fps; token gap = untraced median / traced decode-only step):

| Cell | Requests/s | Encoder | Fwd with prefill | Decode-only | Token gap | p95 latency |
|---|---|---|---|---|---|---|
| 2B alerts, 50% (39 cameras) | 4.9 | 19% | 24% | 33% | 1.0× | 0.52 s |
| 2B alerts, 90% (71) | 8.9 | 41% | 45% | 8% | 3.4× | 1.18 s |
| 4B alerts, 50% (22) | 2.8 | 11% | 38% | 45% | 1.0× | 1.48 s |
| 4B alerts, 90% (40) | 5.0 | 24% | 69% | 4% | 5.1× | 4.87 s |
| 2B descriptions, 50% (14) | 0.44 | 10% | 10% | 69% | 1.0× | 13 s |
| 2B descriptions, 90% (25) | 0.78 | 15% | 20% | 60% | 0.7× | 23 s |
| 4B descriptions, 50% (6) | 0.19 | 4% | 11% | 77% | 1.0× | 23 s |
| 4B descriptions, 90% (11) | 0.34 | 8% | 20% | 67% | 0.9× | 34 s |

- Same picture as the H200: descriptions are decode work (60–77% decode-only); alerts become encoder + prefill work as
  load rises, and their tokens slow down (3.4–5.1×) once most steps carry other cameras' encoder or prefill work. At
  50% load the L4 sees 3–5 requests/s, so alert tokens arrive at the decode-only rate (the H200 2B at 55 requests/s:
  10×). At low load the alert decode batch is about one request, so decode-only steps are a larger share (33–45%).
- Gaps below 1× (2B descriptions at 90%): the traced window built a backlog (decode batch about 20) while the untraced
  part ran at a smaller batch. Description cells have 10–44 untraced requests.

**EVS arm** (same server settings for all points: 16K step budget, media never split across chunks, 75% GPU memory):

| Model | 2 fps | 2 fps + EVS 50% | 2 fps + EVS 75% | 0.5 fps |
|---|---|---|---|---|
| Qwen3-VL-2B | 80.5 | 97.3 (1.2×) | 107.8 (1.3×) | 281 (3.5×) |
| Qwen2.5-VL-3B | 29.4 | 36.2 (1.2×) | out of memory | 124 (4.2×) |

- Lower frame rate wins on the L4 too. The 2B's EVS gain (1.3×) is closer to the encoder-limited 1.45× than on the H200
  (1.0×), consistent with a per-request EVS overhead that weighs less on the slower GPU (not profiled).
- EVS needs memory the scheduler does not budget: videos are admitted by their pruned token count while the encoder runs
  on every frame, so encoder batches grow with the pruning rate. At the default 85%, Qwen2.5-VL-3B's EVS servers ran out
  of memory in the encoder (the arm was then rerun at 75% for both models); at 75%, Qwen2.5-VL-3B with 75% pruning still did (the process reached 21.6 GB against a
  16.5 GB budget). The 16K-budget controls at 75% memory match the main profile within 2% (2B) and 9% (3B, 2 fps).

## FP8 arm (`run_profile_fp8.sh`; default server settings, 2 fps; same-session bf16 control `ctlfp8`)

Official FP8 checkpoints (LM linear layers FP8, vision encoder and lm_head bf16); decode-step results in
`decode_anatomy/RESULTS.md` (C6). Cameras per GPU, ratio to bf16 in parentheses; KV cache size in tokens from the server log.

| GPU, model | Task | bf16 | FP8 weights | + FP8 KV | FP8 weights, Marlin |
|---|---|---|---|---|---|
| H200 Qwen3-VL-2B | alerts W=8 | 899 | 763 (0.85) | 752 (0.84) | 630 (0.70) |
| | descriptions W=32 | 433 | 369 (0.85) | 372 (0.86) | 351 (0.81) |
| | KV tokens | 1.05M | 1.06M | 2.13M | 1.06M |
| H200 Qwen3-VL-8B | alerts | 332 | 244 (0.73) | 241 (0.73) | 188 (0.57) |
| | descriptions | 193 | 111 (0.57) | 129 (0.67) | 127 (0.66) |
| | KV tokens | 0.72M | 0.77M | 1.54M | 0.77M |
| L4 Qwen3-VL-2B | alerts | 78.9 | 77.1 (0.98) | 77.6 (0.98) | (default) |
| | descriptions | 28.3 | 27.8 (0.98) | 42.1 (1.49) | |
| | KV tokens | 116K | 129K | 251K | |
| L4 Qwen3-VL-4B | alerts | 44.3 | 38.5 (0.87) | 40.3 (0.91) | |
| | descriptions | 13.1 | 15.0 (1.15) | 22.0 (1.68) | |
| | KV tokens | 58K | 77K | 148K | |

(L4 at 128 requests in flight. H200 points with the GPU under 90% busy because of host load were rerun: 2B FP8 + KV alerts
355 → 752, 2B FP8 descriptions 305 → 369; the first 2B bf16 description control, 272 at a 2.3 s median latency, was rerun: 433.)

- **On the H200, FP8 lowers capacity everywhere (0.57–0.86×)**, with either kernel. Alerts are encoder and prefill work,
  where the FP8 GEMMs (with activation quantization, or weight dequantization in Marlin) are slower than bf16 cuBLAS at
  these sizes (prefill not traced). Descriptions are decode work at batches of up to 256 requests, where the FP8 steps are already slower
  than bf16 at batch 64 (C6). The H200's description batch is not limited by KV memory, so FP8 KV's extra capacity does
  not help.
- **On the L4, FP8 weights leave alerts unchanged or lower (0.87–0.98×) and add little to descriptions (2B 0.98×, 4B
  1.15×), while FP8 KV raises descriptions 1.5–1.7×.** The faster decode step (−35 to −42% at batch 1) does not show up as cameras because
  the description batch is limited by KV memory (2B: about 35 descriptions of about 3.3K tokens in 116K tokens); doubling
  the KV cache doubles the batch. The 4B's FP8 weights free 19K tokens of KV (1.15×).
- Accuracy cost: none for FP8 weights; FP8 KV costs the 2B 0.013 alert AUROC at W=8 (UCF-Crime).
