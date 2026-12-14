# Decode anatomy results (D1, D2; H200 and L4, vLLM 0.29)

Summaries are in `results/`; Nsight traces (`.nsys-rep`, `.sqlite`) and server logs are in `$ROOT/raw_results/` under the same
paths (pass that directory to `analyze.py` to re-analyze).

## A2 tooling gate (raw: `results/tooling_check/`)

Cell: Qwen3-VL-2B, batch 16, 4K-token context, 256 output tokens, vLLM 0.29 (FlashAttention 3, full CUDA graphs, async scheduling).

| Measurement | Decode step (median) |
|---|---|
| Client, no profiler (3 reps) | 3.97–4.00 ms (earlier offline sweep: 3.90 ms) |
| Client, under Nsight | 4.03 ms |
| Nsight trace (60 steps, split at the sampler kernel) | 4.04 ms; GPU busy 3.80 ms, idle 0.25 ms (6%) |

**Gate verdict: pass.**
- Both Nsight Systems 2024.5 (`--cuda-graph-trace node`, profiler range via vLLM `--profiler-config '{"profiler":"cuda"}'`)
  and the PyTorch profiler see every kernel inside the CUDA graphs: 22.3K of 23.8K kernels have graph node IDs.
- The traced step matches the client to within about 1%.
- The profiler start/stop stalls the engine once; that stall falls outside the analyzed window.
- First look (one cell only): FlashAttention-3 (forward + split-KV combine) is about half of the step at B=16 / 4K,
  more than an earlier roofline estimate suggested. C1 will check this across batch and context.

## C1 decode anatomy (raw: `results/NVIDIA_H200/anatomy/`, figure `docs/figures/d1_decode_anatomy.png`)

Four models × batch {1, 4, 16, 64} × context {1K, 4K, 16K}, plus mixed-length batches. Each cell is timed 5× by the client and its last rep
is traced with Nsight (median over ~100 steady decode steps). Client and trace agree within 4% for uniform batches
(one mixed-length cell: 8%).
The reference cell (2B, B=16, 4K) gives 4.01 ms vs. 3.97 ms in A2, so runs on the neighboring GPU didn't perturb it.
**B=256 cells are invalid:** with 256 output tokens, early requests finish before the last ones finish prefill, so the
traced batch is smaller than 256 (client 5.85 vs. trace 4.26 ms). They are excluded.

**1. A fixed tax of about 1 ms per step that doesn't depend on bytes moved.** At B=1 / 1K context:

| | Step | Linear vs. its bandwidth floor | Attention | Norm/rope/act + KV write | GPU idle | lm_head + sampling |
|---|---|---|---|---|---|---|
| Qwen3-VL-2B | 2.19 ms | 1.08 ms, 1.7× | 0.36 ms (13× its KV floor) | 0.30 ms | 0.24 ms | 0.20 ms |
| Qwen3-VL-4B | 3.81 ms | 2.41 ms, 1.5× | 0.46 ms | 0.39 ms | 0.31 ms | 0.22 ms |
| Qwen3-VL-8B | 5.40 ms | 3.87 ms, 1.3× | 0.47 ms | 0.39 ms | 0.30 ms | 0.35 ms |
| Qwen2.5-VL-3B | 3.19 ms | 1.89 ms, 1.6× | 0.44 ms | 0.38 ms | 0.28 ms | 0.20 ms |

- About 390 kernels per step (2B; 530 for 4B/8B). Attention's floor is about 6 µs per kernel × 2 kernels × layers.
- The parts that don't scale with bytes (attention minimum + elementwise + idle) are about 0.85–1.1 ms: **40% of the 2B step,
  20% of the 8B step**. The linear layers miss their bandwidth floor by 1.3–1.7×, and by more for smaller GEMVs.
- **Implication:** for alerts (B small, short answers), the decode step of a 2B model can be cut about 2× only by fusion,
  persistent kernels, or fewer launches, not by KV tricks.

**2. With large KV, attention dominates and is already efficient.**
- At B=16 / 16K: attention is 7.2 of 9.2 ms (2B), 9.2 of 12.7 (4B), 9.3 of 14.3 (8B), running at **1.1× its KV-bandwidth floor**.
- Rule of thumb: KV starts to matter once B × L × KV bytes per token approaches the weight bytes. For 2B that is about B × L ≈ 30K tokens,
  for example 8 streams × 4K tokens.
- In that regime, KV bytes are the lever, so pruning, quantization or FP8 helps nearly proportionally (C2 tests FP8).

**3. KV bytes per token are what matter between models.** At B=16 / 16K, Qwen2.5-VL-3B (36 KB/token) spends 2.7 ms on attention,
while Qwen3-VL-2B (112 KB/token) spends 7.2 ms, a 2.65× gap for 3.1× more bytes. The smaller model has the slower step there (9.2 vs. 5.6 ms).

**4. Small items.**
- lm_head (152K vocabulary) is 0.15–0.30 ms; sampling (greedy) is 0.05–0.11 ms. Together about 7–10% at B=1, less beyond.
- Mixed-length batches (contexts spread over L/4–L): attention runs at 1.5–1.7× its floor vs. 1.1–1.3× for uniform batches,
  so heterogeneous batches cost a little extra.

## C2 ablations (raw: `results/NVIDIA_H200/ablation/<config>/`)

Client-measured decode step (ms, median of 5 reps). Nsight inflates host-side time when graphs or async scheduling are off,
so totals use client timings; kernel times come from the traces.

| Cell | default | eager | no async | V1 runner | FP8 KV | top-p 0.9 |
|---|---|---|---|---|---|---|
| 2B B=1 L=1K | 2.11 | 14.41 | 3.52 | 2.11 | 2.25 | 2.22 |
| 2B B=16 L=16K | 9.21 | 16.15 | 12.35 | 9.18 | 7.43 | 9.33 |
| 2B B=64 L=1K | 4.38 | 16.72 | 8.21 | 4.35 | 4.10 | 4.59 |
| 8B B=1 L=1K | 5.31 | 18.38 | 7.32 | 5.28 | 5.47 | 5.42 |
| 8B B=16 L=16K | 14.37 | 20.66 | 17.04 | 14.19 | 12.03 | 14.32 |
| 8B B=64 L=1K | 8.27 | 20.96 | 11.97 | 8.10 | 7.86 | 8.30 |

- **CUDA graphs:** without them kernel times are unchanged but the GPU idles about 15 ms per step → 6.8× (2B) / 3.5× (8B) slower at B=1.
  Every small-model number depends on full CUDA graphs.
- **Async scheduling hides 1.4–3.8 ms of host work per step** (scheduler, input prep, output processing). That is as large as the
  whole 2B GPU step, and it grows with batch (2B: +1.4 ms at B=1, +3.8 ms at B=64 against a 4.4 ms GPU step). For small
  models host work per step is close to GPU work per step even with async on (3.8 vs. 4.4 ms at 2B B=64); if it ever exceeds GPU
  work, it shows up again. Exp3's host-sensitive 2B 0.5 fps capacity is the serving-level version of this.
- **The V1 vs. V2 model runner makes no difference** (≤ 2%).
- **FP8 KV (half the KV bytes, the "free" KV compression):** −19% (2B) / −16% (8B) at B=16 / 16K; attention −24% (7.19 → 5.46 ms),
  not −50%: the FP8 decode attention kernel is less bandwidth-efficient. +3–7% *slower* at short context (dequant overhead). It does
  double KV capacity (B=64 / 16K fits: 23.4 ms 2B, 33.0 ms 8B).
  So FP8 is a weak way to cut KV time on this stack, and it is *not* a bound on token-level KV pruning: removing KV entries keeps
  the bf16 kernel, which runs at 1.1× its floor, so attention would shrink about in proportion. The bound for KV pruning is
  attention's share of the step: up to 65–78% at large B × L, 9–16% at B=1 / 1K.
- **Top-p sampling (152K vocab):** +3–7% vs. greedy.
- **FlashInfer attention: not measured (dropped).** vLLM's FlashInfer backend JIT-compiles its kernels. With the system CUDA 12.6 nvcc
  it fails in ptxas (sm90 PTX); with the venv's CUDA 13.2 nvcc as CUDA_HOME, the toolkit headers and FlashInfer's bundled CCCL
  disagree ("CUDA compiler and CUDA toolkit headers are incompatible"). Fixing it means assembling a consistent toolchain; skipped as
  low priority (FA3 is vLLM's default and what everything else uses).

## SGLang spot check (SGLang 0.5.9 in its own venv, recipe in `run_sglang.sh`; default backends; raw: `results/NVIDIA_H200/sglang/`)

Client-measured decode step, same cells as C1 (random-token contexts, 256 output tokens, greedy):

| Cell | vLLM 0.29 | SGLang 0.5.9 | SGLang / vLLM |
|---|---|---|---|
| 2B B=1 L=1K | 2.12 ms | 2.24 ms | 1.06 |
| 2B B=16 L=16K | 9.21 | 10.75 | 1.17 |
| 2B B=64 L=4K | 9.58 | 11.80 | 1.23 |
| 8B B=1 L=1K | 5.32 | 5.48 | 1.03 |
| 8B B=64 L=4K | 14.97 | 17.75 | 1.19 |

**The batch-1 floor is not vLLM-specific:** SGLang's step is within 3–6% of vLLM's at batch 1 (about 2.2 ms for 2B) and up to
24% slower at batch 64. This is consistent with the about 1 ms fixed per-step cost coming from kernel granularity rather than from one
engine, but it compares total step time only (SGLang was not traced), and both engines use similar attention and GEMM kernels.

## L4 (raw: `results/NVIDIA_L4/`; same scripts with `SMALL_GPU=1 run_gpu.sh`)

GCP g2-standard-24 (2× L4, 24 GB, 0.3 TB/s, 72 W), Qwen3-VL 2B / 4B and Qwen2.5-VL-3B (the 7B / 8B leave too little memory
for a KV cache). FlashAttention 2 (Ada has no FlashAttention 3). 2 s trace windows (steps are about 7–12× longer than on
the H200). Client and trace agree within 5%; the anatomy was run twice (median difference 0.06%). The L4 sits at its
72 W power cap whenever it is busy (SM clock 1.1–1.5 of 2.04 GHz); memory-bound decode is not affected much.

**C1.** The fixed per-step cost is about the same in ms as on the H200, so it is a small share of a 7–12× longer step.

| Qwen3-VL-2B, B=1, L=1K | H200 | L4 |
|---|---|---|
| Step (floor) | 2.19 ms (0.74) | 15.16 ms (11.91) |
| Step / floor | 2.9× | 1.3× |
| Linear layers / their floor | 1.7× | 1.2× |
| Small kernels + idle + attention minimum | ~0.95 ms (~40%) | ~0.95 ms (~7%) |

- Linear layers run at 1.2–1.25× their floor in every cell (1.36× at B=64); attention at 1.1–1.3× once KV is large.
- Large KV: attention is 65–69% of the step at B × L ≈ 64K tokens (2B: 33.1 of 48.2 ms at B=16 / 4K).
- lm_head is 16% of the 2B step at batch 1. Kernels per step: 359–416 (2B), 455–529 (4B, Qwen2.5-VL-3B).
- KV capacity: 116K tokens (2B), 58K (4B), 239K (Qwen2.5-VL-3B, 36 KB/token). The 4B cannot run B=16 / 4K or B=64 / 1K.

**Step model (both GPUs, figure `docs/figures/d1_step_model.png`).** A least-squares fit of
step = k × (weights + KV bytes) / peak bandwidth + u × layers over all uniform C1 cells:

| GPU | k | u (per layer) | median / max error | cells |
|---|---|---|---|---|
| H200 | 1.12 | 52 µs (50–54 µs in per-model fits) | 0.9% / 5.0% | 45 |
| L4 | 1.22 | 28 µs | 1.3% / 9.1% | 24 |

The per-layer term is about 13 kernels per layer at a few µs minimum each, plus the linear layers' small-batch excess; it
is most of a small model's step on the H200 and a few percent on the L4. Prediction for an L40S (0.86 TB/s): 2B batch-1
step 5.7–6.4 ms.

**C2** (client-measured step, ms):

| Cell | default | eager | no async | FP8 KV | FlashInfer (bf16) |
|---|---|---|---|---|---|
| 2B B=1 L=1K | 15.12 | 33.27 | 16.86 | 15.81 | 15.98 |
| 2B B=1 L=16K | 22.12 | 36.95 | 24.14 | 19.53 | 23.02 |
| 2B B=16 L=1K | 24.51 | 38.72 | 26.80 | 21.19 | 24.69 |
| 2B B=16 L=4K | 48.90 | 49.95 | 51.41 | 33.70 | 47.14 |
| 2B B=64 L=1K | 50.66 | 52.26 | 54.12 | 36.15 | 51.65 |
| 4B B=1 L=1K | 33.62 | 42.24 | 36.39 | 34.45 | 34.74 |
| 4B B=1 L=16K | 42.62 | 46.83 | 44.89 | 39.26 | 43.76 |
| 4B B=16 L=1K | 46.16 | 48.01 | 48.64 | 41.66 | 46.08 |

- **CUDA graphs:** 2.2× at 2B B=1 (H200: 6.8×); 2–4% at large batch.
- **Async scheduling** hides 1.7–3.5 ms of host work per step, as on the H200, but that is only 5–12% of an L4 step.
- **FP8 KV:** −29–31% at the largest-KV cells (attention 33.1 → 17.1 ms), −8–14% at moderate KV, +2–5% at B=1 / 1K.
  vLLM picks FlashInfer for FP8 KV on the L4 (FlashAttention 2 has none), so this changes the kernel as well as the
  bytes. The bf16 FlashInfer column separates the two: the kernel switch alone is −4% to +6% (FlashInfer adds about
  1.5–1.8 ms of GPU idle per step and is up to 8% faster on attention); FP8 against bf16 FlashInfer cuts attention 44–46%
  and the step 28–30% at the largest-KV cells, close to proportional to the bytes. The H200's smaller FP8 gain (attention
  −24%) is therefore FlashAttention 3's FP8 kernel, not FP8 itself.

## C6 FP8: halving the weight bytes as a test of the step model (H200 and L4; figure `docs/figures/d4_fp8.png`)

Official Qwen3-VL FP8 checkpoints (LM linear layers in FP8 with 128×128 block scales; vision encoder and lm_head in bf16),
without and with FP8 KV cache, against a same-session bf16 control (`run_ablation.sh GPU bf16 fp8w fp8w_kv fp8w_marlin`).
The step model was refit on the bf16 cells and its FP8 predictions written before the runs (`results/fp8_predictions.txt`;
measured columns: `python predict_fp8.py --measured`). The bf16 controls reproduce C1 within 0.4% on both GPUs.

Kernels: vLLM's first choice on Hopper (DeepGEMM) JIT-compiles at server start and fails with this host's CUDA toolkits, so
the H200 default is W8A8 block FP8 in CUTLASS (activations quantized per token group by extra kernels). `fp8w_marlin`
forces weight-only FP8 (Marlin: bf16 activations, weights dequantized in the GEMM), which is vLLM's default on the L4.

| Cell | bf16 | FP8 w, predicted | FP8 w, default kernel | FP8 w, Marlin | FP8 w + KV, predicted | FP8 w + KV, measured |
|---|---|---|---|---|---|---|
| H200 2B B=1, 1K | 2.19 | 1.96 (−14%) | 2.31 (+5%) | 2.08 (−5%) | 1.95 | 2.44 |
| H200 2B B=16, 1K | 2.79 | 2.43 (−12%) | 3.38 (+21%) | 2.66 (−5%) | 2.18 | 3.37 |
| H200 2B B=16, 16K | 9.16 | 8.99 (−4%) | 9.73 (+6%) | 9.09 (−1%) | 5.46 (−41%) | 8.10 (−12%) |
| H200 2B B=64, 1K | 4.39 | 3.90 (−8%) | 5.04 (+15%) | 5.05 (+15%) | 2.92 | 4.76 |
| H200 8B B=1, 1K | 5.40 | 3.82 (−30%) | 4.39 (−19%) | 4.27 (−21%) | 3.80 | 4.63 |
| H200 8B B=16, 1K | 6.03 | 4.42 (−27%) | 6.43 (+7%) | 5.03 (−17%) | 4.10 | 6.38 |
| H200 8B B=16, 16K | 14.35 | 12.86 (−11%) | 14.59 (+2%) | 13.35 (−7%) | 8.32 (−43%) | 12.41 (−14%) |
| H200 8B B=64, 1K | 8.19 | 6.32 (−20%) | 8.64 (+5%) | 9.06 (+11%) | 5.05 | 8.33 |
| L4 2B B=1, 1K | 15.17 | 9.60 (−37%) | 9.88 (−35%) | (default) | 9.33 | 11.03 |
| L4 2B B=16, 4K | 48.44 | 40.60 (−12%) | 42.71 (−12%) | | 24.83 (−46%) | 28.58 (−41%) |
| L4 2B B=64, 1K | 48.36 | 43.46 (−12%) | 43.63 (−10%) | | 26.26 | 30.89 |
| L4 4B B=1, 1K | 33.73 | 19.66 (−43%) | 19.61 (−42%) | | 19.32 | 21.15 |
| L4 4B B=16, 1K | 45.15 | 30.03 (−33%) | 30.55 (−32%) | | 24.50 | 27.40 |

(ms per decode step, traced; all cells in `results/<gpu>/ablation/{bf16,fp8w,fp8w_kv,fp8w_marlin}/summary.txt`.)

- **On the L4 the step model predicts FP8 weights within −1% to +5% in every cell**: 35–42% faster steps at batch 1. The
  linear layers run at 1.2–1.5× their FP8 byte floor, as bf16 did (1.2–1.4×). The step is bytes, so halving the bytes pays.
- **On the H200 it does not.** The 2B's step barely moves (−5% at best) and the 8B gains 17–21% at small batch against a
  predicted 27–30%; at batch 64 FP8 is slower than bf16 with either kernel. Two reasons, both in the traces:
  1. The FP8 linear layers run far from their byte floor: 1.6–3.9× (W8A8) and 1.8–4.9× (Marlin), the 2B worst, against
     1.3–1.8× for bf16 cuBLAS. At these sizes (2B: 2048-wide layers) a GEMM takes a few microseconds, so per-kernel
     latency rather than bandwidth sets its time.
  2. W8A8 adds a quantization kernel before each linear layer: 389 → 420 kernels per step (2B), 0.33 ms (2B) and 0.55 ms
     (8B) per step, partly offset by fused norm/activation kernels (−0.11 to −0.14 ms). The fixed term grows instead of
     staying constant.
  So on the H200 the small-model decode step is set by the fixed per-step cost and kernel efficiency, not by bytes. The
  same data on the L4 confirms the byte term.
- **FP8 KV** lands 8–18% above the prediction on the L4 (FlashInfer's FP8 path; at batch 1 it is slower than FP8 weights
  alone). On the H200 it cuts attention at 16K by 24% (FlashAttention 3: attention runs at 1.7× its floor in FP8 vs.
  1.1× in bf16), so the step falls 12–14% instead of the predicted 41–43%; KV writes double (quantize on write).
