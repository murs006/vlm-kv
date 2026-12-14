# Serving small video VLMs: profiling and KV management

Two lines of work on Qwen3-VL (2B–8B) served with vLLM:

- **Profiling:** where a decode step's time goes, and how many camera streams one GPU serves (H200 and L4).
- **KV management:** serving many long-memory video sessions (each question needs the last 15 min of video) from a
  fixed GPU + CPU memory budget, with KV setups built as vLLM connectors and measured on RVS-Ego and LVBench.

Results: [`docs/findings.md`](docs/findings.md), with pointers to each experiment's `RESULTS.md`.

## Layout

```
docs/
  findings.md         results of both lines, caveats, directions
  figures/            decode-anatomy figures (experiments/decode_anatomy/figures.py)
common/
  config.sh           paths and server settings (override ROOT, PY, ... via the environment)
  download.sh         UCF-Crime test set + model weights -> $ROOT
  serve.sh, stop.sh   start/stop one vLLM server (stop.sh only kills servers serve.sh started)
  vllm_ext/           KV connectors for vLLM 0.34: exclusive GPU/CPU tiers, sliding chunk KV, encoder-output tier;
                      CPU tests in tests/, design in sliding_design.md
  vllm_patches/       opt-in vLLM 0.29 patches used by the profiling runs (NVTX step markers, EVS fixes)
experiments/
  decode_anatomy/     decode-step anatomy, ablations, SGLang check, step model, FP8
  exp3_capacity/      cameras per GPU, decode under multi-camera load, host cost, validation; prepare_data.py
  run_gpu.sh          reruns the profiling stages on another GPU type
  kv_serve/           KV setups under load (RVS-Ego, LVBench; H200, L4); cache model; what-if simulation
  kv_sim/             cost of a CPU load vs. a cache hit vs. a recompute per question; early simulator
  long_memory/        RVS-Ego accuracy vs. visual history; guessing and reasoning checks
  lvbench/            LVBench as a streaming long-memory task; pilot accuracy
```

Large files live outside the repo in `$ROOT` (default `~/vlm-kv-data`; set `ROOT` to put it elsewhere): videos, frame arrays,
model weights, caches, and `$ROOT/raw_results/` (Nsight traces, server logs, per-request logs; same paths as in
`experiments/`). Git holds the code, result summaries and figures.

## Environment

One venv, `.venv` in the repo (not in git), for serving, benchmarks, analysis and tests. `requirements.lock` is the
exact package set (vLLM 0.34.0); `requirements.txt` lists the direct dependencies. `common/config.sh` uses
`.venv/bin/python` unless `PY` is set. The profiling results were taken with vLLM 0.29.0 (torch 2.13,
transformers 5.12.1), and `common/vllm_patches` targets that version. The SGLang cross-check
(`decode_anatomy/run_sglang.sh`) needs its own venv; the install line is in the script.

```bash
uv venv .venv -p /usr/bin/python3.12          # system Python: uv's own build lacks os.memfd_create (vLLM's CPU KV tier)
uv pip sync --python .venv/bin/python requirements.lock   # NVIDIA driver >= 580; Python 3.12 headers + a C++ compiler
export ROOT=/path/with/100GB
common/download.sh                                        # UCF-Crime test set + model weights
.venv/bin/python -m pytest common/vllm_ext/tests -q       # CPU tests of the connectors
```

Data for each experiment: `exp3_capacity/prepare_data.py` (UCF-Crime windows for profiling), `long_memory/prep.py`
(RVS-Ego), `lvbench/prep.py` (LVBench); the download steps are in the RESULTS.md next to each script.
