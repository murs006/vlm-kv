# Settings shared by all experiments. Override any of them with environment variables
# (e.g. ROOT and PY on another machine).
COMMON_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(dirname "$COMMON_DIR")
PY=${PY:-$REPO_DIR/.venv/bin/python}                   # the repo venv (requirements.lock): vLLM 0.34 + analysis tools
VENV_BIN=$(dirname "$PY")
ROOT=${ROOT:-$HOME/vlm-kv-data}                       # large files (data, model weights), kept outside the repo
DATA_DIR=${DATA_DIR:-$ROOT/data}                       # UCF-Crime windows (exp3_capacity/prepare_data.py), rvs/, lvbench/
export HF_HOME=${HF_HOME:-$ROOT/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}             # weights come from download.sh; avoids HF rate limits
# Compile and JIT caches under $ROOT
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$ROOT/cache/vllm}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$ROOT/cache}     # flashinfer adds .cache/flashinfer
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$ROOT/cache/inductor}
PID_DIR=$COMMON_DIR/.pids                              # servers started by serve.sh; stop.sh only kills these
GPU_MEM=${GPU_MEM:-0.85}                               # lower it (e.g. 0.42) to put two servers on one GPU
API_SERVERS=${API_SERVERS:-8}                          # vLLM front-end processes (video decoding happens here)
