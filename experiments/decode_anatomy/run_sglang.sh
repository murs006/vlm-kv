#!/bin/bash
# SGLang spot check (plan §5): the C1 decode cells on SGLang 0.5.9, client-measured decode step, to compare with
# vLLM's C1 numbers on the same GPU. SGLang pins torch 2.9 (vLLM 0.29 needs 2.13), so it needs its own venv (not kept):
#   uv venv .venv-sglang -p 3.12 && uv pip install --python .venv-sglang/bin/python sglang==0.5.9 nvidia-cudnn-cu12==9.16.0.29
# usage: run_sglang.sh GPU [MODEL...]
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
MODELS=${*:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-8B-Instruct}
SPY=$REPO_DIR/.venv-sglang/bin/python
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME/sglang; mkdir -p "$OUT"; PORT=$((8170 + GPU)); T=256
CELLS=${CELLS:-"1:1024 1:4096 1:16384 4:4096 16:1024 16:4096 16:16384 64:1024 64:4096"}
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
for MODEL in $MODELS; do
  NAME=$(basename "$MODEL" -Instruct)
  CUDA_VISIBLE_DEVICES=$GPU PATH=$REPO_DIR/.venv-sglang/bin:$PATH setsid "$SPY" -m sglang.launch_server --model-path "$MODEL" \
    --port "$PORT" --mem-fraction-static "${SG_MEM:-0.85}" --disable-radix-cache --context-length 20480 \
    --max-running-requests 256 --cuda-graph-max-bs 256 > "$OUT/$NAME.server.log" 2>&1 &
  PID=$!
  ok=0
  for _ in $(seq 200); do
    curl -sf "localhost:$PORT/health" > /dev/null && { ok=1; break; }
    kill -0 $PID 2> /dev/null || break
    sleep 3
  done
  if [ $ok = 1 ]; then
    log "$NAME: SGLang up"
    for C in $CELLS; do
      IFS=: read -r B L <<< "$C"
      "$PY" sglang_bench.py --port "$PORT" --model "$MODEL" --B "$B" --L "$L" --T $T --reps 5 --out "$OUT/bench.jsonl" \
        > /dev/null 2>> "$OUT/bench.err" || log "$NAME B=$B L=$L failed"
      log "$NAME B=$B L=$L done"
    done
  else
    log "$NAME: SGLang failed to start (see $NAME.server.log)"
  fi
  kill -- -$PID 2> /dev/null; for _ in $(seq 60); do kill -0 $PID 2> /dev/null || break; sleep 1; done
  kill -9 -- -$PID 2> /dev/null
done
log "SGLang done"
