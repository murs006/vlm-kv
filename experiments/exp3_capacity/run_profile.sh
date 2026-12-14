#!/bin/bash
# Plan step C4: capacity profile (saturation throughput -> max cameras per GPU) for every token setting.
#   alert, W=8:     fps0.5 fps1 fps2 fps4 dd50 dd25
#   detailed, W=32: fps0.5 fps2
# Post-encoder pruning (EVS) is measured separately by run_profile_evs.sh, with the server settings it needs and
# same-settings controls. Output: results/<gpu>/profile.jsonl
# usage: run_profile.sh GPU [MODEL...]
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
MODELS=${*:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen2.5-VL-7B-Instruct Qwen/Qwen3-VL-8B-Instruct}
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT"; PORT=$((8180 + GPU))
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
point(){ "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
           --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" "$@" > /dev/null 2>> "$OUT/profile.err" \
           || log "$NAME $*: failed"; }
for MODEL in $MODELS; do
  NAME=$(basename "$MODEL" -Instruct)
  "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.server.log" || { log "$NAME: server failed"; continue; }
  for V in fps0.5 fps1 fps2 fps4 dd50 dd25; do point --window 8 --variant "$V" --ptype alert; log "$NAME alert $V"; done
  for V in fps0.5 fps2; do point --window 32 --variant "$V" --ptype detailed; log "$NAME detailed $V"; done
  "$COMMON_DIR/stop.sh" "$PORT"
done
log "C4 done"
