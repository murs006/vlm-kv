#!/bin/bash
# C4 detailed-description capacity, redone: the first profile counted only requests that started and finished inside
# the window, which undercounts long answers (8B: 5 cams). profile.py now counts every completion in the window;
# long answers get a 60 s warmup and a 90 s window. Rows tagged "" replace the old detailed rows (planner/figures take the
# last row per key; old rows also removed from profile.jsonl).
# usage: run_profile_detailed.sh GPU MODEL...
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; PORT=$((8180 + GPU))
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
for MODEL in "$@"; do
  NAME=$(basename "$MODEL" -Instruct)
  "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.detailed.server.log" || { log "$NAME detailed: server failed"; continue; }
  for V in fps0.5 fps2; do
    "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
      --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" --window 32 --variant "$V" --ptype detailed \
      --warmup 60 --duration 90 > /dev/null 2>> "$OUT/profile.err" || log "$NAME detailed $V: failed"
    log "$NAME detailed $V (redo)"
  done
  "$COMMON_DIR/stop.sh" "$PORT"
done
