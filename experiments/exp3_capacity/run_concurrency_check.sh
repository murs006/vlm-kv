#!/bin/bash
# Q4 follow-up: does closed-loop throughput of the host-bound config (Qwen3-VL-2B, 0.5 fps) depend on how many requests
# are in flight? If it rises with fewer in flight, per-step host work that grows with running requests is the limit
# (the 256-in-flight profile gave 2,261 cams, streaming sustained >= 2,713). Rows tagged inflight<N>.
# usage: run_concurrency_check.sh GPU MODEL VARIANT N1 [N2 ...]
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; MODEL=$2; V=$3; shift 3
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; PORT=$((8180 + GPU)); NAME=$(basename "$MODEL" -Instruct)
"$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.inflight.server.log" || exit 1
for C in "$@"; do
  "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
    --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" --window 8 --variant "$V" --ptype alert \
    --concurrency "$C" --tag "inflight$C" > /dev/null 2>> "$OUT/profile.err"
  echo "[$(date +%H:%M:%S)] $NAME alert $V inflight $C" >> "$OUT/profile.log"
done
"$COMMON_DIR/stop.sh" "$PORT"
