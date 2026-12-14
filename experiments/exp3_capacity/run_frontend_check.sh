#!/bin/bash
# Q4 follow-up: is capacity at low frame rates bound by the vLLM front end (video decode + preprocessing in the
# API server processes)? Same saturation profile as C4 with more front-end processes; if cameras per GPU rise,
# the front end was the limit. Output rows in results/<gpu>/profile.jsonl with tag api<N>.
# usage: run_frontend_check.sh GPU MODEL N_API_SERVERS VARIANT...
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; MODEL=$2; N=$3; shift 3
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT"; PORT=$((8180 + GPU)); NAME=$(basename "$MODEL" -Instruct)
API_SERVERS=$N "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.api$N.server.log" || exit 1
for V in "$@"; do
  "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
    --gpu "$GPU" --gpu-name "$GPU_NAME" --window 8 --variant "$V" --ptype alert --tag "api$N" \
    --out "$OUT/profile.jsonl" > /dev/null 2>> "$OUT/profile.err"
  echo "[$(date +%H:%M:%S)] $NAME alert $V api$N" >> "$OUT/profile.log"
done
"$COMMON_DIR/stop.sh" "$PORT"
