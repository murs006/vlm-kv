#!/bin/bash
# Q4 follow-up: Qwen3-VL-2B at 0.5 fps stops scaling at ~280 windows/s with the GPU only ~70% busy, and 16 instead of
# 8 front-end processes did not help (front end is not the limit). Remaining suspect: per-request host work in the
# engine core (single main loop: scheduling, receiving each request's video tensors over RPC).
#   1) --mm-tensor-ipc torch_shm (video tensors via shared memory instead of RPC serialization). Capacity up -> IPC was it.
#   2) py-spy (sampling profiler) on every server process during one saturated 0.5 fps point -> where the host time goes.
#      ptrace is restricted here, so py-spy launches the server (children can be sampled). Its rows are tagged pyspy
#      and excluded from capacity numbers (sampling perturbs timing).
# usage: run_host_check.sh GPU MODEL
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; MODEL=$2; NAME=$(basename "$MODEL" -Instruct)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT/host_check"; PORT=$((8180 + GPU))
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
point(){ "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
           --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" --window 8 --ptype alert "$@" \
           > /dev/null 2>> "$OUT/profile.err" || log "$NAME $*: failed"; }

"$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/host_check/$NAME.shm.server.log" --mm-tensor-ipc torch_shm \
  && { for V in fps0.5 fps1; do point --variant "$V" --tag shm; log "$NAME alert $V shm"; done; "$COMMON_DIR/stop.sh" "$PORT"; } \
  || log "$NAME shm: server failed"

SPY=$VENV_BIN/py-spy
LAUNCH_PREFIX="$SPY record --subprocesses --nonblocking --rate 20 --format raw -o $OUT/host_check/$NAME.pyspy.txt --" \
  "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/host_check/$NAME.pyspy.server.log" \
  && { point --variant fps0.5 --tag pyspy --warmup 10 --duration 40; log "$NAME alert fps0.5 pyspy"
         kill -INT "$(cat "$PID_DIR/$PORT.pid")"            # py-spy writes its profile on SIGINT
         for _ in $(seq 30); do [ -s "$OUT/host_check/$NAME.pyspy.txt" ] && break; sleep 2; done
         "$COMMON_DIR/stop.sh" "$PORT"; } \
  || log "$NAME pyspy: server failed"
log "host check done"
