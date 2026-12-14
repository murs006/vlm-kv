#!/bin/bash
# Why EVS buys Qwen3-VL-2B no cameras on the H200 (1.0x measured vs ~1.45x from the encoder bound): with EVS the GPU
# is only ~76% busy at saturation while the engine-core process uses more CPU. Encoder CUDA graphs are off in both
# configurations (cudagraph_mm_encoder defaults to False), so the suspect is per-request host work that EVS adds in
# the engine core (retention mask + per-video GPU->CPU syncs in embed_multimodal, mrope position recompute).
# py-spy (launches the server; ptrace is restricted) samples every server process during one saturated alert point,
# once on the control settings and once with EVS 75%. Rows are tagged pyspy_* and excluded from capacity numbers.
# TAGS="ctl16k evs75 evs75ns" adds EVS with one sync per encoder batch (evs_nosync.py); cost_evs runs EVS's mask and
# its wait but keeps every token (common/vllm_patches/select_cost.py).
# usage: [TAGS=...] run_evs_overhead.sh GPU [MODEL]   then: pyspy_analyze.py results/<gpu>/host_check/<name>.<tag>.pyspy.txt
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; MODEL=${2:-Qwen/Qwen3-VL-2B-Instruct}; NAME=$(basename "$MODEL" -Instruct)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT/host_check"; PORT=$((8180 + GPU))
export GPU_MEM=${EVS_GPU_MEM:-0.85}
COMMON_ARGS=(--disable-chunked-mm-input --max-num-batched-tokens 16384)
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
SPY=$VENV_BIN/py-spy
for TAG in ${TAGS:-ctl16k evs75}; do
  EXTRA=(); SC=""
  case $TAG in ctl16k) ;; cost_evs) SC=evs ;; *) EXTRA=(--video-pruning-method evs --video-pruning-rate 0.75) ;; esac
  NS=0; [ "$TAG" = evs75ns ] && NS=1
  F=$OUT/host_check/$NAME.$TAG.pyspy.txt; rm -f "$F"
  VLLM_PATCHES=1 EVS_FIX=1 EVS_NOSYNC=$NS SELECT_COST=$SC LAUNCH_PREFIX="$SPY record --subprocesses --nonblocking --rate 20 --format raw -o $F --" \
    "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/host_check/$NAME.$TAG.pyspy.server.log" "${COMMON_ARGS[@]}" "${EXTRA[@]}" \
    || { log "$NAME pyspy $TAG: server failed"; continue; }
  "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
    --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" --window 8 --ptype alert --variant fps2 \
    --tag "pyspy_$TAG" --warmup 10 --duration 40 > /dev/null 2>> "$OUT/profile.err" || log "$NAME pyspy $TAG: point failed"
  kill -INT "$(cat "$PID_DIR/$PORT.pid")"            # py-spy writes its profile on SIGINT
  for _ in $(seq 30); do [ -s "$F" ] && break; sleep 2; done
  "$COMMON_DIR/stop.sh" "$PORT"
  log "$NAME alert fps2 pyspy $TAG"
done
