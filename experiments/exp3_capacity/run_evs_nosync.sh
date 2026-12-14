#!/bin/bash
# Does removing EVS's per-video GPU->CPU syncs give Qwen3-VL-2B the cameras the encoder bound predicts (~1.45x at
# EVS 75% vs 1.0x measured)? Same session, same server settings as the pruning arm (run_profile_evs.sh, 85% memory):
# 2 fps control, vLLM's EVS, and EVS with one sync per encoder batch (common/vllm_patches/evs_nosync.py, same output).
# Rows tagged ns_ctl / ns_evs75_vllm / ns_evs75 / ns_evs50 in results/<gpu>/profile.jsonl.
# usage: run_evs_nosync.sh GPU [MODEL]
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; MODEL=${2:-Qwen/Qwen3-VL-2B-Instruct}; NAME=$(basename "$MODEL" -Instruct)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT/evs_nosync"; PORT=$((8180 + GPU))
export GPU_MEM=${EVS_GPU_MEM:-0.85}
COMMON_ARGS=(--disable-chunked-mm-input --max-num-batched-tokens 16384)
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
point(){ "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
           --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" --variant fps2 "$@" \
           > /dev/null 2>> "$OUT/profile.err" || log "$NAME $*: failed"; log "$NAME $*"; }
run(){   # TAG NOSYNC RATE TASKS...
  local TAG=$1 NS=$2 RATE=$3; shift 3
  local EXTRA=(); [ "$RATE" != 0 ] && EXTRA=(--video-pruning-method evs --video-pruning-rate "$RATE")
  VLLM_PATCHES=1 EVS_FIX=1 EVS_NOSYNC=$NS "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" \
    "$OUT/evs_nosync/$NAME.$TAG.server.log" "${COMMON_ARGS[@]}" "${EXTRA[@]}" || { log "$NAME $TAG: server failed"; return; }
  for T in "$@"; do point --ptype "${T%:*}" --window "${T#*:}" --tag "$TAG"; done
  "$COMMON_DIR/stop.sh" "$PORT"
}
run ns_ctl        0 0    alert:8 detailed:32
run ns_evs75_vllm 0 0.75 alert:8 detailed:32
run ns_evs75      1 0.75 alert:8 detailed:32
run ns_evs50      1 0.50 alert:8
log "EVS nosync done"
