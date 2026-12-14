#!/bin/bash
# C4, post-encoder pruning arm: capacity with video token pruning (EVS, VidCom2) at 2 fps plus uniform controls,
# all on the same server settings. Pruning needs --disable-chunked-mm-input (a video is never split across prefill
# chunks; upstream bug #48833), and that requires a step token budget >= the largest video item, so these servers run
# with --max-num-batched-tokens 16384 (main C4 uses vLLM's default 8192). Compare pruning only with these controls.
# Each server measures every task in TASKS (alert W=8, and detailed W=32 if listed).
# Rows tagged ctl16k / evs50 / vidcom275 ... in results/<gpu>/profile.jsonl.
# usage: [METHODS="evs"] [RATES="0.50 0.75"] [CONTROLS="fps0.5 fps2"] [TASKS="alert:8"] run_profile_evs.sh GPU MODEL...
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT"; PORT=$((8180 + GPU))
COMMON_ARGS=(--disable-chunked-mm-input --max-num-batched-tokens 16384)
# The scheduler admits videos by their pruned token count while the encoder still runs on every frame, so pruned
# steps carry larger encoder batches than the controls; leave memory headroom for them (the H200 run used 0.85, which
# ran out of memory on a 24 GB L4). Controls and pruned servers use the same value.
export GPU_MEM=${EVS_GPU_MEM:-0.75}
TASKS=${TASKS:-alert:8}
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
point(){ "$PY" profile.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
           --gpu "$GPU" --gpu-name "$GPU_NAME" --out "$OUT/profile.jsonl" "$@" \
           > /dev/null 2>> "$OUT/profile.err" || log "$NAME $*: failed"; }
tasks(){ for T in $TASKS; do point --ptype "${T%:*}" --window "${T#*:}" "$@"; log "$NAME ${T%:*} $*"; done; }
for MODEL in "$@"; do
  NAME=$(basename "$MODEL" -Instruct)
  if [ -n "${CONTROLS-fps0.5 fps2}" ]; then
    "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.ctl16k.server.log" "${COMMON_ARGS[@]}" \
      || { log "$NAME ctl16k: server failed"; continue; }
    for V in ${CONTROLS-fps0.5 fps2}; do tasks --variant "$V" --tag ctl16k; done
    "$COMMON_DIR/stop.sh" "$PORT"
  fi
  for METHOD in ${METHODS:-evs}; do for RATE in ${RATES:-0.50 0.75}; do
    case "$MODEL:$METHOD" in *Qwen2.5*:vidcom2) continue ;; esac   # VidCom2 supports only Qwen3-VL in vLLM 0.29
    TAG=$METHOD${RATE#0.}
    VLLM_PATCHES=1 EVS_FIX=1 "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.$TAG.server.log" \
      "${COMMON_ARGS[@]}" --video-pruning-method "$METHOD" --video-pruning-rate "$RATE" \
      || { log "$NAME $TAG: server failed"; continue; }
    tasks --variant fps2 --tag "$TAG"
    "$COMMON_DIR/stop.sh" "$PORT"
  done; done
done
log "C4 pruning arm done"
