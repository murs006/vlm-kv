#!/bin/bash
# Plan step C3: anatomy under multi-camera load. Streaming cameras (staggered, one window every W s) at 50% and
# 90% of the C4 capacity, 8 s of steady state traced with NVTX step/encoder ranges (common/vllm_patches).
#   alert W=8 fps2, detailed W=32 fps2
# Needs C4 (results/<gpu>/profile.jsonl). Output: results/<gpu>/under_load/ ; analysis: load_analyze.py
# usage: [C3_SPECS="alert:8:6:30 detailed:32:3:45"] run_under_load.sh GPU [MODEL...]
#   (ptype:W:periods:trace start; latency stats use the untraced part before the trace start, so on slow GPUs give
#   long answers more time, e.g. detailed:32:4:80)
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
MODELS=${*:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-8B-Instruct}
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME/under_load; mkdir -p "$OUT"; PORT=$((8190 + GPU))
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
cap(){ "$PY" -c "
import json,sys
r=[json.loads(l) for l in open('results/$GPU_NAME/profile.jsonl')]
r=[x for x in r if x['model']=='$1' and x['ptype']=='$2' and x['window_s']==$3 and x['variant']=='fps2' and not x['tag']]
print(int(r[-1]['cameras_max']) if r else 0)"; }
for MODEL in $MODELS; do
  NAME=$(basename "$MODEL" -Instruct)
  rm -f "$OUT/nsys_$NAME".*.nsys-rep "$OUT/nsys_$NAME".*.sqlite   # analyzers reuse a .sqlite export if present
  VLLM_PATCHES=1 NVTX_STEPS=1 LAUNCH_PREFIX="$(command -v nsys) profile -o $OUT/nsys_$NAME --force-overwrite true \
    --trace cuda,nvtx,osrt --cuda-graph-trace node --capture-range cudaProfilerApi --capture-range-end repeat \
    --sample none --cpuctxsw none" \
    "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.server.log" --profiler-config '{"profiler": "cuda"}' \
    || { log "$NAME: server failed"; continue; }
  k=0
  for SPEC in ${C3_SPECS:-alert:8:6:30 detailed:32:3:45}; do   # ptype:W:periods:trace start (s)
    IFS=: read -r PT W PER AT <<< "$SPEC"
    C=$(cap "$MODEL" "$PT" "$W"); [ "$C" -gt 0 ] || { log "$NAME $PT: no C4 capacity"; continue; }
    for LOAD in 0.5 0.9; do
      N=$("$PY" -c "print(max(1, int($C * $LOAD)))")
      k=$((k + 1))   # the trace is captured even if the client fails later, so count it either way
      "$PY" capacity.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --window "$W" --variant fps2 \
        --ptype "$PT" --points "$N" --periods "$PER" --profile-at "$AT" --profile-s 8 --gpu "$GPU_NAME" \
        --tag "c3_$LOAD" --out "$OUT/$NAME.$PT.$LOAD.jsonl" >> "$OUT/run.log" 2>&1 \
        && echo "{\"model\": \"$NAME\", \"ptype\": \"$PT\", \"window_s\": $W, \"N\": $N, \"load\": $LOAD, \"capacity\": $C, \"profile_at\": $AT, \"report\": \"nsys_$NAME.$k.nsys-rep\"}" >> "$OUT/cells.jsonl" \
        || log "$NAME $PT $LOAD: failed"
      log "$NAME $PT W=$W N=$N ($LOAD of $C) done"
    done
  done
  "$COMMON_DIR/stop.sh" "$PORT"
done
"$PY" load_analyze.py "$OUT" > "$OUT/summary.txt" 2>&1
log "C3 done"
