#!/bin/bash
# Plan step C1: anatomy of an isolated decode step. One server per model under Nsight Systems (each profiled
# window becomes its own report: nsys_<model>.<k>.nsys-rep, in the order of cells.jsonl). Every cell is timed
# 5 times by the client; the last rep's steady decode is traced. Cells whose KV does not fit are skipped.
# Then analyze.py turns every report into a per-step breakdown (results/<gpu>/anatomy.jsonl).
# usage: [CELLS=...] [PROFILE_S=0.5] run_anatomy.sh GPU [MODEL...]   (PROFILE_S: traced window, s; must end before
#   the first request finishes, i.e. < T x step; use 2 on slow GPUs such as L4 so a window holds enough steps)
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
MODELS=${*:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen2.5-VL-3B-Instruct}
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME/anatomy; mkdir -p "$OUT"; PORT=$((8160 + GPU)); T=256
export API_SERVERS=1                       # text-token requests: no video decoding in the front end
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
CELLS=${CELLS:-"1:1024 1:4096 1:16384 4:1024 4:4096 4:16384 16:1024 16:4096 16:16384 64:1024 64:4096 64:16384
       256:1024 256:4096 16:4096:mixed 64:4096:mixed 16:16384:mixed"}

for MODEL in $MODELS; do
  NAME=$(basename "$MODEL" -Instruct)
  rm -f "$OUT/nsys_$NAME".*.nsys-rep "$OUT/nsys_$NAME".*.sqlite   # analyzers reuse a .sqlite export if present
  LAUNCH_PREFIX="$(command -v nsys) profile -o $OUT/nsys_$NAME --force-overwrite true --trace cuda,nvtx,osrt \
    --cuda-graph-trace node --capture-range cudaProfilerApi --capture-range-end repeat --sample none --cpuctxsw none" \
    "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.server.log" --max-model-len 20480 \
    --profiler-config '{"profiler": "cuda"}' || { log "$NAME: server failed"; continue; }
  KV=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$OUT/$NAME.server.log" | head -1 | tr -dc 0-9)
  log "$NAME: KV cache $KV tokens"
  k=0
  for C in $CELLS; do
    IFS=: read -r B L MIX <<< "$C"
    if [ $((B * (L + T))) -gt $((KV * 9 / 10)) ]; then log "$NAME B=$B L=$L: skip (KV)"; continue; fi
    "$PY" bench.py --port "$PORT" --model "$MODEL" --B "$B" --L "$L" --T $T --reps 5 ${MIX:+--mixed} \
      --profile --profile-s "${PROFILE_S:-0.5}" --tag "c1:$GPU_NAME" --out "$OUT/bench.jsonl" > /dev/null \
      && k=$((k + 1)) && echo "{\"model\": \"$NAME\", \"B\": $B, \"L\": $L, \"mixed\": $([ -n "$MIX" ] && echo true || echo false), \"report\": \"nsys_$NAME.$k.nsys-rep\"}" >> "$OUT/cells.jsonl" \
      || log "$NAME B=$B L=$L: bench failed"
    log "$NAME B=$B L=$L ${MIX:-} done"
  done
  "$COMMON_DIR/stop.sh" "$PORT"
done
"$PY" analyze.py "$OUT" --gpu "$GPU_NAME" > "$OUT/summary.txt" 2>&1
log "C1 done"
