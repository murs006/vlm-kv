#!/bin/bash
# Plan step P1 (validation): stream real camera load at 0.6 / 0.8 / 1.0 / 1.2x the capacity predicted by the C4
# saturation profile, and check late answers and p95 latency. Also tests the planner's assumption that alert
# capacity does not depend on W (same model at W=32).
# usage: [FRACS="0.6 0.8 1.0 1.2"] run_validation.sh GPU MODEL:VARIANT:W [...]   e.g. Qwen/Qwen3-VL-2B-Instruct:fps2:8
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME/validation; mkdir -p "$OUT"; PORT=$((8185 + GPU))
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
for SPEC in "$@"; do
  IFS=: read -r MODEL V W <<< "$SPEC"; NAME=$(basename "$MODEL" -Instruct)
  C=$("$PY" -c "
import json
r=[json.loads(l) for l in open('results/$GPU_NAME/profile.jsonl')]
r=[x for x in r if x['model']=='$MODEL' and x['ptype']=='alert' and x['window_s']==8 and x['variant']=='$V' and not x['tag']]
print(int(r[-1]['cameras_max']) if r else 0)")
  [ "$C" -gt 0 ] || { log "$NAME $V: no C4 profile"; continue; }
  PTS=$("$PY" -c "print(','.join(str(int($C*float(f))) for f in '${FRACS:-0.6 0.8 1.0 1.2}'.split()))")
  "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.server.log" || { log "$NAME: server failed"; continue; }
  "$PY" capacity.py --port "$PORT" --model "$MODEL" --data-dir "$DATA_DIR" --window "$W" --variant "$V" --ptype alert \
    --points "$PTS" --periods $([ "$W" -le 8 ] && echo 6 || echo 3) --gpu "$GPU_NAME" --tag "val" \
    --out "$OUT/$NAME.$V.W$W${FRACS:+.ext}.jsonl" >> "$OUT/run.log" 2>&1 || log "$NAME $V W=$W failed"
  "$COMMON_DIR/stop.sh" "$PORT"
  log "$NAME $V W=$W done (predicted capacity $C, points $PTS)"
done
log "validation done"
