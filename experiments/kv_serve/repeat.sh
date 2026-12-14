#!/bin/bash
# Repeats of the sustained points: for camera8 and session, each policy's largest sustained client count from
# run.sh is run once more with new client draws (--seed 1), to see how much a capacity point moves between runs.
# usage: GPU=0 CPU_GB=190 MM_GB=4 experiments/kv_serve/repeat.sh      (L4 VM: GPU=0 CPU_GB=24 MM_GB=1)
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
G=$(nvidia-smi -i ${GPU} --query-gpu=name --format=csv,noheader | tr ' ' '_')
OUT=results/$G
PORT=${PORT:-8200}
COMMON=(--enable-prompt-tokens-details --mm-processor-cache-gb ${MM_GB:-4} --limit-mm-per-prompt '{"video":40,"image":0}'
        --max-model-len 32768)
declare -A ARGS=([recompute]="" [lru]="--enable-prefix-caching"
                 [offload]="--enable-prefix-caching --kv-offloading-size ${CPU_GB:-190} --kv-offloading-backend native")
declare -A WL=([camera8]="--mode camera --period 8 --window 32" [session]="--mode session --memory 16000 --rate 1")
declare -A SLO=([camera8]=8 [session]=5)
for w in camera8 session; do
  for p in recompute lru offload; do
    n=$($PY -c "
import json
rs = [json.loads(l) for l in open('$OUT/$w.jsonl')]
ok = [r['clients'] for r in rs if r['tag'].rsplit('.n', 1)[0] == '$w.$p' and r['finished'] >= 0.99 and r['lat_p95'] <= ${SLO[$w]}]
print(max(ok) if ok else 0)")
    [ "$n" -gt 0 ] || continue
    "$COMMON_DIR/serve.sh" $GPU $PORT Qwen/Qwen3-VL-2B-Instruct $OUT/server_repeat.$w.$p.log "${COMMON[@]}" ${ARGS[$p]} || continue
    SL=""; [ $p = recompute ] && SL=--sliding
    echo "== $w $p n=$n"
    timeout 1800 $PY replay.py --clients $n --seed 1 ${WL[$w]} $SL --port $PORT --gpu $GPU --tag $w.$p.rep \
      --data-dir $DATA_DIR --duration ${DURATION:-90} --out $OUT/repeat.jsonl | tail -1 | cut -c1-300
    "$COMMON_DIR/stop.sh" $PORT
  done
done
echo DONE
