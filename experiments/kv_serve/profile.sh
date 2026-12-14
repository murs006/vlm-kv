#!/bin/bash
# Does a profile of each configuration alone predict a mixed server? Stateless 8 s windows (no prefix cache, as in
# the earlier capacity runs), a question every 8 s per camera. Measures the most cameras sustained for each
# configuration alone and for mixes of them on one server; criterion for all: >= 99% of requests finish within 30 s.
# usage: GPU=0 SCALE=1 experiments/kv_serve/profile.sh
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
G=$(nvidia-smi -i ${GPU} --query-gpu=name --format=csv,noheader | tr ' ' '_')
OUT=results/$G; mkdir -p $OUT
PORT=${PORT:-8201}
"$COMMON_DIR/serve.sh" $GPU $PORT Qwen/Qwen3-VL-2B-Instruct $OUT/server_profile.log --enable-prompt-tokens-details \
  --mm-processor-cache-gb ${MM_GB:-4} --limit-mm-per-prompt '{"video":1,"image":0}' || exit 1
# configuration (or mix) : start guess on the H200
for spec in "fps2:alert:1=900" "fps0.5:alert:1=2200" "fps2:detailed:1=400" \
            "fps2:alert:0.5,fps0.5:alert:0.5=1300" "fps2:alert:0.75,fps0.5:alert:0.25=1100" \
            "fps2:alert:0.5,fps2:detailed:0.5=550"; do
  mix=${spec%=*}; g=$($PY -c "print(max(2, int(${spec#*=} * ${SCALE:-1})))")
  echo "== $mix (guess $g)"
  timeout 3600 $PY search.py --guess $g --points ${POINTS:-4} --slo 30 --out $OUT/profile.jsonl -- \
    --mode camera --period 8 --window 8 --sliding --mix $mix --deadline 30 --port $PORT --gpu $GPU \
    --server-pid $(cat $PID_DIR/$PORT.pid) \
    --tag prof.$mix --data-dir $DATA_DIR --duration ${DURATION:-60}
done
"$COMMON_DIR/stop.sh" $PORT
echo DONE
