#!/bin/bash
# Per-camera / per-session KV on stock vLLM, measured: for each workload and policy, the most clients one GPU sustains.
# Policies: recompute (no prefix cache), lru (vLLM prefix cache, GPU only), offload (prefix cache + vLLM's CPU
# offloading, LRU, CPU_GB of pinned host memory). Same front end for all (8 API servers, MM_GB media cache each;
# on a 62 GB L4 VM use MM_GB=1 CPU_GB=24, or the media caches and the CPU tier exhaust host memory).
# usage: GPU=0 CPU_GB=190 SCALE=1 experiments/kv_serve/run.sh [workload ...]   (SCALE multiplies the start guesses)
#   workloads: camera8 (a question every 8 s over 32 s), camera2 (every 2 s over 32 s), session (16K tokens, 1/min)
# recompute sends exactly the required history (sliding); the reuse policies grow it from an anchor (replay.py).
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
G=$($PY -c "import torch; print(torch.cuda.get_device_name(0).replace(' ', '_'))" 2>/dev/null)
G=${G:-$(nvidia-smi -i ${GPU} --query-gpu=name --format=csv,noheader | tr ' ' '_')}
OUT=results/$G; mkdir -p $OUT
PORT=${PORT:-8200}
COMMON=(--enable-prompt-tokens-details --mm-processor-cache-gb ${MM_GB:-4} --limit-mm-per-prompt '{"video":40,"image":0}'
        --max-model-len 32768)
declare -A ARGS=([recompute]="" [lru]="--enable-prefix-caching"
                 [offload]="--enable-prefix-caching --kv-offloading-size ${CPU_GB:-190} --kv-offloading-backend native")
declare -A WL=([camera8]="--mode camera --period 8 --window 32"
               [camera2]="--mode camera --period 2 --window 32"
               [session]="--mode session --memory 16000 --rate 1")
# start guesses for the H200 (scaled by SCALE on other GPUs)
declare -A GUESS=([camera8.recompute]=150 [camera8.lru]=300 [camera8.offload]=500
                  [camera2.recompute]=50 [camera2.lru]=250 [camera2.offload]=350
                  [session.recompute]=200 [session.lru]=250 [session.offload]=350)
for w in "${@:-camera8 camera2 session}"; do
  for p in recompute lru offload; do
    "$COMMON_DIR/serve.sh" $GPU $PORT Qwen/Qwen3-VL-2B-Instruct $OUT/server_$w.$p.log "${COMMON[@]}" ${ARGS[$p]} || continue
    g=$($PY -c "print(max(2, int(${GUESS[$w.$p]} * ${SCALE:-1})))")
    echo "== $w $p (guess $g)"
    SL=""; [ $p = recompute ] && SL=--sliding                 # no reuse: send exactly the required history
    timeout 7200 $PY search.py --guess $g --points ${POINTS:-5} --out $OUT/$w.jsonl -- \
      ${WL[$w]} $SL --port $PORT --gpu $GPU --tag $w.$p --data-dir $DATA_DIR --duration ${DURATION:-90}
    "$COMMON_DIR/stop.sh" $PORT
  done
done
echo DONE
