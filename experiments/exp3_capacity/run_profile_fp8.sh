#!/bin/bash
# C4, FP8 arm: capacity with the official FP8 checkpoints (<model>-FP8: LM linear layers in FP8, vision encoder and
# lm_head in bf16), without and with FP8 KV cache, plus a same-session bf16 control, on the default server settings
# (as the main C4). 2 fps, one point per task in TASKS. The FP8 servers are started under the bf16 model's name, so
# rows differ only by tag: ctlfp8 (bf16), fp8w, fp8w_kv in results/<gpu>/profile.jsonl. FP8 weights also leave more
# memory for the KV cache; each server's KV cache size goes to profile.log.
# fp8w_marlin: the FP8 checkpoint on the weight-only Marlin kernel (vLLM's choice on Ada) instead of W8A8 block FP8.
# usage: [TASKS="alert:8 detailed:32"] [CONCURRENCY=256] [CONFIGS="ctlfp8 fp8w fp8w_kv fp8w_marlin"] run_profile_fp8.sh GPU MODEL...
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
OUT=$PWD/results/$GPU_NAME; mkdir -p "$OUT"; PORT=$((8180 + GPU))
TASKS=${TASKS:-alert:8 detailed:32}
# DeepGEMM (vLLM's default FP8 GEMM on Hopper) JIT-compiles at server start and fails with this host's CUDA toolkit;
# without it vLLM uses its precompiled CUTLASS block-FP8 kernel (Ada GPUs use Marlin and never DeepGEMM).
export VLLM_USE_DEEP_GEMM=0
NO_BLOCK_FP8=FlashInferFp8DeepGEMMDynamicBlockScaledKernel,DeepGemmFp8BlockScaledMMKernel,CutlassFp8BlockScaledMMKernel,B12xFp8BlockScaledMMKernel
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/profile.log"; }
point(){ "$PY" profile.py --port "$PORT" --model "$BASE" --data-dir "$DATA_DIR" --server-pid "$(cat "$PID_DIR/$PORT.pid")" \
           --gpu "$GPU" --gpu-name "$GPU_NAME" --concurrency "${CONCURRENCY:-256}" --out "$OUT/profile.jsonl" "$@" \
           > /dev/null 2>> "$OUT/profile.err" || log "$NAME $*: failed"; }
for BASE in "$@"; do
  NAME=$(basename "$BASE" -Instruct)
  for CFG in ${CONFIGS:-ctlfp8 fp8w fp8w_kv}; do
    MODEL=$BASE; ARGS=(); ENVS=()
    case $CFG in
      fp8w) MODEL=$BASE-FP8 ;;
      fp8w_kv) MODEL=$BASE-FP8; ARGS=(--kv-cache-dtype fp8) ;;
      fp8w_marlin) MODEL=$BASE-FP8; ENVS=(VLLM_DISABLED_KERNELS=$NO_BLOCK_FP8) ;;   # weight-only Marlin, as on Ada
    esac
    env "${ENVS[@]}" "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.$CFG.server.log" --served-model-name "$BASE" "${ARGS[@]}" \
      || { log "$NAME $CFG: server failed"; continue; }
    log "$NAME $CFG: $(grep -o 'GPU KV cache size: [0-9,]* tokens' "$OUT/$NAME.$CFG.server.log" | head -1)"
    for T in $TASKS; do point --ptype "${T%:*}" --window "${T#*:}" --variant fps2 --tag "$CFG"; log "$NAME $CFG ${T%:*}"; done
    "$COMMON_DIR/stop.sh" "$PORT"
  done
done
log "C4 FP8 arm done"
