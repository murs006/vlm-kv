#!/bin/bash
# Plan step C2: ablations that remove one decode cost at a time, on a subset of C1 cells, each traced like C1.
#   default      reference (same session as the ablations)
#   bf16         same as default, in its own directory (the bf16 control for the FP8 configs)
#   eager        --enforce-eager                 (no CUDA graphs: launch overhead)
#   no_async     --no-async-scheduling           (host work no longer overlapped with the GPU)
#   v1_runner    VLLM_USE_V2_MODEL_RUNNER=0      (older model runner: runtime/bookkeeping overhead)
#   flashinfer   --attention-backend FLASHINFER  (attention kernel choice)
#   fp8_kv       --kv-cache-dtype fp8            (half the KV bytes: the "free" KV compression baseline)
#   top_p        default server, temperature 0.7 / top-p 0.9 sampling (sampling cost with a 152K vocab)
#   fp8w         the official FP8 checkpoint (<model>-FP8): LM linear layers in FP8 (128x128 blocks, dynamic
#                activation scales), vision encoder and lm_head in bf16; half the linear-layer weight bytes
#   fp8w_kv      fp8w plus --kv-cache-dtype fp8 (also half the KV bytes)
#   fp8w_marlin  fp8w with the weight-only Marlin kernel (bf16 activations, no activation quantization; vLLM's
#                choice on Ada, e.g. the L4) instead of the W8A8 block kernels
# Output per config: results/<gpu>/ablation/<config>/ (same layout as C1, so analyze.py works on each).
# usage: [MODELS=...] [CELLS=...] [PROFILE_S=0.5] run_ablation.sh GPU [CONFIG...]
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; shift
CONFIGS=${*:-default eager no_async v1_runner flashinfer fp8_kv top_p}
MODELS=${MODELS:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-8B-Instruct}
CELLS=${CELLS:-"1:1024 1:16384 16:1024 16:16384 64:1024 64:16384"}
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" | tr ' ' '_')
PORT=$((8140 + GPU)); T=256
export API_SERVERS=1
NO_BLOCK_FP8=FlashInferFp8DeepGEMMDynamicBlockScaledKernel,DeepGemmFp8BlockScaledMMKernel,CutlassFp8BlockScaledMMKernel,B12xFp8BlockScaledMMKernel

for CFG in $CONFIGS; do
  OUT=$PWD/results/$GPU_NAME/ablation/$CFG; mkdir -p "$OUT"
  log(){ echo "[$(date +%H:%M:%S)] $CFG $*" | tee -a "$OUT/run.log"; }
  ARGS=(); BENCH=(); ENVS=(); MSUF=""; KVD=bf16
  case $CFG in
    default|bf16) ;;
    eager) ARGS=(--enforce-eager) ;;
    no_async) ARGS=(--no-async-scheduling) ;;
    v1_runner) ENVS=(VLLM_USE_V2_MODEL_RUNNER=0) ;;
    flashinfer) ARGS=(--attention-backend FLASHINFER) ;;   # JIT-compiles its kernels with the system CUDA toolkit
                # (builds with CUDA 12.9 on the L4 VM; on the H200 host it failed with both CUDA 12.6 and the venv's 13.2)
    fp8_kv) ARGS=(--kv-cache-dtype fp8); KVD=fp8 ;;
    fp8w) MSUF=-FP8; ENVS=(VLLM_USE_DEEP_GEMM=0) ;;   # DeepGEMM's JIT fails with this host's CUDA toolkit: CUTLASS block FP8
    fp8w_kv) MSUF=-FP8; ARGS=(--kv-cache-dtype fp8); KVD=fp8; ENVS=(VLLM_USE_DEEP_GEMM=0) ;;
    fp8w_marlin) MSUF=-FP8; ENVS=(VLLM_DISABLED_KERNELS=$NO_BLOCK_FP8) ;;
    top_p) BENCH=(--temperature 0.7 --top-p 0.9) ;;
  esac
  for BASE in $MODELS; do
    MODEL=$BASE$MSUF; NAME=$(basename "$BASE" -Instruct)$MSUF
    rm -f "$OUT/nsys_$NAME".*.nsys-rep "$OUT/nsys_$NAME".*.sqlite   # analyzers reuse a .sqlite export if present
    env "${ENVS[@]}" LAUNCH_PREFIX="$(command -v nsys) profile -o $OUT/nsys_$NAME --force-overwrite true --trace cuda,nvtx,osrt \
      --cuda-graph-trace node --capture-range cudaProfilerApi --capture-range-end repeat --sample none --cpuctxsw none" \
      "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/$NAME.server.log" --max-model-len 20480 \
      --profiler-config '{"profiler": "cuda"}' "${ARGS[@]}" || { log "$NAME: server failed"; continue; }
    KV=$(grep -o "GPU KV cache size: [0-9,]* tokens" "$OUT/$NAME.server.log" | head -1 | tr -dc 0-9)
    k=0
    for C in $CELLS; do
      IFS=: read -r B L MIX <<< "$C"
      if [ $((B * (L + T))) -gt $((KV * 9 / 10)) ]; then log "$NAME B=$B L=$L: skip (KV)"; continue; fi
      "$PY" bench.py --port "$PORT" --model "$MODEL" --B "$B" --L "$L" --T $T --reps 5 ${MIX:+--mixed} "${BENCH[@]}" \
        --profile --profile-s "${PROFILE_S:-0.5}" --tag "c2:$CFG" --out "$OUT/bench.jsonl" > /dev/null \
        && k=$((k + 1)) && echo "{\"model\": \"$NAME\", \"B\": $B, \"L\": $L, \"mixed\": $([ -n "$MIX" ] && echo true || echo false), \"kv_dtype\": \"$KVD\", \"report\": \"nsys_$NAME.$k.nsys-rep\"}" >> "$OUT/cells.jsonl" \
        || log "$NAME B=$B L=$L: bench failed"
    done
    "$COMMON_DIR/stop.sh" "$PORT"
    log "$NAME done"
  done
  "$PY" analyze.py "$OUT" --gpu "$GPU_NAME" > "$OUT/summary.txt" 2>&1
done
echo "[$(date +%H:%M:%S)] C2 done" >> "$PWD/results/$GPU_NAME/ablation/run.log"
