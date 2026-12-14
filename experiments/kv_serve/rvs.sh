#!/bin/bash
# RVS-Ego long-memory sessions: the most sessions one GPU sustains (p95 answer <= 5 s, >= 99% finished) per KV setup,
# at equal memory, with every answer recorded (replay.py --answers) so capacity and accuracy come from the same runs.
#
# Setups (SETUPS, space-separated; client: "sliding" = exactly the last 15 min, "anchored" = context grows from an
# anchor and restarts at 1.5x, so stock prefix caching can reuse it):
#   recompute   no prefix cache                                                   client sliding
#   lru         prefix cache, GPU only                                            client anchored
#   offload     prefix cache + vLLM's native CPU tier (OffloadingConnector;       client anchored
#               stores every block when computed)
#   lazy        prefix cache + CPU tier that stores a block only near GPU          client anchored
#               eviction (SimpleCPUOffloadConnector lazy mode, wider margin;
#               common/vllm_ext/kv_exclusive.py with exclusive=false)
#   excl        as lazy, and the CPU copy is dropped when a block is used on       client anchored
#               the GPU again: each block lives in one tier (kv_exclusive.py)
#   excl_ss     excl with "soft" exclusivity (CPU copy kept but evicted first,     client anchored
#               no re-store) and synchronous CPU loads (no 2-3 step wait)
#   slide       prefix cache + sliding chunk KV (common/vllm_ext/sliding_kv.py):   client sliding, cache salt
#               chunk KV relocated after the window slides; GPU only (no CPU use)
#   slide_ec    slide + the whole CPU budget as an encoder-output tier             client sliding, cache salt
#   slide_excl  sliding chunk KV with sources in the exclusive CPU tier too         client sliding, cache salt
#               (common/vllm_ext/kv_exclusive_sliding.py; soft exclusivity, synchronous CPU loads)
#   slide_excl_ec  slide_excl with EC_GB of the CPU budget as an encoder tier       client sliding, cache salt
#   slide_excl_async, slide_excl_ec_async  as slide_excl(_ec), CPU loads asynchronous (overlap the forward; for GPUs
#               whose engine step is short next to a window's PCIe copy, e.g. the H200)
#   offload_ec  offload with EC_GB of the CPU budget as an encoder tier (vLLM's    client anchored
#               ECCPUConnector + the race fix in ec_counted.py): stock vLLM features only
#   lru_ec      GPU prefix cache + the whole CPU budget as vLLM's encoder tier     client anchored
#               (stock features; for loads where a CPU KV tier gets no hits, e.g. LVBench on the H200)
# REANCHOR: the anchored client's restart factor (default 1.5); tags get a suffix, e.g. offload_ra125. TAGX: any suffix.
# Memory: GPU_MEM (fraction, default 0.85) or GPU_KV_BYTES (fixed KV pool) for the GPU; CPU_GB for the CPU side.
#
# Task: TASK=rvs (default; RVS-Ego, questions every ~11 s per session, 300 s warm-up, 180 s measured) or TASK=lvb
# (LVBench, a question every ~2 min, 600 s warm-up, 600 s measured); WARMUP / DURATION override.
# LAUNCH_PREFIX (common/serve.sh) wraps each server, e.g. a capped scope: systemd-run --user --scope -p CPUQuota=4800%
#   -p MemoryMax=170G (no nice: on a busy host it starves vLLM's scheduler thread)
# NS="14 18 22 26": run every setup at these session counts (stop at its first failure) instead of searching.
# usage: GPU=0 CPU_GB=190 SETUPS="recompute offload excl" experiments/kv_serve/rvs.sh
#        (L4 VM: CPU_GB=24 MM_GB=1 SCALE=0.09)
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
G=$(nvidia-smi -i ${GPU:?set GPU, e.g. GPU=0} --query-gpu=name --format=csv,noheader | tr ' ' '_')
OUT=results/$G${OUTSUB:+/$OUTSUB}; mkdir -p $OUT          # OUTSUB: a separate folder for another configuration
PORT=${PORT:-8202}
T=${TASK:-rvs}
MODEL=${MODEL:-Qwen/Qwen3-VL-2B-Instruct}
if [ $T = lvb ]; then WU=${WARMUP:-600}; DU=${DURATION:-600}; else WU=${WARMUP:-300}; DU=${DURATION:-180}; fi
CPU_GB=${CPU_GB:-190}; EC_GB=${EC_GB:-40}
B=$((CPU_GB << 30)); BKV=$(((CPU_GB - EC_GB) << 30)); BEC=$((EC_GB << 30))
COMMON=(--enable-prompt-tokens-details --mm-processor-cache-gb ${MM_GB:-4} --limit-mm-per-prompt '{"video":48,"image":0}'
        --max-model-len 32768)
[ -n "$GPU_KV_BYTES" ] && COMMON+=(--kv-cache-memory-bytes $GPU_KV_BYTES)
kvx() {  # kv_exclusive connector config: bytes, exclusive[, extra keys, e.g. ,"soft_exclusive":true]
  echo "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_connector_module_path\":\"kv_exclusive\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$1,\"lazy_offload\":true,\"exclusive\":$2$3}}"
}
SS=',"soft_exclusive":true,"sync_loads":true'; SA=',"soft_exclusive":true,"sync_loads":false'
ec() { echo "{\"ec_connector\":\"CountedECCPUConnector\",\"ec_connector_module_path\":\"ec_counted\",\"ec_role\":\"ec_both\",\"ec_connector_extra_config\":{\"ec_cpu_bytes\":$1}}"; }
SLIDE='{"kv_connector":"SlidingChunkConnector","kv_connector_module_path":"sliding_kv","kv_role":"kv_both"}'
declare -A ARGS=([recompute]="" [lru]="--enable-prefix-caching"
                 [offload]="--enable-prefix-caching --kv-offloading-size $CPU_GB --kv-offloading-backend native"
                 [offload_ec]="--enable-prefix-caching --kv-offloading-size $((CPU_GB - EC_GB)) --kv-offloading-backend native"
                 [lru_ec]="--enable-prefix-caching")
declare -A JSON=([lazy]="$(kvx $B false)" [excl]="$(kvx $B true)" [slide]="$SLIDE"
                 [slide_ec]="$SLIDE" [slide_excl]="$(kvx $B true $SS | sed s/kv_exclusive/kv_exclusive_sliding/)"
                 [slide_excl_ec]="$(kvx $BKV true $SS | sed s/kv_exclusive/kv_exclusive_sliding/)"
                 [slide_excl_async]="$(kvx $B true $SA | sed s/kv_exclusive/kv_exclusive_sliding/)"
                 [slide_excl_ec_async]="$(kvx $BKV true $SA | sed s/kv_exclusive/kv_exclusive_sliding/)"
                 [excl_ss]="$(kvx $B true $SS)")
declare -A ECJ=([slide_ec]="$(ec $B)" [lru_ec]="$(ec $B)" [slide_excl_ec]="$(ec $BEC)" [offload_ec]="$(ec $BEC)" [slide_excl_ec_async]="$(ec $BEC)")
declare -A GUESS=([recompute]=100 [lru]=120 [offload]=150 [lazy]=150 [excl]=170 [slide]=200
                  [slide_ec]=220 [excl_ss]=170 [slide_excl]=220 [slide_excl_ec]=240 [offload_ec]=150 [slide_excl_async]=220 [slide_excl_ec_async]=240)  # H200; x SCALE
for p in ${SETUPS:-recompute lru offload}; do
  TG=$p; [ -n "$REANCHOR" ] && TG=${p}_ra${REANCHOR/./}
  TG=$TG$TAGX                    # TAGX: a suffix for a code or config variant, e.g. _v2
  extra=(${ARGS[$p]})
  [ -n "${JSON[$p]}" ] && extra=(--enable-prefix-caching --kv-transfer-config "${JSON[$p]}")
  [ -n "${ECJ[$p]}" ] && extra+=(--ec-transfer-config "${ECJ[$p]}")
  "$COMMON_DIR/serve.sh" $GPU $PORT $MODEL $OUT/server_$T.$TG.log "${COMMON[@]}" "${extra[@]}" || continue
  g=${GUESS_N:-$($PY -c "print(max(2, int(${GUESS[$p]:-100} * ${SCALE:-1})))")}   # GUESS_N: one start for every setup
  echo "== $T $p (guess $g) $(date +%T)"
  SL=""; [ $p = recompute ] && SL=--sliding
  case $p in slide*) SL="--sliding --cache-salt sliding_kv";; esac
  [ -n "$REANCHOR" ] && SL="$SL --reanchor $REANCHOR"
  RA=(--mode rvs $SL --port $PORT --gpu $GPU --server-pid $(cat $PID_DIR/$PORT.pid) --tag ${T}034.$TG --data-dir $DATA_DIR
      --sessions ${T}_sessions.json --model $MODEL --warmup $WU --duration $DU --answers $OUT/${T}_answers.jsonl)
  if [ -n "$NS" ]; then          # fixed grid: the same session counts for every setup, stop at the first failure
    for n in $NS; do
      r=$(timeout 7200 $PY search.py --guess $n --points 1 --slo 5 --out $OUT/$T.jsonl -- "${RA[@]}"); echo "$r" | head -1
      echo "$r" | grep -q "ok=True" || break
    done
  else
    timeout 14400 $PY search.py --guess $g --points ${POINTS:-4} --slo 5 --out $OUT/$T.jsonl -- "${RA[@]}"
  fi
  "$COMMON_DIR/stop.sh" $PORT
done
echo DONE
