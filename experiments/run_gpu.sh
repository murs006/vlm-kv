#!/bin/bash
# Reproduce the profiling measurements (decode anatomy D1–D3, capacity Q4) on another GPU type.
# Results go to experiments/*/results/<GPU name>/, next to the H200 ones; decode_anatomy/figures.py picks up every GPU
# directory it finds. The H200 and L4 results were taken with vLLM 0.29 (the venv now has 0.34; see README).
#
# Setup on the new machine (once; NVIDIA driver >= 580 for torch's CUDA 13 build):
#   uv venv .venv -p /usr/bin/python3.12 && uv pip sync --python .venv/bin/python requirements.lock   # the one venv
#   export ROOT=/path/with/100GB                                          # large files; also set it in every shell you run from
#   common/download.sh                                                    # videos + weights (about 60 GB)
#   .venv/bin/python experiments/exp3_capacity/prepare_data.py --data-dir $ROOT/data   # labeled windows (about 4 min)
#   Nsight Systems (nsys) on PATH for the traced steps (C1, C2, C3); the H200 and L4 runs used 2024.5.1
#   Python 3.12 headers (python3.12-dev) and a C++ compiler: Triton and FlashInfer compile small kernels when the server starts
#   analyze.py needs the GPU's memory bandwidth: add the GPU to its table, or it stops with an error
# Afterwards: cd experiments/decode_anatomy && ../../.venv/bin/python figures.py to add the new GPU to the figures.
#
# usage: [SMALL_GPU=1] [START_PHASE=2] experiments/run_gpu.sh GPU_A [GPU_B]   (run inside tmux; about 3 h with two GPUs on an H200-class GPU)
#   SMALL_GPU=1 for 24 GB GPUs (e.g. L4): the 7-8B models don't fit, so the 4B takes the 8B's place and the 7B is skipped;
#   traced decode windows are 2 s (steps are ~10x longer), the ablation cells are ones whose KV fits, and C3's description
#   cells run 4 periods with tracing from 80 s (descriptions take ~10x longer, so the untraced stretch must be longer).
# Two phases: decode microbenchmarks on both GPUs, then serving experiments. The microbenchmarks (incl. the host-work
# ablation) thus never share the host CPUs with the 8-process video front ends. GPU clocks/power/throttling are logged
# every 5 s to experiments/run_gpu.gpu.log.
set -u
cd "$(dirname "$0")/.."
A=$1; B=${2:-$1}
S3=Qwen/Qwen3-VL; S25=Qwen/Qwen2.5-VL
LOG=experiments/run_gpu.log
lane(){  # GPU, then commands one per line
  local g=$1; shift
  for cmd in "$@"; do echo "[$(date +%H:%M:%S)] GPU $g: $cmd" | tee -a $LOG; bash -c "$cmd"; done
}
phase(){  # name; runs PHASE_A on GPU A and PHASE_B on GPU B in parallel (one after the other on a single GPU)
  [ "${1%%:*}" -lt "${START_PHASE:-1}" ] && return   # START_PHASE=2 resumes at the serving phase
  echo "[$(date +%H:%M:%S)] phase $1" | tee -a $LOG
  if [ "$A" != "$B" ]; then   # wait for the two lanes only, not the clock logger
    lane "$A" "${PHASE_A[@]}" & local pa=$!; lane "$B" "${PHASE_B[@]}" & local pb=$!; wait $pa $pb
  else lane "$A" "${PHASE_A[@]}" "${PHASE_B[@]}"; fi
}
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv -l 5 >> experiments/run_gpu.gpu.log 2>&1 &
SMI=$!; trap 'kill $SMI 2> /dev/null' EXIT

if [ "${SMALL_GPU:-0}" = 1 ]; then
  BIG=$S3-4B-Instruct
  export PROFILE_S=2 C3_SPECS="alert:8:6:30 detailed:32:4:80"   # long answers get a longer untraced stretch
  ABL="CELLS='1:1024 1:16384 16:1024 16:4096 64:1024' experiments/decode_anatomy/run_ablation.sh"
  PHASE_A=("experiments/decode_anatomy/run_anatomy.sh $A $S3-2B-Instruct"
           "MODELS=$S3-2B-Instruct $ABL $A default eager no_async fp8_kv")
  PHASE_B=("experiments/decode_anatomy/run_anatomy.sh $B $BIG $S25-3B-Instruct"
           "MODELS=$BIG $ABL $B default eager no_async fp8_kv")
  phase "1: decode microbenchmarks"
  PHASE_A=("experiments/exp3_capacity/run_profile.sh $A $S3-2B-Instruct $S25-3B-Instruct"
           "experiments/exp3_capacity/run_under_load.sh $A $S3-2B-Instruct"
           "experiments/exp3_capacity/run_validation.sh $A $S3-2B-Instruct:fps2:8 $S3-2B-Instruct:fps0.5:8"
           "experiments/exp3_capacity/run_profile_evs.sh $A $S3-2B-Instruct")
  PHASE_B=("experiments/exp3_capacity/run_profile.sh $B $BIG"
           "experiments/exp3_capacity/run_under_load.sh $B $BIG"
           "experiments/exp3_capacity/run_validation.sh $B $BIG:fps2:8"
           "experiments/exp3_capacity/run_profile_evs.sh $B $S25-3B-Instruct")
  phase "2: serving"
else
  PHASE_A=("experiments/decode_anatomy/run_anatomy.sh $A $S3-2B-Instruct $S3-4B-Instruct")
  PHASE_B=("experiments/decode_anatomy/run_anatomy.sh $B $S3-8B-Instruct $S25-3B-Instruct"
           "MODELS='$S3-2B-Instruct $S3-8B-Instruct' experiments/decode_anatomy/run_ablation.sh $B default no_async fp8_kv")
  phase "1: decode microbenchmarks"
  PHASE_A=("experiments/exp3_capacity/run_profile.sh $A $S3-2B-Instruct $S25-3B-Instruct $S3-4B-Instruct"
           "experiments/exp3_capacity/run_under_load.sh $A $S3-2B-Instruct"
           "experiments/exp3_capacity/run_validation.sh $A $S3-2B-Instruct:fps2:8 $S3-2B-Instruct:fps0.5:8"
           "experiments/exp3_capacity/run_profile_evs.sh $A $S3-2B-Instruct $S25-3B-Instruct")
  PHASE_B=("experiments/exp3_capacity/run_profile.sh $B $S25-7B-Instruct $S3-8B-Instruct"
           "experiments/exp3_capacity/run_under_load.sh $B $S3-8B-Instruct"
           "experiments/exp3_capacity/run_validation.sh $B $S3-8B-Instruct:fps2:8")
  phase "2: serving"
fi
echo "[$(date +%H:%M:%S)] all done; now run decode_anatomy/figures.py" | tee -a $LOG
