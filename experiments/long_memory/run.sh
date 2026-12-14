#!/bin/bash
# Step 1: accuracy vs. visual history on RVS-Ego yes/no questions, 2B then 8B (one H200).
# usage: CUDA_VISIBLE_DEVICES=0 experiments/long_memory/run.sh
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
mkdir -p results
for m in 2B 8B; do
  timeout 7200 $PY accuracy.py --model Qwen/Qwen3-VL-$m-Instruct --out results/$m.jsonl > results/$m.log 2>&1
done
echo DONE
