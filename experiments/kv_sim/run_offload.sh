#!/bin/bash
# KV offloading calibration on one GPU (any type): copy speed, then hit / load / recompute cost per question at
# M = 6K, 16K, 40K tokens. Writes results/<GPU name>/{pcie,offload_gpu,offload_cpu}.txt.
# usage: CUDA_VISIBLE_DEVICES=0 CPU_GB=300 experiments/kv_sim/run_offload.sh      (CPU_GB: pinned CPU tier, GB)
cd "$(dirname "$0")"
source ../../common/config.sh
export PATH=$VENV_BIN:$PATH
G=$($PY -c "import torch; print(torch.cuda.get_device_name(0).replace(' ', '_'))")
mkdir -p results/$G
F='^NVIDIA|^M=|^KV per|^one|^64 KB|^contig|Error'
timeout 600 $PY calib.py pcie 2>&1 | grep -E "$F" > results/$G/pcie.txt
timeout 3600 $PY offload.py gpu 6000 16000 40000 2>&1 | grep -E "$F" > results/$G/offload_gpu.txt
timeout 3600 $PY offload.py offload 6000 16000 40000 2>&1 | grep -E "$F" > results/$G/offload_cpu.txt
echo DONE
