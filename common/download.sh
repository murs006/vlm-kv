#!/bin/bash
# Fetch the UCF-Crime test set (290 labeled videos + official anomaly annotations) and the model weights
# into $ROOT (see config.sh). Safe to rerun: finished files are skipped. Use the same command on a new machine.
set -eu
source "$(dirname "$0")/config.sh"
export HF_HUB_OFFLINE=0
HF=$VENV_BIN/hf
mkdir -p "$DATA_DIR" && cd "$DATA_DIR"
$HF download jinmang2/ucf_crime --repo-type dataset --local-dir ucf_meta --include "UCF_Crimes-Train-Test-Split/*"
$HF download backseollgi/UCF-Crime_TEST_SET --repo-type dataset --local-dir . --include "*.tar.gz"
[ -d test_videos ] || { mkdir -p test_videos && tar -xzf UCF-Crime_TEST_SET.tar.gz -C test_videos; }
for m in Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct \
         Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct; do
  $HF download "$m" > /dev/null && echo "ok $m"
done
