#!/bin/bash
# Step A2 (gate before the decode anatomy): on this driver, can we see the individual kernels inside vLLM's
# CUDA graphs, and do the traced steps match the decode step the client measures?
# One cell (Qwen3-VL-2B, batch 16, 4K context), traced two ways: Nsight Systems (CUDA profiler API range,
# graph node tracing) and the PyTorch profiler. Text-only requests, so one front-end process is enough.
# usage: tooling_check.sh GPU
set -u
cd "$(dirname "$0")"; source ../../common/config.sh
GPU=$1; PORT=8160; MODEL=Qwen/Qwen3-VL-2B-Instruct; OUT=$PWD/results/tooling_check; mkdir -p "$OUT"
export API_SERVERS=1
CELL="--model $MODEL --B 16 --L 4096 --T 256 --reps 3"

# 1) no profiler: reference step time
"$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/plain.server.log" || exit 1
"$PY" bench.py --port "$PORT" $CELL --tag plain --out "$OUT/bench.jsonl"
"$COMMON_DIR/stop.sh" "$PORT"

# 2) Nsight Systems, capture only between /start_profile and /stop_profile
LAUNCH_PREFIX="$(command -v nsys) profile -o $OUT/nsys_cell --force-overwrite true --trace cuda,nvtx,osrt \
  --cuda-graph-trace node --capture-range cudaProfilerApi --capture-range-end stop --sample none --cpuctxsw none" \
  "$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/nsys.server.log" --profiler-config '{"profiler": "cuda"}' || exit 1
"$PY" bench.py --port "$PORT" $CELL --profile --tag nsys --out "$OUT/bench.jsonl"
"$COMMON_DIR/stop.sh" "$PORT"

# 3) PyTorch profiler
"$COMMON_DIR/serve.sh" "$GPU" "$PORT" "$MODEL" "$OUT/torch.server.log" \
  --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$OUT/torch\", \"torch_profiler_with_stack\": false}" || exit 1
"$PY" bench.py --port "$PORT" $CELL --profile --tag torch --out "$OUT/bench.jsonl"
"$COMMON_DIR/stop.sh" "$PORT"
ls -la "$OUT" "$OUT/torch" 2>&1 | tail -20
