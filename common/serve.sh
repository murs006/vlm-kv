#!/bin/bash
# Start one vLLM server in the background and record its PID (stop it with stop.sh PORT).
# usage: serve.sh GPU PORT MODEL LOG [extra vllm args...]
# Set VLLM_PATCHES=1 to load common/vllm_patches (local fixes; the installed vLLM is untouched).
# common/vllm_ext (our connectors, e.g. kv_exclusive) is always on PYTHONPATH; nothing loads it unless asked.
# Set LAUNCH_PREFIX to wrap the server, e.g. LAUNCH_PREFIX="nsys profile -o trace ..." for profiling.
#
# CUDA graphs on, prefix and multimodal caches off, $API_SERVERS front-end processes, 16-token KV blocks (0.34's
# default is 64; 16 matches earlier runs and the simulator), per-request mm kwargs allowed (fps per request). Also:
# the video loader takes every frame of the file (fps 8 is above any file's rate), so each window file
# decides exactly which frames the model sees; requests pass the file's frame rate as mm_processor_kwargs.
source "$(dirname "$0")/config.sh"
GPU=$1; PORT=$2; MODEL=$3; LOG=$4; shift 4
mkdir -p "$PID_DIR"
# Never start on a port that already answers: the health check below would otherwise accept a leftover server
if curl -sf -m 2 "localhost:$PORT/health" > /dev/null; then echo "port $PORT already serving; refusing to start" >&2; exit 1; fi
[ "${VLLM_PATCHES:-0}" = 1 ] && export PYTHONPATH=$COMMON_DIR/vllm_patches${PYTHONPATH:+:$PYTHONPATH}
export PYTHONPATH=$COMMON_DIR/vllm_ext${PYTHONPATH:+:$PYTHONPATH}   # our KV/EC connectors (kv_connector_module_path)
# vLLM leaves its /dev/shm regions (encoder-output tier, native CPU KV tier) behind when a server stops; a later
# server can then find /dev/shm too full. stop.sh removes what its server mapped (recorded below); here, also remove
# our own vllm_* regions older than 30 min that none of our processes maps (left by servers started before this).
mapped_shm() { for p in "$@"; do grep -oE '/dev/shm/[^ ]+' /proc/$p/maps 2> /dev/null; done | sort -u; }
IN_USE=$(mapped_shm $(pgrep -u "$(id -u)"))
for f in $(find /dev/shm -maxdepth 1 -name 'vllm_*' -user "$(id -u)" -mmin +30 2> /dev/null); do
  grep -qxF "$f" <<< "$IN_USE" || { echo "removing stale $f ($(stat -c %s "$f") bytes)" >&2; rm -f "$f"; }
done
PATH=$VENV_BIN:$PATH CUDA_VISIBLE_DEVICES=$GPU setsid ${LAUNCH_PREFIX:-} "$VENV_BIN/vllm" serve "$MODEL" --port "$PORT" \
  --max-model-len 16384 --gpu-memory-utilization "$GPU_MEM" --max-num-seqs 256 \
  --disable-prefix-caching --mm-processor-cache-gb 0 --block-size 16 --trust-request-mm-kwargs --api-server-count "$API_SERVERS" \
  --allowed-local-media-path "$DATA_DIR/windows" --limit-mm-per-prompt '{"video":1,"image":0}' \
  --media-io-kwargs '{"video":{"fps":8}}' \
  "$@" > "$LOG" 2>&1 &
echo $! > "$PID_DIR/$PORT.pid"
for _ in $(seq 400); do   # up to 20 min: on a busy shared host, starting 8 front ends alone has taken 7 min
  if curl -sf "localhost:$PORT/health" > /dev/null; then   # healthy: record the /dev/shm regions it maps
    mapped_shm $(pgrep -g "$(cat "$PID_DIR/$PORT.pid")") > "$PID_DIR/$PORT.shm"; exit 0
  fi
  kill -0 "$(cat "$PID_DIR/$PORT.pid")" 2> /dev/null || { echo "server on $PORT died; see $LOG"; exit 1; }
  sleep 3
done
# Stop it: a server that comes up later would otherwise answer the health check of the next server on this port
echo "server on $PORT not healthy after 20 min; stopping it; see $LOG"; "$COMMON_DIR/stop.sh" "$PORT"; exit 1
