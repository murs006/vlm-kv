#!/bin/bash
# Stop the vLLM server that serve.sh started on PORT (its whole process group). Touches nothing else.
# usage: stop.sh PORT
source "$(dirname "$0")/config.sh"
F=$PID_DIR/$1.pid
[ -f "$F" ] || { echo "no server recorded on port $1"; exit 0; }
P=$(cat "$F")
# The recorded PID leads the server's process group (setsid). A wrapper (py-spy, nsys) can exit before its vLLM
# children, so kill the whole group whenever any member is still alive, and wait until all members are gone.
if ps -o cmd= -p "$P" | grep -q "vllm serve\|nsys profile\|py-spy" || pgrep -g "$P" > /dev/null; then
  kill -- "-$P" 2> /dev/null
  for _ in $(seq 120); do pgrep -g "$P" > /dev/null || break; sleep 1; done
  pgrep -g "$P" > /dev/null && kill -9 -- "-$P" 2> /dev/null
fi
rm -f "$F"
# The /dev/shm regions the server mapped (serve.sh records them; vLLM does not remove them itself)
S=$PID_DIR/$1.shm
if [ -f "$S" ]; then
  while read -r f; do [ -n "$f" ] && [ -O "$f" ] && rm -f "$f"; done < "$S"
  rm -f "$S"
fi
