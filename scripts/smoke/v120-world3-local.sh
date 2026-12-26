#!/usr/bin/env bash
# research-v120: world 3 over the layer-window ring, all ranks on this host.
#   rank 1 [0,8), rank 2 [8,16), master rank 0 [16,24) for the default model
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-8,8,8}
PORT=${PORT:-18365}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in Europe and the second largest in the world'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
LOAD_WAIT=${LOAD_WAIT:-6}

pids=()
for r in 1 2; do
    "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 3 --rank "$r" -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
        </dev/null > "/tmp/v120-w3-rank$r.log" 2>&1 &
    pids+=($!)
done
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-180} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 4 -n "$N" --temp 0 -no-cnv \
    -w 3 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    -p "$PROMPT" > /tmp/v120-w3-rank0.log 2>&1
rc=$?
set -e

sleep 1
kill "${pids[@]}" 2>/dev/null || true
wait 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-world3-local: master exited $rc (see /tmp/v120-w3-rank0.log)"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-w3-rank0.log || { echo "v120-world3-local: FAIL (see /tmp/v120-w3-rank0.log)"; head -3 /tmp/v120-w3-rank0.log; exit 1; }
echo "v120-world3-local: OK"
