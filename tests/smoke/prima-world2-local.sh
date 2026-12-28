#!/usr/bin/env bash
# research-v120: world 2 over the layer-window ring, both ranks on this host.
#   rank 1 = prefix (CPU, -t 2), rank 0 = master tail (-t 6, optionally -ngl)
# greedy output must equal the world-1 baseline (EXPECT).
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-12,12}
NGL=${NGL:-}
PORT=${PORT:-18355}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in Europe and the second largest in the world'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
LOAD_WAIT=${LOAD_WAIT:-6}   # HDD models: bump so the worker can bind its ports

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-w2-rank1.log 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-180} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) $NGL \
    -p "$PROMPT" > /tmp/v120-w2-rank0.log 2>&1
rc=$?
set -e

sleep 1
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-world2-local: master exited $rc (see /tmp/v120-w2-rank0.log)"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-w2-rank0.log || { echo "v120-world2-local: FAIL (see /tmp/v120-w2-rank0.log)"; head -3 /tmp/v120-w2-rank0.log; exit 1; }
echo "v120-world2-local: OK"
