#!/usr/bin/env bash
# research-v120: auto-scheduler tier - world 2 without -lw. ranks profile themselves on a
# temporary full context, negotiate the layer table over the ring, then run the same windowed
# path as the manual -lw tiers. output must equal EXPECT.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
PORT=${PORT:-19055}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in Europe and the second largest in the world'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
LOAD_WAIT=${LOAD_WAIT:-5}
TIMEOUT=${TIMEOUT:-900}

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 1 --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-auto-rank1.log 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 --data-port "$PORT" --signal-port $((PORT+100)) \
    -p "$PROMPT" > /tmp/v120-auto-rank0.log 2>&1
rc=$?
set -e

# the master exit stops the ring; give the worker a moment, then hard-kill stragglers
sleep 2
kill -TERM "$worker" 2>/dev/null || true
for i in 1 2 3 4 5; do kill -0 "$worker" 2>/dev/null || break; sleep 1; done
kill -KILL "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-world2-auto: master exited $rc (see /tmp/v120-auto-rank0.log)"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-auto-rank0.log || { echo "v120-world2-auto: FAIL (see /tmp/v120-auto-rank0.log)"; head -3 /tmp/v120-auto-rank0.log; exit 1; }
if grep -q "Allocation Strategy" /tmp/v120-auto-rank0.log; then
    echo "  path: HiGHS LP table"
else
    echo "  path: proportional fallback"
fi
echo "v120-world2-auto: OK"
