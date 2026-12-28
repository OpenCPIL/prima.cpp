#!/usr/bin/env bash
# research-v120 ring start race: the master starts first and sends its first decode message while the
# worker is still creating its context. the message must not be dropped by the worker's init drain
# and the run must finish with the expected text. with a bad build the run hangs until TIMEOUT.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}       # worker
BIN0=${BIN0:-build-vk/bin}  # master: the Vulkan build, where the hang was seen
MODEL=${MODEL:-../Llama-3.2-1B-Instruct-Q4_K_M.gguf}
CTX=${CTX:-16384}
DELAY=${DELAY:-10}
PORT=${PORT:-76000}
TIMEOUT=${TIMEOUT:-150}
N=${N:-16}
EXPECT=${EXPECT:-'The capital of France is Paris'}
PROMPT=${PROMPT:-'The capital of France is'}
TAG=${TAG:-race}
out=/tmp/v120-race-$TAG
rc=0

"$BIN0/llama-completion" -m "$MODEL" -c "$CTX" -b 16 -t 4 -n "$N" --temp 0 -no-cnv -w 2 --rank 0 -lw 1,15 \
    --data-port "$PORT" --signal-port $((PORT+250)) -p "$PROMPT" >"$out-m.out" 2>"$out-m.log" &
m=$!

sleep "$DELAY"

"$BIN/llama-completion" -m "$MODEL" -c "$CTX" -b 16 -t 2 -no-cnv -w 2 --rank 1 -lw 1,15 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-w.log" 2>&1 &
w=$!

m_done=0
for i in $(seq 1 "$TIMEOUT"); do
    if ! kill -0 $m 2>/dev/null; then
        m_done=1
        break
    fi
    sleep 1
done

if [ $m_done -eq 0 ]; then
    kill -KILL $m 2>/dev/null
    wait $m 2>/dev/null
    echo "  race: FAIL (master hung for ${TIMEOUT}s)"
    rc=1
else
    wait $m 2>/dev/null
    code=$?
    if [ $code -ne 0 ]; then
        echo "  race: FAIL (master exit $code)"
        tail -3 "$out-m.log"
        rc=1
    elif ! grep -qF "$EXPECT" "$out-m.out"; then
        echo "  race: FAIL (missing '$EXPECT')"
        rc=1
    else
        echo "  race: OK (worker started ${DELAY}s after the master, ctx $CTX)"
    fi
fi

kill -KILL $w 2>/dev/null
wait $w 2>/dev/null

[ $rc -eq 0 ] && echo "v120-ring-race: OK" || echo "v120-ring-race: FAIL"
exit $rc
