#!/usr/bin/env bash
# research-v120: -k > 1 needs the HiGHS table. an architecture the auto-scheduler does not model
# takes the speed fallback, which only produces a one-cycle table, so both ranks must refuse
# -k 2 at once with an error (non-zero exit), not hang and not run with k = 1.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-qwen3.gguf}
PORT=${PORT:-68600}
TIMEOUT=${TIMEOUT:-120}
TAG=${TAG:-fb}
out=/tmp/v120-fb-$TAG
rc=0

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n 4 --temp 0 -no-cnv -w 2 --rank 1 -k 2 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-w.log" 2>&1 &
w=$!
sleep 2

timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n 4 --temp 0 -no-cnv -w 2 --rank 0 -k 2 \
    --data-port "$PORT" --signal-port $((PORT+250)) -p "The capital of France is" >"$out-m.out" 2>"$out-m.log"
m_rc=$?

timeout 30 bash -c "while kill -0 $w 2>/dev/null; do sleep 1; done" || kill -KILL $w 2>/dev/null
wait $w 2>/dev/null
w_rc=$?

if [ $m_rc -eq 0 ] || [ $w_rc -eq 0 ]; then
    echo "  -k 2 on the speed fallback: FAIL (master $m_rc, worker $w_rc, expected both non-zero)"
    rc=1
elif ! grep -aq "needs the HiGHS table" "$out-m.log" || ! grep -aq "needs the HiGHS table" "$out-w.log"; then
    echo "  -k 2 on the speed fallback: FAIL (no refusal message on both ranks)"
    tail -2 "$out-m.log" "$out-w.log"
    rc=1
else
    echo "  -k 2 on the speed fallback: OK (master $m_rc, worker $w_rc, both refused)"
fi

[ $rc -eq 0 ] && echo "v120-fallback: OK" || echo "v120-fallback: FAIL"
exit $rc
