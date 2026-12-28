#!/usr/bin/env bash
# research-v120 F6 liveness tier: world 2 with a manual table, the master is killed with SIGKILL in
# the middle of a generation. the worker must notice that the ring went silent and exit with a
# non-zero code after the idle timeout, instead of waiting forever.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-llama-24l.gguf}
PORT=${PORT:-69000}
IDLE=${IDLE:-10}
LIMIT=${LIMIT:-120}
TAG=${TAG:-live}
out=/tmp/v120-live-$TAG
rc=0

export LLAMA_DIST_IDLE_TIMEOUT=$IDLE

"$BIN/llama-completion" -m "$MODEL" -c 8192 -b 16 -t 2 -no-cnv -w 2 --rank 1 -lw 12,12 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-w.log" 2>&1 &
w=$!
sleep 5

"$BIN/llama-completion" -m "$MODEL" -c 8192 -b 16 -t 4 -n 7000 --temp 0 -no-cnv -w 2 --rank 0 -lw 12,12 \
    --data-port "$PORT" --signal-port $((PORT+250)) -p "liveness test" >"$out-m.out" 2>"$out-m.log" &
m=$!

# wait until the master has produced tokens: the ring is up and a decode is in flight
for i in $(seq 1 120); do
    grep -aq "generate:" "$out-m.log" 2>/dev/null && break
    sleep 1
done
sleep 2

t0=$(date +%s)
kill -KILL $m 2>/dev/null
wait $m 2>/dev/null

# the worker has to leave on its own; the limit covers the idle timeout plus the scheduling slack
w_done=0
for i in $(seq 1 $LIMIT); do
    if ! kill -0 $w 2>/dev/null; then
        w_done=1
        break
    fi
    sleep 1
done
t1=$(date +%s)

if [ $w_done -eq 0 ]; then
    kill -KILL $w 2>/dev/null
    wait $w 2>/dev/null
    echo "  kill -9 master: FAIL (worker still alive after ${LIMIT}s)"
    rc=1
else
    wait $w 2>/dev/null
    code=$?
    waited=$((t1 - t0))
    if [ $code -eq 0 ]; then
        echo "  kill -9 master: FAIL (worker exited 0, expected an error after the idle timeout)"
        rc=1
    elif ! grep -aq "lost the ring" "$out-w.log"; then
        echo "  kill -9 master: FAIL (worker exited $code without the ring message)"
        tail -3 "$out-w.log"
        rc=1
    else
        echo "  kill -9 master: OK (worker exit $code after ~${waited}s, idle timeout ${IDLE}s)"
    fi
fi

# case 2: the worker dies, the master must notice the silent ring and leave with a non-zero code
p2=$((PORT + 500))
"$BIN/llama-completion" -m "$MODEL" -c 8192 -b 16 -t 2 -no-cnv -w 2 --rank 1 -lw 12,12 \
    --data-port "$p2" --signal-port $((p2+250)) </dev/null >"$out-w2.log" 2>&1 &
w=$!
sleep 5

"$BIN/llama-completion" -m "$MODEL" -c 8192 -b 16 -t 4 -n 7000 --temp 0 -no-cnv -w 2 --rank 0 -lw 12,12 \
    --data-port "$p2" --signal-port $((p2+250)) -p "liveness test" >"$out-m2.out" 2>"$out-m2.log" &
m=$!

for i in $(seq 1 120); do
    grep -aq "generate:" "$out-m2.log" 2>/dev/null && break
    sleep 1
done
sleep 2

t0=$(date +%s)
kill -KILL $w 2>/dev/null
wait $w 2>/dev/null

m_done=0
for i in $(seq 1 $LIMIT); do
    if ! kill -0 $m 2>/dev/null; then
        m_done=1
        break
    fi
    sleep 1
done
t1=$(date +%s)

if [ $m_done -eq 0 ]; then
    kill -KILL $m 2>/dev/null
    wait $m 2>/dev/null
    echo "  kill -9 worker: FAIL (master still alive after ${LIMIT}s)"
    rc=1
else
    wait $m 2>/dev/null
    code=$?
    waited=$((t1 - t0))
    if [ $code -eq 0 ]; then
        echo "  kill -9 worker: FAIL (master exited 0, expected an error after the idle timeout)"
        rc=1
    elif ! grep -aq "lost the ring" "$out-m2.log"; then
        echo "  kill -9 worker: FAIL (master exited $code without the ring message)"
        tail -3 "$out-m2.log"
        rc=1
    else
        echo "  kill -9 worker: OK (master exit $code after ~${waited}s, idle timeout ${IDLE}s)"
    fi
fi

[ $rc -eq 0 ] && echo "v120-liveness: OK" || echo "v120-liveness: FAIL"
exit $rc
