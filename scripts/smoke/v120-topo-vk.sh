#!/usr/bin/env bash
# research-v120 F6 tier with a Vulkan master: three ranks, HiGHS auto-scheduler, no -lw. the master
# is the Vulkan build, the two workers are CPU-only builds. a backend mix is not byte-identical to
# world 1 (see v120-lp-vk.sh), so the check is the expected text plus the roles printed by the ranks.
# the scheduler may remove a rank; a removed rank must relay (forwarder) and the run must finish.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN0=${BIN0:-build-vk/bin}   # master: Vulkan build
BIN=${BIN:-build/bin}        # workers: CPU-only build
MODEL=${MODEL:-../Llama-3.2-1B-Instruct-Q4_K_M.gguf}
N=${N:-16}
PROMPT=${PROMPT:-'The capital of France is'}
EXPECT=${EXPECT:-'The capital of France is Paris'}
PORT=${PORT:-78000}
TIMEOUT=${TIMEOUT:-1500}
TAG=${TAG:-topovk}
out=/tmp/v120-$TAG
rc=0

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 1 -no-cnv -w 3 --rank 1 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-r1.log" 2>&1 &
w1=$!
sleep 5
"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 3 --rank 2 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-r2.log" 2>&1 &
w2=$!
sleep 5

timeout "$TIMEOUT" "$BIN0/llama-completion" -m "$MODEL" -c 512 -b 16 -t 4 -n "$N" --temp 0 -no-cnv \
    -w 3 --rank 0 ${FLAGS:-} --data-port "$PORT" --signal-port $((PORT+250)) \
    -p "$PROMPT" >"$out-r0.out" 2>"$out-r0.log"
r0=$?

sleep 2
kill -TERM $w1 $w2 2>/dev/null
for i in 1 2 3 4 5; do kill -0 $w1 2>/dev/null || kill -0 $w2 2>/dev/null || break; sleep 1; done
kill -KILL $w1 $w2 2>/dev/null
wait $w1 2>/dev/null
wait $w2 2>/dev/null

roles=$(grep -a -h -o 'rank [0-9] is removed from the compute ring ([a-z]*)' "$out-r0.log" "$out-r1.log" "$out-r2.log" 2>/dev/null | sort -u | tr '\n' ';' || true)
echo "  roles: ${roles:-none removed}"

if [ $r0 -ne 0 ]; then
    echo "  topo-vk: FAIL (master exit $r0)"
    tail -3 "$out-r0.log"
    rc=1
elif ! grep -qF "$EXPECT" "$out-r0.out"; then
    echo "  topo-vk: FAIL (missing '$EXPECT')"
    tail -2 "$out-r0.out"
    rc=1
else
    echo "  topo-vk: OK (master ran on the Vulkan build, the expected text is in the output)"
fi

[ $rc -eq 0 ] && echo "v120-topo-vk: OK" || echo "v120-topo-vk: FAIL"
exit $rc
