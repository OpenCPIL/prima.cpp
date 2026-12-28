#!/usr/bin/env bash
# research-v120 F6 tier: three ranks on one host, HiGHS auto-scheduler, no -lw. whatever the table
# decides, the output must be byte-identical to world 1. the rank 1 flags make it the weak one, so a
# removed middle rank has to relay the ring (forwarder) while the master and rank 2 compute.
# every rank prints its role; the tier reports them and fails when the output differs.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-llama-24l.gguf}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-68000}
TIMEOUT=${TIMEOUT:-1500}
TAG=${TAG:-topo}
W1_THREADS=${W1_THREADS:-4}
WEAK_THREADS=${WEAK_THREADS:-1}
rc=0

out=/tmp/v120-topo-$TAG
rm -f "$out"-*

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t "$WEAK_THREADS" -no-cnv -w 3 --rank 1 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-r1.log" 2>&1 &
w1=$!
sleep 5
"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 3 --rank 2 \
    --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$out-r2.log" 2>&1 &
w2=$!
sleep 5

timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 3 --rank 0 --data-port "$PORT" --signal-port $((PORT+250)) \
    -p "$PROMPT" >"$out-w3.out" 2>"$out-r0.log"
r3=$?

for p in $w1 $w2; do
    kill -TERM $p 2>/dev/null
done
for i in 1 2 3 4 5; do
    kill -0 $w1 2>/dev/null || kill -0 $w2 2>/dev/null || break
    sleep 1
done
for p in $w1 $w2; do
    kill -KILL $p 2>/dev/null
    wait $p 2>/dev/null
done

timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t "$W1_THREADS" -n "$N" --temp 0 -no-cnv \
    -p "$PROMPT" >"$out-w1.out" 2>/dev/null
r1=$?

roles=""
for f in "$out-r0.log" "$out-r1.log" "$out-r2.log"; do
    roles="$roles $(grep -a -o 'rank [0-9] is removed from the compute ring ([a-z]*)\|has no layers, [a-z ]*' "$f" | sort -u | tr '\n' ';')"
done

if [ $r1 -ne 0 ] || [ $r3 -ne 0 ]; then
    echo "  topo: FAIL (run $r1/$r3)"
    tail -3 "$out-r0.log"
    rc=1
elif ! cmp -s "$out-w1.out" "$out-w3.out"; then
    echo "  topo: FAIL (output differs from world 1)"
    diff "$out-w1.out" "$out-w3.out" | head -3
    rc=1
else
    echo "  topo: OK (roles:${roles:- none removed}; master [w ngl]: $(grep -a -m1 'final rank 0 of' "$out-r0.log" | sed 's/.*: window //'))"
fi

echo "  final rank 1 and 2:"
grep -a -h "final rank\|relaying the ring\|has no layers" "$out-r1.log" "$out-r2.log" | cut -c1-160 | sed 's/^/    /'

[ $rc -eq 0 ] && echo "v120-topo: OK" || echo "v120-topo: FAIL"
exit $rc
