#!/usr/bin/env bash
# research-v120: HiGHS auto-scheduler tier. world 2 with no -lw: every rank profiles its device
# against the metadata-only model, the master solves the LP, the table is broadcast over the ring
# and each rank loads only its window. outputs must be byte-identical to world 1.
# device profiling runs fio benchmarks, so a case takes a few minutes on disk.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-qwen2-24l.gguf}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-19700}
TIMEOUT=${TIMEOUT:-900}
rc=0

if [ ! -x "$BIN/test-dist-sched" ]; then
    echo "  unit: SKIP (test-dist-sched not built)"
else
    if "$BIN/test-dist-sched" ../f16-llama-24l.gguf >/tmp/v120-lp-unit.log 2>&1; then
        echo "  unit (synthetic profiles): OK"
    else
        echo "  unit (synthetic profiles): FAIL"
        tail -12 /tmp/v120-lp-unit.log
        rc=1
    fi
fi

check() { # name flags
    local name=$1 flags=$2
    local p=$PORT
    PORT=$((PORT + 300))

    "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 2 --rank 1 $flags \
        --data-port "$p" --signal-port $((p+100)) </dev/null >/tmp/v120-lp-r1.log 2>&1 &
    local worker=$!
    sleep 5

    timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 $flags --data-port "$p" --signal-port $((p+100)) \
        -p "$PROMPT" >/tmp/v120-lp-w2.out 2>/tmp/v120-lp-r0.log
    local r2=$?

    kill -TERM $worker 2>/dev/null
    for i in 1 2 3 4 5; do kill -0 $worker 2>/dev/null || break; sleep 1; done
    kill -KILL $worker 2>/dev/null
    wait $worker 2>/dev/null

    timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 4 -n "$N" --temp 0 -no-cnv \
        -p "$PROMPT" >/tmp/v120-lp-w1.out 2>/dev/null
    local r1=$?

    if [ $r1 -ne 0 ] || [ $r2 -ne 0 ]; then
        echo "  $name: FAIL (run $r1/$r2)"
        tail -3 /tmp/v120-lp-r0.log
        rc=1
    elif ! cmp -s /tmp/v120-lp-w1.out /tmp/v120-lp-w2.out; then
        echo "  $name: FAIL (output differs from world 1)"
        diff /tmp/v120-lp-w1.out /tmp/v120-lp-w2.out | head -3
        rc=1
    else
        local marker
        if grep -q "Allocation Strategy" /tmp/v120-lp-r0.log; then
            marker="LP"
        elif grep -q "proportional split" /tmp/v120-lp-r0.log; then
            marker="proportional fallback"
        else
            echo "  $name: ran, but no scheduler table was printed"
            rc=1
            return
        fi
        local table
        table=$(grep "N Layer Window" /tmp/v120-lp-r0.log | awk -F: '{gsub(/ /, "", $NF); printf "%s/", $NF}')
        echo "  $name: OK ($marker, w = ${table%/})"
    fi
}

check "auto"          ""
check "master-prio"   "--master-priority 0.9"
check "cycles -k 2"   "-k 2"

[ $rc -eq 0 ] && echo "v120-lp: OK" || echo "v120-lp: FAIL"
exit $rc
