#!/usr/bin/env bash
# research-v120: HiGHS auto-scheduler tier. world 2 with no -lw: every rank profiles its device
# against the metadata-only model, the master solves the LP, the table is broadcast over the ring
# and each rank loads only its window. outputs must be byte-identical to world 1.
# device profiling runs fio benchmarks, so a case takes a few minutes on disk.
# TAG separates the /tmp artifacts of different builds (HiGHS vs the proportional fallback).
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-qwen2-24l.gguf}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-21000}
TIMEOUT=${TIMEOUT:-1200}
TAG=${TAG:-hs}
rc=0

if [ ! -x "$BIN/test-prima-dist-sched" ]; then
    echo "  unit: SKIP (test-prima-dist-sched not built)"
else
    if "$BIN/test-prima-dist-sched" ../f16-llama-24l.gguf >/tmp/v120-lp-$TAG-unit.log 2>&1; then
        echo "  unit (synthetic profiles): OK"
    else
        echo "  unit (synthetic profiles): FAIL"
        tail -12 /tmp/v120-lp-$TAG-unit.log
        rc=1
    fi
fi

check() { # name flags
    local name=$1 flags=$2
    local tag p
    tag=$(echo "$name" | tr -dc 'a-zA-Z0-9')
    p=$PORT
    PORT=$((PORT + 400))

    "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 2 --rank 1 $flags \
        --data-port "$p" --signal-port $((p+250)) </dev/null >/tmp/v120-lp-$TAG-$tag-r1.log 2>&1 &
    local worker=$!
    sleep 5

    timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 $flags --data-port "$p" --signal-port $((p+250)) \
        -p "$PROMPT" >/tmp/v120-lp-$TAG-$tag-w2.out 2>/tmp/v120-lp-$TAG-$tag-r0.log
    local r2=$?

    kill -TERM $worker 2>/dev/null
    for i in 1 2 3 4 5; do kill -0 $worker 2>/dev/null || break; sleep 1; done
    kill -KILL $worker 2>/dev/null
    wait $worker 2>/dev/null

    if [ "$name" = "cycles -k 2" ] && grep -aq "scheduler = proportional" "/tmp/v120-lp-$TAG-$tag-r0.log" \
        && grep -aq "needs the HiGHS table" "/tmp/v120-lp-$TAG-$tag-r0.log"; then
        echo "  $name: refused without HiGHS (OK, the proportional split has no cycle table)"
        return
    fi

    timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 4 -n "$N" --temp 0 -no-cnv \
        -p "$PROMPT" >/tmp/v120-lp-$TAG-$tag-w1.out 2>/dev/null
    local r1=$?

    local log0="/tmp/v120-lp-$TAG-$tag-r0.log"
    if [ $r1 -ne 0 ] || [ $r2 -ne 0 ]; then
        echo "  $name: FAIL (run $r1/$r2)"
        tail -3 "$log0"
        rc=1
    elif ! cmp -s /tmp/v120-lp-$TAG-$tag-w1.out /tmp/v120-lp-$TAG-$tag-w2.out; then
        echo "  $name: FAIL (output differs from world 1)"
        diff /tmp/v120-lp-$TAG-$tag-w1.out /tmp/v120-lp-$TAG-$tag-w2.out | head -3
        rc=1
    else
        local marker table
        if grep -q "Allocation Strategy (by HiGHS)" "$log0" && ! grep -q "fallback = speed negotiation" "$log0"; then
            marker="LP"
            table=$(awk '
                /Allocation Strategy \(by HiGHS\)/ { found = 1; n = 0 }
                found && /N Layer Window/ { sub(/.*: */, ""); W[++n] = $0 }
                found && /N GPU Layers/   { sub(/.*: */, ""); G[n] = $0 }
                END { for (i = 1; i <= n; i++) printf "%s/%s ", W[i], G[i] }' "$log0")
        elif grep -q "fallback = speed negotiation" "$log0"; then
            marker="speed fallback (LP dropped a rank)"
            table=$(grep -m1 "negotiated windows:" "$log0" | sed 's/.*windows://' | awk '{for (i = 1; i <= NF; i++) printf "%s ", $i}')
        elif grep -q "Allocation Strategy (proportional)" "$log0"; then
            marker="proportional"
            table=$(awk '
                /Allocation Strategy \(proportional\)/ { found = 1; n = 0 }
                found && /window = / { sub(/.*window = /, ""); sub(/, gpu layers = /, "/"); T[++n] = $0 }
                END { for (i = 1; i <= n; i++) printf "%s ", T[i] }' "$log0")
        else
            echo "  $name: ran, but no scheduler table was printed"
            rc=1
            return
        fi
        if [ "$name" = "cycles -k 2" ]; then
            local log1="/tmp/v120-lp-$TAG-$tag-r1.log"
            local w0 w1
            w0=$(grep -a "final rank 0 of 2" "$log0" | tail -1 | sed 's/.*window \([0-9]*\) layers.*/\1/')
            w1=$(grep -a "final rank 1 of 2" "$log1" | tail -1 | sed 's/.*window \([0-9]*\) layers.*/\1/')
            local sum=$(( ${w0:-0} + ${w1:-0} ))
            if [ "$sum" -le 0 ] || [ $(( L_LAYERS % sum )) -ne 0 ] || [ $(( L_LAYERS / sum )) -ne 2 ]; then
                echo "  $name: FAIL (both ranks must stay in the ring with k = 2: windows ${w0:-?} + ${w1:-?}, L = $L_LAYERS)"
                rc=1
                return
            fi
        fi
        echo "  $name: OK ($marker, w/ngl = ${table% })"
    fi
}

L_LAYERS=${L_LAYERS:-24}   # layer count of MODEL, the cycle check needs it

check "auto"          ""
check "master-prio"   "--master-priority 0.9"
check "cycles -k 2"   "-k 2 --master-priority 0.5"

[ $rc -eq 0 ] && echo "v120-lp: OK" || echo "v120-lp: FAIL"
exit $rc
