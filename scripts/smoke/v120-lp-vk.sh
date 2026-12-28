#!/usr/bin/env bash
# research-v120: LP auto-scheduler with a Vulkan master (rank 0) and a CPU-only worker (rank 1),
# no -lw. the LP must see one GPU rank and one CPU rank: the master may offload layers, the
# worker must not. the run must stay semantically correct (EXPECT substring); a mixed-backend
# stream is not byte-identical to a single-build world 1, so no cmp here.
# BIN0 must be a Vulkan build, BIN1 a CPU-only build (otherwise both ranks look like GPUs).
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN0=${BIN0:-build-vk/bin}   # master: Vulkan build
BIN1=${BIN1:-build/bin}      # worker: CPU-only build
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
PROMPT=${PROMPT:-'The capital of France is'}
EXPECT=${EXPECT:-'The capital of France is Paris'}
N=${N:-16}
PORT=${PORT:-31000}
TIMEOUT=${TIMEOUT:-1200}
TAG=${TAG:-vk}
rc=0

# the LP block lists the ranks in order: "N Layer Window : w" and "N GPU Layers : g" per device
lp_block() { # log -> "w0 ngl0 w1 ngl1 ..."
    awk '
        /Allocation Strategy \(by HiGHS\)/ { found = 1; w = ""; g = ""; delete W; delete G; n = 0 }
        found && /N Layer Window/ { sub(/.*: */, ""); W[++n] = $0 }
        found && /N GPU Layers/   { sub(/.*: */, ""); G[n] = $0 }
        END {
            out = ""
            for (i = 1; i <= n; i++) out = out W[i] " " G[i] " "
            print out
        }' "$1"
}

run_case() { # name flags
    local name=$1 flags=$2
    local log0="/tmp/v120-lp-$TAG-r0.log" log1="/tmp/v120-lp-$TAG-r1.log"

    "$BIN1/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 2 --rank 1 $flags \
        --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$log1" 2>&1 &
    local worker=$!
    sleep 5

    timeout "$TIMEOUT" "$BIN0/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 $flags --data-port "$PORT" --signal-port $((PORT+250)) \
        -p "$PROMPT" >/tmp/v120-lp-$TAG-w2.out 2>"$log0"
    local r=$?

    kill -TERM $worker 2>/dev/null
    for i in 1 2 3 4 5; do kill -0 $worker 2>/dev/null || break; sleep 1; done
    kill -KILL $worker 2>/dev/null
    wait $worker 2>/dev/null

    PORT=$((PORT + 400))

    if [ $r -ne 0 ]; then
        echo "  $name: FAIL (run $r)"
        tail -3 "$log0"
        rc=1
        return
    fi
    if ! grep -qF "$EXPECT" /tmp/v120-lp-$TAG-w2.out; then
        echo "  $name: FAIL (missing '$EXPECT')"
        rc=1
        return
    fi
    if ! grep -q "Allocation Strategy (by HiGHS)" "$log0"; then
        echo "  $name: no LP table in the master log (fallback or proportional path)"
        rc=1
        return
    fi

    echo "  $name: OK (LP: $(lp_block "$log0"))"
}

run_case "vk auto"        ""
NGL_DEF=$(lp_block "/tmp/v120-lp-$TAG-r0.log" | awk '{print $2}')

run_case "vk auto -gm 1"  "-gm 1"
NGL_GM1=$(lp_block "/tmp/v120-lp-$TAG-r0.log" | awk '{print $2}')

run_case "vk auto -ngl 4" "-ngl 4"
NGL_CAP=$(lp_block "/tmp/v120-lp-$TAG-r0.log" | awk '{print $2}')

WORKER_NGL=$(lp_block "/tmp/v120-lp-$TAG-r0.log" | awk '{print $4}')
if [ -n "$WORKER_NGL" ] && [ "$WORKER_NGL" -eq 0 ]; then
    echo "  worker GPU layers: OK (0, CPU-only rank)"
else
    echo "  worker GPU layers: FAIL ($WORKER_NGL)"
    rc=1
fi

if [ -n "$NGL_DEF" ] && [ -n "$NGL_GM1" ] && [ "$NGL_GM1" -le "$NGL_DEF" ]; then
    echo "  --gpu-mem shift: OK (default ngl $NGL_DEF, -gm 1 ngl $NGL_GM1)"
else
    echo "  --gpu-mem shift: FAIL (default ngl $NGL_DEF, -gm 1 ngl $NGL_GM1)"
    rc=1
fi

if [ -n "$NGL_CAP" ] && [ "$NGL_CAP" -le 4 ]; then
    echo "  -ngl cap: OK (-ngl 4 -> ngl $NGL_CAP)"
else
    echo "  -ngl cap: FAIL (-ngl 4 -> ngl $NGL_CAP)"
    rc=1
fi

[ $rc -eq 0 ] && echo "v120-lp-vk: OK" || echo "v120-lp-vk: FAIL"
exit $rc
