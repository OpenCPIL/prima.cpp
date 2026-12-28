#!/usr/bin/env bash
# research-v120: LP auto-scheduler with a Vulkan master (rank 0) and a CPU-only worker (rank 1),
# no -lw. The run must finish without a crash or a stall and print the scheduler path per case.
# The output must contain EXPECT; a mixed-backend stream is not byte-identical to world 1,
# so no cmp here.
# BIN0 must be a Vulkan build, BIN1 a CPU-only build (otherwise both ranks look like GPUs).
#
# GPU knob checks are reported as "not exercised" when the LP keeps every GPU layer at 0 for
# this model; they only count as OK when the scheduler actually offloaded something.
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
lp_block() { # log -> "w0 g0 w1 g1 ..."
    awk '
        /Allocation Strategy \(by HiGHS\)/ { found = 1; n = 0 }
        found && /N Layer Window/ { sub(/.*: */, ""); W[++n] = $0 }
        found && /N GPU Layers/   { sub(/.*: */, ""); G[n] = $0 }
        END { for (i = 1; i <= n; i++) printf "%s %s ", W[i], G[i] }' "$1"
}

scheduler_path() { # log -> LP | speed fallback | proportional | none
    if grep -q "fallback = speed negotiation" "$1"; then echo "speed fallback"
    elif grep -q "Allocation Strategy (by HiGHS)" "$1"; then echo "LP"
    elif grep -q "Allocation Strategy (proportional)" "$1"; then echo "proportional"
    else echo "none"; fi
}

run_case() { # name flags
    local name=$1 flags=$2
    local tag; tag=$(echo "$name" | tr -dc 'a-zA-Z0-9')
    local log0="/tmp/v120-lp-$TAG-$tag-r0.log" log1="/tmp/v120-lp-$TAG-$tag-r1.log"
    local out="/tmp/v120-lp-$TAG-$tag-w2.out"

    "$BIN1/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv -w 2 --rank 1 $flags \
        --data-port "$PORT" --signal-port $((PORT+250)) </dev/null >"$log1" 2>&1 &
    local worker=$!
    sleep 5

    timeout "$TIMEOUT" "$BIN0/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 $flags --data-port "$PORT" --signal-port $((PORT+250)) \
        -p "$PROMPT" >"$out" 2>"$log0"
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
        return 1
    fi
    if ! grep -qF "$EXPECT" "$out"; then
        echo "  $name: FAIL (missing '$EXPECT')"
        rc=1
        return 1
    fi

    local path; path=$(scheduler_path "$log0")
    echo "  $name: OK ($path, master+worker [w ngl]: $(lp_block "$log0"))"
    CASE_LOG=$log0
    return 0
}

run_case "vk auto" "" || true
LOG_AUTO=$CASE_LOG
run_case "vk auto -gm 1" "-gm 1" || true
LOG_GM1=$CASE_LOG
run_case "vk auto -ngl 4" "-ngl 4" || true
LOG_NGL4=$CASE_LOG

ngl0_of() { lp_block "$1" | awk '{print $2}'; }
worker_ngl_of() { lp_block "$1" | awk '{print $4}'; }

# the CPU worker may never carry GPU layers, whichever path ran
for L in "$LOG_AUTO" "$LOG_GM1" "$LOG_NGL4"; do
    [ -n "$L" ] || continue
    wn=$(worker_ngl_of "$L")
    if [ -n "$wn" ] && [ "$wn" -ne 0 ]; then
        echo "  worker GPU layers: FAIL ($wn in $L)"
        rc=1
    fi
done

default_ngl=$(ngl0_of "$LOG_AUTO")
gm1_ngl=$(ngl0_of "$LOG_GM1")
cap_ngl=$(ngl0_of "$LOG_NGL4")

if [ -z "$default_ngl" ] || [ "$default_ngl" -eq 0 ]; then
    echo "  --gpu-mem / -ngl: not exercised (the LP kept the master at 0 GPU layers for this model)"
else
    if [ -n "$gm1_ngl" ] && [ "$gm1_ngl" -le "$default_ngl" ]; then
        echo "  --gpu-mem shift: OK (default ngl $default_ngl, -gm 1 ngl $gm1_ngl)"
    else
        echo "  --gpu-mem shift: FAIL (default ngl $default_ngl, -gm 1 ngl $gm1_ngl)"
        rc=1
    fi
    if [ -n "$cap_ngl" ] && [ "$cap_ngl" -le 4 ]; then
        echo "  -ngl cap: OK (-ngl 4 -> ngl $cap_ngl)"
    else
        echo "  -ngl cap: FAIL (-ngl 4 -> ngl $cap_ngl)"
        rc=1
    fi
fi

[ $rc -eq 0 ] && echo "v120-lp-vk: OK" || echo "v120-lp-vk: FAIL"
exit $rc
