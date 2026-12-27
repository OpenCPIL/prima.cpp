#!/usr/bin/env bash
# research-v120: cyclic piped-ring tier. sum(n_layer_window) = S must divide n_layer; the ring
# walks k = n_layer / S cycles per token (master prima.cpp's "piped-ring parallelism").
# world-2 / world-3 cyclic streams must be byte-identical to world-1.
# FULL=1 additionally runs the real models (Llama-3.2-1B, Qwen3.5-2B) - slow but recommended.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
DIR=${DIR:-..}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-18700}
FULL=${FULL:-0}
rc=0

check() { # name model nworld lw prompt
    local name=$1 model=$2 nw=$3 lw=$4 prompt=${5:-$PROMPT}
    local p=$PORT
    local r=1
    for ((rank = nw - 1; rank >= 1; --rank)); do
        timeout 300 "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 1 -no-cnv \
            -w "$nw" --rank "$rank" -lw "$lw" --data-port "$p" --signal-port $((p+100)) \
            </dev/null >/dev/null 2>&1 &
        r=$((r + 1))
    done
    sleep $((2 + r))
    timeout 500 "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
        -w "$nw" --rank 0 -lw "$lw" --data-port "$p" --signal-port $((p+100)) \
        -p "$prompt" >/tmp/v120-cyc-w2.out 2>/dev/null
    local r2=$?
    wait
    timeout 500 "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 8 -n "$N" --temp 0 -no-cnv \
        -p "$prompt" >/tmp/v120-cyc-w1.out 2>/dev/null
    local r1=$?
    if [ $r1 -ne 0 ] || [ $r2 -ne 0 ] || ! cmp -s /tmp/v120-cyc-w1.out /tmp/v120-cyc-w2.out; then
        echo "  $name ($lw): FAIL ($r1/$r2)"
        diff /tmp/v120-cyc-w1.out /tmp/v120-cyc-w2.out | head -3
        rc=1
    else
        echo "  $name ($lw): OK"
    fi
    PORT=$((PORT + 10))
}

check "f16-qwen2-24l k2"    "$DIR/f16-qwen2-24l.gguf" 2 6,6
check "f16-qwen2-24l k4"    "$DIR/f16-qwen2-24l.gguf" 2 3,3
check "f16-qwen2-24l k2u"   "$DIR/f16-qwen2-24l.gguf" 2 8,4
check "f16-qwen2-24l w3k2"  "$DIR/f16-qwen2-24l.gguf" 3 4,4,4
check "f16-llama-24l k2"    "$DIR/f16-llama-24l.gguf" 2 6,6
check "f16-llama-24l k4"    "$DIR/f16-llama-24l.gguf" 2 3,3
check "f16-llama-24l w3k4"  "$DIR/f16-llama-24l.gguf" 3 2,2,2

if [ "$FULL" = 1 ]; then
    FR="The capital of France is"
    check "Llama-3.2-1B k2"  "$DIR/Llama-3.2-1B-Instruct-Q4_K_M.gguf" 2 4,4 "$FR"
    check "Llama-3.2-1B k4"  "$DIR/Llama-3.2-1B-Instruct-Q4_K_M.gguf" 2 2,2 "$FR"
    check "Qwen3.5-2B k2"    "$DIR/Qwen3.5-2B-Q4_K_M.gguf"            2 6,6 "$FR"
fi

[ $rc -eq 0 ] && echo "v120-cycles: OK" || echo "v120-cycles: FAIL"
exit $rc
