#!/usr/bin/env bash
# research-v120: ring prefetch tier (upstream --prefetch/--force). outputs must stay byte-identical
# to world-1 with prefetching active, and the prefetch pass must actually run (log line).
# HDD=1 adds the Qwen3.5-4B cross-machine-disk case with a timing record.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
DIR=${DIR:-..}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-18401}
rc=0

check() { # name model lw flags
    local name=$1 model=$2 lw=$3 flags=$4
    local p=$PORT
    "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 2 -no-cnv -w 2 --rank 1 -lw "$lw" $flags \
        --data-port "$p" --signal-port $((p+100)) </dev/null >/dev/null 2>&1 &
    local worker=$!
    sleep 3
    timeout 400 "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 -lw "$lw" $flags --data-port "$p" --signal-port $((p+100)) \
        -p "$PROMPT" >/tmp/v120-pf-w2.out 2>/tmp/v120-pf-w2.log
    local r2=$?
    kill -TERM $worker 2>/dev/null; wait $worker 2>/dev/null
    timeout 400 "$BIN/llama-completion" -m "$model" -c 512 -b 16 -t 8 -n "$N" --temp 0 -no-cnv \
        -p "$PROMPT" >/tmp/v120-pf-w1.out 2>/dev/null
    local r1=$?
    if [ $r1 -ne 0 ] || [ $r2 -ne 0 ] || ! cmp -s /tmp/v120-pf-w1.out /tmp/v120-pf-w2.out; then
        echo "  $name: FAIL ($r1/$r2)"
        rc=1
    elif [ "$flags" != "" ] && ! grep -q "prefetch rank" /tmp/v120-pf-w2.log; then
        echo "  $name: ran but no prefetch log line"
        rc=1
    else
        echo "  $name: OK"
    fi
    PORT=$((PORT + 10))
}

check "qwen2-24l k2 prefetch"      "$DIR/f16-qwen2-24l.gguf" 6,6 "--prefetch"
check "qwen2-24l k4 force"         "$DIR/f16-qwen2-24l.gguf" 3,3 "--prefetch --force"
check "llama-24l k2 prefetch"      "$DIR/f16-llama-24l.gguf" 6,6 "--prefetch --force"
check "qwen2-24l k1 no-prefetch"   "$DIR/f16-qwen2-24l.gguf" 12,12 ""

if [ "${HDD:-0}" = 1 ]; then
    M=/mnt/SLAVE/GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf
    check "4B-HDD k2 prefetch"     "$M" 8,8 "--prefetch"
    check "4B-HDD k2 force"        "$M" 8,8 "--prefetch --force"
fi

[ $rc -eq 0 ] && echo "v120-prefetch: OK" || echo "v120-prefetch: FAIL"
exit $rc
