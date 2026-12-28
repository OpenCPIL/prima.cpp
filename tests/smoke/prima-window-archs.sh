#!/usr/bin/env bash
# research-v120: layer-window coverage tier.
# synthetic f16 fixtures (2-layer) for qwen/qwen2/qwen2moe/qwen3/qwen3moe split -lw 1,1,
# plus a real Qwen3-0.6B split 14,14. world-1 and world-2 greedy streams must be identical.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
DIR=${DIR:-..}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
PORT=${PORT:-18495}
rc=0

check() { # name model lw
    local name=$1 model=$2 lw=$3
    local p=$PORT
    "$BIN/llama-completion" -m "$model" -c 256 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 1 -lw "$lw" --data-port "$p" --signal-port $((p+100)) \
        </dev/null > /tmp/v120-arch-w.log 2>&1 &
    local worker=$!
    sleep 3
    timeout 120 "$BIN/llama-completion" -m "$model" -c 256 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
        -w 2 --rank 0 -lw "$lw" --data-port "$p" --signal-port $((p+100)) \
        -p "$PROMPT" > /tmp/v120-arch-w2.out 2>/dev/null
    local r2=$?
    kill -TERM $worker 2>/dev/null; wait $worker 2>/dev/null
    timeout 120 "$BIN/llama-completion" -m "$model" -c 256 -b 16 -t 8 -n "$N" --temp 0 -no-cnv \
        -p "$PROMPT" > /tmp/v120-arch-w1.out 2>/dev/null
    local r1=$?
    if [ $r1 -ne 0 ] || [ $r2 -ne 0 ] || ! cmp -s /tmp/v120-arch-w1.out /tmp/v120-arch-w2.out; then
        echo "  $name: FAIL ($r1/$r2)"
        diff /tmp/v120-arch-w1.out /tmp/v120-arch-w2.out | head -3
        rc=1
    else
        echo "  $name: OK"
    fi
    PORT=$((PORT+10))
}

for m in qwen qwen2 qwen2moe qwen3 qwen3moe; do
    [ -f "$DIR/f16-$m.gguf" ] && check "f16-$m (1,1)" "$DIR/f16-$m.gguf" "1,1"
done
[ -f "$DIR/Qwen3-0.6B-Q4_K_M.gguf" ] && check "Qwen3-0.6B (14,14)" "$DIR/Qwen3-0.6B-Q4_K_M.gguf" "14,14"

[ $rc -eq 0 ] && echo "v120-window-archs: OK" || echo "v120-window-archs: FAIL"
exit $rc
