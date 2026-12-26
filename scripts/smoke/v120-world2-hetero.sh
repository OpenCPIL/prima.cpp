#!/usr/bin/env bash
# research-v120: heterogeneous ring - GPU master (rank 0, -ngl) + CPU worker (rank 1).
#   proves the boundary hidden handoff crosses devices in the real app path.
#   the ring itself is device-agnostic; run with the Vulkan-built binaries on the
#   GPU side (build-vk/bin) and any build on the CPU side.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN0=${BIN0:-build-vk/bin}    # master: Vulkan build
BIN1=${BIN1:-build/bin}       # worker: CPU build
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-12,12}
NGL=${NGL:--ngl 12}
PORT=${PORT:-18385}
EXPECT=${EXPECT:-'The capital of France is Paris.'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
LOAD_WAIT=${LOAD_WAIT:-6}

"$BIN1/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-het-rank1.log 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-180} "$BIN0/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) $NGL \
    -p "$PROMPT" > /tmp/v120-het-rank0.log 2>&1
rc=$?
set -e

sleep 1
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-world2-hetero: master exited $rc (see /tmp/v120-het-rank0.log)"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-het-rank0.log || { echo "v120-world2-hetero: FAIL (see /tmp/v120-het-rank0.log)"; head -3 /tmp/v120-het-rank0.log; exit 1; }
echo "v120-world2-hetero: OK"
