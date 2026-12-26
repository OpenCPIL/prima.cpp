#!/usr/bin/env bash
# research-v120: gemma4-E2B (shared KV + token-derived PLE) over the world-2 ring.
#   boundary rule: the suffix (master) must contain the KV sources, so for E2B
#   (n_layer 35, n_layer_kv_from_start 15) use -lw "22,13" (rank1 = [0,13)).
#   greedy output must equal the world-1 baseline. note: world-1 keeps the upstream
#   prune_shared pass enabled while windowed ranks run unpruned - on E2B the logits
#   differ by maxabs ~0.25 but the greedy stream is identical (see docs/migration-v120.md).
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-/mnt/SLAVE/GGUF/gemma-4/gemma-4-E2B-it-UD-Q4_K_XL.gguf}
LW=${LW:-22,13}
PORT=${PORT:-18375}
EXPECT=${EXPECT:-'The capital of France is Paris.'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
LOAD_WAIT=${LOAD_WAIT:-45}   # HDD: both ranks mmap the same file

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-g4-rank1.log 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-300} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    -p "$PROMPT" > /tmp/v120-g4-rank0.log 2>&1
rc=$?
set -e

sleep 1
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-gemma4-world2: master exited $rc (see /tmp/v120-g4-rank0.log)"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-g4-rank0.log || { echo "v120-gemma4-world2: FAIL (see /tmp/v120-g4-rank0.log)"; head -3 /tmp/v120-g4-rank0.log; exit 1; }
echo "v120-gemma4-world2: OK"
