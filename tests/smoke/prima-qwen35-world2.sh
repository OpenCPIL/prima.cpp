#!/usr/bin/env bash
# research-v120: qwen35 (hybrid GDN + mrope) world 2 regression tier.
#   multi-chunk prefill on a random-word prompt: this is the tier that catches mrope
#   section drift on ring embedding rows (see commit e71a2bb). greedy stream must
#   contain EXPECT. model/tokenizer/args must match the recorded expectation.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../Qwen3.5-0.8B-Q4_0.gguf}
LW=${LW:-12,12}
PORT=${PORT:-18475}
EXPECT=${EXPECT:-'внимание норма токен кэш кэш кэш'}
N=${N:-8}
LOAD_WAIT=${LOAD_WAIT:-6}
PROMPT_FILE=${PROMPT_FILE:-/tmp/mid-ru.txt}

if [ ! -f "$PROMPT_FILE" ]; then
    python3 -c '
import random
random.seed(7)
words = ["алгоритм","память","слой","граф","ранг","токен","вектор","матрица","поток","узел","кэш","батч","окно","вес","норма","внимание"]
print(" ".join(random.choice(words) for _ in range(160)))' > "$PROMPT_FILE"
fi
P=$(cat "$PROMPT_FILE")

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-q35-rank1.log 2>&1 &
worker=$!
sleep "$LOAD_WAIT"

set +e
timeout ${TIMEOUT:-240} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    -p "$P" > /tmp/v120-q35-rank0.log 2>&1
rc=$?
set -e

sleep 1
kill "$worker" 2>/dev/null || true
wait "$worker" 2>/dev/null || true

[ "$rc" -eq 0 ] || { echo "v120-qwen35-world2: master exited $rc"; exit 1; }
grep -qF "$EXPECT" /tmp/v120-q35-rank0.log || { echo "v120-qwen35-world2: FAIL"; tail -2 /tmp/v120-q35-rank0.log; exit 1; }
echo "v120-qwen35-world2: OK"
