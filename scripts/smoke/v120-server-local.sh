#!/usr/bin/env bash
# research-v120: llama-server distributed tier (master rank 0 + worker rank 1 over the ring).
#   -np 2 on both ranks; two different prompts must come back identical to the recorded
#   expectations; both processes must exit on SIGTERM within a few seconds.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-12,12}
PORT=${PORT:-18485}
HTTP_M=${HTTP_M:-19104}
HTTP_W=${HTTP_W:-19105}
NP=${NP:-2}

ask() { # port prompt -> content
    curl -s --max-time 30 "http://127.0.0.1:$1/completion" \
        -d "{\"prompt\":\"$2\",\"n_predict\":8,\"temperature\":0}" |
        python3 -c "import json,sys; print(json.load(sys.stdin).get('content','ERR'))"
}

"$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 2 -ngl 0 -np "$NP" --port "$HTTP_W" \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-srv-rank1.log 2>&1 &
worker=$!
sleep 6

"$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 6 -ngl 0 -np "$NP" --port "$HTTP_M" \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null > /tmp/v120-srv-rank0.log 2>&1 &
master=$!
sleep 8

rc=0
A="$(ask "$HTTP_M" 'The capital of France is')"
B="$(ask "$HTTP_M" 'The largest ocean on Earth is')"
echo "A: $A"
echo "B: $B"
[[ "$A" == *' Paris. It is the largest city in'* ]] || rc=1
[[ "$B" == *' the Pacific Ocean. It is the second'* ]] || rc=1

kill -TERM $master $worker 2>/dev/null || true
for i in 1 2 3 4 5 6; do
    kill -0 $master 2>/dev/null || kill -0 $worker 2>/dev/null || break
    sleep 1
done
if kill -0 $master 2>/dev/null || kill -0 $worker 2>/dev/null; then
    echo "v120-server-local: shutdown hung"
    kill -9 $master $worker 2>/dev/null || true
    rc=1
fi

[ $rc -eq 0 ] && echo "v120-server-local: OK" || { echo "v120-server-local: FAIL"; tail -3 /tmp/v120-srv-rank0.log; exit 1; }
