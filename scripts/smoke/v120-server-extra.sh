#!/usr/bin/env bash
# research-v120: extended llama-server dist tier.
# sequential and repeated-prompt phases (prompt cache disabled for dist, so a repeat is a
# full re-decode through the ring) must be byte-identical to the single-process server.
# the 4-way parallel phase only checks semantic agreement: concurrent slot scheduling is
# not byte-deterministic even for a plain server (batch row composition changes), so a
# near-tie token flip there is llama.cpp behavior, not a distributed-mode bug.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-12,12}
PORT=${PORT:-19755}
NP=${NP:-4}
PROMPTS=("The capital of France is" "The largest ocean on Earth is" "Write one short sentence about snow:" "Water freezes at")

ask() { # port prompt -> content
    curl -s --max-time 60 "http://127.0.0.1:$1/completion" \
        -d "{\"prompt\":\"$2\",\"n_predict\":8,\"temperature\":0}" |
        python3 -c "import json,sys; print(json.load(sys.stdin).get('content','ERR'))"
}
ask_stream() { # port prompt -> concatenated SSE deltas
    curl -sN --max-time 60 "http://127.0.0.1:$1/completion" \
        -d "{\"prompt\":\"$2\",\"n_predict\":8,\"temperature\":0,\"stream\":true}" |
        python3 -c "
import sys, json
buf = ''
for ln in sys.stdin:
    if ln.startswith('data: '):
        try:
            d = json.loads(ln[6:])
            buf += d.get('content', '')
            if d.get('stop'):
                break
        except Exception:
            pass
print(buf)"
}
all_seq() { for P in "${PROMPTS[@]}"; do ask "$1" "$P"; done; }
all_par() { # fire all prompts concurrently
    local pids=()
    for i in "${!PROMPTS[@]}"; do
        ask "$1" "${PROMPTS[$i]}" > /tmp/v120-srvx-$1-$i.out &
        pids+=($!)
    done
    wait "${pids[@]}"
    for i in "${!PROMPTS[@]}"; do cat /tmp/v120-srvx-$1-$i.out; done
}

# --- world-1 reference server ---
"$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 8 -ngl 0 -np "$NP" --port 19856 \
    </dev/null >/tmp/v120-srvx-w1.log 2>&1 &
S1=$!
sleep 7
{ all_seq 19856; all_seq 19856; ask_stream 19856 "${PROMPTS[0]}"; } > /tmp/v120-srvx-w1.out
all_par 19856 > /tmp/v120-srvx-w1-par.out
kill -TERM $S1; wait $S1 2>/dev/null

# --- world-2 dist servers ---
"$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 2 -ngl 0 -np "$NP" --port 19857 \
    -w 2 --rank 1 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null >/tmp/v120-srvx-r1.log 2>&1 &
W=$!
sleep 6
"$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 6 -ngl 0 -np "$NP" --port 19858 \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    </dev/null >/tmp/v120-srvx-r0.log 2>&1 &
M=$!
sleep 8
{ all_seq 19858; all_seq 19858; ask_stream 19858 "${PROMPTS[0]}"; } > /tmp/v120-srvx-w2.out
all_par 19858 > /tmp/v120-srvx-w2-par.out
kill -TERM $M $W 2>/dev/null
for i in 1 2 3 4 5 6; do kill -0 $M 2>/dev/null || kill -0 $W 2>/dev/null || break; sleep 1; done
kill -KILL $M $W 2>/dev/null

# semantic keywords for the parallel phase (each prompt's continuation must contain its key)
for f in /tmp/v120-srvx-w1-par.out /tmp/v120-srvx-w2-par.out; do
    grep -q "Paris" $f  || { echo "v120-server-extra: $f missing Paris"; exit 1; }
    grep -q "Pacific" $f || { echo "v120-server-extra: $f missing Pacific"; exit 1; }
    grep -q "32" $f      || { echo "v120-server-extra: $f missing 32"; exit 1; }
done
grep -qiE "snow|white|winter|fall" /tmp/v120-srvx-w2-par.out || { echo "v120-server-extra: w2 parallel snow answer odd"; exit 1; }

if cmp -s /tmp/v120-srvx-w1.out /tmp/v120-srvx-w2.out; then
    echo "v120-server-extra: OK"
else
    echo "v120-server-extra: FAIL"; diff /tmp/v120-srvx-w1.out /tmp/v120-srvx-w2.out | head -8
    exit 1
fi
