#!/usr/bin/env bash
# research-v120 F10 tier: rejection path. The draft is smaller and weaker than the target, so
# verification rejects drafted tokens and the rollback runs on every ring rank (seq_rm replicated
# over the ring). The distributed answer must equal world 1 with the same draft.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-/mnt/SLAVE/GGUF/Qwen3-4B-Instruct-2507-UD-Q4_K_XL.gguf}
DRAFT=${DRAFT:-../Qwen3-0.6B-Q4_K_M.gguf}
LW=${LW:-18,18}
PROMPT=${PROMPT:-'Once upon a time in a small village, there lived'}
N=${N:-16}
PORT=${PORT:-18900}
HTTP=${HTTP:-19450}
TIMEOUT=${TIMEOUT:-900}
out=/tmp/v120-spec-reject
rc=0
SPEC="-md $DRAFT --spec-draft-n-max 4 --spec-type draft-simple --spec-draft-threads 2"

ask() { # http port -> content, the full reply is kept in $out-resp-<port>.json
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]), "temperature": 0}))' "$PROMPT" "$N")
    curl -s --max-time "$TIMEOUT" "http://127.0.0.1:$1/completion" -d "$body" > "$out-resp-$1.json"
    python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('content','ERR'))" "$out-resp-$1.json" 2>/dev/null
}

timing() { # http port field -> value of a timings field (0 if missing)
    python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('timings',{}).get(sys.argv[2],0))" \
        "$out-resp-$1.json" "$2" 2>/dev/null || echo 0
}

ready() { # http port
    local i
    for i in $(seq 1 $((TIMEOUT / 3))); do
        curl -s --max-time 3 "http://127.0.0.1:$1/health" | grep -q '"ok"' && return 0
        sleep 3
    done
    return 1
}

run_single() { # http extra-flags -> RESULT
    local http=$1
    shift
    local log="$out-$http.log"
    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 4 -ngl 0 -np 1 --port "$http" "$@" \
        </dev/null >"$log" 2>&1 &
    local pid=$!
    if ! ready "$http"; then
        echo "  world1 + draft: FAIL (server did not become ready)"
        tail -2 "$log" | cut -c1-160
        kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null
        rc=1; RESULT=""
        return 1
    fi
    RESULT=$(ask "$http")
    kill -TERM $pid 2>/dev/null; sleep 2; kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null
    return 0
}

run_pair() { # http-master-port data-port-offset extra-flags -> RESULT
    local hm=$1 off=$2
    shift 2
    local p=$((PORT + off)) hw=$((hm + 50))
    local wlog="$out-w$off.log" mlog="$out-m$off.log"

    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 2 -ngl 0 -np 1 --port "$hw" \
        -w 2 --rank 1 -lw "$LW" --data-port "$p" --signal-port $((p + 100)) "$@" \
        </dev/null >"$wlog" 2>&1 &
    local worker=$!
    sleep 10
    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 4 -ngl 0 -np 1 --port "$hm" \
        -w 2 --rank 0 -lw "$LW" --data-port "$p" --signal-port $((p + 100)) "$@" \
        </dev/null >"$mlog" 2>&1 &
    local master=$!

    if ! ready "$hm"; then
        echo "  world2 + draft: FAIL (master did not become ready)"
        tail -2 "$mlog" | cut -c1-160
        kill -KILL $master $worker 2>/dev/null; wait $master $worker 2>/dev/null
        rc=1; RESULT=""
        return 1
    fi
    RESULT=$(ask "$hm")
    kill -TERM $master $worker 2>/dev/null; sleep 3; kill -KILL $master $worker 2>/dev/null
    wait $master $worker 2>/dev/null
    return 0
}

echo "  model: $(basename "$MODEL"), draft: $(basename "$DRAFT"), lw: $LW"

run_single $((HTTP + 1)) $SPEC || true
REF=$RESULT
if [ -z "$REF" ] || [ "$REF" = "ERR" ]; then
    echo "v120-speculative-reject: FAIL (no reference answer)"
    exit 1
fi
echo "  reference (world1 + draft): $REF"
d=$(timing $((HTTP + 1)) draft_n); a=$(timing $((HTTP + 1)) draft_n_accepted)
echo "  world1 + draft: drafted $d, accepted $a"
if [ "$d" -gt "$a" ] 2>/dev/null; then
    echo "  world1 + draft: rejections happened: OK"
else
    echo "  world1 + draft: FAIL (no rejected drafted tokens, the rollback path is not exercised)"
    rc=1
fi

run_pair $((HTTP + 2)) 10 $SPEC || true
if [ "$RESULT" = "$REF" ]; then
    echo "  world2 + draft == reference: OK"
else
    echo "  world2 + draft == reference: FAIL (answer '$RESULT')"
    rc=1
fi
d=$(timing $((HTTP + 2)) draft_n); a=$(timing $((HTTP + 2)) draft_n_accepted)
echo "  world2 + draft: drafted $d, accepted $a"
if [ "$d" -gt "$a" ] 2>/dev/null; then
    echo "  world2 + draft: rejections happened over the ring: OK"
else
    echo "  world2 + draft: FAIL (no rejected drafted tokens over the ring)"
    rc=1
fi
if grep -a -q "loading draft model" "$out-w10.log"; then
    echo "  world2 + draft: FAIL (worker loaded the draft model)"
    rc=1
else
    echo "  world2 + draft: worker has no draft model: OK"
fi

[ $rc -eq 0 ] && echo "v120-speculative-reject: OK" || echo "v120-speculative-reject: FAIL"
exit $rc
