#!/usr/bin/env bash
# research-v120 F10 tier: speculative decoding with the draft model on the master only.
# the reference is world 1 with the same draft: speculative verification runs its batches in a
# different shape than a token-by-token decode, so its greedy answer is not guaranteed to match the
# target-only run (the numeric noise floor). the distributed runs must match the reference, the worker
# must never load the draft model, and the draft must actually propose tokens (draft_n > 0).
# hybrid targets (qwen35) are not in this tier: their rollback is a checkpoint restore that is not
# replicated over the ring yet.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../Qwen3-0.6B-Q4_K_M.gguf}
DRAFT=${DRAFT:-../Qwen3-0.6B-Q4_K_M.gguf}
LW=${LW:-14,14}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-8}
PORT=${PORT:-18800}
HTTP=${HTTP:-19300}
TIMEOUT=${TIMEOUT:-400}
out=/tmp/v120-spec
rc=0
SPEC="-md $DRAFT --spec-draft-n-max 4 --spec-type draft-simple"

ask() { # http port -> content, the full reply is kept for drafted()
    local body
    body=$(python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]), "temperature": 0}))' "$PROMPT" "$N")
    curl -s --max-time "$TIMEOUT" "http://127.0.0.1:$1/completion" -d "$body" > "$out-resp-$1.json"
    python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('content','ERR'))" "$out-resp-$1.json" 2>/dev/null
}

drafted() { # http port -> number of drafted tokens in the reply (0 = speculation did not run)
    python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('timings',{}).get('draft_n',0))" \
        "$out-resp-$1.json" 2>/dev/null || echo 0
}

ready() { # http port
    local i
    for i in $(seq 1 $((TIMEOUT / 3))); do
        curl -s --max-time 3 "http://127.0.0.1:$1/health" | grep -q '"ok"' && return 0
        sleep 3
    done
    return 1
}

# single-process run: RESULT gets the content
run_single() { # name http extra-flags
    local name=$1 http=$2
    shift 2
    local log="$out-$http.log"
    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 6 -ngl 0 -np 1 --port "$http" "$@" \
        </dev/null >"$log" 2>&1 &
    local pid=$!
    if ! ready "$http"; then
        echo "  $name: FAIL (server did not become ready)"
        tail -2 "$log" | cut -c1-160
        kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null
        rc=1; RESULT=""
        return 1
    fi
    RESULT=$(ask "$http" "$http")
    kill -TERM $pid 2>/dev/null; sleep 2; kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null
    return 0
}

# distributed run: the worker starts first, then the master; both get the same flags
run_pair() { # name lw port_offset extra-flags
    local name=$1 lw=$2 off=$3
    shift 3
    local p=$((PORT + off)) hm=$((HTTP + off)) hw=$((HTTP + off + 50))
    local wlog="$out-w$off.log" mlog="$out-m$off.log"

    local extra_lw=()
    [ -n "$lw" ] && extra_lw=(-lw "$lw")
    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 2 -ngl 0 -np 1 --port "$hw" \
        -w 2 --rank 1 "${extra_lw[@]}" --data-port "$p" --signal-port $((p + 100)) "$@" \
        </dev/null >"$wlog" 2>&1 &
    local worker=$!
    sleep 6
    timeout "$TIMEOUT" "$BIN/llama-server" -m "$MODEL" -c 512 -b 16 -t 4 -ngl 0 -np 1 --port "$hm" \
        -w 2 --rank 0 "${extra_lw[@]}" --data-port "$p" --signal-port $((p + 100)) "$@" \
        </dev/null >"$mlog" 2>&1 &
    local master=$!

    if ! ready "$hm"; then
        echo "  $name: FAIL (master did not become ready)"
        tail -2 "$mlog" | cut -c1-160
        kill -KILL $master $worker 2>/dev/null; wait $master $worker 2>/dev/null
        rc=1; RESULT=""
        return 1
    fi
    RESULT=$(ask "$hm" "$hm")
    kill -TERM $master $worker 2>/dev/null; sleep 3; kill -KILL $master $worker 2>/dev/null
    wait $master $worker 2>/dev/null
    return 0
}

draft_loads() { # log -> number of draft loads
    grep -a -c "loading draft model" "$1" 2>/dev/null || true
}

check() { # name answer reference
    if [ "$2" = "$3" ]; then
        echo "  $1: OK"
    else
        echo "  $1: FAIL (answer '$2' differs from '$3')"
        rc=1
    fi
}

need_drafted() { # name http: the draft model must have proposed tokens
    local n
    n=$(drafted "$2")
    if [ "$n" -gt 0 ] 2>/dev/null; then
        echo "  $1: speculation ran ($n drafted tokens)"
    else
        echo "  $1: FAIL (no drafted tokens: speculation did not run)"
        rc=1
    fi
}

# 1. world 1 with the draft: the reference for every speculative run
run_single "world1 + draft" $((HTTP + 2)) $SPEC || true
REF=$RESULT
if [ -z "$REF" ] || [ "$REF" = "ERR" ]; then
    echo "v120-speculative: FAIL (no reference answer)"
    exit 1
fi
echo "  reference (world1 + draft): $REF"
need_drafted "world1 + draft" $((HTTP + 2))
[ "$(draft_loads "$out-$((HTTP + 2)).log")" -eq 1 ] || { echo "  world1 + draft: FAIL (draft not loaded once)"; rc=1; }

# 2. world 1 target-only: information only, speculation may differ by the numeric noise floor
run_single "world1 target-only" $((HTTP + 1)) || true
echo "  info: world1 target-only: $RESULT"
TGT=$RESULT

# 3. world 2 without the draft model: the ring must reproduce the target-only answer
run_pair "world2 target-only" "$LW" 10 || true
check "world2 target-only == world1 target-only" "$RESULT" "$TGT"

# 4. world 2 with the draft model on the master
run_pair "world2 + draft" "$LW" 20 $SPEC || true
check "world2 + draft" "$RESULT" "$REF"
need_drafted "world2 + draft" $((HTTP + 20))
if [ "$(draft_loads "$out-w20.log")" -ne 0 ]; then
    echo "  world2 + draft: FAIL (worker loaded the draft model)"
    rc=1
else
    echo "  world2 + draft: worker has no draft model: OK"
fi
[ "$(draft_loads "$out-m20.log")" -eq 1 ] || { echo "  world2 + draft: FAIL (master did not load the draft once)"; rc=1; }

# 5. world 2 with the draft model and -k 2 (cycle size 7 of 14 layers)
run_pair "world2 + draft -k 2" "7,7" 30 $SPEC -k 2 || true
check "world2 + draft -k 2" "$RESULT" "$REF"
need_drafted "world2 + draft -k 2" $((HTTP + 30))

# 6. world 2 with the draft model and prefetch
run_pair "world2 + draft --prefetch" "$LW" 40 $SPEC --prefetch || true
check "world2 + draft --prefetch" "$RESULT" "$REF"
need_drafted "world2 + draft --prefetch" $((HTTP + 40))

# 7. world 2 with the draft model, auto schedule (no -lw; the architecture uses the speed fallback)
run_pair "world2 + draft auto" "" 50 $SPEC || true
check "world2 + draft auto" "$RESULT" "$REF"
need_drafted "world2 + draft auto" $((HTTP + 50))

[ $rc -eq 0 ] && echo "v120-speculative: OK" || echo "v120-speculative: FAIL"
exit $rc
