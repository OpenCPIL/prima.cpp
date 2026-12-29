#!/usr/bin/env bash
# CLI flags tier: the distributed flags and their env names follow upstream prima.cpp. the help
# text must list the master names, and a two-rank run must work with the long flags and with the env
# variables alone. both runs must match world 1 byte for byte.
set -uo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../f16-llama-24l.gguf}
PORT=${PORT:-68700}
N=${N:-12}
PROMPT=${PROMPT:-'layer window test'}
TIMEOUT=${TIMEOUT:-300}
out=/tmp/v120-args
rc=0

help=$("$BIN/llama-completion" --help 2>&1)
check_help() { # text, the help column is padded, so spaces match loosely
    local pat=${1// /[ ,]*}
    if grep -qE -- "$pat" <<<"$help"; then return 0; fi
    echo "  help: FAIL (missing '$1')"
    rc=1
    return 1
}
for s in "--rank" "--next-node-ip" "--next-node" "--my-rank" "--world-size" "--layer-window" "--master-ip" \
         "--master-priority" "-gm, --gpu-mem" "-k, --n-cycles" "--keep-out-in-cuda" \
         "LLAMA_ARG_NEXT_NODE_IP" "LLAMA_ARG_UNLOAD" "LLAMA_ARG_N_WORLD" "LLAMA_ARG_N_LAYER_WINDOW"; do
    check_help "$s"
done
# -r stays the upstream --reverse-prompt option, the rank option has long names only
if [ "$(grep -cE -- '^ *-r,' <<<"$help")" -ne 1 ] || ! grep -qE -- '^ *-r, +--reverse-prompt' <<<"$help"; then
    echo "  help: FAIL (-r must be listed for --reverse-prompt only)"
    rc=1
fi
for old in "LLAMA_ARG_NEXT_IP" "LLAMA_ARG_PREFETCH"; do
    if grep -qF -- "$old" <<<"$help"; then
        echo "  help: FAIL (old env name $old still listed)"
        rc=1
    fi
done
[ $rc -eq 0 ] && echo "  help: OK (master flag and env names listed, old env names gone)"

"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv -p "$PROMPT" \
    >"$out-w1.out" 2>/dev/null
w1=$?

# two ranks with long flags only
p=$PORT
"$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv --world-size 2 --my-rank 1 \
    --layer-window 12,12 --master-ip 127.0.0.1 --next-node 127.0.0.1 \
    --data-port "$p" --signal-port $((p+250)) </dev/null >"$out-cli-w.log" 2>&1 &
cw=$!
sleep 4
timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    --world-size 2 --my-rank 0 --layer-window 12,12 --master-ip 127.0.0.1 --next-node 127.0.0.1 \
    --data-port "$p" --signal-port $((p+250)) -p "$PROMPT" >"$out-cli.out" 2>"$out-cli-m.log"
cm=$?
kill -KILL $cw 2>/dev/null
wait $cw 2>/dev/null

# two ranks with the env variables only
q=$((PORT + 100))
LLAMA_ARG_N_WORLD=2 LLAMA_ARG_RANK=1 LLAMA_ARG_N_LAYER_WINDOW=12,12 LLAMA_ARG_MASTER_IP=127.0.0.1 \
    LLAMA_ARG_NEXT_NODE_IP=127.0.0.1 LLAMA_ARG_DATA_PORT=$q LLAMA_ARG_SIGNAL_PORT=$((q+250)) \
    "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -no-cnv </dev/null >"$out-env-w.log" 2>&1 &
ew=$!
sleep 4
LLAMA_ARG_N_WORLD=2 LLAMA_ARG_RANK=0 LLAMA_ARG_N_LAYER_WINDOW=12,12 LLAMA_ARG_MASTER_IP=127.0.0.1 \
    LLAMA_ARG_NEXT_NODE_IP=127.0.0.1 LLAMA_ARG_DATA_PORT=$q LLAMA_ARG_SIGNAL_PORT=$((q+250)) \
    timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -p "$PROMPT" >"$out-env.out" 2>"$out-env-m.log"
em=$?
kill -KILL $ew 2>/dev/null
wait $ew 2>/dev/null

if [ $w1 -ne 0 ] || [ $cm -ne 0 ] || [ $em -ne 0 ]; then
    echo "  runs: FAIL (world1 $w1, long flags $cm, env $em)"
    rc=1
elif ! cmp -s "$out-w1.out" "$out-cli.out"; then
    echo "  long flags: FAIL (output differs from world 1)"
    rc=1
elif ! cmp -s "$out-w1.out" "$out-env.out"; then
    echo "  env variables: FAIL (output differs from world 1)"
    rc=1
else
    echo "  long flags and env variables: OK (bit-exact with world 1)"
fi

[ $rc -eq 0 ] && echo "v120-args: OK" || echo "v120-args: FAIL"
exit $rc
