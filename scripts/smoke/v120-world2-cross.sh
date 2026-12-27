#!/usr/bin/env bash
# research-v120: world 2 across two machines: rank 1 on SRV1 (portable SSE2 build),
# master rank 0 here. requires: /root/prima/v120 deployed on the worker host, the same
# GGUF on both machines, direct L2 connectivity (no firewall rules for the ring ports).
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
LW=${LW:-12,12}
PORT=${PORT:-19635}
MASTER_IP=${MASTER_IP:-172.16.29.3}
SRV1=${SRV1:-root@172.16.29.5}
SRV1_DIR=${SRV1_DIR:-/root/prima/v120}
EXPECT=${EXPECT:-'The capital of France is Paris. It is the largest city in Europe and the second largest in the world'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}

ssh -n -o ConnectTimeout=5 "$SRV1" "cd $SRV1_DIR && bash -c \"exec env LD_LIBRARY_PATH=. timeout ${TIMEOUT:-240} \\
    ./llama-completion -m ../qwen2.5-0.5b-instruct-q4_k_m.gguf -c 512 -b 16 -t 2 --temp 0 -no-cnv \\
    -w 2 --rank 1 -lw '$LW' --data-port '$PORT' --signal-port $((PORT+100)) \\
    -mip $MASTER_IP -nip $MASTER_IP </dev/null >/tmp/v120-cross-r1.log 2>&1 &\" && echo launched" \
    || { echo "v120-world2-cross: worker launch failed on $SRV1"; exit 1; }
sleep 8

timeout ${TIMEOUT:-240} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 -lw "$LW" --data-port "$PORT" --signal-port $((PORT+100)) \
    -nip "${SRV1#*@}" -p "$PROMPT" > /tmp/v120-cross-r0.log 2>&1
rc=$?

sleep 2
ssh -o ConnectTimeout=5 "$SRV1" "pgrep -x llama-completio >/dev/null && { pkill -KILL -x llama-completio; echo 'worker still up after master exit'; exit 1; } || true" || true

[ "$rc" -eq 0 ] || { echo "v120-world2-cross: master exited $rc"; tail -3 /tmp/v120-cross-r0.log; exit 1; }
grep -qF "$EXPECT" /tmp/v120-cross-r0.log || { echo "v120-world2-cross: FAIL"; tail -3 /tmp/v120-cross-r0.log; exit 1; }
echo "v120-world2-cross: OK"
