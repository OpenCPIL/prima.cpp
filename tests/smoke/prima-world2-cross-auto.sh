#!/usr/bin/env bash
# research-v120: world 2 across two machines using the auto-scheduler (no -lw):
# each rank profiles decode on a temporary full context, the master splits layers
# by measured speed and broadcasts the table over the ring. the worker runs a
# different (SSE2-only) build than the master, so this tier checks semantic
# agreement (EXPECT substring); full-stream byte equality across the ring is
# covered by the local tiers where both ranks share one build.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
PORT=${PORT:-19675}
MASTER_IP=${MASTER_IP:-172.16.29.3}
SRV1=${SRV1:-root@172.16.29.5}
SRV1_DIR=${SRV1_DIR:-/root/prima/v120}
EXPECT=${EXPECT:-'The capital of France is Paris'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}

# worker first: it must bind the negotiation/ring ports before the master connects
ssh -n -o ConnectTimeout=5 "$SRV1" "cd $SRV1_DIR && bash -c \"exec env LD_LIBRARY_PATH=. timeout ${TIMEOUT:-300} \\
    ./llama-completion -m ../qwen2.5-0.5b-instruct-q4_k_m.gguf -c 512 -b 16 -t 2 --temp 0 -no-cnv \\
    -w 2 --rank 1 --data-port '$PORT' --signal-port $((PORT+100)) \\
    -mip $MASTER_IP -nip $MASTER_IP </dev/null >/tmp/v120-crossauto-r1.log 2>&1 &\" && echo launched" \
    || { echo "v120-world2-cross-auto: worker launch failed on $SRV1"; exit 1; }

timeout ${TIMEOUT:-300} "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 2 --rank 0 --data-port "$PORT" --signal-port $((PORT+100)) \
    -nip "${SRV1#*@}" -p "$PROMPT" > /tmp/v120-crossauto-r0.log 2>&1
rc=$?

sleep 2
ssh -n -o ConnectTimeout=5 "$SRV1" "pkill -KILL -x llama-completio 2>/dev/null; true" || true

[ "$rc" -eq 0 ] || { echo "v120-world2-cross-auto: master exited $rc"; tail -3 /tmp/v120-crossauto-r0.log; exit 1; }
grep -qF "$EXPECT" /tmp/v120-crossauto-r0.log || { echo "v120-world2-cross-auto: FAIL"; tail -3 /tmp/v120-crossauto-r0.log; exit 1; }
echo "v120-world2-cross-auto: OK"
