#!/usr/bin/env bash
# research-v120 F6 cross-machine tier: three ranks, the worker on srv1 sits in the MIDDLE of the ring
# (master host -> srv1 -> local rank 2 -> master). srv1 is the weak device, so the auto-scheduler is
# expected to remove it: it has to relay the ring as a forwarder while the master and rank 2 compute.
# the output must contain EXPECT; the roles are printed from the logs.
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${BIN:-build/bin}
MODEL=${MODEL:-../qwen2.5-0.5b-instruct-q4_k_m.gguf}
PORT=${PORT:-19775}
MASTER_IP=${MASTER_IP:-172.16.29.3}
SRV1=${SRV1:-root@172.16.29.5}
SRV1_DIR=${SRV1_DIR:-/root/prima/v120}
EXPECT=${EXPECT:-'The capital of France is Paris'}
PROMPT=${PROMPT:-'The capital of France is'}
N=${N:-16}
TIMEOUT=${TIMEOUT:-900}
out=/tmp/v120-topocross

# the ranks that are not the master run first: they must bind their ports before the master connects
ssh -n -o ConnectTimeout=5 "$SRV1" "cd $SRV1_DIR && bash -c \"exec env LD_LIBRARY_PATH=. timeout $TIMEOUT \\
    ./llama-completion -m ../qwen2.5-0.5b-instruct-q4_k_m.gguf -c 512 -b 16 -t 2 --temp 0 -no-cnv \\
    -w 3 --rank 1 --data-port '$PORT' --signal-port $((PORT+100)) \\
    -mip $MASTER_IP -nip $MASTER_IP </dev/null >/tmp/v120-topocross-r1.log 2>&1 &\" && echo launched" \
    || { echo "v120-topo-cross: worker 1 launch failed on $SRV1"; exit 1; }
sleep 5

timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 2 -n 1 --temp 0 -no-cnv \
    -w 3 --rank 2 --data-port "$PORT" --signal-port $((PORT+100)) \
    -mip "$MASTER_IP" -nip "$MASTER_IP" -p "$PROMPT" >"$out-r2.log" 2>&1 &
r2=$!
sleep 5

timeout "$TIMEOUT" "$BIN/llama-completion" -m "$MODEL" -c 512 -b 16 -t 6 -n "$N" --temp 0 -no-cnv \
    -w 3 --rank 0 --data-port "$PORT" --signal-port $((PORT+100)) \
    -nip "${SRV1#*@}" -p "$PROMPT" >"$out-r0.log" 2>&1
rc=$?

sleep 2
kill -KILL $r2 2>/dev/null || true
wait $r2 2>/dev/null || true
ssh -n -o ConnectTimeout=5 "$SRV1" "pkill -KILL -x llama-completio 2>/dev/null; true" || true

roles=$(grep -a -h -o 'rank [0-9] is removed from the compute ring ([a-z]*)' "$out-r0.log" "$out-r2.log" 2>/dev/null | sort -u | tr '\n' ';' || true)
ssh -n -o ConnectTimeout=5 "$SRV1" "grep -a -o 'has no layers, [a-z ]*' /tmp/v120-topocross-r1.log 2>/dev/null | head -1" 2>/dev/null | sed 's/^/    srv1 rank 1: /' || true
echo "  roles: ${roles:-none removed}"

[ "$rc" -eq 0 ] || { echo "v120-topo-cross: master exited $rc"; tail -3 "$out-r0.log"; exit 1; }
grep -qF "$EXPECT" "$out-r0.log" || { echo "v120-topo-cross: FAIL"; tail -3 "$out-r0.log"; exit 1; }
echo "v120-topo-cross: OK"
