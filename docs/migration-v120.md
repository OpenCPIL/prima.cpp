# Migration to llama.cpp v1.2.0 (branch `research-v120`)

Phase 0 inventory. Base: llama.cpp tag `v1.2.0` (commit `7b923e60a`, fetched
shallow as `llamacpp-v1.2.0`). The old line stays frozen: tag
`legacy-ac1bf78` = former `research` HEAD (`ac1bf78`), untouched.

## What the distributed layer was in the old fork

- `src/llama-dist.h` - layer-window rank mapping: `this_layer_is_mine()`,
  `map_layer_to_local_id()`, `map_layer_to_subgf_id()` over a
  `uint32_t n_layer_window[32]` ring (rank order `[1..n-1, 0]`).
- `src/llama-dist-wire.h` + `src/llama-dist.cpp` (~930 lines) - ZeroMQ wire
  between ranks: batch metadata (`sync_meta` also carries KV ops:
  clear / seq_rm / seq_add / seq_cp), then activations (`sub_gf_out`).
- Socket lifecycle inside `src/llama.cpp` / `llama-context.h`
  (`send/recv/master/signal_socket`, `n_world > 1` only).
- Graph side: single context, trunk split into subgraphs per rank
  (`map_layer_to_subgf_id`), boundary activations as graph outputs.
- Public API: `llama_bcast_layer_setup()`, `llama_recv_layer_setup()`,
  `llama_context_n_layer_window()`.
- CLI UX: `llama-cli/server` args `--world N --rank R --master H --next H
  -lw "16,8"` + auto scheduler when `-lw` is omitted (world2-local/world3
  smoke scripts).
- Vulkan: dev/vram split changes tied to the subgraph mechanism.
- Tests: `test-layer-window.cpp`, `test-state-hybrid.cpp` (554 lines,
  hybrid recurrent-state save/load incl. multi-seq), smoke tier
  `scripts/smoke/world{1,2,3}-*`.

## What v1.2.0 already provides (fork work that retires)

- `qwen35` / `qwen35moe`: full upstream support (arch, hparams, GDN ops,
  hybrid memory, MTP contexts). Fork loader/ops work is superseded.
- `gemma4` / `gemma3` / `gemma3n`: present (incl. shared-KV `kv_source`,
  PLE, `n_layer_nextn`/MTP tolerance - the fork's `4065570` is upstream).
- decode graph reuse: upstream `llm_graph_input_i::can_reuse()` + graph
  reuse cache - the fork `graph-reuse*` branches are superseded.
- `embeddings_layer_inp` (`llama_get_embeddings_layer_inp()`) - per-layer
  hidden export, exactly the boundary-hook the window needs.
- memory layer filters: `llama_kv_cache` / `llama_memory_hybrid*` take
  `filter/reuse/share` callbacks - window memory clipping needs no new
  subsystem.

## The new mechanism (proven in the PoC)

Upstream worktree `../llama-poc`, branch `poc/window` @ `ff364616a`
(base `7b923e60a`), full results in `poc/README.md`. Checks P0-P1, A-E2:

- `llama_context_params.window_lo/window_hi` -> `llama_cparams`, validated
  in the context ctor before `create_memory()`; KV/RS memories allocate
  only the owned layers via the filter wrappers in
  `llama_model::create_memory()`.
- model graph builders loop `win_lo..win_hi`, export boundary hidden via
  `res->t_layer_inp` + `embeddings_layer_inp`, suffix re-injects it through
  `batch.embd`; gemma4 uses dual batches (token ids + embd on every row)
  so the token-derived PLE keeps working; `prune_shared` is off while a
  window is active.
- bit-exact vs world-1 on qwen2 / qwen35 / gemma3 / gemma4, CPU, CPU
  flash-attn, Vulkan (`-ngl 99`), and two-process TCP; heterogeneous
  CPU-prefix + GPU-suffix adds no error beyond the device gap.
- gemma4 boundary rule: `k <= n_layer_kv_from_start - 2` (E2B <= 13,
  E4B <= 22), enforced today by the kv-cache reuse assert - port must
  turn it into an explicit window validation error.
- upstream quirk diagnosed (not a logic bug, no issue filed): the
  `prune_shared` path deviates from the unpruned one by maxabs 0.2466 in
  E2B logits (greedy equal). row-level dumps show everything up to and
  including kqv_out-15 is bit-identical; the first difference appears at
  l_out-15 at the 1-ulp level (3.8e-6) - pruning feeds the shared layers
  with n_rows=1 instead of n_tokens, and the repacked q4_K/q5_K mul_mat
  kernels sum in a different order for different column counts. the
  1-ulp seed then amplifies ~2x per shared layer into ~0.25 in logits.
  batch-shape numerical invariance is not promised anywhere in
  llama.cpp, so this is WAI, not a bug; windowed ranks compute the
  unpruned path and match it bit-for-bit
- upstream issue filed for the mrope embd-row position expansion
  asymmetry: https://github.com/ggml-org/llama.cpp/issues/36020
  (stock-API repro: maxabs 1.71 and greedy flip on Qwen3.5-0.8B when
  text embeddings carry only the scalar position; our fill_msg expands
  sections locally and can be dropped if upstream lands a fix)

## Port decisions (agreed)

- fork CLI UX (`--world/--rank/--master/--next/-lw`) is kept; `-lw` sizes
  map to per-rank `[window_lo, window_hi)`.
- transport: ZeroMQ ring as before (libzmq stays an optional dep
  `LLAMA_ZMQ_LDFLAGS`); payloads become boundary-hidden chunks + sampled
  tokens + the existing KV-op control set (from `sync_meta`).
- no `llama_set_layer_window()`; window is fixed at context init via
  params only.
- carried from old fork: qwen35 MTP tolerance behavior (re-verify against
  upstream), AGENTS.md resource limits (12 CPU cap, no llama-perplexity
  in Build, commit per step, no heavy background).
- not carried: subgraph splitting, bcast/recv_layer_setup API, old
  Vulkan dist code, graph-reuse branches, fork model enablement.

## Phases

1. [done] core window mechanism (params, memory filters, graph guards,
   `build_inp_embd` out-param) + builders qwen2/qwen35/gemma3/gemma4
   (commits a4464f6..c7a861f; explicit shared-KV boundary abort with the
   `k <= n_layer_kv_from_start - 2` rule replaces the raw reuse assert)
2. [done] `llama-dist` v2: ZMQ ring over windowed contexts inside
   `llama_process` (KV ops replayed per rank, hello param check, signal-ring
   stop, warmup/probes forced local, `--fit` disabled for dist), CLI args,
   llama-completion worker mode, stable smoke tier
   (05d3436, 6c76603, 8171280, 0ac3445)
3. [done] validation (all via llama-completion, greedy, byte-identical to
   world-1 unless noted):
   - CPU: qwen2.5-0.5b world2 (12,12) + world3 (8,8,8) 16 tokens;
     Qwen3.5-0.8B world2 242-token multi-chunk prefill (regression tier
     for the mrope fix below); gemma-3-270m world2 (9,9);
     gemma4-E2B world2 (22,13)
   - CPU flash-attn: world2 == world1 (maxabs 0.0 at library level too)
   - Vulkan (RX 550): world2 == world1 with -ngl 99; flash-attn on ==
     flash-attn on; gemma3 SWA world2 == world1
   - heterogeneous: CPU worker rank + Vulkan master rank, same ring -
     full 16-token stream equal
   - found and fixed: mrope section expansion ([p, p, p, 0]) is applied by
     llama_batch_allocr only to token rows; ring stages receive embedding
     rows, so qwen35 windows got [p, 0, 0, 0] and diverged from world-1 in
     the very first chunk (commit 1083056)
   - retained upstream quirk from the PoC: upstream's own `prune_shared`
     pass deviates from the unpruned pass (E2B logits maxabs 0.2466,
     greedy equal); windowed ranks compute the exact unpruned path
   - the old llama.cpp-upstream stale worktree file
     ggml/src/ggml-vulkan-shaders.hpp (untracked leftover of the legacy
     branch) blocked the new Vulkan build; moved aside to /tmp
   - known gaps (follow-ups, not regressions): cyclic/repeating windows
     from the legacy branch not supported; cross-machine dist not yet
     re-validated on v120 (see step 6 below)
4. [done] llama-server worker rank + multi-seq ring (774b140):
   - decode_dist carries arbitrary per-row sequence sets (flattened
     n_seq_id/seq_id), llama-server -np 2 world2 answers both slots
     through the ring identically to single-process (scripts/smoke/
     v120-server-local.sh)
   - llama_dist_stop + ZMQ_LINGER=0: SIGINT/SIGTERM and llama_free no
     longer hang the worker serve loop (1s shutdown)
5. [done] auto-scheduler over windows (this commit): when n_world > 1 and
   -lw is omitted, each rank benchmarks decode tps on a temporary
   non-window context (llama_profile_decode_tps), reports over a
   one-shot ring (data_port+64/128), the master splits n_layer
   proportional to speed (largest remainder, master absorbs rounding)
   and broadcasts the table. shared-KV models (gemma4) force the whole
   shared region into the master tail (prefix split capped at
   n_layer_kv_from_start - 2). validated: world2/world3 qwen2 and
   world2 gemma4-E2B auto == manual -lw outputs
   - differences vs the legacy scheduler (accepted): proportional
     heuristic instead of the HiGHS LP over per-quant-type FLOPS tables;
     per-rank n_gpu_layers stays a CLI arg (-ngl), not negotiated; no
     dynamic topology rebuild / forwarder ranks / zero-layer ranks
6. [done] cross-machine validation on srv1:
   - portable baseline build for the Celeron N3000 worker (GGML_NATIVE=OFF
     plus every GGML_* SIMD option off - NATIVE=OFF alone still emits
     AVX2/BMI2 code; SSE2-only llama-completion + libs deployed to
     /root/prima/v120 on 172.16.29.5)
   - world2 cross (rank 1 on srv1, master here, qwen2.5-0.5b, -lw 12,12):
     full 16-token stream identical to local world1; worker exits
     gracefully on the signal ring when the master finishes
   - world3 cross (rank 1 here, rank 2 on srv1, -lw 8,8,8): identical
   - smoke tier scripts/smoke/v120-world2-cross.sh (ssh launch must use
     a nested bash -c daemon so the connection closes; plain
     setsid nohup keeps the ssh session open until the worker exits)
7. [done] window coverage expansion + arch guard:
   - llm_arch_supports_layer_window; contexts asking for an active window
     on an unsupported arch abort with a clear message instead of
     touching unallocated KV
   - windowed builders added for qwen, qwen2moe, qwen3, qwen3moe
     (qwen3 splits build_backbone: the prefix returns nullptr and the
     graph ctor skips lm_head); bit-exact window vs world-1 on all
     f16 fixtures and real Qwen3-0.6B k=14; tier
     scripts/smoke/v120-window-archs.sh
   - window-supported archs now: qwen, qwen2, qwen2moe, qwen3, qwen3moe,
     qwen35, gemma3, gemma4
   - rwkv6qwen2 stays unsupported: it is recurrent-state (rs) based and
     the window memory filters do not cover llama_memory_recurrent yet
     (guard aborts cleanly); same for the rest of the ~190 archs
8. [done] heavy-model and server matrix on v120:
   - qwen35 2B world2 (12,12) and world3 (8,8,8): byte-identical
   - qwen35 4B (HDD) world2 (16,16, --fit off --no-warmup both sides):
     byte-identical
   - qwen35 9B (HDD) world2 via the AUTO-scheduler (no -lw): byte-identical
   - llama-server dist: prompt cache and context checkpoints are now
     explicitly disabled for n_world > 1 (their llama_state_seq blobs
     cover only the local rank's slice; restoring them desynced the
     ring); repeated-prompt and streaming phases are byte-identical,
     the 4-way parallel phase checks semantics only - concurrent slot
     scheduling is not byte-deterministic even for a plain server
   - tiers: scripts/smoke/v120-server-extra.sh, v120-world2-cross-auto.sh
   - portable baseline build for the Celeron N3000 worker (GGML_NATIVE=OFF
     plus every GGML_* SIMD option off - NATIVE=OFF alone still emits
     AVX2/BMI2 code; SSE2-only llama-completion + libs deployed to
     /root/prima/v120 on 172.16.29.5)
   - world2 cross (rank 1 on srv1, master here, qwen2.5-0.5b, -lw 12,12):
     full 16-token stream identical to local world1; worker exits
     gracefully on the signal ring when the master finishes
   - world3 cross (rank 1 here, rank 2 on srv1, -lw 8,8,8): identical
   - smoke tier scripts/smoke/v120-world2-cross.sh (ssh launch must use
     a nested bash -c daemon so the connection closes; plain
     setsid nohup keeps the ssh session open until the worker exits)

9. [done] cyclic piped-ring (master -k semantics) in decode_dist:
   - n_layer_window is now a per-cycle block: S = sum(w) must divide n_layer,
     k = n_layer / S cycles per token; rank r owns the same-offset block in
     every cycle (llama_dist_owned / llama_dist_stage match master's
     this_layer_is_mine / map_layer_to_local_id 1:1, see the mapping checks)
   - one llama_decode per chunk; inside it process_ubatch_cyclic runs the k
     stage graphs of the current rank interleaved with ring I/O; memory is
     applied once per ubatch (process_ubatch apply_mem flag), so all cycles
     share one set of KV cells; graph reuse refuses across windows
     (llm_graph_params::allow_reuse compares window_lo/hi); set_outputs and
     extract_layer_inputs tolerate enabled boundaries that a stage graph
     does not contain
   - stage-0 export of the master feeds rank 1 for the next cycle; ops/hello
     ride the first message of the chunk only; hello checks n_cycles
   - cyclic chunks are single-ubatch (mixed-slot server batches abort with a
     clear message; multi-ubatch cyclic rings come with stage 8)
   - tiers: v120-cycles (fixtures k=2/3/4/6/12, uneven (8,4), world3 k=2/4;
     FULL=1 adds Llama-3.2-1B k=2/4 and Qwen3.5-2B k=2 - bit-identical);
     all older tiers (world2/3, auto, hetero-Vulkan, server-local/extra,
     qwen35, gemma4, window-archs) re-run green

10. [done] windowed weight loading (master F3):
   - llama_model_params gained n_world/rank/n_layer_window; create_tensor
     skips tensors of non-owned layers, NextN tensors stay on the master,
     token_embd loads on the rank owning layer 0 (plus the master when the
     model ties output to it, and on all ranks for the gemma4 dual PLE path)
   - n_gpu_layers on a distributed rank counts the head of every cycle block
     (upstream prima semantics)
   - done_getting_tensors(partial) accepts the reduced tensor set
   - measured: qwen2.5-0.5b 463 MiB -> master 253.6 MiB + worker 209.4 MiB
   - discovered while validating this on Vulkan: executing ring stages
     through the async submit path corrupts quantized weights (bit-exact on
     CPU and f16, garbage on Q4+VK); ring stages now use a dedicated backend
     scheduler per stage with a synchronous ggml_backend_sched_graph_compute
     (process_ubatch_stage) - Q4 k=2 world2/world3 and the GPU-worker +
     CPU-master mix are bit-identical again
11. [done] ring prefetch (master F4): llama_cparams dist_prefetch/dist_force,
   --prefetch/--force flags, dist_prefetch_stage() madvises the merged mmap
   ranges of the block the rank will run next at every ring wait (worker
   outer loop, cyclic stage loop head, master pre-recv); --force additionally
   faults sampled pages. tiers: v120-prefetch (bit-exact, log line checked);
   Qwen3.5-4B long-prompt HDD runs stay bit-identical (timing neutral on a
   single shared disk, as expected)

12. [in progress] HiGHS auto-scheduler (master F5):
   - common/profiler.{h,cpp} + include/llama-profiler.h ported from master.
     the v1.2.0 backends are loaded at runtime, so every GGML_USE_* branch
     became a registry probe (device_has_*, profiler_backend_init); Vulkan is
     profiled into the gpu_props.cuda_* columns and the LP treats
     cuda || metal || vulkan as "has a GPU"
   - libllama gained the model numbers the scheduler needs, all read from the
     tensor metadata instead of materialised tensors: llama_model_n_flops
     (weights_map walk, returns false for an arch it does not model),
     llama_model_supports_auto_scheduler, llama_model_compute_buf_size,
     llama_kv_size, llama_total_kv_size, llama_model_n_layers/n_embd_k_gqa/
     n_embd_v_gqa/n_gpu_layers/set_n_gpu_layers, llama_dev_buffer_type
   - staged loading: llama_model_load_metadata[_from_splits] stops after
     hparams+vocab and hands back the loader, llama_model_load_tensors_staged
     applies the scheduler's window and loads only this rank's weights,
     llama_model_loader_free closes it. llama_model_load_from_file keeps the
     single-call behavior (same code path with load_tensors_now = true)
   - transport (src/llama-dist.cpp): the profile blob is opaque to libllama -
     llama_dist_gather_device_info pushes worker blobs to the master on
     data_port+64, llama_dist_bcast_layer_setup walks the table
     (windows + per-rank GPU layers) master -> workers on data_port+192+r
   - common.cpp: master's LP (assign_layers_to_device,
     assign_layers_and_select_devices) ported 1:1, HiGHS behind USE_HIGHS
     (CMake LLAMA_USE_HIGHS, pkg-config highs), the proportional RAM/VRAM
     split remains the no-HiGHS branch; a table that leaves a rank without
     layers falls back to the speed-based negotiation until stage 6 adds
     device removal
   - defaults moved to master: model n_gpu_layers 0 (999 on Metal) +
     keep_out_in_metal/cuda, context n_gpu_layers/n_predict/n_cycles/
     master_priority, ring ports 9000/10000; -k/--n-cycles, -gm/--gpu-mem,
     --master-priority, --keep-out-in-cuda/metal flags with env names
   - tiers: tests/test-dist-sched.cpp (synthetic profiles: L = k * W, master
     priority, fixed -k, VRAM presence and size, slow disk);
     scripts/smoke/v120-lp.sh (unit + world-2 auto / -k 2 / --master-priority,
     bit-exact vs world-1); v120-world2-auto.sh now reports which path ran

   status after the transport and profiler fixes:
   - transport: the PUSH sockets of the profile gather, the table broadcast and
     the old speed negotiation linger 10 min (a message waits for the peer's
     bind instead of being dropped), the PULLs time out after 10 min with an
     explicit abort. the lost-contact race of the first runs is gone.
   - profiler: device_flops leaked its backend scheduler and the CPU backend it
     creates next to a Vulkan device; both are freed now.
   - tier v120-lp (CPU, bit-exact vs world 1), HiGHS build: auto and -k 2 end
     in the speed fallback because the LP drops the 1-layer worker (device
     removal belongs to stage 6), master-priority 0.9 runs the LP table
     (master 1 layer, worker 23). no-HiGHS build: proportional split in all
     three cases.
   - known gap: the speed fallback ignores -k (n_cycles); the k=2 tier case
     runs with k=1 there and is still bit-exact. fix it with stage 6 or
     reject -k on the fallback path.
   - open, blocking the Vulkan acceptance: a Vulkan master under the LP path
     intermittently stalls in the first decode or crashes inside the LP after
     the device removal pass. the same windows (w=1, w=24) run clean through
     -lw and through the staged loader with a fixed window, so the trigger is
     the Vulkan device profile (flops / read-vram / mem-copy probes, each
     creates and frees backends). not fixed yet; tier scripts/smoke/v120-lp-vk.sh
     is red and stays red until this is resolved.

   final status of stage 5 (commit after 3ee475e):
   - LP allocation loop: the crash (SIGSEGV in the final print) is fixed. When
     no device can be forced into M4 the allocation is accepted; an empty
     solution returns to the fallback. Found with the core dump (coredumpctl +
     disassembly of the faulting load), not with the Vulkan path, as it turned
     out. Unit test covers the single-GPU-rank case.
   - profiler: a missing fio no longer kills the rank (falls back to
     conservative disk speeds, warns). srv1 had no fio: installed via pacman.
   - tiers, all green: v120-lp (HiGHS and no-HiGHS), v120-lp-vk (Vulkan master,
     3 cases, no crash/stall), v120-cycles, v120-prefetch, v120-window-archs,
     v120-world2-local, v120-world2-hetero (Vulkan master, -lw), v120-server-local,
     v120-world2-cross-auto (host2 master + srv1 worker, real network).
   - what the tiers do NOT prove yet:
     * the LP never picks GPU layers for this model on the RX 550 (the master
       keeps 0 GPU layers), so the -gm / -ngl knobs are wired but not shown to
       change the split on real hardware. Reported as "not exercised", not OK.
     * in practice the LP drops the one-layer worker in most auto runs
       (HiGHS build, cross-machine too), so the speed fallback carries the
       split; device removal proper is stage 6.
     * the speed fallback ignores -k (see above).
     * server-extra was not re-run after the LP changes; it runs before PR.

   update after the Vulkan rerun (Llama-3.2-1B, 16 layers):
   - the Vulkan profiling probes (read_vram, mem_copy) created an extra Vulkan
     backend; after it was freed the next model decoded hung in the ring (both
     ranks in llama_dist_recv). The probes are now not measured (0); the
     scheduler did not use read_vram, and the KV copy term is small.
   - the SIGABRT hook for HiGHS is restored after each solver call (it used to
     stay installed and turned a later abort into an uncaught exception).
   - a process without a GPU backend never offloads layers, whatever -ngl says.
   - the tier reads the final context configuration ("final rank") instead of
     the intermediate LP table, which is not what runs once a rank is dropped.
   - observed: -ngl 4 limits the master to 4 GPU layers; -gm still does not move
     the split for this model (the LP keeps 0 GPU layers), and dropping a rank
     loses the LP table (speed fallback), which stage 6 is meant to fix.

## 13. Stage 6 (F6): topology, weak-device removal, relay, liveness

Status: done for F6 on the v1.2.0 ring. Commits `d9a56e9` (topology planner),
`65f09d5` (compact compute ring, relay, EXIT), `9a33a4f` (ring heartbeat,
idle timeout), plus the `-k` rule below.

Design (differs from upstream master where noted):
- the socket ring keeps the original ranks and ports. the compute side (windows,
  cycles, stage walk, hello) uses the compact ranks. `llama_context_params` gets
  `orig_rank` / `orig_world` (0 = the ring is the compute ring).
- `plan_topology()` (`src/llama-dist-topo.h`, pure, unit test `test-dist-topo`)
  turns the table into roles. a rank without layers is removed from the compute
  ring. with two or more workers it is a FORWARDER: it relays the original ring
  and loads no weights. master's rebuilt-socket topology is not used: a removed
  rank stays on the path because the last worker sends to the next original rank
  and the addresses are fixed per process. EXIT happens only when the master is
  alone; then the master runs the whole model locally (no ring).
- a zero window no longer triggers the speed fallback. the fallback is kept for
  unsupported architectures and LP failures.
- `llama_dist_relay()`: relays the data and signal rings verbatim (stop and
  signal frames end it), no model, no context.
- liveness (deviation from master, which has no heartbeat): the master sends a
  ping around the original ring every second from its own thread; ranks and
  relays forward it; the master consumes its own ping when it returns. a rank
  that waits without any frame fails with exit 1 after `LLAMA_DIST_IDLE_TIMEOUT`
  seconds (default 30), but only after the ring has been seen. before that the
  startup timeout applies (`LLAMA_DIST_STARTUP_TIMEOUT`, default 600 s), because
  ranks load their windows after the master has started the ring. the 30 s idle
  limit is above the longest expected stall of the ring, and the ping keeps the
  ring busy while the master is idle between prompts.
- `-k` > 1 with the speed fallback is rejected with an explicit error (it only
  produces a one-cycle table). the LP path supports `-k` as before.

Tiers (all on the current HEAD):
- `test-dist-topo` (roles: all workers, weak middle and tail, several weak in a
  row, master alone, invalid master window, single rank): OK, also no-HiGHS build.
- `v120-lp` (HiGHS): the worker is removed (EXIT), master runs alone, bit-exact.
  The `cycles -k 2` case now also ends with the master alone (LP removed the
  worker), so it no longer exercises the two-rank cycle; the output is bit-exact.
  no-HiGHS: OK (proportional).
- `v120-topo` (3 ranks, one host): the tail rank is removed and relays; the master
  and rank 1 compute; bit-exact with world 1.
- `v120-topo-cross` (3 ranks, master on host2, middle rank on srv1, rank 2 on
  host2): srv1 is removed as the MIDDLE rank and relays; output matches.
  This is the live check of the middle forwarder.
- `v120-world2-cross-auto` (host2 master + srv1 worker): OK; srv1 exits, the
  master runs alone (it used to take the speed fallback).
- `v120-liveness`: `kill -9` of the master mid-generation; the worker exits 1
  about 11 s later with "lost the ring" (idle timeout 10 s in the tier).
- regressions on the current HEAD: `v120-world2-local`, `v120-cycles`,
  `v120-prefetch`, `v120-server-local`, `v120-server-extra`, `v120-lp` (HiGHS and
  no-HiGHS), `v120-lp-vk` (Vulkan master, 1B): OK, `-ngl 4` caps the master at 4.
  the `-gm 1` check passes only as "not higher": the default and the -gm run both
  give 16 GPU layers, so no shift is shown. the tier prints the final line also
  for a lone master ("local") now.

Open items carried into stage 7 and the acceptance:
- the Vulkan master with a removed rank (the lone-master case above) is covered;
  the Vulkan master with a live relay (3 ranks, a Vulkan master) is not run yet.
- `-gm` does not move the split on the test model (see above).
- `cycles -k 2` on the two-rank LP path is covered only when the LP keeps both
  ranks; the tier does not force that.
- the speed fallback with `-k` > 1 is rejected in code; no live tier triggers it.

### 13.1 Closing the stage-6 tail (fixes after F6)

- ring start barrier (`src/llama-dist.cpp`, `dist_wait_ring`): the master
  does not send its first decode until its own ping came back around the ring.
  Reproduced with a Vulkan master, 16384 context, worker started 10 s later:
  the first decode message was lost and both ranks waited forever (stack taken:
  master in `llama_dist_recv`, worker in the serve loop). The old run with a
  CPU master and the same timing never hung, so the bug only showed with the
  Vulkan master. Fixed; 5 of 5 runs of `v120-ring-race` pass afterwards.
- liveness tier: two cases, `kill -9` of the worker (master exits 1 after
  about the idle timeout) and of the master (worker exits 1). both OK.
- `-k > 1` refusals: on the speed fallback (`v120-fallback`, both ranks refuse
  with exit 1) and without HiGHS (the proportional split has no cycle table; the
  no-HiGHS tier expects the refusal). the HiGHS path is unchanged.
- `cycles -k 2` case (`v120-lp`): `--master-priority 0.5` keeps both ranks in the
  LP ring (windows 1 + 11, k = 2), and the tier checks L / (w0 + w1) = 2.
- `-gm` (`v120-lp-vk`, Vulkan 1B, `-c 512`): default 16 GPU layers, `-gm 0`
  gives 0, `-ngl 4` gives 4. `-gm 1` does not bind on this GPU (about 1.1 GiB
  free; the LP keeps all 16 layers at 4096 context too), so the tier uses 0.
  the 0.5b model keeps `ngl = 0` from the cost model, not from memory.
- `v120-topo-vk` (Vulkan master, 3 ranks, `--master-priority 0.5`): rank 2 is
  removed, relays, the expected text comes back. the middle-rank removal is
  covered by `v120-topo-cross` (srv1 middle, live).

Regression on HEAD (after the last code change, `build`, `build-vk`,
`build-nohighs`, `build-srv1` rebuilt; srv1 md5 checked):
`test-dist-topo` and `test-dist-sched` (both builds) OK; `v120-lp` (HiGHS and
no-HiGHS) OK; `v120-lp-vk` OK; `v120-topo` OK; `v120-topo-vk` OK;
`v120-topo-cross` OK; `v120-world2-cross-auto` OK; `v120-liveness` OK;
`v120-fallback` OK; `v120-ring-race` OK; `v120-cycles`, `v120-prefetch`,
`v120-window-archs`, `v120-world2-local`, `v120-world2-hetero`,
`v120-server-local`, `v120-server-extra` OK.

## 14. Stage 7: CLI/defaults parity (F7) and the Makefile shim (F8)

F7: the distributed flags and their env names follow upstream prima.cpp.
`-r` aliases `--rank`; `--next-node` and `--next-node-ip` alias `-nip`; env
names are `LLAMA_ARG_NEXT_NODE_IP` and `LLAMA_ARG_UNLOAD` (prefetch). `--next-ip`
stays as an extra alias. Defaults were compared with upstream and match. Tier
`v120-args.sh`: help output, a two-rank run with the long flags only and a
two-rank run with the env variables only; both bit-exact with world 1.

F8: the Makefile is a shim over CMake. `USE_HIGHS=1` sets `LLAMA_USE_HIGHS=ON`,
`GGML_CUDA=1` sets `GGML_CUDA=ON`, `LLAMA_NO_METAL=1` sets `GGML_METAL=OFF`,
`LLAMA_DEBUG=1` selects the Debug build type, `CMAKE_ARGS` passes through,
`BUILD_DIR` picks the directory (default `build`), parallel jobs are capped at
12. Checked: `make BUILD_DIR=build-make USE_HIGHS=1 LLAMA_NO_METAL=1 LLAMA_DEBUG=1`
from a clean directory builds `llama-cli`, `llama-completion` and `llama-server`;
the cache has the expected options; HiGHS is linked; the binaries carry debug
sections. `GGML_CUDA=1` reaches CMake as `-DGGML_CUDA=ON`; the configure then
stops here without `nvcc`, so the CUDA build is not verified on this host and
stays a known unverified path in the PR matrix.

Regression on HEAD (after the arg and Makefile changes; `build`, `build-vk`,
`build-nohighs`, `build-srv1` rebuilt; srv1 md5 checked): `v120-args`,
`v120-lp` (HiGHS and no-HiGHS), `v120-world2-local`, `v120-topo-cross`,
`v120-world2-cross-auto` all OK.

## 15. Stage 8 (F10): speculative decoding

The draft model lives on the master, whole, outside the ring. A worker rank drops
its speculative block at load time, so it never loads the draft model. Before the
fix a worker loaded the draft with the target's `n_world` and layer window and
failed on the ring port. The draft parameters are reset to a single local model
(`common_base_params_to_speculative`).

Rollback decides what can run in world > 1. A target with partial KV rollback
(`seq_rm`, the PART type) rolls back through `llama_memory_seq_rm`, which the
ring replicates (`OP_SEQ_RM`). A target with checkpoint rollback (FULL or RS, the
hybrid models such as qwen35) restores a saved state straight into the master
memory, which the workers never see: the worker then reports
`X = 9 > Y = 5` for M-RoPE positions. master `288df6a` has no checkpoint rollback
in its server at all, so this path is an extra of v1.2.0 and is not ported. The
server now refuses speculative decoding in world > 1 for such targets, on both
ranks, before the ring starts serving (`distributed speculative decoding needs
partial KV rollback`). World 1 keeps the checkpoint path unchanged.

Greedy speculative output is not bit-exact with target-only decoding even on one
machine: the verify batch and a token-by-token decode give slightly different
logits, and near-equal candidates flip. This is the cross-version noise floor.
The reference for distributed speculative runs is therefore world 1 with the same
draft, not target-only.

Tier `v120-speculative.sh`:
- dense (Qwen3-0.6B as its own draft, same vocab): world 1 + draft is the
  reference; world 2 + draft matches it; the worker loads no draft; the draft
  proposes tokens in every case (`-k 2`, `--prefetch`, auto schedule). Speculation
  is off unless `--spec-type draft-simple` is set, so each draft case checks
  `draft_n > 0`.
- hybrid (Qwen3.5-2B with Qwen3.5-0.8B, `-lw 12,12`): world 1 + draft speculates;
  world 2 without draft equals world 1 target-only; world 2 with draft is refused
  on both ranks.

`v120-speculative-reject.sh` covers the rollback with real rejections: target
Qwen3-4B-Instruct-2507 (UD-Q4_K_XL, read in place from `/mnt/SLAVE/GGUF`, 36
layers, `-lw 18,18`), draft Qwen3-0.6B, a 16-token greedy continuation of
"Once upon a time in a small village, there lived". World 1 + draft drafts 18
tokens and accepts 9, so 9 are rolled back. World 2 + draft gives the same answer
and the same counts (18 drafted, 9 accepted), and the worker never loads the
draft. A short prompt ("The capital of France is") gave 5 of 5 accepted, which is
why the tier uses the longer prompt: it exercises the rollback.

Not covered: the hybrid rollback (checkpoint) in world > 1 is refused by design,
see above; there is no distributed hybrid speculative path to test.
