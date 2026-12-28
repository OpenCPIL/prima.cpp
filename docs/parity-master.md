# Parity with the upstream prima.cpp `main` branch (OpenCPIL)

Target: a PR into OpenCPIL/prima.cpp titled "Full migrate to actual llama.cpp
version". The candidate branch is `research-v120` (llama.cpp v1.2.0 base). The
PR is opened only when every row below is `done` and the validation matrix is
green. `known limitation` / `follow-up` is not an acceptable state.

Master reference: `upstream/main` = `288df6a` (the imported snapshot).

## Models

| Arch | master | v120 | acceptance tier |
|---|---|---|---|
| llama | yes (`build_llama` + `this_layer_is_mine`) | stage 1 | `v120-window-archs`, cycles tier |
| qwen2 | yes (`build_qwen2`) | done | `v120-world2-local`, cycles tier |
| qwen, qwen2moe, qwen3, qwen3moe, qwen35, gemma3, gemma4 | no (fork extras) | done (windowed) | `v120-window-archs`, per-arch tiers |
| rwkv6qwen2 | no | no (rs-memory not window-filtered yet; arch guard aborts cleanly) | n/a |

Master model families from the README: Llama 1/3 (8B..70B), Qwen 2.5/QwQ,
DeepSeek-R1 distills (llama/qwen2 archs). Test models available here:
`Llama-3.2-1B-Instruct-Q4_K_M` (16 layers, real llama), `f16-llama{,-24l}`,
`f16-qwen2{,-24l}` fixtures, `qwen2.5-0.5b` (24 layers), qwen35 0.8/2B/4B/9B.

## Features (master README Key Features + code semantics)

| # | Feature (master) | Master mechanism | v120 mechanism | Status | Acceptance |
|---|---|---|---|---|---|
| F1 | world ring, `-w/--world --rank -mip --next -lw`, manual windows, cross-machine | `llama_init_sockets`, rank1-walk ring, ports 9000/10000 | ZMQ ring over windowed contexts | done | `v120-world2-local`, `v120-world2-cross` |
| F2 | piped-ring cycles (`-k`, cyclic ownership, multiple ring passes per token) | `n_layer_window[r]` = layers per cycle; `sum(w) * k = L`; cyclic `this_layer_is_mine`/`map_layer_to_local_id`; one sub-graph per owned block per cycle | stage list per rank (`k` blocks), ring walked k times per ubatch inside process_ubatch_cyclic, single memory apply per ubatch | done (multi-ubatch cyclic server chunks come with F10) | `-k 2/3/4/6/12`, uneven (8,4), world3 - bit-exact vs world1 on 24-layer fixtures; real Llama-3.2-1B k=2/4, Qwen3.5-2B k=2 (`v120-cycles.sh`) |
| F3 | weight loading restricted to the rank's layers | `llm_load_*_tensors(..., n_world, rank, n_layer_window)` with local layer packing; buffers/VRAM scale with window | llama_model_params carries n_world/rank/n_layer_window; create_tensor skips non-owned layers (NextN stays master-only, tied-output and gemma4 dual exceptions keep tok_embd); per-rank n_gpu_layers counts the head of every cycle block; partial-count check relaxed for windowed loads | done | qwen2.5-0.5b: 463 MiB file -> 253.6 + 209.4 MiB per rank; all cyclic/world tiers bit-identical with windowed loads incl. Vulkan (-ngl 99) and gemma4 tied+PLE |
| F4 | prefetch (`--prefetch`, `--force`) | `manage_graph_tensors(next sub_gf, POSIX_MADV_WILLNEED, force)` between subgraph computes | dist_prefetch_stage(): page-aligned, merged madvise(WILLNEED) over the mmap ranges of the next stage block (plus token_embd/output where that stage touches them), run at every ring wait; `--force` faults sampled pages | done | outputs bit-identical with prefetch/force on all cyclic tiers (`v120-prefetch.sh`); single-host HDD runs are net-neutral (ranks share the disk), the win is per-device readahead overlap on real clusters |
| F5 | auto scheduler with HiGHS LP (`-k`, `-gm/--gpu-mem`, `--master-priority`, `--keep-out-in-cuda/metal`) | `common/profiler.*` device_info (cpu/gpu flops per quant, ram/swap, vram, disk bw, model flops/bytes), gather/bcast over ring, LP over (w,n) per candidate k, M1..M4 iterations, fallback proportional when built without HiGHS | profiler + LP ported 1:1 (runtime backend probes; Vulkan profiled into the gpu columns); staged load: metadata -> profile -> gather -> LP -> bcast -> windowed tensors; `-k` > 1 without the LP table refused (deviation: master does not refuse) | done | `tests/test-dist-sched.cpp` (L = k*W, master priority, -k, VRAM presence/size, slow disk, single GPU rank); `v120-lp.sh` hs/nohs (cycles -k 2 keeps both ranks, nohs refuses); `v120-lp-vk.sh` (Vulkan 1B, -gm 0 drops the master 16 -> 0 GPU layers, -ngl 4 caps at 4); `v120-world2-cross-auto.sh` (host2 + srv1) |
| F6 | automatic device selection: weak-device removal, forwarder proxy, rank renumber | `assign_layers_and_select_devices` loop, `llama_rebuild_topo`, NodeType WORKER/FORWARDER/EXIT, STOP along original ring | `plan_topology` (pure, original ring for sockets, compact ranks for compute); removed ranks relay the original ring via `llama_dist_relay`; EXIT only when the master is alone; ring heartbeat with idle timeout (`LLAMA_DIST_IDLE_TIMEOUT`) for a SIGKILL'd master (deviation: master has no heartbeat); `-k` > 1 on the speed fallback rejected | done | `test-dist-topo`; `v120-lp` (worker EXIT, bit-exact); `v120-topo` (tail forwarder, bit-exact); `v120-topo-cross` (srv1 middle forwarder, host2 master, live); `v120-liveness` (kill -9 master -> worker exit 1); regressions on HEAD |
| F7 | CLI/defaults/env parity | ports 9000/10000; flags `--prefetch --force -gm -k --master-priority --keep-out-in-cuda` (+env names); auto schedule when `-lw` unset | same flag set, aliases (`-r`, `--next-node`, `--next-node-ip`), env names (`LLAMA_ARG_NEXT_NODE_IP`, `LLAMA_ARG_UNLOAD` for prefetch) and defaults as upstream; `--next-ip` kept as an extra alias | done | `v120-args.sh` (help lists the master names, old env names gone; long-flag and env-only two-rank runs bit-exact with world 1) |
| F8 | build system parity (`make USE_HIGHS=1 GGML_CUDA=1 LLAMA_NO_METAL=1 LLAMA_DEBUG=1`) | old Makefile | CMake (HiGHS via pkg-config/find, `LLAMA_USE_HIGHS`) + Makefile shim delegating to CMake (`USE_HIGHS`, `GGML_CUDA`, `LLAMA_NO_METAL`, `LLAMA_DEBUG`, `CMAKE_ARGS`, `BUILD_DIR`, parallel jobs capped at 12) | done | USE_HIGHS+LLAMA_NO_METAL+LLAMA_DEBUG build from a clean dir: cache options, HiGHS linked, debug sections; GGML_CUDA passes -DGGML_CUDA=ON, configure stops without nvcc (CUDA build not verified on this host) |
| F9 | dynamic batching / llama-server | rank0 = server, workers = cli, `-np`, cont-batching | multi-seq ring (v120), worker may also run llama-server; prompt cache/checkpoints off for dist | done | `v120-server-local`, `v120-server-extra` |
| F10 | speculative decoding (draft on master only: `params_dft.n_world = 1`) | server forces the draft context to world 1 | keep draft on rank0 with `n_world=1`, works with cycles/prefetch/auto; hybrid targets (checkpoint rollback) with world > 1 refused on both ranks | done (dense PART rollback; hybrid refused in world > 1, not in master, see migration-v120 section 15) | `v120-speculative`: world2 + draft == world1 + draft (greedy), worker loads no draft, drafted tokens > 0 for -k 2 / prefetch / auto; hybrid refusal on both ranks |
| F11 | quantization coverage (Q4K/Q6K/Q80/IQ1) | inherited from llama.cpp base | inherited from v1.2.0 (superset) | done | tiers run with Q4_K_M |
| F12 | cross-platform (macOS Metal, Linux CUDA/Vulkan, Android/Termux) | Makefile options, device_info OS branches | v1.2.0 backends + the same code paths (Metal/CUDA branches in scheduler, POSIX/Android memory probing) | planned stages 5-7 | runtime-validated on Linux CPU + Vulkan only (no CUDA/Metal hardware here); code complete for CUDA/Metal, build checked via Makefile shim; stated honestly in the PR |

## Decisions

- No CUDA/Metal hardware is available: CUDA/Metal paths are implemented in
  full but runtime-validated only through the Vulkan path and the portable
  CPU build. Metal/CUDA scheduler inputs (memory_free, flops, `keep_out_*`)
  are exercised via synthetic-profile unit tests.
- Makefile shim stays so the existing README commands keep working.
- Extra windowed archs (qwen/qwen2moe/qwen3/qwen3moe/qwen35/gemma3/gemma4)
  ship in the PR as a superset of master; the scheduler adds cluster
  constraints for shared-KV archs so cycles stay valid.
- HiGHS is optional exactly as in master: `-DUSE_HIGHS=ON`/`LLAMA_USE_HIGHS=ON`
  enables the LP; without it the proportional fallback runs (master behavior).
- Legacy cyclic layouts are re-expressible through F2 (`sum(w) * k = L`), so
  the old `llama_dist_compute_windows` "repeating cyclic windows are not
  supported" abort disappears with stage 2.

## PR gate (before opening the pull request)

1. Clock/state check: `date` + `timedatectl` locally and on srv1 (record skew);
   `research-v120` HEAD == `origin/research-v120`; `upstream/main` still
   `288df6a`; tag `legacy-ac1bf78` present; clean worktree.
2. Upstream issue ggml-org/llama.cpp#36020 state reviewed; if the mrope fix
   landed upstream, `fill_msg` expansion is reconciled accordingly.
3. Every F1..F12 acceptance tier green on the final HEAD; results and the
   validation environment recorded in this file.
4. PR text shown to the owner; published only after explicit approval.
