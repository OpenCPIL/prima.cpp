// distributed auto-scheduler unit test: synthetic device profiles against a metadata-only model.
// checks the L = k * W constraint and that --master-priority / -k / --gpu-mem move the table the
// way the README describes.
//
// without HiGHS the scheduler runs the proportional split, the LP-only checks are skipped.

#include "common.h"
#include "prima-profiler.h"
#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...)                     \
    do {                                     \
        if (!(cond)) {                       \
            std::printf("  FAIL: " __VA_ARGS__); \
            std::printf("\n");               \
            failures++;                      \
        }                                    \
    } while (0)

// what:    options of a synthetic device profile
// used by: make_dev (test cases)
// does:    sets the cpu cores, the GPU presence, VRAM and GPU flops of one fake rank
// returns: plain data
struct profile_opts {
    float avail_gib  = 16.0f;
    float cpu_gflops = 20.0f;
    float disk_gbs   = 1.0f;
    bool  gpu        = false;
    float vram_gib   = 0.0f;
    float gpu_gflops = 100.0f;
};

// what:    builds a synthetic device profile for one rank
// used by: test cases of main()
// does:    fills the device name, the model counters and the hardware columns from o
// returns: the device profile
static device_info make_dev(uint32_t rank, const profile_opts & o, const model_flops & mf,
                            const model_params & mp, const model_bytes & mb) {
    device_info d;

    d.rank        = rank;
    d.device_name = "unit-dev";
    d.device_os   = "Linux";
    d.next_ip     = "127.0.0.1";

    d.memory.total_physical     = o.avail_gib * 2.0f;
    d.memory.available_physical = o.avail_gib;
    d.memory.used_can_swap      = 0.0f;
    d.memory.total_swap         = 1.0f;
    d.memory.available_swap     = 1.0f;
    d.memory.cpu_read_ram_bw    = 20.0f;
    d.memory.mem_cpy_delay      = 0.1f;

    d.disk.read_seq_bw  = o.disk_gbs;
    d.disk.read_rnd_bw  = o.disk_gbs;
    d.disk.write_seq_bw = o.disk_gbs;
    d.disk.write_rnd_bw = o.disk_gbs;

    d.cpu_props.name        = "unit-cpu";
    d.cpu_props.description = "unit-cpu";
    d.cpu_props.cores       = 8;

    d.cpu_props.flops_f32_f32    = o.cpu_gflops;
    d.cpu_props.flops_f16_f32    = o.cpu_gflops;
    d.cpu_props.flops_q2k_f32    = o.cpu_gflops / 4.0f;
    d.cpu_props.flops_q4k_f32    = o.cpu_gflops / 4.0f;
    d.cpu_props.flops_q5k_f32    = o.cpu_gflops / 4.0f;
    d.cpu_props.flops_q6k_f32    = o.cpu_gflops / 5.0f;
    d.cpu_props.flops_iq2xxs_f32 = o.cpu_gflops / 3.0f;
    d.cpu_props.flops_q50_f32    = o.cpu_gflops / 4.0f;
    d.cpu_props.flops_q80_f32    = o.cpu_gflops / 6.0f;
    d.cpu_props.flops_iq1s_f32   = o.cpu_gflops / 3.0f;
    d.cpu_props.flops_iq4nl_f32  = o.cpu_gflops / 4.0f;
    d.cpu_props.flops_iq1m_f32   = o.cpu_gflops / 3.0f;

    d.gpu_support.cuda = o.gpu;
    d.gpu_support.blas = true;
    d.gpu_props.name                = "unit-gpu";
    d.gpu_props.description         = "unit-gpu";
    d.gpu_props.memory_free         = o.vram_gib;
    d.gpu_props.memory_total        = o.vram_gib;
    d.gpu_props.cuda_read_vram_bw   = 400.0f;
    d.gpu_props.cuda_mem_cpy_delay  = 0.05f;
    d.gpu_props.metal_read_vram_bw  = 400.0f;
    d.gpu_props.metal_mem_cpy_delay = 0.05f;

    d.gpu_props.cuda_flops_f32_f32    = o.gpu_gflops;
    d.gpu_props.cuda_flops_f16_f32    = o.gpu_gflops;
    d.gpu_props.cuda_flops_q2k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_q4k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_q5k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_q6k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_iq2xxs_f32 = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_q50_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_q80_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_iq1s_f32   = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_iq4nl_f32  = o.gpu_gflops / 2.0f;
    d.gpu_props.cuda_flops_iq1m_f32   = o.gpu_gflops / 2.0f;

    d.gpu_props.metal_flops_f32_f32    = o.gpu_gflops;
    d.gpu_props.metal_flops_f16_f32    = o.gpu_gflops;
    d.gpu_props.metal_flops_q2k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_q4k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_q5k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_q6k_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_iq2xxs_f32 = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_q50_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_q80_f32    = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_iq1s_f32   = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_iq4nl_f32  = o.gpu_gflops / 2.0f;
    d.gpu_props.metal_flops_iq1m_f32   = o.gpu_gflops / 2.0f;

    d.model_flops  = mf;
    d.model_params = mp;
    d.model_bytes  = mb;

    return d;
}

// the LP consumes the model numbers the profiler extracts from the tensor metadata; the test only
// moves the hardware columns around, so take the real per-layer numbers from the fixture
// what:    fills the model counters from the fixture tensors
// used by: test cases of main()
// does:    calls prima_model_n_flops on the loaded metadata and checks it returned true
// returns: no value; fails the test otherwise
static void measured_model(struct llama_model * model, struct llama_model_loader * ml,
                           model_flops & mf, model_params & mp, model_bytes & mb) {
    enum ggml_type inp_embd_dtype = GGML_TYPE_F32;

    const bool ok = prima_model_n_flops(model, ml, &mf, &mp, &mb, 4096, 4096, &inp_embd_dtype, false);
    CHECK(ok, "prima_model_n_flops rejected the fixture");
    CHECK(mb.nb_layer > 0, "the metadata loader must report the per-layer weight size");

    if (mf.layer_f16_f32 == 0 && mf.layer_q4k_f32 == 0) {
        mf.layer_f16_f32 = 200000000; // keep the LP away from a zero-cost objective
    }
}

// what:    default context parameters for a distributed scheduler case
// used by: every case of main()
// does:    sets n_world, n_ctx, a small batch of 32 tokens, 4 threads, master priority 1.01 and the GPU flags
// returns: the parameters, n_layer_window is filled by the case
static llama_context_params sched_cparams(uint32_t n_world, uint32_t n_ctx) {
    auto cparams = llama_context_default_params();

    cparams.n_world           = n_world;
    cparams.n_ctx             = n_ctx;
    cparams.n_batch           = 32;
    cparams.n_ubatch          = 32;
    cparams.n_threads         = 4;
    cparams.n_threads_batch   = 4;
    cparams.master_priority   = 1.01f;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.keep_out_in_metal = true;
    cparams.keep_out_in_cuda  = false;

    return cparams;
}

// what:    entry point of the scheduler unit test
// used by: tests/smoke/prima-lp.sh (needs a 24-layer fixture model as the argument)
// does:    runs the table cases with HiGHS or the proportional split and prints OK or the failure count
// returns: 0 when all cases pass, 1 otherwise; skips when the metadata cannot be read
int main(int argc, char ** argv) {
    std::string path = argc > 1 ? argv[1] : "../f16-llama-24l.gguf";

    llama_backend_init();

    auto mparams = llama_model_default_params();
    llama_model_loader * ml = nullptr;
    llama_model * model = prima_model_load_metadata(path.c_str(), mparams, &ml);
    if (model == nullptr || ml == nullptr) {
        std::printf("test-prima-dist-sched: SKIP (cannot load metadata of '%s')\n", path.c_str());
        llama_backend_free();
        return 0;
    }

    const uint32_t n_layer = prima_model_n_layers(model);
    std::printf("test-prima-dist-sched: %s, %u layers\n", path.c_str(), n_layer);

    CHECK(prima_model_supports_auto_scheduler(model), "the fixture arch must be LP-supported");

    model_flops  mf;
    model_params mp;
    model_bytes  mb;
    measured_model(model, ml, mf, mp, mb);

    const bool has_lp = common_dist_scheduler_has_lp();
    std::printf("  HiGHS: %s\n", has_lp ? "yes" : "no (proportional fallback)");

    uint32_t lw[LLAMA_MAX_WORLD];
    uint32_t ngl[LLAMA_MAX_WORLD];

    // 1) two identical CPU ranks: a valid cyclic split, nothing on the GPU
    {
        std::vector<device_info> devs = {
            make_dev(0, profile_opts{}, mf, mp, mb),
            make_dev(1, profile_opts{}, mf, mp, mb),
        };
        auto cparams = sched_cparams(2, 4096);

        CHECK(common_dist_schedule_tables(2, devs, lw, ngl, model, cparams, false), "symmetric CPU split failed");
        const uint32_t sum = lw[0] + lw[1];
        std::printf("  symmetric CPU: w = [%u, %u], ngl = [%u, %u]\n", lw[0], lw[1], ngl[0], ngl[1]);
        CHECK(sum > 0 && n_layer % sum == 0, "L = k * W must hold (L=%u, W=%u)", n_layer, sum);
        CHECK(lw[0] >= 1 && lw[1] >= 1, "every rank needs at least one layer");
        CHECK(ngl[0] == 0 && ngl[1] == 0, "a CPU rank gets no GPU layers");
    }

    // 2) the stronger rank must not get fewer layers
    {
        std::vector<device_info> devs = {
            make_dev(0, profile_opts{ .avail_gib = 8.0f,  .cpu_gflops = 10.0f }, mf, mp, mb),
            make_dev(1, profile_opts{ .avail_gib = 32.0f, .cpu_gflops = 40.0f }, mf, mp, mb),
        };
        auto cparams = sched_cparams(2, 4096);

        CHECK(common_dist_schedule_tables(2, devs, lw, ngl, model, cparams, false), "RAM split failed");
        std::printf("  8 GiB/10 GF vs 32 GiB/40 GF: w = [%u, %u]\n", lw[0], lw[1]);
        CHECK(lw[1] >= lw[0], "the device with more RAM and flops must not get fewer layers");
    }

    if (has_lp) {
        // 3) --master-priority moves work onto the master
        uint32_t lw_low[LLAMA_MAX_WORLD], lw_high[LLAMA_MAX_WORLD];
        std::vector<device_info> devs = {
            make_dev(0, profile_opts{}, mf, mp, mb),
            make_dev(1, profile_opts{}, mf, mp, mb),
        };

        auto c_lo = sched_cparams(2, 4096);
        c_lo.master_priority = 0.1f;
        CHECK(common_dist_schedule_tables(2, devs, lw_low, ngl, model, c_lo, false), "priority split (low) failed");

        auto c_hi = sched_cparams(2, 4096);
        c_hi.master_priority = 10.0f;
        CHECK(common_dist_schedule_tables(2, devs, lw_high, ngl, model, c_hi, false), "priority split (high) failed");

        std::printf("  master-priority 0.1 -> [%u, %u], 10.0 -> [%u, %u]\n",
                lw_low[0], lw_low[1], lw_high[0], lw_high[1]);
        CHECK(lw_high[0] >= lw_low[0], "a higher master priority must not give the master fewer layers");

        // 4) -k fixes the cycle count: W = L / k
        {
            std::vector<device_info> devs2 = {
                make_dev(0, profile_opts{}, mf, mp, mb),
                make_dev(1, profile_opts{}, mf, mp, mb),
            };
            auto cparams = sched_cparams(2, 4096);
            cparams.n_cycles = 2;
            CHECK(common_dist_schedule_tables(2, devs2, lw, ngl, model, cparams, false), "fixed k split failed");
            const uint32_t sum = lw[0] + lw[1];
            std::printf("  -k 2: w = [%u, %u] (W=%u)\n", lw[0], lw[1], sum);
            CHECK(sum * 2 == n_layer, "with -k 2 the cycle size must be L/2 (got %u, L=%u)", sum, n_layer);
        }

        // 5) --gpu-mem: VRAM offloads layers, a rank without VRAM does not
        {
            std::vector<device_info> gpus = {
                make_dev(0, profile_opts{}, mf, mp, mb),
                make_dev(1, profile_opts{ .gpu = true, .vram_gib = 24.0f }, mf, mp, mb),
            };
            auto cparams = sched_cparams(2, 4096);

            CHECK(common_dist_schedule_tables(2, gpus, lw, ngl, model, cparams, false), "GPU split failed");
            std::printf("  cuda worker 24 GiB: w = [%u, %u], ngl = [%u, %u]\n", lw[0], lw[1], ngl[0], ngl[1]);
            CHECK(ngl[1] > 0, "the rank with VRAM must offload at least one layer");
            CHECK(ngl[0] == 0, "a CPU rank must not offload");
            CHECK(ngl[1] <= lw[1], "GPU layers cannot exceed the window");

            const uint32_t ngl_big = ngl[1];

            // -gm 1 leaves the worker almost no room
            auto c_small = cparams;
            c_small.n_gpu_layers = 0;
            gpus[1].gpu_props.memory_free = 0.05f;
            CHECK(common_dist_schedule_tables(2, gpus, lw, ngl, model, c_small, false), "small VRAM split failed");
            std::printf("  cuda worker 50 MiB: w = [%u, %u], ngl = [%u, %u]\n", lw[0], lw[1], ngl[0], ngl[1]);
            CHECK(ngl[1] <= ngl_big, "less VRAM must not offload more layers");
            CHECK(ngl[1] < lw[1], "a 50 MiB GPU cannot hold the whole window");
        }

        // 6) a slow disk pins the rank to the M4 set: the split must stay feasible
        {
            std::vector<device_info> devs = {
                make_dev(0, profile_opts{}, mf, mp, mb),
                make_dev(1, profile_opts{ .disk_gbs = 0.01f }, mf, mp, mb),
            };
            auto cparams = sched_cparams(2, 4096);

            CHECK(common_dist_schedule_tables(2, devs, lw, ngl, model, cparams, false), "slow disk split failed");
            const uint32_t sum = lw[0] + lw[1];
            std::printf("  slow worker disk: w = [%u, %u]\n", lw[0], lw[1]);
            CHECK(sum > 0 && n_layer % sum == 0, "L = k * W must hold with a slow disk (L=%u, W=%u)", n_layer, sum);
            CHECK(lw[1] >= 1, "every rank needs at least one layer");
        }

        // 7) a single GPU rank with free VRAM, no weak device: the allocation must come back
        // with a valid table instead of reading an empty solution (used to crash with SEGV)
        {
            std::vector<device_info> devs = {
                make_dev(0, profile_opts{ .gpu = true, .vram_gib = 1.5f }, mf, mp, mb),
                make_dev(1, profile_opts{ .gpu = true, .vram_gib = 1.5f }, mf, mp, mb),
            };
            auto cparams = sched_cparams(2, 4096);

            const bool ok = common_dist_schedule_tables(2, devs, lw, ngl, model, cparams, true);
            std::printf("  two GPU ranks, 1.5 GiB each: ok=%d w = [%u, %u], ngl = [%u, %u]\n",
                    ok ? 1 : 0, lw[0], lw[1], ngl[0], ngl[1]);
            if (ok) {
                CHECK(n_layer % (lw[0] + lw[1]) == 0, "L = k * W must hold on the GPU-only path");
                CHECK(ngl[0] <= lw[0] && ngl[1] <= lw[1], "GPU layers cannot exceed the window");
            }
        }
    }

    // the staged loader must be able to materialise the model after the table is known
    mparams.n_world = 1;
    mparams.rank    = 0;
    CHECK(prima_model_load_tensors_staged(model, ml, mparams) == 0, "staged tensor load failed");

    prima_model_loader_free(ml);
    llama_model_free(model);
    llama_backend_free();

    if (failures) {
        std::printf("test-prima-dist-sched: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("test-prima-dist-sched: OK\n");
    return 0;
}
