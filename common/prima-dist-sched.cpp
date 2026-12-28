#include "prima-dist-sched.h"

#include "common.h"
#include "log.h"
#include "llama.h"
#include "prima-profiler.h"
#include "../src/prima-dist-topo.h"

#if defined(USE_HIGHS)
#include "Highs.h"
#endif

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

//
// distributed auto-scheduler (upstream prima.cpp): HiGHS LP over (w, n) per rank, with a
// proportional RAM/VRAM fallback when the build has no HiGHS
//

constexpr int GIGABYTE = 1024 * 1024 * 1024;

#if defined(USE_HIGHS)
struct HiGHSException {
    int signal;
    const char * message;
};

[[noreturn]] static void highs_handler(int signal) {
    HiGHSException e{signal, "HiGHS terminated due to signal"};
    throw e;
}
#endif

template <typename T>
// what:    formats a vector for logs
// used by: scheduler logs
// does:    joins the values with commas
// returns: the string
static std::string vec_to_str(const std::vector<T> & vec) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        oss << vec[i];
        if (i < vec.size() - 1) {
            oss << ", ";
        }
    }
    oss << "]";
    return oss.str();
}

// what:    maps the GPU support of a device to a backend type
// used by: prima_model_compute_buf_size calls
// does:    checks CUDA, Metal, Vulkan and falls back to CPU
// returns: the backend type
static backend_type get_backend_type(const gpu_support & support) {
    if (support.cuda)    return BACKEND_CUDA;
    if (support.metal)   return BACKEND_METAL;
    if (support.vulkan)  return BACKEND_VULKAN;
    if (support.kompute) return BACKEND_KOMPUTE;
    if (support.gpublas) return BACKEND_GPUBLAS;
    if (support.sycl)    return BACKEND_SYCL;
    return BACKEND_CPU;
}

// a device with any usable GPU backend can run layers on the device
// what:    true when the device can run layers on a GPU backend
// used by: assign_layers_to_device
// does:    checks the GPU support of the device profile
// returns: true or false
static bool dev_has_gpu(const device_info & dev) {
    return dev.gpu_support.cuda || dev.gpu_support.metal || dev.gpu_support.vulkan;
}

// what:    solves the per-device layer and GPU layer split
// used by: common_dist_schedule_tables (drop_weak = false)
// does:    HiGHS LP over (w, n) per rank when built with HiGHS, otherwise a proportional RAM and VRAM split
// returns: true when a table was produced
static bool assign_layers_to_device(
                                uint32_t   n_world,
                       const device_info * dev_info_set,
                                uint32_t * n_layer_window,
                                uint32_t * n_gpu_layers,
                      struct llama_model * model,
       const struct llama_context_params   cparams,
                                    float   min_disk_read_speed = 0.1f) { // minimum disk I/O speed: 100 MB/s
    GGML_ASSERT(dev_info_set != nullptr);
    GGML_ASSERT(n_layer_window != nullptr);

    const uint32_t n_layer = prima_model_n_layers(model);
    std::vector<int>   w(n_world, 0);
    std::vector<int>   n(n_world, 0);
    std::vector<float> mem_budget(n_world, 0.0f);

    // model-specific constants
    const int n_embd_k_gqa = prima_model_n_embd_k_gqa(model);
    const int n_embd_v_gqa = prima_model_n_embd_v_gqa(model);
    if (n_embd_k_gqa <= 0 || n_embd_v_gqa <= 0) {
        LOG_ERR("Invalid model parameters,n_embd_k_gqa and n_embd_v_gqa cannot be less than 0");
        return false;
    }
    const int n_kv         = cparams.n_ctx;

    const int64_t b        = dev_info_set[0].model_bytes.nb_layer;
    const int64_t bo       = dev_info_set[0].model_bytes.nb_output;
    const int64_t b_prime  = b + 2 * (n_embd_k_gqa + n_embd_v_gqa) * n_kv;

#if defined(USE_HIGHS)
    GGML_ASSERT(cparams.master_priority > 0.0f && "The priority of master node cannot be negative");
    const device_info &master = dev_info_set[0];
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t bi  = dev_info_set[0].model_bytes.nb_input;

    // device-specific constants
    std::vector<float> alpha(n_world, 0.0f);
    std::vector<float> beta(n_world, 0.0f);
    std::vector<float> xi(n_world, 0.0f);
    float kappa = 0.0f;

    // -------- Compute alpha[m], beta[m], xi[m] --------
    for (uint32_t m = 0; m < n_world; ++m) {
        // alpha[m]
        const device_info & dev = dev_info_set[m];
        float t_read_ram_cpu = 0.0f;

        float t_calc_cpu = (
            master.model_flops.layer_f32_f32   / (dev.cpu_props.flops_f32_f32   * 1e9 + EPS) +
            master.model_flops.layer_f16_f32   / (dev.cpu_props.flops_f16_f32   * 1e9 + EPS) +
            master.model_flops.layer_q2k_f32   / (dev.cpu_props.flops_q2k_f32   * 1e9 + EPS) +
            master.model_flops.layer_q4k_f32   / (dev.cpu_props.flops_q4k_f32   * 1e9 + EPS) +
            master.model_flops.layer_q5k_f32   / (dev.cpu_props.flops_q5k_f32   * 1e9 + EPS) +
            master.model_flops.layer_q6k_f32   / (dev.cpu_props.flops_q6k_f32   * 1e9 + EPS) +
            master.model_flops.layer_iq2xxs_f32/ (dev.cpu_props.flops_iq2xxs_f32* 1e9 + EPS) +
            master.model_flops.layer_q50_f32   / (dev.cpu_props.flops_q50_f32   * 1e9 + EPS) +
            master.model_flops.layer_q80_f32   / (dev.cpu_props.flops_q80_f32   * 1e9 + EPS) +
            master.model_flops.layer_iq1s_f32  / (dev.cpu_props.flops_iq1s_f32  * 1e9 + EPS) +
            master.model_flops.layer_iq4nl_f32 / (dev.cpu_props.flops_iq4nl_f32 * 1e9 + EPS) +
            master.model_flops.layer_iq1m_f32  / (dev.cpu_props.flops_iq1m_f32  * 1e9 + EPS) ) * 1000; // in ms

        float t_kv_cpy_cpu = dev.memory.mem_cpy_delay; // in ms
        // t_read_ram_cpu = b_prime / (dev.memory.cpu_read_ram_bw * 1e9) * 1000; // in ms

        alpha[m] = t_calc_cpu + t_kv_cpy_cpu + t_read_ram_cpu; // in ms

        // beta[m]
        if (dev_has_gpu(dev)) {
            float t_calc_gpu     = 0.0;
            float t_kv_cpy_gpu   = 0.0;
            float t_read_ram_gpu = 0.0;

            if (dev.gpu_support.metal) {
                t_calc_gpu = (
                    master.model_flops.layer_f32_f32    / (dev.gpu_props.metal_flops_f32_f32    * 1e9 + EPS) +
                    master.model_flops.layer_f16_f32    / (dev.gpu_props.metal_flops_f16_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q2k_f32    / (dev.gpu_props.metal_flops_q2k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q4k_f32    / (dev.gpu_props.metal_flops_q4k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q5k_f32    / (dev.gpu_props.metal_flops_q5k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q6k_f32    / (dev.gpu_props.metal_flops_q6k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_iq2xxs_f32 / (dev.gpu_props.metal_flops_iq2xxs_f32 * 1e9 + EPS) +
                    master.model_flops.layer_q50_f32    / (dev.gpu_props.metal_flops_q50_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q80_f32    / (dev.gpu_props.metal_flops_q80_f32    * 1e9 + EPS) +
                    master.model_flops.layer_iq1s_f32   / (dev.gpu_props.metal_flops_iq1s_f32   * 1e9 + EPS) +
                    master.model_flops.layer_iq4nl_f32  / (dev.gpu_props.metal_flops_iq4nl_f32  * 1e9 + EPS) +
                    master.model_flops.layer_iq1m_f32   / (dev.gpu_props.metal_flops_iq1m_f32   * 1e9 + EPS) ) * 1000; // in ms

                t_kv_cpy_gpu = dev.gpu_props.metal_mem_cpy_delay; // in ms
                // t_read_ram_gpu = b_prime / (dev.gpu_props.metal_read_vram_bw * 1e9) * 1000; // in ms
            } else {
                // CUDA and Vulkan share the device-independent gpu_props.cuda_* columns: the
                // profiler measures them with whichever GPU backend is loaded here
                t_calc_gpu = (
                    master.model_flops.layer_f32_f32    / (dev.gpu_props.cuda_flops_f32_f32    * 1e9 + EPS) +
                    master.model_flops.layer_f16_f32    / (dev.gpu_props.cuda_flops_f16_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q2k_f32    / (dev.gpu_props.cuda_flops_q2k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q4k_f32    / (dev.gpu_props.cuda_flops_q4k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q5k_f32    / (dev.gpu_props.cuda_flops_q5k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q6k_f32    / (dev.gpu_props.cuda_flops_q6k_f32    * 1e9 + EPS) +
                    master.model_flops.layer_iq2xxs_f32 / (dev.gpu_props.cuda_flops_iq2xxs_f32 * 1e9 + EPS) +
                    master.model_flops.layer_q50_f32    / (dev.gpu_props.cuda_flops_q50_f32    * 1e9 + EPS) +
                    master.model_flops.layer_q80_f32    / (dev.gpu_props.cuda_flops_q80_f32    * 1e9 + EPS) +
                    master.model_flops.layer_iq1s_f32   / (dev.gpu_props.cuda_flops_iq1s_f32   * 1e9 + EPS) +
                    master.model_flops.layer_iq4nl_f32  / (dev.gpu_props.cuda_flops_iq4nl_f32  * 1e9 + EPS) +
                    master.model_flops.layer_iq1m_f32   / (dev.gpu_props.cuda_flops_iq1m_f32   * 1e9 + EPS) ) * 1000; // in ms

                t_kv_cpy_gpu = dev.gpu_props.cuda_mem_cpy_delay; // in ms
                // t_read_ram_gpu = b_prime / (dev.gpu_props.cuda_read_vram_bw * 1e9) * 1000; // in ms
            }
            beta[m] = t_calc_gpu - t_calc_cpu + t_kv_cpy_gpu - t_kv_cpy_cpu + t_read_ram_gpu - t_read_ram_cpu; // in ms
        }

        // xi[m]
        // the ram-vram and vram-ram transfer time and the communication time are less than 1 ms
        xi[m] = 0.0;
    }

    // we adopt an iterative optimization approach. Initially, $w_m$ is set proportionally
    // based on the available memory budget and $n_m$ is initialized to 0.
    for (uint32_t m = 0; m < n_world; ++m) {
        const device_info & dev = dev_info_set[m];
        GGML_ASSERT(dev.device_os != nullptr);

        bool is_macos   = strcmp(dev.device_os, "macOS") == 0;
        bool is_linux   = strcmp(dev.device_os, "Linux") == 0;
        bool is_android = strcmp(dev.device_os, "Android") == 0;
        bool is_windows = strcmp(dev.device_os, "Windows") == 0;
        GGML_ASSERT(!is_windows && "Windows is not tested yet\n");

        if ((is_macos && !dev.gpu_support.metal) || is_linux) {
            mem_budget[m] = dev.memory.available_physical;
        } else if (is_macos && dev.gpu_support.metal) {
            mem_budget[m] = dev.gpu_props.memory_free + 1e-4; // to avoid division by zero
        } else if (is_android) {
            mem_budget[m] = dev.memory.available_physical + dev.memory.used_can_swap;
        } else {
            // todo: add support for other OS such as Windows
            GGML_ASSERT(false && "Unsupported OS\n");
        }
    }

    // initialize w_m proportionally to memory budget
    float total_mem_budget = std::accumulate(mem_budget.begin(), mem_budget.end(), 0.0f);
    for (uint32_t m = 0; m < n_world; ++m) {
        w[m] = std::round(mem_budget[m] / total_mem_budget * n_layer);
    }
    // no 0 is allowed in w, it must be at least 1
    for (uint32_t m = 0; m < n_world; ++m) {
        if (w[m] == 0) {
            w[m] = 1;
            // find the maximum and decrease it by 1
            auto max_it = std::max_element(w.begin(), w.end());
            if (max_it != w.end() && *max_it > 1) {
                *max_it -= 1;
            }
        }
    }
    // adjust w[m] to ensure L mod W = 0
    int diff = n_layer - std::accumulate(w.begin(), w.end(), 0);
    auto device = (diff > 0) ? std::max_element(mem_budget.begin(), mem_budget.end())
                             : std::min_element(mem_budget.begin(), mem_budget.end());
    w[std::distance(mem_budget.begin(), device)] += diff;
    // initialize n_m to w_m (if there is GPU), assume all layers can run on GPU
    for (uint32_t m = 0; m < n_world; ++m) {
        if (dev_has_gpu(dev_info_set[m])) {
            n[m] = w[m];
        } else {
            n[m] = 0;
        }
    }

    // stores the actual read bandwidth (GB/s) for each device
    std::vector<float> disk_speed(n_world, 0.0f);
    for (uint32_t m = 0; m < n_world; ++m) {
        const device_info & dev = dev_info_set[m];
        GGML_ASSERT(dev.device_os != nullptr);
        bool is_linux = strcmp(dev.device_os, "Linux") == 0;

        if (is_linux) {
            disk_speed[m] = dev.disk.read_seq_bw;
        } else {
            disk_speed[m] = dev.disk.read_rnd_bw;
        }
    }

    // helper function to find valid factors for a given n_layers
    auto find_factors = [&](int n_layers) {
        std::vector<int> factors;
        for (int k = 1; k <= n_layers / 2; ++k) {
            if (n_layers % k == 0) {
                factors.push_back(k);
            }
        }
        return factors;
    };

    // get valid factors
    std::vector<int> valid_k = cparams.n_cycles > 0 ? std::vector<int>{static_cast<int>(cparams.n_cycles)} : find_factors(n_layer);

    // assign devices to sets M1, M2, M3, and M4
    // M1: devices running on macOS without Metal, and with insufficient memory
    // M2: devices running on macOS with Metal and insufficient memory
    // M3: devices running on Linux or Android and with insufficient memory
    // M4: devices with sufficient memory or very slow disk I/O (slower than min_disk_io_speed)
    std::vector<uint32_t> M1, M2, M3, M4, M1_prev, M2_prev, M3_prev, M4_prev;
    std::vector<bool> M4_force(n_world, false);
    std::vector<int64_t> c_cpu(n_world, 0), c_gpu(n_world, 0);

    // helper function to check if a device is in a specific set
    auto in_set = [&](uint32_t m, const std::vector<uint32_t> & M) {
        return (std::find(M.begin(), M.end(), m) != M.end());
    };

    auto assign_sets = [&](int k) -> bool {
        M1.clear(), M2.clear(), M3.clear(), M4.clear();

        for (uint32_t m = 0; m < n_world; ++m) {
            const device_info & dev = dev_info_set[m];

            GGML_ASSERT(dev.device_os != nullptr);
            bool is_macos   = strcmp(dev.device_os, "macOS") == 0;
            bool is_linux   = strcmp(dev.device_os, "Linux") == 0;
            bool is_android = strcmp(dev.device_os, "Android") == 0;
            bool is_windows = strcmp(dev.device_os, "Windows") == 0;
            GGML_ASSERT(!is_windows && "Windows is not tested yet\n");

            prima_model_compute_buf_size(&c_cpu[m], &c_gpu[m], model, cparams, get_backend_type(dev.gpu_support), m, dev_info_set[0].model_bytes, w[m] > n[m], n[m] > 0);

            int  l_m          = w[m] * k;  // total number of layers assigned to device m
            int  l_m_gpu      = n[m] * k;  // number of layers assigned to device m that run on GPU
            bool condition1   = l_m * b + (bi / n_vocab + bo) * int(m == 0) + 2 * (n_embd_k_gqa + n_embd_v_gqa) * n_kv * l_m + c_cpu[m] > mem_budget[m] * GIGABYTE;
            bool condition2   = l_m * b + (bi / n_vocab + bo) * int(m == 0) + 2 * (n_embd_k_gqa + n_embd_v_gqa) * n_kv * l_m + c_cpu[m] + c_gpu[m] > mem_budget[m] * GIGABYTE;
            bool condition3   = (l_m - l_m_gpu) * b_prime + (bi / n_vocab + bo) * int(m == 0) + c_cpu[m] > mem_budget[m] * GIGABYTE;
            bool is_slow_disk = disk_speed[m] < min_disk_read_speed;

            if (M4_force[m] || is_slow_disk) {
                M4.push_back(m); // case 4: devices with very slow disk or force to be in M4
            } else if (is_macos && !dev.gpu_support.metal && condition1) {
                M1.push_back(m); // case 1: macOS without Metal, and with insufficient memory
            } else if (is_macos && dev.gpu_support.metal && condition2) {
                M2.push_back(m); // case 2: macOS with Metal, and with insufficient memory
            } else if ((is_linux || is_android) && condition3) {
                M3.push_back(m); // case 3: Linux with insufficient memory
            } else {
                M4.push_back(m); // case 4: devices with sufficient memory
            }
        }

        // check whether the sets are changed
        bool sets_changed = (M1 != M1_prev || M2 != M2_prev || M3 != M3_prev || M4 != M4_prev);

        // update the previous sets
        M1_prev = M1, M2_prev = M2, M3_prev = M3, M4_prev = M4;

        return sets_changed;
    };

    std::vector<double> final_solution, rollback_solution;
    int final_k = -1, rollback_k = -1;

    // iterative optimization to find a valid set assignment (M1, M2, M3, M4)
    while (true) {
        int W = std::accumulate(w.begin(), w.end(), 0);
        int cur_k = (int)n_layer / W;

        if (W <= 1 || (int)n_layer % W != 0) {
            LOG_INF("Constraint: L = k * W must hold, but W = %d, L = %d\n", W, n_layer);
            fflush(stdout);
            fflush(stderr);
            return false;
        }

        if (!assign_sets(cur_k)) break;

        LOG_INF("Set assignment: M1: %s, M2: %s, M3: %s, M4: %s\n",
                vec_to_str(M1).c_str(), vec_to_str(M2).c_str(), vec_to_str(M3).c_str(), vec_to_str(M4).c_str());

        // update kappa
        for (uint32_t m = 0; m < n_world; ++m) {
            const device_info & dev = dev_info_set[m];
            GGML_ASSERT(dev.device_os != nullptr);
            bool is_android = strcmp(dev.device_os, "Android") == 0;

            if (m == 0) {
                kappa = (
                    dev.model_flops.layer_f32_f32    / (dev.cpu_props.flops_f32_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_f16_f32    / (dev.cpu_props.flops_f16_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_q2k_f32    / (dev.cpu_props.flops_q2k_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_q4k_f32    / (dev.cpu_props.flops_q4k_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_q5k_f32    / (dev.cpu_props.flops_q5k_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_q6k_f32    / (dev.cpu_props.flops_q6k_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_iq2xxs_f32 / (dev.cpu_props.flops_iq2xxs_f32 * 1e9 + EPS) +
                    dev.model_flops.layer_q50_f32    / (dev.cpu_props.flops_q50_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_q80_f32    / (dev.cpu_props.flops_q80_f32    * 1e9 + EPS) +
                    dev.model_flops.layer_iq1s_f32   / (dev.cpu_props.flops_iq1s_f32   * 1e9 + EPS) +
                    dev.model_flops.layer_iq4nl_f32  / (dev.cpu_props.flops_iq4nl_f32  * 1e9 + EPS) +
                    dev.model_flops.layer_iq1m_f32   / (dev.cpu_props.flops_iq1m_f32   * 1e9 + EPS) ) * 1000; // in ms
                // kappa += (bi / n_vocab + bo) / (dev.memory.cpu_read_ram_bw * 1e9) * 1000; // in ms

                kappa += (bi / n_vocab) / (disk_speed[m] * 1e9) * 1000; // in ms
                if (!in_set(m, M4)) {
                    kappa += bo / (disk_speed[m] * 1e9) * 1000; // in ms
                }
            }

            if (in_set(m, M1) || in_set(m, M3)) {
                kappa += (c_cpu[m] - dev.memory.available_physical * GIGABYTE - dev.memory.used_can_swap * GIGABYTE * int(is_android)) / (disk_speed[m] * 1e9) * 1000; // in ms
            }
        }

        std::vector<int> dev_gpu(n_world, 0);
        for (uint32_t m = 0; m < n_world; ++m) {
            if (dev_has_gpu(dev_info_set[m])) {
                dev_gpu[m] = 1;
            }
        }

        // -------------------------------------------------------------
        // Construct vectors va, vb, vc
        // -------------------------------------------------------------
        std::vector<float> vec_a(n_world, 0.0f), vec_b(n_world, 0.0f), vec_c(n_world, 0.0f);

        for (uint32_t m = 0; m < n_world; ++m) {
            if (in_set(m, M1)) {
                vec_a[m] = alpha[m] + b_prime / (disk_speed[m] * 1e9) * 1000; // in ms
            } else if (in_set(m, M2)) {
                vec_a[m] = alpha[m] + b / (disk_speed[m] * 1e9) * 1000; // in ms
                vec_b[m] = beta[m];
            } else if (in_set(m, M3)) {
                vec_a[m] = alpha[m] + b_prime / (disk_speed[m] * 1e9) * 1000; // in ms
                if (dev_gpu[m]) vec_b[m] = beta[m] - b_prime / (disk_speed[m] * 1e9) * 1000; // in ms
            } else {
                vec_a[m] = alpha[m];
                if (dev_gpu[m]) vec_b[m] = beta[m];
            }
            vec_c[m] = xi[m];
        }

        // -------------------------------------------------------------
        // Construct vectors vz, vz_gpu
        // -------------------------------------------------------------
        std::vector<float> vec_z(n_world, 0.0f), vec_z_gpu(n_world, 0.0f);

        for (uint32_t m = 0; m < n_world; ++m) {
            const device_info & dev = dev_info_set[m];

            GGML_ASSERT(dev.device_os != nullptr);
            bool is_macos   = strcmp(dev.device_os, "macOS") == 0;
            bool is_android = strcmp(dev.device_os, "Android") == 0;
            bool is_windows = strcmp(dev.device_os, "Windows") == 0;
            GGML_ASSERT(!is_windows && "Windows is not tested yet\n");

            int64_t b_cio = (bi / n_vocab + bo) * int(m == 0) + c_cpu[m];

            if (in_set(m, M1)) {
                vec_z[m] = (double)(dev.memory.available_physical * GIGABYTE - b_cio) / (double)(n_layer * b_prime);
            } else if (in_set(m, M2)) {
                vec_z[m] = (double)(dev.gpu_props.memory_free * GIGABYTE - b_cio - c_gpu[m]) / (double)(n_layer * b_prime);
            } else if (in_set(m, M3)) {
                vec_z[m] = (double)(dev.memory.available_physical * GIGABYTE + dev.memory.used_can_swap * GIGABYTE * int(is_android) - b_cio) / (double)(n_layer * b_prime);
            } else {
                if (is_macos && !dev.gpu_support.metal) {
                    vec_z[m] = - (double)(dev.memory.available_physical * GIGABYTE - b_cio) / (double)(n_layer * b_prime);
                } else if (is_macos && dev.gpu_support.metal) {
                    vec_z[m] = - (double)(dev.gpu_props.memory_free * GIGABYTE - b_cio - c_gpu[m]) / (double)(n_layer * b_prime);
                } else {
                    vec_z[m] = - (double)((dev.memory.available_physical + dev.memory.used_can_swap * int(is_android)) * GIGABYTE - b_cio) / (double)(n_layer * b_prime);
                }
            }

            if (dev_gpu[m]) {
                vec_z_gpu[m] = (double)(dev.gpu_props.memory_free * GIGABYTE - c_gpu[m]) / (double)(n_layer * b_prime);
                if (dev.gpu_support.metal && m == 0 && cparams.keep_out_in_metal) {
                    vec_z_gpu[m] -= (double)bo / (double)(n_layer * b_prime);
                }
                vec_z_gpu[m] = std::max(vec_z_gpu[m], 0.0f);
            }
        }

        // -------------------------------------------------------------
        // Build and solve the optimization model
        // -------------------------------------------------------------
        double best_objective = 1.0e30;
        std::vector<double> best_solution;
        int best_k = -1;

        // iterate over all possible values of k to find the best solution
        for (int k : valid_k) {
            GGML_ASSERT(n_layer % k == 0 && "Constraint: L = k * W must hold\n");
            int W = n_layer / k;

            HighsModel lp_model;

            // define the number of decision variables and constraints
            lp_model.lp_.num_col_ = n_world * 2; // number of decision variables
            lp_model.lp_.num_row_ = 1 + 3 * n_world; // number of constraints

            // define the objective: k * sum(a[m] * w[m] + b[m] * n[m]) + kappa + k * sum(c[m])
            lp_model.lp_.sense_  = ObjSense::kMinimize;
            lp_model.lp_.offset_ = k * std::accumulate(vec_c.begin(), vec_c.end(), 0.0f) + kappa;
            lp_model.lp_.col_cost_.clear();
            std::copy(vec_a.begin(), vec_a.end(), std::back_inserter(lp_model.lp_.col_cost_));
            std::copy(vec_b.begin(), vec_b.end(), std::back_inserter(lp_model.lp_.col_cost_));
            std::transform(
                lp_model.lp_.col_cost_.begin(),
                lp_model.lp_.col_cost_.end(),
                lp_model.lp_.col_cost_.begin(), [k](double cost) {
                    return cost * k;
                }
            );
            // apply priority to the head device
            lp_model.lp_.col_cost_[0] *= 1.0 / cparams.master_priority;

            // define the variable bounds
            lp_model.lp_.col_lower_ = std::vector<double>(n_world * 2, 0.0);
            std::fill(lp_model.lp_.col_lower_.begin(), lp_model.lp_.col_lower_.begin() + n_world, 1.0);
            lp_model.lp_.col_upper_ = std::vector<double>(n_world * 2, n_layer);

            // define the constraint bounds
            int constraint_idx = 0;
            lp_model.lp_.row_lower_ = std::vector<double>(lp_model.lp_.num_row_, -1.0e30); // initialize to a large negative value
            lp_model.lp_.row_upper_ = std::vector<double>(lp_model.lp_.num_row_,  1.0e30); // initialize to a large positive value

            // constraint bound 1: sum(w[m]) = W
            lp_model.lp_.row_lower_[constraint_idx] = {(double)W};
            lp_model.lp_.row_upper_[constraint_idx] = {(double)W};
            constraint_idx++;

            // constraint bound 2: n[m] <= w[m], m = 1, 2, ..., n_world
            std::fill_n(lp_model.lp_.row_upper_.begin() + constraint_idx, n_world, 0.0); // constraint: -w[m] + n[m] <= 0.0
            constraint_idx += n_world;

            // constraint bound 3: RAM constraint for each device
            for (uint32_t m = 0; m < n_world; ++m) {
                lp_model.lp_.row_upper_[constraint_idx + m] = -W * vec_z[m];
            }
            constraint_idx += n_world;

            // constraint bound 4: CUDA/shared memory constraint for CUDA/Metal devices
            for (uint32_t m = 0; m < n_world; ++m) {
                double upper_bound = W * vec_z_gpu[m];
                lp_model.lp_.row_upper_[constraint_idx] = std::max(upper_bound, 0.0);
                constraint_idx++;
            }

            // define the constraint matrix
            const int n_rows = lp_model.lp_.num_row_;
            const int n_cols = lp_model.lp_.num_col_;
            std::vector<std::vector<double>> A(n_rows, std::vector<double>(n_cols, 0.0));
            constraint_idx = 0;

            // constraint coefficients 1: sum(w[m]) = W
            std::fill_n(A[constraint_idx].begin(), n_world, 1.0);
            constraint_idx++;

            // constraint coefficients 2: n[m] <= w[m], m = 1, 2, ..., n_world
            for (uint32_t m = 0; m < n_world; ++m) {
                A[constraint_idx + m][m] = -1.0; // coefficient for w[m]
                A[constraint_idx + m][m + n_world] = 1.0; // coefficient for n[m]
            }
            constraint_idx += n_world;

            // constraint coefficients 3: RAM constraint for each device
            for (uint32_t m = 0; m < n_world; ++m) {
                const device_info & dev = dev_info_set[m];
                GGML_ASSERT(dev.device_os != nullptr);
                bool is_macos = strcmp(dev.device_os, "macOS") == 0;
                int cons_row = constraint_idx + m;

                if (in_set(m, M1) || in_set(m, M2)) { // in sets M1 and M2
                    A[cons_row][m] = -1.0; // coefficient for w[m]
                } else if (in_set(m, M3)) { // in set M3
                    A[cons_row][m] = -1.0; // coefficient for w[m]
                    if (dev_gpu[m]) {
                        A[cons_row][m + n_world] = 1.0; // coefficient for n[m]
                    }
                } else { // in set M4
                    A[cons_row][m] = 1.0; // coefficient for w[m]
                    if (!is_macos && dev_gpu[m]) {
                        A[cons_row][m + n_world] = -1.0; // coefficient for n[m]
                    }
                }
            }
            constraint_idx += n_world;

            // constraint coefficients 4: CUDA/shared memory constraint for CUDA/Metal devices
            for (uint32_t m = 0; m < n_world; ++m) {
                A[constraint_idx][m + n_world] = 1.0; // coefficient for n[m]
                constraint_idx++;
            }

            // translate the constraint matrix A into the LP model
            lp_model.lp_.a_matrix_.format_ = MatrixFormat::kColwise;
            lp_model.lp_.a_matrix_.start_.resize(n_cols + 1);
            lp_model.lp_.a_matrix_.index_.clear();
            lp_model.lp_.a_matrix_.value_.clear();

            int nnz_count = 0; // number of non-zero elements
            for (int j = 0; j < n_cols; ++j) {
                lp_model.lp_.a_matrix_.start_[j] = nnz_count;
                for (int i = 0; i < n_rows; ++i) {
                    if (A[i][j] != 0.0) {
                        lp_model.lp_.a_matrix_.index_.push_back(i);
                        lp_model.lp_.a_matrix_.value_.push_back(A[i][j]);
                        nnz_count++;
                    }
                }
            }
            lp_model.lp_.a_matrix_.start_[n_cols] = nnz_count;

            // integer constraints
            lp_model.lp_.integrality_ = std::vector<HighsVarType>(n_world * 2, HighsVarType::kInteger);

            // solve the optimization problem
            Highs highs;
            highs.setOptionValue("log_to_console", false); // disable logging

            HighsStatus return_status = highs.passModel(lp_model);
            GGML_ASSERT(return_status == HighsStatus::kOk && "Failed to pass model\n");

            // run the solver; the SIGABRT hook only lives for this call, a later abort elsewhere
            // in the process must not be turned into an uncaught exception
            bool solver_ok = true;
            const auto prev_abrt = std::signal(SIGABRT, highs_handler);
            try {
                return_status = highs.run();
            } catch (const HiGHSException &) {
                solver_ok = false;
            }
            std::signal(SIGABRT, prev_abrt);

            if (!solver_ok) {
                LOG_INF("Failed to run the solver when k = %d: unknown exception\n", k);
                continue;
            }
            GGML_ASSERT(return_status == HighsStatus::kOk && "Failed to run the solver\n");

            // get the solution
            const HighsModelStatus & model_status = highs.getModelStatus();

            if (model_status != HighsModelStatus::kOptimal) {
                bool is_all_in_M4 = true;
                for (uint32_t m = 0; m < n_world; ++m) {
                    if (!in_set(m, M4)) {
                        is_all_in_M4 = false;
                        break;
                    }
                }
                if (!is_all_in_M4) continue;
            }

            // record the best solution
            const HighsSolution& solution = highs.getSolution();
            double objective_value = highs.getInfo().objective_function_value;

            if (solution.value_valid) {
                if (objective_value < best_objective) {
                    best_objective = objective_value;
                    best_k = k;
                    best_solution = solution.col_value;
                }
                LOG_INF("k = %2d, obj = %7.1f, solution: %s | best_k = %2d, best_obj = %7.1f, best_solution: %s\n",
                    k, objective_value, vec_to_str(solution.col_value).c_str(), best_k, best_objective, vec_to_str(best_solution).c_str());
            }
        }

        if (best_solution.empty()) {
            LOG_INF("No feasible solution found for this set assignment, rolling back to previous sets.\n");

            final_solution = rollback_solution;
            final_k = rollback_k;

            if (final_solution.size() != n_world * 2) {
                return false;
            }

            // update w[m] and n[m]
            std::copy(final_solution.begin(), final_solution.begin() + n_world, w.begin());
            std::copy(final_solution.begin() + n_world, final_solution.end(), n.begin());

            break;
        } else {
            rollback_solution = best_solution;
            rollback_k = best_k;
        }

        // check the solution
        bool has_free_gpu_memory = false, has_gpu_overload = false, has_cpu_overload = false, has_weak_device = false;
        for (uint32_t m = 0; m < n_world; ++m) {
            uint32_t w_m = best_solution[m], n_m = best_solution[m + n_world];

            if (w_m == 1 && n_m == 0) {
                // if the device is weak
                has_weak_device = true;
                LOG_INF("Device %d is weak, need to be removed: w_m = %d, n_m = %d\n", m, w_m, n_m);
            }

            if (dev_gpu[m]) {
                if (n_m < static_cast<uint32_t>(std::floor(W * vec_z_gpu[m]))) {
                    // if there is still free GPU memory
                    has_free_gpu_memory = true;
                    LOG_INF("Device %d still has free GPU memory: w_m = %d, n_m = %d, W * vec_z_gpu[m]) = %d\n",
                        m, w_m, n_m, static_cast<uint32_t>(std::floor(W * vec_z_gpu[m])));
                }
                if (w_m > n_m) {
                    // if layers are offloaded to CPU
                    has_gpu_overload = true;
                    LOG_INF("Device %d has GPU overload: w_m = %d, n_m = %d\n", m, w_m, n_m);
                }
            } else if (!in_set(m, M4)) {
                // if the CPU is overloaded
                has_cpu_overload = true;
                LOG_INF("Device %d has CPU overload.\n", m);
            }
        }

        if (!has_weak_device && has_free_gpu_memory && (has_gpu_overload || has_cpu_overload)) {
            int worst_device = -1;
            float worst_speed = std::numeric_limits<float>::max();

            // find the device with slowest disk speed but was not in M4 yet
            for (uint32_t m = 0; m < n_world; ++m) {
                if (!in_set(m, M4) && disk_speed[m] < worst_speed) {
                    worst_speed = disk_speed[m];
                    worst_device = m;
                }
            }

            if (worst_device != -1) {
                M4_force[worst_device] = true;
                LOG_INF("Forcing device %d (disk speed %.2f GB/s) into M4\n", worst_device, worst_speed);
                continue;
            }

            // every device is already in M4: nothing left to force, accept this allocation.
            // without this the loop may exit through assign_sets() with final_solution still empty
            LOG_INF("Infeasible solution detected but no device can be forced into M4, accepting the current allocation\n");
        }

        // update w[m] and n[m]
        GGML_ASSERT(best_solution.size() == n_world * 2 && "Invalid solution\n");
        std::copy(best_solution.begin(), best_solution.begin() + n_world, w.begin());
        std::copy(best_solution.begin() + n_world, best_solution.end(), n.begin());

        bool solution_unchanged = (final_solution == best_solution);

        // update the global best solution
        final_k = best_k;
        final_solution = best_solution;

        if (solution_unchanged) break;
    }

    if (final_solution.size() != n_world * 2) {
        LOG_WRN("%s: the LP produced no allocation for %u devices\n", __func__, n_world);
        return false;
    }

    LOG_INF("\n----- Allocation Strategy (by HiGHS) -----\n");
    LOG_INF("\nParameters:\n");
    LOG_INF("  - k = %d\n", final_k);
    LOG_INF("  - W = %d\n", final_k > 0 ? n_layer / final_k : 0);
    for (uint32_t m = 0; m < n_world; ++m) {
        const char * device_name = dev_info_set[m].device_name;
        GGML_ASSERT(final_solution[m] == w[m] && final_solution[m + n_world] == n[m]);
        LOG_INF("\n%s:\n", device_name);
        LOG_INF("  - Device Index   : %d\n", m);
        LOG_INF("  - Assignment Set : %s\n", in_set(m, M1) ? "M1" : in_set(m, M2) ? "M2" : in_set(m, M3) ? "M3" : "M4");
        LOG_INF("  - N Layer Window : %d\n", w[m]);
        LOG_INF("  - N GPU Layers   : %d\n", n[m]);
    }
    LOG_INF("\n");

    // copy value from w and n to n_layer_window and n_gpu_layers, respectively
    std::copy(w.begin(), w.end(), n_layer_window);
    std::copy(n.begin(), n.end(), n_gpu_layers);

#else
    (void)min_disk_read_speed;
    (void)model;
    (void)cparams;
    (void)n_embd_k_gqa;
    (void)n_embd_v_gqa;

    // the proportional split only decides the GPU layers of ranks that have a GPU
    std::fill_n(n_gpu_layers, n_world, 0u);

    // assign layers according to RAM/VRAM
    for (uint32_t m = 0; m < n_world; ++m) {
        const device_info & dev = dev_info_set[m];
        if (dev_has_gpu(dev)) {
            mem_budget[m] = dev.gpu_props.memory_free;
        } else {
            mem_budget[m] = dev.memory.available_physical;
        }
    }

    // initialize w_m proportionally to memory budget and n_m to 0
    float total_mem_budget = std::accumulate(mem_budget.begin(), mem_budget.end(), 0.0f);
    for (uint32_t m = 0; m < n_world; ++m) {
        w[m] = std::round(mem_budget[m] / total_mem_budget * n_layer);
    }
    // no 0 is allowed in w, it must be at least 1
    for (uint32_t m = 0; m < n_world; ++m) {
        if (w[m] == 0) {
            w[m] = 1;
            // find the maximum and decrease it by 1
            auto max_it = std::max_element(w.begin(), w.end());
            if (max_it != w.end() && *max_it > 1) {
                *max_it -= 1;
            }
        }
    }
    // adjust w[m] to ensure L mod W = 0
    int diff = n_layer - std::accumulate(w.begin(), w.end(), 0);
    auto device = (diff > 0) ? std::max_element(mem_budget.begin(), mem_budget.end())
                            : std::min_element(mem_budget.begin(), mem_budget.end());
    w[std::distance(mem_budget.begin(), device)] += diff;

    std::copy(w.begin(), w.end(), n_layer_window);

    std::vector<int64_t> c_cpu(n_world, 0), c_gpu(n_world, 0);

    for (uint32_t m = 0; m < n_world; ++m) {
        const device_info & dev = dev_info_set[m];
        prima_model_compute_buf_size(&c_cpu[m], &c_gpu[m], model, cparams, get_backend_type(dev.gpu_support), m, dev_info_set[0].model_bytes, false, true);

        if (dev_has_gpu(dev)) {
            int64_t required_mem = w[m] * b_prime;
            int64_t available_mem = dev.gpu_props.memory_free * GIGABYTE - c_gpu[m];
            if (dev.gpu_support.metal && m == 0 && cparams.keep_out_in_metal) {
                available_mem -= bo;
            }

            if (required_mem <= available_mem) {
                n_gpu_layers[m] = w[m];
            } else {
                n_gpu_layers[m] = available_mem / b_prime;
            }
        }
    }

    LOG_INF("\n----- Allocation Strategy (proportional) -----\n");
    for (uint32_t m = 0; m < n_world; ++m) {
        LOG_INF("%s: window = %u, gpu layers = %u\n", dev_info_set[m].device_name, n_layer_window[m], n_gpu_layers[m]);
    }

#endif

    return true;
}

// what:    solves the split and drops weak devices
// used by: common_dist_schedule_tables (drop_weak = true)
// does:    runs assign_layers_to_device, removes ranks that get no layers, plans the topology with plan_topology
// returns: true when the table is valid
static bool assign_layers_and_select_devices(
                                uint32_t   n_world,
                std::vector<device_info>   dev_infos,
                                uint32_t * n_layer_window,
                                uint32_t * n_gpu_layers,
                      struct llama_model * model,
       const struct llama_context_params   cparams) {
    memset(n_layer_window, 0, n_world * sizeof(uint32_t));
    memset(n_gpu_layers,   0, n_world * sizeof(uint32_t));

    std::vector<device_info> dev_infos_temp = dev_infos;
    std::vector<uint32_t> n_layer_windows_temp, n_gpu_layers_temp;

    while (n_world > 0) {
        std::vector<device_info> dev_infos_ = dev_infos_temp;
        std::vector<uint32_t> n_layer_windows_(n_world, 0), n_gpu_layers_(n_world, 0);

        if (!assign_layers_to_device(n_world, dev_infos_.data(),
                                     n_layer_windows_.data(), n_gpu_layers_.data(), model, cparams)) {
            return false;
        }

        dev_infos_temp.clear();
        n_layer_windows_temp.clear();
        n_gpu_layers_temp.clear();

        for (uint32_t i = 0; i < n_world; i++) {
            if (n_layer_windows_[i] > 1 || i == 0 ) {
                dev_infos_temp.push_back(dev_infos_[i]);
                n_layer_windows_temp.push_back(n_layer_windows_[i]);
                n_gpu_layers_temp.push_back(n_gpu_layers_[i]);
            } else {
                // remove this device
                LOG_INF("Remove device %s (rank %d) with only %d layer assigned.\n",
                        dev_infos_[i].device_name, dev_infos_[i].rank, n_layer_windows_[i]);
            }
        }

        if(dev_infos_temp.size() == n_world) {
            // no device be removed
            break;
        }

        n_world = dev_infos_temp.size();

        LOG_INF("Reassign layers to the remaining %d device(s).\n\n", n_world);
    }

    uint32_t i = 0 , j = 0;
    while (j < n_world) {
        if (dev_infos[i].rank == dev_infos_temp[j].rank) {
            n_layer_window[i] = n_layer_windows_temp[j];
            n_gpu_layers[i]   = n_gpu_layers_temp[j];
            j++;
        } else {
            n_layer_window[i] = 0;
            n_gpu_layers[i] = 0;
        }
        i++;
    }

    return true;
}

// what:    per-rank layer windows and GPU layers from the device profiles
// used by: tests, common_dist_auto_schedule
// does:    dispatches to assign_layers_to_device or assign_layers_and_select_devices
// returns: true when the tables are filled
bool common_dist_schedule_tables(uint32_t n_world, const std::vector<device_info> & dev_infos,
                                 uint32_t * n_layer_window, uint32_t * n_gpu_layers,
                                 struct llama_model * model, const struct llama_context_params cparams,
                                 bool drop_weak) {
    return drop_weak
        ? assign_layers_and_select_devices(n_world, dev_infos, n_layer_window, n_gpu_layers, model, cparams)
        : assign_layers_to_device       (n_world, dev_infos.data(), n_layer_window, n_gpu_layers, model, cparams);
}

// what:    true when the build has the HiGHS LP scheduler
// used by: common_dist_auto_schedule, tests
// does:    reports the USE_HIGHS build option
// returns: true with HiGHS, false otherwise
bool common_dist_scheduler_has_lp(void) {
#if defined(USE_HIGHS)
    return true;
#else
    return false;
#endif
}

// what:    serves the ring on a worker rank until stop
// used by: tools/server/server.cpp, tools/completion (rank > 0)
// does:    runs llama_decode in the serve loop; optionally installs SIGINT/SIGTERM handlers that stop the ring
// returns: no value; returns after the ring stopped
void common_dist_serve_worker(llama_context * ctx, bool handle_signals) {
    static std::atomic<bool> g_stop{ false };
    g_stop.store(false);

    auto handler = [](int) { g_stop.store(true); };

    void (*prev_int)(int)  = nullptr;
    void (*prev_term)(int) = nullptr;

    if (handle_signals) {
        prev_int  = std::signal(SIGINT, handler);
        prev_term = std::signal(SIGTERM, handler);
    }

    std::thread waiter([&g_stop, ctx] {
        while (!g_stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        prima_dist_stop(ctx);
    });

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);

    g_stop.store(true);
    waiter.join();

    if (handle_signals) {
        std::signal(SIGINT, prev_int);
        std::signal(SIGTERM, prev_term);
    }
}

// what:    loads metadata of a (split) model for the staged load
// used by: common_init_from_params (distributed)
// does:    one path or a split list, forwards to the prima metadata loaders
// returns: the model or nullptr
struct llama_model * common_model_load_metadata(const std::vector<std::string> & paths, const struct llama_model_params & mparams,
                                                struct llama_model_loader ** ml) {
    if (paths.size() == 1) {
        return prima_model_load_metadata(paths[0].c_str(), mparams, ml);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return prima_model_load_metadata_from_splits(c_paths.data(), c_paths.size(), mparams, ml);
}

// distributed auto-schedule (upstream prima.cpp): every rank profiles its device against the
// metadata-only model, the master collects the profiles over the ring, solves the LP for
// (layers, gpu layers) per rank and sends the table back. returns false when no table was
// produced, in which case every rank falls back to the proportional speed negotiation
// what:    distributed auto-schedule: profiles the device, collects the profiles, solves and broadcasts the table
// used by: common_init_from_params when world > 1 and no -lw is given
// does:    every rank profiles its device on the metadata model, the master gathers the profiles over the ring, solves the table, broadcasts it, and each rank fills cparams
// returns: false when no table was produced; the caller then falls back to the proportional negotiation
// notes:   TODO: without HiGHS the proportional fallback builds no cycle table; -k > 1 is refused
bool common_dist_auto_schedule(common_params & params, struct llama_model * model,
                                      struct llama_model_loader * ml,
                                      struct llama_model_params & mparams, struct llama_context_params & cparams,
                                      dist_role & role_out) {
    const uint32_t n_world = cparams.n_world;
    const uint32_t rank    = cparams.rank;

    role_out = dist_role::WORKER;

    struct llama_context_params sched = cparams;
    if (sched.n_ctx == 0) {
        sched.n_ctx = (uint32_t) llama_model_n_ctx_train(model);
    }

    COM_INF("%s: scheduler = %s\n", __func__, common_dist_scheduler_has_lp() ? "HiGHS LP" : "proportional");

    if (!common_dist_scheduler_has_lp() && cparams.n_cycles > 1) {
        // the proportional split has no cycle table; the caller refuses -k like the speed fallback
        return false;
    }

    device_info dev_info;
    dev_info.rank    = rank;
    dev_info.next_ip = params.next_node_ip.c_str();

    prima_profile_device(&dev_info, model, ml, params.gpu_mem, params.n_predict, (int) sched.n_ctx,
                         params.cpuparams.n_threads, sched.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED);

    char *   blob      = nullptr;
    size_t   blob_size = serialize(&dev_info, &blob);
    if (blob_size == 0) {
        free(blob);
        COM_ERR("%s: failed to serialize the device profile\n", __func__);
        return false;
    }

    uint8_t * blobs[LLAMA_MAX_WORLD] = {};
    size_t    sizes[LLAMA_MAX_WORLD] = {};

    prima_dist_gather_device_info(&sched, (const uint8_t *) blob, blob_size, blobs, sizes);
    free(blob);

    uint32_t n_layer_window[LLAMA_MAX_WORLD] = {};
    uint32_t n_gpu_layers[LLAMA_MAX_WORLD]   = {};

    if (rank == 0) {
        std::vector<device_info> dev_info_set(n_world);
        bool ok = true;

        for (uint32_t r = 0; r < n_world; ++r) {
            if (deserialize((const char *) blobs[r], &dev_info_set[r]) == 0 || dev_info_set[r].rank != r) {
                ok = false;
            }
            free(blobs[r]);
            blobs[r] = nullptr;
        }

        if (ok) {
            device_print_props(dev_info_set.data(), n_world, model, sched);
            ok = assign_layers_and_select_devices(n_world, dev_info_set, n_layer_window, n_gpu_layers, model, sched);
        }

        if (!ok) {
            // an empty table tells the other ranks to run the fallback negotiation
            COM_WRN("%s: the LP found no feasible allocation, falling back to the proportional split\n", __func__);
            std::fill(std::begin(n_layer_window), std::end(n_layer_window), 0u);
            std::fill(std::begin(n_gpu_layers),   std::end(n_gpu_layers),   0u);
        }
    } else {
        for (uint32_t r = 0; r < n_world; ++r) {
            free(blobs[r]);
            blobs[r] = nullptr;
        }
    }

    prima_dist_bcast_layer_setup(&sched, n_layer_window, n_gpu_layers);

    uint32_t sum = 0;
    for (uint32_t r = 0; r < n_world; ++r) {
        sum += sched.n_layer_window[r];
    }
    const uint32_t n_layer = prima_model_n_layers(model);
    if (sum == 0 || n_layer % sum != 0) {
        return false;
    }

    // weak ranks leave the compute ring (F6): they relay the frames of the original ring, the rest
    // compute over a compact ring. the table is the same on every rank, so the roles agree
    const dist_topo topo = plan_topology(n_world, sched.n_layer_window, nullptr);
    if (!topo.ok) {
        COM_WRN("%s: the LP table has no master window, falling back to the proportional split\n", __func__);
        return false;
    }

    for (uint32_t r = 0; r < n_world; ++r) {
        if (topo.role[r] != dist_role::WORKER) {
            COM_INF("%s: rank %u is removed from the compute ring (%s)\n", __func__, r,
                    topo.role[r] == dist_role::FORWARDER ? "forwarder" : "exit");
        }
    }

    role_out = topo.role[rank];
    if (role_out != dist_role::WORKER) {
        return true;
    }

    // -ngl set by the user caps the LP result, 'all' keeps the whole window on the GPU
    if (params.n_gpu_layers > 0) {
        sched.n_gpu_layers = std::min(sched.n_gpu_layers, (uint32_t) params.n_gpu_layers);
    } else if (params.n_gpu_layers <= -2) {
        sched.n_gpu_layers = sched.n_layer_window[rank];
    }
    sched.n_gpu_layers = std::min(sched.n_gpu_layers, sched.n_layer_window[rank]);

    // compact compute ring: a lone master (every other rank removed) runs the whole model locally
    // and needs no ring; otherwise the socket ring keeps the original ranks through orig_*
    uint32_t compact_window[LLAMA_MAX_WORLD] = {};
    uint32_t compact_rank  = 0;
    uint32_t compact_world = topo.n_world;

    if (topo.n_world > 1) {
        for (uint32_t c = 0; c < topo.n_world; ++c) {
            compact_window[c] = topo.n_layer_window[c];
        }
        compact_rank = topo.active_of[rank];
        cparams.orig_rank  = rank;
        cparams.orig_world = n_world;
    } else {
        cparams.orig_rank  = 0;
        cparams.orig_world = 0;
    }

    std::copy(std::begin(compact_window), std::end(compact_window), std::begin(cparams.n_layer_window));
    std::copy(std::begin(compact_window), std::end(compact_window), params.n_layer_window.begin());
    cparams.n_world      = compact_world;
    cparams.rank         = compact_rank;
    cparams.n_gpu_layers = sched.n_gpu_layers;
    params.n_gpu_layers  = (int32_t) sched.n_gpu_layers;
    params.n_world       = (int32_t) compact_world;
    params.rank          = (int32_t) compact_rank;

    mparams.n_world = compact_world;
    mparams.rank    = compact_rank;
    std::copy(std::begin(compact_window), std::end(compact_window), mparams.n_layer_window);
    mparams.n_gpu_layers = (int32_t) cparams.n_gpu_layers;

    COM_INF("%s: rank %d of %d -> window %u layers, %u on GPU\n",
            __func__, compact_rank, compact_world, compact_world > 1 ? compact_window[compact_rank] : n_layer,
            cparams.n_gpu_layers);

    return true;
}
