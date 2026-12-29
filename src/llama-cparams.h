#pragma once

#include "llama.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    // prima: layer window [window_lo, window_hi)
    // layer-window: build only layers [window_lo, window_hi) in this context.
    // window_hi < 0 means n_layer. Windows must cover the whole model.
    // for world > 1 this is the window of the ring cycle being decoded (cparams.n_cycles),
    //   the full owned set is the same block in every cycle - see llama_dist_owned()
    int32_t  window_lo = 0;
    int32_t  window_hi = -1;
    int32_t  n_cycles  = 1;

    // distributed inference (world > 1): the window above is derived from these
    //   fields by llama_dist_windows() at context construction
    uint32_t n_world = 1;
    uint32_t rank    = 0;
    std::array<uint32_t, LLAMA_MAX_WORLD> n_layer_window = {};
    std::string master_ip   = "127.0.0.1";
    std::string next_node_ip = "127.0.0.1";
    uint32_t data_port   = 5555;
    uint32_t signal_port = 6666;
    uint32_t orig_rank   = 0;
    uint32_t orig_world  = 0; // 0: the socket ring is the compute ring (see llama_context_params)
    bool dist_prefetch   = false; // madvise the next ring stage's weights while waiting on the ring
    bool dist_force      = false; // additionally touch the pages (force readahead, upstream --force)

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
