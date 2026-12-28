#ifndef PRIMA_H
#define PRIMA_H

#include "llama.h"
#include "prima-profiler.h"

#ifdef __cplusplus
extern "C" {
#endif

    struct llama_model_loader;
    struct device_info;

    enum backend_type {
        BACKEND_CPU     = 0,
        BACKEND_CUDA    = 1,
        BACKEND_METAL   = 2,
        BACKEND_VULKAN  = 3,
        BACKEND_KOMPUTE = 4,
        BACKEND_GPUBLAS = 5,
        BACKEND_SYCL    = 6
    };

    LLAMA_API uint32_t prima_model_n_layers    (const struct llama_model * model);
    LLAMA_API int32_t prima_model_n_embd_k_gqa (const struct llama_model * model);
    LLAMA_API int32_t prima_model_n_embd_v_gqa (const struct llama_model * model);
    LLAMA_API uint32_t prima_model_n_gpu_layers(const struct llama_model * model);
    LLAMA_API void    prima_model_set_n_gpu_layers(struct llama_model * model, uint32_t value);
    LLAMA_API ggml_backend_buffer_type_t prima_dev_buffer_type(struct llama_model * model, int device);

    // -1 if every layer owns its KV cache; otherwise the first layer that reads a shared KV cache
    LLAMA_API int32_t prima_model_n_layer_kv_from_start(const struct llama_model * model);

    // benchmark a context by decoding single tokens and return tokens/sec (0 on failure).
    // used by the distributed auto-scheduler before the real windowed contexts are created
    LLAMA_API double prima_profile_decode_tps(struct llama_context * ctx, int32_t n_prefill, int32_t n_measure);

    // distributed auto-scheduler: exchange per-rank decode speeds over the ring (before creating
    // the windowed context), compute contiguous per-rank layer counts on the master honoring the
    // shared-KV window rule, and fill cparams->n_layer_window on every rank. requires libzmq
    LLAMA_API void prima_dist_negotiate_windows(const struct llama_model * model,
                                                struct llama_context_params * cparams,
                                                double tps);

    // device-profile transport for the HiGHS auto-scheduler (upstream prima.cpp). the blob is an
    // opaque serialized device_info (common/prima-profiler.cpp serialize), so libllama only moves bytes:
    //   - every rank calls prima_dist_gather_device_info with its own blob. rank 0 receives the
    //     blobs of all other ranks into out[]/sizes[] (malloc'ed, free with free()); the other
    //     ranks push theirs to the master and out[] stays empty
    //   - prima_dist_bcast_layer_setup runs on every rank: rank 0 sends the table along the ring,
    //     the others receive it and forward it, and all of them fill cparams
    // both abort without libzmq
    LLAMA_API int prima_dist_gather_device_info(const struct llama_context_params * cparams,
                                                const uint8_t * blob, size_t blob_size,
                                                uint8_t * out[LLAMA_MAX_WORLD], size_t sizes[LLAMA_MAX_WORLD]);
    LLAMA_API int prima_dist_bcast_layer_setup(struct llama_context_params * cparams,
                                               const uint32_t n_layer_window[LLAMA_MAX_WORLD],
                                               const uint32_t n_gpu_layers[LLAMA_MAX_WORLD]);

    // a rank the scheduler removed from the compute ring (no layers): loads nothing and relays the
    // ring frames of its original rank (data and signal) until a stop frame passes through or the
    // previous rank goes away. returns false on a socket error. requires libzmq
    LLAMA_API bool prima_dist_relay(const struct llama_context_params * cparams);

    // auto-scheduler device profiling (implemented in llama-common, declared here for upstream parity)
    LLAMA_API void prima_profile_device(
                       struct device_info * dev_info,
                       struct llama_model * model,
                struct llama_model_loader * ml,
                                      int   gpu_mem,
                                      int   n_predict,
                                      int   n_ctx,
                                      int   n_threads,
                                     bool   flash_attn);

    // staged model loading: load metadata/vocab only, then materialise the tensors after
    // the distributed scheduler has decided this rank's window and GPU layer count
    LLAMA_API struct llama_model * prima_model_load_metadata(
            const char * path_model,
            struct llama_model_params params,
            struct llama_model_loader ** out_ml);
    LLAMA_API struct llama_model * prima_model_load_metadata_from_splits(
            const char ** paths,
            size_t n_paths,
            struct llama_model_params params,
            struct llama_model_loader ** out_ml);
    LLAMA_API int prima_model_load_tensors_staged(
            struct llama_model * model,
            struct llama_model_loader * ml,
            struct llama_model_params params);
    LLAMA_API void prima_model_loader_free(struct llama_model_loader * ml);

    // auto-scheduler profiling helpers (upstream prima.cpp profiler)
    LLAMA_API void prima_kv_size(
                             int64_t * cpu_cache,
                             int64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu);
    LLAMA_API void prima_total_kv_size(
                                  uint64_t * cpu_cache,
                                  uint64_t * gpu_cache,
                  const struct llama_model * model,
         const struct llama_context_params   cparams,
                                      bool   use_gpu);
    LLAMA_API void prima_model_compute_buf_size(
                                   int64_t * cpu_buf,
                                   int64_t * gpu_buf,
                  const struct llama_model * model,
         const struct llama_context_params   cparams,
                         enum backend_type   backend,
                                       int   my_rank,
                        struct model_bytes   n_bytes,
                                      bool   offload,
                                      bool   has_gpu_layers);
    LLAMA_API bool prima_model_n_flops(
                        struct llama_model * model,
                 struct llama_model_loader * ml,
                        struct model_flops * n_flops,
                       struct model_params * n_params,
                        struct model_bytes * n_bytes,
                             const int64_t   n_history,
                             const int64_t   n_ctx,
                            enum ggml_type * inp_embd_dtype,
                                      bool   flash_attn);
    LLAMA_API bool prima_model_supports_auto_scheduler(const struct llama_model * model);

    // distributed: while true, llama_decode bypasses the rank ring and decodes locally (warmup/probe runs)
    LLAMA_API void prima_dist_set_local(struct llama_context * ctx, bool value);

    // distributed: request a worker rank blocked in llama_process to return (for signal handlers)
    LLAMA_API void prima_dist_stop(struct llama_context * ctx);

#ifdef __cplusplus
}
#endif

#endif // PRIMA_H
