#ifndef PRIMA_H
#define PRIMA_H

#include "llama.h"
#include "prima-profiler.h"

#ifdef __cplusplus
extern "C" {
#endif

// what:    forward declaration of the model loader (llama-model-loader.h)
// used by: prima_model_load_metadata*, prima_model_n_flops
// does:    the loader owns the tensor metadata of a model during the staged load
// returns: opaque in the public API
    struct llama_model_loader;
// what:    forward declaration of the device profile (common/prima-profiler.h)
// used by: prima_profile_device
// does:    the device profile used by the HiGHS auto-scheduler
// returns: opaque in the public API
    struct device_info;

// what:    compute backend kinds used by the profiler and the memory estimate
// used by: prima_model_compute_buf_size
// does:    names the backend of a device: CPU, CUDA, Metal, Vulkan, Kompute, GPU BLAS, SYCL
// returns: the enum values are fixed (used in the profiler tables)
    enum backend_type {
        BACKEND_CPU     = 0,
        BACKEND_CUDA    = 1,
        BACKEND_METAL   = 2,
        BACKEND_VULKAN  = 3,
        BACKEND_KOMPUTE = 4,
        BACKEND_GPUBLAS = 5,
        BACKEND_SYCL    = 6
    };

// what:    number of layers of the model
// used by: profiler and the scheduler (common/prima-profiler.cpp)
// does:    returns hparams.n_layer()
// returns: the layer count
    LLAMA_API uint32_t prima_model_n_layers    (const struct llama_model * model);
// what:    K embedding size per token
// used by: profiler (KV size estimate)
// does:    returns hparams.n_embd_k_gqa()
// returns: the size
    LLAMA_API int32_t prima_model_n_embd_k_gqa (const struct llama_model * model);
// what:    V embedding size per token
// used by: profiler (KV size estimate)
// does:    returns hparams.n_embd_v_gqa()
// returns: the size
    LLAMA_API int32_t prima_model_n_embd_v_gqa (const struct llama_model * model);
// what:    GPU layer count of the model
// used by: the auto-scheduler and the tests
// does:    returns the layers on GPU (all layers + 1 when n_gpu_layers < 0)
// returns: the count
    LLAMA_API uint32_t prima_model_n_gpu_layers(const struct llama_model * model);
// what:    sets the GPU layer count of the model
// used by: the auto-scheduler after the LP table
// does:    stores value in params.n_gpu_layers
// returns: no value
    LLAMA_API void    prima_model_set_n_gpu_layers(struct llama_model * model, uint32_t value);
// what:    buffer type of a device for the profiler
// used by: profiler (device memory probe)
// does:    uses the device index when the rank has it, otherwise the first GPU, otherwise the CPU buffer type
// returns: the buffer type
    LLAMA_API ggml_backend_buffer_type_t prima_dev_buffer_type(struct llama_model * model, int device);

// what:    first layer that reads a shared KV cache
// used by: llama_context ctor (shared-KV window check)
// does:    returns hparams.n_layer_kv_from_start
// returns: -1 when every layer owns its KV
    // -1 if every layer owns its KV cache; otherwise the first layer that reads a shared KV cache
    LLAMA_API int32_t prima_model_n_layer_kv_from_start(const struct llama_model * model);

// what:    measures the decode speed of a context in tokens per second
// used by: common_dist_auto_schedule, the proportional split
// does:    prefills n_prefill tokens and times n_measure single-token decodes on this rank
// returns: tokens per second, 0 on failure
    // benchmark a context by decoding single tokens and return tokens/sec (0 on failure).
    // used by the distributed auto-scheduler before the real windowed contexts are created
    LLAMA_API double prima_profile_decode_tps(struct llama_context * ctx, int32_t n_prefill, int32_t n_measure);

// what:    proportional layer split from measured decode speeds
// used by: common_init_from_params without -lw and without HiGHS
// does:    exchanges the speeds over the ring, computes contiguous layer counts on the master with the shared-KV rule, fills cparams
// returns: no value; cparams->n_layer_window is set on every rank
// notes:   needs libzmq; the cyclic k > 1 table needs HiGHS
    // distributed auto-scheduler: exchange per-rank decode speeds over the ring (before creating
    // the windowed context), compute contiguous per-rank layer counts on the master honoring the
    // shared-KV window rule, and fill cparams->n_layer_window on every rank. requires libzmq
    LLAMA_API void prima_dist_negotiate_windows(const struct llama_model * model,
                                                struct llama_context_params * cparams,
                                                double tps);

// what:    gathers the serialized device profiles on the master
// used by: common_dist_auto_schedule
// does:    every rank sends its blob; rank 0 receives the blobs of the other ranks into out[] and sizes[]
// returns: 0 on success; out[] is malloc-ed on rank 0 and freed by the caller
// notes:   aborts without libzmq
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
// what:    broadcasts the scheduler table along the ring
// used by: common_dist_auto_schedule
// does:    rank 0 sends the windows and GPU layers; the other ranks receive, forward and store them in cparams
// returns: 0 on success
// notes:   aborts without libzmq
    LLAMA_API int prima_dist_bcast_layer_setup(struct llama_context_params * cparams,
                                               const uint32_t n_layer_window[LLAMA_MAX_WORLD],
                                               const uint32_t n_gpu_layers[LLAMA_MAX_WORLD]);

// what:    relays the ring for a rank removed by the scheduler
// used by: common_dist_auto_schedule (removed ranks)
// does:    forwards data and signal frames between the original neighbours until a stop frame passes
// returns: false on a socket error
// notes:   requires libzmq
    // a rank the scheduler removed from the compute ring (no layers): loads nothing and relays the
    // ring frames of its original rank (data and signal) until a stop frame passes through or the
    // previous rank goes away. returns false on a socket error. requires libzmq
    LLAMA_API bool prima_dist_relay(const struct llama_context_params * cparams);

// what:    profiles the device for the HiGHS auto-scheduler
// used by: common_dist_auto_schedule
// does:    fills dev_info with the device profile of this rank (flops, memory, disk, VRAM)
// returns: no value; dev_info is valid on return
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

// what:    loads the metadata and vocabulary of a model file without tensors
// used by: common_model_load_metadata
// does:    the staged load runs metadata first, then the tensors of the window decided by the scheduler
// returns: the model; out_ml receives the loader for prima_model_load_tensors_staged
    // staged model loading: load metadata/vocab only, then materialise the tensors after
    // the distributed scheduler has decided this rank's window and GPU layer count
    LLAMA_API struct llama_model * prima_model_load_metadata(
            const char * path_model,
            struct llama_model_params params,
            struct llama_model_loader ** out_ml);
// what:    metadata load of a split model
// used by: common_model_load_metadata
// does:    same as prima_model_load_metadata for the list of split files
// returns: the model or nullptr
    LLAMA_API struct llama_model * prima_model_load_metadata_from_splits(
            const char ** paths,
            size_t n_paths,
            struct llama_model_params params,
            struct llama_model_loader ** out_ml);
// what:    loads the tensors of a model loaded with prima_model_load_metadata
// used by: common_init_from_params (distributed)
// does:    applies the params and loads the tensors this rank owns
// returns: 0 on success, -1 invalid arguments, -2 load failure
    LLAMA_API int prima_model_load_tensors_staged(
            struct llama_model * model,
            struct llama_model_loader * ml,
            struct llama_model_params params);
// what:    frees a loader from the staged load
// used by: common_init_from_params (distributed)
// does:    deletes the loader
// returns: no value
    LLAMA_API void prima_model_loader_free(struct llama_model_loader * ml);

// what:    KV cache size of the context for the profiler
// used by: auto-scheduler (common/prima-profiler.cpp)
// does:    the prima_kv_size / prima_total_kv_size pair estimates the KV bytes per layer and device
// returns: writes cpu_cache and gpu_cache in bytes
// notes:   estimate only, see prima-dist-model.cpp
    // auto-scheduler profiling helpers (upstream prima.cpp profiler)
// what:    KV cache size of the context for the expected history
// used by: auto-scheduler
// does:    K and V bytes for n_kv (from n_predict and the flash attention padding), split CPU/GPU by n_gpu_layers
// returns: writes cpu_cache and gpu_cache in bytes
    LLAMA_API void prima_kv_size(
                             int64_t * cpu_cache,
                             int64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu);
// what:    total KV cache size of the context
// used by: auto-scheduler
// does:    K and V bytes for n_ctx, split CPU/GPU by n_gpu_layers
// returns: writes cpu_cache and gpu_cache in bytes
    LLAMA_API void prima_total_kv_size(
                                  uint64_t * cpu_cache,
                                  uint64_t * gpu_cache,
                  const struct llama_model * model,
         const struct llama_context_params   cparams,
                                      bool   use_gpu);
// what:    predicts the compute buffer size of a rank
// used by: common_model_params / auto-scheduler
// does:    estimates GPU and CPU compute buffers for the backend, rank role and ubatch size
// returns: writes cpu_buf and gpu_buf in bytes
// notes:   upper bound, not exact; Vulkan uses the CUDA model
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
// what:    counts flops, parameters and bytes of the model from its tensor metadata
// used by: common_dist_auto_schedule
// does:    walks the weight map without touching the data and fills the profiler structs
// returns: false when the arch is not supported or the arguments are invalid
// notes:   unknown tensors set ok = false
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
// what:    true for the architectures the auto-scheduler profiles
// used by: prima_model_n_flops, common_dist_auto_schedule
// does:    checks the arch against the supported list
// returns: true when supported
    LLAMA_API bool prima_model_supports_auto_scheduler(const struct llama_model * model);

// what:    marks a context so that its decode runs locally
// used by: warmup and profiling runs of common_init_from_params
// does:    sets dist_local: decode and the memory entry points do not use the ring
// returns: no value
    // distributed: while true, llama_decode bypasses the rank ring and decodes locally (warmup/probe runs)
    LLAMA_API void prima_dist_set_local(struct llama_context * ctx, bool value);

// what:    asks a worker blocked in the serve loop to return
// used by: signal handlers of the worker
// does:    sets the atomic stop flag of the context
// returns: no value
    // distributed: request a worker rank blocked in llama_process to return (for signal handlers)
    LLAMA_API void prima_dist_stop(struct llama_context * ctx);

#ifdef __cplusplus
}
#endif

#endif // PRIMA_H
