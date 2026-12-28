#include "prima-dist-model.h"

#include "llama-model.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-model-loader.h"
#include "prima-dist.h"
#include "prima-profiler.h"

#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

// what:    sets up the distributed windowed tensor load
// used by: llama_model_base::load_tensors
// does:    reads n_world, rank and the windows from the model params and fills the dist_* fields
// returns: no value; dist_active stays false for a single rank or an invalid window
void llama_model_base::dist_setup(llama_model_loader & ml) {
    dist_active = false;
    const uint32_t nw = params.n_world > 0 ? (uint32_t) params.n_world : 1u;

    const int32_t  trunk = (int32_t) hparams.n_layer();

    if (nw <= 1 || trunk <= 0) {
        return;
    }

    uint32_t S = 0;
    for (uint32_t r = 0; r < nw; ++r) {
        S += params.n_layer_window[r];
    }

    if (S == 0 || (uint32_t) trunk % S != 0 || (uint32_t) params.rank >= nw || params.n_layer_window[params.rank] == 0) {
        LLAMA_LOG_WARN("%s: ignoring an invalid distributed window for tensor loading (rank = %d, sum = %u, n_layer = %d)\n",
                __func__, params.rank, S, trunk);
        return;
    }

    dist_active = true;
    dist_nworld = nw;
    dist_rank   = (uint32_t) params.rank;
    dist_cycle  = S;
    dist_w      = params.n_layer_window[params.rank];
    dist_prefix = (uint32_t) llama_dist_stage(dist_rank, dist_nworld, params.n_layer_window, 0).lo % S;

    const auto tn = LLM_TN(arch);
    dist_tied = ml.get_tensor_meta(tn(LLM_TENSOR_OUTPUT, "weight").str().c_str()) == nullptr;

    LLAMA_LOG_INFO("%s: distributed windowed load: rank %u of %u, block = [%u, %u) per cycle of %u, tied output = %d\n",
            __func__, dist_rank, dist_nworld, dist_prefix, dist_prefix + dist_w, dist_cycle, (int) dist_tied);
}

// true when this rank must materialize the tensor (see llama_model_params dist fields)
// what:    true when this rank must load the tensor
// used by: llama_model_base::create_tensor
// does:    token_embd, output and the layer tensors follow the ring layout; global tensors load everywhere
// returns: false skips the tensor (no buffer, no read)
bool llama_model_base::dist_tensor_owned(const LLM_TN_IMPL & tn, int flags) const {
    if (!dist_active) {
        return true;
    }

    const int32_t trunk = (int32_t) hparams.n_layer();
    bool owned;

    switch (tn.tensor) {
        case LLM_TENSOR_TOKEN_EMBD:
            if (flags & llama_model_loader::TENSOR_DUPLICATED) {
                owned = dist_rank == 0 && dist_tied; // the tied lm_head alias
            } else if (arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                // dual-batch archs (gemma4 PLE) feed token ids next to the hidden state on
                //   every ring stage, so their embedding table must exist on all ranks
                owned = true;
            } else {
                // the rank owning layer 0 computes the input embeddings; the master needs the
                //   table only when the model ties output to it
                owned = (dist_rank != 0 && dist_prefix == 0) || (dist_rank == 0 && dist_tied);
            }
            break;
        case LLM_TENSOR_OUTPUT_NORM:
        case LLM_TENSOR_OUTPUT:
            owned = dist_rank == 0;
            break;
        // global tensors that the loaders anchor to blk.0 (bid = 0 in create_tensor): they are
        //   used by every layer, so every rank needs them
        case LLM_TENSOR_TOKEN_EMBD_NORM:
        case LLM_TENSOR_TOKEN_EMBD_PROJ:
        case LLM_TENSOR_PER_LAYER_MODEL_PROJ:
        case LLM_TENSOR_PER_LAYER_PROJ_NORM:
        case LLM_TENSOR_PER_LAYER_TOKEN_EMBD:
        case LLM_TENSOR_RES_SCALE_IN:
        case LLM_TENSOR_DEC_FFN_UP:
            owned = true;
            break;
        default:
            if (tn.bid >= 0 && tn.bid < trunk) {
                owned = llama_dist_owned(dist_rank, dist_nworld, params.n_layer_window, trunk, tn.bid);
            } else if (tn.bid >= trunk) {
                // NextN / router blocks: draft contexts live on the master rank only
                owned = dist_rank == 0;
            } else {
                owned = true; // other global tensors (cvec, pos_embd, class_embd, ...) load everywhere
            }
    }

    return owned;
}

// what:    sets the GPU layer count of the model
// used by: prima_model_set_n_gpu_layers, the auto-scheduler
// does:    stores value in params.n_gpu_layers
// returns: no value
void llama_model::set_n_gpu_layers(uint32_t value) {
    params.n_gpu_layers = (int32_t) value;
}

// what:    first layer that reads a shared KV cache
// used by: llama_context ctor (shared-KV window check)
// does:    returns hparams.n_layer_kv_from_start
// returns: -1 when every layer owns its KV
int32_t prima_model_n_layer_kv_from_start(const llama_model * model) {
    return model->hparams.n_layer_kv_from_start;
}

//
// distributed auto-scheduler support (upstream prima.cpp profiler / LP)
//

// what:    number of layers of the model
// used by: profiler and scheduler
// does:    returns hparams.n_layer()
// returns: the layer count
uint32_t prima_model_n_layers(const struct llama_model * model) {
    return model->hparams.n_layer();
}

// what:    K embedding size per token
// used by: profiler (KV estimate)
// does:    returns hparams.n_embd_k_gqa()
// returns: the size
int32_t prima_model_n_embd_k_gqa(const struct llama_model * model) {
    return (int32_t) model->hparams.n_embd_k_gqa();
}

// what:    V embedding size per token
// used by: profiler (KV estimate)
// does:    returns hparams.n_embd_v_gqa()
// returns: the size
int32_t prima_model_n_embd_v_gqa(const struct llama_model * model) {
    return (int32_t) model->hparams.n_embd_v_gqa();
}

// what:    GPU layer count of the model
// used by: profiler and scheduler
// does:    returns model->n_gpu_layers()
// returns: the count
uint32_t prima_model_n_gpu_layers(const struct llama_model * model) {
    return model->n_gpu_layers();
}

// what:    sets the GPU layer count of the model
// used by: the auto-scheduler
// does:    forwards to llama_model::set_n_gpu_layers
// returns: no value
void prima_model_set_n_gpu_layers(struct llama_model * model, uint32_t value) {
    model->set_n_gpu_layers(value);
}

// what:    buffer type of a device
// used by: profiler (device memory probe)
// does:    uses the device index when the rank has it, otherwise the first GPU, otherwise the CPU buffer type
// returns: the buffer type
ggml_backend_buffer_type_t prima_dev_buffer_type(struct llama_model * model, int device) {
    if (device >= 0 && device < (int) model->devices.size()) {
        return ggml_backend_dev_buffer_type(model->devices[device].dev);
    }
    if (device >= 0) {
        // the rank was started without this device index: fall back to the first GPU backend
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (dev != nullptr) {
            return ggml_backend_dev_buffer_type(dev);
        }
    }
    return ggml_backend_cpu_buffer_type();
}

// what:    adds one tensor to the flops counters of the profiler
// used by: prima_model_n_flops
// does:    selects the bucket by layer kind and tensor type
// returns: no value; throws on an unknown type
static void count_n_flops(struct model_flops * n_flops, enum ggml_type dtype, enum profiler_layer_type ltype, int64_t n) {
    switch (ltype) {
        case PROFILER_LAYER_OUTPUT:
            switch (dtype) {
                case GGML_TYPE_F32:      n_flops->output_f32_f32    += n; break;
                case GGML_TYPE_F16:      n_flops->output_f16_f32    += n; break;
                case GGML_TYPE_Q2_K:     n_flops->output_q2k_f32    += n; break;
                case GGML_TYPE_Q4_K:     n_flops->output_q4k_f32    += n; break;
                case GGML_TYPE_Q5_K:     n_flops->output_q5k_f32    += n; break;
                case GGML_TYPE_Q6_K:     n_flops->output_q6k_f32    += n; break;
                case GGML_TYPE_IQ2_XXS:  n_flops->output_iq2xxs_f32 += n; break;
                case GGML_TYPE_Q5_0:     n_flops->output_q50_f32    += n; break;
                case GGML_TYPE_Q8_0:     n_flops->output_q80_f32    += n; break;
                case GGML_TYPE_IQ1_S:    n_flops->output_iq1s_f32   += n; break;
                case GGML_TYPE_IQ4_NL:   n_flops->output_iq4nl_f32  += n; break;
                case GGML_TYPE_IQ1_M:    n_flops->output_iq1m_f32   += n; break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_OUTPUT\n");
            }
            break;

        case PROFILER_LAYER_BACKEND:
            switch (dtype) {
                case GGML_TYPE_F32:      n_flops->layer_f32_f32    += n; break;
                case GGML_TYPE_F16:      n_flops->layer_f16_f32    += n; break;
                case GGML_TYPE_Q2_K:     n_flops->layer_q2k_f32    += n; break;
                case GGML_TYPE_Q4_K:     n_flops->layer_q4k_f32    += n; break;
                case GGML_TYPE_Q5_K:     n_flops->layer_q5k_f32    += n; break;
                case GGML_TYPE_Q6_K:     n_flops->layer_q6k_f32    += n; break;
                case GGML_TYPE_IQ2_XXS:  n_flops->layer_iq2xxs_f32 += n; break;
                case GGML_TYPE_Q5_0:     n_flops->layer_q50_f32    += n; break;
                case GGML_TYPE_Q8_0:     n_flops->layer_q80_f32    += n; break;
                case GGML_TYPE_IQ1_S:    n_flops->layer_iq1s_f32   += n; break;
                case GGML_TYPE_IQ4_NL:   n_flops->layer_iq4nl_f32  += n; break;
                case GGML_TYPE_IQ1_M:    n_flops->layer_iq1m_f32   += n; break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_BACKEND\n");
            }
            break;

        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

// what:    adds one tensor to the parameter counters of the profiler
// used by: prima_model_n_flops
// does:    selects the bucket by layer kind and tensor type
// returns: no value; throws on an unknown type
static void count_n_params(struct model_params * n_params, enum ggml_type dtype, enum profiler_layer_type ltype, size_t n) {
    const int64_t n_i64t = static_cast<int64_t>(n);
    switch (ltype) {
        case PROFILER_LAYER_INPUT:
            switch (dtype) {
                case GGML_TYPE_F32:      n_params->input_f32    += n_i64t; break;
                case GGML_TYPE_F16:      n_params->input_f16    += n_i64t; break;
                case GGML_TYPE_Q2_K:     n_params->input_q2k    += n_i64t; break;
                case GGML_TYPE_Q4_K:     n_params->input_q4k    += n_i64t; break;
                case GGML_TYPE_Q5_K:     n_params->input_q5k    += n_i64t; break;
                case GGML_TYPE_Q6_K:     n_params->input_q6k    += n_i64t; break;
                case GGML_TYPE_IQ2_XXS:  n_params->input_iq2xxs += n_i64t; break;
                case GGML_TYPE_Q5_0:     n_params->input_q50    += n_i64t; break;
                case GGML_TYPE_Q8_0:     n_params->input_q80    += n_i64t; break;
                case GGML_TYPE_IQ1_S:    n_params->input_iq1s   += n_i64t; break;
                case GGML_TYPE_IQ4_NL:   n_params->input_iq4nl  += n_i64t; break;
                case GGML_TYPE_IQ1_M:    n_params->input_iq1m   += n_i64t; break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_INPUT\n");
            }
            break;

        case PROFILER_LAYER_OUTPUT:
            switch (dtype) {
                case GGML_TYPE_F32:      n_params->output_f32    += n_i64t; break;
                case GGML_TYPE_F16:      n_params->output_f16    += n_i64t; break;
                case GGML_TYPE_Q2_K:     n_params->output_q2k    += n_i64t; break;
                case GGML_TYPE_Q4_K:     n_params->output_q4k    += n_i64t; break;
                case GGML_TYPE_Q5_K:     n_params->output_q5k    += n_i64t; break;
                case GGML_TYPE_Q6_K:     n_params->output_q6k    += n_i64t; break;
                case GGML_TYPE_IQ2_XXS:  n_params->output_iq2xxs += n_i64t; break;
                case GGML_TYPE_Q5_0:     n_params->output_q50    += n_i64t; break;
                case GGML_TYPE_Q8_0:     n_params->output_q80    += n_i64t; break;
                case GGML_TYPE_IQ1_S:    n_params->output_iq1s   += n_i64t; break;
                case GGML_TYPE_IQ4_NL:   n_params->output_iq4nl  += n_i64t; break;
                case GGML_TYPE_IQ1_M:    n_params->output_iq1m   += n_i64t; break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_OUTPUT\n");
            }
            break;

        case PROFILER_LAYER_BACKEND:
            switch (dtype) {
                case GGML_TYPE_F32:      n_params->layer_f32    += n_i64t; break;
                case GGML_TYPE_F16:      n_params->layer_f16    += n_i64t; break;
                case GGML_TYPE_Q2_K:     n_params->layer_q2k    += n_i64t; break;
                case GGML_TYPE_Q4_K:     n_params->layer_q4k    += n_i64t; break;
                case GGML_TYPE_Q5_K:     n_params->layer_q5k    += n_i64t; break;
                case GGML_TYPE_Q6_K:     n_params->layer_q6k    += n_i64t; break;
                case GGML_TYPE_IQ2_XXS:  n_params->layer_iq2xxs += n_i64t; break;
                case GGML_TYPE_Q5_0:     n_params->layer_q50    += n_i64t; break;
                case GGML_TYPE_Q8_0:     n_params->layer_q80    += n_i64t; break;
                case GGML_TYPE_IQ1_S:    n_params->layer_iq1s   += n_i64t; break;
                case GGML_TYPE_IQ4_NL:   n_params->layer_iq4nl  += n_i64t; break;
                case GGML_TYPE_IQ1_M:    n_params->layer_iq1m   += n_i64t; break;
                default:
                    throw std::runtime_error("Unrecognized weight type in PROFILER_LAYER_BACKEND\n");
            }
            break;

        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

// what:    adds one tensor to the byte counters of the profiler
// used by: prima_model_n_flops
// does:    selects the bucket by layer kind
// returns: no value
static void count_n_bytes(struct model_bytes * n_bytes, enum profiler_layer_type ltype, size_t n) {
    const int64_t n_i64t = static_cast<int64_t>(n);
    switch (ltype) {
        case PROFILER_LAYER_INPUT:   n_bytes->nb_input  += n_i64t; break;
        case PROFILER_LAYER_OUTPUT:  n_bytes->nb_output += n_i64t; break;
        case PROFILER_LAYER_BACKEND: n_bytes->nb_layer  += n_i64t; break;
        default:
            throw std::runtime_error("Unrecognized profiler layer type\n");
    }
}

// what:    predicts the compute buffer size of a rank
// used by: common_model_params / auto-scheduler
// does:    estimates GPU and CPU compute buffers for the backend, the rank role and the ubatch size, logs the result
// returns: writes cpu_buf and gpu_buf in bytes
// notes:   a predicted upper bound, not an exact value
void prima_model_compute_buf_size(
                             int64_t * cpu_buf,
                             int64_t * gpu_buf,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                   enum backend_type   backend,
                                 int   my_rank,
                  struct model_bytes   n_bytes,
                                bool   offload,
                                bool   has_gpu_layers) {
    const llama_hparams & hparams = model->hparams;
    const bool is_master = my_rank == 0;

    const int64_t n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t n_ff       = hparams.n_ff();
    const int64_t n_head     = hparams.n_head();
    const int64_t n_head_kv  = hparams.n_head_kv();
    const int64_t n_embd_head_k = hparams.n_embd_head_k();
    const int64_t n_embd_head_v = hparams.n_embd_head_v();

    const int64_t n_inp_toks = cparams.n_ubatch;
    const int64_t n_inp_embd = hparams.n_embd * cparams.n_ubatch;

    const int64_t n_bak_embd = hparams.n_embd  * cparams.n_ubatch;
    const int64_t n_inp_pos  = cparams.n_ubatch;
    const int64_t n_kq_mask  = cparams.n_ctx * cparams.n_ubatch;
    const int64_t n_norm     = hparams.n_embd * cparams.n_ubatch;
    const int64_t n_qcur     = hparams.n_embd * cparams.n_ubatch;
    const int64_t n_ffn_gate = n_ff * cparams.n_ubatch;
    const int64_t n_ffn_up   = n_ff * cparams.n_ubatch;
    const int64_t n_ffn_out  = hparams.n_embd * cparams.n_ubatch;
    const int64_t n_ffn_inp  = hparams.n_embd * cparams.n_ubatch;
    const int64_t n_kq       = (int64_t) cparams.n_ctx * cparams.n_ubatch * n_head;
    const int64_t n_k        = (int64_t) cparams.n_ctx * n_embd_head_k * n_head_kv;
    const int64_t n_v        = (int64_t) cparams.n_ctx * n_embd_head_v * n_head_kv;
    const int64_t n_inp_out_ids = cparams.n_ubatch;

    const int64_t n_out_embd = hparams.n_embd * cparams.n_ubatch;
    const int64_t n_result   = n_vocab * cparams.n_ubatch;

    const int64_t nb_attn_norm_w = n_bytes.nb_attn_norm_w;
    const int64_t nb_attn_q_w    = n_bytes.nb_attn_q_w;
    const int64_t nb_output_w    = n_bytes.nb_output_w;

    const int64_t type_size_f32 = ggml_type_size(GGML_TYPE_F32);
    const int64_t type_size_f16 = ggml_type_size(GGML_TYPE_F16);

    bool use_gpu = backend != BACKEND_CPU && has_gpu_layers;
    *gpu_buf = 0;
    *cpu_buf = 0;
    int64_t gpu_host_buf = 0;

    // Vulkan has no separate host-visible staging path in this estimate: use the CUDA model
    const bool is_cuda_like = backend == BACKEND_CUDA || backend == BACKEND_VULKAN;

    if (is_cuda_like) {
        *gpu_buf = (n_bak_embd + n_norm) * type_size_f32;

        if (is_master) {
            if (has_gpu_layers) {
                if (offload) {
                    *gpu_buf += std::max<int64_t>({
                        (n_qcur + n_inp_pos + n_kq_mask + n_inp_out_ids) * type_size_f32 + nb_attn_norm_w,
                        (n_qcur + n_inp_pos + n_norm) * type_size_f32 + nb_attn_norm_w,
                        (n_qcur + n_qcur + n_kq_mask + n_inp_pos) * type_size_f32,
                        (n_qcur + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_q_w,
                        n_inp_pos * type_size_f32 + (n_k + n_v) * type_size_f16 + nb_attn_q_w
                    });
                } else {
                    *gpu_buf += (n_qcur + n_inp_pos + n_kq_mask + n_inp_out_ids) * type_size_f32;
                }
                *gpu_buf += (n_qcur + n_kq) * type_size_f32;
            } else {
                *gpu_buf += (n_qcur + n_kq) * type_size_f32;
                *gpu_buf += std::max<int64_t>({
                    (n_kq_mask + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_norm_w,
                    (n_inp_pos + n_kq_mask) * type_size_f32 + n_v * type_size_f16 + nb_attn_norm_w,
                });
            }
            if (cparams.keep_out_in_cuda) {
                *gpu_buf += (n_out_embd + n_result) * type_size_f32 + nb_output_w;
            }
            gpu_host_buf = (n_inp_toks + n_inp_embd + n_bak_embd + n_inp_pos + n_kq_mask + n_inp_out_ids + n_out_embd) * type_size_f32;
        } else {
            if (has_gpu_layers) {
                if (offload) {
                    *gpu_buf += (n_kq + n_qcur) * type_size_f32;
                    *gpu_buf += std::max<int64_t>({
                        (n_inp_pos + n_norm + n_kq_mask) * type_size_f32 + nb_attn_norm_w,
                        (n_inp_pos + n_norm + n_qcur)    * type_size_f32 + nb_attn_norm_w,
                        n_inp_pos * type_size_f32 + (n_k + n_v) * type_size_f16 + nb_attn_q_w,
                    });
                } else {
                    *gpu_buf += (n_inp_pos + n_kq_mask + n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            } else {
                *gpu_buf += (n_qcur + n_kq + n_kq_mask + n_qcur + n_inp_pos) * type_size_f32 + nb_attn_norm_w;
            }
            gpu_host_buf = (n_bak_embd + n_inp_pos + n_kq_mask) * type_size_f32;
        }
    } else if (backend == BACKEND_METAL) {
        const int64_t nb_act_buf_base = (n_inp_pos + n_kq_mask) * type_size_f32;
        *gpu_buf = nb_act_buf_base;
        *cpu_buf = nb_act_buf_base;

        if (use_gpu) {
            if (is_master) {
                *cpu_buf += (n_inp_toks + n_inp_embd + n_bak_embd + n_inp_out_ids + n_out_embd + n_result) * type_size_f32;

                if (offload) {
                    *gpu_buf += (n_ffn_out + n_ffn_inp + n_inp_out_ids) * type_size_f32;
                    *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                    *cpu_buf += n_norm * type_size_f32;
                    *cpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                } else {
                    *gpu_buf += (n_bak_embd + n_inp_out_ids + n_norm) * type_size_f32;
                    *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            } else {
                *gpu_buf += (n_ffn_out + n_ffn_inp) * type_size_f32;
                *gpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                *cpu_buf += n_bak_embd * type_size_f32;
                if (offload) {
                    *cpu_buf += n_norm * type_size_f32;
                    *cpu_buf += std::max(n_ffn_up + n_ffn_gate, n_qcur + n_qcur + n_kq) * type_size_f32;
                }
            }
        } else {
            *gpu_buf = 0;
            *cpu_buf = 0;
        }
    }

    // CPU compute buffer for NUMA system or Metal with ngl=0
    if (*cpu_buf == 0) {
        if (is_master) {
            *cpu_buf += (n_inp_toks + n_inp_embd + n_inp_out_ids + n_out_embd + n_result) * type_size_f32;
        }
        if (offload) {
            *cpu_buf = (n_inp_pos + n_kq_mask + n_bak_embd + n_norm) * type_size_f32;
            *cpu_buf += std::max(n_ffn_gate + n_ffn_up, n_qcur + n_qcur + n_kq) * type_size_f32;
        }
        *cpu_buf += gpu_host_buf;
    }

    LLAMA_LOG_INFO("\n");
    LLAMA_LOG_INFO("%s: here the compute buffer size is a predicted upper bound, not an exact value\n", __func__);
    LLAMA_LOG_INFO("%s: (rank %d) compute buffer size = %7.2f MiB (GPU) + %7.2f MiB (CPU & GPU-host buffer)\n", __func__,
            my_rank, *gpu_buf / (1024.0 * 1024.0), *cpu_buf / (1024.0 * 1024.0));

    if (backend == BACKEND_CUDA) {
        *gpu_buf += 700 * 1024 * 1024;
    } else if (backend == BACKEND_METAL) {
        *gpu_buf += 300 * 1024 * 1024;
    } else if (backend == BACKEND_VULKAN) {
        *gpu_buf += 300 * 1024 * 1024;
    }
}

// what:    total KV cache size of the context
// used by: auto-scheduler
// does:    computes the K and V bytes for n_ctx and the layers on CPU and GPU
// returns: writes cpu_cache and gpu_cache in bytes
void prima_total_kv_size(
                            uint64_t * cpu_cache,
                            uint64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu) {
    const llama_hparams & hparams = model->hparams;
    uint64_t nb_k = static_cast<uint64_t>(hparams.n_embd_k_gqa()) * cparams.n_ctx * ggml_type_size(cparams.type_k);
    uint64_t nb_v = static_cast<uint64_t>(hparams.n_embd_v_gqa()) * cparams.n_ctx * ggml_type_size(cparams.type_v);
    if (use_gpu) {
        int n_gpu_layers = std::min((int) cparams.n_gpu_layers, (int) hparams.n_layer());
        *gpu_cache = (nb_k + nb_v) * n_gpu_layers;
        *cpu_cache = (nb_k + nb_v) * (prima_model_n_layers(model) - n_gpu_layers);
    } else {
        *gpu_cache = 0;
        *cpu_cache = (nb_k + nb_v) * prima_model_n_layers(model);
    }
}

// what:    KV cache size of the context for the expected history
// used by: auto-scheduler
// does:    like prima_total_kv_size, with n_kv from n_predict and the flash attention padding
// returns: writes cpu_cache and gpu_cache in bytes
void prima_kv_size(
                             int64_t * cpu_cache,
                             int64_t * gpu_cache,
            const struct llama_model * model,
   const struct llama_context_params   cparams,
                                bool   use_gpu) {
    const llama_hparams & hparams = model->hparams;
    const int64_t n_layer      = prima_model_n_layers(model);
    const int64_t n_ctx        = cparams.n_ctx;
    const int64_t n_history    = cparams.n_predict;
    const bool    flash_attn   = cparams.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const int64_t n_pad        = flash_attn ? 256u : 32u;
    const int64_t n_kv         = std::min<int64_t>(n_ctx, std::max<int64_t>(n_pad, GGML_PAD(n_history, n_pad)));
    const int64_t n_embd_k_gqa = static_cast<int64_t>(hparams.n_embd_k_gqa());
    const int64_t n_embd_v_gqa = static_cast<int64_t>(hparams.n_embd_v_gqa());

    const int64_t nb_k = n_embd_k_gqa * n_kv * ggml_type_size(cparams.type_k);
    const int64_t nb_v = n_embd_v_gqa * n_kv * ggml_type_size(cparams.type_v);
    if (use_gpu) {
        const int64_t n_gpu_layers = std::min<int64_t>(n_layer, static_cast<int64_t>(cparams.n_gpu_layers));
        *gpu_cache = (nb_k + nb_v) * n_gpu_layers;
        *cpu_cache = (nb_k + nb_v) * (n_layer - n_gpu_layers);
    } else {
        *gpu_cache = 0;
        *cpu_cache = (nb_k + nb_v) * n_layer;
    }
}

// what:    true for the architectures the auto-scheduler profiles
// used by: prima_model_n_flops, common_dist_auto_schedule
// does:    checks the arch against the supported list (llama, refact, minicpm, granite, granite-moe, qwen2)
// returns: true when supported
bool prima_model_supports_auto_scheduler(const struct llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_QWEN2:
            return true;
        default:
            return false;
    }
}

// what:    counts the flops, parameters and bytes of the model from its tensor metadata
// used by: common_dist_auto_schedule
// does:    walks the weight map without touching the data and fills the profiler structs
// returns: false when the arch is not supported or the arguments are invalid
// notes:   unsupported architectures return false; an unknown tensor sets ok = false, the caller must not trust the counters then
bool prima_model_n_flops(
            struct llama_model * model,
     struct llama_model_loader * ml,
            struct model_flops * n_flops,
           struct model_params * n_params,
            struct model_bytes * n_bytes,
                 const int64_t   n_history,
                 const int64_t   n_ctx,
                enum ggml_type * inp_embd_dtype,
                          bool   flash_attn) {
    if (!model || !ml || !n_flops || !n_params || !n_bytes || !inp_embd_dtype) {
        return false;
    }

    if (!prima_model_supports_auto_scheduler(model)) {
        LLAMA_LOG_WARN("%s: architecture '%s' is not supported by the auto-scheduler\n", __func__, model->arch_name().c_str());
        return false;
    }

    const llama_hparams & hparams = model->hparams;
    const int64_t n_layer        = hparams.n_layer();
    const int64_t n_vocab        = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t n_embd         = hparams.n_embd;
    const int64_t n_head         = hparams.n_head();
    const int64_t n_head_kv      = hparams.n_head_kv();
    const int64_t n_ff           = hparams.n_ff();
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();
    const int64_t n_expert       = hparams.n_expert;
    const int64_t n_pad          = flash_attn ? 256u : 32u;
    const int64_t n_kv           = std::min(n_ctx, std::max(n_pad, GGML_PAD(n_history, n_pad)));

    if (n_layer <= 0) {
        return false;
    }

    *n_flops  = model_flops();
    *n_params = model_params();
    *n_bytes  = model_bytes();

    bool rope_used = false;
    bool ok = true;

    // iterate the tensor metadata instead of materialising tensors: only names, types and sizes are needed
    for (const auto & entry : ml->weights_map) {
        const ggml_tensor * cur = entry.second.tensor;
        if (cur == nullptr) {
            continue;
        }
        const std::string tensor_name = ggml_get_name(cur) ? ggml_get_name(cur) : entry.first;

        std::regex blk_regex("blk\\.\\d+\\.(.+)");
        std::smatch match;

        if (std::regex_match(tensor_name, match, blk_regex) && match.size() > 1) {
            const std::string blk_suffix = match[1].str();

            if (blk_suffix == "attn_norm.weight" || blk_suffix == "ffn_norm.weight") {
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 4 * n_embd + 1);
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_embd);
                n_bytes->nb_attn_norm_w = std::max(n_bytes->nb_attn_norm_w, (int64_t) ggml_nbytes(cur));
            } else if (blk_suffix == "attn_q.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_embd);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 2.5 * n_embd);
                n_bytes->nb_attn_q_w = std::max(n_bytes->nb_attn_q_w, (int64_t) ggml_nbytes(cur));
            } else if (blk_suffix == "attn_k.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_head_kv * n_embd_head_k);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 2.5 * n_embd_head_k * n_head_kv);
                count_n_flops (n_flops,  GGML_TYPE_F16, PROFILER_LAYER_BACKEND, 2 * n_embd_head_k * n_head * n_kv * n_head_kv);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 7 * n_head * n_kv);
            } else if (blk_suffix == "attn_v.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_head_kv * n_embd_head_v);
                count_n_flops (n_flops,  GGML_TYPE_F16, PROFILER_LAYER_BACKEND, 2 * n_embd_head_v * n_head * n_kv * n_head_kv);
            } else if (blk_suffix == "attn_output.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_embd);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_embd);
            } else if (blk_suffix == "ffn_gate.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, 8 * n_ff);
                n_bytes->nb_ffn_gate_w = std::max(n_bytes->nb_ffn_gate_w, (int64_t) ggml_nbytes(cur));
            } else if (blk_suffix == "ffn_down.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_embd);
                n_bytes->nb_ffn_down_w = std::max(n_bytes->nb_ffn_down_w, (int64_t) ggml_nbytes(cur));
            } else if (blk_suffix == "ffn_up.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_BACKEND, n_ff);
            } else if (blk_suffix == "attn_q.bias" || blk_suffix == "attn_k.bias" || blk_suffix == "attn_v.bias" ||
                       blk_suffix == "attn_output.bias" || blk_suffix == "ffn_down.bias") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_embd);
            } else if (blk_suffix == "ffn_gate.bias" || blk_suffix == "ffn_up.bias") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, n_ff);
            } else if (blk_suffix == "ffn_gate_inp.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_expert);
            } else if (blk_suffix == "ffn_gate_exps.weight" || blk_suffix == "ffn_down_exps.weight" || blk_suffix == "ffn_up_exps.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_BACKEND, 2 * n_embd * n_ff * n_expert);
            } else {
                LLAMA_LOG_WARN("%s: ignoring unknown tensor '%s'\n", __func__, tensor_name.c_str());
                ok = false;
                continue;
            }
            count_n_params(n_params, cur->type,     PROFILER_LAYER_BACKEND, ggml_nelements(cur));
            count_n_bytes (n_bytes,                 PROFILER_LAYER_BACKEND, ggml_nbytes(cur));
        } else {
            if (tensor_name == "token_embd.weight") {
                count_n_params(n_params, cur->type,     PROFILER_LAYER_INPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_INPUT, ggml_nbytes(cur));
                *inp_embd_dtype = cur->type;
            } else if (tensor_name == "output_norm.weight") {
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_OUTPUT, 4 * n_embd + 1);
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_OUTPUT, n_embd);
                count_n_params(n_params, cur->type,     PROFILER_LAYER_OUTPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_OUTPUT, ggml_nbytes(cur));
            } else if (tensor_name == "output.weight") {
                count_n_flops (n_flops,  cur->type,     PROFILER_LAYER_OUTPUT, 2 * n_embd * n_vocab);
                count_n_flops (n_flops,  GGML_TYPE_F32, PROFILER_LAYER_OUTPUT, 5 * n_vocab);
                count_n_params(n_params, cur->type,     PROFILER_LAYER_OUTPUT, ggml_nelements(cur));
                count_n_bytes (n_bytes,                 PROFILER_LAYER_OUTPUT, ggml_nbytes(cur));
                n_bytes->nb_output_w = std::max(n_bytes->nb_output_w, (int64_t) ggml_nbytes(cur));
            } else if (tensor_name == "rope_freqs.weight") {
                if (!rope_used) {
                    count_n_params(n_params, cur->type,     PROFILER_LAYER_BACKEND, ggml_nelements(cur));
                    count_n_bytes (n_bytes,                 PROFILER_LAYER_BACKEND, ggml_nbytes(cur));
                    rope_used = true;
                }
            } else {
                LLAMA_LOG_WARN("%s: ignoring unknown tensor '%s'\n", __func__, tensor_name.c_str());
                ok = false;
                continue;
            }
        }
    }

    // use average values instead of total values
    n_flops->layer_f32_f32    = static_cast<int64_t>((double) n_flops->layer_f32_f32    / (double) n_layer);
    n_flops->layer_f16_f32    = static_cast<int64_t>((double) n_flops->layer_f16_f32    / (double) n_layer);
    n_flops->layer_q2k_f32    = static_cast<int64_t>((double) n_flops->layer_q2k_f32    / (double) n_layer);
    n_flops->layer_q4k_f32    = static_cast<int64_t>((double) n_flops->layer_q4k_f32    / (double) n_layer);
    n_flops->layer_q5k_f32    = static_cast<int64_t>((double) n_flops->layer_q5k_f32    / (double) n_layer);
    n_flops->layer_q6k_f32    = static_cast<int64_t>((double) n_flops->layer_q6k_f32    / (double) n_layer);
    n_flops->layer_iq2xxs_f32 = static_cast<int64_t>((double) n_flops->layer_iq2xxs_f32 / (double) n_layer);
    n_flops->layer_q50_f32    = static_cast<int64_t>((double) n_flops->layer_q50_f32    / (double) n_layer);
    n_flops->layer_q80_f32    = static_cast<int64_t>((double) n_flops->layer_q80_f32    / (double) n_layer);
    n_flops->layer_iq1s_f32   = static_cast<int64_t>((double) n_flops->layer_iq1s_f32   / (double) n_layer);
    n_flops->layer_iq4nl_f32  = static_cast<int64_t>((double) n_flops->layer_iq4nl_f32  / (double) n_layer);
    n_flops->layer_iq1m_f32   = static_cast<int64_t>((double) n_flops->layer_iq1m_f32   / (double) n_layer);

    n_params->layer_f32      = static_cast<int64_t>((double) n_params->layer_f32     / (double) n_layer);
    n_params->layer_f16      = static_cast<int64_t>((double) n_params->layer_f16     / (double) n_layer);
    n_params->layer_q2k      = static_cast<int64_t>((double) n_params->layer_q2k     / (double) n_layer);
    n_params->layer_q4k      = static_cast<int64_t>((double) n_params->layer_q4k     / (double) n_layer);
    n_params->layer_q5k      = static_cast<int64_t>((double) n_params->layer_q5k     / (double) n_layer);
    n_params->layer_q6k      = static_cast<int64_t>((double) n_params->layer_q6k     / (double) n_layer);
    n_params->layer_iq2xxs   = static_cast<int64_t>((double) n_params->layer_iq2xxs  / (double) n_layer);
    n_params->layer_q50      = static_cast<int64_t>((double) n_params->layer_q50     / (double) n_layer);
    n_params->layer_q80      = static_cast<int64_t>((double) n_params->layer_q80     / (double) n_layer);
    n_params->layer_iq1s     = static_cast<int64_t>((double) n_params->layer_iq1s    / (double) n_layer);
    n_params->layer_iq4nl    = static_cast<int64_t>((double) n_params->layer_iq4nl   / (double) n_layer);
    n_params->layer_iq1m     = static_cast<int64_t>((double) n_params->layer_iq1m    / (double) n_layer);

    n_bytes->nb_layer        = static_cast<int64_t>((double) n_bytes->nb_layer       / (double) n_layer);

    return ok;
}

//
// staged model loading
//

// what:    loads the metadata of a model without tensors
// used by: prima_model_load_metadata, prima_model_load_metadata_from_splits
// does:    calls llama_load_stage with load_tensors_now = false
// returns: the model, out_ml receives the loader for the staged load
static struct llama_model * prima_model_load_metadata_impl(
        const std::string & path_model,
        std::vector<std::string> & splits,
        struct llama_model_params params,
        struct llama_model_loader ** out_ml) {
    GGML_ASSERT(out_ml != nullptr);
    *out_ml = nullptr;

    ggml_time_init();

    if (!params.vocab_only && ggml_backend_reg_count() == 0) {
        LLAMA_LOG_ERROR("%s: no backends are loaded. hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    llama_load_stage st = llama_model_load_stage(nullptr, nullptr, nullptr, path_model, splits, /*file*/ nullptr, params, false);
    if (st.status < 0) {
        if (st.model) {
            llama_model_free(st.model);
        }
        return nullptr;
    }

    *out_ml = st.ml;
    return st.model;
}

// what:    loads the metadata of one model file
// used by: common_model_load_metadata
// does:    argument check and the impl with a single path
// returns: the model or nullptr
struct llama_model * prima_model_load_metadata(
        const char * path_model,
        struct llama_model_params params,
        struct llama_model_loader ** out_ml) {
    if (path_model == nullptr || out_ml == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return nullptr;
    }
    std::vector<std::string> splits = {};
    return prima_model_load_metadata_impl(path_model, splits, params, out_ml);
}

// what:    loads the metadata of a split model
// used by: common_model_load_metadata
// does:    argument check, then the impl with the split list
// returns: the model or nullptr
struct llama_model * prima_model_load_metadata_from_splits(
        const char ** paths,
        size_t n_paths,
        struct llama_model_params params,
        struct llama_model_loader ** out_ml) {
    if (paths == nullptr || n_paths == 0 || out_ml == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return nullptr;
    }
    std::vector<std::string> splits;
    splits.reserve(n_paths);
    for (size_t i = 0; i < n_paths; ++i) {
        splits.push_back(paths[i]);
    }
    const std::string path_model = splits.front();
    return prima_model_load_metadata_impl(path_model, splits, params, out_ml);
}

// what:    loads the tensors after the scheduler decided the window
// used by: common_init_from_params (distributed)
// does:    sets the model params, runs load_tensors with the loader from the metadata step, restores the progress callback
// returns: 0 on success, -1 invalid arguments, -2 load failure
int prima_model_load_tensors_staged(
        struct llama_model * model,
        struct llama_model_loader * ml,
        struct llama_model_params params) {
    if (model == nullptr || ml == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return -1;
    }
    if (params.vocab_only) {
        return 0;
    }

    auto * base = dynamic_cast<llama_model_base *>(model);
    if (base == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid model instance\n", __func__);
        return -1;
    }

    unsigned cur_percentage = 0;
    const auto saved_cb = params.progress_callback;
    const auto saved_ud = params.progress_callback_user_data;
    if (params.progress_callback == nullptr) {
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LLAMA_LOG_CONT(".");
                if (percentage >= 100) {
                    LLAMA_LOG_CONT("\n");
                }
            }
            return true;
        };
    }

    model->set_model_params(params);
    model->hparams.vocab_only = false;

    const bool ok = base->load_tensors(*ml);

    // do not keep the pointer to the stack-local progress state in the model
    if (params.progress_callback != saved_cb) {
        params.progress_callback = saved_cb;
        params.progress_callback_user_data = saved_ud;
        model->set_model_params(params);
    }

    if (!ok) {
        return -2;
    }
    base->ml = nullptr;
    return 0;
}

// what:    frees a loader from the staged load
// used by: common_init_from_params (distributed)
// does:    deletes the loader
// returns: no value
void prima_model_loader_free(struct llama_model_loader * ml) {
    delete ml;
}
