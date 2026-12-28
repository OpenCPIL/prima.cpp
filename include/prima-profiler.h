#pragma once

#include <cstdint>

// what:    kind of a layer for the profiler counters
// used by: prima_model_n_flops and the scheduler tables
// does:    input (embedding), output (head), backend (transformer block)
// returns: the value selects the counter bucket
enum profiler_layer_type {
    PROFILER_LAYER_INPUT   = 0,
    PROFILER_LAYER_OUTPUT  = 1,
    PROFILER_LAYER_BACKEND = 2,
};

// what:    flops per weight type for the device profiler
// used by: prima_model_n_flops, common_dist_auto_schedule
// does:    counts the floating point work per layer and output type; averaged per layer by prima_model_n_flops
// returns: filled by prima_model_n_flops
// model load / quantisation accounting used by the distributed auto-scheduler
// (ported from master prima.cpp common/profiler.h; the same struct lives in common/prima-profiler.h)
struct model_flops {
    float   inp_embd_ms;
    int64_t output_f32_f32;
    int64_t output_f16_f32;
    int64_t output_q2k_f32;
    int64_t output_q4k_f32;
    int64_t output_q5k_f32;
    int64_t output_q6k_f32;
    int64_t output_iq2xxs_f32;
    int64_t output_q50_f32;
    int64_t output_q80_f32;
    int64_t output_iq1s_f32;
    int64_t output_iq4nl_f32;
    int64_t output_iq1m_f32;
    int64_t layer_f32_f32;
    int64_t layer_f16_f32;
    int64_t layer_q2k_f32;
    int64_t layer_q4k_f32;
    int64_t layer_q5k_f32;
    int64_t layer_q6k_f32;
    int64_t layer_iq2xxs_f32;
    int64_t layer_q50_f32;
    int64_t layer_q80_f32;
    int64_t layer_iq1s_f32;
    int64_t layer_iq4nl_f32;
    int64_t layer_iq1m_f32;

    model_flops() : 
        inp_embd_ms        (0.0f),
        output_f32_f32     (0), 
        output_f16_f32     (0),
        output_q2k_f32     (0),
        output_q4k_f32     (0),
        output_q5k_f32     (0),
        output_q6k_f32     (0), 
        output_iq2xxs_f32  (0),
        output_q50_f32     (0),
        output_q80_f32     (0),
        output_iq1s_f32    (0),
        output_iq4nl_f32   (0),
        output_iq1m_f32    (0),
        layer_f32_f32      (0),
        layer_f16_f32      (0),
        layer_q2k_f32      (0),
        layer_q4k_f32      (0),
        layer_q5k_f32      (0),
        layer_q6k_f32      (0),
        layer_iq2xxs_f32   (0),
        layer_q50_f32      (0),
        layer_q80_f32      (0),
        layer_iq1s_f32     (0),
        layer_iq4nl_f32    (0), 
        layer_iq1m_f32     (0)
        {}
};

// what:    parameter count per weight type for the profiler
// used by: prima_model_n_flops
// does:    counts the parameters per layer kind and quantization type
// returns: filled by prima_model_n_flops
struct model_params {
    int64_t input_f32;
    int64_t input_f16;
    int64_t input_q2k;
    int64_t input_q4k;
    int64_t input_q5k;
    int64_t input_q6k;
    int64_t input_iq2xxs;
    int64_t input_q50;
    int64_t input_q80;
    int64_t input_iq1s;
    int64_t input_iq4nl;
    int64_t input_iq1m;
    int64_t output_f32;
    int64_t output_f16;
    int64_t output_q2k;
    int64_t output_q4k;
    int64_t output_q5k;
    int64_t output_q6k;
    int64_t output_iq2xxs;
    int64_t output_q50;
    int64_t output_q80;
    int64_t output_iq1s;
    int64_t output_iq4nl;
    int64_t output_iq1m;
    int64_t layer_f32;
    int64_t layer_f16;
    int64_t layer_q2k;
    int64_t layer_q4k;
    int64_t layer_q5k;
    int64_t layer_q6k;
    int64_t layer_iq2xxs;
    int64_t layer_q50;
    int64_t layer_q80;
    int64_t layer_iq1s;
    int64_t layer_iq4nl;
    int64_t layer_iq1m;

    model_params() :
        input_f32       (0),
        input_f16       (0),
        input_q2k       (0),
        input_q4k       (0),
        input_q5k       (0),
        input_q6k       (0),
        input_iq2xxs    (0),
        input_q50       (0),
        input_q80       (0),
        input_iq1s      (0),
        input_iq4nl     (0),
        input_iq1m      (0),
        output_f32      (0),
        output_f16      (0),
        output_q2k      (0),
        output_q4k      (0),
        output_q5k      (0),
        output_q6k      (0),
        output_iq2xxs   (0),
        output_q50      (0),
        output_q80      (0),
        output_iq1s     (0),
        output_iq4nl    (0),
        output_iq1m     (0),
        layer_f32       (0),
        layer_f16       (0),
        layer_q2k       (0),
        layer_q4k       (0),
        layer_q5k       (0),
        layer_q6k       (0),
        layer_iq2xxs    (0),
        layer_q50       (0),
        layer_q80       (0),
        layer_iq1s      (0),
        layer_iq4nl     (0), 
        layer_iq1m      (0)
        {}
};

// what:    byte counts of the model and of the buffers the memory estimate uses
// used by: prima_model_n_flops, prima_model_compute_buf_size
// does:    total bytes per layer kind and the largest weight sizes of each kind
// returns: filled by prima_model_n_flops
struct model_bytes {
    int64_t nb_input;
    int64_t nb_layer;
    int64_t nb_output;

    // used to estimate the compute buffer size 
    int64_t nb_output_w;
    int64_t nb_output_norm_w;
    int64_t nb_attn_norm_w;
    int64_t nb_attn_q_w;
    int64_t nb_ffn_gate_w;
    int64_t nb_ffn_down_w;

    model_bytes() :
        nb_input        (0),
        nb_layer        (0),
        nb_output       (0), 
        nb_output_w     (0),
        nb_output_norm_w(0),
        nb_attn_norm_w  (0),
        nb_attn_q_w     (0),
        nb_ffn_gate_w   (0),
        nb_ffn_down_w   (0) {}
};

