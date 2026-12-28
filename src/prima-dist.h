#pragma once

#include "llama.h"

#include "ggml.h"
#include "llama-cparams.h"

#include <cstdint>
#include <vector>

//
// distributed inference (world > 1) over layer windows
//
// rank 0 (master) owns the last window and the output head; the layer ring walks
// [1, 2, ..., n_world-1, 0]. per ubatch, the master sends the batch meta to rank 1;
// each rank decodes its window and forwards meta + boundary hidden state to the next;
// the final hidden state returns to the master, which decodes its tail locally.
//
// the window mapping is plain arithmetic and always available; the ZMQ transport is
// compiled when the library is built with libzmq (LLAMA_USE_ZMQ, see src/CMakeLists.txt)
//

struct llama_dist_windows {
    int32_t lo;
    int32_t hi;
};

// cyclic layer ownership (piped-ring): S = sum(n_layer_window) is the cycle size and the model
// must have n_layer = k*S layers. within every cycle the walk starts at rank 1, so rank 0 (master)
// holds the last block of each cycle and the output head. rank r owns block w[r] in every cycle c,
// i.e. layers [c*S + prefix(r), c*S + prefix(r) + w[r])
//
// out gets the rank windows of cycle 0 (contiguous layout when k == 1); n_cycles_out receives k.
// returns false when n_world <= 1
bool llama_dist_compute_windows(const uint32_t * n_layer_window, uint32_t n_world, int32_t n_layer,
                                llama_dist_windows * out /* [n_world] */, int32_t * n_cycles_out = nullptr);

// window (stage) of a rank in a given cycle
llama_dist_windows llama_dist_stage(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t cycle);

// true when the layer belongs to the rank under the cyclic layout above
bool llama_dist_owned(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t n_layer, int32_t il);

// ownership check using a full cparams: distributed ranks use the cyclic layout, single-rank
// contexts keep the plain [window_lo, window_hi) range
struct llama_cparams;
bool llama_cparams_owns_layer(const llama_cparams & cparams, int32_t il, int32_t n_layer);

// layer range [lo, hi) a graph builds for this context; window_hi < 0 means n_layer.
// asserts the range is non-empty and inside the model
static inline void llama_dist_window_bounds(const llama_cparams & cparams, int32_t n_layer, int32_t & lo, int32_t & hi) {
    lo = cparams.window_lo;
    hi = cparams.window_hi < 0 ? n_layer : cparams.window_hi;

    GGML_ASSERT(lo >= 0 && lo < hi && hi <= n_layer);
}

// one wire message per ubatch (or a bare control message)
struct llama_dist_msg {
    enum op_type : int32_t {
        OP_CLEAR = 0,
        OP_SEQ_RM,
        OP_SEQ_CP,
        OP_SEQ_KEEP,
        OP_SEQ_ADD,
        OP_SEQ_DIV,
    };

    struct op {
        op_type      type = OP_CLEAR;
        llama_seq_id seq_id = 0;
        llama_seq_id seq_id_dst = 0;
        llama_pos    p0 = 0;
        llama_pos    p1 = 0;
        llama_pos    delta = 0;
    };

    uint32_t n_tokens = 0;

    std::vector<int32_t> tokens;   // n_tokens
    std::vector<int32_t> pos;      // n_pos_per_embd * n_tokens, section-major [j*n + i]
    std::vector<int32_t> n_seq_id; // n_tokens, must be 1 (single sequence per row)
    std::vector<int32_t> seq_id;   // n_tokens, flattened single seq_id per row
    std::vector<int8_t>  logits;   // n_tokens, output flags chosen by the master

    std::vector<float>   hidden;   // boundary hidden rows, (n_tokens or 0) * n_embd

    std::vector<op>      ops;      // master-only, applied by every rank before decode

    // first message only: sanity-check that the ranks were started with matching arguments
    uint8_t  hello = 0;
    int32_t  n_ctx = 0;
    int32_t  n_ubatch = 0;
    int32_t  n_batch = 0;
    int32_t  n_layer = 0;
    int32_t  n_embd = 0;
    int32_t  world = 0;
    int32_t  chunk = 0;   // ubatch index within the current llama_decode call
    int32_t  stage = 0;   // ring cycle (0..n_cycles-1) of this message
    int32_t  cycles = 0;  // n_cycles, checked in the hello handshake

    uint8_t  stop = 0;    // graceful shutdown, forwarded along the ring
};

struct llama_context;

// socket lifecycle; bind failures abort with a hint about startup order (workers first)
void llama_dist_init(struct llama_context * ctx);
void llama_dist_free(struct llama_context * ctx); // sends stop along the ring

// blocking send of one message (key/value multipart frames)
void llama_dist_send(struct llama_context * ctx, const llama_dist_msg & msg);

// wait for one message; returns false when the ring was stopped or disconnected.
// polls the data socket and the signal ring, so a killed master unblocks workers
bool llama_dist_recv(struct llama_context * ctx, llama_dist_msg & msg);
