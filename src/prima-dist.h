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

// what:    layer window [lo, hi) of one ring stage, half-open
// used by: llama_dist_compute_windows, llama_dist_stage, llama_context ctor
// does:    holds the first and the last layer a stage computes
// returns: lo and hi are layer indices, hi exclusive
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
// what:    computes the per-rank layer windows of cycle 0 from n_layer_window
// used by: llama_context ctor, scheduler tests
// does:    checks sum(w) divides n_layer, fills out[] and the cycle count k = n_layer / sum(w)
// returns: false when n_world <= 1, true otherwise
// notes:   aborts on a zero window; the scheduler decides which ranks stay active
bool llama_dist_compute_windows(const uint32_t * n_layer_window, uint32_t n_world, int32_t n_layer,
                                llama_dist_windows * out /* [n_world] */, int32_t * n_cycles_out = nullptr);

// window (stage) of a rank in a given cycle
// what:    window of one rank in one ring cycle
// used by: process_ubatch_cyclic, decode_dist, model loader
// does:    walks the ring from rank 1 and returns the rank block of the given cycle
// returns: the [lo, hi) range of the rank in that cycle
llama_dist_windows llama_dist_stage(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t cycle);

// true when the layer belongs to the rank under the cyclic layout above
// what:    true when layer il belongs to rank under the cyclic layout
// used by: llama_cparams_owns_layer, tensor loader
// does:    maps il to its cycle and block and compares the block with the rank window
// returns: false for layers outside [0, n_layer)
bool llama_dist_owned(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t n_layer, int32_t il);

// ownership check using a full cparams: distributed ranks use the cyclic layout, single-rank
// contexts keep the plain [window_lo, window_hi) range
struct llama_cparams;
// what:    layer ownership check using the full context parameters
// used by: KV memory filters, graph builders
// does:    cyclic layout when n_world > 1, otherwise the plain [window_lo, window_hi) range
// returns: true when the context builds layer il
bool llama_cparams_owns_layer(const llama_cparams & cparams, int32_t il, int32_t n_layer);

// layer range [lo, hi) a graph builds for this context; window_hi < 0 means n_layer.
// asserts the range is non-empty and inside the model
// what:    graph build range [lo, hi) of a context
// used by: qwen-family graph builders (src/models/*.cpp)
// does:    reads window_lo and window_hi (hi < 0 means n_layer) and asserts the range is valid
// returns: lo and hi are outputs
static inline void llama_dist_window_bounds(const llama_cparams & cparams, int32_t n_layer, int32_t & lo, int32_t & hi) {
    lo = cparams.window_lo;
    hi = cparams.window_hi < 0 ? n_layer : cparams.window_hi;

    GGML_ASSERT(lo >= 0 && lo < hi && hi <= n_layer);
}

// one wire message per ubatch (or a bare control message)
// what:    one wire message of the ring: a ubatch meta, boundary hidden rows, or a control frame
// used by: llama_dist_send, llama_dist_recv, decode_dist, process_ubatch_cyclic
// does:    carries the batch view (tokens, pos, seq ids, logits), the KV ops to apply, the hidden rows and the stage index
// returns: the struct is filled by the sender and read by the receiver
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

// what:    local limits a received ring message is checked against
// used by: llama_dist_msg_check, decode_dist
// does:    carries the receiver's batch shape and ring geometry
// returns: the struct is filled by the receiver from its cparams and model
struct llama_dist_msg_limits {
    uint32_t n_ubatch;   // max tokens in one message
    uint32_t n_pos;      // positions per token (n_pos_per_embd)
    uint32_t n_seq_max;  // max sequence ids per token
    uint32_t n_embd;     // hidden row width in floats
    uint32_t n_cycles;   // ring cycles per chunk
    uint32_t max_ops;    // max KV ops in one message
};

// how many KV ops one received message may carry
static const uint32_t LLAMA_DIST_MAX_OPS = 1024;

// what:    checks the batch fields of a received ring message against the local limits
// used by: decode_dist (worker loop)
// does:    verifies the token, position, sequence, logits, hidden and op sizes and the stage range; peers are not trusted
// returns: nullptr when the message is valid, otherwise a short reason
static inline const char * llama_dist_msg_check(const llama_dist_msg & msg, const llama_dist_msg_limits & lim) {
    if (msg.n_tokens == 0 || msg.n_tokens > lim.n_ubatch) {
        return "n_tokens out of range";
    }
    if (msg.tokens.size() != msg.n_tokens) {
        return "tokens size mismatch";
    }
    if (msg.pos.size() != (size_t) lim.n_pos * msg.n_tokens) {
        return "pos size mismatch";
    }
    if (msg.n_seq_id.size() != msg.n_tokens) {
        return "n_seq_id size mismatch";
    }
    size_t total = 0;
    for (const int32_t n : msg.n_seq_id) {
        if (n < 1 || (uint32_t) n > lim.n_seq_max) {
            return "n_seq_id out of range";
        }
        total += (size_t) n;
    }
    if (total != msg.seq_id.size()) {
        return "seq_id size mismatch";
    }
    if (msg.logits.size() != msg.n_tokens) {
        return "logits size mismatch";
    }
    if (!msg.hidden.empty()) {
        if (lim.n_embd == 0 || msg.hidden.size() % lim.n_embd != 0 ||
                msg.hidden.size() > (size_t) msg.n_tokens * lim.n_embd) {
            return "hidden size mismatch";
        }
    }
    if (msg.ops.size() > lim.max_ops) {
        return "too many ops";
    }
    for (const auto & op : msg.ops) {
        if (op.type < llama_dist_msg::OP_CLEAR || op.type > llama_dist_msg::OP_SEQ_DIV) {
            return "op type out of range";
        }
    }
    if (msg.stage < 0 || (uint32_t) msg.stage >= lim.n_cycles) {
        return "stage out of range";
    }
    return nullptr;
}

struct llama_context;

// socket lifecycle; bind failures abort with a hint about startup order (workers first)
// what:    opens the ZeroMQ sockets of a distributed context and joins the ring
// used by: llama_context ctor
// does:    binds the data and signal sockets, connects to the neighbours, waits for the startup barrier
// returns: aborts on socket failure
void llama_dist_init(struct llama_context * ctx);
// what:    closes the ring of a distributed context
// used by: llama_context dtor
// does:    sends a stop frame along the ring and closes the sockets and the liveness thread
// returns: no return value
void llama_dist_free(struct llama_context * ctx); // sends stop along the ring

// blocking send of one message (key/value multipart frames)
// what:    sends one ring message to the next rank
// used by: decode_dist, process_ubatch_cyclic
// does:    serializes the message into multipart frames and sends them on the data socket
// returns: aborts when the send fails
void llama_dist_send(struct llama_context * ctx, const llama_dist_msg & msg);

// wait for one message; returns false when the ring was stopped or disconnected.
// polls the data socket and the signal ring, so a killed master unblocks workers
// what:    receives one ring message from the previous rank
// used by: decode_dist, process_ubatch_cyclic
// does:    polls the data and signal sockets, parses the frames into msg, answers liveness pings
// returns: false when the ring was stopped or the socket disconnected
bool llama_dist_recv(struct llama_context * ctx, llama_dist_msg & msg);
