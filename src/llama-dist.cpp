//
// distributed inference (world > 1) over layer windows
//
// see src/llama-dist.h for the design and docs/migration-v120.md for the context.
// the ZMQ parts are compiled only with LLAMA_USE_ZMQ (libzmq detected in src/CMakeLists.txt);
// the transport entry points abort otherwise.
//

#include "llama-dist.h"

#include "llama-impl.h"
#include "llama-context.h"
#include "llama-cparams.h"

#include <cstring>

bool llama_dist_compute_windows(
        const uint32_t * n_layer_window, uint32_t n_world, int32_t n_layer,
        llama_dist_windows * out) {
    if (n_world <= 1) {
        return false;
    }

    GGML_ASSERT(n_layer_window != nullptr && out != nullptr);

    uint32_t sum = 0;
    for (uint32_t r = 0; r < n_world; ++r) {
        sum += n_layer_window[r];
    }

    if (sum != (uint32_t) n_layer) {
        LLAMA_LOG_ERROR("%s: sum(n_layer_window) = %u but the model has %d layers - repeating cyclic"
                        " windows of the legacy llama-dist are not supported on this branch\n",
                        __func__, sum, n_layer);
        GGML_ABORT("invalid layer window");
    }

    // the walk starts at rank 1, so rank 0 (master) receives the last slice + the output head
    uint32_t cursor = 0;
    for (uint32_t k = 1; k <= n_world; ++k) {
        const uint32_t r = k % n_world;

        out[r].lo = (int32_t) cursor;
        out[r].hi = (int32_t) (cursor + n_layer_window[r]);

        cursor += n_layer_window[r];
    }

    return true;
}

#ifdef LLAMA_USE_ZMQ

#include "zmq.hpp"
#include "zmq_addon.hpp"

#include <chrono>
#include <thread>

static uint32_t map_rank_to_port(uint32_t rank, uint32_t base_port) {
    return base_port + rank;
}

void llama_dist_init(llama_context * ctx) {
    const llama_cparams & cparams = ctx->get_cparams();

    GGML_ASSERT(cparams.n_world > 1);

    ctx->dist_zctx     = new zmq::context_t(2);
    ctx->dist_send     = new zmq::socket_t(*ctx->dist_zctx, zmq::socket_type::push);
    ctx->dist_recv     = new zmq::socket_t(*ctx->dist_zctx, zmq::socket_type::pull);
    ctx->dist_sig_recv = new zmq::socket_t(*ctx->dist_zctx, zmq::socket_type::pull);

    // never block close(): a peer that is gone (worker started without a master, or the
    // master exited first) would otherwise hang ~llama_context on unresolved connections
    for (zmq::socket_t * s : { ctx->dist_send, ctx->dist_recv, ctx->dist_sig_recv }) {
        s->set(zmq::sockopt::linger, 0);
    }

    const uint32_t rank      = cparams.rank;
    const uint32_t n_world   = cparams.n_world;
    const uint32_t next_rank = (rank + 1) % n_world;

    const std::string recv_endp   = "tcp://*:"                          + std::to_string(map_rank_to_port(rank,       cparams.data_port));
    const std::string send_endp   = "tcp://" + cparams.next_node_ip + ":" + std::to_string(map_rank_to_port(next_rank, cparams.data_port));
    const std::string sig_endp    = "tcp://*:"                          + std::to_string(map_rank_to_port(rank,       cparams.signal_port));
    const std::string sig_send_ep = "tcp://" + cparams.next_node_ip + ":" + std::to_string(map_rank_to_port(next_rank, cparams.signal_port));

    try {
        ctx->dist_recv->bind(recv_endp);
        ctx->dist_sig_recv->bind(sig_endp);

        // for the signal ring each sender also needs a plain push socket. the data ring's
        // send socket cannot be reused because stop must overtake a full data pipe
        ctx->dist_sig_send = new zmq::socket_t(*ctx->dist_zctx, zmq::socket_type::push);
        ctx->dist_sig_send->set(zmq::sockopt::linger, 0);
        ctx->dist_sig_send->connect(sig_send_ep);

        ctx->dist_send->connect(send_endp);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_ERROR("%s: socket setup failed: %s (start the workers before the master)\n", __func__, e.what());
        GGML_ABORT("distributed init failed");
    }

    // let the peers settle before the first connect races in (same as the legacy branch)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // drop stale frames left by a previous run (e.g. a stop that was queued while no peer was bound).
    // poll first: the vendored cppzmq recv_multipart may not return on EAGAIN otherwise
    for (zmq::socket_t * s : { ctx->dist_recv, ctx->dist_sig_recv }) {
        while (true) {
            zmq::pollitem_t item{* s, 0, ZMQ_POLLIN, 0};
            zmq::poll(&item, 1, std::chrono::milliseconds(0));

            if (!(item.revents & ZMQ_POLLIN)) {
                break;
            }

            std::vector<zmq::message_t> msgs;
            if (!zmq::recv_multipart(*s, std::back_inserter(msgs), zmq::recv_flags::none)) {
                break;
            }
        }
    }

    LLAMA_LOG_INFO("%s: rank = %u, world = %u, window = [%d, %d), ring: %s -> %u, %u <- %s\n",
            __func__, rank, n_world, cparams.window_lo, cparams.window_hi,
            cparams.next_node_ip.c_str(), map_rank_to_port(next_rank, cparams.data_port),
            map_rank_to_port(rank, cparams.data_port), cparams.master_ip.c_str());
}

static void send_frames(zmq::socket_t & socket, std::vector<zmq::message_t> & msgs) {
    try {
        zmq::send_multipart(socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_ERROR("%s: send failed: %s\n", __func__, e.what());
        GGML_ABORT("distributed send failed");
    }
}

static void add_kv(std::vector<zmq::message_t> & msgs, const char * key, const void * data, size_t size) {
    msgs.emplace_back(key, strlen(key));
    msgs.emplace_back(data, size);
}

static void add_vec(std::vector<zmq::message_t> & msgs, const char * key, const std::vector<int32_t> & v) {
    if (!v.empty()) {
        add_kv(msgs, key, v.data(), v.size() * sizeof(int32_t));
    }
}

void llama_dist_send(llama_context * ctx, const llama_dist_msg & msg) {
    std::vector<zmq::message_t> msgs;

    if (msg.stop) {
        msgs.emplace_back("stop", strlen("stop"));
        send_frames(*ctx->dist_send, msgs);
        return;
    }

    msgs.emplace_back("decode", strlen("decode"));

    add_kv(msgs, "n_tokens", &msg.n_tokens, sizeof(msg.n_tokens));

    add_vec(msgs, "tokens",   msg.tokens);
    add_vec(msgs, "pos",      msg.pos);
    add_vec(msgs, "n_seq_id", msg.n_seq_id);
    add_vec(msgs, "seq_id",   msg.seq_id);

    if (!msg.logits.empty()) {
        add_kv(msgs, "logits", msg.logits.data(), msg.logits.size());
    }

    if (!msg.hidden.empty()) {
        add_kv(msgs, "hidden", msg.hidden.data(), msg.hidden.size() * sizeof(float));
    }

    if (!msg.ops.empty()) {
        add_kv(msgs, "ops", msg.ops.data(), msg.ops.size() * sizeof(llama_dist_msg::op));
    }

    if (msg.hello) {
        add_kv(msgs, "hello", &msg.hello, sizeof(msg.hello));
        add_vec(msgs, "hello_params", { msg.n_ctx, msg.n_batch, msg.n_ubatch, msg.n_layer, msg.n_embd, msg.world });
    }

    add_kv(msgs, "chunk", &msg.chunk, sizeof(msg.chunk));

    send_frames(*ctx->dist_send, msgs);
}

static int32_t u32_from(const zmq::message_t & m) {
    int32_t v = 0;
    GGML_ASSERT(m.size() == sizeof(v));
    std::memcpy(&v, m.data(), sizeof(v));
    return v;
}

static void vec_from(std::vector<int32_t> & dst, const zmq::message_t & m) {
    dst.resize(m.size() / sizeof(int32_t));
    if (!dst.empty()) {
        std::memcpy(dst.data(), m.data(), m.size());
    }
}

bool llama_dist_recv(llama_context * ctx, llama_dist_msg & msg) {
    while (true) {
        zmq::pollitem_t items[] = {
            { *ctx->dist_recv,     0, ZMQ_POLLIN, 0 },
            { *ctx->dist_sig_recv, 0, ZMQ_POLLIN, 0 },
        };

        try {
            zmq::poll(items, 2, std::chrono::milliseconds(500));
        } catch (const zmq::error_t &) {
            return false; // context terminated
        }

        if (ctx->dist_stop.load()) {
            return false; // stop requested (e.g. signal handler in the app)
        }

        if (items[1].revents & ZMQ_POLLIN) {
            zmq::message_t m;
            (void) ctx->dist_sig_recv->recv(m);
            return false; // master signalled stop
        }

        if (!(items[0].revents & ZMQ_POLLIN)) {
            continue;
        }

        std::vector<zmq::message_t> msgs;
        if (!zmq::recv_multipart(*ctx->dist_recv, std::back_inserter(msgs)) || msgs.empty()) {
            return false;
        }

        if (msgs[0].to_string() == "stop") {
            // forward along the ring so the remaining workers also exit, then quit
            llama_dist_msg fwd;
            fwd.stop = 1;
            llama_dist_send(ctx, fwd);
            return false;
        }

        GGML_ASSERT(msgs[0].to_string() == "decode");

        msg = llama_dist_msg();

        for (size_t i = 1; i + 1 < msgs.size(); i += 2) {
            const std::string key  = msgs[i].to_string();
            zmq::message_t  & data = msgs[i + 1];

            if      (key == "n_tokens") { msg.n_tokens = (uint32_t) u32_from(data); }
            else if (key == "tokens")   { vec_from(msg.tokens, data); }
            else if (key == "pos")      { vec_from(msg.pos, data); }
            else if (key == "n_seq_id") { vec_from(msg.n_seq_id, data); }
            else if (key == "seq_id")   { vec_from(msg.seq_id, data); }
            else if (key == "chunk")    { msg.chunk = u32_from(data); }
            else if (key == "logits") {
                msg.logits.resize(data.size());
                std::memcpy(msg.logits.data(), data.data(), data.size());
            }
            else if (key == "hidden") {
                msg.hidden.resize(data.size() / sizeof(float));
                std::memcpy(msg.hidden.data(), data.data(), data.size());
            }
            else if (key == "ops") {
                msg.ops.resize(data.size() / sizeof(llama_dist_msg::op));
                std::memcpy(msg.ops.data(), data.data(), data.size());
            }
            else if (key == "hello") { msg.hello = 1; }
            else if (key == "hello_params") {
                GGML_ASSERT(data.size() == 6 * sizeof(int32_t));
                int32_t p[6];
                std::memcpy(p, data.data(), sizeof(p));
                msg.n_ctx    = p[0];
                msg.n_batch  = p[1];
                msg.n_ubatch = p[2];
                msg.n_layer  = p[3];
                msg.n_embd   = p[4];
                msg.world    = p[5];
            }
        }

        return true;
    }
}

void llama_dist_free(llama_context * ctx) {
    if (ctx->dist_zctx == nullptr) {
        return;
    }

    if (ctx->dist_sig_send != nullptr) {
        try {
            zmq::message_t m("stop", strlen("stop"));
            ctx->dist_sig_send->send(m, zmq::send_flags::none);
        } catch (const zmq::error_t &) {
            ;
        }
    }

    delete ctx->dist_send;
    delete ctx->dist_recv;
    delete ctx->dist_sig_send;
    delete ctx->dist_sig_recv;
    delete ctx->dist_zctx;

    ctx->dist_send     = nullptr;
    ctx->dist_recv     = nullptr;
    ctx->dist_sig_send = nullptr;
    ctx->dist_sig_recv = nullptr;
    ctx->dist_zctx     = nullptr;
}

#else // LLAMA_USE_ZMQ

static void llama_dist_no_zmq(const char * func) {
    GGML_ABORT("%s: libllama was built without libzmq - distributed inference (world > 1) is unavailable\n",
            func);
}

void llama_dist_init(llama_context * ctx) { llama_dist_no_zmq(__func__); }
void llama_dist_free(llama_context * ctx) { if (ctx->get_cparams().n_world > 1) llama_dist_no_zmq(__func__); }
void llama_dist_send(llama_context * ctx, const llama_dist_msg &) { llama_dist_no_zmq(__func__); }
bool llama_dist_recv(llama_context * ctx, llama_dist_msg &) { llama_dist_no_zmq(__func__); return false; }

#endif // LLAMA_USE_ZMQ
