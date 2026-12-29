//
// distributed inference (world > 1) over layer windows
//
// see src/prima-dist.h for the design.
// the ZMQ parts are compiled only with LLAMA_USE_ZMQ (libzmq detected in src/CMakeLists.txt);
// the transport entry points abort otherwise.
//

#include "prima-dist.h"

#include "llama-impl.h"
#include "llama-context.h"
#include "llama-cparams.h"
#include "llama-model.h"

#include <cstdlib>
#include <cstring>
#include <numeric>
#include <algorithm>

// number of layers in one ring cycle: sum(n_layer_window). idle ranks (w = 0) are tolerated here;
// llama_dist_compute_windows rejects them, the scheduler decides which ranks stay active
// what:    sum of the window sizes of all ranks
// used by: llama_dist_compute_windows, llama_dist_owned
// does:    adds n_layer_window[r] over the ranks
// returns: the cycle size S
static uint32_t dist_cycle_size(const uint32_t * n_layer_window, uint32_t n_world) {
    uint32_t sum = 0;
    for (uint32_t r = 0; r < n_world; ++r) {
        sum += n_layer_window[r];
    }
    return sum;
}

// what:    computes the per-rank layer windows of cycle 0
// used by: llama_context ctor
// does:    see prima-dist.h
// returns: see prima-dist.h
bool llama_dist_compute_windows(
        const uint32_t * n_layer_window, uint32_t n_world, int32_t n_layer,
        llama_dist_windows * out, int32_t * n_cycles_out) {
    if (n_world <= 1) {
        return false;
    }

    GGML_ASSERT(n_layer_window != nullptr && out != nullptr);

    for (uint32_t r = 0; r < n_world; ++r) {
        if (n_layer_window[r] == 0) {
            LLAMA_LOG_ERROR("%s: rank %u has n_layer_window = 0 - every active rank needs at least one"
                            " layer (idle ranks are created by the scheduler's device removal)\n", __func__, r);
            GGML_ABORT("invalid layer window");
        }
    }

    const uint32_t cycle = dist_cycle_size(n_layer_window, n_world);

    if (n_layer <= 0 || (uint32_t) n_layer % cycle != 0) {
        LLAMA_LOG_ERROR("%s: sum(n_layer_window) = %u but the model has %d layers - the cycle size must"
                        " divide n_layer (cyclic piped-ring layout, n_layer = k * sum(w))\n",
                        __func__, cycle, n_layer);
        GGML_ABORT("invalid layer window");
    }

    // the walk starts at rank 1, so rank 0 (master) receives the last slice + the output head
    for (uint32_t k = 1; k <= n_world; ++k) {
        const llama_dist_windows st = llama_dist_stage(k % n_world, n_world, n_layer_window, 0);

        out[k % n_world] = st;
    }

    if (n_cycles_out) {
        *n_cycles_out = (int32_t) ((uint32_t) n_layer / cycle);
    }

    return true;
}

// what:    window of one rank in one ring cycle
// used by: process_ubatch_cyclic, decode_dist, tensor loader
// does:    walks the ring from rank 1 and returns the rank block of the cycle
// returns: the [lo, hi) range
llama_dist_windows llama_dist_stage(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t cycle) {
    const uint32_t S = dist_cycle_size(n_layer_window, n_world);

    // offset of the rank's block inside the cycle (walk order: 1, 2, ..., n_world-1, 0)
    uint32_t prefix = 0;
    for (uint32_t k = 1; k < n_world; ++k) {
        const uint32_t r = k % n_world;
        if (r == rank) {
            break;
        }
        prefix += n_layer_window[r];
    }

    llama_dist_windows res;
    res.lo = (int32_t) (cycle * S + prefix);
    res.hi = res.lo + (int32_t) n_layer_window[rank];

    return res;
}

// what:    layer ownership under the cyclic layout
// used by: llama_cparams_owns_layer, tensor loader
// does:    maps the layer to its cycle and block, compares the block with the rank window
// returns: false outside [0, n_layer)
bool llama_dist_owned(uint32_t rank, uint32_t n_world, const uint32_t * n_layer_window, int32_t n_layer, int32_t il) {
    if (n_world <= 1 || il < 0 || il >= n_layer) {
        return n_world <= 1;
    }

    const uint32_t S = dist_cycle_size(n_layer_window, n_world);
    if ((uint32_t) n_layer % S != 0) {
        return false;
    }

    const uint32_t pos = (uint32_t) il % S;

    uint32_t cum = 0;
    for (uint32_t k = 1; k <= n_world; ++k) {
        const uint32_t r = k % n_world;
        cum += n_layer_window[r];
        if (pos < cum) {
            return r == rank;
        }
    }

    return false;
}

// what:    ownership check with full context parameters
// used by: KV memory filters, graph builders
// does:    cyclic layout when n_world > 1, plain window otherwise
// returns: true when the layer is built here
bool llama_cparams_owns_layer(const llama_cparams & cparams, int32_t il, int32_t n_layer) {
    if (cparams.n_world > 1) {
        return llama_dist_owned(cparams.rank, cparams.n_world, cparams.n_layer_window.data(), n_layer, il);
    }

    const int32_t hi = cparams.window_hi < 0 ? n_layer : cparams.window_hi;

    return il >= cparams.window_lo && il < hi;
}

#ifdef LLAMA_USE_ZMQ

#include "zmq.hpp"
#include "zmq_addon.hpp"

#include <chrono>
#include <thread>

// what:    socket port of a rank
// used by: llama_dist_init
// does:    returns base_port + rank
// returns: the port number
static uint32_t map_rank_to_port(uint32_t rank, uint32_t base_port) {
    return base_port + rank;
}

// ring liveness. the master sends a ping around the original ring every kDistPingMs; each rank
// forwards it and the master consumes its own ping when it comes back, so a ping in the master's
// queue proves that the whole ring is alive. a rank that waits without any frame fails after the
// idle timeout, but only once the ring has been seen: before that the startup timeout applies,
// because the ranks load their windows after the master has started the ring
static const int kDistPingMs = 1000;

// what:    reads a timeout from the environment
// used by: dist_idle_timeout
// does:    parses the variable as seconds, falls back to def, at least 1 s
// returns: the timeout
static std::chrono::seconds dist_env_seconds(const char * name, int64_t def) {
    const char * v = getenv(name);
    return std::chrono::seconds(v && *v ? std::max<int64_t>(1, atoll(v)) : def);
}

// what:    receive timeout of the ring
// used by: dist_idle_expired, dist_wait_ring
// does:    startup timeout until the first ping returns, then the idle timeout (LLAMA_DIST_IDLE_TIMEOUT, 30 s)
// returns: the timeout
static std::chrono::seconds dist_idle_timeout(bool ring_seen) {
    static const std::chrono::seconds idle    = dist_env_seconds("LLAMA_DIST_IDLE_TIMEOUT", 30);
    static const std::chrono::seconds startup = dist_env_seconds("LLAMA_DIST_STARTUP_TIMEOUT", 600);
    return ring_seen ? idle : startup;
}

// what:    true when the ring was silent longer than the timeout
// used by: the receive loop of llama_dist_recv
// does:    compares now - last with dist_idle_timeout
// returns: true on expiry
static bool dist_idle_expired(bool ring_seen, std::chrono::steady_clock::time_point last) {
    return std::chrono::steady_clock::now() - last >= dist_idle_timeout(ring_seen);
}

// what:    liveness thread of the master
// used by: llama_dist_init
// does:    pushes a ping frame to the next rank every kDistPingMs until stop is set
// returns: runs in its own thread
static void dist_ping_loop(std::string endp, std::atomic<bool> * stop) {
    zmq::context_t zctx(1);
    zmq::socket_t  push(zctx, zmq::socket_type::push);
    push.set(zmq::sockopt::linger, 0);
    // a dead next rank must not block the join in llama_dist_free
    push.set(zmq::sockopt::sndtimeo, 500);
    push.connect(endp);

    const uint32_t origin = 0;
    while (!stop->load()) {
        std::vector<zmq::message_t> msgs;
        msgs.emplace_back("ping", strlen("ping"));
        msgs.emplace_back(&origin, sizeof(origin));
        try {
            zmq::send_multipart(push, msgs);
        } catch (const zmq::error_t &) {
            ;
        }

        for (int waited = 0; waited < kDistPingMs && !stop->load(); waited += 50) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
}

// the master waits until its own ping came around the ring. a ping is only forwarded from inside
// llama_dist_recv, which every worker reaches after its init drain, so no decode message can be
// dropped by a peer that is still starting up
// what:    start barrier: the master waits for its own ping to come back around the ring
// used by: llama_dist_init on rank 0
// does:    polls the data socket until the origin ping returns, aborts after the startup timeout
// returns: returns when the ring closed
static void dist_wait_ring(llama_context * ctx) {
    const auto t0 = std::chrono::steady_clock::now();

    while (true) {
        zmq::pollitem_t item{ *ctx->dist_recv, 0, ZMQ_POLLIN, 0 };
        try {
            zmq::poll(&item, 1, std::chrono::milliseconds(500));
        } catch (const zmq::error_t &) {
            GGML_ABORT("%s: ring wait interrupted", __func__);
        }

        if (item.revents & ZMQ_POLLIN) {
            std::vector<zmq::message_t> msgs;
            if (!zmq::recv_multipart(*ctx->dist_recv, std::back_inserter(msgs)) || msgs.size() < 2) {
                continue;
            }
            uint32_t origin = 0;
            if (msgs[0].to_string() == "ping" && msgs[1].size() == sizeof(origin)) {
                std::memcpy(&origin, msgs[1].data(), sizeof(origin));
                if (origin == 0) {
                    ctx->dist_ring_seen = true;
                    return;
                }
            }
        }

        if (std::chrono::steady_clock::now() - t0 >= dist_idle_timeout(false)) {
            GGML_ABORT("%s: the ring did not close within the startup timeout (a rank is missing)", __func__);
        }
    }
}

// what:    opens the sockets and joins the ring of a distributed context
// used by: llama_context ctor
// does:    creates data and signal sockets, drains stale frames, starts the ping thread on rank 0, waits for the ring
// returns: no value; aborts on socket failure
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

    // the sockets run on the original ring: weak ranks removed by the scheduler still relay
    const uint32_t rank      = cparams.orig_world ? cparams.orig_rank  : cparams.rank;
    const uint32_t n_world   = cparams.orig_world ? cparams.orig_world : cparams.n_world;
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

    if (rank == 0) {
        ctx->dist_ping = std::thread(dist_ping_loop, send_endp, &ctx->dist_ping_stop);
        dist_wait_ring(ctx);
    }

    LLAMA_LOG_INFO("%s: rank = %u, world = %u, window = [%d, %d), ring: %s -> %u, %u <- %s\n",
            __func__, rank, n_world, cparams.window_lo, cparams.window_hi,
            cparams.next_node_ip.c_str(), map_rank_to_port(next_rank, cparams.data_port),
            map_rank_to_port(rank, cparams.data_port), cparams.master_ip.c_str());
}

// what:    sends one multipart message
// used by: llama_dist_send, the liveness thread
// does:    calls zmq::send_multipart, aborts on error
// returns: no value
static void send_frames(zmq::socket_t & socket, std::vector<zmq::message_t> & msgs) {
    try {
        zmq::send_multipart(socket, msgs);
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_ERROR("%s: send failed: %s\n", __func__, e.what());
        GGML_ABORT("distributed send failed");
    }
}

// what:    appends a named frame
// used by: llama_dist_send
// does:    pushes the key and the payload as two frames
// returns: no value
static void add_kv(std::vector<zmq::message_t> & msgs, const char * key, const void * data, size_t size) {
    msgs.emplace_back(key, strlen(key));
    msgs.emplace_back(data, size);
}

// what:    appends an int vector as a named frame
// used by: llama_dist_send
// does:    skips empty vectors, otherwise calls add_kv
// returns: no value
static void add_vec(std::vector<zmq::message_t> & msgs, const char * key, const std::vector<int32_t> & v) {
    if (!v.empty()) {
        add_kv(msgs, key, v.data(), v.size() * sizeof(int32_t));
    }
}

// what:    sends one ring message
// used by: decode_dist, process_ubatch_cyclic
// does:    frames the meta fields, the KV ops and the hidden rows and sends them on the data socket; a stop message sends only the stop frame
// returns: no value; aborts on a socket error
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
        add_vec(msgs, "hello_params", { msg.n_ctx, msg.n_batch, msg.n_ubatch, msg.n_layer, msg.n_embd, msg.world, msg.cycles });
    }

    add_kv(msgs, "chunk", &msg.chunk, sizeof(msg.chunk));
    add_kv(msgs, "stage", &msg.stage, sizeof(msg.stage));

    send_frames(*ctx->dist_send, msgs);
}

// what:    reads a 32-bit integer from a frame
// used by: llama_dist_recv
// does:    copies the payload when the frame has exactly one int32
// returns: true on success; false when the frame size is wrong
static bool u32_from(const zmq::message_t & m, int32_t & v) {
    if (m.size() != sizeof(v)) {
        return false;
    }
    std::memcpy(&v, m.data(), sizeof(v));
    return true;
}

// what:    reads an int vector from a frame
// used by: llama_dist_recv
// does:    checks the payload is whole int32 values within max_elems, then resizes dst and copies
// returns: true on success; false when the frame size is wrong or too large
static bool vec_from(std::vector<int32_t> & dst, const zmq::message_t & m, size_t max_elems) {
    if (m.size() % sizeof(int32_t) != 0 || m.size() / sizeof(int32_t) > max_elems) {
        return false;
    }
    dst.resize(m.size() / sizeof(int32_t));
    if (!dst.empty()) {
        std::memcpy(dst.data(), m.data(), m.size());
    }
    return true;
}

// what:    receives one ring message
// used by: decode_dist, process_ubatch_cyclic
// does:    polls the data and signal sockets, parses the frames into msg, forwards ping frames, applies the idle timeout
// returns: false when the ring was stopped or disconnected, true otherwise
bool llama_dist_recv(llama_context * ctx, llama_dist_msg & msg) {
    const llama_cparams & cp = ctx->get_cparams();
    const llama_hparams & hp = ctx->get_model().hparams;
    const uint32_t own_rank = cp.orig_world ? cp.orig_rank : cp.rank;
    const uint32_t n_pos    = hp.n_pos_per_embd();
    const uint32_t n_embd   = (uint32_t) hp.n_embd;
    auto t_last = std::chrono::steady_clock::now();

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
            if (dist_idle_expired(ctx->dist_ring_seen, t_last)) {
                LLAMA_LOG_ERROR("%s: rank %u lost the ring: no frame for %lld s\n", __func__, own_rank,
                        (long long) dist_idle_timeout(ctx->dist_ring_seen).count());
                std::exit(1);
            }
            continue;
        }

        std::vector<zmq::message_t> msgs;
        if (!zmq::recv_multipart(*ctx->dist_recv, std::back_inserter(msgs)) || msgs.empty()) {
            return false;
        }

        t_last = std::chrono::steady_clock::now();
        ctx->dist_ring_seen = true;

        if (msgs[0].to_string() == "ping") {
            uint32_t origin = 0;
            if (msgs.size() >= 2 && msgs[1].size() == sizeof(origin)) {
                std::memcpy(&origin, msgs[1].data(), sizeof(origin));
            }
            if (origin != own_rank) {
                send_frames(*ctx->dist_send, msgs);
            }
            continue;
        }

        if (msgs[0].to_string() == "stop") {
            // forward along the ring so the remaining workers also exit, then quit
            llama_dist_msg fwd;
            fwd.stop = 1;
            llama_dist_send(ctx, fwd);
            return false;
        }

        if (msgs[0].to_string() != "decode" || (msgs.size() - 1) % 2 != 0) {
            LLAMA_LOG_ERROR("%s: malformed ring message: bad command or frame count\n", __func__);
            return false;
        }

        msg = llama_dist_msg();

        bool ok = true;

        for (size_t i = 1; ok && i + 1 < msgs.size(); i += 2) {
            const std::string key  = msgs[i].to_string();
            zmq::message_t  & data = msgs[i + 1];

            if (key == "n_tokens") {
                int32_t v = 0;
                ok = u32_from(data, v) && v > 0 && (uint32_t) v <= cp.n_ubatch;
                msg.n_tokens = (uint32_t) v;
            }
            else if (key == "tokens")   { ok = vec_from(msg.tokens,   data, cp.n_ubatch); }
            else if (key == "pos")      { ok = vec_from(msg.pos,      data, (size_t) cp.n_ubatch * n_pos); }
            else if (key == "n_seq_id") { ok = vec_from(msg.n_seq_id, data, cp.n_ubatch); }
            else if (key == "seq_id")   { ok = vec_from(msg.seq_id,   data, (size_t) cp.n_ubatch * cp.n_seq_max); }
            else if (key == "chunk")    { ok = u32_from(data, msg.chunk); }
            else if (key == "stage")    { ok = u32_from(data, msg.stage); }
            else if (key == "logits") {
                ok = data.size() <= cp.n_ubatch;
                if (ok) {
                    msg.logits.resize(data.size());
                    if (!msg.logits.empty()) {
                        std::memcpy(msg.logits.data(), data.data(), data.size());
                    }
                }
            }
            else if (key == "hidden") {
                ok = data.size() % sizeof(float) == 0 &&
                        data.size() / sizeof(float) <= (size_t) cp.n_ubatch * n_embd;
                if (ok) {
                    msg.hidden.resize(data.size() / sizeof(float));
                    if (!msg.hidden.empty()) {
                        std::memcpy(msg.hidden.data(), data.data(), data.size());
                    }
                }
            }
            else if (key == "ops") {
                ok = data.size() % sizeof(llama_dist_msg::op) == 0 &&
                        data.size() / sizeof(llama_dist_msg::op) <= LLAMA_DIST_MAX_OPS;
                if (ok) {
                    msg.ops.resize(data.size() / sizeof(llama_dist_msg::op));
                    if (!msg.ops.empty()) {
                        std::memcpy(msg.ops.data(), data.data(), data.size());
                    }
                }
            }
            else if (key == "hello") { msg.hello = 1; }
            else if (key == "hello_params") {
                ok = data.size() == 7 * sizeof(int32_t);
                if (ok) {
                    int32_t p[7];
                    std::memcpy(p, data.data(), sizeof(p));
                    msg.n_ctx    = p[0];
                    msg.n_batch  = p[1];
                    msg.n_ubatch = p[2];
                    msg.n_layer  = p[3];
                    msg.n_embd   = p[4];
                    msg.world    = p[5];
                    msg.cycles   = p[6];
                }
            }
        }

        if (!ok) {
            LLAMA_LOG_ERROR("%s: malformed ring message: bad frame payload or size\n", __func__);
            return false;
        }

        return true;
    }
}

// what:    closes the ring of a distributed context
// used by: llama_context dtor
// does:    stops the liveness thread, sends stop along the ring, closes and deletes the sockets and the zmq context
// returns: no value
void llama_dist_free(llama_context * ctx) {
    if (ctx->dist_zctx == nullptr) {
        return;
    }

    ctx->dist_ping_stop = true;
    if (ctx->dist_ping.joinable()) {
        ctx->dist_ping.join();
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


//
// auto-scheduler negotiation (before the windowed contexts exist)
//
// ports: reports flow downstream->upstream on data_port+64+r, assignments flow
// master->workers on data_port+128+r. one-shot sockets, linger 0, closed at exit
//
// what:    relays the ring for a rank removed by the scheduler
// used by: llama_context_params from the CLI when the rank has no layers
// does:    forwards data and signal frames between the original neighbours until a stop frame passes or the previous rank leaves
// returns: false on a socket error
bool prima_dist_relay(const llama_context_params * cparams) {
    const uint32_t rank      = cparams->orig_world ? cparams->orig_rank  : cparams->rank;
    const uint32_t n_world   = cparams->orig_world ? cparams->orig_world : cparams->n_world;
    const uint32_t next_rank = (rank + 1) % n_world;

    const std::string next_ip = cparams->next_node_ip ? cparams->next_node_ip : "127.0.0.1";

    zmq::context_t zctx(1);

    zmq::socket_t data_in (zctx, zmq::socket_type::pull);
    zmq::socket_t sig_in  (zctx, zmq::socket_type::pull);
    zmq::socket_t data_out(zctx, zmq::socket_type::push);
    zmq::socket_t sig_out (zctx, zmq::socket_type::push);

    data_in.set(zmq::sockopt::linger, 0);
    sig_in.set(zmq::sockopt::linger, 0);
    // a forwarded stop must reach the next rank even if this process exits right after it
    data_out.set(zmq::sockopt::linger, 5000);
    sig_out.set(zmq::sockopt::linger, 5000);

    try {
        data_in.bind("tcp://*:" + std::to_string(map_rank_to_port(rank, cparams->data_port)));
        sig_in.bind("tcp://*:" + std::to_string(map_rank_to_port(rank, cparams->signal_port)));
        data_out.connect("tcp://" + next_ip + ":" + std::to_string(map_rank_to_port(next_rank, cparams->data_port)));
        sig_out.connect("tcp://" + next_ip + ":" + std::to_string(map_rank_to_port(next_rank, cparams->signal_port)));
    } catch (const zmq::error_t & e) {
        LLAMA_LOG_ERROR("%s: forwarder socket setup failed: %s\n", __func__, e.what());
        return false;
    }

    LLAMA_LOG_INFO("%s: rank %u of %u has no layers, relaying the ring to %s:%u\n",
            __func__, rank, n_world, next_ip.c_str(), map_rank_to_port(next_rank, cparams->data_port));

    bool ring_seen = false;
    auto t_last = std::chrono::steady_clock::now();

    while (true) {
        zmq::pollitem_t items[] = {
            { data_in, 0, ZMQ_POLLIN, 0 },
            { sig_in,  0, ZMQ_POLLIN, 0 },
        };

        try {
            zmq::poll(items, 2, std::chrono::milliseconds(500));
        } catch (const zmq::error_t &) {
            return false;
        }

        if (items[1].revents & ZMQ_POLLIN) {
            std::vector<zmq::message_t> msgs;
            if (!zmq::recv_multipart(sig_in, std::back_inserter(msgs)) || msgs.empty()) {
                return false;
            }
            send_frames(sig_out, msgs);
            return true; // the master signalled stop
        }

        if (items[0].revents & ZMQ_POLLIN) {
            std::vector<zmq::message_t> msgs;
            if (!zmq::recv_multipart(data_in, std::back_inserter(msgs)) || msgs.empty()) {
                return false;
            }
            t_last   = std::chrono::steady_clock::now();
            ring_seen = true;

            const bool stop = msgs[0].to_string() == "stop";
            send_frames(data_out, msgs);
            if (stop) {
                return true;
            }
        } else if (dist_idle_expired(ring_seen, t_last)) {
            LLAMA_LOG_ERROR("%s: rank %u lost the ring: no frame for %lld s\n", __func__, rank,
                    (long long) dist_idle_timeout(ring_seen).count());
            return false;
        }
    }
}

// what:    proportional layer split from measured decode speeds
// used by: common_init_from_params when no -lw is given and HiGHS is off
// does:    exchanges the speeds over the ring, computes contiguous layer counts on the master with the shared-KV rule, fills cparams
// returns: no value; cparams->n_layer_window is set on every rank
// notes:   TODO: the proportional fallback builds no cycle table, so -k > 1 without HiGHS is refused
void prima_dist_negotiate_windows(const llama_model * model, llama_context_params * cparams, double tps) {
    const uint32_t world = cparams->n_world;
    const uint32_t rank  = cparams->rank;

    if (world <= 1) {
        return;
    }

    const int32_t n_layer   = llama_model_n_layer(model);
    const int32_t from_start = prima_model_n_layer_kv_from_start(model);

    GGML_ASSERT(world <= LLAMA_MAX_WORLD);
    GGML_ASSERT((uint32_t) n_layer >= world && "auto-schedule: more ranks than layers");

    zmq::context_t zctx(1);

    auto report_port  = [&](uint32_t r) { return "tcp://*:" + std::to_string(cparams->data_port + 64 + r); };
    auto assign_port  = [&](uint32_t r) { return "tcp://*:" + std::to_string(cparams->data_port + 128 + r); };
    auto assign_peer  = [&](uint32_t r) { return "tcp://" + std::string(cparams->next_node_ip) + ":" + std::to_string(cparams->data_port + 128 + r); };

    std::vector<double> speed(world, 0.0);
    std::vector<uint32_t> lw(LLAMA_MAX_WORLD, 0);

    if (rank == 0) {
        zmq::socket_t pull(zctx, zmq::socket_type::pull);
        pull.set(zmq::sockopt::linger, 0);
        // the report also lingers up to 10 min on the sender side; a dead rank must fail loudly
        pull.set(zmq::sockopt::rcvtimeo, 600000);
        pull.bind(report_port(0));

        speed[0] = tps;
        for (uint32_t i = 1; i < world; ++i) {
            zmq::message_t m;
            if (!pull.recv(m, zmq::recv_flags::none)) {
                GGML_ABORT("%s: lost contact with rank %u during speed collection", __func__, i);
            }
            GGML_ASSERT(m.size() == 2*sizeof(uint32_t) + sizeof(double)); // padded rank, tps
            uint32_t r; double s;
            std::memcpy(&r, m.data(), sizeof(r));
            std::memcpy(&s, (char *) m.data() + 2*sizeof(uint32_t), sizeof(s));
            GGML_ASSERT(r < world);
            speed[r] = s;
        }

        // partition: proportional to measured decode speed. models with shared KV
        // (gemma3n/gemma4) need the whole shared region inside the last window (master
        // tail), so the non-master ranks split only the [0, prefix) plain layers
        double total = 0.0;
        for (uint32_t i = 0; i < world; ++i) {
            if (speed[i] <= 0.0) { GGML_ABORT("%s: rank %u reported invalid speed", __func__, i); }
            total += speed[i];
        }

        const int32_t prefix_cap = from_start >= 0 && from_start < n_layer
            ? std::max(1, (int) from_start - 2)
            : n_layer;

        if (prefix_cap < n_layer) {
            if ((uint32_t) prefix_cap < world - 1) {
                GGML_ABORT("%s: shared-KV model has only %d splittable layers for %u ranks", __func__, prefix_cap, world);
            }
            double s_pre = 0.0;
            for (uint32_t i = 1; i < world; ++i) {
                s_pre += speed[i];
            }
            // layers outside the master tail, proportional; then the tail takes the rest
            int32_t assigned = 0;
            for (uint32_t i = 1; i + 1 < world; ++i) {
                lw[i] = std::max<uint32_t>(1, (uint32_t) std::llround((double) prefix_cap * speed[i] / s_pre));
                assigned += lw[i];
            }
            lw[world - 1] = prefix_cap - assigned; // start of the master tail
            lw[0] = n_layer - prefix_cap;          // master owns the shared region + head
        } else {
            // largest remainder proportional split; the master absorbs the rounding
            uint32_t used = 0;
            for (uint32_t i = 1; i < world; ++i) {
                double ideal = (double) n_layer * speed[i] / total;
                lw[i] = std::max<uint32_t>(1, (uint32_t) std::floor(ideal));
                used += lw[i];
            }
            if (used >= (uint32_t) n_layer) {
                GGML_ABORT("%s: degenerate partition", __func__);
            }
            lw[0] = n_layer - used;
        }

        uint32_t check = std::accumulate(lw.begin(), lw.begin() + world, 0u);
        GGML_ASSERT((int32_t) check == n_layer);

        // broadcast the full table to rank 1, which forwards it along the ring.
        // linger keeps the message queued until the peer binds its PULL
        zmq::socket_t push(zctx, zmq::socket_type::push);
        push.set(zmq::sockopt::linger, 600000);
        push.connect(assign_peer(1));
        push.send(zmq::buffer(lw), zmq::send_flags::none);
    } else {
        zmq::socket_t push_rep(zctx, zmq::socket_type::push);
        zmq::socket_t pull_assign(zctx, zmq::socket_type::pull);

        pull_assign.set(zmq::sockopt::linger, 0);

        pull_assign.bind(assign_port(rank));

        speed[rank] = tps;

        // every rank knows master_ip: report directly to the master.
        // linger keeps the report queued until the master binds its collect socket
        push_rep.set(zmq::sockopt::linger, 600000);
        push_rep.connect("tcp://" + std::string(cparams->master_ip) + ":" + std::to_string(cparams->data_port + 64));

        struct report { uint32_t rank; uint32_t pad; double tps; } own = { rank, 0, tps };
        push_rep.send(zmq::buffer(&own, sizeof(own)), zmq::send_flags::none);

        // wait for the assignment table; a dead master must fail loudly
        pull_assign.set(zmq::sockopt::rcvtimeo, 600000);
        zmq::message_t m;
        if (!pull_assign.recv(m, zmq::recv_flags::none) || m.size() < sizeof(uint32_t) * world) {
            GGML_ABORT("%s: rank %u failed to receive the window assignment", __func__, rank);
        }
        std::memcpy(lw.data(), m.data(), sizeof(uint32_t) * world);

        if (rank + 1 < world) {
            zmq::socket_t push_assign(zctx, zmq::socket_type::push);
            push_assign.set(zmq::sockopt::linger, 600000);
            push_assign.connect(assign_peer(rank + 1));
            push_assign.send(zmq::buffer(lw), zmq::send_flags::none);
        }
    }

    for (uint32_t i = 0; i < world; ++i) {
        cparams->n_layer_window[i] = lw[i];
    }

    LLAMA_LOG_INFO("%s: rank %u of %u -> window = %u layers (speed %.1f t/s), full table:",
            __func__, rank, world, lw[rank], speed[rank]);
    for (uint32_t i = 0; i < world; ++i) {
        LLAMA_LOG_INFO(" %u", lw[i]);
    }
    LLAMA_LOG_INFO("\n");
}


//
// device-profile transport for the LP auto-scheduler (see llama.h)
//
// the same one-shot socket pattern as prima_dist_negotiate_windows: reports flow worker -> master
// on data_port+64, the layer table flows master -> worker along the ring on data_port+128+r.
// libllama never looks inside the profile blob, it only moves bytes
//
// what:    gathers the serialized device profiles on the master
// used by: common_dist_auto_schedule
// does:    every rank sends its blob; rank 0 receives the blobs of the others into out[]/sizes[]
// returns: 0 on success; out[] is malloc-ed on rank 0 and freed by the caller
int prima_dist_gather_device_info(const llama_context_params * cparams,
                                  const uint8_t * blob, size_t blob_size,
                                  uint8_t * out[LLAMA_MAX_WORLD], size_t sizes[LLAMA_MAX_WORLD]) {
    const uint32_t world = cparams->n_world;
    const uint32_t rank  = cparams->rank;

    GGML_ASSERT(world > 1 && world <= LLAMA_MAX_WORLD);
    GGML_ASSERT(blob != nullptr || blob_size == 0);

    for (uint32_t r = 0; r < world; ++r) {
        out[r] = nullptr;
        sizes[r] = 0;
    }

    zmq::context_t zctx(1);

    if (rank != 0) {
        out[rank] = (uint8_t *) malloc(blob_size ? blob_size : 1);
        memcpy(out[rank], blob, blob_size);
        sizes[rank] = blob_size;

        // linger long enough for the master to finish profiling and bind its PULL: a short
        // linger would silently drop the blob when this rank profiles faster than the master
        zmq::socket_t push(zctx, zmq::socket_type::push);
        push.set(zmq::sockopt::linger, 600000);
        push.connect("tcp://" + std::string(cparams->master_ip) + ":" + std::to_string(cparams->data_port + 64));

        zmq::message_t msg(blob_size);
        memcpy(msg.data(), blob, blob_size);
        if (!push.send(msg, zmq::send_flags::none)) {
            GGML_ABORT("%s: rank %u failed to send its device profile", __func__, rank);
        }
        return 1;
    }

    out[0] = (uint8_t *) malloc(blob_size ? blob_size : 1);
    memcpy(out[0], blob, blob_size);
    sizes[0] = blob_size;

    zmq::socket_t pull(zctx, zmq::socket_type::pull);
    pull.set(zmq::sockopt::linger, 0);
    // profiling runs device benchmarks before a rank sends, and the send lingers up to 10 min on
    // its side; a dead rank must fail loudly instead of hanging the ring
    pull.set(zmq::sockopt::rcvtimeo, 600000);
    pull.bind("tcp://*:" + std::to_string(cparams->data_port + 64));

    for (uint32_t i = 1; i < world; ++i) {
        zmq::message_t m;
        if (!pull.recv(m, zmq::recv_flags::none)) {
            for (uint32_t r = 0; r < world; ++r) {
                free(out[r]);
                out[r] = nullptr;
                sizes[r] = 0;
            }
            GGML_ABORT("%s: lost contact with a rank during device profiling", __func__);
        }
        // serialize() writes the rank as the first field of the blob, common/profiler.cpp
        uint32_t r = 0;
        if (m.size() < sizeof(r)) {
            GGML_ABORT("%s: a device profile blob is too small", __func__);
        }
        memcpy(&r, m.data(), sizeof(r));
        if (r >= world || out[r] != nullptr) {
            GGML_ABORT("%s: invalid rank %u in a device profile", __func__, r);
        }
        out[r] = (uint8_t *) malloc(m.size());
        memcpy(out[r], m.data(), m.size());
        sizes[r] = m.size();
    }

    return (int) world;
}

// wire format of the table message: world * uint32 windows, world * uint32 gpu layers
// what:    broadcasts the scheduler table along the ring
// used by: common_dist_auto_schedule
// does:    rank 0 sends the windows and GPU layers; the others receive, forward and store them in cparams
// returns: 0 on success
int prima_dist_bcast_layer_setup(llama_context_params * cparams,
                                const uint32_t n_layer_window[LLAMA_MAX_WORLD],
                                const uint32_t n_gpu_layers[LLAMA_MAX_WORLD]) {
    const uint32_t world = cparams->n_world;
    const uint32_t rank  = cparams->rank;

    GGML_ASSERT(world > 1 && world <= LLAMA_MAX_WORLD);

    const size_t msg_size = 2 * world * sizeof(uint32_t);
    std::vector<uint8_t> msg(msg_size);
    if (rank == 0) {
        memcpy(msg.data(), n_layer_window, world * sizeof(uint32_t));
        memcpy(msg.data() + world * sizeof(uint32_t), n_gpu_layers, world * sizeof(uint32_t));
    }

    zmq::context_t zctx(1);

    auto next_peer = [&](uint32_t r) {
        return "tcp://" + std::string(cparams->next_node_ip) + ":" + std::to_string(cparams->data_port + 192 + r);
    };

    if (rank != 0) {
        zmq::socket_t pull(zctx, zmq::socket_type::pull);
        pull.set(zmq::sockopt::linger, 0);
        // the master may still be solving the LP when this rank arrives; a dead master must fail
        // loudly instead of hanging the ring
        pull.set(zmq::sockopt::rcvtimeo, 600000);
        pull.bind("tcp://*:" + std::to_string(cparams->data_port + 192 + rank));

        zmq::message_t m;
        if (!pull.recv(m, zmq::recv_flags::none) || m.size() != msg_size) {
            GGML_ABORT("%s: rank %u failed to receive the layer table", __func__, rank);
        }
        msg.resize(m.size());
        memcpy(msg.data(), m.data(), m.size());
    }

    const uint32_t * table = (const uint32_t *) msg.data();
    memcpy(cparams->n_layer_window, table, world * sizeof(uint32_t));
    cparams->n_gpu_layers = table[world + rank];

    // push it downstream (one-shot sockets: bind only for as long as this rank forwards); a long
    // linger keeps the message queued until the next rank binds its PULL
    if (rank + 1 < world) {
        zmq::socket_t push(zctx, zmq::socket_type::push);
        push.set(zmq::sockopt::linger, 600000);
        push.connect(next_peer(rank + 1));
        zmq::message_t out(msg_size);
        memcpy(out.data(), msg.data(), msg_size);
        push.send(out, zmq::send_flags::none);
    }

    LLAMA_LOG_INFO("%s: rank %u of %u -> window = %u, gpu layers = %u, table:",
            __func__, rank, world, cparams->n_layer_window[rank], cparams->n_gpu_layers);
    for (uint32_t r = 0; r < world; ++r) {
        LLAMA_LOG_CONT(" %u", cparams->n_layer_window[r]);
    }
    LLAMA_LOG_CONT("\n");

    return 0;
}

#else // LLAMA_USE_ZMQ

// what:    aborts a ring entry point in a build without libzmq
// used by: the stub definitions below
// does:    aborts with a message that the build has no libzmq
// returns: does not return
static void llama_dist_no_zmq(const char * func) {
    GGML_ABORT("%s: libllama was built without libzmq - distributed inference (world > 1) is unavailable\n",
            func);
}

void llama_dist_init(llama_context * ctx) { llama_dist_no_zmq(__func__); }
void prima_dist_negotiate_windows(const llama_model *, llama_context_params *, double) { llama_dist_no_zmq(__func__); }
int prima_dist_gather_device_info(const llama_context_params *, const uint8_t *, size_t, uint8_t * [LLAMA_MAX_WORLD], size_t [LLAMA_MAX_WORLD]) { llama_dist_no_zmq(__func__); return 0; }
int prima_dist_bcast_layer_setup(llama_context_params *, const uint32_t [LLAMA_MAX_WORLD], const uint32_t [LLAMA_MAX_WORLD]) { llama_dist_no_zmq(__func__); return -1; }
bool prima_dist_relay(const llama_context_params *) { llama_dist_no_zmq(__func__); return false; }
void llama_dist_free(llama_context * ctx) { if (ctx->get_cparams().n_world > 1) llama_dist_no_zmq(__func__); }
void llama_dist_send(llama_context * ctx, const llama_dist_msg &) { llama_dist_no_zmq(__func__); }
bool llama_dist_recv(llama_context * ctx, llama_dist_msg &) { llama_dist_no_zmq(__func__); return false; }

#endif // LLAMA_USE_ZMQ
