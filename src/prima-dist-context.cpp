#include "llama-context.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "prima-dist.h"

#include "llama.h"

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <vector>

// what:    scheduler for one ring stage
// used by: process_ubatch_cyclic
// does:    creates a child scheduler that shares the compute buffers of the main scheduler
// returns: the new scheduler
ggml_backend_sched_ptr llama_context::dist_stage_sched_new() {
    // share the compute buffers with the main scheduler - on Vulkan a second independent scheduler
    //   re-packs the quantized weights into its own buffers and the graphs then race over the
    //   weight tensor data pointers (GGML_VK_DISABLE_ASYNC makes it benign, f16 models are immune,
    //   a child scheduler shares the parent state instead)
    ggml_backend_sched_t s = ggml_backend_sched_new_child(sched.get(),
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), (size_t) graph_max_nodes(),
            cparams.pipeline_parallel, cparams.op_offload);

    ggml_backend_sched_set_copy_callback(s, sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(s, sched_graph_realloc, this);

    return ggml_backend_sched_ptr(s);
}

// run one ring stage on the dedicated scheduler/result of slot si - always rebuilds the graph,
// the alternating windows of the cyclic walk make reuse bookkeeping useless (see dist_stage_ctx)
// what:    runs one ring stage on its own scheduler and result
// used by: process_ubatch_cyclic
// does:    rebuilds the stage graph for the current window, allocates it and computes it synchronously
// returns: the stage result, or nullptr with ret set on failure
llm_graph_result * llama_context::process_ubatch_stage(const llama_ubatch & ubatch, llm_graph_type gtype,
        llama_memory_context_i * mctx, ggml_status & ret, size_t si, bool apply_mem) {
    GGML_ASSERT(si < dist_stage.size());

    dist_stage_ctx & stg = dist_stage[si];

    if (apply_mem && mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = stg.res.get();

    res->reset();

    // the previous ring stage may still be executing asynchronously (Vulkan submits the command
    //   buffer on first read): drain it before resetting the scheduler, freeing the buffers and
    //   re-writing the input tensors of the next stage
    ggml_backend_sched_synchronize(stg.sched.get());

    for (auto & backend : backends) {
        ggml_backend_synchronize(backend.get());
    }

    ggml_backend_sched_reset(stg.sched.get());
    ggml_backend_sched_set_eval_callback(stg.sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    ggml_cgraph * gf;
    try {
        gf = model.build_graph(gparams);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
        gf = nullptr;
    }

    if (!gf) {
        LLAMA_LOG_ERROR("%s: failed to initialize stage graph\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    if (!ggml_backend_sched_alloc_graph(stg.sched.get(), gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate stage graph\n", __func__);
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        ret = GGML_STATUS_ALLOC_FAILED;
        return nullptr;
    }

    res->set_inputs(&ubatch);

    // synchronous submit: the deferred async flush of the regular path interleaves badly with the
    //   per-stage buffer reuse of the ring walk on Vulkan (bit-exact on CPU, garbage for Q4 GPU)
    const auto status = graph_compute(gf, ubatch.n_tokens > 1, /* sync_submit = */ true);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: stage graph compute failed, status = %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;
    return res;
}

// what:    marks an internal decode as local
// used by: decode warmup and profiling runs
// does:    while set, decode and the memory entry points do not use the ring
// returns: no value
void prima_dist_set_local(llama_context * ctx, bool value) {
    ctx->dist_local = value;
}

// what:    measures the decode speed of a context
// used by: common_dist_auto_schedule and the proportional split
// does:    prefills n_prefill tokens, then decodes n_measure single tokens and times them locally
// returns: tokens per second, 0 on failure
double prima_profile_decode_tps(llama_context * ctx, int32_t n_prefill, int32_t n_measure) {
    if (!ctx || n_prefill < 1 || n_measure < 1) {
        return 0.0;
    }

    const llama_model & model = ctx->get_model();
    const int32_t n_vocab = llama_vocab_n_tokens(&model.vocab);
    const llama_token id = n_vocab > 100 ? 100 : 1;
    const int32_t n_ctx = llama_n_ctx(ctx);

    if (n_prefill + n_measure + 1 > n_ctx) {
        n_measure = std::max(1, n_ctx - n_prefill - 1);
    }

    auto make_row = [&](llama_pos pos, bool output) {
        llama_batch b = {};
        b.n_tokens = 1;
        b.token = (llama_token *) malloc(sizeof(llama_token));
        b.pos = (llama_pos *) malloc(sizeof(llama_pos));
        b.n_seq_id = (int32_t *) malloc(sizeof(int32_t));
        b.seq_id = (llama_seq_id **) malloc(sizeof(llama_seq_id *));
        b.logits = (int8_t *) malloc(sizeof(int8_t));
        b.token[0] = id;
        b.pos[0] = pos;
        b.n_seq_id[0] = 1;
        b.seq_id[0] = (llama_seq_id *) malloc(sizeof(llama_seq_id));
        b.seq_id[0][0] = 0;
        b.logits[0] = output ? 1 : 0;
        return b;
    };

    // prime the cache with a multi-token prefill
    {
        const int32_t len = n_prefill;
        llama_batch b = {};
        b.n_tokens = len;
        b.token = (llama_token *) calloc(len, sizeof(llama_token));
        b.pos = (llama_pos *) calloc(len, sizeof(llama_pos));
        b.n_seq_id = (int32_t *) calloc(len, sizeof(int32_t));
        b.seq_id = (llama_seq_id **) calloc(len, sizeof(llama_seq_id *));
        b.logits = (int8_t *) calloc(len, sizeof(int8_t));
        for (int32_t i = 0; i < len; ++i) {
            b.token[i] = id;
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i] = (llama_seq_id *) calloc(1, sizeof(llama_seq_id));
            b.logits[i] = (i == len - 1) ? 1 : 0;
        }
        const int rc = llama_decode(ctx, b);
        for (int32_t i = 0; i < len; ++i) {
            free(b.seq_id[i]);
        }
        free(b.token); free(b.pos); free(b.n_seq_id); free(b.seq_id); free(b.logits);
        if (rc != 0) {
            return 0.0;
        }
    }

    const int64_t t0 = ggml_time_us();
    for (int32_t i = 0; i < n_measure; ++i) {
        llama_batch b = make_row(n_prefill + i, false);
        const int rc = llama_decode(ctx, b);
        free(b.token); free(b.pos); free(b.n_seq_id); free(b.seq_id[0]); free(b.seq_id); free(b.logits);
        if (rc != 0) {
            return 0.0;
        }
    }
    const int64_t t1 = ggml_time_us();

    return t1 > t0 ? (double) n_measure * 1e6 / (double) (t1 - t0) : 0.0;
}

// what:    asks a worker blocked in the serve loop to return
// used by: signal handlers of the worker
// does:    sets the atomic stop flag
// returns: no value
void prima_dist_stop(llama_context * ctx) {
    ctx->dist_stop.store(true);
}

// what:    true for the dual-input archs (gemma4 PLE)
// used by: decode_dist, process_ubatch_cyclic
// does:    these archs need token ids next to the hidden rows on every stage
// returns: true for gemma4
static bool llama_dist_arch_dual(const llama_model & model) {
    // gemma4 PLE is token-derived, so non-prefix windows must carry token ids together with the hidden
    return model.arch == LLM_ARCH_GEMMA4 || model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
}

// what:    copies the boundary hidden rows of a stage to the host
// used by: process_ubatch_cyclic
// does:    reads the layer-input tensor at lid into dst
// returns: no value; dst holds n_tokens rows
void llama_context::extract_stage_hidden(const llm_graph_result * res, int32_t lid, int64_t n_tokens, std::vector<float> & dst) {
    ggml_tensor * t = res->get_layer_inp(lid);
    GGML_ASSERT(t != nullptr && "cyclic stage boundary tensor is null");

    const int64_t n_embd = model.hparams.n_embd;
    GGML_ASSERT((int64_t) ggml_nelements(t) == n_tokens*n_embd && "cyclic stage boundary rows do not match");

    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_cur(), t);
    GGML_ASSERT(backend != nullptr);

    dst.resize((size_t) (n_tokens*n_embd));
    ggml_backend_tensor_get(t, dst.data(), 0, dst.size()*sizeof(float));
}

// pipelined ring prefetch (upstream prima.cpp --prefetch/--force): while a rank waits for the next
// ring message, hint the mmap-backed weights of the stage it is about to run into the page cache.
// no-op when the weights were read privately (--mmap off: they are already resident) or off-ring
// what:    prefetches the mmap pages of a stage block into the page cache
// used by: process_ubatch_cyclic, decode_dist (worker)
// does:    posix_madvise(WILLNEED) on the tensors of the stage, optional touch with --force; no-op without mmap or outside a ring
// returns: no value
// notes:   FIXME: no-op on Windows (no POSIX madvise); the prefetch is not implemented there
void llama_context::dist_prefetch_stage(int32_t cc) {
    if (!cparams.dist_prefetch || cparams.n_world <= 1) {
        return;
    }

#if !defined(_WIN32)
    const llama_dist_windows st = llama_dist_stage(cparams.rank, cparams.n_world, cparams.n_layer_window.data(), cc);

    const auto maps = model.get_mappings();
    if (maps.empty()) {
        return;
    }

    const size_t page = sysconf(_SC_PAGESIZE);
    const int32_t n_layer_tr = (int32_t) model.hparams.n_layer();

    std::vector<std::pair<size_t, size_t>> segs;

    auto add = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return;
        }

        const size_t a = (size_t) t->data;
        const size_t n = ggml_nbytes(t);

        for (const auto & m : maps) {
            const size_t b = (size_t) m.addr;
            if (n > 0 && a >= b && a + n <= b + m.size) {
                segs.emplace_back(a & ~(page - 1), (a + n + page - 1) & ~(page - 1));
                return;
            }
        }
    };

    for (const auto & [name, t] : model.tensors_by_name) {
        int bid = -1;
        char sep = 0;

        if (sscanf(name.c_str(), "blk.%d%c", &bid, &sep) >= 2 && sep == '.') {
            if (bid >= st.lo && bid < st.hi) {
                add(t);
            }
            continue;
        }

        const bool is_input  = name.rfind("token_embd.", 0) == 0;
        const bool is_output = name.rfind("output.", 0) == 0 || name.rfind("output_norm.", 0) == 0;

        if ((st.lo == 0 && is_input) || (st.hi >= n_layer_tr && is_output)) {
            add(t);
        }
    }

    std::sort(segs.begin(), segs.end());

    size_t done = 0;

    for (size_t i = 0; i < segs.size(); ++i) {
        size_t lo = segs[i].first;
        size_t hi = segs[i].second;

        while (i + 1 < segs.size() && segs[i + 1].first <= hi) {
            hi = std::max(hi, segs[++i].second);
        }

        for (const auto & m : maps) {
            const size_t b = (size_t) m.addr;
            const size_t e = b + m.size;

            const size_t clo = std::max(lo, b);
            const size_t chi = std::min(hi, e);

            if (chi <= clo) {
                continue;
            }

            posix_madvise((void *) clo, chi - clo, POSIX_MADV_WILLNEED);

            if (cparams.dist_force) {
                // fault the pages in (upstream --force): a sample per 4 pages keeps it cheap
                volatile char * p = (volatile char *) clo;
                const size_t len = chi - clo;

                for (size_t off = 0; off < len; off += 4 * page) {
                    (void) p[off];
                }
            }
        }

        ++done;
    }

    if (!dist_prefetch_logged) {
        dist_prefetch_logged = true;

        LLAMA_LOG_WARN("%s: prefetch rank %u block [%d, %d): %zu segments (force = %d)\n",
                __func__, cparams.rank, st.lo, st.hi, done, (int) cparams.dist_force);
    }
#endif
}

// cyclic piped-ring (n_cycles > 1): the rank's stage block of this ubatch is computed once per
// ring cycle; the memory context is applied only for the first stage (same positions, different
// layers), every stage rebuilds its graph (window_lo/window_hi move), and the boundary hidden
// states travel the ring between the stages:
//
//   cycle c: rank1 -> rank2 -> ... -> rank(n-1) -> rank0(master)
//   the master's cycle c output wraps back to rank1 as the input of cycle c+1
//
// the meta fields of the in-flight chunk (dist_msg_cur) ride along every message so any stage
// can rebuild the batch view; ops/hello are consumed with the first message in decode_dist
// what:    computes all stages of one ubatch on this rank
// used by: decode (n_cycles > 1)
// does:    walks the rank stage blocks, receives and sends the boundary hidden rows between the stages
// returns: the last stage result (logits on the master), or nullptr with ret set
// notes:   TODO: only single-sequence chunks are supported (n_cycles > 1 aborts on mixed seq_id); -np with cycles in the server is not implemented
llm_graph_result * llama_context::process_ubatch_cyclic(
        const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    const uint32_t rank     = cparams.rank;
    const int32_t  k        = cparams.n_cycles;
    const bool     master   = rank == 0;
    const bool     dual     = llama_dist_arch_dual(model);
    const size_t   n_rows   = ubatch.n_tokens;
    const int32_t  n_embd   = (int32_t) model.hparams.n_embd;
    const size_t   prev_off = dist_n_tokens_prev;

    const llama_dist_msg * msg_in = dist_msg_cur;

    llama_dist_msg fwd = *msg_in;
    fwd.hello = 0;
    fwd.ops.clear();

    const int32_t n_outputs_batch = n_outputs;

    // one dedicated scheduler + graph result per ring stage
    if ((int32_t) dist_stage.size() != k) {
        dist_stage.clear();

        for (int32_t cc = 0; cc < k; ++cc) {
            dist_stage_ctx s;
            s.sched = dist_stage_sched_new();
            s.res   = std::make_unique<llm_graph_result>(graph_max_nodes());

            dist_stage.push_back(std::move(s));
        }

        // run the full sched_reserve() pass once per stage window: the Vulkan backend sizes and
        // pre-processes its compute buffers during reservation, and allocating a stage graph on an
        // un-reserved scheduler produces garbage inputs (CPU is agnostic to the difference)
        const int32_t win_lo_save = cparams.window_lo;
        const int32_t win_hi_save = cparams.window_hi;
        auto sched_save = std::move(sched);

        for (int32_t cc = 0; cc < k; ++cc) {
            const llama_dist_windows stg = llama_dist_stage(cparams.rank, cparams.n_world, cparams.n_layer_window.data(), cc);

            cparams.window_lo = stg.lo;
            cparams.window_hi = stg.hi;

            sched = std::move(dist_stage[cc].sched);
            sched_reserve();
            dist_stage[cc].sched = std::move(sched);
        }

        sched = std::move(sched_save);

        cparams.window_lo = win_lo_save;
        cparams.window_hi = win_hi_save;
    }

    llm_graph_result * res = nullptr;

    for (int32_t cc = 0; cc < k; ++cc) {
        // overlap the readahead of this stage's block with the ring wait
        dist_prefetch_stage(cc);

        const llama_dist_windows st = llama_dist_stage(rank, cparams.n_world, cparams.n_layer_window.data(), cc);

        cparams.window_lo = st.lo;
        cparams.window_hi = st.hi;

        // rows for this stage: token ids only where the stage starts at layer 0 (rank 1, cycle 0),
        // hidden rows otherwise; dual arches keep the token ids next to the hidden (PLE)
        llama_ubatch u = ubatch;

        const bool tokens_in = !master && cc == 0 && st.lo == 0;

        std::vector<float> rep_hidden;

        if (master) {
            llama_dist_msg rep;

            if (!llama_dist_recv(this, rep) || rep.hidden.size() != n_rows*(size_t) n_embd) {
                LLAMA_LOG_ERROR("%s: master lost the ring or got a bad hidden size at cycle %d\n", __func__, cc);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }

            rep_hidden = std::move(rep.hidden);

            if (!dual) {
                u.token = nullptr;
            }

            u.embd = rep_hidden.data();
        } else if (!tokens_in) {
            float * src;
            size_t  src_size;

            if (cc == 0) {
                // the stage-0 input arrived with the chunk meta (empty for rank 1's tokens)
                const size_t tok_n = msg_in->n_tokens;

                if (prev_off > tok_n || !(msg_in->hidden.size() == (tok_n - prev_off)*(size_t) n_embd ||
                            msg_in->hidden.size() == tok_n*(size_t) n_embd)) {
                    LLAMA_LOG_ERROR("%s: rank %u hidden rows %zu do not match the chunk rows\n",
                            __func__, rank, msg_in->hidden.size());
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }

                const size_t off = msg_in->hidden.size() == tok_n*(size_t) n_embd ? prev_off : 0;

                src      = const_cast<float *>(msg_in->hidden.data() + off*n_embd);
                src_size = msg_in->hidden.size() - off*n_embd;
            } else {
                llama_dist_msg rep;

                if (!llama_dist_recv(this, rep) || rep.hidden.size() != n_rows*(size_t) n_embd) {
                    LLAMA_LOG_ERROR("%s: rank %u lost the ring or got a bad hidden size at cycle %d\n",
                            __func__, rank, cc);
                    ret = GGML_STATUS_FAILED;
                    return nullptr;
                }

                rep_hidden = std::move(rep.hidden);

                src      = rep_hidden.data();
                src_size = rep_hidden.size();
            }

            if (src_size != n_rows*(size_t) n_embd) {
                LLAMA_LOG_ERROR("%s: rank %u stage input rows %zu != ubatch rows %zu\n",
                        __func__, rank, src_size/sizeof(float)/n_embd, n_rows);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }

            if (!dual) {
                u.token = nullptr;
            }

            u.embd = src;
        }

        // only the last stage of the master carries logits; every other graph stops at its
        //   boundary hidden state, exactly like the worker stages
        n_outputs = cc + 1 < k ? 0 : n_outputs_batch;

        // all backend lookups of this stage (compute, hidden extraction, caller-side logits) go
        //   through the stage scheduler until the next stage activates
        sched_stage_active = dist_stage[cc].sched.get();

        res = process_ubatch_stage(u, gtype, mctx, ret, (size_t) cc, /* apply_mem = */ cc == 0);
        if (res == nullptr) {
            n_outputs = n_outputs_batch;
            return nullptr;
        }

        if (master && cc + 1 == k) {
            break; // final logits stage, nothing to forward
        }

        extract_stage_hidden(res, st.hi, n_rows, fwd.hidden);



        fwd.stage = cc + (master ? 1 : 0);

        llama_dist_send(this, fwd);
    }

    n_outputs = n_outputs_batch;

    return res;
}

// what:    decode of a batch over the ring
// used by: llama_context::decode when n_world > 1
// does:    the master splits the batch into ubatch chunks, sends the meta and the ops, and decodes its own layers; a worker serves the ring until stop
// returns: 0 on success, negative on error
int llama_context::decode_dist(const llama_batch_ext & batch_inp) {
    const uint32_t n_world = cparams.n_world;
    const uint32_t rank    = cparams.rank;

    const int32_t n_embd = (int32_t) model.hparams.n_embd;
    const size_t  n_pos  = model.hparams.n_pos_per_embd();
    const bool    dual   = llama_dist_arch_dual(model);

    auto fill_msg = [&](llama_dist_msg & msg, size_t off, size_t len) {
        msg.n_tokens = (uint32_t) len;
        msg.tokens.resize(len);
        msg.pos.resize(n_pos*len);
        msg.n_seq_id.resize(len);
        msg.seq_id.clear();
        msg.logits.resize(len);

        for (size_t i = 0; i < len; ++i) {
            const auto & tok = batch_inp.tokens[off + i];

            msg.tokens[i] = (int32_t) tok.id;
            msg.n_seq_id[i] = (int32_t) tok.seq_ids.size();
            for (const llama_seq_id sid : tok.seq_ids) {
                msg.seq_id.push_back((int32_t) sid);
            }
            msg.logits[i] = tok.output ? 1 : 0;

            for (size_t j = 0; j < n_pos; ++j) {
                // expand text rows to mrope sections [p, p, p, 0] before shipping: llama_batch_allocr
                // applies this expansion only to rows with a token id, while ring stages feed the
                // graph as embedding rows (id == LLAMA_TOKEN_NULL) - so the expansion must happen here
                msg.pos[j*len + i] = (n_pos > 1 && j < 3) ? (int32_t) tok.pos[0] : (int32_t) tok.pos[j];
            }
        }
    };

    auto apply_ops = [&](const llama_dist_msg & msg) {
        llama_memory_t mem = get_memory();

        for (const auto & op : msg.ops) {
            switch (op.type) {
                case llama_dist_msg::OP_CLEAR:    llama_memory_clear(mem, true);                                  break;
                case llama_dist_msg::OP_SEQ_RM:   llama_memory_seq_rm(mem, op.seq_id, op.p0, op.p1);              break;
                case llama_dist_msg::OP_SEQ_CP:   llama_memory_seq_cp(mem, op.seq_id, op.seq_id_dst, op.p0, op.p1); break;
                case llama_dist_msg::OP_SEQ_KEEP: llama_memory_seq_keep(mem, op.seq_id);                          break;
                case llama_dist_msg::OP_SEQ_ADD:  llama_memory_seq_add(mem, op.seq_id, op.p0, op.p1, op.delta);   break;
                case llama_dist_msg::OP_SEQ_DIV:  llama_memory_seq_div(mem, op.seq_id, op.p0, op.p1, (int) op.delta); break;
            }
        }
    };

    // a legacy batch view over the message + received hidden rows
    struct dist_batch {
        llama_batch              b = {};
        std::vector<llama_seq_id *> ptrs;
        std::vector<int8_t>      no_logits;
        std::vector<int32_t>     seq_offs; // prefix sums into msg.seq_id
    };

    // emit_logits: on the master only the final ring cycle computes logits, intermediate
    //   cycles stop at their boundary hidden state exactly like the workers do
    auto make_batch = [&](dist_batch & db, llama_dist_msg & msg, float * hidden, bool emit_logits = true) {
        const size_t len = msg.n_tokens;

        db.ptrs.resize(len);
        db.no_logits.assign(len, 0);
        db.seq_offs.resize(len);

        llama_batch & b = db.b;

        b.n_tokens = (int32_t) len;
        b.token    = (hidden == nullptr || dual) ? msg.tokens.data() : nullptr;
        b.embd     = hidden; // not owned, the caller keeps the message alive
        b.pos      = msg.pos.data();
        b.n_seq_id = msg.n_seq_id.data();

        int32_t off = 0;
        for (size_t i = 0; i < len; ++i) {
            db.seq_offs[i] = off;
            db.ptrs[i] = (llama_seq_id *) &msg.seq_id[off];
            off += msg.n_seq_id[i];
        }
        GGML_ASSERT((size_t) off == msg.seq_id.size());

        b.seq_id = db.ptrs.data();

        // only the master tail of the final cycle produces logits. prefix windows skip the
        // out-ids crop, but zero flags also keep n_outputs == 0 in the reserve
        b.logits = (rank == 0 && emit_logits) ? msg.logits.data() : db.no_logits.data();
    };

    dist_local = true;

    int rc = 0;

    if (rank != 0) {
        // worker: serve the ring until the master stops us or disconnects
        while (true) {
            llama_dist_msg msg;

            // overlap the readahead with the ring wait (k == 1: one block per rank)
            dist_prefetch_stage(0);

            if (!llama_dist_recv(this, msg)) {
                break;
            }

            const llama_dist_msg_limits lim = {
                cparams.n_ubatch,
                model.hparams.n_pos_per_embd(),
                cparams.n_seq_max,
                (uint32_t) n_embd,
                (uint32_t) cparams.n_cycles,
                LLAMA_DIST_MAX_OPS,
            };

            if (const char * why = llama_dist_msg_check(msg, lim)) {
                LLAMA_LOG_ERROR("%s: rank %u bad ring message: %s\n", __func__, rank, why);
                rc = -1;
                break;
            }

            if (msg.hello) {
                if (msg.world != (int32_t) n_world || msg.n_ctx != (int32_t) cparams.n_ctx ||
                        msg.n_ubatch != (int32_t) cparams.n_ubatch || msg.n_layer != (int32_t) model.hparams.n_layer() ||
                        msg.n_embd != n_embd || msg.cycles != cparams.n_cycles) {
                    LLAMA_LOG_ERROR("%s: rank %u hello mismatch: world %d/%u ctx %d/%u ubatch %d/%u layer %d/%d embd %d/%d cycles %d/%d\n",
                            __func__, rank, msg.world, n_world, msg.n_ctx, cparams.n_ctx, msg.n_ubatch, cparams.n_ubatch,
                            msg.n_layer, model.hparams.n_layer(), msg.n_embd, n_embd, msg.cycles, cparams.n_cycles);
                    rc = -1;
                    break;
                }
            }

            apply_ops(msg);

            // cyclic piped-ring: this message drives the rank's block of ring cycle msg.stage
            const llama_dist_windows st = llama_dist_stage(rank, n_world, cparams.n_layer_window.data(), msg.stage);

            cparams.window_lo = st.lo;
            cparams.window_hi = st.hi;

            const bool first_stage = st.lo == 0;

            if (!first_stage && msg.hidden.size() != (size_t) msg.n_tokens*n_embd) {
                LLAMA_LOG_ERROR("%s: rank %u hidden rows %zu != %zu\n", __func__, rank, msg.hidden.size(), (size_t) msg.n_tokens*n_embd);
                rc = -1;
                break;
            }

            dist_batch db;

            make_batch(db, msg, first_stage ? nullptr : msg.hidden.data());

            if (cparams.n_cycles > 1) {
                // stage-0 window for balloc/reserve; the cycle walk runs inside decode()
                dist_msg_cur = &msg;
            }

            rc = decode(db.b);

            dist_msg_cur = nullptr;

            if (rc != 0) {
                LLAMA_LOG_ERROR("%s: rank %u decode failed, rc = %d\n", __func__, rank, rc);
                break;
            }

            if (cparams.n_cycles > 1) {
                // every stage boundary was already forwarded by process_ubatch_cyclic
                continue;
            }

            float * hid = llama_get_embeddings_layer_inp(this, (uint32_t) st.hi);
            if (hid == nullptr) {
                LLAMA_LOG_ERROR("%s: rank %u has no boundary hidden state at layer %d\n",
                        __func__, rank, st.hi);
                rc = -1;
                break;
            }

            msg.hidden.assign(hid, hid + (size_t) msg.n_tokens*n_embd);

            msg.hello = 0;


            llama_dist_send(this, msg);
        }

        dist_local = false;

        // a stopped or broken ring is the worker's normal exit; decode errors are not
        return rc;
    }

    // master: per ubatch chunk the ring is walked n_cycles times (cyclic piped-ring), the
    //   master decodes its block at the end of every cycle and keeps the logits for the last
    const size_t n_rows = batch_inp.tokens.size();
    const size_t n_ub   = cparams.n_ubatch;

    for (size_t off = 0; off < n_rows; off += n_ub) {
        const size_t len = std::min(n_ub, n_rows - off);

        llama_dist_msg msg;

        fill_msg(msg, off, len);

        msg.ops = dist_ops_pending;
        dist_ops_pending.clear();

        msg.chunk  = (int32_t) (off / n_ub);
        msg.cycles = cparams.n_cycles;

        if (!dist_hello_done) {
            msg.hello    = 1;
            msg.n_ctx    = cparams.n_ctx;
            msg.n_batch  = cparams.n_batch;
            msg.n_ubatch = cparams.n_ubatch;
            msg.n_layer  = (int32_t) model.hparams.n_layer();
            msg.n_embd   = n_embd;
            msg.world    = n_world;

            dist_hello_done = true;
        }

        dist_batch db;

        if (cparams.n_cycles > 1) {
            // one ring message per chunk: mixed-sequence chunks would split into several ubatches
            //   and the stage walk needs all rows in one shot (server -np + cycles comes later)
            for (size_t i = 1; i < msg.seq_id.size(); ++i) {
                if (msg.seq_id[i] != msg.seq_id[0]) {
                    GGML_ABORT("%s: cyclic ring (n_cycles > 1) requires single-sequence chunks\n", __func__);
                }
            }
        }

        if (cparams.n_cycles == 1) {
            msg.stage = 0;

            llama_dist_send(this, msg);

            dist_prefetch_stage(0); // own tail block, overlapped with the ring round-trip

            llama_dist_msg rep;

            if (!llama_dist_recv(this, rep)) {
                LLAMA_LOG_ERROR("%s: ring disconnected while waiting for hidden state\n", __func__);
                rc = -1;
                break;
            }

            if (rep.hidden.size() != len*(size_t) n_embd) {
                LLAMA_LOG_ERROR("%s: bad hidden size %zu, expected %zu\n", __func__, rep.hidden.size(), len*(size_t) n_embd);
                rc = -1;
                break;
            }

            // the stage-0 window (== the only window when k == 1) was set in the ctor
            make_batch(db, msg, rep.hidden.data());

            rc = decode(db.b);
            if (rc != 0) {
                break;
            }
        } else {
            // cyclic piped-ring: the meta message starts cycle 0 on rank 1, the rest of the
            // ring walk (recv/compute/send per stage) happens inside decode() - see
            // process_ubatch_cyclic(), which needs this chunk's meta for the re-sends
            msg.stage  = 0;
            msg.hidden.clear();

            llama_dist_send(this, msg);

            make_batch(db, msg, nullptr);

            dist_msg_cur = &msg;

            rc = decode(db.b);

            dist_msg_cur = nullptr;
            if (rc != 0) {
                break;
            }
        }
    }

    dist_local = false;

    return rc;
}
