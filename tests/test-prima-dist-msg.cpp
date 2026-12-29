// ring message validation: pure function, no sockets, no model.
// checks that a well-formed message passes and that each bad field is rejected.

#include "prima-dist.h"

#include <cstdio>
#include <cstring>

static int failures = 0;

#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            std::printf("  FAIL: " __VA_ARGS__); \
            std::printf("\n");                   \
            failures++;                          \
        }                                        \
    } while (0)

// what:    limits of the unit test: 4 tokens, 4 positions per token, 2 seqs, 8-wide rows
// used by: every case of main()
// does:    fills the receiver limits the way decode_dist does
// returns: the limits
static llama_dist_msg_limits make_limits() {
    llama_dist_msg_limits lim;
    lim.n_ubatch  = 4;
    lim.n_pos     = 4;
    lim.n_seq_max = 2;
    lim.n_embd    = 8;
    lim.n_cycles  = 2;
    lim.max_ops   = 4;
    return lim;
}

// what:    a valid message with two tokens
// used by: every rejection case of main()
// does:    fills the vectors the ring sender would send
// returns: the message
static llama_dist_msg make_msg() {
    llama_dist_msg msg;
    msg.n_tokens = 2;
    msg.tokens   = { 1, 2 };
    msg.pos      = { 0, 1, 0, 1, 0, 1, 0, 1 };
    msg.n_seq_id = { 1, 1 };
    msg.seq_id   = { 0, 0 };
    msg.logits   = { 1, 0 };
    msg.hidden.assign(2 * 8, 0.0f);
    msg.stage    = 1;
    return msg;
}

// what:    checks that a message is rejected with a reason
// used by: the rejection cases of main()
// does:    calls llama_dist_msg_check and checks the return is non-null
// returns: no value
static void expect_bad(const char * name, const llama_dist_msg & msg, const llama_dist_msg_limits & lim) {
    const char * why = llama_dist_msg_check(msg, lim);
    CHECK(why != nullptr, "%s accepted", name);
    if (why != nullptr) {
        std::printf("  %s: %s\n", name, why);
    }
}

// what:    entry point of the ring message unit test
// used by: run directly from build/bin (no smoke tier calls it)
// does:    runs the validity and rejection cases and prints OK or the failure count
// returns: 0 when all cases pass, 1 otherwise
int main() {
    std::printf("test-prima-dist-msg\n");

    const llama_dist_msg_limits lim = make_limits();

    {
        std::printf("  valid message\n");
        const llama_dist_msg msg = make_msg();
        CHECK(llama_dist_msg_check(msg, lim) == nullptr, "valid message rejected");
    }

    {
        std::printf("  hidden rows\n");
        llama_dist_msg msg = make_msg();
        msg.hidden.clear();
        CHECK(llama_dist_msg_check(msg, lim) == nullptr, "empty hidden rejected");
        msg.hidden.assign(8, 0.0f);
        CHECK(llama_dist_msg_check(msg, lim) == nullptr, "single row hidden rejected");
        msg.hidden.assign(8 * 8, 0.0f);
        expect_bad("hidden too large", msg, lim);
        msg.hidden.assign(9, 0.0f);
        expect_bad("hidden not row aligned", msg, lim);
    }

    {
        std::printf("  bad fields\n");
        llama_dist_msg msg = make_msg();
        msg.n_tokens = 0;
        expect_bad("zero tokens", msg, lim);

        msg = make_msg();
        msg.n_tokens = 5;
        expect_bad("tokens over n_ubatch", msg, lim);

        msg = make_msg();
        msg.tokens.pop_back();
        expect_bad("tokens size", msg, lim);

        msg = make_msg();
        msg.pos.pop_back();
        expect_bad("pos size", msg, lim);

        msg = make_msg();
        msg.n_seq_id.pop_back();
        expect_bad("n_seq_id size", msg, lim);

        msg = make_msg();
        msg.n_seq_id[1] = 0;
        expect_bad("n_seq_id zero", msg, lim);

        msg = make_msg();
        msg.n_seq_id[1] = 3;
        expect_bad("n_seq_id over n_seq_max", msg, lim);

        msg = make_msg();
        msg.seq_id.pop_back();
        expect_bad("seq_id size", msg, lim);

        msg = make_msg();
        msg.logits.pop_back();
        expect_bad("logits size", msg, lim);

        msg = make_msg();
        msg.stage = 2;
        expect_bad("stage over n_cycles", msg, lim);

        msg = make_msg();
        msg.stage = -1;
        expect_bad("negative stage", msg, lim);

        msg = make_msg();
        msg.ops.assign(5, llama_dist_msg::op{});
        expect_bad("too many ops", msg, lim);

        msg = make_msg();
        llama_dist_msg::op op;
        op.type = (llama_dist_msg::op_type) 99;
        msg.ops.push_back(op);
        expect_bad("op type", msg, lim);
    }

    if (failures == 0) {
        std::printf("test-prima-dist-msg: OK\n");
        return 0;
    }
    std::printf("test-prima-dist-msg: %d failure(s)\n", failures);
    return 1;
}
