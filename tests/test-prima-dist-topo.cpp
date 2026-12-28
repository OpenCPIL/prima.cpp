// distributed topology after weak-device removal (F6): pure functions, no sockets, no model.
// checks the role of every original rank, the compact ranks and the compact tables.

#include "prima-dist-topo.h"

#include <cstdio>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...)                     \
    do {                                     \
        if (!(cond)) {                       \
            std::printf("  FAIL: " __VA_ARGS__); \
            std::printf("\n");               \
            failures++;                      \
        }                                    \
    } while (0)

// what:    plans the topology for the given windows and GPU layers
// used by: every case of main()
// does:    pads lw and ngl to the world size and calls plan_topology
// returns: the plan, ok = false for an invalid input
static dist_topo run(std::vector<uint32_t> lw, std::vector<uint32_t> ngl) {
    ngl.resize(lw.size(), 0);
    return plan_topology((uint32_t) lw.size(), lw.data(), ngl.data());
}

// what:    entry point of the topology unit test
// used by: run directly from build/bin (no smoke tier calls it)
// does:    runs the role cases of plan_topology and prints OK or the failure count
// returns: 0 when all cases pass, 1 otherwise
int main() {
    std::printf("test-prima-dist-topo\n");

    {
        std::printf("  all workers\n");
        dist_topo t = run({ 8, 8, 8 }, {});
        CHECK(t.ok, "valid table rejected");
        CHECK(t.n_world == 3, "n_world = %u, expected 3", t.n_world);
        for (uint32_t r = 0; r < 3; ++r) {
            CHECK(t.role[r] == dist_role::WORKER, "rank %u must be a worker", r);
            CHECK(t.active_of[r] == r, "compact rank of %u must be %u", r, r);
        }
    }

    {
        std::printf("  weak middle rank -> forwarder, compact world 2\n");
        dist_topo t = run({ 8, 0, 8 }, {});
        CHECK(t.ok, "table rejected");
        CHECK(t.n_world == 2, "n_world = %u, expected 2", t.n_world);
        CHECK(t.role[1] == dist_role::FORWARDER, "removed middle rank must relay");
        CHECK(t.role[2] == dist_role::WORKER, "rank 2 must stay a worker");
        CHECK(t.active_of[2] == 1, "rank 2 must become compact rank 1");
        CHECK(t.orig_of[1] == 2, "compact rank 1 must map back to original 2");
        CHECK(t.n_layer_window.size() == 2 && t.n_layer_window[1] == 8, "compact windows wrong");
    }

    {
        std::printf("  weak tail rank with two workers left -> still a forwarder (it is on the ring)\n");
        dist_topo t = run({ 8, 8, 0 }, {});
        CHECK(t.ok, "table rejected");
        CHECK(t.n_world == 2, "n_world = %u, expected 2", t.n_world);
        CHECK(t.role[2] == dist_role::FORWARDER, "tail rank must relay back to the master");
    }

    {
        std::printf("  several weak ranks in a row\n");
        dist_topo t = run({ 8, 0, 0, 8, 0 }, { 0, 0, 0, 4, 0 });
        CHECK(t.ok, "table rejected");
        CHECK(t.n_world == 2, "n_world = %u, expected 2", t.n_world);
        CHECK(t.role[1] == dist_role::FORWARDER && t.role[2] == dist_role::FORWARDER, "middle weak ranks must relay");
        CHECK(t.role[4] == dist_role::FORWARDER, "tail weak rank must relay");
        CHECK(t.n_gpu_layers[1] == 4, "GPU layers must follow the compact rank");
    }

    {
        std::printf("  master alone: every other rank exits, the ring is not needed\n");
        dist_topo t = run({ 16, 0, 0 }, {});
        CHECK(t.ok, "table rejected");
        CHECK(t.n_world == 1, "n_world = %u, expected 1", t.n_world);
        CHECK(t.role[1] == dist_role::EXIT && t.role[2] == dist_role::EXIT, "removed ranks must exit");
    }

    {
        std::printf("  master without a window is invalid\n");
        dist_topo t = run({ 0, 8, 8 }, {});
        CHECK(!t.ok, "a table without a master window must be rejected");
    }

    {
        std::printf("  single rank\n");
        dist_topo t = run({ 24 }, {});
        CHECK(t.ok && t.n_world == 1 && t.role[0] == dist_role::WORKER, "single rank must stay a worker");
    }

    std::printf("test-prima-dist-topo: %s (%d failure(s))\n", failures ? "FAIL" : "OK", failures);
    return failures ? 1 : 0;
}
