#pragma once

// distributed topology after the auto-scheduler removed weak devices (F6).
//
// the socket ring keeps the original ranks: rank r always receives on data_port + r and sends to
// (r + 1) % n_world_orig. a removed rank therefore stays on the path as a forwarder that relays
// frames without loading weights. the compute side (windows, cycles, stage walk) runs over the
// compact list of workers, the master is always compact rank 0.

#include <cstdint>
#include <vector>

enum class dist_role : uint8_t {
    WORKER,    // owns a layer window and computes
    FORWARDER, // no layers, relays the ring
    EXIT,      // no layers and nobody needs it on the path: the process leaves after the bcast
};

// what:    topology after weak-device removal
// used by: common_dist_schedule_tables, common_dist_auto_schedule
// does:    maps original ranks to worker, forwarder or exit roles and to compact compute ranks
// returns: filled by plan_topology
struct dist_topo {
    bool ok = false;

    uint32_t n_world_orig = 0;
    uint32_t n_world      = 0; // compact world: number of WORKER ranks, master included

    std::vector<dist_role> role;       // per original rank
    std::vector<uint32_t>  active_of;  // original rank -> compact rank (UINT32_MAX if not a worker)
    std::vector<uint32_t>  orig_of;    // compact rank -> original rank

    std::vector<uint32_t> n_layer_window; // compact windows
    std::vector<uint32_t> n_gpu_layers;   // compact GPU layers
};

// lw / ngl are indexed by the original rank. rank 0 (master) must keep a window: it is never removed.
// with one worker left (the master alone) the ring is not needed: every other rank exits.
// with two or more workers every removed rank is a forwarder, since the last worker sends to the next
// original rank and that rank has to pass the frame on.
// what:    plans the compact ring after the scheduler removed weak ranks
// used by: common_dist_auto_schedule
// does:    the master always stays; removed ranks become forwarders on the ring or leave when the master is alone
// returns: dist_topo with ok = true when the plan is valid
inline dist_topo plan_topology(uint32_t n_world, const uint32_t * lw, const uint32_t * ngl) {
    dist_topo t;

    t.n_world_orig = n_world;
    t.role.assign(n_world, dist_role::FORWARDER);
    t.active_of.assign(n_world, UINT32_MAX);

    if (n_world == 0 || lw[0] == 0) {
        return t;
    }

    uint32_t n_worker = 0;
    for (uint32_t r = 0; r < n_world; ++r) {
        if (lw[r] > 0) {
            n_worker++;
        }
    }

    for (uint32_t r = 0; r < n_world; ++r) {
        if (lw[r] > 0) {
            t.role[r] = dist_role::WORKER;
            t.active_of[r] = (uint32_t) t.orig_of.size();
            t.orig_of.push_back(r);
            t.n_layer_window.push_back(lw[r]);
            t.n_gpu_layers.push_back(ngl ? ngl[r] : 0);
        } else if (n_worker == 1) {
            t.role[r] = dist_role::EXIT;
        }
    }

    t.n_world = (uint32_t) t.orig_of.size();
    t.ok      = true;
    return t;
}
