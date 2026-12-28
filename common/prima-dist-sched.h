#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct common_params;
struct device_info;
struct llama_model_loader;
enum class dist_role : uint8_t;

// load the metadata of the model (paths may be splits); tensors are loaded later, see prima_model_load_tensors_staged
// what:    loads the metadata of a model, tensors come later
// used by: common_init_from_params (distributed)
// does:    forwards to the prima metadata loaders
// returns: the model or nullptr
struct llama_model * common_model_load_metadata(const std::vector<std::string> & paths, const struct llama_model_params & mparams,
                                                struct llama_model_loader ** ml);

// distributed auto-scheduler: per-rank layer window and GPU layer count from the device profiles
// (HiGHS LP when the build has it, proportional RAM/VRAM split otherwise). exposed for tests
// what:    per-rank windows and GPU layers from the device profiles
// used by: tests and common_dist_auto_schedule
// does:    HiGHS LP when built with it, proportional split otherwise
// returns: true when the tables are filled
bool common_dist_schedule_tables(uint32_t n_world, const std::vector<device_info> & dev_infos,
                                 uint32_t * n_layer_window, uint32_t * n_gpu_layers,
                                 struct llama_model * model, const struct llama_context_params cparams,
                                 bool drop_weak);
// what:    true when the build has the HiGHS LP scheduler
// used by: common_dist_auto_schedule, tests
// does:    reports the USE_HIGHS option
// returns: true or false
bool common_dist_scheduler_has_lp(void);

// distributed auto-schedule: profile the device, collect the profiles over the ring, solve and broadcast
// the table. returns false when no table was produced; every rank then falls back to the proportional negotiation
// what:    distributed auto-schedule of the windows and GPU layers
// used by: common_init_from_params
// does:    profiles this rank, gathers the profiles on the master, solves and broadcasts the table
// returns: false when no table was produced (proportional fallback)
bool common_dist_auto_schedule(common_params & params, struct llama_model * model,
                               struct llama_model_loader * ml,
                               struct llama_model_params & mparams, struct llama_context_params & cparams,
                               dist_role & role_out);

// worker rank: serve the ring until the master stops it or a signal arrives
// what:    serves the ring on a worker rank until stop
// used by: server and completion tools on rank > 0
// does:    runs the serve loop and optionally installs signal handlers
// returns: no value
void common_dist_serve_worker(llama_context * ctx, bool handle_signals = true);
