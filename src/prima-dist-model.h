#pragma once

#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

// result of the metadata-only or full model load; ml is kept for a staged tensor load
// what:    result of one model load step
// used by: llama_model_load_stage, prima_model_load_metadata
// does:    status (0 ok, -1 error, -2 cancelled), the model and the loader kept for the staged load
// returns: filled by llama_model_load_stage
struct llama_load_stage {
    int                   status = -1;
    llama_model         * model  = nullptr;
    llama_model_loader  * ml     = nullptr;
};

// defined in llama.cpp: creates the model and optionally loads its tensors now
// what:    creates the model and optionally loads its tensors
// used by: llama_model_load_from_file, prima metadata loaders
// does:    runs the metadata steps; load_tensors_now selects the full path or the staged path
// returns: the load step result
llama_load_stage llama_model_load_stage(gguf_context * metadata, llama_model_set_tensor_data_t set_tensor_data, void * set_tensor_data_ud,
        const std::string & fname, std::vector<std::string> & splits, FILE * file, llama_model_params & params, bool load_tensors_now);
