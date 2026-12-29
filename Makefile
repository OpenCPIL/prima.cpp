# Compatibility shim: the build is CMake. The upstream prima.cpp commands keep working by
# translating the make variables into CMake options:
#   make USE_HIGHS=1 -j            HiGHS LP for the auto-scheduler (LLAMA_USE_HIGHS=ON)
#   make GGML_CUDA=1 -j            CUDA backend (GGML_CUDA=ON)
#   make LLAMA_NO_METAL=1 -j       no Metal backend (GGML_METAL=OFF)
#   make LLAMA_DEBUG=1 -j          Debug build type
#   make -j                        default targets
# Extra CMake options go through CMAKE_ARGS, the build directory through BUILD_DIR.

BUILD_DIR           ?= build
BUILD_TYPE          ?= Release
CMAKE               ?= cmake
JOBS                ?= $(shell n=$$(nproc 2>/dev/null || echo 4); [ $$n -gt 12 ] && n=12; echo $$n)
LLAMA_BUILD_TARGETS ?= llama-cli llama-completion llama-server

CMAKE_OPTS :=
ifeq ($(USE_HIGHS),1)
CMAKE_OPTS += -DLLAMA_USE_HIGHS=ON
endif
ifeq ($(GGML_CUDA),1)
CMAKE_OPTS += -DGGML_CUDA=ON
endif
ifeq ($(LLAMA_NO_METAL),1)
CMAKE_OPTS += -DGGML_METAL=OFF
endif
ifeq ($(LLAMA_DEBUG),1)
BUILD_TYPE := Debug
endif
CMAKE_OPTS += -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) $(CMAKE_ARGS)

.PHONY: default all configure build test install clean help

default all: build

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) $(CMAKE_OPTS)

build: configure
	$(CMAKE) --build $(BUILD_DIR) --config $(BUILD_TYPE) --parallel $(JOBS) --target $(LLAMA_BUILD_TARGETS)

test:
	$(CMAKE) -S . -B $(BUILD_DIR) $(CMAKE_OPTS) -DLLAMA_BUILD_TESTS=ON
	$(CMAKE) --build $(BUILD_DIR) --config $(BUILD_TYPE) --parallel $(JOBS)
	cd $(BUILD_DIR) && ctest --output-on-failure -C $(BUILD_TYPE) -j $(JOBS)

install: build
	$(CMAKE) --install $(BUILD_DIR) --config $(BUILD_TYPE)

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "targets: default (build), configure, build, test, install, clean"
	@echo "variables: BUILD_DIR=$(BUILD_DIR) BUILD_TYPE=$(BUILD_TYPE) JOBS=$(JOBS)"
	@echo "options:   USE_HIGHS=1 GGML_CUDA=1 LLAMA_NO_METAL=1 LLAMA_DEBUG=1 CMAKE_ARGS=\"...\""
