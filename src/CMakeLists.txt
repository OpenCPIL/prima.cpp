# TODO: should not use this
if (WIN32)
    if (BUILD_SHARED_LIBS)
        set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
endif()

#
# libraries
#

# llama
find_package(Threads REQUIRED)
find_path(LLAMA_ZMQ_INCLUDE_DIR NAMES zmq.h)
find_library(LLAMA_ZMQ_LIBRARY NAMES zmq)
if (NOT LLAMA_ZMQ_INCLUDE_DIR OR NOT LLAMA_ZMQ_LIBRARY)
    message(FATAL_ERROR "ZeroMQ development headers and library are required (libzmq3-dev on Debian/Ubuntu)")
endif()

add_library(llama
            ../include/llama.h
            ../common/profiler.cpp
            ../common/log.cpp
            network-utils.cpp
            llama.cpp
            llama-vocab.cpp
            llama-grammar.cpp
            llama-sampling.cpp
            unicode.h
            unicode.cpp
            unicode-data.cpp
            )

target_include_directories(llama PUBLIC . ../include ../common PRIVATE "${LLAMA_ZMQ_INCLUDE_DIR}")
target_compile_features   (llama PUBLIC cxx_std_11) # don't bump

target_link_libraries(llama PUBLIC ggml PRIVATE "${LLAMA_ZMQ_LIBRARY}" Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_SHARED LLAMA_BUILD)
endif()
