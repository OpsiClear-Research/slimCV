#pragma once

#include "slimcv/image.hpp"
#include <cstddef>

#define SLIMCV_WASM_PTHREAD_EXECUTION 1

namespace slimcv::detail {

constexpr std::size_t parallel_min = 256 * 1024;

inline int active_workers(std::size_t count) {
    return count >= parallel_min ? get_num_threads() : 1;
}

using PartitionThunk = void (*)(void* ctx, std::size_t begin, std::size_t end, std::size_t worker_id);

void wasm_parallel_partition_raw(std::size_t length, int threads, PartitionThunk thunk, void* ctx);

template <class F>
void partition(std::size_t length, int threads, F body) {
#ifdef __EMSCRIPTEN_PTHREADS__
    if (threads > 1 && length > 1) {
        auto thunk = +[](void* ctx, std::size_t begin, std::size_t end, std::size_t worker_id) {
            (*static_cast<F*>(ctx))(begin, end, worker_id);
        };
        wasm_parallel_partition_raw(length, threads, thunk, &body);
        return;
    }
#else
    (void)threads;
#endif
    body(std::size_t{0}, length, std::size_t{0});
}

} // namespace slimcv::detail
