#pragma once
#if defined(__EMSCRIPTEN__)
#include "wasm_execution.hpp"
#else
#include "slimcv/worker_scope.hpp"
#include <cstddef>
#ifdef _OPENMP
#include <memory>
#endif

namespace slimcv::detail {
#ifdef _OPENMP
void partition_omp(std::size_t length, int threads,
                   void (*fn)(void*, std::size_t, std::size_t, std::size_t), void* ctx);
#endif

template<class F> void partition(std::size_t length, int threads, F body) {
#ifdef _OPENMP
    if (threads <= 1) {
        body(std::size_t{0}, length, std::size_t{0});
        return;
    }
    partition_omp(length, threads, [](void* ctx, std::size_t begin, std::size_t end, std::size_t id) {
        (*static_cast<F*>(ctx))(begin, end, id);
    }, std::addressof(body));
#else
    (void)threads;
    body(std::size_t{0}, length, std::size_t{0});
#endif
}
} // namespace slimcv::detail
#endif
