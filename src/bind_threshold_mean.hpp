#pragma once

#include "bind_helpers.hpp"
#include "execution.hpp"

#include <numpy/arrayscalars.h>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include "simd_environment.hpp"
#include <emmintrin.h>
#endif

namespace slimcv::bindings {

template<class S> nanobind::object make_np_scalar(S value) {
    auto dt = dtype::of<S>();
    auto* s = PyArray_Scalar(&value, dt.descr(), nullptr);
    if (!s) throw nanobind::python_error();
    return nanobind::steal(s);
}

// Integer means always return a NumPy double. Box it without a dtype lookup.
template<> inline nanobind::object make_np_scalar<double>(double value) {
    auto* scalar = PyArrayScalar_New(Double);
    if (!scalar) throw nanobind::python_error();
    PyArrayScalar_ASSIGN(scalar, Double, value);
    return nanobind::steal(scalar);
}

// Both callers pin the validated, nonempty array and supply their worker snapshot.
template<class T> nanobind::object integer_threshold_mean(const T* data, std::size_t count, int workers) {
    using Acc = std::conditional_t<std::is_signed_v<T>, std::int64_t, std::uint64_t>;
    const auto sum = [](const T* first, std::size_t n) {
        Acc total = 0;
#if defined(__SSE2__) || defined(_M_X64)
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            static const bool vectorized = slimcv::detail::simd_enabled_by_environment();
            if (vectorized && n >= 16) {
                auto lanes = _mm_setzero_si128();
                do {
                    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(first));
                    lanes = _mm_add_epi64(lanes, _mm_sad_epu8(bytes, _mm_setzero_si128()));
                    first += 16;
                    n -= 16;
                } while (n >= 16);
                lanes = _mm_add_epi64(lanes, _mm_srli_si128(lanes, 8));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(&total), lanes);
            }
        }
#endif
        return std::accumulate(first, first + n, total);
    };
    Acc total;
    {
        optional_gil_release release(count >= 4096);
        if (workers == 1) {
            total = sum(data, count);
        } else {
            std::vector<Acc> partials(workers);
            slimcv::detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
                partials[id] = sum(data + begin, end - begin);
            });
            total = std::accumulate(partials.begin(), partials.end(), Acc{0});
        }
    }
    return make_np_scalar(double(total) / double(count));
}

template<class T> nanobind::object integer_threshold_mean(const array& image, std::size_t count) {
    return integer_threshold_mean(static_cast<const T*>(image.data()), count, slimcv::detail::active_workers(count));
}

} // namespace slimcv::bindings
