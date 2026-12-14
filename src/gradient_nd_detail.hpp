#pragma once

#include "slimcv/gradient_nd.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace slimcv::detail {

// Compiled reflect-border magnitudes only; validated shape and disjoint buffers.
// A refusal leaves dst untouched so the caller can run the ordered stencil.
bool try_factored_gradient(const float* src, float* dst, std::span<const std::size_t> shape,
                           EdgeFilter filter, int workers);

// Nonzero products per direction: omit the middle plane of a 3^rank box.
constexpr std::size_t gradient_nd_taps(std::size_t rank) noexcept {
    constexpr std::size_t taps[]{2, 6, 18, 54};
    return taps[rank - 1];
}

// A magnitude has parallel work on all axes even on short volumes. Allow
// half a million dense products per worker there, retaining the pipeline's
// 8192-site floor. Divide before scaling by count to avoid overflow.
constexpr int gradient_nd_workers(std::size_t count, std::size_t rank,
                                  std::size_t components, int limit) noexcept {
    if (limit <= 1) return 1;
    const std::size_t min_products = rank >= 3 && components > 1 ? 512 * 1024 : 1024 * 1024;
    const auto products = gradient_nd_taps(rank) * components;
    const auto grain = std::max<std::size_t>(8192, (min_products + products - 1) / products);
    return static_cast<int>(std::clamp(count / grain, std::size_t{1}, std::size_t(limit)));
}

// Give the ordered and factored paths the same ownership. Whole rows avoid
// short strips and duplicated Y halos at a cut. Keep pixel cuts for very
// wide, shallow images where rounding a worker's share would skew the load.
template<class F>
void partition_gradient_rows(std::size_t count, std::size_t cols, int workers, const F& body) {
    if (workers <= 1) {
        body(std::size_t{0}, count, std::size_t{0});
        return;
    }
    const auto rows = count / cols, team = std::size_t(workers);
    const bool whole = rows >= 8 * team || rows % team == 0;
    const auto stride = whole ? cols : 1;
    partition(whole ? rows : count, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
        body(begin * stride, end * stride, id);
    });
}

} // namespace slimcv::detail

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
bool factored_gradient(const float*, float*, std::span<const std::size_t>, EdgeFilter, int);

// Process complete vectors from the interior [begin, end), returning the first unprocessed site.
std::size_t gradient_line(const float*, float*, std::size_t begin, std::size_t end);
std::size_t gradient_line(const double*, double*, std::size_t begin, std::size_t end);
std::size_t gradient_line(const std::uint8_t*, double*, std::size_t begin, std::size_t end);
} // namespace slimcv::simd
#endif

namespace slimcv::detail {
namespace gradient_line {

template<class T> inline double intensity(T sample) {
    if constexpr (std::is_same_v<T, std::byte>) return sample != std::byte{0} ? 1. : 0.;
    else if constexpr (std::is_floating_point_v<T>) return double(sample);
    else {
        const auto value = double(sample) * (1. / double(std::numeric_limits<T>::max()));
        if constexpr (std::is_signed_v<T>) return std::max(value, -1.);
        else return value;
    }
}

template<class T>
inline constexpr bool fast_input = std::is_floating_point_v<T> || std::is_same_v<T, std::uint8_t>;

template<class Output>
inline Output derivative(double left, double right) {
    // Keep the initial +0 and both products: right - left can give -0.
    double sum = 0.;
    sum += left * -1.;
    sum += right * 1.;
    return Output(sum);
}

template<class Input, class Output>
inline void interior(const Input* input, Output* output, std::size_t x, std::size_t stop) {
#ifdef SLIMCV_AVX2
    if constexpr (fast_input<Input>) {
        if (x + 4 <= stop && has_avx2()) x = simd::gradient_line(input, output, x, stop);
    }
#endif
    for (; x < stop; ++x)
        output[x] = derivative<Output>(intensity(input[x-1]), intensity(input[x+1]));
}

} // namespace gradient_line

// Validated, disjoint, nonempty reflect line small enough for one worker.
template<class Input, class Output>
inline void dense_gradient_line(const Input* src, Output* result, std::size_t count) {
    using gradient_line::derivative;
    using gradient_line::intensity;
    const auto first = intensity(src[0]);
    if (count == 1) {
        result[0] = derivative<Output>(first, first);
        return;
    }
    result[0] = derivative<Output>(first, intensity(src[1]));
    gradient_line::interior(src, result, 1, count - 1);
    result[count-1] = derivative<Output>(intensity(src[count-2]), intensity(src[count-1]));
}

} // namespace slimcv::detail
