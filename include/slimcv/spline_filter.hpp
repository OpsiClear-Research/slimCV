#pragma once

#include "slimcv/gaussian_nd.hpp"
#include <array>
#include <cstddef>
#include <vector>

namespace slimcv::detail {
std::array<double, 6> spline_weights(double coordinate, int order);
void spline_filter_into(const double* input, double* output,
                        const std::vector<std::size_t>& shape, int order, GaussianBorder mode,
                        bool legacy_reflect, bool allow_simd);
} // namespace slimcv::detail

namespace slimcv {

// Compute B-spline interpolation weights for orders 0 through 5.
inline std::array<double, 6> spline_weights(double coordinate, int order) {
    return detail::spline_weights(coordinate, order);
}

// Separable N-D B-spline prefilter for contiguous float64 buffers (orders 0..5).
// Input and output may be disjoint or identical. Order 0/1 copies without prefiltering.
inline void spline_filter_into(const double* input, double* output,
                               const std::vector<std::size_t>& shape, int order = 3,
                               GaussianBorder mode = GaussianBorder::mirror,
                               bool legacy_reflect = false,
                               bool allow_simd = true) {
    detail::spline_filter_into(input, output, shape, order, mode, legacy_reflect, allow_simd);
}

} // namespace slimcv
