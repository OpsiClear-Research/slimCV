#pragma once

#include "slimcv/adaptive.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/gaussian_nd.hpp"
#include <cstddef>
#include <vector>

namespace slimcv::detail {
// Prepared native aligned C float32/64, positive rank1..4, disjoint same-type
// output. Reflect, origin0; even windows use left=window/2. Size1 still runs
// the source recurrence. DP accumulation, division and per-output typed cast.
// False means discard the private output and use the source primitive:
// nonfinite/subnormal/extreme input, unsupported FP environment or arithmetic.
// Caller and worker floating environments are restored. Global worker snapshot.
bool uniform_filter1d_into(const void* input, void* output, PixelType type,
    const std::vector<std::size_t>& shape, std::size_t axis, std::size_t window, int workers);
} // namespace slimcv::detail

namespace slimcv {

// N-D separable uniform (box) filter for contiguous float32/float64 buffers.
// Buffers must not overlap. Supports per-axis window sizes and border modes.
inline void uniform_filter_into(const void* input, void* output, PixelType type,
                                const std::vector<std::size_t>& shape,
                                const std::vector<std::size_t>& size,
                                const std::vector<GaussianBorder>& modes,
                                double cval = 0.0) {
    adaptive_filter_into(input, output, type, shape, size, modes,
                         AdaptiveMethod::mean, cval, false);
}

inline void uniform_filter_into(const void* input, void* output, PixelType type,
                                const std::vector<std::size_t>& shape,
                                std::size_t size = 3,
                                GaussianBorder mode = GaussianBorder::reflect,
                                double cval = 0.0) {
    std::vector<std::size_t> sizes(shape.size(), size);
    std::vector<GaussianBorder> modes(shape.size(), mode);
    adaptive_filter_into(input, output, type, shape, sizes, modes,
                         AdaptiveMethod::mean, cval, false);
}

} // namespace slimcv
