#pragma once

#include "slimcv/pipeline_image.hpp"
#ifdef SLIMCV_AVX2
#include "image_gaussian.hpp"
#include "simd.hpp"
#include <algorithm>
#endif

namespace slimcv::pipeline {

// Forward complete branches only when the horizontal executor can stream
// the common Gaussian (optionally with byte RGB or a shared gradient).
bool can_stream_gaussian_masks(const View&, std::span<const std::span<const Transform>> branches);

template<class T, class Out>
bool dense_gaussian(const T*, Out*, std::size_t, std::size_t, const Transform&, std::size_t) {
    return false;
}

#ifdef SLIMCV_AVX2
// Validated, disjoint 2D buffers and a nonzero radius. The SDK folds only
// complete eight-pixel groups in each pass, excluding horizontal borders.
template<>
inline bool dense_gaussian<float, float>(const float* src, float* result, std::size_t h, std::size_t w,
                                         const Transform& op, std::size_t radius) {
    constexpr std::size_t max_height = 128, max_radius = 16, lanes = 8;
    if (h > max_height || radius > max_radius || w < lanes || w >= 2*radius+lanes || !has_avx2())
        return false;
    // Scalar and vector additions can select different NaN payloads.
    if (!simd::contrast_finite(src, h*w, true)) return false;

    const auto pad = [&](auto* storage, std::size_t length) {
        auto* first = storage+radius;
        auto* end = first+length;
        if (op.border == Border::nearest) {
            std::fill_n(storage, radius, first[0]);
            std::fill_n(end, radius, end[-1]);
        } else {
            // Grow both halos outwards so reflection can cross the image repeatedly.
            for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(radius); ++k) {
                first[-1-k] = first[k];
                end[k] = end[-1-k];
            }
        }
    };
    const float* rows[max_height+2*max_radius];
    for (std::size_t y = 0; y < h; ++y) rows[radius+y] = src+y*w;
    pad(rows, h);

    double kernel[2*max_radius+1];
    slimcv::detail::gaussian_kernel(kernel, radius, op.parameter);
    const auto taps = 2*radius+1;
    float padded[4*max_radius+lanes]; // w < 2*radius+lanes, plus both halos
    for (std::size_t y = 0; y < h; ++y) {
        simd::convolve_known(rows+y, padded+radius, w, kernel, taps, true);
        pad(padded, w);
        simd::convolve_padded(padded, result+y*w, w, kernel, taps);
    }
    return true;
}
#endif

} // namespace slimcv::pipeline
