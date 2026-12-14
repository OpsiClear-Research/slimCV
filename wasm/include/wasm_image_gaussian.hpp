#pragma once

#include "image_gaussian.hpp"
#include "simd_environment.hpp"
#include <wasm_simd128.h>
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace slimcv::detail::wasm_gaussian {
using std::size_t;
constexpr size_t columns = 256, pitch = columns + 2*gaussian_local_radius;

// Scalar and SIMD arithmetic can choose different NaN payloads. Check only
// the source rows in this request, including its real vertical halo.
inline bool eligible(const float* src, size_t h, size_t w, size_t first, size_t last, size_t r) {
    if (!gaussian_band_shape(last-first, w, r) || !simd_enabled_by_environment()) return false;
    const auto top = first > r ? first-r : 0;
    const auto n = (std::min(h, last+r)-top)*w;
    src += top*w;
    auto largest = wasm_i32x4_splat(0);
    size_t i = 0;
    for (; i+4 <= n; i += 4)
        largest = wasm_i32x4_max(largest, wasm_f32x4_abs(wasm_v128_load(src+i)));
    if (wasm_v128_any_true(wasm_i32x4_gt(largest, wasm_i32x4_splat(0x7f7fffff)))) return false;
    for (; i < n; ++i) if (!std::isfinite(src[i])) return false;
    return true;
}

// The portable SDK starts at +0 and visits every tap left-to-right. Do not
// fold symmetric pairs as in the eager filter: cancellation can change a bit.
inline v128_t add(v128_t sum, v128_t x, v128_t weight) {
    return wasm_f64x2_add(sum, wasm_f64x2_mul(x, weight));
}

template<class Term>
inline void ordered(size_t taps, Term term) {
    size_t k = 0;
    for (; k+4 <= taps; k += 4) {
        term(k); term(k+1); term(k+2); term(k+3);
    }
    for (; k < taps; ++k) term(k);
}

// Four neighboring output rows reuse each promoted input pair in registers.
// Keep the rounded vertical result wide for all the shifted horizontal loads.
inline void vertical(const float* const* src, size_t start, size_t n, size_t rows,
                     double (*tile)[pitch], size_t offset, const double* kernel, size_t taps) {
    size_t x = 0;
    if (rows == 4) {
        for (; x+2 <= n; x += 2) {
            const auto load = [&](size_t k) {
                return wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(src[k]+start+x));
            };
            auto a = load(0), b = load(1), c = load(2);
            v128_t sum[4]{};
            ordered(taps, [&](size_t k) {
                const auto d = load(k+3), weight = wasm_f64x2_splat(kernel[k]);
                sum[0] = add(sum[0], a, weight);
                sum[1] = add(sum[1], b, weight);
                sum[2] = add(sum[2], c, weight);
                sum[3] = add(sum[3], d, weight);
                a = b; b = c; c = d;
            });
            for (size_t j = 0; j < 4; ++j) {
                const auto rounded = wasm_f32x4_demote_f64x2_zero(sum[j]);
                wasm_v128_store(tile[j]+offset+x, wasm_f64x2_promote_low_f32x4(rounded));
            }
        }
    }
    // Never consume a row outside the requested window, even in a short team partition.
    for (size_t j = 0; j < rows; ++j) {
        for (size_t i = x; i < n; ++i) {
            double sum = 0;
            for (size_t k = 0; k < taps; ++k) sum += double(src[j+k][start+i])*kernel[k];
            tile[j][offset+i] = float(sum);
        }
    }
}

inline void horizontal(const double* row, float* dst, size_t n, const double* kernel, size_t taps) {
    size_t x = 0;
    for (; x+8 <= n; x += 8) {
        v128_t sum[4]{};
        ordered(taps, [&](size_t k) {
            const auto weight = wasm_f64x2_splat(kernel[k]);
            for (size_t j = 0; j < 4; ++j) sum[j] = add(sum[j], wasm_v128_load(row+x+k+2*j), weight);
        });
        for (size_t j = 0; j < 4; ++j)
            wasm_v128_store64_lane(dst+x+2*j, wasm_f32x4_demote_f64x2_zero(sum[j]), 0);
    }
    for (; x < n; ++x) {
        double sum = 0;
        for (size_t k = 0; k < taps; ++k) sum += row[x+k]*kernel[k];
        dst[x] = float(sum);
    }
}

// A fixed worker-local tile replaces a full intermediate plane. Neighboring
// tiles take real halo columns; pad only where the image itself ends.
inline void band(const float* src, float* dst, size_t h, size_t w, size_t first, size_t rows,
                 const double* kernel, size_t r, Border border) {
    const auto taps = 2*r+1;
    const float* sources[2*gaussian_local_radius+4];
    alignas(16) double tile[4][pitch];
    for (size_t y = 0; y < rows; y += 4) {
        const auto count = std::min(size_t{4}, rows-y);
        const auto top = std::ptrdiff_t(first+y) - std::ptrdiff_t(r);
        for (size_t k = 0; k < count+2*r; ++k) {
            const auto row = top + std::ptrdiff_t(k);
            const auto index = size_t(row) < h ? size_t(row) : gaussian_boundary(row, h, border);
            sources[k] = src+index*w;
        }
        for (size_t x = 0; x < w; x += columns) {
            const auto n = std::min(columns, w-x);
            const auto left = std::min(r, x), right = std::min(r, w-x-n);
            vertical(sources, x-left, left+n+right, count, tile, r-left, kernel, taps);
            for (size_t j = 0; j < count; ++j) {
                auto* begin = tile[j]+(r-left);
                auto* end = begin+left+n+right;
                for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(r-left); ++i)
                    begin[-1-i] = begin[border == Border::nearest ? 0 : i];
                for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(r-right); ++i)
                    end[i] = end[border == Border::nearest ? -1 : -1-i];
                horizontal(tile[j], dst+(y+j)*w+x, n, kernel, taps);
            }
        }
    }
}
} // namespace slimcv::detail::wasm_gaussian
