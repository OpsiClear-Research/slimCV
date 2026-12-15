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

// Four overlapping windows start one row apart vertically or two columns
// apart horizontally. Stream their union in source order: a shared sample
// is loaded once, and equal coefficients can reuse its product, not its sum.
// Every individual accumulator still sees taps 0..2*r in that order.
template<size_t Shift, class Load, class Store>
inline size_t fixed_windows(size_t n, const double* kernel, size_t taps, Load load, Store store) {
    constexpr size_t advance = Shift == 1 ? 2 : 8;
    if (n < advance) return 0;
    const auto run = [&]<size_t r>() {
        v128_t weights[r+1];
        for (size_t k = 0; k <= r; ++k) weights[k] = wasm_f64x2_splat(kernel[k]);
        size_t x = 0;
        for (; x+advance <= n; x += advance) {
            v128_t sum[4]{};
            // Resolve the window intersections and coefficient indices at compile time.
#pragma clang loop unroll(full)
            for (size_t i = 0; i < 2*r+1+3*Shift; ++i) {
                const auto sample = load(x, i);
#pragma clang loop unroll(full)
                for (size_t j = 0; j < 4; ++j) {
                    if (i < j*Shift || i > j*Shift+2*r) continue;
                    const auto k = i-j*Shift;
                    sum[j] = add(sum[j], sample, weights[std::min(k, 2*r-k)]);
                }
            }
            for (size_t j = 0; j < 4; ++j) store(x, j, sum[j]);
        }
        return x;
    };
    if (taps == 9) return run.template operator()<4>();
    if (taps == 5) return run.template operator()<2>();
    if (taps == 17) return run.template operator()<8>();
    return 0;
}

template<class Load>
inline v128_t pair(const double* kernel, size_t taps, Load load) {
    v128_t sum{};
    ordered(taps, [&](size_t k) { sum = add(sum, load(k), wasm_f64x2_splat(kernel[k])); });
    return sum;
}

// Four neighboring output rows reuse each promoted input pair in registers.
// Keep the rounded vertical result wide for all the shifted horizontal loads.
inline void vertical(const float* const* src, size_t start, size_t n, size_t rows,
                     double (*tile)[pitch], size_t offset, const double* kernel, size_t taps) {
    const auto load = [&](size_t x, size_t k) {
        return wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(src[k]+start+x));
    };
    const auto store = [&](size_t x, size_t j, v128_t sum) {
        const auto rounded = wasm_f32x4_demote_f64x2_zero(sum);
        wasm_v128_store(tile[j]+offset+x, wasm_f64x2_promote_low_f32x4(rounded));
    };
    size_t x = 0;
    if (rows == 4) {
        x = fixed_windows<1>(n, kernel, taps, load, store);
        for (; x+2 <= n; x += 2) {
            auto a = load(x, 0), b = load(x, 1), c = load(x, 2);
            v128_t sum[4]{};
            ordered(taps, [&](size_t k) {
                const auto d = load(x, k+3), weight = wasm_f64x2_splat(kernel[k]);
                sum[0] = add(sum[0], a, weight);
                sum[1] = add(sum[1], b, weight);
                sum[2] = add(sum[2], c, weight);
                sum[3] = add(sum[3], d, weight);
                a = b; b = c; c = d;
            });
            for (size_t j = 0; j < 4; ++j) store(x, j, sum[j]);
        }
    }
    // Never consume a row outside the requested window, even in a short team partition.
    for (size_t j = 0; j < rows; ++j) {
        size_t i = x;
        for (; i+2 <= n; i += 2)
            store(i, j, pair(kernel, taps, [&](size_t k) { return load(i, j+k); }));
        if (i < n) {
            double sum = 0;
            for (size_t k = 0; k < taps; ++k) sum += double(src[j+k][start+i])*kernel[k];
            tile[j][offset+i] = float(sum);
        }
    }
}

inline void horizontal(const double* row, float* dst, size_t n, const double* kernel, size_t taps) {
    const auto load = [&](size_t x, size_t k) { return wasm_v128_load(row+x+k); };
    const auto store = [&](size_t x, size_t j, v128_t sum) {
        wasm_v128_store64_lane(dst+x+2*j, wasm_f32x4_demote_f64x2_zero(sum), 0);
    };
    size_t x = fixed_windows<2>(n, kernel, taps, load, store);
    for (; x+8 <= n; x += 8) {
        v128_t sum[4]{};
        ordered(taps, [&](size_t k) {
            const auto weight = wasm_f64x2_splat(kernel[k]);
            for (size_t j = 0; j < 4; ++j) sum[j] = add(sum[j], load(x, k+2*j), weight);
        });
        for (size_t j = 0; j < 4; ++j) store(x, j, sum[j]);
    }
    for (; x+2 <= n; x += 2)
        store(x, 0, pair(kernel, taps, [&](size_t k) { return load(x, k); }));
    if (x < n) {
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
        size_t carried = 0;
        for (size_t x = 0; x < w; x += columns) {
            const auto n = std::min(columns, w-x), right = std::min(r, w-x-n);
            vertical(sources, x+carried, n-carried+right, count, tile, r+carried, kernel, taps);
            for (size_t j = 0; j < count; ++j) {
                auto* begin = tile[j]+r;
                auto* end = begin+n+right;
                if (!x) {
                    for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(r); ++i)
                        begin[-1-i] = begin[border == Border::nearest ? 0 : i];
                }
                for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(r-right); ++i)
                    end[i] = end[border == Border::nearest ? -1 : -1-i];
                horizontal(tile[j], dst+(y+j)*w+x, n, kernel, taps);
                // Save the next left halo and its already rounded leading
                // columns. A final strip narrower than r is entirely here.
                if (right) std::copy_n(tile[j]+n, r+right, tile[j]);
            }
            carried = right;
        }
    }
}

// WASM SIMD128 f32x4 kernels matching FastGaussian's weighted-pair arithmetic order.
template<class Source>
inline void fast_pass_f32x4(Source at, const float* kernel, size_t radius, float* dst, size_t n) {
    size_t x = 0;
    const auto blocks = [&]<size_t N>() {
        const auto center = wasm_f32x4_splat(kernel[0]);
        for (; x + 4 * N <= n; x += 4 * N) {
            v128_t sum[N];
            const auto* mid = at(0) + x;
            for (size_t i = 0; i < N; ++i)
                sum[i] = wasm_f32x4_mul(wasm_v128_load(mid + 4 * i), center);
            for (std::ptrdiff_t k = 1; k <= std::ptrdiff_t(radius); ++k) {
                const auto weight = wasm_f32x4_splat(kernel[k]);
                const auto* left = at(-k) + x;
                const auto* right = at(k) + x;
                for (size_t i = 0; i < N; ++i) {
                    const auto a = wasm_f32x4_mul(wasm_v128_load(left + 4 * i), weight);
                    const auto b = wasm_f32x4_mul(wasm_v128_load(right + 4 * i), weight);
                    sum[i] = wasm_f32x4_add(sum[i], wasm_f32x4_add(a, b));
                }
            }
            for (size_t i = 0; i < N; ++i) wasm_v128_store(dst + x + 4 * i, sum[i]);
        }
    };
    blocks.template operator()<4>();
    blocks.template operator()<1>();
    for (; x < n; ++x) {
        float sum = at(0)[x] * kernel[0];
        for (std::ptrdiff_t k = 1; k <= std::ptrdiff_t(radius); ++k)
            sum += at(-k)[x] * kernel[k] + at(k)[x] * kernel[k];
        dst[x] = sum;
    }
}

inline void fast_vertical(const float* const* window, const float* kernel, size_t radius,
                          float* dst, size_t n) {
    fast_pass_f32x4([&](std::ptrdiff_t k) { return window[k]; }, kernel, radius, dst, n);
}

inline void fast_horizontal(const float* center, const float* kernel, size_t radius,
                            float* dst, size_t n) {
    fast_pass_f32x4([&](std::ptrdiff_t k) { return center + k; }, kernel, radius, dst, n);
}
} // namespace slimcv::detail::wasm_gaussian
