#pragma once

#include "image_gaussian.hpp"
#ifdef __wasm_simd128__
#include "wasm_image_gaussian.hpp"
#endif
#include <algorithm>
#include <cstddef>
#include <new>

namespace slimcv::pipeline::backend::vector_detail {

// One owner at a time uses this storage. Only a strip's row pointers, a
// padded vertical result and the normalized, rounded half-kernel are live.
struct FastGaussian {
    using size_t = std::size_t;
    using Index = std::ptrdiff_t;
    static constexpr size_t strip = 32;
    static constexpr size_t columns(size_t w, size_t r) {
        return std::min(w, std::max(size_t{4096}, 4*r));
    }
    static constexpr size_t workspace(size_t w, size_t r) {
        return (strip+2*r)*sizeof(const float*) + (r+1+columns(w,r)+2*r)*sizeof(float);
    }

    size_t width, radius;
    Border border;
    const float** rows;
    float* kernel;
    float* padded;

    FastGaussian(size_t w, size_t r, Border mode, double sigma, const double* weights, std::byte* scratch)
        : width(w), radius(r), border(mode), kernel(reinterpret_cast<float*>(scratch+(strip+2*r)*sizeof(const float*))),
          padded(kernel+r+1) {
        if (!weights) {
            // Even on 32-bit hosts the pointer table fits r+1 doubles.
            auto* half = ::new (scratch) double[r+1];
            slimcv::detail::gaussian_half_kernel(half,r,sigma);
            weights = half;
        }
        for (size_t k = 0; k <= r; ++k) kernel[k] = static_cast<float>(weights[k]);
        rows = ::new (scratch) const float*[strip+2*r];
    }

    template<class Source>
    void scalar(Source at, float* dst, size_t n, size_t x = 0) const {
        for (; x < n; ++x) {
            float sum = at(0)[x]*kernel[0];
            // Weight before adding: two finite neighbors can overflow a float.
            for (Index k = 1; k <= Index(radius); ++k)
                sum += at(-k)[x]*kernel[k] + at(k)[x]*kernel[k];
            dst[x] = sum;
        }
    }

    template<class VerticalPass, class HorizontalPass>
    void filter_vh(const float* src, float* dst, size_t h, size_t first, size_t last,
                   VerticalPass vertical_pass, HorizontalPass horizontal_pass) const {
        const auto span = columns(width,radius);
        for (size_t x = 0; x < width; x += span) {
            const auto n = std::min(width-x,span);
            const auto left = x > radius ? x-radius : 0;
            const auto right = std::min(width,x+n+radius);
            const auto lo = radius-(x-left), hi = x+n+radius-right;
            auto* start = padded+lo;
            auto* end = start+(right-left);
            for (size_t y = first; y < last; y += strip) {
                const auto count = std::min(last-y,strip);
                for (size_t j = 0; j < count+2*radius; ++j) {
                    const auto pos = Index(y+j)-Index(radius);
                    const auto row = size_t(pos) < h ? size_t(pos) : slimcv::detail::gaussian_boundary(pos,h,border);
                    rows[j] = src+row*width+left;
                }
                for (size_t j = 0; j < count; ++j) {
                    const auto* window = rows+j+radius;
                    vertical_pass(window, start, right-left);
                    if (border == Border::nearest) {
                        std::fill_n(padded,lo,start[0]);
                        std::fill_n(end,hi,end[-1]);
                    } else {
                        // Reflect outward in lockstep, including repeated crossings.
                        for (Index k = 0; k < Index(std::max(lo,hi)); ++k) {
                            if (k < Index(lo)) start[-1-k] = start[k];
                            if (k < Index(hi)) end[k] = end[-1-k];
                        }
                    }
                    const auto* center = padded+radius;
                    horizontal_pass(center, dst+(y+j-first)*width+x, n);
                }
            }
        }
    }

    template<class Pass>
    void filter(const float* src, float* dst, size_t h, size_t first, size_t last, Pass pass) const {
        filter_vh(src, dst, h, first, last,
                  [&](const float* const* window, float* out, size_t n) {
                      pass([&](Index k) { return window[k]; }, out, n);
                  },
                  [&](const float* center, float* out, size_t n) {
                      pass([&](Index k) { return center + k; }, out, n);
                  });
    }

#ifdef SLIMCV_AVX2
    void avx2(const float*, float*, size_t h, size_t first, size_t last) const;
#endif
#ifdef __wasm_simd128__
    void wasm128(const float* src, float* dst, size_t h, size_t first, size_t last) const {
        filter_vh(src, dst, h, first, last,
                  [&](const float* const* window, float* out, size_t n) {
                      slimcv::detail::wasm_gaussian::fast_vertical(window, kernel, radius, out, n);
                  },
                  [&](const float* center, float* out, size_t n) {
                      slimcv::detail::wasm_gaussian::fast_horizontal(center, kernel, radius, out, n);
                  });
    }
#endif
    void run(const float* src, float* dst, size_t h, size_t first, size_t last) const {
#ifdef SLIMCV_AVX2
        if (width >= 8 && has_avx2()) return avx2(src,dst,h,first,last);
#endif
#ifdef __wasm_simd128__
        if (width >= 4 && slimcv::detail::simd_enabled_by_environment()) return wasm128(src,dst,h,first,last);
#endif
        filter(src,dst,h,first,last,[&](auto at, float* out, size_t n) { scalar(at,out,n); });
    }
};

} // namespace slimcv::pipeline::backend::vector_detail
