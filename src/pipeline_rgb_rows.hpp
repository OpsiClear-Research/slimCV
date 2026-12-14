#pragma once

#include "image_fused.hpp"
#include "image_gaussian.hpp"
#include <cstddef>
#include <span>

namespace slimcv::detail {

// A validated disjoint 2D Gaussian followed by gradient masks. Each of the
// three filters occurs at most once. Single destinations come first; a null
// destination sends one rounded magnitude row to all that filter's consumers.
struct GaussianMaskStrip {
    static constexpr std::size_t max_radius = 64, min_band = 8, max_band = 64;
    std::size_t h, w, radius;
    const double* kernel;
    Border border;
    std::span<const GradientMask> filters;
    const void* context;
    void (*project)(const void*, EdgeFilter, std::size_t, const void*);

    static std::size_t stride(std::size_t h, std::size_t w, std::size_t radius,
                              std::size_t item, bool rgb, std::size_t limit, [[maybe_unused]] std::size_t owners = 1) {
        if (!radius || radius > max_radius) return 0;
        auto rows = 4 + (rgb ? 2*radius+1 : 0); // vertical row, three rounded rows and RGB ring
        if (h <= rows) return 0;
#ifdef SLIMCV_AVX2
        // Amortize the SIMD tap ring and grouped gradients on the same band.
        // Every candidate leases a slab per planned owner, even if the runtime
        // shrinks the team. Keep their combined expansion below half a plane.
        if (item == sizeof(float) && gaussian_band_shape(h,w,radius) && has_avx2()) {
            const auto budget = std::min(limit, (h*w*item-1)/(2*owners)) & ~std::size_t{63};
            const auto capacity = budget/(w*item);
            if (capacity >= min_band+2) rows = std::min(max_band, (capacity-2)/4*4)+2;
        }
#endif
        const auto bytes = (rows*w*item + 63) & ~std::size_t{63};
        return bytes <= limit && bytes < h*w*item ? bytes : 0;
    }

    template<class Input>
    void run(const Input* src, std::byte* scratch, std::size_t stride, int workers) const;
};

} // namespace slimcv::detail
