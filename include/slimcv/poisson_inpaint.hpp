#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv {

enum class PoissonBlendMethod {
    normal = 0,
    mixed = 1,
    monochrome = 2,
};

// Seamless Poisson cloning (Perez et al., SIGGRAPH 2003).
// src:    (src_h, src_w, channels) row-major C-order
// dst:    (dst_h, dst_w, channels) row-major C-order
// mask:   (src_h, src_w) nonzero inside Omega
// out:    (dst_h, dst_w, channels) row-major C-order
// center_y, center_x: target center in dst (row, col) where the mask bounding box center is placed.
// Uses O(N log N) DST-I (slimcv::dstn_into) for rectangular masks (H_m, W_m >= 2)
// and AMG-preconditioned CG (slimcv::sparse::AmgPreconditioner) for arbitrary masks.
bool poisson_blend_into(
    const double* src,
    const double* dst,
    const std::uint8_t* mask,
    double* out,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t center_y,
    std::ptrdiff_t center_x,
    PoissonBlendMethod method = PoissonBlendMethod::normal);

bool poisson_blend_into(
    const float* src,
    const float* dst,
    const std::uint8_t* mask,
    float* out,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t center_y,
    std::ptrdiff_t center_x,
    PoissonBlendMethod method = PoissonBlendMethod::normal);

// Telea FMM Eikonal inpainting (Telea 2004).
// image: (height, width, channels) row-major C-order
// mask:  (height, width) nonzero where pixels are unknown and to be inpainted
// out:   (height, width, channels) row-major C-order
// radius > 0: neighborhood radius in pixels (default 3.0).
bool inpaint_telea_into(
    const double* image,
    const std::uint8_t* mask,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double radius = 3.0);

bool inpaint_telea_into(
    const float* image,
    const std::uint8_t* mask,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double radius = 3.0);

} // namespace slimcv
