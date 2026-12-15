#pragma once

#include <array>
#include <cstddef>
#include <span>

namespace slimcv {

struct SuperresBtvOptions {
    std::size_t scale = 2;
    double psf_sigma = 0.8;
    double lam = 0.05;
    double alpha = 0.6;
    int p_radius = 2;
    int max_iters = 40;
    // Optional per-frame (dy, dx) sub-pixel shifts in LR pixel units (length = frames.size()).
    // Convention: frame_k[y, x] samples reference at (y + dy_k, x + dx_k), matching
    // phase_cross_correlation(frame_0, frame_k).
    // Mutually exclusive with affine_warps; if both are empty, motion is estimated automatically.
    std::span<const std::array<double, 2>> shifts{};
    // Optional per-frame 2x3 row-major affine warp matrices in LR coordinates
    // mapping reference (x, y) to frame_k (xp, yp) (ECC convention).
    std::span<const std::array<double, 6>> affine_warps{};
};

// Classical multi-frame super-resolution with Gaussian PSF forward/adjoint operators
// and Bilateral Total Variation (BTV) regularization.
// frames: span of pointers to N contiguous LR frames, each (lr_height, lr_width, channels).
// out:    contiguous HR output buffer of shape (lr_height * scale, lr_width * scale, channels).
// Returns false on invalid arguments or non-finite inputs.
bool superres_btv_into(
    std::span<const double* const> frames,
    std::size_t lr_height,
    std::size_t lr_width,
    std::size_t channels,
    double* out,
    const SuperresBtvOptions& options = {});

bool superres_btv_into(
    std::span<const float* const> frames,
    std::size_t lr_height,
    std::size_t lr_width,
    std::size_t channels,
    float* out,
    const SuperresBtvOptions& options = {});

} // namespace slimcv
