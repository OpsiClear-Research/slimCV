#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace slimcv {

// 1. Focus Stacking via Modified Laplacian / Tenengrad Focus Measure +
//    Multi-Resolution Laplacian/Gaussian Pyramid Fusion.
//    frames: N pointers to contiguous (height, width, channels) float64 buffers.
//    out: contiguous (height, width, channels) float64 buffer.
bool focus_stack_into(
    std::span<const double* const> frames,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int kernel_size = 5,
    int levels = 4);

// 2. Hasinoff et al. HDR+ Temporal Burst Alignment & 2D DFT Wiener Merge.
//    frames: N pointers to contiguous (height, width, channels) float64 buffers
//            with frame 0 as the reference frame.
//    out: contiguous (height, width, channels) float64 buffer.
bool merge_burst_hdr_plus_into(
    std::span<const double* const> frames,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int tile_size = 16,
    double noise_sigma = 0.02,
    double c_factor = 8.0);

// 3. Levin, Lischinski, Weiss (TPAMI 2008) Closed-Form Alpha Matting.
//    image: (height, width, channels) normalized [0, 1] float64.
//    trimap: (height, width) float64 in [0, 1] (<= 0.01: bg, >= 0.99: fg, else unknown).
//    out_alpha: (height, width) float64 matte in [0, 1].
bool alpha_matting_closed_form_into(
    const double* image,
    const double* trimap,
    double* out_alpha,
    std::size_t height,
    std::size_t width,
    std::size_t channels = 3,
    double eps = 1e-7,
    int win_radius = 1);

// 4. Rabin / Pitie Sliced-Wasserstein Iterative Optimal Transport Color Transfer.
//    source: (src_height, src_width, 3) float64.
//    target: (tgt_height, tgt_width, 3) float64.
//    out: (src_height, src_width, 3) float64.
bool transfer_color_ot_into(
    const double* source,
    std::size_t src_height,
    std::size_t src_width,
    const double* target,
    std::size_t tgt_height,
    std::size_t tgt_width,
    double* out,
    int n_projections = 32,
    int iterations = 10,
    std::uint64_t seed = 0);

// 5. Polynomial Radial Vignetting Correction / Simulation:
//    g(r) = 1 + k1*r^2 + k2*r^4 + k3*r^6
//    out = image * g(r) if inv == true else image / g(r).
bool correct_vignetting_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double k1 = -0.2,
    double k2 = 0.0,
    double k3 = 0.0,
    std::optional<std::array<double, 2>> center = std::nullopt,
    bool inv = false);

bool correct_vignetting_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double k1 = -0.2,
    double k2 = 0.0,
    double k3 = 0.0,
    std::optional<std::array<double, 2>> center = std::nullopt,
    bool inv = false);

// 6. Subpixel Radial Chromatic Aberration Correction (warps R & B planes relative to G).
//    Expects channels >= 3 (H, W, 3+); extra channels are preserved unchanged.
bool correct_chromatic_aberration_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double red_scale = 1.005,
    double blue_scale = 0.995,
    std::optional<std::array<double, 2>> center = std::nullopt);

bool correct_chromatic_aberration_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double red_scale = 1.005,
    double blue_scale = 0.995,
    std::optional<std::array<double, 2>> center = std::nullopt);

} // namespace slimcv
