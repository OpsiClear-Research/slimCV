#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace slimcv {

// Collapse a Burt-Adelson Laplacian/residual pyramid back to full resolution.
// Levels must be ordered fine -> coarse, each with shape (heights[k], widths[k], channels).
bool pyramid_collapse_into(
    std::span<const double* const> levels,
    std::span<const std::size_t> heights,
    std::span<const std::size_t> widths,
    std::size_t channels,
    double* out);

bool pyramid_collapse_into(
    std::span<const float* const> levels,
    std::span<const std::size_t> heights,
    std::span<const std::size_t> widths,
    std::size_t channels,
    float* out);

// Debevec & Malik (1997) CRF calibration from P uint8 exposures of shape (height, width, channels).
// response_out has length 256 * channels: response_out[z * channels + c] = g_c(z).
bool calibrate_debevec_into(
    std::span<const std::uint8_t* const> images,
    std::span<const double> times,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double lam,
    std::size_t samples,
    double* response_out);

// Debevec & Malik (1997) HDR irradiance merge.
// response may be nullptr (automatically calibrates for P >= 2, linear fallback for P == 1).
bool merge_debevec_into(
    std::span<const std::uint8_t* const> images,
    std::span<const double> times,
    const double* response,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double* hdr_out);

// Mertens, Kautz & Van Reeth (2007) multi-exposure fusion.
bool merge_mertens_into(
    std::span<const double* const> images,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight,
    double* out);

bool merge_mertens_into(
    std::span<const float* const> images,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight,
    float* out);

// Tone Mapping Operators (Reinhard 2005, Drago 2003, Durand 2002, Mantiuk 2006).
bool tonemap_reinhard_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double intensity = 0.0,
    double light_adapt = 1.0,
    double color_adapt = 0.0);

bool tonemap_reinhard_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double intensity = 0.0,
    double light_adapt = 1.0,
    double color_adapt = 0.0);

bool tonemap_drago_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double saturation = 1.0,
    double bias = 0.85);

bool tonemap_drago_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double saturation = 1.0,
    double bias = 0.85);

bool tonemap_durand_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double contrast = 4.0,
    double saturation = 1.0,
    double sigma_spatial = 8.0,
    double sigma_range = 0.4);

bool tonemap_durand_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double contrast = 4.0,
    double saturation = 1.0,
    double sigma_spatial = 8.0,
    double sigma_range = 0.4);

bool tonemap_mantiuk_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double scale = 0.7,
    double saturation = 1.0);

bool tonemap_mantiuk_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma = 1.0,
    double scale = 0.7,
    double saturation = 1.0);

// Dark Channel Prior Single Image Dehazing (He, Sun & Tang 2011).
// image, out: (height, width, channels) normalized to [0, 1].
bool dehaze_dcp_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int patch_size = 15,
    double omega = 0.95,
    double t_min = 0.1,
    int radius = 40,
    double eps = 1e-3);

bool dehaze_dcp_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int patch_size = 15,
    double omega = 0.95,
    double t_min = 0.1,
    int radius = 40,
    double eps = 1e-3);

// Burt-Adelson multi-band Laplacian pyramid blending.
// img1, img2, out: (height, width, channels); mask: (height, width).
bool multiband_blend_into(
    const double* img1,
    const double* img2,
    const double* mask,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int levels = 5);

bool multiband_blend_into(
    const float* img1,
    const float* img2,
    const float* mask,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int levels = 5);

} // namespace slimcv
