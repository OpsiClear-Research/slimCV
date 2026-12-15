#pragma once

#include "convert.hpp"
#include <cstddef>
#include <span>

namespace slimcv {

// -----------------------------------------------------------------------------
// 1. Recursive O(1) IIR Gaussian Filter (Young-Van Vliet / Deriche)
// -----------------------------------------------------------------------------

enum class IirMethod {
    young_van_vliet,
    deriche
};

// Arbitrary N-D separable recursive IIR Gaussian smoothing and derivatives.
// Supports source_type / output_type in {PixelType::uint8, PixelType::float32,
// PixelType::float64}. Axes with sigmas[axis] == 0.0 are skipped.
// order in {0, 1, 2}. Young-Van Vliet uses 3rd-order Van Vliet-Young-Verbeek
// poles with Triggs-Sdika exact symmetric/reflect boundary conditions; Deriche
// uses 4th-order causal+anticausal recurrence for orders 0, 1, 2.
// Buffers must be contiguous and non-null for non-empty shapes.
// Returns false on invalid arguments or unsupported pixel types.
bool gaussian_iir_into(
    const void* input,
    void* output,
    PixelType source_type,
    PixelType output_type,
    std::span<const std::size_t> shape,
    std::span<const double> sigmas,
    int order = 0,
    IirMethod method = IirMethod::young_van_vliet);

// -----------------------------------------------------------------------------
// 2. Fast O(1) Guided Filter (He et al. TPAMI 2013 & Fast Subsampled 2015)
// -----------------------------------------------------------------------------

// Edge-preserving O(N) guided filter in C-order HWC layout.
// guide: (height, width, guide_channels) with guide_channels in {1, 3}.
// src:   (height, width, src_channels) with src_channels >= 1.
// dst:   (height, width, src_channels), disjoint from guide and src (may alias
//        src only when subsample == 1? Caller should supply disjoint dst).
// radius >= 0, eps >= 0, subsample >= 1 (subsample > 1 enables Fast Guided Filter).
bool guided_filter_into(
    const double* guide,
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample = 1);

bool guided_filter_into(
    const float* guide,
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample = 1);

// -----------------------------------------------------------------------------
// 3. Paris-Durand Bilateral Grid (O(N))
// -----------------------------------------------------------------------------

// Fast O(N) bilateral filter approximation in C-order HWC layout.
// Trilinear homogeneous splatting into a 3D (gh, gw, gr) grid, separable 3D
// [1, 4, 6, 4, 1]/16 binomial blur passes, and normalized trilinear slicing.
// Supports channels >= 1 (uses scalar mean intensity for the range axis when
// channels > 1). sigma_spatial > 0, sigma_range > 0.
bool bilateral_grid_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_spatial,
    double sigma_range);

bool bilateral_grid_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_spatial,
    double sigma_range);

// -----------------------------------------------------------------------------
// 4. Permutohedral Lattice (Adams et al. EG 2010, O(d^2 N))
// -----------------------------------------------------------------------------

// High-dimensional Gaussian filter on arbitrary feature_dim >= 1 and
// value_dim >= 1 using the A_d^* permutohedral lattice:
//   features: (n_points, feature_dim) row-major
//   values:   (n_points, value_dim) row-major
//   out:      (n_points, value_dim) row-major
// Evaluates normalized Gaussian weighted average exp(-||f_i - f_j||^2 / (2 * spatial_std^2)).
bool permutohedral_filter_into(
    const float* features,
    std::size_t feature_dim,
    const float* values,
    std::size_t value_dim,
    float* out,
    std::size_t n_points,
    double spatial_std = 1.0);

bool permutohedral_filter_into(
    const double* features,
    std::size_t feature_dim,
    const double* values,
    std::size_t value_dim,
    double* out,
    std::size_t n_points,
    double spatial_std = 1.0);

// 2D joint/self bilateral filter helper over HWC images using the permutohedral
// lattice in (2 + guide_channels)-D feature space (e.g., 5D XY+RGB).
// If guide == nullptr, src is used as the guidance image (guide_channels must equal src_channels).
bool permutohedral_bilateral_2d_into(
    const float* src,
    const float* guide,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t src_channels,
    std::size_t guide_channels,
    double sigma_spatial,
    double sigma_range);

bool permutohedral_bilateral_2d_into(
    const double* src,
    const double* guide,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t src_channels,
    std::size_t guide_channels,
    double sigma_spatial,
    double sigma_range);

} // namespace slimcv
