#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace slimcv {

enum class CdtMetric {
    cityblock,
    chessboard,
};

// Exact O(DN) separable Felzenszwalb-Huttenlocher 1D parabolic envelope over
// an arbitrary-rank C-order array.
// - lower_envelope == true:  min_y (src[y] + weight_scale * sum_d (sampling[d] * (x_d - y_d))^2)
// - lower_envelope == false: max_y (src[y] - weight_scale * sum_d (sampling[d] * (x_d - y_d))^2)
// If sampling is empty, unit sampling (1.0) is used for every axis.
// Supports in-place operation (src == dst). OpenMP parallel per scanline.
template <class T>
void parabolic_envelope_nd_into(
    const T* src,
    T* dst,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    bool lower_envelope,
    double weight_scale = 1.0);

extern template void parabolic_envelope_nd_into<float>(
    const float*, float*, std::span<const std::size_t>, std::span<const double>, bool, double);
extern template void parabolic_envelope_nd_into<double>(
    const double*, double*, std::span<const std::size_t>, std::span<const double>, bool, double);

// Exact ND Euclidean Distance Transform (zero = background feature, nonzero = foreground).
// Uncapped rank (>= 1) and extent.
// - sampling: empty (defaults to 1.0 per axis) or size == shape.size().
// - distances: optional output of prod(shape) elements (may be nullptr if indices != nullptr).
// - indices: optional coordinate indices of shape (shape.size(), prod(shape)) in C-order,
//            matching scipy.ndimage.distance_transform_edt (sentinel (-1, 0, ...) when mask has no zeros).
// - workers: 0 uses active_workers(numel); >0 constrains team size.
void distance_transform_edt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    std::int64_t* indices = nullptr,
    int workers = 0);

void distance_transform_edt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    float* distances,
    std::int64_t* indices = nullptr,
    int workers = 0);

// Flat-index variant of exact ND EDT: writes flat C-order index of nearest zero site into
// flat_indices (or UINT64_MAX if no zero site exists) and Euclidean distances into distances
// (if non-null). Returns true if at least one zero site existed in mask.
bool distance_transform_edt_flat_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    std::uint64_t* flat_indices,
    int workers = 0);

// Exact ND Chamfer Distance Transform (Cityblock L1 / Chessboard L_inf) in O(DN).
// Zero = background feature, nonzero = foreground.
// When mask contains no zero sites, distances is filled with -1 and indices with
// each pixel's own coordinates (matching scipy.ndimage.distance_transform_cdt).
void distance_transform_cdt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    CdtMetric metric,
    std::int32_t* distances,
    std::int64_t* indices = nullptr);

void distance_transform_cdt_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    CdtMetric metric,
    std::int64_t* distances,
    std::int64_t* indices = nullptr);

// Exact ND Signed Euclidean Distance Transform: edt(mask) - edt(!mask).
// Positive inside (nonzero mask), negative outside (zero mask).
void signed_distance_transform_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    double* distances,
    int workers = 0);

void signed_distance_transform_into(
    const std::uint8_t* mask,
    std::span<const std::size_t> shape,
    std::span<const double> sampling,
    float* distances,
    int workers = 0);

} // namespace slimcv
