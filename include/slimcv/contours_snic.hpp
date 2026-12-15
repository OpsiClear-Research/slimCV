#pragma once

#include "slimcv/slic.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv {

enum class ContourMode : int {
    external = 0,
    list = 1,
    ccomp = 2,
    tree = 3,
};

enum class ContourMethod : int {
    none = 0,
    simple = 1,
};

struct ContourHierarchyResult {
    // Each contour stores interleaved [row0, col0, row1, col1, ...], length 2 * N.
    std::vector<std::vector<std::int32_t>> contours;
    // K * 4 flattened [next, prev, first_child, parent] (-1 when absent).
    std::vector<std::int32_t> hierarchy;
};

// O(N) Suzuki-Abe (1985) topological border-following algorithm on a 2D binary image.
// Any nonzero pixel is foreground; zero is background.
ContourHierarchyResult find_contours_hierarchy(
    const std::uint8_t* binary_image,
    std::size_t rows,
    std::size_t cols,
    ContourMode mode = ContourMode::tree,
    ContourMethod method = ContourMethod::simple);

struct SnicOptions {
    std::size_t n_segments = 100;
    double compactness = 10.0;
    // Spatial spacing per active axis in spatial_shape order.
    std::array<double, 3> spacing{1.0, 1.0, 1.0};
    std::ptrdiff_t start_label = 1;
    // Convert 3-channel normalized RGB to CIELAB before clustering (snic_into only).
    bool convert2lab = false;
};

// Simple Non-Iterative Clustering (Achanta & Susstrunk 2017) single-pass
// priority-queue superpixels with optional binary mask.
// spatial_shape has 2 or 3 extents; channels >= 1 interleaved per pixel.
// Masked-out pixels (mask[p] == 0) receive start_label - 1.
template<class T>
bool snic_into(const T* image, std::size_t image_size,
               std::span<const std::size_t> spatial_shape, std::size_t channels,
               const SnicOptions& options, const std::uint8_t* mask,
               std::ptrdiff_t* output, std::size_t output_size);

// Same SNIC algorithm on caller-prepared float/double features (already rescaled
// and optionally Lab-converted, NOT divided by compactness).
// If planar is true, features are stored in (C, ...spatial...) order.
template<class T>
bool snic_prepared_into(const T* features, std::size_t image_size,
                        std::span<const std::size_t> spatial_shape, std::size_t channels,
                        const SnicOptions& options, const std::uint8_t* mask,
                        std::ptrdiff_t* output, std::size_t output_size,
                        bool planar = false);

extern template bool snic_into(const std::uint8_t*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool snic_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool snic_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool snic_prepared_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);
extern template bool snic_prepared_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);

// Native maskSLIC entry points (implemented in src/slic.cpp).
// mask has length product(spatial_shape); 0 = masked out (output = start_label - 1),
// nonzero = active. Passing mask == nullptr dispatches to unmasked SLIC.
template<class T>
bool slic_masked_into(const T* image, std::size_t image_size,
                      std::span<const std::size_t> spatial_shape, std::size_t channels,
                      const SlicOptions& options, const std::uint8_t* mask,
                      std::ptrdiff_t* output, std::size_t output_size);

template<class T>
bool slic_prepared_masked_into(const T* features, std::size_t image_size,
                               std::span<const std::size_t> spatial_shape, std::size_t channels,
                               const SlicOptions& options, const std::uint8_t* mask,
                               std::ptrdiff_t* output, std::size_t output_size,
                               bool planar = false);

extern template bool slic_masked_into(const std::uint8_t*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SlicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool slic_masked_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SlicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool slic_masked_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SlicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
extern template bool slic_prepared_masked_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SlicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);
extern template bool slic_prepared_masked_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SlicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);

}  // namespace slimcv
