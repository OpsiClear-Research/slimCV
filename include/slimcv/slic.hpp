#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace slimcv {

struct SlicOptions {
    std::size_t n_segments = 100;
    double compactness = 10.;
    std::size_t max_num_iter = 10;
    // One entry per spatial axis, in input order. Unused trailing entries are ignored.
    std::array<double, 4> spacing{1., 1., 1., 1.};
    bool enforce_connectivity = true;
    double min_size_factor = 0.5;
    double max_size_factor = 3.;
    bool slic_zero = false;
    std::ptrdiff_t start_label = 1;
};

// Contiguous row-major input with 1..4 spatial axes and `channels` interleaved
// values per site (one for scalar data). spatial_shape excludes channels and
// is also the output shape. Buffers are disjoint, aligned, and sized in elements.
// Extents and channels must be in [1, 2^20], with at most 2^26 input elements.
// Invalid storage throws std::invalid_argument; unsupported numerical data
// returns false. Raw input can be uint8, float or double.
template<class T>
bool slic_into(const T* image, std::size_t image_size,
               std::span<const std::size_t> spatial_shape, std::size_t channels,
               const SlicOptions& options, std::ptrdiff_t* output, std::size_t output_size);

// Prepared float/double features are normalized, optionally color-converted
// and smoothed, and scaled by inverse compactness. Set planar for C-first data.
template<class T>
bool slic_prepared_into(const T* features, std::size_t image_size,
                        std::span<const std::size_t> spatial_shape, std::size_t channels,
                        const SlicOptions& options, std::ptrdiff_t* output,
                        std::size_t output_size, bool planar = false);

// Interleaved, contiguous (Z,Y,X,C) input and contiguous (Z,Y,X) labels.
// For 2D, use a depth of one. Here spacing always starts with Z, then Y, X.
template<class T>
bool slic_into(const T* image, std::size_t image_size,
               const std::array<std::size_t, 4>& shape, const SlicOptions& options,
               std::ptrdiff_t* output, std::size_t output_size);

// Same algorithm for caller-prepared color features, already normalized,
// optionally color-converted/smoothed, and scaled by inverse compactness.
template<class T>
bool slic_prepared_into(const T* features, std::size_t image_size,
                        const std::array<std::size_t, 4>& shape, const SlicOptions& options,
                        std::ptrdiff_t* output, std::size_t output_size);

extern template bool slic_into(const std::uint8_t*, std::size_t,
    const std::array<std::size_t, 4>&, const SlicOptions&, std::ptrdiff_t*, std::size_t);
extern template bool slic_into(const float*, std::size_t,
    const std::array<std::size_t, 4>&, const SlicOptions&, std::ptrdiff_t*, std::size_t);
extern template bool slic_into(const double*, std::size_t,
    const std::array<std::size_t, 4>&, const SlicOptions&, std::ptrdiff_t*, std::size_t);
extern template bool slic_prepared_into(const float*, std::size_t,
    const std::array<std::size_t, 4>&, const SlicOptions&, std::ptrdiff_t*, std::size_t);
extern template bool slic_prepared_into(const double*, std::size_t,
    const std::array<std::size_t, 4>&, const SlicOptions&, std::ptrdiff_t*, std::size_t);

}
