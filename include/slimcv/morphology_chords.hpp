#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/morphology.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

struct HorizontalChord {
    std::ptrdiff_t x_start = 0; // Offset along last axis relative to center
    std::size_t length = 1;     // Run length (>= 1)
    std::size_t slice_idx = 0;  // Index into ChordPlan::slice_offsets
};

struct ChordPlan {
    std::size_t ndim = 0;
    std::ptrdiff_t min_x = 0;
    std::ptrdiff_t max_x = 0;
    std::size_t max_length = 0;
    // Row-major offsets for axes [0 .. ndim - 2], length == num_slices * (ndim - 1)
    std::vector<std::ptrdiff_t> slice_offsets;
    std::vector<HorizontalChord> chords;
};

// Decomposes an arbitrary ND binary structuring element (nonzero == true) into
// maximal horizontal RLE chords along the last axis (Urbach-Wilkinson).
// binary_origin=false uses (shape[d]-1)/2 (skimage.morphology.erosion/dilation);
// binary_origin=true uses shape[d]/2 (scipy.ndimage.binary_hit_or_miss).
ChordPlan decompose_footprint_chords(
    const std::uint8_t* footprint,
    const std::vector<std::size_t>& fp_shape,
    bool binary_origin = false);

// Exact-parity flat binary/grayscale erosion or dilation using Urbach-Wilkinson
// chord decomposition (no structuring element size limit).
void chord_morphology_into(
    const void* input,
    void* output,
    PixelType dtype,
    const std::vector<std::size_t>& shape,
    const std::uint8_t* footprint,
    const std::vector<std::size_t>& fp_shape,
    bool erode,
    MorphologyMode mode = MorphologyMode::reflect,
    double cval = 0.0);

// Binary hit-or-miss transform (output is 0/1 uint8 suitable for NumPy bool).
// If s2 == nullptr, uses logical complement of s1 within s1_shape.
void hit_or_miss_into(
    const std::uint8_t* input,
    std::uint8_t* output,
    const std::vector<std::size_t>& shape,
    const std::uint8_t* s1,
    const std::vector<std::size_t>& s1_shape,
    const std::uint8_t* s2 = nullptr,
    const std::vector<std::size_t>& s2_shape = {});

// General non-flat grayscale morphology.
// Entries of structuring_element equal to -inf or NaN are treated as don't-care.
// Erosion:  min_{z in D_b} (f(x + z) - b(z))
// Dilation: max_{z in D_b} (f(x - z) + b(z))
void nonflat_morphology_into(
    const void* input,
    void* output,
    PixelType dtype,
    const std::vector<std::size_t>& shape,
    const double* structuring_element,
    const std::vector<std::size_t>& se_shape,
    bool erode,
    MorphologyMode mode = MorphologyMode::reflect,
    double cval = 0.0);

} // namespace slimcv
