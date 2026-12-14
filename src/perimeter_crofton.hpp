#pragma once
#include "slimcv/convert.hpp"
#include <cstddef>
#include <cstdint>

namespace slimcv::detail {
// Read-only, aligned native C storage. Empty images allow null data.
struct CroftonInput {
    const void* data;
    PixelType type;
    std::size_t height, width;
};
// Caller owns 16 intp counters, disjoint from input. Counts include the entire
// one-pixel zero-padded convolution output, including its zero-pattern bin.
void crofton_counts(const CroftonInput&, std::ptrdiff_t histogram[16], int workers);
// Counts must finish before Python evaluates directions. The second stage
// consumes the exact source coefficient list and preserves caller FEnv.
double crofton_perimeter(const std::ptrdiff_t histogram[16], const double coefficients[16], int workers);

// Ordered-positive classification shared by Euler and Crofton's rolling rows.
// The output consists of binary bytes, including for noncanonical bool input.
struct PositiveRows {
    std::size_t bytes;
    void (*fill)(const void* source, std::uint8_t* output, std::size_t count, bool vectorized);
};
PositiveRows positive_rows(PixelType, bool swapped = false);
PositiveRows positive_half_rows(bool swapped = false);
// Walking Fortran storage as reversed C axes exchanges corner bits 1/2
// in 2D, or 2/4 and 3/5 in 3D. This permutation is its own inverse.
constexpr unsigned reversed_stencil_axes(unsigned code, bool volume) {
    return volume ? (code & 0xc3u) | ((code & 0x0cu) << 2) | ((code & 0x30u) >> 2)
                  : (code & 0x09u) | ((code & 0x02u) << 1) | ((code & 0x04u) >> 1);
}
void crofton_counts(const void* image, PositiveRows pixels, std::size_t height, std::size_t width,
                    std::ptrdiff_t histogram[16], int workers);
}

namespace slimcv::simd {
std::size_t crofton_threshold(const void*, PixelType, std::uint8_t*, std::size_t count);
std::size_t crofton_row(const std::uint8_t* current, const std::uint8_t* previous,
                       std::size_t width, std::ptrdiff_t histogram[16]);
}
