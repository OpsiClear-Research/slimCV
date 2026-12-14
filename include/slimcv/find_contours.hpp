#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

struct ContourPoint {
    double row;
    double column;
};

using Contour = std::vector<ContourPoint>;
using Contours = std::vector<Contour>;

struct ContourOptions {
    double level;
    bool default_level;
    bool connect_high;
};

// Contiguous native-endian input and optional byte mask with equal extents.
// Both axes are at least 2 and input storage must be addressable.
// Floating samples and explicit levels are finite in [-2^40,2^40] under
// round-to-nearest. The default range midpoint is supported for double only.
// The result preserves row-major cell order and first-created contour order,
// with the lower-valued side on the left. False leaves output unchanged.
bool find_contours_shape_supported(std::size_t rows, std::size_t columns);
bool find_contours(const double* image, const std::uint8_t* mask, std::size_t rows,
                   std::size_t columns, ContourOptions, Contours& output);
bool find_contours(const float* image, const std::uint8_t* mask, std::size_t rows,
                   std::size_t columns, ContourOptions, Contours& output);
bool find_contours(const std::uint8_t* image, const std::uint8_t* mask, std::size_t rows,
                   std::size_t columns, ContourOptions, Contours& output);

namespace detail {
// Python has already computed the level in the original dtype. These
// overloads also accept nonfinite samples (cells containing NaNs are skipped).
Contours trace_contours(const double*, const std::uint8_t*, std::size_t rows, std::size_t columns,
                       double level, bool connect_high);
Contours trace_contours(const float*, const std::uint8_t*, std::size_t rows, std::size_t columns,
                       double level, bool connect_high);
Contours trace_contours(const std::uint8_t*, const std::uint8_t*, std::size_t rows, std::size_t columns,
                       double level, bool connect_high);
}  // namespace detail

}  // namespace slimcv
