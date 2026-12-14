#pragma once

#include "slimcv/skeletonize.hpp"
#include <array>
#include <limits>
#include <span>
#include <stdexcept>

namespace slimcv::detail {

inline std::size_t padded_plane_size(std::size_t rows, std::size_t columns) {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (columns > limit - 2 || rows > limit - 2 || rows + 2 > limit / (columns + 2))
        throw std::length_error("padded image extent overflows");
    return (rows + 2) * (columns + 2);
}

bool thin_frontier_padded(const std::uint8_t* image, std::size_t rows, std::size_t columns,
                          SkeletonizeInput kind, const std::array<std::uint8_t, 256>& classes,
                          std::size_t max_iterations, std::vector<std::uint8_t>& padded);
bool guo_hall_into(const std::uint8_t* image, std::size_t rows, std::size_t columns,
                   bool canonical_boolean, std::size_t max_iterations, std::uint8_t* output);

void skeletonize_lee_padded(const std::uint8_t* input, std::size_t planes, std::size_t rows,
                            std::size_t columns, std::span<std::uint8_t> work);

bool medial_axis_ordered_into(const std::uint8_t* foreground, const double* distances,
                              std::size_t distance_count, const std::int64_t* priorities,
                              std::size_t priority_count, std::size_t rows, std::size_t columns,
                              std::uint8_t* output, bool require_canonical);

// Produce the validated skeleton with its zero border, keeping the destination
// allocation for the caller. False leaves the padded state unchanged.
bool skeletonize_zhang_padded(
    const std::uint8_t* image, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::vector<std::uint8_t>& padded);

// Copy the interior of a successfully computed padded state to a destination
// with storage for rows * columns bytes.
void copy_planar_interior(
    const std::vector<std::uint8_t>& padded, std::size_t rows, std::size_t columns,
    std::uint8_t* destination);

}  // namespace slimcv::detail
