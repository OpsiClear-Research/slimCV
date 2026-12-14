#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace slimcv {

inline constexpr std::size_t convex_hull_image_max_extent = 512;

// Both buffers have height * width accessible bytes in C order.
// Input bytes must be 0 or 1. Empty and degenerate hulls return false
// without writing output; callers provide their own compatibility behavior.
bool convex_hull_image_into(const std::uint8_t* image, std::size_t height, std::size_t width,
                            bool offset_coordinates, bool include_borders, std::uint8_t* output);

namespace detail {
struct HullRow {
    std::size_t row, first, last, next;
};
inline constexpr std::size_t hull_end = static_cast<std::size_t>(-1);
void check_hull_extent(std::size_t height, std::size_t width);
bool rasterize_hull_rows(std::span<const HullRow> rows, std::span<const std::size_t> heads,
                         std::size_t height, std::size_t width, bool offset, bool borders,
                         bool overlay, std::uint8_t* output);
bool hull_image_into(const std::uint8_t* image, std::size_t height, std::size_t width, bool offset,
                     bool borders, bool require_canonical, std::uint8_t* output);
bool hull_object_into(const std::uint8_t* image, std::size_t height, std::size_t width, int connectivity,
                      bool require_canonical, bool bounded_work, std::uint8_t* output);
} // namespace detail

} // namespace slimcv
