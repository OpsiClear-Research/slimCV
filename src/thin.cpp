#include "slimcv/thin.hpp"
#include "skeletonize_internal.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace slimcv {
namespace {

constexpr auto deletion_table() {
    std::array<std::uint8_t, 256> table{};
    for (unsigned code = 0; code < 256; ++code) {
        // The shared neighborhood code starts at NW and walks clockwise;
        // Guo–Hall numbers neighbors counterclockwise starting at E.
        const auto bit = [code](unsigned k) { return ((code >> ((11 - k) % 8)) & 1u) != 0; };
        unsigned transitions = 0, clockwise = 0, counterclockwise = 0;
        for (unsigned k = 0; k < 8; k += 2) {
            transitions += !bit(k) && (bit(k + 1) || bit(k + 2));
            clockwise += bit(k + 1) || bit(k + 2);
            counterclockwise += bit(k + 1) || bit(k);
        }
        const auto pairs = std::min(clockwise, counterclockwise);
        const bool common = transitions == 1 && (pairs == 2 || pairs == 3);
        if (common) {
            table[code] = unsigned(!((bit(1) || bit(2) || !bit(7)) && bit(0)))
                | (unsigned(!((bit(5) || bit(6) || !bit(3)) && bit(4))) << 1);
        }
    }
    return table;
}

constexpr auto deletion = deletion_table();

} // namespace

bool detail::guo_hall_into(const std::uint8_t* input, std::size_t height, std::size_t width,
                           bool canonical_boolean, std::size_t max_iterations, std::uint8_t* output) {
    std::vector<std::uint8_t> padded;
    const auto kind = canonical_boolean ? SkeletonizeInput::boolean : SkeletonizeInput::uint8;
    if (!output || !thin_frontier_padded(input, height, width, kind, deletion, max_iterations, padded))
        return false;
    copy_planar_interior(padded, height, width, output);
    return true;
}

bool thin_into(const std::uint8_t* input, std::size_t height, std::size_t width,
               bool canonical_boolean, std::size_t max_iterations, std::uint8_t* output) {
    return height <= thin_max_extent && width <= thin_max_extent && max_iterations <= thin_max_iterations &&
           detail::guo_hall_into(input, height, width, canonical_boolean, max_iterations, output);
}

} // namespace slimcv
