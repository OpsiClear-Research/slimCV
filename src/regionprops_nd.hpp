#pragma once

#include "slimcv/components.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::detail {

// Private geometry for the general path; the SDK state and its strided-mask
// ABI retain their three-axis layout. The caller validates label storage.
struct RegionPropsBoundsND {
    std::uint64_t label = 0;
    std::array<std::size_t, 4> start{}, stop{};
    std::size_t initial_population = 0;
};

std::vector<RegionPropsBoundsND> regionprops_bounds_nd(const ComponentsView& labels);

// The WASM frontend retains immutable native-endian label storage. Supply
// either a C-order bounding-box mask or initial_population x rank coordinates.
void regionprops_extract_nd(const ComponentsView& labels, const RegionPropsBoundsND& region,
                            std::uint8_t* mask, std::int32_t* coords);

// Euler characteristic of the union of closed cells (full connectivity).
std::int64_t regionprops_euler_nd(const std::uint8_t* mask, std::span<const std::size_t> shape);

} // namespace slimcv::detail
