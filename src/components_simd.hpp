#pragma once
#include <cstddef>
#include <cstdint>

namespace slimcv::simd {
// Bit x marks foreground at column x. Unused high bits are zero.
void components_pack_bool_row(const std::uint8_t* row, std::uint64_t* words,
                              std::size_t width, bool invert);
}
