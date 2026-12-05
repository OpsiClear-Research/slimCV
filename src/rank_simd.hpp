#pragma once
#include "slimcv/rank.hpp"

namespace slimcv::simd {
// window points to the top-left sample of the first interior output.
// Returns the number of outputs written in complete 32-pixel blocks.
std::size_t rank_3x3_u8(const std::uint8_t* window,std::ptrdiff_t stride,
                       unsigned char* output,std::size_t count,
                       RankOperation operation,PixelType type,std::size_t itemsize);
}
