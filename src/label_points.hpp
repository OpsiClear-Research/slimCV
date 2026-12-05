#pragma once
#include "slimcv/label_points.hpp"

namespace slimcv::simd {
void label_points_zero(std::uint64_t* output, std::size_t count);
}
