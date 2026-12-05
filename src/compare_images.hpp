#pragma once
#include "slimcv/compare_images.hpp"

namespace slimcv::detail {
// Aligned same-type rows and a fresh C-order destination. The second pointer
// addresses logical row zero for either sign of the full row pitch.
bool compare_images_diff_rows_into(const void* first, const void* second, void* output,
    PixelType type, std::size_t rows, std::size_t columns, std::ptrdiff_t second_pitch, int workers);
}

namespace slimcv::simd {
bool compare_finite(const void*,std::size_t,PixelType);
std::size_t compare_span(const void*,const void*,void*,std::size_t,
    PixelType,PixelType,PixelType,detail::CompareMethod,bool& all_finite);
}
