#pragma once
#include "slimcv/morphology.hpp"
#include <cstddef>

namespace slimcv::detail {
bool morphology_default_2d_into(const void* input, void* output, PixelType type,
                                std::size_t rows, std::size_t cols,
                                bool erode, MorphologyMode mode);
} // namespace slimcv::detail

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
template<class T, bool Erode>
bool morphology_cross_2d_avx2(const T* input, T* output,
                              std::size_t rows, std::size_t cols,
                              std::size_t begin_row, std::size_t end_row);
} // namespace slimcv::simd
#endif
