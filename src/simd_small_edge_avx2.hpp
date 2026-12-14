#pragma once
#include <cstddef>
#include <cstdint>

namespace slimcv::detail {
void sobel_2d_into(const float* image, float* output, std::size_t h, std::size_t w);
void sobel_2d_into(const double* image, double* output, std::size_t h, std::size_t w);
void sobel_2d_into(const std::uint8_t* image, double* output, std::size_t h, std::size_t w);
} // namespace slimcv::detail

#ifdef SLIMCV_AVX2
namespace slimcv { enum class EdgeFilter; }
namespace slimcv::detail {
// Validated, disjoint reflect-border plane. A refusal leaves result untouched.
bool dense_gradient_2d(const float* src, float* result, std::size_t h, std::size_t w, EdgeFilter filter);
} // namespace slimcv::detail

namespace slimcv::simd {
void sobel_2d_avx2(const float* image, float* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y);
void sobel_2d_avx2(const double* image, double* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y);
void sobel_2d_avx2(const std::uint8_t* image, double* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y);
} // namespace slimcv::simd
#endif
