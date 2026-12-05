#pragma once
#include <cstddef>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::size_t gaussian_nearest_edge_left(const void* row, void* output, std::size_t start_x,
                                       std::size_t count, std::size_t radius,
                                       const double* weights, double center_weight,
                                       bool input_single, bool output_single);
std::size_t gaussian_nearest_edge_right(const void* row, void* output, std::size_t length,
                                        std::size_t start_x, std::size_t count, std::size_t radius,
                                        const double* weights, double center_weight,
                                        bool input_single, bool output_single);
} // namespace slimcv::simd
#endif
