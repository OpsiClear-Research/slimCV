#pragma once
#include <cstddef>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
// Two consecutive centers share a window of 2*radius+2 non-null rows.
// left and right run inwards from its endpoints, including the centers.
std::size_t gaussian_rows_pair(const void* const* left, const void* const* right,
                               void* first, void* second, std::size_t count,
                               std::size_t radius, const double* weights, bool single);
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
