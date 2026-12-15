#pragma once

#include "slimcv/convert.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace slimcv {

// Computes the 45-degree rotated (tilted) summed-area table of a 2D image (rows, cols)
// into output of shape (rows + 1, cols + 2) float64.
//
// Convention (exact solid 45-degree cone sum with 1-row top and 1-col left/right padding):
//   tilted[0, c] = 0.0
//   For 1 <= r <= rows, 0 <= c <= cols + 1 (let c_img = c - 1):
//     tilted[r, c] = sum_{0 <= rp < r} sum_{max(0, c_img - (r - 1 - rp)) <= cp <= min(cols - 1, c_img + (r - 1 - rp))} image[rp, cp]
//
// Any 45-degree rotated rectangle with top corner (r0, c0), down-right step w >= 1,
// and down-left step h >= 1 (covering pixels (rp, cp) with 0 <= (rp - r0) + (cp - c0) < 2*w
// and 0 <= (rp - r0) - (cp - c0) < 2*h) can be queried in O(1):
//   sum = tilted[r0 + w + h, c0 + 1 + w - h] - tilted[r0 + w, c0 + 1 + w]
//       - tilted[r0 + h, c0 + 1 - h]         + tilted[r0, c0 + 1]
void tilted_integral_image_into(
    const void* input,
    double* output,
    PixelType dtype,
    std::size_t rows,
    std::size_t cols);

struct HistogramNDResult {
    std::vector<std::size_t> bins;
    std::vector<std::vector<double>> edges;
    std::vector<double> hist;
};

HistogramNDResult histogram_nd_typed(
    const void* input,
    PixelType dtype,
    std::size_t num_samples,
    std::size_t dims,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges = nullptr,
    const std::uint8_t* mask = nullptr,
    bool density = false);

void backproject_histogram_typed(
    const void* image,
    PixelType image_dtype,
    std::size_t num_pixels,
    std::size_t dims,
    const double* hist,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges,
    double scale,
    double* output);

} // namespace slimcv
