#pragma once

#include "convert.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

enum class AkazeDiffusivity {
    pm_g1,
    pm_g2,
    weickert,
    charbonnier,
};

struct AkazeOptions {
    double threshold = 0.001;
    int n_octaves = 4;
    int n_sublevels = 4;
    AkazeDiffusivity diffusivity = AkazeDiffusivity::pm_g2;
    int descriptor_size = 0;      // 0 = full M-LDB (162 * descriptor_channels bits)
    int descriptor_channels = 3;  // 1, 2, or 3
};

struct AkazeResult {
    // Row-major (row, col) coordinates in input image pixels, length 2 * count.
    std::vector<double> keypoints;
    std::vector<double> scales;
    std::vector<double> angles;
    std::vector<double> responses;
    // Row-major uint8 bit-packed M-LDB descriptors of shape (count, descriptor_bytes).
    std::vector<std::uint8_t> descriptors;
    std::size_t count = 0;
    std::size_t descriptor_bytes = 0;
};

// Detect multiscale Determinant-of-Hessian keypoints in an O(sqrt(T)) Fast
// Explicit Diffusion (FED) nonlinear scale space and compute rotation-invariant
// bit-packed M-LDB descriptors.
// Input image must be 2D row-major contiguous of shape (rows, cols).
AkazeResult akaze_detect_and_compute(
    const void* image, std::size_t rows, std::size_t cols, PixelType type,
    const AkazeOptions& options = {});

}  // namespace slimcv
