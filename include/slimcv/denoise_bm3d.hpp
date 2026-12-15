#pragma once

#include <cstddef>

namespace slimcv {

enum class Bm3dStage {
    all = 0,
    hard = 1,
};

struct Bm3dOptions {
    Bm3dStage stage = Bm3dStage::all;
    std::size_t patch_size = 8;
    std::size_t search_window = 25;
    std::size_t max_matches = 16;
    std::size_t step = 3;
};

// Block-Matching and 3D Filtering (BM3D) denoising (Dabov et al., IEEE TIP 2007).
// image: (height, width, channels) row-major C-order, channels >= 1.
// out:   (height, width, channels) row-major C-order, disjoint from image.
// sigma: noise standard deviation in the same intensity units as `image` (>= 0).
// Returns false on invalid arguments or non-finite inputs.
bool denoise_bm3d_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma,
    const Bm3dOptions& options = {});

bool denoise_bm3d_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma,
    const Bm3dOptions& options = {});

} // namespace slimcv
