#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

struct PatchMatchInpaintOptions {
    std::size_t patch_size = 7;
    std::size_t num_iters = 5;
    std::size_t pyramid_levels = 3;
    std::uint64_t seed = 42;
};

/// Multi-scale Barnes PatchMatch NNF + Expectation-Maximization patch voting
/// inpainting for 2D grayscale (channels = 1) or H x W x C color images.
/// mask is (height * width) where nonzero indicates pixels to inpaint.
std::vector<double> inpaint_patchmatch(
    const double* image,
    const std::uint8_t* mask,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const PatchMatchInpaintOptions& options = {});

} // namespace slimcv
