#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace slimcv {

enum class AffineRegionMethod {
    harris_affine,
    hessian_affine,
};

struct AffineRegionResult {
    // Flattened (M, 2) row-major [row, col] keypoints.
    std::vector<double> keypoints;
    // Flattened (M, 2, 2) row-major SPD second-moment affine shape matrices.
    std::vector<double> shapes;
    // Length-M response scores sorted descending.
    std::vector<double> responses;
    std::size_t count = 0;
};

// Detects affine-covariant regions on a contiguous 2D float64 image using
// multi-scale Harris/Hessian keypoint initialization and Baumberg iterative
// affine shape normalization (structure_tensor + linalg + remap).
AffineRegionResult detect_affine_regions(
    const double* image,
    std::size_t rows,
    std::size_t cols,
    AffineRegionMethod method = AffineRegionMethod::harris_affine,
    double threshold = 1e-4,
    int max_iters = 16,
    double sigma_init = 1.6,
    std::size_t max_regions = 500);

} // namespace slimcv
