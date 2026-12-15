#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv {

enum class NarrowBandMethod {
    chan_vese,
    gac,
};

struct NarrowBandLevelSetOptions {
    NarrowBandMethod method = NarrowBandMethod::chan_vese;
    std::size_t max_iters = 200;
    double mu = 0.2;
    double lambda1 = 1.0;
    double lambda2 = 1.0;
    double dt = 0.5;
    std::size_t reinit_interval = 10;
    double tol = 1e-3;
};

struct NarrowBandLevelSetResult {
    std::vector<std::uint8_t> mask; // 1 where phi >= 0, 0 otherwise
    std::vector<double> phi;        // signed distance level set
    std::size_t iterations = 0;
};

/// Narrow-band 2D/3D active-contour level-set segmentation using Whitaker's
/// 5-layer sparse-field active lists and Eikonal / EDT narrow-band reinitialization.
/// Supports 'chan_vese' and 'gac' (Geodesic Active Contours) with no pixel-count cap.
NarrowBandLevelSetResult level_set_narrow_band(
    const double* image,
    std::span<const std::size_t> shape,
    const double* init_phi = nullptr,
    const NarrowBandLevelSetOptions& options = {});

} // namespace slimcv
