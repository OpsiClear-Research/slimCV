#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

enum class GrabCutClass : std::uint8_t {
    bgd = 0,     // Definite background
    fgd = 1,     // Definite foreground
    pr_bgd = 2,  // Probable background
    pr_fgd = 3   // Probable foreground
};

enum class GrabCutMode {
    eval,
    init_with_rect,
    init_with_mask
};

struct GrabCutRect {
    std::size_t row = 0;
    std::size_t col = 0;
    std::size_t height = 0;
    std::size_t width = 0;
};

struct GrabCutResult {
    std::vector<std::uint8_t> mask;      // height * width, values in {0, 1, 2, 3}
    std::vector<double> bgd_model;       // 65 doubles (5 weights, 5x3 means, 5x3x3 covs)
    std::vector<double> fgd_model;       // 65 doubles
    std::vector<double> energy_history;  // Gibbs energy after each iteration
};

struct AlphaExpansionResult {
    std::vector<std::int64_t> labels;    // height * width, values in [0, n_labels)
    std::vector<double> energy_history;  // Potts MRF energy after each cycle
};

/// Rother et al. (2004) GrabCut segmentation using 5-component full-covariance
/// GMMs (k-means++ + Elkan k-means + Cholesky/eigh regularization) alternating
/// with 8-connected 2D grid min-cut via slimcv::maxflow::maxflow_grid_2d.
/// `image` is row-major (height, width, channels) with channels == 1 or 3.
GrabCutResult grabcut(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    GrabCutMode mode,
    const GrabCutRect* rect,
    const std::uint8_t* mask_in,
    const double* bgd_model_in,
    const double* fgd_model_in,
    int iter_count = 5);

/// Boykov-Veksler-Zabih (2001) multi-label alpha-expansion MRF solver for
/// 4-connected 2D grids with Potts pairwise penalties, built on
/// slimcv::maxflow::maxflow_graph.
/// `unary_costs`: row-major (height, width, n_labels).
/// `pair_right`: (height, width) or compact (height, width - 1) if right_compact.
/// `pair_down`: (height, width) or compact (height - 1, width) if down_compact.
AlphaExpansionResult alpha_expansion(
    std::size_t height,
    std::size_t width,
    std::size_t n_labels,
    const double* unary_costs,
    const double* pair_right,
    bool right_compact,
    const double* pair_down,
    bool down_compact,
    int max_iters = 5,
    const std::int64_t* init_labels = nullptr);

} // namespace slimcv
