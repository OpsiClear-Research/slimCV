#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace slimcv {

enum class MattesTransformType {
    translation = 0,
    rigid = 1,
    affine = 2,
};

enum class NonrigidMetric {
    ssd = 0,
    ncc = 1,
    mi = 2,
};

struct MattesMiOptions {
    MattesTransformType transform = MattesTransformType::rigid;
    int num_bins = 32;
    int levels = 3;
    int max_iters = 100;
    double tol = 1e-6;
};

struct MattesMiResult {
    std::array<double, 9> matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double mi = 0.0;
    std::vector<double> warped; // fixed_h * fixed_w row-major float64
    bool converged = false;
};

struct BsplineFfdOptions {
    int grid_spacing = 16;
    NonrigidMetric metric = NonrigidMetric::ssd;
    double reg_weight = 0.01;
    int levels = 3;
    int max_iters = 60;
};

struct NonrigidFieldResult {
    std::vector<double> warped; // height * width row-major float64
    std::vector<double> disp_y; // height * width row-major float64
    std::vector<double> disp_x; // height * width row-major float64
};

struct DemonsOptions {
    bool diffeomorphic = true;
    double sigma_fluid = 1.0;
    double sigma_diff = 2.0;
    int levels = 3;
    int max_iters = 40;
    double max_step = 2.0;
};

struct SynOptions {
    double sigma_grad = 3.0;
    double sigma_total = 0.5;
    int levels = 3;
    int max_iters = 30;
    double step_size = 0.25;
    NonrigidMetric metric = NonrigidMetric::ncc;
};

struct SynResult {
    std::vector<double> warped_moving; // height * width row-major float64
    std::vector<double> warped_fixed;  // height * width row-major float64
    std::vector<double> forward_flow;  // 2 * height * width: [disp_y..., disp_x...]
    std::vector<double> inverse_flow;  // 2 * height * width: [disp_y..., disp_x...]
};

// Parse string helpers (case-insensitive ASCII). Throw std::invalid_argument on unknown value.
MattesTransformType parse_mattes_transform(const std::string& name);
NonrigidMetric parse_nonrigid_metric(const std::string& name);

// Multiresolution Mattes Mutual Information registration (cubic B-spline Parzen window + L-BFGS).
// fixed:  (fixed_h, fixed_w) grayscale row-major finite float64
// moving: (moving_h, moving_w) grayscale row-major finite float64
bool register_mattes_mi(
    const double* fixed,
    std::size_t fixed_h,
    std::size_t fixed_w,
    const double* moving,
    std::size_t moving_h,
    std::size_t moving_w,
    const MattesMiOptions& opts,
    MattesMiResult& result);

// Rueckert multiresolution cubic B-spline Free-Form Deformation (FFD) + L-BFGS + bending energy.
bool register_bspline_ffd(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const BsplineFfdOptions& opts,
    NonrigidFieldResult& result);

// Thirion / Vercauteren Diffeomorphic Demons registration with symmetric gradient force
// and scaling-and-squaring exponential field composition.
bool register_demons(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const DemonsOptions& opts,
    NonrigidFieldResult& result);

// Avants Symmetric Normalization (SyN): bidirectional diffeomorphic velocity integration
// to midpoint using local cross-correlation (or SSD) similarity.
bool register_syn(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const SynOptions& opts,
    SynResult& result);

} // namespace slimcv
