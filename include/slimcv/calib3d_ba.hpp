#pragma once

#include "slimcv/calib3d.hpp"
#include "slimcv/optimize.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace slimcv::calib3d {

struct BundleAdjustOptions {
    DistortionModel model = DistortionModel::pinhole;
    int fixed_cams = 1;
    bool optimize_intrinsics = false;
    bool optimize_distortion = false;
    slimcv::optimize::RobustLoss loss = slimcv::optimize::RobustLoss::huber;
    double f_scale = 1.0;
    std::size_t max_iters = 50;
    double ftol = 1e-10;
    double xtol = 1e-10;
    double gtol = 1e-10;
    double init_lambda = 1e-3;
};

struct BundleAdjustResult {
    std::vector<double> rvecs;       // n_cams * 3
    std::vector<double> tvecs;       // n_cams * 3
    std::array<double, 9> K{};       // 3x3 row-major [[fx, skew, cx], [0, fy, cy], [0, 0, 1]]
    std::vector<double> dist_coeffs; // length n_dist
    std::vector<double> points_3d;   // n_points * 3
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

// Sparse Bundle Adjustment with SE(3) camera extrinsics, 3D points, and optional
// shared intrinsics [fx, fy, cx, cy] + distortion via Schur-complement Levenberg-Marquardt.
BundleAdjustResult bundle_adjust(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_rvecs,
    const double* init_tvecs,
    const double init_K[9],
    std::span<const double> init_dist_coeffs,
    const double* init_points_3d,
    std::size_t n_obs,
    const int* obs_cam_idx,
    const int* obs_pt_idx,
    const double* obs_uv,
    const BundleAdjustOptions& opts = {});

}  // namespace slimcv::calib3d
