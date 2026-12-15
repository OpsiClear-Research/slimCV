#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace slimcv::optimize {

enum class RobustLoss {
    trivial,
    huber,
    soft_l1,
    cauchy,
    tukey,
};

// Returns IRLS weight rho'(r^2 / scale^2) for a squared residual r_sq >= 0.
double robust_weight(double r_sq, RobustLoss loss, double scale) noexcept;

// Returns scaled loss value rho(r^2 / scale^2) so total cost is
// 0.5 * scale^2 * sum_i robust_rho(r_i^2, loss, scale).
double robust_rho(double r_sq, RobustLoss loss, double scale) noexcept;

// Parses loss name ('linear'/'trivial', 'huber', 'soft_l1', 'cauchy', 'tukey').
RobustLoss parse_robust_loss(const std::string& name);

struct LmOptions {
    std::size_t max_iters = 100;
    double ftol = 1e-10;
    double xtol = 1e-10;
    double gtol = 1e-10;
    double init_lambda = 1e-3;
    RobustLoss loss = RobustLoss::trivial;
    double loss_scale = 1.0;
    double fd_step = 1e-7;
};

struct LbfgsOptions {
    std::size_t max_iters = 200;
    std::size_t m = 10;
    double ftol = 1e-12;
    double gtol = 1e-8;
    double c1 = 1e-4;
    double c2 = 0.9;
    double fd_step = 1e-7;
};

struct OptResult {
    std::vector<double> x;
    double cost = 0.0;
    double grad_norm = 0.0;
    std::size_t iterations = 0;
    std::size_t nfev = 0;
    bool converged = false;
};

// Callback computing residuals[m] and (when jacobian != nullptr) row-major jacobian[m * n].
using ResidualJacFn = std::function<void(const double* x, double* residuals, double* jacobian)>;

// Callback computing scalar objective f(x) and (when grad != nullptr) gradient grad[n].
using ObjectiveGradFn = std::function<double(const double* x, double* grad)>;

// Levenberg-Marquardt nonlinear least-squares solver with optional box bounds [lb, ub],
// IRLS robust loss reweighting, Nielsen adaptive damping, and parallel central FD fallback.
OptResult levenberg_marquardt(
    std::size_t m,
    std::size_t n,
    const double* x0,
    const ResidualJacFn& fn,
    const double* lb = nullptr,
    const double* ub = nullptr,
    const LmOptions& opts = {},
    bool analytic_jacobian = true);

// L-BFGS / L-BFGS-B quasi-Newton minimizer with two-loop recursion, Strong Wolfe
// backtracking line search, and optional [lb, ub] active-set / projected gradient bounds.
OptResult lbfgs_minimize(
    std::size_t n,
    const double* x0,
    const ObjectiveGradFn& fn,
    const double* lb = nullptr,
    const double* ub = nullptr,
    const LbfgsOptions& opts = {},
    bool analytic_grad = true);

struct BaObservation {
    int cam_idx = 0;
    int pt_idx = 0;
    double obs_x = 0.0;
    double obs_y = 0.0;
    double weight = 1.0;
};

struct BaIntrinsics {
    double fx = 1.0;
    double fy = 1.0;
    double cx = 0.0;
    double cy = 0.0;
};

struct BaOptions {
    std::size_t max_iters = 50;
    double ftol = 1e-10;
    double xtol = 1e-10;
    double gtol = 1e-10;
    double init_lambda = 1e-3;
    int fixed_cams = 1;
    RobustLoss loss = RobustLoss::huber;
    double loss_scale = 1.0;
};

struct BaResult {
    std::vector<double> cam_poses;   // n_cams * 6: [rx, ry, rz, tx, ty, tz]
    std::vector<double> points_3d;   // n_points * 3: [X, Y, Z]
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    double cost = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

// Block-sparse Schur-complement Bundle Adjustment solver.
// init_cam_poses: n_cams * 6 [rx, ry, rz, tx, ty, tz]
// init_points_3d: n_points * 3 [X, Y, Z]
// intrinsics: pointer to 1 BaIntrinsics (per_camera_intrinsics == false) or n_cams BaIntrinsics.
BaResult schur_ba_solve(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_cam_poses,
    const double* init_points_3d,
    const BaObservation* observations,
    std::size_t n_obs,
    const BaIntrinsics* intrinsics,
    bool per_camera_intrinsics = false,
    const BaOptions& opts = {});

BaResult schur_ba_solve(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_cam_poses,
    const double* init_points_3d,
    const BaObservation* observations,
    std::size_t n_obs,
    const BaIntrinsics& intrinsics,
    const BaOptions& opts = {});

} // namespace slimcv::optimize
