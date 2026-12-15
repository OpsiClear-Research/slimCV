#pragma once

#include "slimcv/vision3d.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::vision3d {

/// Result structure for 3D point-cloud registration (RANSAC, Colored ICP, NDT).
/// Implicitly converts to slimcv::vision3d::IcpResult for interoperability.
struct RegistrationResult {
    double transformation[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    std::size_t iterations = 0;
    std::size_t correspondence_count = 0;
    bool converged = false;

    operator IcpResult() const noexcept {
        IcpResult r;
        for (int i = 0; i < 16; ++i) {
            r.transformation[i] = transformation[i];
        }
        r.fitness = fitness;
        r.inlier_rmse = inlier_rmse;
        r.iterations = iterations;
        r.converged = converged;
        return r;
    }
};

/// Compute Rusu et al. (2009) 33-D Fast Point Feature Histograms (FPFH).
/// Each valid point's 3x11 sub-histograms (alpha, phi, theta) are built via
/// Darboux frames and weighted neighbor SPFH aggregation, then L1-normalized
/// so each 11-bin sub-histogram sums to 1/3 (total row sum = 1.0 in [0, 1],
/// or 0.0 for isolated/invalid points). Returns row-major (n_points * 33).
std::vector<double> compute_fpfh(
    const double* points,
    const double* normals,
    std::size_t n_points,
    double radius = 0.05,
    std::size_t max_nn = 100);

/// Global 3D registration via FPFH feature matching (+ optional mutual reciprocity
/// filter), pairwise edge-length ratio & tuple consistency pruning, RANSAC Kabsch
/// SVD hypothesis generation, and truncated least-squares refinement.
RegistrationResult register_global_ransac(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* source_fpfh,
    const double* target_fpfh,
    std::size_t feature_dim = 33,
    double distance_threshold = 0.05,
    std::size_t ransac_n = 3,
    std::size_t max_iterations = 4000,
    bool mutual_filter = true,
    std::uint64_t seed = 0);

/// Park, Zhou, Koltun (ICCV 2017) Colored Point Cloud Registration minimizing
///   lambda * (n_q . (T p - q))^2 + (1 - lambda) * (I_p - C_q - d_q . (T p - q))^2
/// on tangent-plane color gradient d_q via linearized SE(3) Gauss-Newton.
/// Colors have shape (n_points, color_dim) with color_dim >= 1 (typically RGB in [0, 1]).
/// Normals are optional; if target_normals is nullptr, they are estimated automatically.
RegistrationResult colored_icp(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* source_colors, std::size_t source_color_dim,
    const double* target_colors, std::size_t target_color_dim,
    double max_correspondence_distance = 0.05,
    const double* init_transform = nullptr,
    double lambda_geometric = 0.968,
    std::size_t max_iterations = 50,
    double relative_fitness = 1e-6,
    double relative_rmse = 1e-6,
    const double* source_normals = nullptr,
    const double* target_normals = nullptr);

/// Magnusson (2009) 3D Normal Distributions Transform (NDT) registration.
/// Voxelizes target into `resolution`-sized cells with mean & regularized 3x3
/// covariance, optimizing Gaussian score via analytical SE(3) gradient and
/// modified Newton-Cholesky Hessian with Armijo backtracking line search.
RegistrationResult register_ndt(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    double resolution = 0.5,
    const double* init_transform = nullptr,
    std::size_t max_iterations = 35,
    double step_size = 0.1,
    double outlier_ratio = 0.55,
    double relative_eps = 1e-6);

}  // namespace slimcv::vision3d
