#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slimcv::vision3d {

struct VoxelDownsampleResult {
    std::vector<double> points;   // M * 3 row-major
    std::vector<double> normals;  // M * 3 row-major (empty when normals == nullptr)
    std::vector<double> colors;   // M * color_dim row-major (empty when colors == nullptr)
    std::size_t count = 0;        // M
    std::size_t color_dim = 0;    // C (0 when colors == nullptr)
};

struct OutlierRemovalResult {
    std::vector<double> points;         // M * 3 row-major
    std::vector<std::int64_t> indices;  // M original indices in ascending order
};

enum class RobustLossKind {
    linear,
    huber,
    tukey,
    cauchy,
    soft_l1,
};

RobustLossKind parse_robust_loss(const std::string& name);

struct IcpResult {
    double transformation[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

// Voxel grid downsampling via O(N) 64-bit Morton / spatial voxel hash and
// OpenMP-parallel centroid averaging.
// Non-finite points are skipped. Normals (when provided) are averaged and
// re-normalized to unit length. Colors (when provided) have shape (n_points, color_dim).
VoxelDownsampleResult voxel_downsample(
    const double* points, std::size_t n_points,
    double voxel_size,
    const double* normals = nullptr,
    const double* colors = nullptr, std::size_t color_dim = 0);

// Statistical outlier removal using KDTree kNN mean neighbor distances.
// Points whose mean distance to their `nb_neighbors` nearest neighbors exceeds
// (global_mean + std_ratio * global_std) are removed.
OutlierRemovalResult remove_statistical_outliers(
    const double* points, std::size_t n_points,
    std::size_t nb_neighbors = 20,
    double std_ratio = 2.0);

// Radius outlier removal using KDTree radius queries.
// Points having fewer than `nb_points` other neighbors within `radius` are removed.
OutlierRemovalResult remove_radius_outliers(
    const double* points, std::size_t n_points,
    std::size_t nb_points = 8,
    double radius = 0.05);

// Local PCA normal estimation (3x3 covariance smallest eigenvector) with optional
// Hoppe et al. Riemannian graph + Prim's MST consistent orientation.
// If `radius > 0.0`, neighbors are restricted to both `radius` and closest `max_nn`;
// if `radius <= 0.0`, the closest `max_nn` neighbors are used.
std::vector<double> estimate_normals(
    const double* points, std::size_t n_points,
    double radius = -1.0,
    std::size_t max_nn = 30,
    bool orient_consistent = false,
    std::size_t k_mst = 15);

// Point-to-Point ICP using KDTree nearest neighbors and weighted Umeyama rigid SVD.
// `init_transform` (optional) points to a 4x4 row-major double matrix.
IcpResult icp_point_to_point(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* init_transform = nullptr,
    double max_correspondence_distance = 1.0,
    std::size_t max_iters = 50,
    double tolerance = 1e-8,
    RobustLossKind robust_loss = RobustLossKind::linear,
    double robust_scale = 1.0);

// Point-to-Plane ICP linearizing around SE(3) twist xi = [rho(3), omega(3)],
// solving the 6x6 normal equations via Cholesky and updating via se3_exp,
// with IRLS robust loss weights ('linear', 'huber', 'tukey', 'cauchy', 'soft_l1').
IcpResult icp_point_to_plane(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* target_normals,
    const double* init_transform = nullptr,
    double max_correspondence_distance = 1.0,
    std::size_t max_iters = 50,
    double tolerance = 1e-8,
    RobustLossKind robust_loss = RobustLossKind::huber,
    double robust_scale = 0.1);

}  // namespace slimcv::vision3d
