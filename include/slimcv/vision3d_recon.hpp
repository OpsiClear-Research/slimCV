#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::vision3d {

struct PoissonMeshResult {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
    std::vector<double> densities;    // V trilinearly splatted sample support
};

struct BpaMeshResult {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
};

struct MvsImageView {
    const double* data = nullptr;  // H * W row-major grayscale in [0, 1]
    std::size_t height = 0;
    std::size_t width = 0;
};

struct PatchMatchMvsResult {
    std::vector<double> depth;       // H * W row-major
    std::vector<double> normals;     // H * W * 3 row-major (unit normals in ref camera frame, n_z <= 0)
    std::vector<double> confidence;  // H * W row-major in [0, 1]
    std::size_t height = 0;
    std::size_t width = 0;
};

// Screened Poisson Surface Reconstruction (Kazhdan & Hoppe 2013) on a 3D cubic /
// coarse-to-fine sparse hierarchical grid of resolution 2^depth.
PoissonMeshResult poisson_surface_reconstruction(
    const double* points,
    std::size_t n_points,
    const double* normals,
    int depth = 6,
    double point_weight = 4.0,
    double scale = 1.1);

// Multi-radius Ball-Pivoting Algorithm (Bernardini et al. 1999) over an oriented
// 3D point cloud.
BpaMeshResult ball_pivoting_mesh(
    const double* points,
    std::size_t n_points,
    const double* normals,
    const double* radii,
    std::size_t n_radii);

// PatchMatch Multi-View Stereo with plane-induced homographies, bilateral ZNCC
// photometric matching over top-K source views, and optional forward-backward
// geometric depth consistency check.
// `intrinsics` has shape (M, 3, 3) row-major; `poses` has shape (M, 4, 4)
// row-major camera-to-world transforms (p_world = pose * p_cam, matching TSDFVolume).
PatchMatchMvsResult patchmatch_mvs(
    const std::vector<MvsImageView>& images,
    const double* intrinsics,
    const double* poses,
    double depth_min,
    double depth_max,
    std::size_t ref_index = 0,
    int window_radius = 3,
    int iterations = 3,
    bool geometric_consistency = true);

}  // namespace slimcv::vision3d
