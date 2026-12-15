#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::vision3d {

struct GsplatForwardResult {
    std::vector<double> image;       // H * W * 3 row-major RGB
    std::vector<double> depth;       // H * W row-major expected camera-space depth
    std::vector<double> alpha;       // H * W row-major accumulated opacity (1 - T_final)
    std::vector<std::int64_t> radii; // N bounding radii in pixels (0 if culled)
    std::size_t height = 0;
    std::size_t width = 0;
};

struct GsplatBackwardResult {
    std::vector<double> d_means;     // N * 3 row-major
    std::vector<double> d_scales;    // N * 3 row-major
    std::vector<double> d_quats;     // N * 4 row-major
    std::vector<double> d_opacities; // N
    std::vector<double> d_colors;    // N * 3 row-major
};

// Analytical Zwicker EWA / 3D Gaussian Splatting forward rasterizer.
// - means: (N, 3) world coordinates
// - scales: (N, 3) linear anisotropic scales (> 0)
// - quats: (N, 4) (w, x, y, z) rotation quaternions (normalized internally)
// - opacities: (N,) scalar opacities (clamped to [0, 1])
// - colors: (N, 3) RGB colors
// - viewmat: (4, 4) row-major world-to-camera transform (p_cam = R * mean + t)
// - K: (3, 3) row-major pinhole intrinsics [fx 0 cx; 0 fy cy; 0 0 1]
GsplatForwardResult rasterize_gaussians_3d(
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    const double* viewmat,
    const double* K,
    std::size_t height,
    std::size_t width,
    const std::array<double, 3>& bg_color = {0.0, 0.0, 0.0},
    double near_plane = 0.05,
    double eps2d = 0.3);

// Exact analytical vector-Jacobian product (VJP) for rasterize_gaussians_3d.
// d_image has shape (H, W, 3) (nullptr treated as zeros); d_depth and d_alpha
// optionally have shape (H, W) (nullptr treated as zeros).
GsplatBackwardResult rasterize_gaussians_3d_backward(
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    const double* viewmat,
    const double* K,
    std::size_t height,
    std::size_t width,
    const double* d_image,
    const double* d_depth = nullptr,
    const double* d_alpha = nullptr,
    const std::array<double, 3>& bg_color = {0.0, 0.0, 0.0},
    double near_plane = 0.05,
    double eps2d = 0.3);

}  // namespace slimcv::vision3d
