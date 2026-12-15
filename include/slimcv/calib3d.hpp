#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/usac.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace slimcv::calib3d {

enum class DistortionModel {
    pinhole = 0,
    fisheye = 1,
};

DistortionModel parse_distortion_model(const std::string& name);

// 1. project_points:
// Projects N 3D world points `pts3d` (N * 3, row-major) into 2D image coordinates `pts2d_out` (N * 2).
// `R` is 3x3 row-major rotation matrix, `t` is 3-element translation vector.
// `K` is 3x3 row-major camera matrix [[fx, skew, cx], [0, fy, cy], [0, 0, 1]].
// `dist` has length 0..8 for pinhole ([k1, k2, p1, p2, k3, k4, k5, k6])
// or 0..4 for fisheye ([k1, k2, k3, k4]).
// If `jac_out` != nullptr and `rvec_for_jac` != nullptr:
//   writes row-major analytic Jacobian of shape (2*N, 10 + dist.size()) with columns:
//   [rvec(3), tvec(3), fx, fy, cx, cy, dist(dist.size())].
bool project_points(
    const double* pts3d,
    std::size_t n,
    const double R[9],
    const double t[3],
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts2d_out,
    double* jac_out = nullptr,
    const double* rvec_for_jac = nullptr);

bool project_points_rvec(
    const double* pts3d,
    std::size_t n,
    const double rvec[3],
    const double t[3],
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts2d_out,
    double* jac_out = nullptr);

// 2. undistort_points:
// Inverts camera intrinsics + distortion via Newton-Raphson (max_iters, tol).
// Optional `R_rect` (3x3, nullptr -> identity) and `P_new` (3x3, nullptr -> normalized output).
bool undistort_points(
    const double* pts2d,
    std::size_t n,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts_out,
    const double* R_rect = nullptr,
    const double* P_new = nullptr,
    int max_iters = 15,
    double tol = 1e-12);

// 3. init_undistort_rectify_map:
// Produces (map_y, map_x) of shape (height, width) matching slimcv::remap_2d_into (y, x) convention.
// `R_rect` (3x3, nullptr -> identity), `P_new` (3x3, nullptr -> K).
bool init_undistort_rectify_map(
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* R_rect,
    const double* P_new,
    std::size_t height,
    std::size_t width,
    double* map_y_out,
    double* map_x_out);

bool init_undistort_rectify_map_f32(
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* R_rect,
    const double* P_new,
    std::size_t height,
    std::size_t width,
    float* map_y_out,
    float* map_x_out);

// 4. undistort_image:
// Builds undistort map for (height, width) and invokes slimcv::remap_2d_into.
bool undistort_image(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model = DistortionModel::pinhole,
    const double* new_K = nullptr,
    const RemapOptions& remap_opts = {});

// 5. calibrate_camera (Zhang 2000 + LM refinement):
struct CalibrateOptions {
    DistortionModel model = DistortionModel::pinhole;
    std::size_t n_dist = 4;
    bool fix_skew = true;
    std::size_t max_iters = 100;
    std::size_t image_height = 0;
    std::size_t image_width = 0;
};

struct CalibrateResult {
    double rms = 0.0;
    std::array<double, 9> camera_matrix{};
    std::vector<double> dist_coeffs;
    std::vector<std::array<double, 3>> rvecs;
    std::vector<std::array<double, 3>> tvecs;
    bool converged = false;
};

CalibrateResult calibrate_camera(
    std::span<const double* const> object_points_views,
    std::span<const double* const> image_points_views,
    std::span<const std::size_t> point_counts,
    const CalibrateOptions& opts = {});

// 6. find_essential_matrix_5pt:
// Minimal Stewénius/Nistér 5-point solver on 5 normalized correspondences -> up to 10 real E matrices.
std::vector<std::array<double, 9>> essential_5pt_minimal(
    const double* pts1_norm,
    const double* pts2_norm);

// Full 5-pt Essential matrix estimation with USAC/MAGSAC++ loop.
// If K1 != nullptr (and K2 != nullptr, or K2 == nullptr meaning K2 = K1), pts are pixel coordinates
// and `opt.threshold` is in pixels; otherwise pts are normalized coordinates.
UsacResult find_essential_matrix_5pt(
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const double* K1 = nullptr,
    const double* K2 = nullptr,
    const UsacOptions& opt = {});

// 7. find_fundamental_matrix_7pt:
// Minimal 7-point cubic determinant solver -> 1..3 real rank-2 F matrices.
std::vector<std::array<double, 9>> fundamental_7pt_minimal(
    const double* pts1,
    const double* pts2);

UsacResult find_fundamental_matrix_7pt(
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const UsacOptions& opt = {});

// 8. recover_pose:
struct RecoverPoseResult {
    int inlier_count = 0;
    std::array<double, 9> R{};
    std::array<double, 3> t{};
    std::vector<std::uint8_t> mask;
    bool success = false;
};

RecoverPoseResult recover_pose(
    const double E[9],
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const double* K1 = nullptr,
    const double* K2 = nullptr,
    const std::uint8_t* in_mask = nullptr,
    double distance_thresh = 50.0);

// 9. solve_pnp_p3p (Persson-Nordberg Lambda-Twist P3P):
struct PoseCandidate {
    std::array<double, 9> R{};
    std::array<double, 3> t{};
};

std::vector<PoseCandidate> pnp_p3p_minimal(
    const double* obj_pts3,
    const double* img_pts2,
    const double* K = nullptr);

struct PnpResult {
    std::array<double, 3> rvec{};
    std::array<double, 3> tvec{};
    std::array<double, 9> R{};
    std::vector<std::uint8_t> inliers;
    std::size_t inlier_count = 0;
    bool success = false;
};

PnpResult solve_pnp_p3p(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    std::span<const double> dist = {},
    DistortionModel model = DistortionModel::pinhole,
    bool use_ransac = true,
    const UsacOptions& opt = {});

// 10. solve_pnp_sqpnp (Terzakis & Lourakis 2020):
PnpResult solve_pnp_sqpnp(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    std::span<const double> dist = {},
    DistortionModel model = DistortionModel::pinhole,
    const double* weights = nullptr);

// 11. triangulate_points (Lindstrom 2010 exact optimal 2-view L2 triangulation + DLT fallback):
bool triangulate_points(
    const double P1[12],
    const double P2[12],
    const double* pts1,
    const double* pts2,
    std::size_t n,
    double* pts3d_out);

// 12. triangulate_points_nview (Weighted DLT SVD across M >= 2 views):
// Ps is M * 12, pts is M * N * 2 (view-major), weights is optional M * N, pts3d_out is N * 3.
bool triangulate_points_nview(
    const double* Ps,
    const double* pts,
    std::size_t n_views,
    std::size_t n_points,
    double* pts3d_out,
    const double* weights = nullptr);

// 13. Re-exported Lie utilities:
using slimcv::lie::se3_exp;
using slimcv::lie::se3_log;
using slimcv::lie::so3_exp;
using slimcv::lie::so3_log;

}  // namespace slimcv::calib3d
