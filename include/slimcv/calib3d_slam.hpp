#pragma once

#include "slimcv/calib3d.hpp"
#include "slimcv/optimize.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace slimcv::calib3d {

// ---------------------------------------------------------------------------
// 1. Pose-Graph Optimization on SE(3) and Sim(3)
// ---------------------------------------------------------------------------

enum class PoseGraphMode {
    se3 = 0,
    sim3 = 1,
};

PoseGraphMode parse_pose_graph_mode(const std::string& name);

// Sim(3) Lie group utilities (twist xi = [rho(3), omega(3), sigma(1)]):
// Homogeneous 4x4 matrix T = [[s * R, t], [0, 1]].
void sim3_exp(const double xi[7], double T[16]);
void sim3_log(const double T[16], double xi[7]);

struct PoseGraphOptions {
    PoseGraphMode mode = PoseGraphMode::se3;
    std::vector<int> fixed_nodes;
    bool fix_first_if_empty = true;
    slimcv::optimize::RobustLoss loss = slimcv::optimize::RobustLoss::huber;
    double f_scale = 1.0;
    std::size_t max_iters = 50;
    double tol = 1e-9;
    double init_lambda = 1e-3;
};

struct PoseGraphResult {
    std::vector<double> poses;  // N * 16 row-major 4x4 transforms
    std::vector<double> scales; // N scales (1.0 in SE(3) mode)
    double initial_cost = 0.0;
    double final_cost = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

// Optimize a pose graph of `n_nodes` 4x4 poses given `n_edges` relative pose edges
// `edges` (n_edges * 2, pairs [i, j]) and `relative_poses` (n_edges * 16, T_ij = T_i^-1 * T_j).
// Optional `information` has shape n_edges * d * d (d=6 for se3, d=7 for sim3); nullptr -> identity.
PoseGraphResult optimize_pose_graph(
    std::size_t n_nodes,
    const double* init_poses,
    std::size_t n_edges,
    const int* edges,
    const double* relative_poses,
    const double* information = nullptr,
    const PoseGraphOptions& opts = {});

// ---------------------------------------------------------------------------
// 2. Mei Unified Omnidirectional Camera Model
// ---------------------------------------------------------------------------

// Project N 3D points `pts3d` (N * 3) into image coordinates `pts2d_out` (N * 2)
// under the Mei unified omni model:
//   Xc = R * P + t, Xs = Xc / ||Xc||, xu = Xs.x / (Xs.z + xi), yu = Xs.y / (Xs.z + xi),
//   pinhole radial-tangential distortion [k1, k2, p1, p2, ...], intrinsics K.
// If `jac_out != nullptr` and `rvec_for_jac != nullptr`, writes row-major Jacobian
// of shape (2*N, 11 + dist.size()) with columns:
//   [rvec(3), tvec(3), fx, fy, cx, cy, xi, dist(dist.size())].
bool project_points_omni(
    const double* pts3d,
    std::size_t n,
    const double R[9],
    const double t[3],
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts2d_out,
    double* jac_out = nullptr,
    const double* rvec_for_jac = nullptr);

bool project_points_omni_rvec(
    const double* pts3d,
    std::size_t n,
    const double rvec[3],
    const double t[3],
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts2d_out,
    double* jac_out = nullptr);

// Undistort N 2D omni pixel points `pts2d` (N * 2) to normalized image-plane points
// `(X/Z, Y/Z)` on `z = 1` in `pts_out` (N * 2).
bool undistort_points_omni(
    const double* pts2d,
    std::size_t n,
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts_out,
    int max_iters = 20,
    double tol = 1e-12);

struct CalibrateOmniOptions {
    std::size_t image_width = 0;
    std::size_t image_height = 0;
    const double* init_K = nullptr; // optional 3x3 row-major
    double init_xi = 1.0;
    std::size_t max_iters = 100;
};

struct CalibrateOmniResult {
    std::array<double, 9> K{};
    double xi = 1.0;
    std::vector<double> dist_coeffs; // [k1, k2, p1, p2]
    std::vector<std::array<double, 3>> rvecs;
    std::vector<std::array<double, 3>> tvecs;
    double rmse = 0.0;
    bool converged = false;
};

CalibrateOmniResult calibrate_camera_omni(
    std::span<const double* const> object_points_views,
    std::span<const double* const> image_points_views,
    std::span<const std::size_t> point_counts,
    const CalibrateOmniOptions& opts = {});

// ---------------------------------------------------------------------------
// 3. Hand-Eye Calibration (AX = XB)
// ---------------------------------------------------------------------------

enum class HandEyeMethod {
    tsai = 0,
    daniilidis = 1,
};

HandEyeMethod parse_hand_eye_method(const std::string& name);

struct HandEyeResult {
    std::array<double, 9> R{};
    std::array<double, 3> t{};
    bool success = false;
};

// Solve AX = XB for X = T_cam2gripper given N >= 3 poses:
//   R_gripper2base (N * 9), t_gripper2base (N * 3),
//   R_target2cam (N * 9), t_target2cam (N * 3).
HandEyeResult calibrate_hand_eye(
    std::size_t n_poses,
    const double* R_gripper2base,
    const double* t_gripper2base,
    const double* R_target2cam,
    const double* t_target2cam,
    HandEyeMethod method = HandEyeMethod::tsai);

// ---------------------------------------------------------------------------
// 4. ChArUco Board Detection & Pose Estimation
// ---------------------------------------------------------------------------

struct CharucoCornersResult {
    std::vector<double> corners; // M * 2 row-major (x, y) pixel coordinates
    std::vector<int> ids;        // M inner corner IDs
};

// Detect and refine ChArUco inner corners from a 2D grayscale image (float64)
// and detected ArUco marker corners (M_m * 4 * 2) and IDs (M_m).
// Automatically handles both (x, y) and (row, col) marker corner ordering.
CharucoCornersResult detect_charuco_corners(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t n_markers,
    const double* marker_corners,
    const int* marker_ids,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    int subpix_win = 3);

struct CharucoPoseResult {
    bool success = false;
    std::array<double, 3> rvec{};
    std::array<double, 3> tvec{};
    std::vector<std::uint8_t> inliers; // length n_corners
};

CharucoPoseResult estimate_pose_charuco_board(
    std::size_t n_corners,
    const double* charuco_corners,
    const int* charuco_ids,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    const double K[9],
    std::span<const double> dist = {});

}  // namespace slimcv::calib3d
