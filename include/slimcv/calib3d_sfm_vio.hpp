#pragma once

#include "slimcv/calib3d.hpp"
#include "slimcv/calib3d_ba.hpp"
#include "slimcv/lie.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::calib3d {

// ---------------------------------------------------------------------------
// 1-3. Fisheye (Kannala-Brandt Equidistant) Projection, Undistortion, Calibration
// ---------------------------------------------------------------------------

inline constexpr int kFisheyeCalibFixPrincipalPoint = 1 << 0;
inline constexpr int kFisheyeCalibFixAspectRatio    = 1 << 1;
inline constexpr int kFisheyeCalibFixK1             = 1 << 2;
inline constexpr int kFisheyeCalibFixK2             = 1 << 3;
inline constexpr int kFisheyeCalibFixK3             = 1 << 4;
inline constexpr int kFisheyeCalibFixK4             = 1 << 5;
inline constexpr int kFisheyeCalibFixSkew           = 1 << 6;
inline constexpr int kFisheyeCalibUseIntrinsicGuess = 1 << 7;

// Project N 3D object points (N * 3, row-major) using the Kannala-Brandt fisheye model:
//   theta = atan2(hypot(Xc, Yc), Zc),
//   theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8).
// `D` accepts 0..4 coefficients (padded with zeros if fewer than 4).
bool project_points_fisheye(
    const double* object_points,
    std::size_t n,
    const double rvec[3],
    const double tvec[3],
    const double K[9],
    std::span<const double> D,
    double* pts2d_out,
    double* jac_out = nullptr);

bool project_points_fisheye_R(
    const double* object_points,
    std::size_t n,
    const double R[9],
    const double tvec[3],
    const double K[9],
    std::span<const double> D,
    double* pts2d_out,
    double* jac_out = nullptr,
    const double* rvec_for_jac = nullptr);

// Undistort N 2D fisheye pixel points (N * 2) via Newton/fixed-point inversion of theta_d(theta)
// with derivative clamping. Returns normalized rays (x/z, y/z) if `P == nullptr`, or
// rectified pixel coordinates if `P != nullptr` (3x3 row-major). Optional `R` (3x3).
bool undistort_points_fisheye(
    const double* distorted,
    std::size_t n,
    const double K[9],
    std::span<const double> D,
    double* pts_out,
    const double* R = nullptr,
    const double* P = nullptr,
    int max_iters = 15,
    double tol = 1e-12);

// Calibrate a Kannala-Brandt fisheye camera across M >= 2 planar/3D views.
// `image_width` and `image_height` specify image dimensions (width, height).
CalibrateResult calibrate_camera_fisheye(
    std::span<const double* const> object_points_list,
    std::span<const double* const> image_points_list,
    std::span<const std::size_t> point_counts,
    std::size_t image_width,
    std::size_t image_height,
    std::span<const double> D_init = {},
    int flags = 0,
    const double* K_init = nullptr,
    std::size_t max_iters = 100);

// ---------------------------------------------------------------------------
// 4. Stereo Calibration (SE(3) relative pose R, T + E, F + optional intrinsics)
// ---------------------------------------------------------------------------

struct CalibrateStereoResult {
    double rms = 0.0;
    std::array<double, 9> K1{};
    std::vector<double> D1;
    std::array<double, 9> K2{};
    std::vector<double> D2;
    std::array<double, 9> R{}; // cam1 -> cam2 rotation: X_cam2 = R * X_cam1 + T
    std::array<double, 3> T{}; // cam1 -> cam2 translation
    std::array<double, 9> E{}; // Essential matrix E = [T]_x * R
    std::array<double, 9> F{}; // Fundamental matrix F = K2^-T * E * K1^-1
    bool converged = false;
};

CalibrateStereoResult calibrate_stereo(
    std::span<const double* const> object_points_list,
    std::span<const double* const> image_points_1,
    std::span<const double* const> image_points_2,
    std::span<const std::size_t> point_counts,
    const double K1[9],
    std::span<const double> D1,
    const double K2[9],
    std::span<const double> D2,
    std::size_t image_width,
    std::size_t image_height,
    bool fix_intrinsics = true,
    std::size_t max_iters = 100);

// ---------------------------------------------------------------------------
// 5. On-Manifold IMU Preintegration (Forster et al., TRO 2017)
// ---------------------------------------------------------------------------

struct ImuJacobians {
    std::array<double, 9> dR_dbg{};
    std::array<double, 9> dv_dba{};
    std::array<double, 9> dv_dbg{};
    std::array<double, 9> dp_dba{};
    std::array<double, 9> dp_dbg{};
};

struct ImuState {
    std::array<double, 9> R{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    std::array<double, 3> p{};
    std::array<double, 3> v{};
};

class ImuPreintegrator {
public:
    ImuPreintegrator(
        double gyro_noise = 0.01,
        double accel_noise = 0.1,
        double bias_walk_gyro = 1e-4,
        double bias_walk_accel = 1e-3,
        const double bias_gyro[3] = nullptr,
        const double bias_accel[3] = nullptr,
        const double gravity[3] = nullptr);

    void integrate(const double gyro[3], const double accel[3], double dt);
    void integrate_batch(const double* gyros, const double* accels, const double* dts, std::size_t count);

    ImuState predict(
        const double R_i[9],
        const double p_i[3],
        const double v_i[3],
        const double* dbg = nullptr,
        const double* dba = nullptr) const;

    // 9D manifold residual [log(dR_corr^T * R_i^T * R_j), dv_err, dp_err].
    std::array<double, 9> residual(
        const double R_i[9],
        const double p_i[3],
        const double v_i[3],
        const double R_j[9],
        const double p_j[3],
        const double v_j[3],
        const double* dbg = nullptr,
        const double* dba = nullptr) const;

    ImuJacobians jacobians() const noexcept;

    void reset(const double* bias_gyro = nullptr, const double* bias_accel = nullptr);

    const std::array<double, 9>& delta_R() const noexcept { return delta_R_; }
    const std::array<double, 3>& delta_p() const noexcept { return delta_p_; }
    const std::array<double, 3>& delta_v() const noexcept { return delta_v_; }
    double dt_sum() const noexcept { return dt_sum_; }
    const std::array<double, 81>& covariance() const noexcept { return cov_; }
    const std::array<double, 3>& bias_gyro() const noexcept { return bg_; }
    const std::array<double, 3>& bias_accel() const noexcept { return ba_; }
    const std::array<double, 3>& gravity() const noexcept { return g_; }
    double gyro_noise() const noexcept { return gyro_noise_; }
    double accel_noise() const noexcept { return accel_noise_; }
    double bias_walk_gyro() const noexcept { return bias_walk_gyro_; }
    double bias_walk_accel() const noexcept { return bias_walk_accel_; }

private:
    double gyro_noise_ = 0.01;
    double accel_noise_ = 0.1;
    double bias_walk_gyro_ = 1e-4;
    double bias_walk_accel_ = 1e-3;

    std::array<double, 3> bg_{0.0, 0.0, 0.0};
    std::array<double, 3> ba_{0.0, 0.0, 0.0};
    std::array<double, 3> g_{0.0, 0.0, -9.81};

    std::array<double, 9> delta_R_{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    std::array<double, 3> delta_p_{0.0, 0.0, 0.0};
    std::array<double, 3> delta_v_{0.0, 0.0, 0.0};
    double dt_sum_ = 0.0;

    std::array<double, 81> cov_{};
    std::array<double, 9> dR_dbg_{};
    std::array<double, 9> dv_dba_{};
    std::array<double, 9> dv_dbg_{};
    std::array<double, 9> dp_dba_{};
    std::array<double, 9> dp_dbg_{};
};

// ---------------------------------------------------------------------------
// 6-7. Incremental Structure from Motion (SfM)
// ---------------------------------------------------------------------------

struct PairwiseMatch {
    std::size_t view_i = 0;
    std::size_t view_j = 0;
    std::vector<std::int64_t> matches; // P * 2 row-major [idx_i, idx_j]
};

struct SfmResult {
    std::vector<double> poses;                  // V * 16 row-major 4x4 world-to-camera T_cw
    std::vector<double> points3d;               // M * 3 row-major 3D coordinates
    std::vector<std::int64_t> camera_indices;   // O observation camera indices
    std::vector<std::int64_t> point_indices;    // O observation 3D point indices
    std::vector<std::int64_t> registered_views; // V_reg sorted registered view indices
    double reproj_rmse = 0.0;
    std::size_t num_views = 0;
};

SfmResult reconstruct_sfm(
    const double K[9],
    std::span<const double* const> keypoints_views,
    std::span<const std::size_t> keypoint_counts,
    std::span<const PairwiseMatch> pairwise_matches,
    double max_reproj_err = 4.0,
    std::size_t min_inliers = 12,
    std::size_t ba_iters = 30);

// ---------------------------------------------------------------------------
// 8. Direct Coarse-to-Fine SE(3) RGB-D Alignment
// ---------------------------------------------------------------------------

struct DirectAlignResult {
    std::array<double, 16> T_01{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    double rmse = 0.0;
    std::int64_t valid_pixels = 0;
};

// Coarse-to-fine (up to 3-level pyramid) Gauss-Newton / LM photometric + geometric depth
// alignment estimating SE(3) transform T_01 mapping 3D points from frame 0 to frame 1:
//   p_1 = T_01 * p_0.
// `gray0`, `gray1`: (height * width) float64 normalized intensities.
// `depth0`, `depth1`: (height * width) float64 depths in meters.
DirectAlignResult direct_align_se3(
    const double* gray0,
    const double* depth0,
    const double* gray1,
    const double* depth1,
    std::size_t height,
    std::size_t width,
    const double K[9],
    const double* init_T = nullptr,
    std::size_t max_iters = 20,
    double min_depth = 0.05,
    double max_depth = 10.0);

}  // namespace slimcv::calib3d
