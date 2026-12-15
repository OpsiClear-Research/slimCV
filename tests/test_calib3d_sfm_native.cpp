#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

double rot_err_rad(const double R1[9], const double R2[9]) {
    double dR[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            dR[3 * r + c] = R1[0 * 3 + r] * R2[0 * 3 + c] +
                            R1[1 * 3 + r] * R2[1 * 3 + c] +
                            R1[2 * 3 + r] * R2[2 * 3 + c];
        }
    }
    double w[3]{};
    slimcv::lie::so3_log(dR, w);
    return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
}

void test_fisheye_project_undistort_calibrate() {
    const double K_gt[9] = {420.0, 0.0, 324.0, 0.0, 418.0, 238.0, 0.0, 0.0, 1.0};
    const std::vector<double> D_gt = {-0.21, 0.055, -0.012, 0.002};
    const double rvec_gt[3] = {0.18, -0.25, 0.31};
    const double tvec_gt[3] = {0.08, -0.06, 1.25};

    std::vector<double> board;
    for (int iy = -3; iy <= 3; ++iy) {
        for (int ix = -4; ix <= 4; ++ix) {
            board.push_back(0.14 * ix);
            board.push_back(0.14 * iy);
            board.push_back(0.0);
        }
    }
    const std::size_t n_pts = board.size() / 3;
    std::vector<double> uv(2 * n_pts);
    check(slimcv::calib3d::project_points_fisheye(
              board.data(), n_pts, rvec_gt, tvec_gt, K_gt, D_gt, uv.data()),
          "project_points_fisheye failed");

    // Verify manual Kannala-Brandt formula on first point
    double R_gt[9]{};
    slimcv::lie::so3_exp(rvec_gt, R_gt);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double X = R_gt[0] * board[3 * i] + R_gt[1] * board[3 * i + 1] + tvec_gt[0];
        const double Y = R_gt[3] * board[3 * i] + R_gt[4] * board[3 * i + 1] + tvec_gt[1];
        const double Z = R_gt[6] * board[3 * i] + R_gt[7] * board[3 * i + 1] + tvec_gt[2];
        const double r = std::hypot(X / Z, Y / Z);
        const double th = std::atan(r);
        const double t2 = th * th;
        const double th_d = th * (1.0 + D_gt[0] * t2 + D_gt[1] * t2 * t2 +
                                  D_gt[2] * t2 * t2 * t2 + D_gt[3] * t2 * t2 * t2 * t2);
        const double rc = std::hypot(X, Y);
        const double xd = (rc > 1e-12) ? (th_d * X / rc) : (X / Z);
        const double yd = (rc > 1e-12) ? (th_d * Y / rc) : (Y / Z);
        const double u_ref = K_gt[0] * xd + K_gt[2];
        const double v_ref = K_gt[4] * yd + K_gt[5];
        check(std::abs(uv[2 * i] - u_ref) < 1e-10 && std::abs(uv[2 * i + 1] - v_ref) < 1e-10,
              "fisheye projection mismatch with Kannala-Brandt formula");
    }

    // Undistort to normalized rays
    std::vector<double> norm_rays(2 * n_pts);
    check(slimcv::calib3d::undistort_points_fisheye(
              uv.data(), n_pts, K_gt, D_gt, norm_rays.data(), nullptr, nullptr, 15, 1e-12),
          "undistort_points_fisheye failed");
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double X = R_gt[0] * board[3 * i] + R_gt[1] * board[3 * i + 1] + tvec_gt[0];
        const double Y = R_gt[3] * board[3 * i] + R_gt[4] * board[3 * i + 1] + tvec_gt[1];
        const double Z = R_gt[6] * board[3 * i] + R_gt[7] * board[3 * i + 1] + tvec_gt[2];
        check(std::abs(norm_rays[2 * i] - X / Z) < 1e-10 &&
                  std::abs(norm_rays[2 * i + 1] - Y / Z) < 1e-10,
              "undistort_points_fisheye normalized roundtrip failed");
    }

    // Undistort with R and P
    const double P_new[9] = {380.0, 0.0, 320.0, 0.0, 380.0, 240.0, 0.0, 0.0, 1.0};
    double R_rect[9]{};
    const double w_rect[3] = {0.03, -0.02, 0.05};
    slimcv::lie::so3_exp(w_rect, R_rect);
    std::vector<double> rect_px(2 * n_pts);
    check(slimcv::calib3d::undistort_points_fisheye(
              uv.data(), n_pts, K_gt, D_gt, rect_px.data(), R_rect, P_new, 15, 1e-12),
          "undistort_points_fisheye rectified failed");
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double x = norm_rays[2 * i], y = norm_rays[2 * i + 1];
        const double rx = R_rect[0] * x + R_rect[1] * y + R_rect[2];
        const double ry = R_rect[3] * x + R_rect[4] * y + R_rect[5];
        const double rz = R_rect[6] * x + R_rect[7] * y + R_rect[8];
        const double u_exp = P_new[0] * (rx / rz) + P_new[2];
        const double v_exp = P_new[4] * (ry / rz) + P_new[5];
        check(std::abs(rect_px[2 * i] - u_exp) < 1e-9 &&
                  std::abs(rect_px[2 * i + 1] - v_exp) < 1e-9,
              "undistort_points_fisheye P*R rectification failed");
    }

    // Multi-view fisheye calibration
    const double poses[6][6] = {
        {0.25, -0.18, 0.08, 0.04, -0.02, 1.05},
        {-0.22, 0.28, -0.12, -0.09, 0.06, 1.15},
        {0.32, 0.20, 0.25, 0.12, 0.08, 1.00},
        {-0.28, -0.22, -0.16, -0.08, -0.10, 1.20},
        {0.12, -0.34, 0.19, 0.14, -0.05, 0.98},
        {-0.15, 0.31, 0.24, -0.12, 0.10, 1.10},
    };
    std::vector<std::vector<double>> img_views(6, std::vector<double>(2 * n_pts));
    std::vector<const double*> obj_ptrs(6, board.data());
    std::vector<const double*> img_ptrs(6);
    std::vector<std::size_t> counts(6, n_pts);
    for (std::size_t v = 0; v < 6; ++v) {
        slimcv::calib3d::project_points_fisheye(
            board.data(), n_pts, &poses[v][0], &poses[v][3], K_gt, D_gt, img_views[v].data());
        img_ptrs[v] = img_views[v].data();
    }

    const auto cal = slimcv::calib3d::calibrate_camera_fisheye(
        obj_ptrs, img_ptrs, counts, 640, 480, {}, 0);
    check(cal.converged, "calibrate_camera_fisheye did not converge");
    check(cal.rms < 1e-4, "calibrate_camera_fisheye RMS too high");
    check(std::abs(cal.camera_matrix[0] - K_gt[0]) < 1.0 &&
              std::abs(cal.camera_matrix[4] - K_gt[4]) < 1.0 &&
              std::abs(cal.camera_matrix[2] - K_gt[2]) < 1.0 &&
              std::abs(cal.camera_matrix[5] - K_gt[5]) < 1.0,
          "calibrate_camera_fisheye K mismatch");
    for (std::size_t k = 0; k < 4; ++k) {
        check(std::abs(cal.dist_coeffs[k] - D_gt[k]) < 2e-3,
              "calibrate_camera_fisheye D mismatch");
    }
    std::cout << "[PASS] fisheye project/undistort/calibrate (rms=" << cal.rms << ")\n";
}

void test_calibrate_stereo() {
    const double K1_gt[9] = {550.0, 0.0, 320.0, 0.0, 548.0, 240.0, 0.0, 0.0, 1.0};
    const double K2_gt[9] = {560.0, 0.0, 315.0, 0.0, 558.0, 245.0, 0.0, 0.0, 1.0};
    const std::vector<double> D1_gt = {-0.12, 0.03, 0.001, -0.001};
    const std::vector<double> D2_gt = {-0.10, 0.025, -0.001, 0.0015};

    const double r_rel_gt[3] = {0.04, -0.09, 0.03};
    const double T_gt[3] = {-0.12, 0.015, 0.02};
    double R_gt[9]{};
    slimcv::lie::so3_exp(r_rel_gt, R_gt);

    std::vector<double> board;
    for (int iy = -2; iy <= 2; ++iy) {
        for (int ix = -3; ix <= 3; ++ix) {
            board.push_back(0.08 * ix);
            board.push_back(0.08 * iy);
            board.push_back(0.0);
        }
    }
    const std::size_t n_pts = board.size() / 3;
    const double cam1_poses[5][6] = {
        {0.12, -0.15, 0.05, 0.02, -0.03, 1.10},
        {-0.18, 0.22, -0.08, -0.05, 0.04, 1.25},
        {0.25, 0.12, 0.14, 0.08, 0.05, 1.05},
        {-0.20, -0.18, 0.10, -0.04, -0.06, 1.30},
        {0.08, 0.25, -0.12, 0.06, -0.02, 1.15},
    };

    std::vector<std::vector<double>> img1(5, std::vector<double>(2 * n_pts));
    std::vector<std::vector<double>> img2(5, std::vector<double>(2 * n_pts));
    std::vector<const double*> obj_ptrs(5, board.data());
    std::vector<const double*> i1_ptrs(5), i2_ptrs(5);
    std::vector<std::size_t> counts(5, n_pts);

    for (std::size_t v = 0; v < 5; ++v) {
        double R1[9]{}, R2[9]{}, t2[3]{};
        slimcv::lie::so3_exp(&cam1_poses[v][0], R1);
        const double* t1 = &cam1_poses[v][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R2[3 * r + c] = R_gt[3 * r] * R1[c] + R_gt[3 * r + 1] * R1[3 + c] + R_gt[3 * r + 2] * R1[6 + c];
            }
            t2[r] = R_gt[3 * r] * t1[0] + R_gt[3 * r + 1] * t1[1] + R_gt[3 * r + 2] * t1[2] + T_gt[r];
        }
        slimcv::calib3d::project_points(
            board.data(), n_pts, R1, t1, K1_gt, D1_gt, slimcv::calib3d::DistortionModel::pinhole, img1[v].data());
        slimcv::calib3d::project_points(
            board.data(), n_pts, R2, t2, K2_gt, D2_gt, slimcv::calib3d::DistortionModel::pinhole, img2[v].data());
        i1_ptrs[v] = img1[v].data();
        i2_ptrs[v] = img2[v].data();
    }

    const auto st = slimcv::calib3d::calibrate_stereo(
        obj_ptrs, i1_ptrs, i2_ptrs, counts,
        K1_gt, D1_gt, K2_gt, D2_gt, 640, 480, true);
    check(st.converged, "calibrate_stereo did not converge");
    check(st.rms < 1e-5, "calibrate_stereo RMS too high");
    check(rot_err_rad(st.R.data(), R_gt) < 1e-6, "calibrate_stereo R error too large");
    for (int i = 0; i < 3; ++i) {
        check(std::abs(st.T[static_cast<std::size_t>(i)] - T_gt[i]) < 1e-6,
              "calibrate_stereo T error too large");
    }

    // Also test with fix_intrinsics=false from perturbed K1, K2
    double K1_pert[9] = {535.0, 0.0, 316.0, 0.0, 535.0, 236.0, 0.0, 0.0, 1.0};
    double K2_pert[9] = {545.0, 0.0, 312.0, 0.0, 545.0, 241.0, 0.0, 0.0, 1.0};
    const auto st_free = slimcv::calib3d::calibrate_stereo(
        obj_ptrs, i1_ptrs, i2_ptrs, counts,
        K1_pert, D1_gt, K2_pert, D2_gt, 640, 480, false);
    check(st_free.converged, "calibrate_stereo(fix_intrinsics=false) did not converge");
    check(st_free.rms < 1e-4, "calibrate_stereo(fix_intrinsics=false) RMS too high");
    check(rot_err_rad(st_free.R.data(), R_gt) < 1e-3, "calibrate_stereo free R error too large");
    check(std::abs(st_free.K1[0] - K1_gt[0]) < 1.0, "calibrate_stereo free K1 mismatch");

    std::cout << "[PASS] calibrate_stereo (rms_fixed=" << st.rms << ", rms_free=" << st_free.rms << ")\n";
}

void test_imu_preintegrator() {
    const double bg_nom[3] = {0.01, -0.02, 0.005};
    const double ba_nom[3] = {0.05, -0.03, 0.02};
    const double grav[3] = {0.0, 0.0, -9.81};
    slimcv::calib3d::ImuPreintegrator imu(0.01, 0.1, 1e-4, 1e-3, bg_nom, ba_nom, grav);

    const std::size_t K = 100;
    const double dt = 0.01;
    std::vector<double> gyros(3 * K), accels(3 * K), dts(K, dt);
    for (std::size_t k = 0; k < K; ++k) {
        const double t = static_cast<double>(k) * dt;
        gyros[3 * k + 0] = 0.25 * std::cos(t) + bg_nom[0];
        gyros[3 * k + 1] = -0.18 * std::sin(t) + bg_nom[1];
        gyros[3 * k + 2] = 0.30 + bg_nom[2];
        accels[3 * k + 0] = 0.4 * std::sin(2.0 * t) + ba_nom[0];
        accels[3 * k + 1] = -0.3 * std::cos(2.0 * t) + ba_nom[1];
        accels[3 * k + 2] = 9.81 + 0.2 * std::sin(t) + ba_nom[2];
    }
    imu.integrate_batch(gyros.data(), accels.data(), dts.data(), K);
    check(std::abs(imu.dt_sum() - 1.0) < 1e-12, "dt_sum mismatch");

    // Check covariance symmetry & PSD via symmetric eigendecomposition
    const auto& P = imu.covariance();
    for (std::size_t r = 0; r < 9; ++r) {
        for (std::size_t c = 0; c < 9; ++c) {
            check(std::abs(P[r * 9 + c] - P[c * 9 + r]) < 1e-14, "IMU covariance not symmetric");
        }
    }
    double evals[9]{}, evecs[81]{};
    check(slimcv::linalg::eigh(P.data(), 9, evals, evecs, true), "eigh failed on IMU covariance");
    for (int i = 0; i < 9; ++i) {
        check(evals[i] > 0.0, "IMU covariance not strictly positive definite after 100 steps");
    }

    // Predict & residual zero check
    const double w_i[3] = {0.1, -0.2, 0.3};
    double R_i[9]{};
    slimcv::lie::so3_exp(w_i, R_i);
    const double p_i[3] = {1.0, -0.5, 0.2};
    const double v_i[3] = {0.5, 0.2, -0.1};
    const auto st0 = imu.predict(R_i, p_i, v_i);
    const auto res0 = imu.residual(R_i, p_i, v_i, st0.R.data(), st0.p.data(), st0.v.data());
    for (double x : res0) {
        check(std::abs(x) < 1e-12, "predict/residual consistency failed");
    }

    // First-order bias shift check
    const double dbg[3] = {0.002, -0.0015, 0.001};
    const double dba[3] = {0.01, -0.008, 0.006};
    const double bg_pert[3] = {bg_nom[0] + dbg[0], bg_nom[1] + dbg[1], bg_nom[2] + dbg[2]};
    const double ba_pert[3] = {ba_nom[0] + dba[0], ba_nom[1] + dba[1], ba_nom[2] + dba[2]};
    slimcv::calib3d::ImuPreintegrator imu_pert(0.01, 0.1, 1e-4, 1e-3, bg_pert, ba_pert, grav);
    imu_pert.integrate_batch(gyros.data(), accels.data(), dts.data(), K);

    const auto st_exact = imu_pert.predict(R_i, p_i, v_i);
    const auto st_lin = imu.predict(R_i, p_i, v_i, dbg, dba);
    check(rot_err_rad(st_exact.R.data(), st_lin.R.data()) < 1e-5,
          "first-order gyro bias rotation update inaccurate");
    for (int i = 0; i < 3; ++i) {
        check(std::abs(st_exact.v[static_cast<std::size_t>(i)] -
                       st_lin.v[static_cast<std::size_t>(i)]) < 2e-5,
              "first-order bias velocity update inaccurate");
        check(std::abs(st_exact.p[static_cast<std::size_t>(i)] -
                       st_lin.p[static_cast<std::size_t>(i)]) < 2e-5,
              "first-order bias position update inaccurate");
    }

    imu.reset();
    check(imu.dt_sum() == 0.0, "reset did not clear dt_sum");
    std::cout << "[PASS] ImuPreintegrator covariance PSD & first-order bias shift\n";
}

void test_reconstruct_sfm() {
    const double K[9] = {600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0};
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> ux(-1.4, 1.4), uy(-1.0, 1.0), uz(3.5, 6.0);

    const std::size_t n_pts = 45;
    std::vector<double> pts3d(3 * n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        pts3d[3 * i + 0] = ux(rng);
        pts3d[3 * i + 1] = uy(rng);
        pts3d[3 * i + 2] = uz(rng);
    }

    const std::size_t n_views = 5;
    std::vector<std::array<double, 9>> R_gt(n_views);
    std::vector<std::array<double, 3>> t_gt(n_views);
    std::vector<std::vector<double>> kps(n_views, std::vector<double>(2 * n_pts));
    std::vector<const double*> kp_ptrs(n_views);
    std::vector<std::size_t> kp_counts(n_views, n_pts);

    for (std::size_t v = 0; v < n_views; ++v) {
        const double ang = 0.14 * (static_cast<double>(v) - 2.0);
        const double rvec[3] = {0.03 * static_cast<double>(v), ang, -0.02 * static_cast<double>(v)};
        slimcv::lie::so3_exp(rvec, R_gt[v].data());
        // Camera positions roughly along X arc looking at Z ~ 4.5
        const double C[3] = {0.65 * static_cast<double>(v), 0.1 * std::sin(static_cast<double>(v)), 0.0};
        for (int r = 0; r < 3; ++r) {
            t_gt[v][static_cast<std::size_t>(r)] =
                -(R_gt[v][3 * r] * C[0] + R_gt[v][3 * r + 1] * C[1] + R_gt[v][3 * r + 2] * C[2]);
        }
        std::span<const double> empty_d;
        slimcv::calib3d::project_points(
            pts3d.data(), n_pts, R_gt[v].data(), t_gt[v].data(), K, empty_d,
            slimcv::calib3d::DistortionModel::pinhole, kps[v].data());
        kp_ptrs[v] = kps[v].data();
    }

    std::vector<slimcv::calib3d::PairwiseMatch> pairs;
    for (std::size_t i = 0; i < n_views; ++i) {
        for (std::size_t j = i + 1; j < n_views; ++j) {
            slimcv::calib3d::PairwiseMatch pm;
            pm.view_i = i;
            pm.view_j = j;
            for (std::size_t k = 0; k < n_pts; ++k) {
                pm.matches.push_back(static_cast<std::int64_t>(k));
                pm.matches.push_back(static_cast<std::int64_t>(k));
            }
            pairs.push_back(std::move(pm));
        }
    }

    const auto sfm = slimcv::calib3d::reconstruct_sfm(K, kp_ptrs, kp_counts, pairs, 3.0, 12, 30);
    check(sfm.registered_views.size() == n_views, "SfM did not register all 5 views");
    check(sfm.points3d.size() / 3 >= 40, "SfM reconstructed too few 3D points");
    check(sfm.reproj_rmse < 0.5, "SfM reproj_rmse >= 0.5 px");
    std::cout << "[PASS] reconstruct_sfm (views=" << sfm.registered_views.size()
              << ", pts=" << (sfm.points3d.size() / 3)
              << ", rmse=" << sfm.reproj_rmse << " px)\n";
}

void test_direct_align_se3() {
    const std::size_t H = 120, W = 160;
    const double K[9] = {150.0, 0.0, 80.0, 0.0, 150.0, 60.0, 0.0, 0.0, 1.0};

    // Analytic textured wavy surface: z_w(x, y) = 2.0 + 0.3 * sin(1.4*x)*cos(1.1*y)
    auto surface_z = [](double x, double y) -> double {
        return 2.0 + 0.30 * std::sin(1.4 * x) * std::cos(1.1 * y);
    };
    auto surface_intensity = [](double x, double y) -> double {
        return 0.5 + 0.22 * std::sin(4.2 * x) * std::cos(3.6 * y) +
               0.18 * std::cos(6.5 * x + 4.8 * y) +
               0.08 * std::sin(9.0 * x - 7.0 * y);
    };

    auto render_rgbd = [&](const double T_cw[16],
                           std::vector<double>& gray,
                           std::vector<double>& depth) {
        gray.resize(H * W);
        depth.resize(H * W);
        // Camera center in world: C = -R^T * t, ray in world: dir = R^T * d_cam
        const double R[9] = {
            T_cw[0], T_cw[1], T_cw[2],
            T_cw[4], T_cw[5], T_cw[6],
            T_cw[8], T_cw[9], T_cw[10]
        };
        const double t[3] = {T_cw[3], T_cw[7], T_cw[11]};
        const double C[3] = {
            -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
            -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
            -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])
        };

        for (std::size_t v = 0; v < H; ++v) {
            for (std::size_t u = 0; u < W; ++u) {
                const double xc = (static_cast<double>(u) - K[2]) / K[0];
                const double yc = (static_cast<double>(v) - K[5]) / K[4];
                const double dir[3] = {
                    R[0] * xc + R[3] * yc + R[6],
                    R[1] * xc + R[4] * yc + R[7],
                    R[2] * xc + R[5] * yc + R[8]
                };
                // Bisection for s such that C_z + s*dir_z == surface_z(C_x + s*dir_x, C_y + s*dir_y)
                double lo = 0.2, hi = 5.0;
                for (int it = 0; it < 40; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double xw = C[0] + mid * dir[0];
                    const double yw = C[1] + mid * dir[1];
                    const double zw = C[2] + mid * dir[2];
                    if (zw < surface_z(xw, yw)) lo = mid;
                    else hi = mid;
                }
                const double s = 0.5 * (lo + hi);
                const double xw = C[0] + s * dir[0];
                const double yw = C[1] + s * dir[1];
                // Depth in camera frame is s (since d_cam_z == 1.0)
                depth[v * W + u] = s;
                gray[v * W + u] = surface_intensity(xw, yw);
            }
        }
    };

    const double T0[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    const double xi_gt[6] = {0.035, -0.025, 0.04, 0.015, -0.02, 0.018};
    double T_gt[16]{};
    slimcv::lie::se3_exp(xi_gt, T_gt);

    std::vector<double> gray0, depth0, gray1, depth1;
    render_rgbd(T0, gray0, depth0);
    render_rgbd(T_gt, gray1, depth1);

    const auto res = slimcv::calib3d::direct_align_se3(
        gray0.data(), depth0.data(), gray1.data(), depth1.data(), H, W, K, nullptr, 25);

    const double R_est[9] = {
        res.T_01[0], res.T_01[1], res.T_01[2],
        res.T_01[4], res.T_01[5], res.T_01[6],
        res.T_01[8], res.T_01[9], res.T_01[10]
    };
    const double R_gt[9] = {
        T_gt[0], T_gt[1], T_gt[2],
        T_gt[4], T_gt[5], T_gt[6],
        T_gt[8], T_gt[9], T_gt[10]
    };
    const double r_err_deg = rot_err_rad(R_est, R_gt) * (180.0 / 3.14159265358979323846);
    const double t_err = std::sqrt(
        (res.T_01[3] - T_gt[3]) * (res.T_01[3] - T_gt[3]) +
        (res.T_01[7] - T_gt[7]) * (res.T_01[7] - T_gt[7]) +
        (res.T_01[11] - T_gt[11]) * (res.T_01[11] - T_gt[11]));

    check(res.valid_pixels > 5000, "direct_align_se3 too few valid pixels");
    check(t_err < 1e-3, "direct_align_se3 translation error >= 1 mm");
    check(r_err_deg < 0.2, "direct_align_se3 rotation error >= 0.2 deg");
    std::cout << "[PASS] direct_align_se3 (t_err=" << (t_err * 1000.0) << " mm, r_err="
              << r_err_deg << " deg, rmse=" << res.rmse << ")\n";
}

}  // namespace

int main() {
    try {
        test_fisheye_project_undistort_calibrate();
        test_calibrate_stereo();
        test_imu_preintegrator();
        test_reconstruct_sfm();
        test_direct_align_se3();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
