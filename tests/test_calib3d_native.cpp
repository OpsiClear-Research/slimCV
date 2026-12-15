#include "slimcv/calib3d.hpp"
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
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAILED: " << msg << "\n";
        std::exit(1);
    }
}

double max_abs_diff(const double* a, const double* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

double rotation_angle_error(const double R1[9], const double R2[9]) {
    // R1^T * R2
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

void test_project_and_undistort_pinhole() {
    const double K[9] = {
        800.0, 0.0, 320.0,
        0.0, 810.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double rvec[3] = {0.15, -0.25, 0.35};
    const double tvec[3] = {0.2, -0.1, 3.5};
    const std::vector<double> dist = {-0.22, 0.06, 0.002, -0.0015, 0.01};

    std::vector<double> pts3d;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -2; j <= 2; ++j) {
            pts3d.push_back(0.25 * i);
            pts3d.push_back(0.25 * j);
            pts3d.push_back(0.1 * ((i + j) % 3));
        }
    }
    const std::size_t n = pts3d.size() / 3;
    std::vector<double> pts2d(2 * n);
    std::vector<double> jac(2 * n * (10 + dist.size()));

    require(slimcv::calib3d::project_points_rvec(
        pts3d.data(), n, rvec, tvec, K, dist,
        slimcv::calib3d::DistortionModel::pinhole, pts2d.data(), jac.data()),
        "project_points_rvec pinhole failed");

    // Verify analytic Jacobian against central finite differences
    const double eps = 1e-6;
    const std::size_t jac_cols = 10 + dist.size();
    std::vector<double> params = {
        rvec[0], rvec[1], rvec[2],
        tvec[0], tvec[1], tvec[2],
        K[0], K[4], K[2], K[5]
    };
    params.insert(params.end(), dist.begin(), dist.end());

    double max_jac_err = 0.0;
    for (std::size_t c = 0; c < jac_cols; ++c) {
        std::vector<double> pp = params, pm = params;
        pp[c] += eps;
        pm[c] -= eps;
        const double Kp[9] = {pp[6], 0.0, pp[8], 0.0, pp[7], pp[9], 0.0, 0.0, 1.0};
        const double Km[9] = {pm[6], 0.0, pm[8], 0.0, pm[7], pm[9], 0.0, 0.0, 1.0};
        std::vector<double> uv_p(2 * n), uv_m(2 * n);
        slimcv::calib3d::project_points_rvec(
            pts3d.data(), n, &pp[0], &pp[3], Kp,
            std::span<const double>(pp.data() + 10, dist.size()),
            slimcv::calib3d::DistortionModel::pinhole, uv_p.data());
        slimcv::calib3d::project_points_rvec(
            pts3d.data(), n, &pm[0], &pm[3], Km,
            std::span<const double>(pm.data() + 10, dist.size()),
            slimcv::calib3d::DistortionModel::pinhole, uv_m.data());
        for (std::size_t r = 0; r < 2 * n; ++r) {
            const double fd = (uv_p[r] - uv_m[r]) / (2.0 * eps);
            max_jac_err = std::max(max_jac_err, std::abs(jac[r * jac_cols + c] - fd));
        }
    }
    require(max_jac_err < 1e-6, "pinhole analytic Jacobian mismatch");

    // Undistort round-trip with P = K
    std::vector<double> undist_px(2 * n);
    require(slimcv::calib3d::undistort_points(
        pts2d.data(), n, K, dist, slimcv::calib3d::DistortionModel::pinhole,
        undist_px.data(), nullptr, K, 20, 1e-13),
        "undistort_points pinhole failed");

    std::vector<double> zero_dist;
    std::vector<double> ideal_px(2 * n);
    slimcv::calib3d::project_points_rvec(
        pts3d.data(), n, rvec, tvec, K, zero_dist,
        slimcv::calib3d::DistortionModel::pinhole, ideal_px.data());
    require(max_abs_diff(undist_px.data(), ideal_px.data(), 2 * n) < 1e-8,
            "pinhole undistort round-trip accuracy");
}

void test_project_and_undistort_fisheye() {
    const double K[9] = {
        450.0, 0.0, 320.0,
        0.0, 455.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double rvec[3] = {-0.2, 0.3, -0.1};
    const double tvec[3] = {0.1, 0.2, 2.5};
    const std::vector<double> dist = {0.05, -0.02, 0.005, -0.001};

    std::vector<double> pts3d;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            pts3d.push_back(0.35 * i);
            pts3d.push_back(0.35 * j);
            pts3d.push_back(0.05 * i);
        }
    }
    const std::size_t n = pts3d.size() / 3;
    std::vector<double> pts2d(2 * n);
    std::vector<double> jac(2 * n * 14);
    require(slimcv::calib3d::project_points_rvec(
        pts3d.data(), n, rvec, tvec, K, dist,
        slimcv::calib3d::DistortionModel::fisheye, pts2d.data(), jac.data()),
        "project_points_rvec fisheye failed");

    // Verify fisheye Jacobian against FD
    const double eps = 1e-6;
    std::vector<double> params = {
        rvec[0], rvec[1], rvec[2],
        tvec[0], tvec[1], tvec[2],
        K[0], K[4], K[2], K[5],
        dist[0], dist[1], dist[2], dist[3]
    };
    double max_jac_err = 0.0;
    for (std::size_t c = 0; c < 14; ++c) {
        auto pp = params, pm = params;
        pp[c] += eps; pm[c] -= eps;
        const double Kp[9] = {pp[6], 0.0, pp[8], 0.0, pp[7], pp[9], 0.0, 0.0, 1.0};
        const double Km[9] = {pm[6], 0.0, pm[8], 0.0, pm[7], pm[9], 0.0, 0.0, 1.0};
        std::vector<double> uv_p(2 * n), uv_m(2 * n);
        slimcv::calib3d::project_points_rvec(
            pts3d.data(), n, &pp[0], &pp[3], Kp,
            std::span<const double>(pp.data() + 10, 4),
            slimcv::calib3d::DistortionModel::fisheye, uv_p.data());
        slimcv::calib3d::project_points_rvec(
            pts3d.data(), n, &pm[0], &pm[3], Km,
            std::span<const double>(pm.data() + 10, 4),
            slimcv::calib3d::DistortionModel::fisheye, uv_m.data());
        for (std::size_t r = 0; r < 2 * n; ++r) {
            const double fd = (uv_p[r] - uv_m[r]) / (2.0 * eps);
            max_jac_err = std::max(max_jac_err, std::abs(jac[r * 14 + c] - fd));
        }
    }
    require(max_jac_err < 1e-6, "fisheye analytic Jacobian mismatch");

    std::vector<double> undist_px(2 * n), ideal_px(2 * n), zero_dist;
    require(slimcv::calib3d::undistort_points(
        pts2d.data(), n, K, dist, slimcv::calib3d::DistortionModel::fisheye,
        undist_px.data(), nullptr, K, 20, 1e-13),
        "undistort_points fisheye failed");
    slimcv::calib3d::project_points_rvec(
        pts3d.data(), n, rvec, tvec, K, zero_dist,
        slimcv::calib3d::DistortionModel::pinhole, ideal_px.data());
    require(max_abs_diff(undist_px.data(), ideal_px.data(), 2 * n) < 1e-8,
            "fisheye undistort round-trip accuracy");
}

void test_undistort_map_and_image() {
    const std::size_t H = 64, W = 80;
    const double K[9] = {
        90.0, 0.0, 40.0,
        0.0, 90.0, 32.0,
        0.0, 0.0, 1.0
    };
    const std::vector<double> dist = {-0.15, 0.04, 0.0, 0.0};
    std::vector<double> my(H * W), mx(H * W);
    require(slimcv::calib3d::init_undistort_rectify_map(
        K, dist, slimcv::calib3d::DistortionModel::pinhole, nullptr, K, H, W, my.data(), mx.data()),
        "init_undistort_rectify_map failed");

    // Check center pixel maps to itself
    require(std::abs(mx[32 * W + 40] - 40.0) < 1e-12 && std::abs(my[32 * W + 40] - 32.0) < 1e-12,
            "center pixel undistort map mismatch");

    std::vector<float> src(H * W, 0.0f), dst(H * W, 0.0f);
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            src[r * W + c] = static_cast<float>(r + c);
        }
    }
    require(slimcv::calib3d::undistort_image(
        src.data(), dst.data(), slimcv::PixelType::float32, H, W, 1, K, dist),
        "undistort_image failed");
    require(std::abs(dst[32 * W + 40] - src[32 * W + 40]) < 1e-4f,
            "undistort_image center pixel intensity mismatch");
}

void test_calibrate_camera_pinhole_and_fisheye() {
    std::vector<double> board;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 8; ++c) {
            board.push_back(0.05 * c);
            board.push_back(0.05 * r);
            board.push_back(0.0);
        }
    }
    const std::size_t n_pts = board.size() / 3;

    const double K_true[9] = {
        720.0, 0.0, 325.0,
        0.0, 715.0, 238.0,
        0.0, 0.0, 1.0
    };
    const std::vector<double> dist_true = {-0.18, 0.07, 0.0012, -0.0009};

    const std::vector<std::array<double, 3>> rvecs_true = {
        { 0.20, -0.15,  0.08},
        {-0.25,  0.18, -0.12},
        { 0.12,  0.28,  0.30},
        {-0.18, -0.22,  0.15},
        { 0.30,  0.05, -0.25}
    };
    const std::vector<std::array<double, 3>> tvecs_true = {
        {-0.15, -0.10, 0.85},
        {-0.10, -0.12, 0.95},
        {-0.20, -0.08, 1.05},
        {-0.12, -0.14, 0.90},
        {-0.18, -0.09, 1.10}
    };

    const std::size_t n_views = rvecs_true.size();
    std::vector<std::vector<double>> img_views(n_views, std::vector<double>(2 * n_pts));
    std::vector<const double*> obj_ptrs(n_views, board.data());
    std::vector<const double*> img_ptrs(n_views);
    std::vector<std::size_t> counts(n_views, n_pts);

    for (std::size_t v = 0; v < n_views; ++v) {
        slimcv::calib3d::project_points_rvec(
            board.data(), n_pts, rvecs_true[v].data(), tvecs_true[v].data(),
            K_true, dist_true, slimcv::calib3d::DistortionModel::pinhole,
            img_views[v].data());
        img_ptrs[v] = img_views[v].data();
    }

    slimcv::calib3d::CalibrateOptions copts;
    copts.model = slimcv::calib3d::DistortionModel::pinhole;
    copts.n_dist = 4;
    copts.fix_skew = true;
    copts.max_iters = 100;

    const auto res = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, copts);
    require(res.converged, "calibrate_camera pinhole did not converge");
    require(res.rms < 1e-8, "calibrate_camera pinhole RMS too high");
    require(std::abs(res.camera_matrix[0] - K_true[0]) < 1e-6, "fx recovery error");
    require(std::abs(res.camera_matrix[4] - K_true[4]) < 1e-6, "fy recovery error");
    require(std::abs(res.camera_matrix[2] - K_true[2]) < 1e-6, "cx recovery error");
    require(std::abs(res.camera_matrix[5] - K_true[5]) < 1e-6, "cy recovery error");
    for (int k = 0; k < 4; ++k) {
        require(std::abs(res.dist_coeffs[k] - dist_true[k]) < 1e-6, "dist coeff recovery error");
    }
    for (std::size_t v = 0; v < n_views; ++v) {
        double R_est[9], R_gt[9];
        slimcv::lie::so3_exp(res.rvecs[v].data(), R_est);
        slimcv::lie::so3_exp(rvecs_true[v].data(), R_gt);
        require(rotation_angle_error(R_est, R_gt) < 1e-7, "calibrated pose angle error");
        require(max_abs_diff(res.tvecs[v].data(), tvecs_true[v].data(), 3) < 1e-7, "calibrated tvec error");
    }

    // Also test fisheye calibration
    const std::vector<double> fdist_true = {0.04, -0.015, 0.003, -0.0005};
    for (std::size_t v = 0; v < n_views; ++v) {
        slimcv::calib3d::project_points_rvec(
            board.data(), n_pts, rvecs_true[v].data(), tvecs_true[v].data(),
            K_true, fdist_true, slimcv::calib3d::DistortionModel::fisheye,
            img_views[v].data());
    }
    copts.model = slimcv::calib3d::DistortionModel::fisheye;
    copts.n_dist = 4;
    const auto fres = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, copts);
    require(fres.converged && fres.rms < 1e-7, "calibrate_camera fisheye failed");
    require(std::abs(fres.camera_matrix[0] - K_true[0]) < 1e-5, "fisheye fx error");

    const double square[] = {0, 0, 0, 0.25, 0, 0, 0.25, 0.25, 0, 0, 0.25, 0};
    copts.model = slimcv::calib3d::DistortionModel::pinhole;
    for (std::size_t v = 0; v < n_views; ++v) {
        obj_ptrs[v] = square;
        counts[v] = 4;
        require(slimcv::calib3d::project_points_rvec(
            square, 4, rvecs_true[v].data(), tvecs_true[v].data(), K_true, {}, copts.model,
            img_views[v].data()), "square projection failed");
    }
    const auto minimal = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, copts);
    require(minimal.converged && minimal.rms < 1e-8, "four-point calibration failed");
    require(max_abs_diff(minimal.camera_matrix.data(), K_true, 9) < 1e-6, "four-point intrinsics error");
    require(minimal.rvecs.size() == n_views && minimal.tvecs.size() == n_views, "incomplete square poses");
    for (std::size_t v = 0; v < n_views; ++v) {
        require(max_abs_diff(minimal.rvecs[v].data(), rvecs_true[v].data(), 3) < 1e-7, "square rotation error");
        require(max_abs_diff(minimal.tvecs[v].data(), tvecs_true[v].data(), 3) < 1e-7, "square translation error");
    }

    const double line[] = {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0};
    obj_ptrs.back() = line;
    const auto invalid = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, copts);
    require(!invalid.converged && invalid.rvecs.empty() && invalid.tvecs.empty(), "accepted collinear corners");
}

void test_essential_5pt_and_recover_pose() {
    const double rvec_gt[3] = {0.12, -0.28, 0.15};
    double R_gt[9];
    slimcv::lie::so3_exp(rvec_gt, R_gt);
    const double t_raw[3] = {0.4, -0.15, 0.2};
    const double tn = std::sqrt(t_raw[0] * t_raw[0] + t_raw[1] * t_raw[1] + t_raw[2] * t_raw[2]);
    const double t_gt[3] = {t_raw[0] / tn, t_raw[1] / tn, t_raw[2] / tn};

    const double tx[9] = {
         0.0,     -t_gt[2],  t_gt[1],
         t_gt[2],  0.0,     -t_gt[0],
        -t_gt[1],  t_gt[0],  0.0
    };
    double E_gt[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            E_gt[3 * r + c] = tx[3 * r] * R_gt[c] + tx[3 * r + 1] * R_gt[3 + c] + tx[3 * r + 2] * R_gt[6 + c];
        }
    }

    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u_xy(-1.5, 1.5), u_z(2.5, 6.0);
    const std::size_t n = 40;
    std::vector<double> pts1(2 * n), pts2(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double X = u_xy(rng), Y = u_xy(rng), Z = u_z(rng);
        pts1[2 * i] = X / Z;
        pts1[2 * i + 1] = Y / Z;
        const double X2 = R_gt[0] * X + R_gt[1] * Y + R_gt[2] * Z + t_gt[0];
        const double Y2 = R_gt[3] * X + R_gt[4] * Y + R_gt[5] * Z + t_gt[1];
        const double Z2 = R_gt[6] * X + R_gt[7] * Y + R_gt[8] * Z + t_gt[2];
        pts2[2 * i] = X2 / Z2;
        pts2[2 * i + 1] = Y2 / Z2;
    }

    // Test minimal 5-pt solver directly on first 5 points
    const auto cands = slimcv::calib3d::essential_5pt_minimal(pts1.data(), pts2.data());
    require(!cands.empty() && cands.size() <= 10, "essential_5pt_minimal count invalid");

    // Check every candidate satisfies s0/s1 == 1.0 and s2 == 0.0, and one matches E_gt
    double min_epi_err = 1e9;
    for (const auto& E : cands) {
        double U[9], S[3], Vt[9];
        require(slimcv::linalg::svd(E.data(), 3, 3, U, S, Vt, true), "svd E failed");
        require(std::abs(S[0] / S[1] - 1.0) < 1e-12, "E singular values s0/s1 != 1");
        require(std::abs(S[2]) < 1e-12, "E singular value s2 != 0");
        double err = 0.0;
        for (std::size_t i = 5; i < 12; ++i) {
            const double x = pts1[2 * i], y = pts1[2 * i + 1];
            const double u = pts2[2 * i], v = pts2[2 * i + 1];
            const double val = u * (E[0] * x + E[1] * y + E[2]) +
                               v * (E[3] * x + E[4] * y + E[5]) +
                               (E[6] * x + E[7] * y + E[8]);
            err += std::abs(val);
        }
        min_epi_err = std::min(min_epi_err, err);
    }
    require(min_epi_err < 1e-9, "5-pt essential did not recover true E among candidates");

    // Inject outliers and run full USAC 5-pt loop
    for (std::size_t i = 32; i < n; ++i) {
        pts2[2 * i] += 0.6;
        pts2[2 * i + 1] -= 0.5;
    }
    slimcv::UsacOptions opt;
    opt.threshold = 1e-3;
    const auto eres = slimcv::calib3d::find_essential_matrix_5pt(pts1.data(), pts2.data(), n, nullptr, nullptr, opt);
    require(eres.success && eres.inlier_count == 32, "find_essential_matrix_5pt outlier rejection failed");

    double U[9], S[3], Vt[9];
    slimcv::linalg::svd(eres.model.data(), 3, 3, U, S, Vt, true);
    require(std::abs(S[0] / S[1] - 1.0) < 1e-12 && std::abs(S[2]) < 1e-12, "USAC E manifold failed");

    const auto rpose = slimcv::calib3d::recover_pose(
        eres.model.data(), pts1.data(), pts2.data(), n, nullptr, nullptr, eres.inliers.data());
    require(rpose.success && rpose.inlier_count == 32, "recover_pose inlier count failed");
    require(rotation_angle_error(rpose.R.data(), R_gt) < 1e-7, "recover_pose R error");
    require(max_abs_diff(rpose.t.data(), t_gt, 3) < 1e-7, "recover_pose t error");
}

void test_fundamental_7pt() {
    const double K1[9] = {600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0};
    const double K2[9] = {650.0, 0.0, 310.0, 0.0, 650.0, 250.0, 0.0, 0.0, 1.0};
    const double rvec[3] = {0.1, 0.25, -0.12};
    const double tvec[3] = {0.5, -0.1, 0.15};
    double zero_r[3]{0.0, 0.0, 0.0}, zero_t[3]{0.0, 0.0, 0.0};

    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> u_xy(-1.5, 1.5), u_z(3.0, 7.0);
    const std::size_t n = 30;
    std::vector<double> pts3d(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        pts3d[3 * i + 0] = u_xy(rng);
        pts3d[3 * i + 1] = u_xy(rng);
        pts3d[3 * i + 2] = u_z(rng);
    }
    std::vector<double> pts1(2 * n), pts2(2 * n), empty_dist;
    slimcv::calib3d::project_points_rvec(pts3d.data(), n, zero_r, zero_t, K1, empty_dist,
                                         slimcv::calib3d::DistortionModel::pinhole, pts1.data());
    slimcv::calib3d::project_points_rvec(pts3d.data(), n, rvec, tvec, K2, empty_dist,
                                         slimcv::calib3d::DistortionModel::pinhole, pts2.data());

    const auto cands = slimcv::calib3d::fundamental_7pt_minimal(pts1.data(), pts2.data());
    require(!cands.empty() && cands.size() <= 3, "fundamental_7pt_minimal count invalid");

    slimcv::UsacOptions opt;
    opt.threshold = 1.0;
    const auto fres = slimcv::calib3d::find_fundamental_matrix_7pt(pts1.data(), pts2.data(), n, opt);
    require(fres.success && fres.inlier_count == n, "find_fundamental_matrix_7pt failed");
    double det_f = 0.0;
    slimcv::linalg::det(fres.model.data(), 3, det_f);
    require(std::abs(det_f) < 1e-10, "fundamental matrix rank-2 check failed");
}

void test_pnp_p3p_and_sqpnp() {
    const double K[9] = {
        700.0, 0.0, 320.0,
        0.0, 700.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double rvec_gt[3] = {0.22, -0.35, 0.18};
    double R_gt[9];
    slimcv::lie::so3_exp(rvec_gt, R_gt);
    const double t_gt[3] = {-0.3, 0.25, 4.2};

    std::mt19937_64 rng(999);
    std::uniform_real_distribution<double> u_xy(-1.5, 1.5), u_z(-0.8, 0.8);
    const std::size_t n = 25;
    std::vector<double> obj(3 * n), img(2 * n), empty_dist;
    for (std::size_t i = 0; i < n; ++i) {
        obj[3 * i + 0] = u_xy(rng);
        obj[3 * i + 1] = u_xy(rng);
        obj[3 * i + 2] = u_z(rng);
    }
    slimcv::calib3d::project_points(obj.data(), n, R_gt, t_gt, K, empty_dist,
                                    slimcv::calib3d::DistortionModel::pinhole, img.data());

    // SQPnP on general 3D points
    const auto sq_res = slimcv::calib3d::solve_pnp_sqpnp(obj.data(), img.data(), n, K);
    require(sq_res.success, "SQPnP 3D failed");
    require(rotation_angle_error(sq_res.R.data(), R_gt) < 1e-8, "SQPnP rotation error");
    require(max_abs_diff(sq_res.tvec.data(), t_gt, 3) < 1e-8, "SQPnP translation error");

    // SQPnP on planar 3D points (Z = 0)
    std::vector<double> obj_planar = obj;
    for (std::size_t i = 0; i < n; ++i) obj_planar[3 * i + 2] = 0.0;
    std::vector<double> img_planar(2 * n);
    slimcv::calib3d::project_points(obj_planar.data(), n, R_gt, t_gt, K, empty_dist,
                                    slimcv::calib3d::DistortionModel::pinhole, img_planar.data());
    const auto sq_pl = slimcv::calib3d::solve_pnp_sqpnp(obj_planar.data(), img_planar.data(), n, K);
    require(sq_pl.success, "SQPnP planar failed");
    require(rotation_angle_error(sq_pl.R.data(), R_gt) < 1e-7, "SQPnP planar rotation error");
    require(max_abs_diff(sq_pl.tvec.data(), t_gt, 3) < 1e-7, "SQPnP planar translation error");

    // P3P minimal on 3 points
    const auto p3p_cands = slimcv::calib3d::pnp_p3p_minimal(obj.data(), img.data(), K);
    require(!p3p_cands.empty() && p3p_cands.size() <= 4, "pnp_p3p_minimal failed");
    double best_p3p_ang = 1e9;
    for (const auto& cand : p3p_cands) {
        best_p3p_ang = std::min(best_p3p_ang, rotation_angle_error(cand.R.data(), R_gt));
    }
    require(best_p3p_ang < 1e-8, "pnp_p3p_minimal did not recover true pose");

    // P3P + USAC with outliers
    std::vector<double> img_noisy = img;
    for (std::size_t i = 20; i < n; ++i) {
        img_noisy[2 * i] += 80.0;
        img_noisy[2 * i + 1] -= 60.0;
    }
    slimcv::UsacOptions opt;
    opt.threshold = 2.0;
    const auto p3p_res = slimcv::calib3d::solve_pnp_p3p(
        obj.data(), img_noisy.data(), n, K, empty_dist,
        slimcv::calib3d::DistortionModel::pinhole, true, opt);
    require(p3p_res.success && p3p_res.inlier_count == 20, "solve_pnp_p3p USAC outlier rejection failed");
    require(rotation_angle_error(p3p_res.R.data(), R_gt) < 1e-7, "solve_pnp_p3p USAC R error");
    require(max_abs_diff(p3p_res.tvec.data(), t_gt, 3) < 1e-7, "solve_pnp_p3p USAC t error");
}

void test_triangulation() {
    const double K[9] = {
        600.0, 0.0, 320.0,
        0.0, 600.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double P1[12] = {
        600.0, 0.0, 320.0, 0.0,
        0.0, 600.0, 240.0, 0.0,
        0.0, 0.0, 1.0, 0.0
    };
    const double rvec2[3] = {0.05, -0.3, 0.08};
    double R2[9];
    slimcv::lie::so3_exp(rvec2, R2);
    const double t2[3] = {0.8, -0.1, 0.2};
    double P2[12]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            P2[4 * r + c] = K[3 * r] * R2[c] + K[3 * r + 1] * R2[3 + c] + K[3 * r + 2] * R2[6 + c];
        }
        P2[4 * r + 3] = K[3 * r] * t2[0] + K[3 * r + 1] * t2[1] + K[3 * r + 2] * t2[2];
    }

    std::mt19937_64 rng(555);
    std::uniform_real_distribution<double> u_xy(-1.2, 1.2), u_z(3.5, 8.0);
    const std::size_t n = 30;
    std::vector<double> pts3d(3 * n), pts1(2 * n), pts2(2 * n), empty_dist;
    for (std::size_t i = 0; i < n; ++i) {
        pts3d[3 * i + 0] = u_xy(rng);
        pts3d[3 * i + 1] = u_xy(rng);
        pts3d[3 * i + 2] = u_z(rng);
    }
    const double zero3[3]{0.0, 0.0, 0.0};
    slimcv::calib3d::project_points_rvec(pts3d.data(), n, zero3, zero3, K, empty_dist,
                                         slimcv::calib3d::DistortionModel::pinhole, pts1.data());
    slimcv::calib3d::project_points(pts3d.data(), n, R2, t2, K, empty_dist,
                                    slimcv::calib3d::DistortionModel::pinhole, pts2.data());

    std::vector<double> rec(3 * n);
    require(slimcv::calib3d::triangulate_points(P1, P2, pts1.data(), pts2.data(), n, rec.data()),
            "triangulate_points failed");
    require(max_abs_diff(rec.data(), pts3d.data(), 3 * n) < 1e-8, "2-view triangulation error");

    // Add pixel noise and check Lindstrom strictly beats or matches DLT reprojection error
    std::normal_distribution<double> noise(0.0, 1.0);
    std::vector<double> n1 = pts1, n2 = pts2;
    for (std::size_t i = 0; i < 2 * n; ++i) {
        n1[i] += noise(rng);
        n2[i] += noise(rng);
    }
    std::vector<double> rec_lind(3 * n), rec_dlt(3 * n);
    require(slimcv::calib3d::triangulate_points(P1, P2, n1.data(), n2.data(), n, rec_lind.data()),
            "triangulate_points noisy failed");
    std::vector<double> Ps2(24);
    std::copy_n(P1, 12, Ps2.data());
    std::copy_n(P2, 12, Ps2.data() + 12);
    std::vector<double> pts_2view(4 * n);
    std::copy_n(n1.data(), 2 * n, pts_2view.data());
    std::copy_n(n2.data(), 2 * n, pts_2view.data() + 2 * n);
    require(slimcv::calib3d::triangulate_points_nview(Ps2.data(), pts_2view.data(), 2, n, rec_dlt.data()),
            "triangulate_points_nview 2-view failed");

    auto total_reproj = [&](const std::vector<double>& X_all) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double* X = X_all.data() + 3 * i;
            for (const double* P : std::array<const double*, 2>{P1, P2}) {
                const double z = P[8] * X[0] + P[9] * X[1] + P[10] * X[2] + P[11];
                const double u = (P[0] * X[0] + P[1] * X[1] + P[2] * X[2] + P[3]) / z;
                const double v = (P[4] * X[0] + P[5] * X[1] + P[6] * X[2] + P[7]) / z;
                const double* obs = (P == P1) ? &n1[2 * i] : &n2[2 * i];
                sum += (u - obs[0]) * (u - obs[0]) + (v - obs[1]) * (v - obs[1]);
            }
        }
        return sum;
    };
    const double err_lind = total_reproj(rec_lind);
    const double err_dlt = total_reproj(rec_dlt);
    require(err_lind <= err_dlt + 1e-12, "Lindstrom reprojection error did not beat/match DLT");

    // 3-view triangulation check
    const double rvec3[3] = {-0.08, 0.25, -0.05};
    double R3[9];
    slimcv::lie::so3_exp(rvec3, R3);
    const double t3[3] = {-0.7, 0.2, 0.1};
    double P3[12]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            P3[4 * r + c] = K[3 * r] * R3[c] + K[3 * r + 1] * R3[3 + c] + K[3 * r + 2] * R3[6 + c];
        }
        P3[4 * r + 3] = K[3 * r] * t3[0] + K[3 * r + 1] * t3[1] + K[3 * r + 2] * t3[2];
    }
    std::vector<double> pts3(2 * n);
    slimcv::calib3d::project_points(pts3d.data(), n, R3, t3, K, empty_dist,
                                    slimcv::calib3d::DistortionModel::pinhole, pts3.data());

    std::vector<double> Ps3(36);
    std::copy_n(P1, 12, Ps3.data());
    std::copy_n(P2, 12, Ps3.data() + 12);
    std::copy_n(P3, 12, Ps3.data() + 24);
    std::vector<double> pts_3view(6 * n);
    std::copy_n(pts1.data(), 2 * n, pts_3view.data());
    std::copy_n(pts2.data(), 2 * n, pts_3view.data() + 2 * n);
    std::copy_n(pts3.data(), 2 * n, pts_3view.data() + 4 * n);

    std::vector<double> rec3(3 * n);
    require(slimcv::calib3d::triangulate_points_nview(Ps3.data(), pts_3view.data(), 3, n, rec3.data()),
            "triangulate_points_nview 3-view failed");
    require(max_abs_diff(rec3.data(), pts3d.data(), 3 * n) < 1e-8, "3-view triangulation error");
}

}  // namespace

int main() {
    test_project_and_undistort_pinhole();
    test_project_and_undistort_fisheye();
    test_undistort_map_and_image();
    test_calibrate_camera_pinhole_and_fisheye();
    test_essential_5pt_and_recover_pose();
    test_fundamental_7pt();
    test_pnp_p3p_and_sqpnp();
    test_triangulation();
    std::cout << "ALL CALIB3D NATIVE TESTS PASSED\n";
    return 0;
}
