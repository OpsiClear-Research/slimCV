#include "slimcv/calib3d_slam.hpp"
#include "slimcv/fiducials.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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

double rotation_angle_error(const double R1[9], const double R2[9]) {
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

void mat4_mul(const double A[16], const double B[16], double C[16]) {
    double out[16]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[4 * r + c] =
                A[4 * r + 0] * B[0 + c] +
                A[4 * r + 1] * B[4 + c] +
                A[4 * r + 2] * B[8 + c] +
                A[4 * r + 3] * B[12 + c];
        }
    }
    std::copy_n(out, 16, C);
}

void sim3_inv(const double T[16], double T_inv[16]) {
    double M[9] = {T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]};
    double det3 = 0.0;
    slimcv::linalg::det(M, 3, det3);
    const double s = std::cbrt(det3);
    const double inv_s2 = 1.0 / (s * s);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            T_inv[4 * r + c] = inv_s2 * M[3 * c + r];
        }
        T_inv[4 * r + 3] = -(T_inv[4 * r + 0] * T[3] +
                             T_inv[4 * r + 1] * T[7] +
                             T_inv[4 * r + 2] * T[11]);
    }
    T_inv[12] = 0.0; T_inv[13] = 0.0; T_inv[14] = 0.0; T_inv[15] = 1.0;
}

void test_sim3_exp_log() {
    const double cases[4][7] = {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.5, -0.3, 1.2, 1e-6, -2e-6, 1.5e-6, 1e-7},
        {1.0, -0.7, 0.4, 0.35, -0.45, 0.25, 0.35},
        {-0.8, 0.2, 1.1, 0.15, 0.85, -0.55, -0.42},
    };
    for (const auto& xi : cases) {
        double T[16]{}, xi2[7]{};
        slimcv::calib3d::sim3_exp(xi, T);
        slimcv::calib3d::sim3_log(T, xi2);
        for (int k = 0; k < 7; ++k) {
            require(std::abs(xi[k] - xi2[k]) < 1e-10, "sim3_exp/sim3_log roundtrip mismatch");
        }
    }
}

void test_pose_graph_se3_and_sim3() {
    const std::size_t n = 6;
    std::vector<double> true_se3(n * 16);
    for (std::size_t i = 0; i < n; ++i) {
        const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(n);
        const double xi[6] = {2.0 * std::cos(ang), 2.0 * std::sin(ang), 0.1 * static_cast<double>(i),
                              0.05 * std::sin(ang), -0.04 * std::cos(ang), ang * 0.25};
        slimcv::lie::se3_exp(xi, true_se3.data() + i * 16);
    }

    std::vector<int> edges;
    std::vector<double> rel_se3;
    auto add_se3_edge = [&](std::size_t i, std::size_t j) {
        double Ti_inv[16]{}, Tij[16]{};
        slimcv::lie::se3_inverse(true_se3.data() + i * 16, Ti_inv);
        mat4_mul(Ti_inv, true_se3.data() + j * 16, Tij);
        edges.push_back(static_cast<int>(i));
        edges.push_back(static_cast<int>(j));
        rel_se3.insert(rel_se3.end(), Tij, Tij + 16);
    };
    for (std::size_t i = 0; i + 1 < n; ++i) add_se3_edge(i, i + 1);
    add_se3_edge(n - 1, 0); // loop closure
    add_se3_edge(0, 3);     // cross-loop

    // Perturb initial poses (keep node 0 exact)
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 0.08);
    std::vector<double> init_se3 = true_se3;
    for (std::size_t i = 1; i < n; ++i) {
        double pert[6]{};
        for (int k = 0; k < 6; ++k) pert[k] = nd(rng);
        double dT[16]{};
        slimcv::lie::se3_exp(pert, dT);
        mat4_mul(true_se3.data() + i * 16, dT, init_se3.data() + i * 16);
    }

    slimcv::calib3d::PoseGraphOptions opts;
    opts.mode = slimcv::calib3d::PoseGraphMode::se3;
    opts.loss = slimcv::optimize::RobustLoss::trivial;
    opts.max_iters = 50;
    opts.tol = 1e-10;
    const auto res_se3 = slimcv::calib3d::optimize_pose_graph(
        n, init_se3.data(), edges.size() / 2, edges.data(), rel_se3.data(), nullptr, opts);

    require(res_se3.converged, "SE(3) pose graph did not converge");
    require(res_se3.final_cost < 1e-12, "SE(3) final cost not near zero");
    require(res_se3.final_cost < res_se3.initial_cost, "SE(3) cost did not decrease");
    for (std::size_t i = 0; i < n; ++i) {
        require(std::abs(res_se3.scales[i] - 1.0) < 1e-12, "SE(3) scale must be 1");
        for (int k = 0; k < 16; ++k) {
            require(std::abs(res_se3.poses[i * 16 + k] - true_se3[i * 16 + k]) < 1e-6,
                    "SE(3) optimized pose mismatch");
        }
    }

    // Add a corrupted outlier edge and verify Huber loss resists it
    std::vector<int> edges_out = edges;
    std::vector<double> rel_out = rel_se3;
    edges_out.push_back(1);
    edges_out.push_back(4);
    const double bad_xi[6] = {15.0, -10.0, 8.0, 0.8, -0.5, 0.7};
    double bad_rel[16]{};
    slimcv::lie::se3_exp(bad_xi, bad_rel);
    rel_out.insert(rel_out.end(), bad_rel, bad_rel + 16);

    opts.loss = slimcv::optimize::RobustLoss::cauchy;
    opts.f_scale = 0.2;
    const auto res_rob = slimcv::calib3d::optimize_pose_graph(
        n, true_se3.data(), edges_out.size() / 2, edges_out.data(), rel_out.data(), nullptr, opts);
    double max_t_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_t_err = std::max(max_t_err, std::abs(res_rob.poses[i * 16 + 3] - true_se3[i * 16 + 3]));
    }
    require(max_t_err < 0.05, "Robust loss failed to suppress outlier edge");

    // Sim(3) pose graph with scale drift
    std::vector<double> true_sim3(n * 16);
    std::vector<double> true_scales(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double sigma = 0.08 * static_cast<double>(i);
        true_scales[i] = std::exp(sigma);
        const double xi[7] = {0.8 * static_cast<double>(i), 0.3 * std::sin(static_cast<double>(i)),
                              -0.2, 0.05, -0.03, 0.1 * static_cast<double>(i), sigma};
        slimcv::calib3d::sim3_exp(xi, true_sim3.data() + i * 16);
    }

    std::vector<int> sim_edges;
    std::vector<double> rel_sim3;
    auto add_sim3_edge = [&](std::size_t i, std::size_t j) {
        double Ti_inv[16]{}, Tij[16]{};
        sim3_inv(true_sim3.data() + i * 16, Ti_inv);
        mat4_mul(Ti_inv, true_sim3.data() + j * 16, Tij);
        sim_edges.push_back(static_cast<int>(i));
        sim_edges.push_back(static_cast<int>(j));
        rel_sim3.insert(rel_sim3.end(), Tij, Tij + 16);
    };
    for (std::size_t i = 0; i + 1 < n; ++i) add_sim3_edge(i, i + 1);
    add_sim3_edge(n - 1, 0);
    add_sim3_edge(0, 3);

    std::vector<double> init_sim3 = true_sim3;
    for (std::size_t i = 1; i < n; ++i) {
        const double pert[7] = {0.08, -0.06, 0.05, 0.03, -0.02, 0.04, -0.09};
        double dT[16]{};
        slimcv::calib3d::sim3_exp(pert, dT);
        mat4_mul(true_sim3.data() + i * 16, dT, init_sim3.data() + i * 16);
    }

    slimcv::calib3d::PoseGraphOptions sim_opts;
    sim_opts.mode = slimcv::calib3d::PoseGraphMode::sim3;
    sim_opts.loss = slimcv::optimize::RobustLoss::trivial;
    sim_opts.max_iters = 60;
    sim_opts.tol = 1e-10;
    const auto res_sim = slimcv::calib3d::optimize_pose_graph(
        n, init_sim3.data(), sim_edges.size() / 2, sim_edges.data(), rel_sim3.data(), nullptr, sim_opts);
    require(res_sim.converged, "Sim(3) pose graph did not converge");
    require(res_sim.final_cost < 1e-10, "Sim(3) final cost not near zero");
    for (std::size_t i = 0; i < n; ++i) {
        require(std::abs(res_sim.scales[i] - true_scales[i]) < 1e-5, "Sim(3) scale recovery failed");
    }
}

void test_omni_project_undistort_calibrate() {
    const double K_true[9] = {520.0, 0.0, 322.0, 0.0, 515.0, 241.0, 0.0, 0.0, 1.0};
    const double xi_true = 1.15;
    const std::vector<double> dist_true = {-0.18, 0.05, 0.0015, -0.001};

    const double rvec[3] = {0.15, -0.22, 0.30};
    const double tvec[3] = {0.12, -0.08, 1.8};

    std::vector<double> pts3d;
    for (int ix = -3; ix <= 3; ++ix) {
        for (int iy = -2; iy <= 2; ++iy) {
            pts3d.push_back(0.25 * ix);
            pts3d.push_back(0.25 * iy);
            pts3d.push_back(0.08 * ((ix + iy) % 3));
        }
    }
    const std::size_t n = pts3d.size() / 3;
    const std::size_t jac_cols = 11 + dist_true.size();
    std::vector<double> uv(2 * n), jac(2 * n * jac_cols);

    require(slimcv::calib3d::project_points_omni_rvec(
        pts3d.data(), n, rvec, tvec, K_true, xi_true, dist_true, uv.data(), jac.data()),
        "project_points_omni_rvec failed");

    // Verify analytic Jacobian against central FD
    const double eps = 1e-6;
    std::vector<double> params = {
        rvec[0], rvec[1], rvec[2], tvec[0], tvec[1], tvec[2],
        K_true[0], K_true[4], K_true[2], K_true[5], xi_true
    };
    params.insert(params.end(), dist_true.begin(), dist_true.end());

    double max_j_err = 0.0;
    for (std::size_t c = 0; c < jac_cols; ++c) {
        std::vector<double> pp = params, pm = params;
        pp[c] += eps;
        pm[c] -= eps;
        const double Kp[9] = {pp[6], 0.0, pp[8], 0.0, pp[7], pp[9], 0.0, 0.0, 1.0};
        const double Km[9] = {pm[6], 0.0, pm[8], 0.0, pm[7], pm[9], 0.0, 0.0, 1.0};
        std::vector<double> uvp(2 * n), uvm(2 * n);
        slimcv::calib3d::project_points_omni_rvec(
            pts3d.data(), n, &pp[0], &pp[3], Kp, pp[10],
            std::span<const double>(pp.data() + 11, dist_true.size()), uvp.data());
        slimcv::calib3d::project_points_omni_rvec(
            pts3d.data(), n, &pm[0], &pm[3], Km, pm[10],
            std::span<const double>(pm.data() + 11, dist_true.size()), uvm.data());
        for (std::size_t r = 0; r < 2 * n; ++r) {
            const double fd = (uvp[r] - uvm[r]) / (2.0 * eps);
            max_j_err = std::max(max_j_err, std::abs(jac[r * jac_cols + c] - fd));
        }
    }
    require(max_j_err < 1e-6, "omni Jacobian mismatch vs finite differences");

    // Undistort roundtrip -> (Xc/Zc, Yc/Zc)
    std::vector<double> norm_est(2 * n);
    require(slimcv::calib3d::undistort_points_omni(
        uv.data(), n, K_true, xi_true, dist_true, norm_est.data()),
        "undistort_points_omni failed");

    double R[9]{};
    slimcv::lie::so3_exp(rvec, R);
    for (std::size_t i = 0; i < n; ++i) {
        const double X = pts3d[3 * i + 0], Y = pts3d[3 * i + 1], Z = pts3d[3 * i + 2];
        const double Xc = R[0] * X + R[1] * Y + R[2] * Z + tvec[0];
        const double Yc = R[3] * X + R[4] * Y + R[5] * Z + tvec[1];
        const double Zc = R[6] * X + R[7] * Y + R[8] * Z + tvec[2];
        require(std::abs(norm_est[2 * i + 0] - Xc / Zc) < 1e-10, "undistort_points_omni x mismatch");
        require(std::abs(norm_est[2 * i + 1] - Yc / Zc) < 1e-10, "undistort_points_omni y mismatch");
    }

    // Calibrate omni camera from synthetic planar checkerboard views
    std::vector<double> board;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 8; ++c) {
            board.push_back(0.14 * c - 0.49);
            board.push_back(0.14 * r - 0.35);
            board.push_back(0.0);
        }
    }
    const std::size_t n_board = board.size() / 3;
    const double view_rvecs[6][3] = {
        {0.25, -0.15, 0.05},
        {-0.20, 0.28, -0.10},
        {0.32, 0.18, 0.22},
        {-0.28, -0.22, -0.15},
        {0.10, -0.35, 0.18},
        {-0.15, 0.30, 0.25},
    };
    const double view_tvecs[6][3] = {
        {0.05, -0.02, 0.95},
        {-0.12, 0.08, 1.10},
        {0.15, 0.10, 1.00},
        {-0.08, -0.10, 1.15},
        {0.18, -0.05, 0.90},
        {-0.15, 0.12, 1.05},
    };

    std::vector<std::vector<double>> img_views(6);
    std::vector<const double*> obj_ptrs(6), img_ptrs(6);
    std::vector<std::size_t> counts(6, n_board);
    for (int v = 0; v < 6; ++v) {
        img_views[v].resize(2 * n_board);
        slimcv::calib3d::project_points_omni_rvec(
            board.data(), n_board, view_rvecs[v], view_tvecs[v],
            K_true, xi_true, dist_true, img_views[v].data());
        obj_ptrs[v] = board.data();
        img_ptrs[v] = img_views[v].data();
    }

    slimcv::calib3d::CalibrateOmniOptions cal_opts;
    cal_opts.image_width = 640;
    cal_opts.image_height = 480;
    cal_opts.init_xi = 1.0;
    cal_opts.max_iters = 100;
    const auto cal = slimcv::calib3d::calibrate_camera_omni(obj_ptrs, img_ptrs, counts, cal_opts);
    require(cal.converged, "calibrate_camera_omni did not converge");
    require(cal.rmse < 1e-4, "calibrate_camera_omni RMSE too high");
    require(std::abs(cal.xi - xi_true) < 1e-2, "calibrate_camera_omni xi mismatch");
    require(std::abs(cal.K[0] - K_true[0]) < 2.0, "calibrate_camera_omni fx mismatch");
}

void test_hand_eye() {
    const double r_x_true[3] = {0.25, -0.35, 0.42};
    const double t_x_true[3] = {0.08, -0.12, 0.15};
    double R_x_true[9]{};
    slimcv::lie::so3_exp(r_x_true, R_x_true);

    double T_x[16] = {
        R_x_true[0], R_x_true[1], R_x_true[2], t_x_true[0],
        R_x_true[3], R_x_true[4], R_x_true[5], t_x_true[1],
        R_x_true[6], R_x_true[7], R_x_true[8], t_x_true[2],
        0.0, 0.0, 0.0, 1.0
    };
    double T_x_inv[16]{};
    slimcv::lie::se3_inverse(T_x, T_x_inv);

    const double b2t_xi[6] = {0.5, -0.2, 1.2, 0.1, -0.2, 0.3};
    double T_b2t[16]{};
    slimcv::lie::se3_exp(b2t_xi, T_b2t);

    const std::size_t n = 8;
    std::vector<double> Rg(n * 9), tg(n * 3), Rc(n * 9), tc(n * 3);
    const double g_xi[8][6] = {
        {0.1, 0.2, 0.3, 0.2, -0.1, 0.4},
        {-0.3, 0.1, 0.4, -0.3, 0.4, 0.1},
        {0.2, -0.4, 0.2, 0.5, 0.2, -0.3},
        {-0.1, -0.2, 0.5, -0.2, -0.5, 0.2},
        {0.4, 0.3, -0.1, 0.1, 0.6, -0.2},
        {-0.2, 0.4, 0.1, -0.4, 0.1, 0.5},
        {0.3, -0.1, 0.4, 0.3, -0.3, -0.4},
        {0.0, 0.3, 0.2, -0.1, 0.2, 0.6},
    };
    for (std::size_t i = 0; i < n; ++i) {
        double Tg[16]{}, Tg_inv[16]{}, tmp[16]{}, Tc[16]{};
        slimcv::lie::se3_exp(g_xi[i], Tg);
        slimcv::lie::se3_inverse(Tg, Tg_inv);
        mat4_mul(T_x_inv, Tg_inv, tmp);
        mat4_mul(tmp, T_b2t, Tc);

        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                Rg[9 * i + 3 * r + c] = Tg[4 * r + c];
                Rc[9 * i + 3 * r + c] = Tc[4 * r + c];
            }
            tg[3 * i + r] = Tg[4 * r + 3];
            tc[3 * i + r] = Tc[4 * r + 3];
        }
    }

    for (auto method : {slimcv::calib3d::HandEyeMethod::tsai, slimcv::calib3d::HandEyeMethod::daniilidis}) {
        const auto res = slimcv::calib3d::calibrate_hand_eye(
            n, Rg.data(), tg.data(), Rc.data(), tc.data(), method);
        require(res.success, "calibrate_hand_eye failed");
        require(rotation_angle_error(res.R.data(), R_x_true) < 1e-9, "hand-eye R mismatch");
        for (int k = 0; k < 3; ++k) {
            require(std::abs(res.t[static_cast<std::size_t>(k)] - t_x_true[k]) < 1e-9, "hand-eye t mismatch");
        }
    }
}

void test_charuco_detect_and_pose() {
    // Render a crisp synthetic 4x4 ChArUco board with white/black squares and known pose
    const int sq_x = 4, sq_y = 4;
    const double sq_len = 0.04;
    const double mk_len = 0.025;
    const int px_per_sq = 60;
    const int pad = 40;
    const int W = sq_x * px_per_sq + 2 * pad;
    const int H = sq_y * px_per_sq + 2 * pad;

    std::vector<double> img(static_cast<std::size_t>(H * W), 235.0);
    for (int r = 0; r < sq_y; ++r) {
        for (int c = 0; c < sq_x; ++c) {
            if ((r + c) % 2 == 0) {
                const int y0 = pad + r * px_per_sq;
                const int x0 = pad + c * px_per_sq;
                for (int y = y0; y < y0 + px_per_sq; ++y) {
                    for (int x = x0; x < x0 + px_per_sq; ++x) {
                        img[static_cast<std::size_t>(y * W + x)] = 20.0;
                    }
                }
            }
        }
    }

    // Construct marker corners in (x, y) AND in (row, col) to test both orderings
    const double margin = 0.5 * (sq_len - mk_len);
    const double scale = static_cast<double>(px_per_sq) / sq_len;
    std::vector<double> mc_xy, mc_rc;
    std::vector<int> mids;
    int mid = 0;
    for (int r = 0; r < sq_y; ++r) {
        for (int c = 0; c < sq_x; ++c) {
            if ((r + c) % 2 == 1) {
                const double x0 = pad + (c * sq_len + margin) * scale;
                const double y0 = pad + (r * sq_len + margin) * scale;
                const double x1 = x0 + mk_len * scale;
                const double y1 = y0 + mk_len * scale;
                const double pts[4][2] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
                for (int k = 0; k < 4; ++k) {
                    mc_xy.push_back(pts[k][0]);
                    mc_xy.push_back(pts[k][1]);
                    mc_rc.push_back(pts[k][1]);
                    mc_rc.push_back(pts[k][0]);
                }
                mids.push_back(mid++);
            }
        }
    }

    const auto det_xy = slimcv::calib3d::detect_charuco_corners(
        img.data(), static_cast<std::size_t>(H), static_cast<std::size_t>(W),
        mids.size(), mc_xy.data(), mids.data(), sq_x, sq_y, sq_len, mk_len, 3);
    const auto det_rc = slimcv::calib3d::detect_charuco_corners(
        img.data(), static_cast<std::size_t>(H), static_cast<std::size_t>(W),
        mids.size(), mc_rc.data(), mids.data(), sq_x, sq_y, sq_len, mk_len, 3);

    require(det_xy.ids.size() == 9, "expected 9 inner ChArUco corners");
    require(det_rc.ids == det_xy.ids, "row-col vs x-y marker corner auto-detect mismatch");
    for (std::size_t i = 0; i < det_xy.ids.size(); ++i) {
        const int cid = det_xy.ids[i];
        const int cy = cid / (sq_x - 1);
        const int cx = cid % (sq_x - 1);
        const double gt_x = pad + (cx + 1) * px_per_sq - 0.5;
        const double gt_y = pad + (cy + 1) * px_per_sq - 0.5;
        require(std::hypot(det_xy.corners[2 * i] - gt_x, det_xy.corners[2 * i + 1] - gt_y) < 0.25,
                "detected ChArUco corner error too large");
        require(std::hypot(det_rc.corners[2 * i] - gt_x, det_rc.corners[2 * i + 1] - gt_y) < 0.25,
                "detected ChArUco corner (rc input) error too large");
    }

    // Also verify spurious out-of-board marker IDs (e.g. 42, -1) are ignored gracefully
    std::vector<double> mc_spurious = mc_xy;
    std::vector<int> mids_spurious = mids;
    for (int k = 0; k < 8; ++k) mc_spurious.push_back(10.0 + k);
    mids_spurious.push_back(42);
    for (int k = 0; k < 8; ++k) mc_spurious.push_back(20.0 + k);
    mids_spurious.push_back(-1);
    const auto det_spurious = slimcv::calib3d::detect_charuco_corners(
        img.data(), static_cast<std::size_t>(H), static_cast<std::size_t>(W),
        mids_spurious.size(), mc_spurious.data(), mids_spurious.data(),
        sq_x, sq_y, sq_len, mk_len, 3);
    require(det_spurious.ids == det_xy.ids, "spurious marker IDs were not ignored");

    // Test pose estimation from projected ChArUco corners with distortion and 1 outlier
    const double K[9] = {700.0, 0.0, 320.0, 0.0, 705.0, 240.0, 0.0, 0.0, 1.0};
    const std::vector<double> dist = {-0.15, 0.04, 0.001, -0.001};
    const double rvec_gt[3] = {0.22, -0.18, 0.12};
    const double tvec_gt[3] = {-0.08, -0.06, 0.55};

    std::vector<double> obj_pts;
    std::vector<int> cids;
    for (int cy = 0; cy < sq_y - 1; ++cy) {
        for (int cx = 0; cx < sq_x - 1; ++cx) {
            cids.push_back(cy * (sq_x - 1) + cx);
            obj_pts.push_back((cx + 1) * sq_len);
            obj_pts.push_back((cy + 1) * sq_len);
            obj_pts.push_back(0.0);
        }
    }
    std::vector<double> proj_c(2 * cids.size());
    slimcv::calib3d::project_points_rvec(
        obj_pts.data(), cids.size(), rvec_gt, tvec_gt, K, dist,
        slimcv::calib3d::DistortionModel::pinhole, proj_c.data());
    // Inject one gross outlier
    proj_c[0] += 45.0;
    proj_c[1] -= 35.0;

    const auto pose = slimcv::calib3d::estimate_pose_charuco_board(
        cids.size(), proj_c.data(), cids.data(), sq_x, sq_y, sq_len, mk_len, K, dist);
    require(pose.success, "estimate_pose_charuco_board failed");
    require(pose.inliers[0] == 0, "outlier corner was not rejected");
    double R_gt[9]{}, R_est[9]{};
    slimcv::lie::so3_exp(rvec_gt, R_gt);
    slimcv::lie::so3_exp(pose.rvec.data(), R_est);
    require(rotation_angle_error(R_gt, R_est) < 1e-4, "ChArUco pose rotation error too large");
    for (int k = 0; k < 3; ++k) {
        require(std::abs(pose.tvec[static_cast<std::size_t>(k)] - tvec_gt[k]) < 1e-4,
                "ChArUco pose translation error too large");
    }
}

void test_invalid_inputs() {
    bool threw = false;
    try {
        slimcv::calib3d::parse_pose_graph_mode("invalid");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "parse_pose_graph_mode did not throw on invalid mode");

    threw = false;
    try {
        slimcv::calib3d::parse_hand_eye_method("unknown");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "parse_hand_eye_method did not throw on invalid method");

    threw = false;
    try {
        double dummy[9]{};
        slimcv::calib3d::calibrate_hand_eye(2, dummy, dummy, dummy, dummy);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "calibrate_hand_eye did not throw for < 3 poses");
}

}  // namespace

int main() {
    test_sim3_exp_log();
    test_pose_graph_se3_and_sim3();
    test_omni_project_undistort_calibrate();
    test_hand_eye();
    test_charuco_detect_and_pose();
    test_invalid_inputs();
    std::cout << "test_calib3d_slam_native PASSED\n";
    return 0;
}
