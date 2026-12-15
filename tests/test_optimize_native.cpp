#include "slimcv/optimize.hpp"
#include "slimcv/runtime.hpp"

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
        throw std::runtime_error(msg);
    }
}

void rodrigues_rotate(const double* r, const double* X, double* out) {
    const double rx = r[0], ry = r[1], rz = r[2];
    const double theta2 = rx * rx + ry * ry + rz * rz;
    double c = 1.0, sinc = 1.0, omc = 0.5;
    if (theta2 < 1e-8) {
        c = 1.0 - 0.5 * theta2 + theta2 * theta2 / 24.0;
        sinc = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0;
        omc = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0;
    } else {
        const double theta = std::sqrt(theta2);
        c = std::cos(theta);
        sinc = std::sin(theta) / theta;
        omc = (1.0 - c) / theta2;
    }
    const double kdotx = rx * X[0] + ry * X[1] + rz * X[2];
    const double cx = ry * X[2] - rz * X[1];
    const double cy = rz * X[0] - rx * X[2];
    const double cz = rx * X[1] - ry * X[0];
    out[0] = X[0] * c + cx * sinc + rx * kdotx * omc;
    out[1] = X[1] * c + cy * sinc + ry * kdotx * omc;
    out[2] = X[2] * c + cz * sinc + rz * kdotx * omc;
}

void test_rosenbrock_lm() {
    using namespace slimcv::optimize;

    // 2D Rosenbrock: r0 = 10*(x1 - x0^2), r1 = 1 - x0
    auto rosen2d_fn = [](const double* x, double* r, double* J) {
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
        if (J) {
            J[0] = -20.0 * x[0]; J[1] = 10.0;
            J[2] = -1.0;         J[3] = 0.0;
        }
    };
    const double x0_2d[2] = {-1.2, 1.0};
    LmOptions opts;
    opts.max_iters = 100;
    auto res_an = levenberg_marquardt(2, 2, x0_2d, rosen2d_fn, nullptr, nullptr, opts, true);
    require(res_an.converged, "LM 2D Rosenbrock analytic should converge");
    require(std::abs(res_an.x[0] - 1.0) < 1e-7 && std::abs(res_an.x[1] - 1.0) < 1e-7,
            "LM 2D Rosenbrock analytic wrong minimum");

    auto res_fd = levenberg_marquardt(2, 2, x0_2d, rosen2d_fn, nullptr, nullptr, opts, false);
    require(res_fd.converged, "LM 2D Rosenbrock FD should converge");
    require(std::abs(res_fd.x[0] - 1.0) < 1e-6 && std::abs(res_fd.x[1] - 1.0) < 1e-6,
            "LM 2D Rosenbrock FD wrong minimum");

    // 10D Rosenbrock: m = 18 residuals
    constexpr std::size_t N = 10;
    constexpr std::size_t M = 2 * (N - 1);
    auto rosen10d_fn = [](const double* x, double* r, double* J) {
        if (J) std::fill(J, J + M * N, 0.0);
        for (std::size_t i = 0; i < N - 1; ++i) {
            r[2 * i]     = 10.0 * (x[i + 1] - x[i] * x[i]);
            r[2 * i + 1] = 1.0 - x[i];
            if (J) {
                J[(2 * i) * N + i]         = -20.0 * x[i];
                J[(2 * i) * N + (i + 1)]   = 10.0;
                J[(2 * i + 1) * N + i]     = -1.0;
            }
        }
    };
    std::vector<double> x0_10d(N, -0.5);
    x0_10d[0] = -1.2;
    opts.max_iters = 200;
    auto res10 = levenberg_marquardt(M, N, x0_10d.data(), rosen10d_fn, nullptr, nullptr, opts, true);
    require(res10.converged && res10.cost < 1e-12, "LM 10D Rosenbrock failed");
    for (std::size_t i = 0; i < N; ++i) {
        require(std::abs(res10.x[i] - 1.0) < 1e-5, "LM 10D Rosenbrock solution inaccurate");
    }

    // Bounded LM: force x[0] <= 0.5 on 2D Rosenbrock -> constrained minimum at (0.5, 0.25)
    const double lb[2] = {-2.0, -2.0};
    const double ub[2] = {0.5, 2.0};
    auto res_bnd = levenberg_marquardt(2, 2, x0_2d, rosen2d_fn, lb, ub, opts, true);
    require(res_bnd.converged, "Bounded LM 2D Rosenbrock should converge");
    require(std::abs(res_bnd.x[0] - 0.5) < 1e-6 && std::abs(res_bnd.x[1] - 0.25) < 1e-6,
            "Bounded LM 2D Rosenbrock wrong constrained minimum");
}

void test_rosenbrock_lbfgs() {
    using namespace slimcv::optimize;

    auto make_rosen_obj = [](std::size_t dim) {
        return [dim](const double* x, double* g) -> double {
            double f = 0.0;
            if (g) std::fill(g, g + dim, 0.0);
            for (std::size_t i = 0; i < dim - 1; ++i) {
                const double t1 = x[i + 1] - x[i] * x[i];
                const double t2 = 1.0 - x[i];
                f += 100.0 * t1 * t1 + t2 * t2;
                if (g) {
                    g[i]     += -400.0 * x[i] * t1 - 2.0 * t2;
                    g[i + 1] += 200.0 * t1;
                }
            }
            return f;
        };
    };

    LbfgsOptions opts;
    opts.m = 10;
    opts.gtol = 1e-8;
    opts.max_iters = 400;

    // 2D unbounded (analytic and FD)
    const double x0_2d[2] = {-1.2, 1.0};
    auto obj2 = make_rosen_obj(2);
    auto r2 = lbfgs_minimize(2, x0_2d, obj2, nullptr, nullptr, opts, true);
    require(r2.converged && std::abs(r2.x[0] - 1.0) < 1e-6 && std::abs(r2.x[1] - 1.0) < 1e-6,
            "L-BFGS 2D Rosenbrock analytic failed");

    auto r2_fd = lbfgs_minimize(2, x0_2d, obj2, nullptr, nullptr, opts, false);
    require(r2_fd.converged && std::abs(r2_fd.x[0] - 1.0) < 1e-5 && std::abs(r2_fd.x[1] - 1.0) < 1e-5,
            "L-BFGS 2D Rosenbrock FD failed");

    // 10D unbounded
    constexpr std::size_t N = 10;
    std::vector<double> x0_10d(N, 0.0);
    x0_10d[0] = -1.2;
    auto obj10 = make_rosen_obj(N);
    auto r10 = lbfgs_minimize(N, x0_10d.data(), obj10, nullptr, nullptr, opts, true);
    require(r10.converged && r10.cost < 1e-10, "L-BFGS 10D Rosenbrock failed");
    for (std::size_t i = 0; i < N; ++i) {
        require(std::abs(r10.x[i] - 1.0) < 1e-4, "L-BFGS 10D Rosenbrock solution inaccurate");
    }

    // 2D & 10D bounded (upper bound 0.5 on all variables -> x0=0.5, x1=0.25)
    std::vector<double> lb2(2, -2.0), ub2(2, 0.5);
    auto rb2 = lbfgs_minimize(2, x0_2d, obj2, lb2.data(), ub2.data(), opts, true);
    require(rb2.converged && std::abs(rb2.x[0] - 0.5) < 1e-5 && std::abs(rb2.x[1] - 0.25) < 1e-5,
            "L-BFGS-B 2D bounded Rosenbrock failed");

    std::vector<double> lb10(N, -2.0), ub10(N, 0.5);
    auto rb10 = lbfgs_minimize(N, x0_10d.data(), obj10, lb10.data(), ub10.data(), opts, true);
    require(rb10.converged && rb10.grad_norm <= 1e-5, "L-BFGS-B 10D bounded Rosenbrock failed");
    for (std::size_t i = 0; i < N; ++i) {
        require(rb10.x[i] >= lb10[i] - 1e-12 && rb10.x[i] <= ub10[i] + 1e-12,
                "L-BFGS-B violated bounds");
    }
    require(std::abs(rb10.x[0] - 0.5) < 1e-5, "L-BFGS-B 10D bounded Rosenbrock x[0] not on active upper bound");

    // Verify strict gtol convergence when ftol is disabled
    opts.ftol = 0.0;
    auto rb10_strict = lbfgs_minimize(N, x0_10d.data(), obj10, lb10.data(), ub10.data(), opts, true);
    require(rb10_strict.converged && rb10_strict.grad_norm <= 1e-8,
            "L-BFGS-B 10D strict gtol failed");
}

void test_robust_curve_fit() {
    using namespace slimcv::optimize;

    // Fit y(t) = a * exp(b * t) + c with true (a=2.5, b=-0.7, c=0.5) and 30% wild outliers
    const double a_true = 2.5, b_true = -0.7, c_true = 0.5;
    constexpr std::size_t M = 40;
    std::vector<double> t(M), y(M);
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> noise(0.0, 0.02);
    for (std::size_t i = 0; i < M; ++i) {
        t[i] = 4.0 * static_cast<double>(i) / static_cast<double>(M - 1);
        y[i] = a_true * std::exp(b_true * t[i]) + c_true + noise(rng);
        if (i % 10 == 1 || i % 10 == 4 || i % 10 == 7) { // 30% wild outliers
            y[i] += (i % 2 == 0 ? 15.0 : -12.0);
        }
    }

    auto fit_fn = [&](const double* p, double* r, double* J) {
        for (std::size_t i = 0; i < M; ++i) {
            const double e = std::exp(p[1] * t[i]);
            r[i] = p[0] * e + p[2] - y[i];
            if (J) {
                J[i * 3 + 0] = e;
                J[i * 3 + 1] = p[0] * t[i] * e;
                J[i * 3 + 2] = 1.0;
            }
        }
    };

    const double x0[3] = {1.5, -0.3, 0.0};
    LmOptions linear_opts;
    linear_opts.loss = RobustLoss::trivial;
    auto res_lin = levenberg_marquardt(M, 3, x0, fit_fn, nullptr, nullptr, linear_opts, true);
    require(std::abs(res_lin.x[0] - a_true) > 0.5 || std::abs(res_lin.x[2] - c_true) > 0.5,
            "Linear fit unexpectedly ignored wild outliers");

    for (RobustLoss loss : {RobustLoss::huber, RobustLoss::soft_l1, RobustLoss::cauchy, RobustLoss::tukey}) {
        LmOptions rob_opts;
        rob_opts.loss = loss;
        rob_opts.loss_scale = 0.25;
        rob_opts.max_iters = 200;
        auto res = levenberg_marquardt(M, 3, x0, fit_fn, nullptr, nullptr, rob_opts, true);
        require(res.converged, "Robust curve fit failed to converge");
        require(std::abs(res.x[0] - a_true) < 0.15, "Robust fit parameter a inaccurate");
        require(std::abs(res.x[1] - b_true) < 0.10, "Robust fit parameter b inaccurate");
        require(std::abs(res.x[2] - c_true) < 0.10, "Robust fit parameter c inaccurate");
    }
}

void test_schur_bundle_adjustment() {
    using namespace slimcv::optimize;

    constexpr std::size_t n_cams = 10;
    constexpr std::size_t n_points = 200;
    const BaIntrinsics K{800.0, 800.0, 320.0, 240.0};

    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> pt_xy(-2.5, 2.5);
    std::uniform_real_distribution<double> pt_z(6.0, 12.0);
    std::normal_distribution<double> px_noise(0.0, 0.25);

    std::vector<double> true_poses(n_cams * 6, 0.0);
    for (std::size_t c = 0; c < n_cams; ++c) {
        const double ang = 0.06 * (static_cast<double>(c) - 4.5);
        true_poses[c * 6 + 0] = 0.02 * std::sin(static_cast<double>(c));
        true_poses[c * 6 + 1] = ang;
        true_poses[c * 6 + 2] = 0.01 * std::cos(static_cast<double>(c));
        true_poses[c * 6 + 3] = -0.35 * (static_cast<double>(c) - 4.5);
        true_poses[c * 6 + 4] = 0.15 * std::sin(0.5 * static_cast<double>(c));
        true_poses[c * 6 + 5] = 0.2 * std::cos(0.4 * static_cast<double>(c));
    }

    std::vector<double> true_pts(n_points * 3);
    for (std::size_t p = 0; p < n_points; ++p) {
        true_pts[p * 3 + 0] = pt_xy(rng);
        true_pts[p * 3 + 1] = pt_xy(rng);
        true_pts[p * 3 + 2] = pt_z(rng);
    }

    std::vector<BaObservation> obs;
    obs.reserve(n_cams * n_points);
    for (std::size_t c = 0; c < n_cams; ++c) {
        for (std::size_t p = 0; p < n_points; ++p) {
            double pr[3];
            rodrigues_rotate(&true_poses[c * 6], &true_pts[p * 3], pr);
            const double Xc = pr[0] + true_poses[c * 6 + 3];
            const double Yc = pr[1] + true_poses[c * 6 + 4];
            const double Zc = pr[2] + true_poses[c * 6 + 5];
            const double u = K.fx * (Xc / Zc) + K.cx + px_noise(rng);
            const double v = K.fy * (Yc / Zc) + K.cy + px_noise(rng);
            obs.push_back({static_cast<int>(c), static_cast<int>(p), u, v, 1.0});
        }
    }

    // Perturb initial poses (except fixed cam 0) and 3D points so initial RMSE > 3.0 px.
    std::normal_distribution<double> rot_pert(0.0, 0.012);
    std::normal_distribution<double> trans_pert(0.0, 0.04);
    std::normal_distribution<double> pt_pert(0.0, 0.08);
    std::vector<double> init_poses = true_poses;
    std::vector<double> init_pts = true_pts;
    for (std::size_t c = 1; c < n_cams; ++c) {
        for (int i = 0; i < 3; ++i) init_poses[c * 6 + i] += rot_pert(rng);
        for (int i = 3; i < 6; ++i) init_poses[c * 6 + i] += trans_pert(rng);
    }
    for (std::size_t i = 0; i < n_points * 3; ++i) {
        init_pts[i] += pt_pert(rng);
    }

    BaOptions opts;
    opts.fixed_cams = 1;
    opts.loss = RobustLoss::huber;
    opts.loss_scale = 2.0;
    opts.max_iters = 50;

    slimcv::set_num_threads(1);
    auto res1 = schur_ba_solve(n_cams, n_points, init_poses.data(), init_pts.data(),
                               obs.data(), obs.size(), K, opts);
    require(res1.initial_rmse > 3.0, "Expected initial BA RMSE > 3.0 px");
    require(res1.final_rmse < 0.5, "Expected final BA RMSE < 0.5 px");

#ifdef _OPENMP
    slimcv::set_num_threads(4);
    auto res4 = schur_ba_solve(n_cams, n_points, init_poses.data(), init_pts.data(),
                               obs.data(), obs.size(), K, opts);
    require(std::abs(res4.final_rmse - res1.final_rmse) < 1e-10,
            "Parallel BA should match serial BA RMSE");
    slimcv::set_num_threads(1);
#endif
}

void test_error_handling() {
    using namespace slimcv::optimize;
    bool caught = false;
    try {
        parse_robust_loss("invalid_loss");
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "Expected invalid_argument for bad robust loss");

    caught = false;
    try {
        const double x0[2] = {0.0, 0.0};
        const double lb[2] = {1.0, 0.0};
        const double ub[2] = {0.0, 1.0};
        levenberg_marquardt(1, 2, x0, [](const double*, double* r, double*) { r[0] = 0.0; }, lb, ub, {}, false);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "Expected invalid_argument for lb > ub");
}

} // namespace

int main() {
    try {
        test_rosenbrock_lm();
        test_rosenbrock_lbfgs();
        test_robust_curve_fit();
        test_schur_bundle_adjustment();
        test_error_handling();
        std::cout << "All native optimize tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failed: " << e.what() << "\n";
        return 1;
    }
}
