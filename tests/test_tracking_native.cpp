#include "slimcv/tracking.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "FAILED: " << #cond << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                               \
    do {                                                                                    \
        const double va = static_cast<double>(a);                                           \
        const double vb = static_cast<double>(b);                                           \
        if (!(std::abs(va - vb) <= (tol))) {                                                \
            std::cerr << "FAILED: |" << #a << " (" << va << ") - " << #b << " (" << vb      \
                      << ")| > " << (tol) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

void check_psd_symmetric(const std::vector<double>& P, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            CHECK_NEAR(P[i * n + j], P[j * n + i], 1e-12);
        }
    }
    std::vector<double> L(n * n, 0.0);
    std::vector<double> P_reg = P;
    for (std::size_t i = 0; i < n; ++i) P_reg[i * n + i] += 1e-12;
    CHECK(slimcv::linalg::cholesky(P_reg.data(), n, L.data(), false));
}

void test_kalman_riccati_steady_state() {
    using slimcv::tracking::KalmanFilter;
    KalmanFilter kf(2, 1);
    kf.F() = {1.0, 1.0, 0.0, 1.0};
    kf.H() = {1.0, 0.0};
    kf.Q() = {0.01, 0.0, 0.0, 0.01};
    kf.R() = {1.0};
    kf.P() = {100.0, 0.0, 0.0, 100.0};
    kf.x() = {0.0, 0.0};

    for (int t = 1; t <= 200; ++t) {
        kf.predict();
        const double z = 2.0 + 0.5 * static_cast<double>(t);
        kf.update(&z);
    }

    CHECK_NEAR(kf.x()[0], 2.0 + 0.5 * 200.0, 0.15);
    CHECK_NEAR(kf.x()[1], 0.5, 0.05);
    check_psd_symmetric(kf.P(), 2);

    // Check DARE fixed-point identity:
    // P_pred = F * P * F^T + Q
    // P_next = P_pred - P_pred * H^T * (H * P_pred * H^T + R)^{-1} * H * P_pred
    const auto& P = kf.P();
    const double F00 = 1.0, F01 = 1.0, F10 = 0.0, F11 = 1.0;
    const double Pp00 = F00 * (P[0] * F00 + P[1] * F01) + F01 * (P[2] * F00 + P[3] * F01) + 0.01;
    const double Pp01 = F00 * (P[0] * F10 + P[1] * F11) + F01 * (P[2] * F10 + P[3] * F11);
    const double Pp10 = Pp01;
    const double Pp11 = F10 * (P[0] * F10 + P[1] * F11) + F11 * (P[2] * F10 + P[3] * F11) + 0.01;

    const double S = Pp00 + 1.0;
    const double K0 = Pp00 / S;
    const double K1 = Pp10 / S;
    const double Dare00 = Pp00 - K0 * Pp00;
    const double Dare01 = Pp01 - K0 * Pp01;
    const double Dare10 = Pp10 - K1 * Pp00;
    const double Dare11 = Pp11 - K1 * Pp01;

    CHECK_NEAR(P[0], Dare00, 1e-10);
    CHECK_NEAR(P[1], Dare01, 1e-10);
    CHECK_NEAR(P[2], Dare10, 1e-10);
    CHECK_NEAR(P[3], Dare11, 1e-10);
}

void test_ekf_range_bearing() {
    using slimcv::tracking::ExtendedKalmanFilter;
    ExtendedKalmanFilter ekf(4, 2);
    const double dt = 0.1;
    ekf.x() = {10.0, 5.0, 1.0, -0.5};
    ekf.P() = {
        2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    ekf.Q() = {
        0.001, 0.0, 0.0, 0.0,
        0.0, 0.001, 0.0, 0.0,
        0.0, 0.0, 0.001, 0.0,
        0.0, 0.0, 0.0, 0.001
    };
    ekf.R() = {0.02, 0.0, 0.0, 0.002};

    double tx = 10.5, ty = 4.5, tvx = 1.2, tvy = -0.3;
    const double F[16] = {
        1.0, 0.0, dt,  0.0,
        0.0, 1.0, 0.0, dt,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };

    for (int step = 0; step < 80; ++step) {
        tx += tvx * dt;
        ty += tvy * dt;

        const double x_next[4] = {
            ekf.x()[0] + ekf.x()[2] * dt,
            ekf.x()[1] + ekf.x()[3] * dt,
            ekf.x()[2],
            ekf.x()[3]
        };
        ekf.predict(x_next, F);

        const double px = ekf.x()[0];
        const double py = ekf.x()[1];
        const double r2 = px * px + py * py;
        const double r = std::sqrt(r2);
        const double h_z[2] = {r, std::atan2(py, px)};
        const double H[8] = {
            px / r, py / r, 0.0, 0.0,
            -py / r2, px / r2, 0.0, 0.0
        };
        const double z[2] = {std::hypot(tx, ty), std::atan2(ty, tx)};
        ekf.update(z, h_z, H);
    }

    CHECK_NEAR(ekf.x()[0], tx, 0.05);
    CHECK_NEAR(ekf.x()[1], ty, 0.05);
    CHECK_NEAR(ekf.x()[2], tvx, 0.05);
    CHECK_NEAR(ekf.x()[3], tvy, 0.05);
    check_psd_symmetric(ekf.P(), 4);
}

void test_ukf_linear_parity_and_nonlinear() {
    using slimcv::tracking::KalmanFilter;
    using slimcv::tracking::UnscentedKalmanFilter;

    // 1. Exact parity with linear KalmanFilter
    KalmanFilter kf(2, 1);
    UnscentedKalmanFilter ukf_lin(2, 1, 0.5, 2.0, 0.0);

    kf.F() = {1.0, 0.5, 0.0, 1.0};
    kf.H() = {1.0, 0.2};
    kf.Q() = {0.05, 0.0, 0.0, 0.05};
    kf.R() = {0.5};
    kf.P() = {3.0, 0.2, 0.2, 1.5};
    kf.x() = {1.0, 0.5};

    ukf_lin.Q() = kf.Q();
    ukf_lin.R() = kf.R();
    ukf_lin.P() = kf.P();
    ukf_lin.x() = kf.x();

    for (int step = 0; step < 15; ++step) {
        const double z = 1.0 + 0.3 * step;
        kf.predict();
        kf.update(&z);

        const auto sig0 = ukf_lin.sigma_points();
        const std::size_t ns = ukf_lin.num_sigma_points();
        std::vector<double> sig_f(ns * 2);
        for (std::size_t i = 0; i < ns; ++i) {
            sig_f[i * 2 + 0] = sig0[i * 2 + 0] + 0.5 * sig0[i * 2 + 1];
            sig_f[i * 2 + 1] = sig0[i * 2 + 1];
        }
        ukf_lin.predict_from_sigma_points(sig_f.data());

        const auto sig1 = ukf_lin.sigma_points();
        std::vector<double> sig_h(ns * 1);
        for (std::size_t i = 0; i < ns; ++i) {
            sig_h[i] = sig1[i * 2 + 0] + 0.2 * sig1[i * 2 + 1];
        }
        ukf_lin.update_from_sigma_points(&z, sig_h.data(), nullptr, sig1.data());
    }

    CHECK_NEAR(ukf_lin.x()[0], kf.x()[0], 1e-9);
    CHECK_NEAR(ukf_lin.x()[1], kf.x()[1], 1e-9);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK_NEAR(ukf_lin.P()[i], kf.P()[i], 1e-9);
    }

    // 2. Nonlinear range-bearing tracking
    UnscentedKalmanFilter ukf(4, 2, 1e-1, 2.0, 0.0);
    const double dt = 0.1;
    ukf.x() = {10.0, 5.0, 1.0, -0.5};
    ukf.P() = {
        2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    ukf.Q() = {
        0.001, 0.0, 0.0, 0.0,
        0.0, 0.001, 0.0, 0.0,
        0.0, 0.0, 0.001, 0.0,
        0.0, 0.0, 0.0, 0.001
    };
    ukf.R() = {0.02, 0.0, 0.0, 0.002};

    double tx = 10.5, ty = 4.5, tvx = 1.2, tvy = -0.3;
    const std::size_t ns = ukf.num_sigma_points();
    for (int step = 0; step < 80; ++step) {
        tx += tvx * dt;
        ty += tvy * dt;

        const auto sig0 = ukf.sigma_points();
        std::vector<double> sig_f(ns * 4);
        for (std::size_t i = 0; i < ns; ++i) {
            sig_f[i * 4 + 0] = sig0[i * 4 + 0] + sig0[i * 4 + 2] * dt;
            sig_f[i * 4 + 1] = sig0[i * 4 + 1] + sig0[i * 4 + 3] * dt;
            sig_f[i * 4 + 2] = sig0[i * 4 + 2];
            sig_f[i * 4 + 3] = sig0[i * 4 + 3];
        }
        ukf.predict_from_sigma_points(sig_f.data());

        const auto sig1 = ukf.sigma_points();
        std::vector<double> sig_h(ns * 2);
        for (std::size_t i = 0; i < ns; ++i) {
            const double px = sig1[i * 4 + 0];
            const double py = sig1[i * 4 + 1];
            sig_h[i * 2 + 0] = std::hypot(px, py);
            sig_h[i * 2 + 1] = std::atan2(py, px);
        }
        const double z[2] = {std::hypot(tx, ty), std::atan2(ty, tx)};
        ukf.update_from_sigma_points(z, sig_h.data(), nullptr, sig1.data());
    }

    CHECK_NEAR(ukf.x()[0], tx, 0.05);
    CHECK_NEAR(ukf.x()[1], ty, 0.05);
    check_psd_symmetric(ukf.P(), 4);
}

void test_bgsub_mog2_and_knn() {
    using slimcv::tracking::BackgroundSubtractorMOG2;
    using slimcv::tracking::BackgroundSubtractorKNN;

    const std::size_t H = 48, W = 48;
    // Grayscale C=1 and RGB C=3
    for (std::size_t C : {std::size_t{1}, std::size_t{3}}) {
        std::vector<std::uint8_t> bg_ref(H * W * C);
        for (std::size_t r = 0; r < H; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                for (std::size_t ch = 0; ch < C; ++ch) {
                    bg_ref[(r * W + c) * C + ch] = static_cast<std::uint8_t>(100 + (r % 20) + ch * 10);
                }
            }
        }

        BackgroundSubtractorMOG2 mog2(100, 16.0, true);
        BackgroundSubtractorKNN knn(100, 400.0, true, 20, 2);
        std::vector<std::uint8_t> mask_mog2(H * W, 0);
        std::vector<std::uint8_t> mask_knn(H * W, 0);

        for (int t = 0; t < 30; ++t) {
            mog2.apply(bg_ref.data(), H, W, C, mask_mog2.data());
            knn.apply(bg_ref.data(), H, W, C, mask_knn.data());
        }

        for (std::size_t p = 0; p < H * W; ++p) {
            CHECK(mask_mog2[p] == 0);
            CHECK(mask_knn[p] == 0);
        }

        // Frame with bright foreground patch [10..20, 10..20] and darkened shadow patch [30..40, 30..40]
        std::vector<std::uint8_t> frame = bg_ref;
        for (std::size_t r = 10; r < 20; ++r) {
            for (std::size_t c = 10; c < 20; ++c) {
                for (std::size_t ch = 0; ch < C; ++ch) {
                    frame[(r * W + c) * C + ch] = 250;
                }
            }
        }
        for (std::size_t r = 30; r < 40; ++r) {
            for (std::size_t c = 30; c < 40; ++c) {
                for (std::size_t ch = 0; ch < C; ++ch) {
                    frame[(r * W + c) * C + ch] = static_cast<std::uint8_t>(
                        static_cast<double>(bg_ref[(r * W + c) * C + ch]) * 0.65);
                }
            }
        }

        // Freeze learning_rate = 0 to test pure classification
        mog2.apply(frame.data(), H, W, C, mask_mog2.data(), 0.0);
        knn.apply(frame.data(), H, W, C, mask_knn.data(), 0.0);

        for (std::size_t r = 0; r < H; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                const std::size_t idx = r * W + c;
                if (r >= 10 && r < 20 && c >= 10 && c < 20) {
                    CHECK(mask_mog2[idx] == 255);
                    CHECK(mask_knn[idx] == 255);
                } else if (r >= 30 && r < 40 && c >= 30 && c < 40) {
                    CHECK(mask_mog2[idx] == 127);
                    CHECK(mask_knn[idx] == 127);
                } else {
                    CHECK(mask_mog2[idx] == 0);
                    CHECK(mask_knn[idx] == 0);
                }
            }
        }

        std::vector<std::uint8_t> rec_mog2(H * W * C, 0);
        std::vector<std::uint8_t> rec_knn(H * W * C, 0);
        mog2.get_background_image(rec_mog2.data());
        knn.get_background_image(rec_knn.data());
        for (std::size_t i = 0; i < H * W * C; ++i) {
            CHECK(std::abs(static_cast<int>(rec_mog2[i]) - static_cast<int>(bg_ref[i])) <= 1);
            CHECK(std::abs(static_cast<int>(rec_knn[i]) - static_cast<int>(bg_ref[i])) <= 1);
        }
    }

    // Also test float32 input path for MOG2 & KNN
    std::vector<float> bg_f32(H * W, 120.0f);
    std::vector<std::uint8_t> mask(H * W, 0);
    BackgroundSubtractorMOG2 mog2_f(50, 16.0, false);
    BackgroundSubtractorKNN knn_f(50, 400.0, false, 20, 2);
    for (int t = 0; t < 25; ++t) {
        mog2_f.apply(bg_f32.data(), H, W, 1, mask.data());
        knn_f.apply(bg_f32.data(), H, W, 1, mask.data());
    }
    std::vector<float> fg_f32 = bg_f32;
    fg_f32[5 * W + 5] = 220.0f;
    mog2_f.apply(fg_f32.data(), H, W, 1, mask.data(), 0.0);
    CHECK(mask[5 * W + 5] == 255);
    CHECK(mask[0] == 0);
    knn_f.apply(fg_f32.data(), H, W, 1, mask.data(), 0.0);
    CHECK(mask[5 * W + 5] == 255);
    CHECK(mask[0] == 0);

    // Multi-threaded OpenMP path check (N >= parallel_min = 256 * 1024)
    {
        const int prev_threads = slimcv::get_num_threads();
        slimcv::set_num_threads(4);
        const std::size_t LH = 512, LW = 512;
        std::vector<std::uint8_t> big_bg(LH * LW, 80);
        std::vector<std::uint8_t> big_mask(LH * LW, 0);
        BackgroundSubtractorMOG2 mog_mt(50, 16.0, false);
        BackgroundSubtractorKNN knn_mt(50, 400.0, false, 20, 2);
        for (int t = 0; t < 25; ++t) {
            mog_mt.apply(big_bg.data(), LH, LW, 1, big_mask.data());
            knn_mt.apply(big_bg.data(), LH, LW, 1, big_mask.data());
        }
        std::vector<std::uint8_t> big_fg = big_bg;
        big_fg[100 * LW + 100] = 240;
        mog_mt.apply(big_fg.data(), LH, LW, 1, big_mask.data(), 0.0);
        CHECK(big_mask[100 * LW + 100] == 255);
        CHECK(big_mask[0] == 0);
        knn_mt.apply(big_fg.data(), LH, LW, 1, big_mask.data(), 0.0);
        CHECK(big_mask[100 * LW + 100] == 255);
        CHECK(big_mask[0] == 0);
        slimcv::set_num_threads(prev_threads);
    }
}

double brute_force_best(const std::vector<double>& cost, std::size_t nr, std::size_t nc, bool maximize) {
    const double inf = std::numeric_limits<double>::infinity();
    double best = maximize ? -inf : inf;
    if (nr <= nc) {
        std::vector<std::size_t> cols(nc);
        std::iota(cols.begin(), cols.end(), 0);
        do {
            double total = 0.0;
            bool ok = true;
            for (std::size_t i = 0; i < nr; ++i) {
                const double v = cost[i * nc + cols[i]];
                if (!std::isfinite(v)) {
                    ok = false;
                    break;
                }
                total += v;
            }
            if (ok) {
                best = maximize ? std::max(best, total) : std::min(best, total);
            }
            std::reverse(cols.begin() + static_cast<std::ptrdiff_t>(nr), cols.end());
        } while (std::next_permutation(cols.begin(), cols.end()));
    } else {
        std::vector<std::size_t> rows(nr);
        std::iota(rows.begin(), rows.end(), 0);
        do {
            double total = 0.0;
            bool ok = true;
            for (std::size_t j = 0; j < nc; ++j) {
                const double v = cost[rows[j] * nc + j];
                if (!std::isfinite(v)) {
                    ok = false;
                    break;
                }
                total += v;
            }
            if (ok) {
                best = maximize ? std::max(best, total) : std::min(best, total);
            }
            std::reverse(rows.begin() + static_cast<std::ptrdiff_t>(nc), rows.end());
        } while (std::next_permutation(rows.begin(), rows.end()));
    }
    return best;
}

void test_linear_sum_assignment() {
    using slimcv::spatial::linear_sum_assignment;

    // Empty matrices
    {
        const double dummy = 0.0;
        auto r1 = linear_sum_assignment(&dummy, 0, 4, false);
        CHECK(r1.row_ind.empty() && r1.col_ind.empty());
        auto r2 = linear_sum_assignment(&dummy, 4, 0, false);
        CHECK(r2.row_ind.empty() && r2.col_ind.empty());
    }

    // Brute-force optimality across square, tall, wide, negative, and +inf edges
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist(-20.0, 20.0);
    for (int trial = 0; trial < 80; ++trial) {
        const std::size_t nr = static_cast<std::size_t>(1 + (trial % 6));
        const std::size_t nc = static_cast<std::size_t>(1 + ((trial * 7 + 3) % 6));
        const bool maximize = (trial % 2 == 1);
        std::vector<double> cost(nr * nc);
        for (double& v : cost) v = dist(rng);

        // Occasionally inject forbidden edge
        if (trial % 5 == 0 && nr > 1 && nc > 1) {
            cost[0] = maximize ? -std::numeric_limits<double>::infinity()
                               : std::numeric_limits<double>::infinity();
        }

        const double expected_opt = brute_force_best(cost, nr, nc, maximize);
        if (!std::isfinite(expected_opt)) continue;

        auto res = linear_sum_assignment(cost.data(), nr, nc, maximize);
        const std::size_t k = std::min(nr, nc);
        CHECK(res.row_ind.size() == k);
        CHECK(res.col_ind.size() == k);

        std::vector<bool> used_r(nr, false), used_c(nc, false);
        double total = 0.0;
        for (std::size_t idx = 0; idx < k; ++idx) {
            const auto r = res.row_ind[idx];
            const auto c = res.col_ind[idx];
            CHECK(r >= 0 && static_cast<std::size_t>(r) < nr);
            CHECK(c >= 0 && static_cast<std::size_t>(c) < nc);
            if (idx > 0) CHECK(res.row_ind[idx - 1] < r);
            CHECK(!used_r[static_cast<std::size_t>(r)]);
            CHECK(!used_c[static_cast<std::size_t>(c)]);
            used_r[static_cast<std::size_t>(r)] = true;
            used_c[static_cast<std::size_t>(c)] = true;
            total += cost[static_cast<std::size_t>(r) * nc + static_cast<std::size_t>(c)];
        }
        CHECK_NEAR(total, expected_opt, 1e-10);
    }

    // Large rectangular tests (40x60 and 60x40)
    for (auto [nr, nc] : {std::pair<std::size_t, std::size_t>{40, 60}, {60, 40}}) {
        std::vector<double> cost(nr * nc);
        for (double& v : cost) v = dist(rng);
        auto res = linear_sum_assignment(cost.data(), nr, nc, false);
        const std::size_t k = std::min(nr, nc);
        CHECK(res.row_ind.size() == k);
        for (std::size_t idx = 1; idx < k; ++idx) {
            CHECK(res.row_ind[idx - 1] < res.row_ind[idx]);
        }
    }

    // Error handling: NaN, -inf (when minimize), infeasible
    {
        const double nan_mat[4] = {std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0, 3.0};
        bool threw = false;
        try {
            (void)linear_sum_assignment(nan_mat, 2, 2, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        const double neg_inf_mat[4] = {-std::numeric_limits<double>::infinity(), 1.0, 2.0, 3.0};
        bool threw = false;
        try {
            (void)linear_sum_assignment(neg_inf_mat, 2, 2, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        const double inf = std::numeric_limits<double>::infinity();
        const double inf_mat[4] = {inf, inf, 1.0, 2.0};
        bool threw = false;
        try {
            (void)linear_sum_assignment(inf_mat, 2, 2, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

} // namespace

int main() {
    std::cout << "Running test_tracking_native (has_avx2=" << slimcv::has_avx2() << ")...\n";
    test_kalman_riccati_steady_state();
    test_ekf_range_bearing();
    test_ukf_linear_parity_and_nonlinear();
    test_bgsub_mog2_and_knn();
    test_linear_sum_assignment();
    std::cout << "All test_tracking_native checks PASSED.\n";
    return 0;
}
