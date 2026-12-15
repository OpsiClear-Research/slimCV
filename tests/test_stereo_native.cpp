#include "slimcv/stereo.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace slimcv;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

std::uint64_t fnv1a_bytes(const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void mat3_mul(const double* A, const double* B, double* C) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
}

void mat3_vec(const double* A, const double* v, double* out) {
    for (int r = 0; r < 3; ++r) {
        out[r] = A[3 * r] * v[0] + A[3 * r + 1] * v[1] + A[3 * r + 2] * v[2];
    }
}

void test_bouguet_rectify_and_reproject() {
    const double K1[9] = {
        520.0, 0.0, 320.0,
        0.0, 520.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double K2[9] = {
        530.0, 0.0, 315.0,
        0.0, 525.0, 245.0,
        0.0, 0.0, 1.0
    };
    const double dist1[5] = {-0.05, 0.02, 0.001, -0.001, 0.0};
    const double dist2[5] = {-0.04, 0.01, -0.001, 0.001, 0.0};

    const double w[3] = {0.04, -0.08, 0.03};
    double R[9]{};
    slimcv::lie::so3_exp(w, R);
    const double t[3] = {-0.12, 0.015, -0.02};

    for (int flags : {kCalibZeroDisparity, 0}) {
        for (double alpha : {-1.0, 0.0, 0.5, 1.0}) {
            const auto res = stereo_rectify(
                K1, dist1, 5, K2, dist2, 5, 640, 480, R, t, flags, alpha);
            CHECK(res.ok);

            // R1, R2 orthonormal and R2 * R == R1
            double R1tR1[9]{}, R2R[9]{};
            const double R1t[9] = {
                res.R1[0], res.R1[3], res.R1[6],
                res.R1[1], res.R1[4], res.R1[7],
                res.R1[2], res.R1[5], res.R1[8]
            };
            mat3_mul(R1t, res.R1, R1tR1);
            mat3_mul(res.R2, R, R2R);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const double eye = (r == c) ? 1.0 : 0.0;
                    CHECK(std::abs(R1tR1[3 * r + c] - eye) < 1e-12);
                    CHECK(std::abs(R2R[3 * r + c] - res.R1[3 * r + c]) < 1e-12);
                }
            }

            // Epipolar line alignment and Q reprojection exactness
            std::mt19937_64 rng(42);
            std::uniform_real_distribution<double> xy_d(-0.8, 0.8);
            std::uniform_real_distribution<double> z_d(1.5, 6.0);
            for (int i = 0; i < 40; ++i) {
                const double Z = z_d(rng);
                const double X1[3] = {xy_d(rng) * Z, xy_d(rng) * Z, Z};
                double X2[3]{};
                mat3_vec(R, X1, X2);
                X2[0] += t[0];
                X2[1] += t[1];
                X2[2] += t[2];

                double Xr1[3]{}, Xr2[3]{};
                mat3_vec(res.R1, X1, Xr1);
                mat3_vec(res.R2, X2, Xr2);

                const double u1 = res.P1[0] * (Xr1[0] / Xr1[2]) + res.P1[2];
                const double v1 = res.P1[5] * (Xr1[1] / Xr1[2]) + res.P1[6];
                const double u2 = res.P2[0] * (Xr2[0] / Xr2[2]) + res.P2[2];
                const double v2 = res.P2[5] * (Xr2[1] / Xr2[2]) + res.P2[6];

                CHECK(std::abs(v1 - v2) < 1e-9);

                // Reproject single pixel (u1, v1, u1 - u2) with Q -> Xr1
                const double d = u1 - u2;
                const double xh = res.Q[0] * u1 + res.Q[1] * v1 + res.Q[2] * d + res.Q[3];
                const double yh = res.Q[4] * u1 + res.Q[5] * v1 + res.Q[6] * d + res.Q[7];
                const double zh = res.Q[8] * u1 + res.Q[9] * v1 + res.Q[10] * d + res.Q[11];
                const double wh = res.Q[12] * u1 + res.Q[13] * v1 + res.Q[14] * d + res.Q[15];
                CHECK(std::abs(xh / wh - Xr1[0]) < 1e-9);
                CHECK(std::abs(yh / wh - Xr1[1]) < 1e-9);
                CHECK(std::abs(zh / wh - Xr1[2]) < 1e-9);
            }
        }
    }
}

void test_hartley_uncalibrated() {
    const double K1[9] = {550.0, 0.0, 320.0, 0.0, 550.0, 240.0, 0.0, 0.0, 1.0};
    const double K2[9] = {540.0, 0.0, 310.0, 0.0, 540.0, 235.0, 0.0, 0.0, 1.0};
    const double w[3] = {0.06, -0.14, 0.05};
    double R[9]{};
    slimcv::lie::so3_exp(w, R);
    const double t[3] = {-0.25, 0.03, 0.04};

    // F = K2^{-T} [t]_x R K1^{-1}
    const double tx[9] = {0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0};
    double E[9]{};
    mat3_mul(tx, R, E);
    const double K1_inv[9] = {
        1.0 / K1[0], 0.0, -K1[2] / K1[0],
        0.0, 1.0 / K1[4], -K1[5] / K1[4],
        0.0, 0.0, 1.0
    };
    const double K2_invT[9] = {
        1.0 / K2[0], 0.0, 0.0,
        0.0, 1.0 / K2[4], 0.0,
        -K2[2] / K2[0], -K2[5] / K2[4], 1.0
    };
    double tmp[9]{}, F[9]{};
    mat3_mul(E, K1_inv, tmp);
    mat3_mul(K2_invT, tmp, F);

    std::mt19937_64 rng(77);
    std::uniform_real_distribution<double> xy_d(-0.5, 0.5);
    std::uniform_real_distribution<double> z_d(2.0, 5.0);
    constexpr std::size_t n_in = 40;
    constexpr std::size_t n_out = 6;
    std::vector<double> pts1((n_in + n_out) * 2), pts2((n_in + n_out) * 2);
    for (std::size_t i = 0; i < n_in; ++i) {
        const double Z = z_d(rng);
        const double X1[3] = {xy_d(rng) * Z, xy_d(rng) * Z, Z};
        double X2[3]{};
        mat3_vec(R, X1, X2);
        X2[0] += t[0]; X2[1] += t[1]; X2[2] += t[2];
        pts1[2 * i] = K1[0] * (X1[0] / X1[2]) + K1[2];
        pts1[2 * i + 1] = K1[4] * (X1[1] / X1[2]) + K1[5];
        pts2[2 * i] = K2[0] * (X2[0] / X2[2]) + K2[2];
        pts2[2 * i + 1] = K2[4] * (X2[1] / X2[2]) + K2[5];
    }
    for (std::size_t i = n_in; i < n_in + n_out; ++i) {
        pts1[2 * i] = 100.0 + 30.0 * static_cast<double>(i - n_in);
        pts1[2 * i + 1] = 100.0;
        pts2[2 * i] = 400.0;
        pts2[2 * i + 1] = 400.0;
    }

    const auto res = stereo_rectify_uncalibrated(
        pts1.data(), pts2.data(), n_in + n_out, F, 640, 480, 2.0);
    CHECK(res.ok);

    for (std::size_t i = 0; i < n_in; ++i) {
        const double p1[3] = {pts1[2 * i], pts1[2 * i + 1], 1.0};
        const double p2[3] = {pts2[2 * i], pts2[2 * i + 1], 1.0};
        double q1[3]{}, q2[3]{};
        mat3_vec(res.H1, p1, q1);
        mat3_vec(res.H2, p2, q2);
        const double y1 = q1[1] / q1[2];
        const double y2 = q2[1] / q2[2];
        CHECK(std::abs(y1 - y2) < 1e-8);
    }
}

void test_matcher_disparity_units_and_missing_depth() {
    // One disparity candidate gives an exact match wherever the right coordinate exists.
    constexpr int width = 8;
    const std::uint8_t image[width]{};
    const double guide[width]{};
    const double Q[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 500, 0, 0, 10, 0};
    StereoSgmOptions opt;
    opt.num_disparities = 1;
    opt.uniqueness_ratio = 0;
    opt.speckle_window_size = 0;
    for (int min_disp : {5, -3}) {
        opt.min_disparity = min_disp;
        double disp[width], filtered[width], xyz[width * 3];
        std::int16_t q4[width];
        CHECK(stereo_sgm_into(image, image, 1, width, disp, opt));
        CHECK(stereo_sgm_into(image, image, 1, width, q4, opt));
        CHECK(reproject_image_to_3d_into(disp, 1, width, Q, xyz, true, min_disp));
        for (int x = 0; x < width; ++x) {
            const bool matched = x - min_disp >= 0 && x - min_disp < width;
            CHECK(disp[x] == (matched ? min_disp : min_disp - 1));
            CHECK(q4[x] / 16.0 == disp[x]);
            const double depth = matched ? 50.0 / min_disp : 10000.0;
            CHECK(std::abs(xyz[3 * x + 2] - depth) < 1e-12);
        }

        // A flat guide lets valid matches fill the entire border without bias.
        CHECK(filter_disparity_wls_into(disp, guide, 1, width, 1, filtered, 8000.0, 1.5, min_disp));
        CHECK(reproject_image_to_3d_into(filtered, 1, width, Q, xyz, true, min_disp));
        for (int x = 0; x < width; ++x) {
            CHECK(std::abs(xyz[3 * x + 2] - 50.0 / min_disp) < 1e-10);
        }
    }
}

void test_slanted_plane_sgm_bm_wls_reproject() {
    constexpr std::size_t H = 120;
    constexpr std::size_t W = 200;

    // Create richly textured non-periodic bandlimited image (random grain smoothed with 3x3 + multi-scale waves)
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> noise(-65.0, 65.0);
    std::vector<double> raw_noise(H * W);
    for (double& v : raw_noise) v = noise(rng);

    std::vector<double> tex(H * W);
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            double n_sum = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                const std::size_t yy = static_cast<std::size_t>(std::clamp<int>(static_cast<int>(y) + dy, 0, static_cast<int>(H) - 1));
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::size_t xx = static_cast<std::size_t>(std::clamp<int>(static_cast<int>(x) + dx, 0, static_cast<int>(W) - 1));
                    n_sum += raw_noise[yy * W + xx];
                }
            }
            const double fx = static_cast<double>(x);
            const double fy = static_cast<double>(y);
            const double v = 128.0
                + 40.0 * std::sin(fx * 0.17 + fy * 0.11)
                + 30.0 * std::cos(fx * 0.29 - fy * 0.23)
                + 20.0 * std::sin(fx * 0.47 + fy * 0.41)
                + (n_sum / 9.0) * 1.5;
            tex[y * W + x] = std::clamp(v, 0.0, 255.0);
        }
    }

    auto sample_bilinear = [&](double y, double x) -> std::uint8_t {
        const double xc = std::clamp(x, 0.0, static_cast<double>(W - 1));
        const double yc = std::clamp(y, 0.0, static_cast<double>(H - 1));
        const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
        const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
        const std::size_t x1 = std::min(x0 + 1, W - 1);
        const std::size_t y1 = std::min(y0 + 1, H - 1);
        const double dx = xc - static_cast<double>(x0);
        const double dy = yc - static_cast<double>(y0);
        const double v00 = tex[y0 * W + x0];
        const double v10 = tex[y0 * W + x1];
        const double v01 = tex[y1 * W + x0];
        const double v11 = tex[y1 * W + x1];
        const double v = (1.0 - dy) * ((1.0 - dx) * v00 + dx * v10)
                       + dy * ((1.0 - dx) * v01 + dx * v11);
        return static_cast<std::uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
    };

    // Slanted plane disparity: d(y, x) = 50.0 + 0.05 * (x - W/2) + 0.02 * (y - H/2)
    // Ranges roughly from ~44 px to ~56 px (within default num_disparities=64).
    std::vector<std::uint8_t> left(H * W);
    std::vector<std::uint8_t> right(H * W);
    std::vector<double> gt_disp(H * W);

    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            left[y * W + x] = static_cast<std::uint8_t>(std::llround(tex[y * W + x]));
            const double d = 50.0
                + 0.05 * (static_cast<double>(x) - 0.5 * static_cast<double>(W))
                + 0.02 * (static_cast<double>(y) - 0.5 * static_cast<double>(H));
            gt_disp[y * W + x] = d;
            const double c_y = 50.0 - 0.05 * 0.5 * static_cast<double>(W)
                             + 0.02 * (static_cast<double>(y) - 0.5 * static_cast<double>(H));
            const double x_l = (static_cast<double>(x) + c_y) / 0.95;
            right[y * W + x] = sample_bilinear(static_cast<double>(y), x_l);
        }
    }

    StereoSgmOptions sgm_opt;
    sgm_opt.min_disparity = 0;
    sgm_opt.num_disparities = 64;
    sgm_opt.P1 = 10;
    sgm_opt.P2 = 120;
    sgm_opt.census_radius = 2;
    sgm_opt.mode = StereoSgmMode::sgm_8path;
    sgm_opt.uniqueness_ratio = 10;
    sgm_opt.disp12_max_diff = 1;
    sgm_opt.speckle_window_size = 64;
    sgm_opt.speckle_range = 2;

    std::vector<double> disp_sgm(H * W);
    CHECK(stereo_sgm_into(left.data(), right.data(), H, W, disp_sgm.data(), sgm_opt));

    std::vector<std::int16_t> disp_sgm_q4(H * W);
    CHECK(stereo_sgm_into(left.data(), right.data(), H, W, disp_sgm_q4.data(), sgm_opt));

    // Print deterministic bit-exact hash for AVX2 vs SLIMCV_DISABLE_SIMD=1 verification
    const std::uint64_t hash_f64 = fnv1a_bytes(disp_sgm.data(), disp_sgm.size() * sizeof(double));
    const std::uint64_t hash_q4 = fnv1a_bytes(disp_sgm_q4.data(), disp_sgm_q4.size() * sizeof(std::int16_t));
    std::cout << "has_avx2=" << (slimcv::has_avx2() ? 1 : 0)
              << " sgm_f64_hash=" << std::hex << hash_f64
              << " sgm_q4_hash=" << hash_q4 << std::dec << "\n";

    // Interior valid RMSE (< 0.15 px)
    double sq_sum = 0.0;
    std::size_t valid_cnt = 0;
    std::size_t interior_cnt = 0;
    for (std::size_t y = 6; y + 6 < H; ++y) {
        for (std::size_t x = 65; x + 6 < W; ++x) {
            ++interior_cnt;
            const double d = disp_sgm[y * W + x];
            if (d >= 0.0) {
                const double err = d - gt_disp[y * W + x];
                sq_sum += err * err;
                ++valid_cnt;
            }
        }
    }
    std::cout << "valid=" << valid_cnt << "/" << interior_cnt << "\n";
    CHECK(valid_cnt > (interior_cnt * 95) / 100);
    const double sgm_rmse = std::sqrt(sq_sum / static_cast<double>(valid_cnt));
    std::cout << "sgm_rmse=" << sgm_rmse << "\n";
    CHECK(sgm_rmse < 0.15);

    // StereoBM check
    StereoBmOptions bm_opt;
    bm_opt.num_disparities = 64;
    bm_opt.block_size = 9;
    bm_opt.uniqueness_ratio = 10;
    bm_opt.speckle_window_size = 50;
    bm_opt.speckle_range = 2;
    std::vector<double> disp_bm(H * W);
    CHECK(stereo_bm_into(left.data(), right.data(), H, W, disp_bm.data(), bm_opt));

    double bm_sq = 0.0;
    std::size_t bm_cnt = 0;
    for (std::size_t y = 8; y + 8 < H; ++y) {
        for (std::size_t x = 65; x + 8 < W; ++x) {
            const double d = disp_bm[y * W + x];
            if (d >= 0.0) {
                const double err = d - gt_disp[y * W + x];
                bm_sq += err * err;
                ++bm_cnt;
            }
        }
    }
    CHECK(bm_cnt > (interior_cnt * 85) / 100);
    const double bm_rmse = std::sqrt(bm_sq / static_cast<double>(bm_cnt));
    std::cout << "bm_rmse=" << bm_rmse << "\n";
    CHECK(bm_rmse < 0.35);

    // Reproject to 3D and verify relative depth error < 0.2%
    const double K[9] = {500.0, 0.0, 100.0, 0.0, 500.0, 60.0, 0.0, 0.0, 1.0};
    const double eye3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t_vec[3] = {-0.1, 0.0, 0.0}; // baseline 0.1 m
    const auto rect = stereo_rectify(K, nullptr, 0, K, nullptr, 0, static_cast<int>(W), static_cast<int>(H), eye3, t_vec);
    CHECK(rect.ok);

    // Refine with WLS (typical stereo -> WLS -> 3D pipeline) and verify < 0.2% depth error
    std::vector<double> left_f64(H * W);
    for (std::size_t i = 0; i < H * W; ++i) left_f64[i] = static_cast<double>(left[i]);
    std::vector<double> disp_wls(H * W);
    CHECK(filter_disparity_wls_into(disp_sgm.data(), left_f64.data(), H, W, 1, disp_wls.data(), 8000.0, 1.5));

    std::vector<double> xyz_sgm(H * W * 3);
    CHECK(reproject_image_to_3d_into(disp_sgm.data(), H, W, rect.Q, xyz_sgm.data(), true));
    std::vector<double> xyz_wls(H * W * 3);
    CHECK(reproject_image_to_3d_into(disp_wls.data(), H, W, rect.Q, xyz_wls.data(), true));

    double mean_rel_sgm = 0.0;
    double mean_rel_wls = 0.0;
    std::size_t z_cnt = 0;
    for (std::size_t y = 8; y + 8 < H; ++y) {
        for (std::size_t x = 65; x + 8 < W; ++x) {
            if (disp_sgm[y * W + x] < 0.0) continue;
            const double z_gt = (500.0 * 0.1) / gt_disp[y * W + x];
            mean_rel_sgm += std::abs(xyz_sgm[(y * W + x) * 3 + 2] - z_gt) / z_gt;
            mean_rel_wls += std::abs(xyz_wls[(y * W + x) * 3 + 2] - z_gt) / z_gt;
            ++z_cnt;
        }
    }
    mean_rel_sgm /= static_cast<double>(z_cnt);
    mean_rel_wls /= static_cast<double>(z_cnt);
    std::cout << "mean_rel_sgm=" << mean_rel_sgm << " mean_rel_wls=" << mean_rel_wls << "\n";
    CHECK(mean_rel_sgm < 0.0025);
    CHECK(mean_rel_wls < 0.002);

    // WLS hole-aware edge-preserving filter test
    std::vector<double> guide(H * W);
    std::vector<double> step_disp(H * W);
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            guide[y * W + x] = (x < W / 2) ? 30.0 : 210.0;
            step_disp[y * W + x] = (x < W / 2) ? 10.0 : 28.0;
        }
    }
    // Inject a 3x3 hole on the left side right next to the edge
    for (std::size_t y = 50; y < 53; ++y) {
        for (std::size_t x = W / 2 - 4; x < W / 2 - 1; ++x) {
            step_disp[y * W + x] = -1.0;
        }
    }
    std::vector<double> wls_out(H * W);
    CHECK(filter_disparity_wls_into(step_disp.data(), guide.data(), H, W, 1, wls_out.data(), 8000.0, 1.5));
    for (std::size_t y = 50; y < 53; ++y) {
        for (std::size_t x = W / 2 - 4; x < W / 2 - 1; ++x) {
            CHECK(std::abs(wls_out[y * W + x] - 10.0) < 1e-3);
        }
        CHECK(std::abs(wls_out[y * W + W / 2] - 28.0) < 1e-3);
    }
}

} // namespace

int main() {
    try {
        test_bouguet_rectify_and_reproject();
        test_hartley_uncalibrated();
        test_matcher_disparity_units_and_missing_depth();
        test_slanted_plane_sgm_bm_wls_reproject();
        std::cout << "All native stereo tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\n";
        return 1;
    }
}
