#include "slimcv/usac.hpp"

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

using namespace slimcv;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

double compute_f1(const std::vector<std::uint8_t>& pred, const std::vector<std::uint8_t>& gt) {
    std::size_t tp = 0, fp = 0, fn = 0;
    for (std::size_t i = 0; i < gt.size(); ++i) {
        const bool p = pred[i] != 0;
        const bool g = gt[i] != 0;
        if (p && g) ++tp;
        else if (p && !g) ++fp;
        else if (!p && g) ++fn;
    }
    if (tp == 0) return 0.0;
    return (2.0 * static_cast<double>(tp)) / static_cast<double>(2 * tp + fp + fn);
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

double min_abs_diff_up_to_sign(const std::vector<double>& a, const std::vector<double>& b) {
    CHECK(a.size() == b.size());
    double pos = 0.0, neg = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        pos = std::max(pos, std::abs(a[i] - b[i]));
        neg = std::max(neg, std::abs(a[i] + b[i]));
    }
    return std::min(pos, neg);
}

std::vector<double> normalize_vec(std::vector<double> v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    s = std::sqrt(s);
    for (double& x : v) x /= s;
    return v;
}

// Synthetic 3D points projected through two calibrated cameras (K = I).
void make_epipolar_pair(std::size_t n_inliers, std::size_t n_outliers, bool pixel_scale,
                        std::uint64_t seed, std::vector<double>& pts1, std::vector<double>& pts2,
                        std::vector<std::uint8_t>& gt_mask, std::vector<double>& gt_matrix) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> xy_dist(-1.0, 1.0);
    std::uniform_real_distribution<double> z_dist(3.0, 8.0);

    // Rotation around Y by 0.25 rad and X by -0.1 rad, translation t = [0.6, -0.2, 0.3].
    const double ay = 0.25, ax = -0.1;
    const double cy = std::cos(ay), sy = std::sin(ay);
    const double cx = std::cos(ax), sx = std::sin(ax);
    // R = Rx * Ry
    const double R[9] = {
        cy,      0.0,  sy,
        sx * sy, cx,  -sx * cy,
       -cx * sy, sx,   cx * cy
    };
    const double t[3] = {0.6, -0.2, 0.3};
    // [t]_x * R
    const double tx[9] = {
        0.0,  -t[2],  t[1],
        t[2],  0.0,  -t[0],
       -t[1],  t[0],  0.0
    };
    double E[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            E[3 * r + c] = tx[3 * r] * R[c] + tx[3 * r + 1] * R[3 + c] + tx[3 * r + 2] * R[6 + c];
        }
    }

    const double K[9] = {
        pixel_scale ? 600.0 : 1.0, 0.0, pixel_scale ? 320.0 : 0.0,
        0.0, pixel_scale ? 600.0 : 1.0, pixel_scale ? 240.0 : 0.0,
        0.0, 0.0, 1.0
    };
    const double K_inv[9] = {
        pixel_scale ? (1.0 / 600.0) : 1.0, 0.0, pixel_scale ? (-320.0 / 600.0) : 0.0,
        0.0, pixel_scale ? (1.0 / 600.0) : 1.0, pixel_scale ? (-240.0 / 600.0) : 0.0,
        0.0, 0.0, 1.0
    };
    // F = K^{-T} E K^{-1}
    double tmp[9]{}, F[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[3 * r + c] = E[3 * r] * K_inv[c] + E[3 * r + 1] * K_inv[3 + c] + E[3 * r + 2] * K_inv[6 + c];
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F[3 * r + c] = K_inv[r] * tmp[c] + K_inv[3 + r] * tmp[3 + c] + K_inv[6 + r] * tmp[6 + c];
        }
    }
    gt_matrix = normalize_vec(std::vector<double>(F, F + 9));

    const std::size_t total = n_inliers + n_outliers;
    pts1.resize(total * 2);
    pts2.resize(total * 2);
    gt_mask.assign(total, 0);

    for (std::size_t i = 0; i < n_inliers; ++i) {
        const double Z = z_dist(rng);
        const double X = xy_dist(rng) * 0.6 * Z;
        const double Y = xy_dist(rng) * 0.6 * Z;
        const double X2 = R[0] * X + R[1] * Y + R[2] * Z + t[0];
        const double Y2 = R[3] * X + R[4] * Y + R[5] * Z + t[1];
        const double Z2 = R[6] * X + R[7] * Y + R[8] * Z + t[2];
        const double x1 = K[0] * (X / Z) + K[2];
        const double y1 = K[4] * (Y / Z) + K[5];
        const double x2 = K[0] * (X2 / Z2) + K[2];
        const double y2 = K[4] * (Y2 / Z2) + K[5];
        pts1[2 * i] = x1;
        pts1[2 * i + 1] = y1;
        pts2[2 * i] = x2;
        pts2[2 * i + 1] = y2;
        gt_mask[i] = 1;
    }

    const double out_range = pixel_scale ? 400.0 : 1.0;
    std::uniform_real_distribution<double> out_dist(-out_range, out_range);
    for (std::size_t i = n_inliers; i < total; ++i) {
        pts1[2 * i] = (pixel_scale ? 320.0 : 0.0) + out_dist(rng);
        pts1[2 * i + 1] = (pixel_scale ? 240.0 : 0.0) + out_dist(rng);
        pts2[2 * i] = (pixel_scale ? 320.0 : 0.0) + out_dist(rng);
        pts2[2 * i + 1] = (pixel_scale ? 240.0 : 0.0) + out_dist(rng);
    }
}

void test_homography_all_modes() {
    const std::vector<double> H_true = {
        1.15, -0.22, 35.0,
        0.18,  0.94, -18.0,
        0.0004, -0.0003, 1.0
    };
    std::mt19937_64 rng(101);
    std::uniform_real_distribution<double> coord_dist(0.0, 500.0);

    // 1. Clean recovery.
    {
        const std::size_t n = 40;
        std::vector<double> src(2 * n), dst(2 * n);
        for (std::size_t i = 0; i < n; ++i) {
            const double x = coord_dist(rng), y = coord_dist(rng);
            const double z = H_true[6] * x + H_true[7] * y + H_true[8];
            src[2 * i] = x; src[2 * i + 1] = y;
            dst[2 * i] = (H_true[0] * x + H_true[1] * y + H_true[2]) / z;
            dst[2 * i + 1] = (H_true[3] * x + H_true[4] * y + H_true[5]) / z;
        }
        const auto res = usac_homography(src.data(), dst.data(), n);
        CHECK(res.success);
        CHECK(res.inlier_count == n);
        CHECK(max_abs_diff(res.model, H_true) < 1e-4);
    }

    // 2. 55% outliers across all score modes and samplers (shuffled!).
    {
        const std::size_t n_in = 45, n_out = 55, n = n_in + n_out;
        std::vector<std::size_t> perm(n);
        for (std::size_t i = 0; i < n; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);

        std::vector<double> src(2 * n), dst(2 * n);
        std::vector<std::uint8_t> gt(n, 0);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t idx = perm[k];
            const double x = coord_dist(rng), y = coord_dist(rng);
            src[2 * idx] = x; src[2 * idx + 1] = y;
            if (k < n_in) {
                const double z = H_true[6] * x + H_true[7] * y + H_true[8];
                dst[2 * idx] = (H_true[0] * x + H_true[1] * y + H_true[2]) / z;
                dst[2 * idx + 1] = (H_true[3] * x + H_true[4] * y + H_true[5]) / z;
                gt[idx] = 1;
            } else {
                dst[2 * idx] = coord_dist(rng) + 120.0;
                dst[2 * idx + 1] = coord_dist(rng) - 110.0;
            }
        }

        const UsacScore scores[] = {UsacScore::ransac, UsacScore::msac, UsacScore::magsac_pp};
        const UsacSampler samplers[] = {UsacSampler::uniform, UsacSampler::prosac, UsacSampler::napsac};
        for (auto sc : scores) {
            for (auto sm : samplers) {
                UsacOptions opt;
                opt.score = sc;
                opt.sampler = sm;
                opt.threshold = 2.5;
                opt.max_iterations = 5000;
                opt.napsac_radius = 120.0;
                opt.seed = 42;
                const auto res = usac_homography(src.data(), dst.data(), n, opt);
                CHECK(res.success);
                CHECK(compute_f1(res.inliers, gt) > 0.95);
                CHECK(max_abs_diff(res.model, H_true) < 1e-4);
            }
        }
    }
}

void test_fundamental_and_essential() {
    // Fundamental: clean + 45% outliers.
    {
        std::vector<double> pts1, pts2, gt_F;
        std::vector<std::uint8_t> gt_mask;
        make_epipolar_pair(66, 54, true, 2024, pts1, pts2, gt_mask, gt_F);

        const auto clean = usac_fundamental(pts1.data(), pts2.data(), 66);
        CHECK(clean.success);
        CHECK(clean.inlier_count == 66);
        CHECK(min_abs_diff_up_to_sign(clean.model, gt_F) < 1e-4);

        for (auto sc : {UsacScore::ransac, UsacScore::msac, UsacScore::magsac_pp}) {
            UsacOptions opt;
            opt.score = sc;
            opt.sampler = UsacSampler::prosac;
            opt.threshold = 1.5;
            opt.max_iterations = 5000;
            opt.seed = 77;
            const auto res = usac_fundamental(pts1.data(), pts2.data(), pts1.size() / 2, opt);
            CHECK(res.success);
            CHECK(compute_f1(res.inliers, gt_mask) > 0.95);
            CHECK(min_abs_diff_up_to_sign(res.model, gt_F) < 1e-4);
        }
    }

    // Essential: clean + 45% outliers in normalized coordinates.
    {
        std::vector<double> pts1, pts2, gt_E;
        std::vector<std::uint8_t> gt_mask;
        make_epipolar_pair(70, 50, false, 3030, pts1, pts2, gt_mask, gt_E);

        UsacOptions opt;
        opt.threshold = 0.001;
        opt.max_iterations = 5000;
        opt.seed = 99;

        const auto clean = usac_essential(pts1.data(), pts2.data(), 70, opt);
        CHECK(clean.success);
        CHECK(clean.inlier_count == 70);
        CHECK(min_abs_diff_up_to_sign(clean.model, gt_E) < 1e-4);

        for (auto sc : {UsacScore::ransac, UsacScore::msac, UsacScore::magsac_pp}) {
            opt.score = sc;
            const auto res = usac_essential(pts1.data(), pts2.data(), pts1.size() / 2, opt);
            CHECK(res.success);
            CHECK(compute_f1(res.inliers, gt_mask) > 0.95);
            CHECK(min_abs_diff_up_to_sign(res.model, gt_E) < 1e-4);
        }
    }
}

void test_affine_and_similarity() {
    std::mt19937_64 rng(555);
    std::uniform_real_distribution<double> coord_dist(-100.0, 100.0);

    // Affine
    {
        const std::vector<double> A_true = {
            1.25, -0.35, 14.5,
            0.40,  0.85, -9.2,
            0.0,   0.0,   1.0
        };
        const std::size_t n_in = 50, n_out = 60, n = n_in + n_out;
        std::vector<double> src(2 * n), dst(2 * n);
        std::vector<std::uint8_t> gt(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double x = coord_dist(rng), y = coord_dist(rng);
            src[2 * i] = x; src[2 * i + 1] = y;
            if (i < n_in) {
                dst[2 * i] = A_true[0] * x + A_true[1] * y + A_true[2];
                dst[2 * i + 1] = A_true[3] * x + A_true[4] * y + A_true[5];
                gt[i] = 1;
            } else {
                dst[2 * i] = coord_dist(rng) + 300.0;
                dst[2 * i + 1] = coord_dist(rng) - 300.0;
            }
        }
        const auto clean = usac_affine2d(src.data(), dst.data(), n_in);
        CHECK(clean.success);
        CHECK(max_abs_diff(clean.model, A_true) < 1e-4);

        const auto robust = usac_affine2d(src.data(), dst.data(), n);
        CHECK(robust.success);
        CHECK(compute_f1(robust.inliers, gt) > 0.95);
        CHECK(max_abs_diff(robust.model, A_true) < 1e-4);
    }

    // Similarity
    {
        const double theta = 0.6, scale = 1.4;
        const double a = scale * std::cos(theta), b = scale * std::sin(theta);
        const std::vector<double> S_true = {
            a, -b, 22.0,
            b,  a, -11.0,
            0.0, 0.0, 1.0
        };
        const std::size_t n_in = 40, n_out = 55, n = n_in + n_out;
        std::vector<double> src(2 * n), dst(2 * n);
        std::vector<std::uint8_t> gt(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double x = coord_dist(rng), y = coord_dist(rng);
            src[2 * i] = x; src[2 * i + 1] = y;
            if (i < n_in) {
                dst[2 * i] = S_true[0] * x + S_true[1] * y + S_true[2];
                dst[2 * i + 1] = S_true[3] * x + S_true[4] * y + S_true[5];
                gt[i] = 1;
            } else {
                dst[2 * i] = coord_dist(rng) + 250.0;
                dst[2 * i + 1] = coord_dist(rng) - 250.0;
            }
        }
        const auto res = usac_similarity2d(src.data(), dst.data(), n);
        CHECK(res.success);
        CHECK(compute_f1(res.inliers, gt) > 0.95);
        CHECK(max_abs_diff(res.model, S_true) < 1e-4);
    }
}

void test_line_and_plane_and_determinism() {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> t_dist(-50.0, 50.0);
    std::uniform_real_distribution<double> out_dist(30.0, 120.0);

    // 2D Line: 3x - 4y + 10 = 0 -> [0.6, -0.8, 2.0]
    {
        const std::vector<double> gt_line = {0.6, -0.8, 2.0};
        const std::size_t n_in = 50, n_out = 60, n = n_in + n_out;
        std::vector<double> pts(2 * n);
        std::vector<std::uint8_t> gt(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double x = t_dist(rng);
            if (i < n_in) {
                pts[2 * i] = x;
                pts[2 * i + 1] = (0.6 * x + 2.0) / 0.8;
                gt[i] = 1;
            } else {
                pts[2 * i] = x;
                pts[2 * i + 1] = (0.6 * x + 2.0) / 0.8 + ((i % 2 == 0) ? out_dist(rng) : -out_dist(rng));
            }
        }
        UsacOptions opt;
        opt.threshold = 1.0;
        opt.seed = 123;
        const auto res1 = usac_line2d(pts.data(), n, opt);
        const auto res2 = usac_line2d(pts.data(), n, opt);
        CHECK(res1.success);
        CHECK(compute_f1(res1.inliers, gt) > 0.95);
        CHECK(min_abs_diff_up_to_sign(res1.model, gt_line) < 1e-4);
        CHECK(res1.model == res2.model);
        CHECK(res1.inliers == res2.inliers);
        CHECK(res1.weights == res2.weights);
        CHECK(res1.iterations == res2.iterations);
    }

    // 3D Plane: [1/sqrt(14), 2/sqrt(14), 3/sqrt(14), -6/sqrt(14)]
    {
        const double inv = 1.0 / std::sqrt(14.0);
        const std::vector<double> gt_plane = {1.0 * inv, 2.0 * inv, 3.0 * inv, -6.0 * inv};
        const std::size_t n_in = 60, n_out = 75, n = n_in + n_out;
        std::vector<double> pts(3 * n);
        std::vector<std::uint8_t> gt(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double x = t_dist(rng), y = t_dist(rng);
            const double z = (6.0 - x - 2.0 * y) / 3.0;
            pts[3 * i] = x;
            pts[3 * i + 1] = y;
            if (i < n_in) {
                pts[3 * i + 2] = z;
                gt[i] = 1;
            } else {
                pts[3 * i + 2] = z + ((i % 2 == 0) ? out_dist(rng) : -out_dist(rng));
            }
        }
        UsacOptions opt;
        opt.threshold = 1.0;
        opt.sampler = UsacSampler::napsac;
        opt.napsac_radius = 25.0;
        opt.seed = 456;
        const auto res1 = usac_plane3d(pts.data(), n, opt);
        const auto res2 = usac_plane3d(pts.data(), n, opt);
        CHECK(res1.success);
        CHECK(compute_f1(res1.inliers, gt) > 0.95);
        CHECK(min_abs_diff_up_to_sign(res1.model, gt_plane) < 1e-4);
        CHECK(res1.model == res2.model);
        CHECK(res1.inliers == res2.inliers);
    }
}

void test_edge_cases() {
    const double pts[4] = {0.0, 0.0, 1.0, 1.0};
    CHECK(!usac_line2d(pts, 1).success);
    CHECK(!usac_homography(pts, pts, 2).success);

    UsacOptions bad_opt;
    bad_opt.threshold = -1.0;
    CHECK(!usac_line2d(pts, 2, bad_opt).success);

    // Exact minimal sample (n == 2 for line).
    const auto exact2 = usac_line2d(pts, 2);
    CHECK(exact2.success);
    CHECK(exact2.inlier_count == 2);
}

}  // namespace

int main() {
    try {
        test_homography_all_modes();
        test_fundamental_and_essential();
        test_affine_and_similarity();
        test_line_and_plane_and_determinism();
        test_edge_cases();
        std::cout << "test_usac_native: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
