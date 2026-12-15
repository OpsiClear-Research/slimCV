#include "slimcv/calib3d_ba.hpp"
#include "slimcv/calib3d.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/stitch_panorama.hpp"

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

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

void test_bundle_adjust_pinhole_extrinsics_intrinsics_dist() {
    const std::size_t n_cams = 5;
    const std::size_t n_pts = 45;
    const double K_true[9] = {
        700.0, 0.0, 320.0,
        0.0, 705.0, 240.0,
        0.0, 0.0, 1.0
    };
    const std::vector<double> dist_true = {-0.18, 0.05, 0.001, -0.001, 0.0};

    std::vector<double> rvecs_true(n_cams * 3, 0.0);
    std::vector<double> tvecs_true(n_cams * 3, 0.0);
    for (std::size_t c = 0; c < n_cams; ++c) {
        const double ang = 0.12 * (static_cast<double>(c) - 2.0);
        rvecs_true[c * 3 + 0] = 0.05 * static_cast<double>(c % 2);
        rvecs_true[c * 3 + 1] = ang;
        rvecs_true[c * 3 + 2] = -0.03 * static_cast<double>(c);
        tvecs_true[c * 3 + 0] = -0.45 * static_cast<double>(c);
        tvecs_true[c * 3 + 1] = 0.08 * std::sin(static_cast<double>(c));
        tvecs_true[c * 3 + 2] = 0.2 * static_cast<double>(c % 3);
    }

    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> xy_d(-1.2, 1.2);
    std::uniform_real_distribution<double> z_d(3.5, 6.0);
    std::vector<double> pts_true(n_pts * 3);
    for (std::size_t p = 0; p < n_pts; ++p) {
        pts_true[p * 3 + 0] = xy_d(rng) + 0.4;
        pts_true[p * 3 + 1] = xy_d(rng);
        pts_true[p * 3 + 2] = z_d(rng);
    }

    std::vector<int> obs_cam;
    std::vector<int> obs_pt;
    std::vector<double> obs_uv;
    for (std::size_t c = 0; c < n_cams; ++c) {
        std::vector<double> uv(n_pts * 2);
        CHECK(slimcv::calib3d::project_points_rvec(
            pts_true.data(), n_pts,
            rvecs_true.data() + c * 3, tvecs_true.data() + c * 3,
            K_true, dist_true, slimcv::calib3d::DistortionModel::pinhole, uv.data()));
        for (std::size_t p = 0; p < n_pts; ++p) {
            obs_cam.push_back(static_cast<int>(c));
            obs_pt.push_back(static_cast<int>(p));
            obs_uv.push_back(uv[2 * p + 0]);
            obs_uv.push_back(uv[2 * p + 1]);
        }
    }

    std::normal_distribution<double> noise_pose(0.0, 0.02);
    std::normal_distribution<double> noise_pt(0.0, 0.04);
    std::vector<double> rvecs_init = rvecs_true;
    std::vector<double> tvecs_init = tvecs_true;
    for (std::size_t c = 1; c < n_cams; ++c) {
        for (int i = 0; i < 3; ++i) {
            rvecs_init[c * 3 + i] += noise_pose(rng);
            tvecs_init[c * 3 + i] += noise_pose(rng);
        }
    }
    std::vector<double> pts_init = pts_true;
    for (double& v : pts_init) {
        v += noise_pt(rng);
    }
    const double K_init[9] = {
        680.0, 0.0, 326.0,
        0.0, 720.0, 234.0,
        0.0, 0.0, 1.0
    };
    const std::vector<double> dist_init(5, 0.0);

    slimcv::calib3d::BundleAdjustOptions opts;
    opts.model = slimcv::calib3d::DistortionModel::pinhole;
    opts.fixed_cams = 1;
    opts.optimize_intrinsics = true;
    opts.optimize_distortion = true;
    opts.loss = slimcv::optimize::RobustLoss::trivial;
    opts.max_iters = 50;

    const auto res = slimcv::calib3d::bundle_adjust(
        n_cams, n_pts,
        rvecs_init.data(), tvecs_init.data(), K_init, dist_init, pts_init.data(),
        obs_cam.size(), obs_cam.data(), obs_pt.data(), obs_uv.data(), opts);

    std::cout << "BA pinhole: initial_rmse=" << res.initial_rmse
              << " final_rmse=" << res.final_rmse
              << " iters=" << res.iterations
              << " converged=" << res.converged << "\n";

    CHECK(res.initial_rmse > 5.0);
    CHECK(res.final_rmse < 1e-4);
    CHECK(res.converged);
    for (int i = 0; i < 3; ++i) {
        CHECK(std::abs(res.rvecs[i] - rvecs_init[i]) < 1e-12);
        CHECK(std::abs(res.tvecs[i] - tvecs_init[i]) < 1e-12);
    }
    CHECK(std::abs(res.dist_coeffs[0] - dist_true[0]) < 1e-2);
}

void test_bundle_adjust_fisheye_and_robust_outliers() {
    const std::size_t n_cams = 4;
    const std::size_t n_pts = 35;
    const double K_true[9] = {
        500.0, 0.0, 256.0,
        0.0, 500.0, 256.0,
        0.0, 0.0, 1.0
    };
    const std::vector<double> dist_true = {0.08, -0.02, 0.004, -0.001};

    std::vector<double> rvecs_true(n_cams * 3, 0.0);
    std::vector<double> tvecs_true(n_cams * 3, 0.0);
    for (std::size_t c = 0; c < n_cams; ++c) {
        rvecs_true[c * 3 + 1] = 0.14 * static_cast<double>(c);
        tvecs_true[c * 3 + 0] = -0.35 * static_cast<double>(c);
    }

    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> xy_d(-0.9, 0.9);
    std::uniform_real_distribution<double> z_d(2.8, 4.8);
    std::vector<double> pts_true(n_pts * 3);
    for (std::size_t p = 0; p < n_pts; ++p) {
        pts_true[p * 3 + 0] = xy_d(rng) + 0.3;
        pts_true[p * 3 + 1] = xy_d(rng);
        pts_true[p * 3 + 2] = z_d(rng);
    }

    std::vector<int> obs_cam;
    std::vector<int> obs_pt;
    std::vector<double> obs_uv;
    for (std::size_t c = 0; c < n_cams; ++c) {
        std::vector<double> uv(n_pts * 2);
        CHECK(slimcv::calib3d::project_points_rvec(
            pts_true.data(), n_pts,
            rvecs_true.data() + c * 3, tvecs_true.data() + c * 3,
            K_true, dist_true, slimcv::calib3d::DistortionModel::fisheye, uv.data()));
        for (std::size_t p = 0; p < n_pts; ++p) {
            obs_cam.push_back(static_cast<int>(c));
            obs_pt.push_back(static_cast<int>(p));
            obs_uv.push_back(uv[2 * p + 0]);
            obs_uv.push_back(uv[2 * p + 1]);
        }
    }

    // Inject 10% gross outliers on observations
    std::vector<double> obs_uv_noisy = obs_uv;
    for (std::size_t k = 0; k < obs_cam.size(); k += 10) {
        obs_uv_noisy[2 * k + 0] += 45.0;
        obs_uv_noisy[2 * k + 1] -= 35.0;
    }

    std::vector<double> rvecs_init = rvecs_true;
    std::vector<double> tvecs_init = tvecs_true;
    std::vector<double> pts_init = pts_true;
    std::normal_distribution<double> noise_p(0.0, 0.03);
    for (std::size_t c = 1; c < n_cams; ++c) {
        for (int i = 0; i < 3; ++i) {
            rvecs_init[c * 3 + i] += noise_p(rng);
            tvecs_init[c * 3 + i] += noise_p(rng);
        }
    }
    for (double& v : pts_init) {
        v += noise_p(rng);
    }

    slimcv::calib3d::BundleAdjustOptions opts;
    opts.model = slimcv::calib3d::DistortionModel::fisheye;
    opts.fixed_cams = 1;
    opts.optimize_intrinsics = false;
    opts.optimize_distortion = true;
    opts.loss = slimcv::optimize::RobustLoss::cauchy;
    opts.f_scale = 1.0;
    opts.max_iters = 50;

    const auto res = slimcv::calib3d::bundle_adjust(
        n_cams, n_pts,
        rvecs_init.data(), tvecs_init.data(), K_true, std::vector<double>(4, 0.0), pts_init.data(),
        obs_cam.size(), obs_cam.data(), obs_pt.data(), obs_uv_noisy.data(), opts);

    // Measure median clean reprojection error against clean ground truth observations
    std::vector<double> clean_errs;
    for (std::size_t c = 0; c < n_cams; ++c) {
        std::vector<double> uv(n_pts * 2);
        CHECK(slimcv::calib3d::project_points_rvec(
            res.points_3d.data(), n_pts,
            res.rvecs.data() + c * 3, res.tvecs.data() + c * 3,
            res.K.data(), res.dist_coeffs, slimcv::calib3d::DistortionModel::fisheye, uv.data()));
        for (std::size_t p = 0; p < n_pts; ++p) {
            const std::size_t k = c * n_pts + p;
            if (k % 10 != 0) {
                clean_errs.push_back(std::hypot(uv[2 * p] - obs_uv[2 * k], uv[2 * p + 1] - obs_uv[2 * k + 1]));
            }
        }
    }
    std::sort(clean_errs.begin(), clean_errs.end());
    const double median_inlier_err = clean_errs[clean_errs.size() / 2];
    std::cout << "BA fisheye Cauchy median inlier err=" << median_inlier_err << "\n";
    CHECK(median_inlier_err < 0.05);
}

void test_cylindrical_and_spherical_warps() {
    const std::size_t h = 49, w = 65, ch = 3;
    std::vector<double> img(h * w * ch);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            img[(y * w + x) * ch + 0] = static_cast<double>(x) / static_cast<double>(w - 1);
            img[(y * w + x) * ch + 1] = static_cast<double>(y) / static_cast<double>(h - 1);
            img[(y * w + x) * ch + 2] = 0.5;
        }
    }
    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);
    const double f = 60.0;

    std::vector<double> out_cyl(h * w * ch, -1.0);
    std::vector<double> out_sph(h * w * ch, -1.0);
    slimcv::RemapOptions ro;
    ro.order = slimcv::RemapOrder::linear;
    ro.border = slimcv::GaussianBorder::constant;
    ro.cval = 0.0;

    CHECK(slimcv::cylindrical_warp_into(img.data(), out_cyl.data(), slimcv::PixelType::float64,
                                        h, w, ch, f, cx, cy, ro));
    CHECK(slimcv::spherical_warp_into(img.data(), out_sph.data(), slimcv::PixelType::float64,
                                      h, w, ch, f, cx, cy, ro));

    // Center pixel must be invariant
    const std::size_t center_idx = (24 * w + 32) * ch;
    for (std::size_t c = 0; c < ch; ++c) {
        CHECK(std::abs(out_cyl[center_idx + c] - img[center_idx + c]) < 1e-12);
        CHECK(std::abs(out_sph[center_idx + c] - img[center_idx + c]) < 1e-12);
    }

    // Check cylindrical coordinates at (x = cx + 15, y = cy + 10)
    const double dx = 15.0, dy = 10.0;
    const double sx = f * std::tan(dx / f) + cx;
    const double sy = f * ((dy / f) / std::cos(dx / f)) + cy;
    const std::size_t test_idx = (static_cast<std::size_t>(cy + 10) * w + static_cast<std::size_t>(cx + 15)) * ch;
    CHECK(std::abs(out_cyl[test_idx + 0] - sx / static_cast<double>(w - 1)) < 1e-12);
    CHECK(std::abs(out_cyl[test_idx + 1] - sy / static_cast<double>(h - 1)) < 1e-12);
}

void test_stitch_panorama_synthetic() {
    // Render a rich non-periodic multi-scale textured scene with unique landmarks and extract 3 overlapping views.
    const int scene_h = 160;
    const int scene_w = 320;
    const int ch = 3;
    std::vector<double> scene(static_cast<std::size_t>(scene_h * scene_w * ch));
    for (int y = 0; y < scene_h; ++y) {
        for (int x = 0; x < scene_w; ++x) {
            const double fx = static_cast<double>(x);
            const double fy = static_cast<double>(y);
            // Non-periodic chirp + multi-scale directional waves
            const double p1 = 0.25 * std::sin(0.0012 * fx * fx + 0.03 * fy);
            const double p2 = 0.20 * std::cos(0.0009 * fy * fy + 0.05 * fx + 0.002 * fx * fy);
            const double p3 = 0.15 * std::sin(0.11 * fx + 0.07 * fy) * std::cos(0.037 * fx - 0.043 * fy);
            scene[static_cast<std::size_t>(y * scene_w + x) * ch + 0] = std::clamp(0.45 + p1 + p2, 0.0, 1.0);
            scene[static_cast<std::size_t>(y * scene_w + x) * ch + 1] = std::clamp(0.45 + p2 + p3, 0.0, 1.0);
            scene[static_cast<std::size_t>(y * scene_w + x) * ch + 2] = std::clamp(0.45 + p3 - p1, 0.0, 1.0);
        }
    }
    // Stamp deterministic distinct landmarks (circles and squares) across the panorama
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> rx_d(12, scene_w - 13);
    std::uniform_int_distribution<int> ry_d(12, scene_h - 13);
    std::uniform_int_distribution<int> rad_d(4, 11);
    std::uniform_real_distribution<double> col_d(0.05, 0.95);
    for (int k = 0; k < 65; ++k) {
        const int cx = rx_d(rng), cy = ry_d(rng), rad = rad_d(rng);
        const double r = col_d(rng), g = col_d(rng), b = col_d(rng);
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                if ((k % 2 == 0) && (dx * dx + dy * dy > rad * rad)) continue;
                const std::size_t p = static_cast<std::size_t>((cy + dy) * scene_w + (cx + dx)) * ch;
                scene[p + 0] = r;
                scene[p + 1] = g;
                scene[p + 2] = b;
            }
        }
    }

    const std::size_t vh = 120, vw = 140;
    const std::array<int, 3> x_offsets = {15, 85, 155};
    const std::array<double, 3> gains = {1.0, 0.85, 1.12};
    std::vector<std::vector<double>> views_buf(3, std::vector<double>(vh * vw * ch));
    std::vector<slimcv::StitchImageView> views(3);

    for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t y = 0; y < vh; ++y) {
            for (std::size_t x = 0; x < vw; ++x) {
                const int sy = static_cast<int>(y) + 20;
                const int sx = static_cast<int>(x) + x_offsets[k];
                const std::size_t sp = static_cast<std::size_t>(sy * scene_w + sx) * ch;
                const std::size_t dp = (y * vw + x) * ch;
                for (int c = 0; c < ch; ++c) {
                    views_buf[k][dp + static_cast<std::size_t>(c)] =
                        std::clamp(scene[sp + static_cast<std::size_t>(c)] * gains[k], 0.0, 1.0);
                }
            }
        }
        views[k] = slimcv::StitchImageView{views_buf[k].data(), vh, vw, ch};
    }

    for (auto proj : {slimcv::PanoramaProjection::cylindrical,
                      slimcv::PanoramaProjection::spherical,
                      slimcv::PanoramaProjection::planar}) {
        slimcv::StitchPanoramaOptions opt;
        opt.projection = proj;
        opt.blend_levels = 4;
        opt.gain_comp = true;
        opt.seam_method = slimcv::PanoramaSeamMethod::graphcut;

        const auto res = slimcv::stitch_panorama(views, opt);
        std::cout << "Stitch proj=" << static_cast<int>(proj)
                  << " out=(" << res.height << ", " << res.width << ", " << res.channels << ")\n";
        CHECK(res.success);
        CHECK(res.height >= (vh * 3) / 4);
        CHECK(res.width > vw + 80);
        CHECK(res.channels == ch);
        for (double v : res.image) {
            CHECK(std::isfinite(v));
            CHECK(v >= 0.0 && v <= 1.0);
        }
    }
}

}  // namespace

int main() {
    try {
        test_bundle_adjust_pinhole_extrinsics_intrinsics_dist();
        std::cout << "PASS 1\n" << std::flush;
        test_bundle_adjust_fisheye_and_robust_outliers();
        std::cout << "PASS 2\n" << std::flush;
        test_cylindrical_and_spherical_warps();
        std::cout << "PASS 3\n" << std::flush;
        test_stitch_panorama_synthetic();
        std::cout << "ALL test_ba_stitch_native checks PASSED\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
