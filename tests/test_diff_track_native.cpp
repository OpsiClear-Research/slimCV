#include "slimcv/anisotropic_diffusion.hpp"
#include "slimcv/tracking_corr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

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

double mean_val(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

void test_anisotropic_diffusion_pm_and_aos_stability() {
    const std::size_t h = 48, w = 48;
    const std::size_t n = h * w;

    // 1. Constant image preservation
    std::vector<double> constant(n, 0.42);
    std::vector<double> out(n, 0.0);
    for (auto m : {slimcv::DiffusionMethod::pm_g1, slimcv::DiffusionMethod::pm_g2, slimcv::DiffusionMethod::ced}) {
        for (auto s : {slimcv::DiffusionScheme::aos, slimcv::DiffusionScheme::explicit_scheme}) {
            CHECK(slimcv::anisotropic_diffusion_into(
                constant.data(), out.data(), h, w, 1, m, 0.1, 10, 0.25, 1.0, 4.0, s));
            for (double v : out) {
                CHECK_NEAR(v, 0.42, 1e-12);
            }
        }
    }

    // 2. Step edge + noise: reduces noise inside flat halves, preserves edge contrast, conserves mean, stable at large tau
    std::mt19937 rng(123);
    std::normal_distribution<double> noise(0.0, 0.05);
    std::vector<double> img(n);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double base = (x < w / 2) ? 0.2 : 0.8;
            img[y * w + x] = std::clamp(base + noise(rng), 0.0, 1.0);
        }
    }

    CHECK(slimcv::anisotropic_diffusion_into(
        img.data(), out.data(), h, w, 1,
        slimcv::DiffusionMethod::pm_g2, 0.05, 15, 0.5, 1.0, 4.0, slimcv::DiffusionScheme::aos));

    CHECK_NEAR(mean_val(out), mean_val(img), 1e-11);
    for (double v : out) {
        CHECK(std::isfinite(v) && v >= -1e-9 && v <= 1.0 + 1e-9);
    }

    auto region_std = [&](const std::vector<double>& a, std::size_t x0, std::size_t x1) {
        double s = 0.0, s2 = 0.0;
        std::size_t cnt = 0;
        for (std::size_t y = 4; y < h - 4; ++y) {
            for (std::size_t x = x0; x < x1; ++x) {
                const double v = a[y * w + x];
                s += v;
                s2 += v * v;
                ++cnt;
            }
        }
        const double mu = s / static_cast<double>(cnt);
        return std::sqrt(std::max(0.0, s2 / static_cast<double>(cnt) - mu * mu));
    };

    const double std_before = region_std(img, 2, w / 2 - 4);
    const double std_after = region_std(out, 2, w / 2 - 4);
    CHECK(std_after < std_before * 0.35);

    // Check edge jump remains crisp
    const double left_mean = out[(h / 2) * w + (w / 2 - 3)];
    const double right_mean = out[(h / 2) * w + (w / 2 + 2)];
    CHECK(right_mean - left_mean > 0.45);

    // Unconditional stability at large tau = 5.0
    std::vector<double> out_large_tau(n, 0.0);
    CHECK(slimcv::anisotropic_diffusion_into(
        img.data(), out_large_tau.data(), h, w, 1,
        slimcv::DiffusionMethod::pm_g1, 0.05, 10, 5.0, 1.0, 4.0, slimcv::DiffusionScheme::aos));
    CHECK_NEAR(mean_val(out_large_tau), mean_val(img), 1e-11);
    for (double v : out_large_tau) {
        CHECK(std::isfinite(v) && v >= -1e-9 && v <= 1.0 + 1e-9);
    }

    // 3. Multichannel HxWx3 + float32 overload
    std::vector<float> rgb(n * 3);
    std::vector<float> rgb_out(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        rgb[i * 3 + 0] = static_cast<float>(img[i]);
        rgb[i * 3 + 1] = static_cast<float>(img[i]);
        rgb[i * 3 + 2] = static_cast<float>(img[i]);
    }
    CHECK(slimcv::anisotropic_diffusion_into(
        rgb.data(), rgb_out.data(), h, w, 3,
        slimcv::DiffusionMethod::pm_g1, 0.1, 10, 0.25, 1.0, 4.0, slimcv::DiffusionScheme::aos));
    for (std::size_t i = 0; i < n; ++i) {
        CHECK_NEAR(rgb_out[i * 3 + 0], rgb_out[i * 3 + 1], 1e-6);
        CHECK_NEAR(rgb_out[i * 3 + 1], rgb_out[i * 3 + 2], 1e-6);
    }
}

void test_anisotropic_diffusion_ced() {
    const std::size_t h = 48, w = 48;
    const std::size_t n = h * w;
    std::vector<double> img(n);
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.04);

    // Horizontal stripes with noise
    for (std::size_t y = 0; y < h; ++y) {
        const double stripe = 0.5 + 0.3 * std::sin(2.0 * kPi * static_cast<double>(y) / 8.0);
        for (std::size_t x = 0; x < w; ++x) {
            img[y * w + x] = std::clamp(stripe + noise(rng), 0.0, 1.0);
        }
    }

    std::vector<double> out(n);
    CHECK(slimcv::anisotropic_diffusion_into(
        img.data(), out.data(), h, w, 1,
        slimcv::DiffusionMethod::ced, 0.05, 15, 0.25, 1.0, 3.0, slimcv::DiffusionScheme::aos));

    CHECK_NEAR(mean_val(out), mean_val(img), 1e-11);

    // Measure variation along x (should be very smooth along stripes) vs y (stripe contrast preserved)
    double var_along_x = 0.0;
    double var_along_y = 0.0;
    for (std::size_t y = 6; y < h - 6; ++y) {
        for (std::size_t x = 6; x < w - 6; ++x) {
            var_along_x += std::abs(out[y * w + x + 1] - out[y * w + x]);
            var_along_y += std::abs(out[(y + 1) * w + x] - out[y * w + x]);
        }
    }
    CHECK(var_along_x < var_along_y * 0.25);
}

void test_domain_transform_modes() {
    const std::size_t h = 40, w = 50;
    const std::size_t n = h * w;
    std::vector<double> constant(n, 0.75);
    std::vector<double> out(n, 0.0);

    for (auto mode : {slimcv::DomainTransformMode::rf, slimcv::DomainTransformMode::nc, slimcv::DomainTransformMode::ic}) {
        CHECK(slimcv::domain_transform_into(constant.data(), out.data(), h, w, 1, 10.0, 0.2, 3, mode));
        for (double v : out) {
            CHECK_NEAR(v, 0.75, 1e-12);
        }
    }

    // Noisy step edge: all 3 modes smooth noise and keep edge sharp
    std::mt19937 rng(99);
    std::normal_distribution<double> noise(0.0, 0.04);
    std::vector<double> img(n);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double base = (x < w / 2) ? 0.1 : 0.9;
            img[y * w + x] = std::clamp(base + noise(rng), 0.0, 1.0);
        }
    }
    for (auto mode : {slimcv::DomainTransformMode::rf, slimcv::DomainTransformMode::nc, slimcv::DomainTransformMode::ic}) {
        CHECK(slimcv::domain_transform_into(img.data(), out.data(), h, w, 1, 12.0, 0.15, 3, mode));
        const double left = out[(h / 2) * w + (w / 2 - 2)];
        const double right = out[(h / 2) * w + (w / 2 + 1)];
        CHECK(left < 0.25);
        CHECK(right > 0.75);
    }

    // Guide image filtering (3-channel guide filtering 1-channel src)
    std::vector<float> src_f32(n, 0.5f);
    std::vector<float> dst_f32(n, 0.0f);
    std::vector<float> guide_f32(n * 3, 0.0f);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            src_f32[y * w + x] = (x < w / 2) ? 0.2f : 0.8f;
            const float gv = (x < w / 2) ? 0.0f : 1.0f;
            guide_f32[(y * w + x) * 3 + 0] = gv;
            guide_f32[(y * w + x) * 3 + 1] = gv;
            guide_f32[(y * w + x) * 3 + 2] = gv;
        }
    }
    CHECK(slimcv::domain_transform_into(
        src_f32.data(), dst_f32.data(), h, w, 1, 10.0, 0.1, 3,
        slimcv::DomainTransformMode::rf, guide_f32.data(), 3));
    CHECK(dst_f32[(h / 2) * w + (w / 2 - 2)] < 0.35f);
    CHECK(dst_f32[(h / 2) * w + (w / 2 + 1)] > 0.65f);
}

void test_steerable_pyramid_reconstruction_and_selectivity() {
    const std::array<std::pair<std::size_t, std::size_t>, 2> shapes = {{{64, 64}, {45, 63}}};
    for (auto [h, w] : shapes) {
        const std::size_t n = h * w;
        std::vector<double> img(n);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                img[y * w + x] = 0.5 + 0.3 * std::sin(2.0 * kPi * static_cast<double>(x) / 11.0)
                                     + 0.2 * std::cos(2.0 * kPi * static_cast<double>(y) / 7.0);
            }
        }
        for (int n_orient : {3, 4}) {
            const auto res = slimcv::steerable_pyramid(img.data(), h, w, 1, 3, n_orient, true);
            CHECK(res.bands.size() == 3);
            CHECK(res.bands[0].size() == static_cast<std::size_t>(n_orient));
            CHECK(res.reconstructed.size() == n);

            double max_err = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                max_err = std::max(max_err, std::abs(res.reconstructed[i] - img[i]));
            }
            CHECK(max_err < 1e-12);

            // Parseval energy conservation
            auto energy = [](const std::vector<double>& v) {
                double e = 0.0;
                for (double x : v) e += x * x;
                return e;
            };
            double total_sub = energy(res.highpass) + energy(res.lowpass);
            for (const auto& sc : res.bands) {
                for (const auto& b : sc) {
                    total_sub += energy(b);
                }
            }
            CHECK_NEAR(total_sub, energy(img), 1e-10);
        }
    }

    // Orientation selectivity on vertical stripes (frequency along +x, theta = 0)
    const std::size_t h = 64, w = 64;
    std::vector<double> vert_stripes(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            vert_stripes[y * w + x] = std::sin(2.0 * kPi * static_cast<double>(x) / 8.0);
        }
    }
    const auto pyr = slimcv::steerable_pyramid(vert_stripes.data(), h, w, 1, 3, 4, false);
    auto band_energy = [](const std::vector<double>& v) {
        double e = 0.0;
        for (double x : v) e += x * x;
        return e;
    };
    const double e_deg0 = band_energy(pyr.bands[1][0]);
    const double e_deg90 = band_energy(pyr.bands[1][2]);
    CHECK(e_deg0 > e_deg90 * 100.0);
}

std::vector<std::uint8_t> make_moving_target_frame(
    std::size_t h,
    std::size_t w,
    std::size_t c,
    double cx,
    double cy,
    double obj_w,
    double obj_h) {
    std::vector<std::uint8_t> img(h * w * c, 20);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            // Subtle background texture
            const double bg = 25.0 + 10.0 * std::sin(0.2 * static_cast<double>(x)) * std::cos(0.2 * static_cast<double>(y));
            const double dx = static_cast<double>(x) - cx;
            const double dy = static_cast<double>(y) - cy;
            double val = bg;
            if (std::abs(dx) <= 0.5 * obj_w && std::abs(dy) <= 0.5 * obj_h) {
                // High-contrast textured target patch
                val = 140.0 + 70.0 * std::cos(0.6 * dx) * std::sin(0.6 * dy) + 30.0 * ((dx > 0) ? 1.0 : -1.0);
            }
            const auto u = static_cast<std::uint8_t>(std::clamp(val, 0.0, 255.0));
            for (std::size_t ch = 0; ch < c; ++ch) {
                if (c == 3 && ch == 1 && std::abs(dx) <= 0.5 * obj_w && std::abs(dy) <= 0.5 * obj_h) {
                    img[(y * w + x) * c + ch] = static_cast<std::uint8_t>(std::clamp(val * 0.6, 0.0, 255.0));
                } else {
                    img[(y * w + x) * c + ch] = u;
                }
            }
        }
    }
    return img;
}

void test_correlation_trackers() {
    const std::size_t h = 120, w = 160;
    const double obj_w = 28.0, obj_h = 28.0;
    const double x0 = 40.0, y0 = 30.0;
    const double vx = 2.5, vy = 1.5;

    // 1. MOSSE
    {
        slimcv::tracking::TrackerMOSSE mosse;
        CHECK(!mosse.init(static_cast<const std::uint8_t*>(nullptr), h, w, 1, {0, 0, 10, 10}));
        auto f0 = make_moving_target_frame(h, w, 1, x0 + 0.5 * obj_w, y0 + 0.5 * obj_h, obj_w, obj_h);
        CHECK(!mosse.init(f0.data(), h, w, 1, {10, 10, -5, 10}));
        CHECK(mosse.init(f0.data(), h, w, 1, {x0, y0, obj_w, obj_h}));

        slimcv::tracking::BBox pred{};
        for (int t = 1; t <= 8; ++t) {
            const double gx = x0 + vx * t;
            const double gy = y0 + vy * t;
            auto ft = make_moving_target_frame(h, w, 1, gx + 0.5 * obj_w, gy + 0.5 * obj_h, obj_w, obj_h);
            CHECK(mosse.update(ft.data(), h, w, 1, pred));
            CHECK_NEAR(pred.x + 0.5 * pred.w, gx + 0.5 * obj_w, 2.0);
            CHECK_NEAR(pred.y + 0.5 * pred.h, gy + 0.5 * obj_h, 2.0);
        }
    }

    // 2. KCF (both HOG and raw)
    for (const std::string& feat : {"hog", "raw"}) {
        slimcv::tracking::TrackerKCF kcf(feat, 0.02, 0.6, 1e-4);
        auto f0 = make_moving_target_frame(h, w, 3, x0 + 0.5 * obj_w, y0 + 0.5 * obj_h, obj_w, obj_h);
        CHECK(kcf.init(f0.data(), h, w, 3, {x0, y0, obj_w, obj_h}));

        slimcv::tracking::BBox pred{};
        for (int t = 1; t <= 8; ++t) {
            const double gx = x0 + vx * t;
            const double gy = y0 + vy * t;
            auto ft = make_moving_target_frame(h, w, 3, gx + 0.5 * obj_w, gy + 0.5 * obj_h, obj_w, obj_h);
            CHECK(kcf.update(ft.data(), h, w, 3, pred));
            CHECK_NEAR(pred.x + 0.5 * pred.w, gx + 0.5 * obj_w, 2.5);
            CHECK_NEAR(pred.y + 0.5 * pred.h, gy + 0.5 * obj_h, 2.5);
        }
    }

    // 3. CSRT
    {
        slimcv::tracking::TrackerCSRT csrt(9, 3.0);
        auto f0 = make_moving_target_frame(h, w, 3, x0 + 0.5 * obj_w, y0 + 0.5 * obj_h, obj_w, obj_h);
        CHECK(csrt.init(f0.data(), h, w, 3, {x0, y0, obj_w, obj_h}));

        slimcv::tracking::BBox pred{};
        for (int t = 1; t <= 8; ++t) {
            const double gx = x0 + vx * t;
            const double gy = y0 + vy * t;
            auto ft = make_moving_target_frame(h, w, 3, gx + 0.5 * obj_w, gy + 0.5 * obj_h, obj_w, obj_h);
            CHECK(csrt.update(ft.data(), h, w, 3, pred));
            CHECK_NEAR(pred.x + 0.5 * pred.w, gx + 0.5 * obj_w, 2.5);
            CHECK_NEAR(pred.y + 0.5 * pred.h, gy + 0.5 * obj_h, 2.5);
        }
    }
}

void test_mean_shift_and_camshift() {
    const std::size_t h = 80, w = 100;
    std::vector<double> prob(h * w, 0.0);
    const double true_cx = 60.0, true_cy = 44.0;
    const double sig_maj = 5.0, sig_min = 2.0;
    const double theta = kPi / 4.0; // 45 degrees
    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = static_cast<double>(x) - true_cx;
            const double dy = static_cast<double>(y) - true_cy;
            const double u = ct * dx + st * dy;
            const double v = -st * dx + ct * dy;
            prob[y * w + x] = std::exp(-0.5 * ((u * u) / (sig_maj * sig_maj) + (v * v) / (sig_min * sig_min)));
        }
    }

    // Start off-center
    const slimcv::tracking::BBox init_win{45.0, 30.0, 24.0, 24.0};
    const auto ms = slimcv::tracking::mean_shift_track(prob.data(), h, w, init_win, 20, 0.5);
    CHECK(ms.iters >= 1 && ms.iters <= 20);
    CHECK_NEAR(ms.window.x + 0.5 * (ms.window.w - 1.0), true_cx, 1.0);
    CHECK_NEAR(ms.window.y + 0.5 * (ms.window.h - 1.0), true_cy, 1.0);

    const auto cs = slimcv::tracking::camshift(prob.data(), h, w, init_win, 20, 0.5);
    CHECK_NEAR(cs.ellipse.cx, true_cx, 0.5);
    CHECK_NEAR(cs.ellipse.cy, true_cy, 0.5);
    CHECK_NEAR(cs.ellipse.angle_deg, 45.0, 2.0);
    CHECK(cs.ellipse.w > cs.ellipse.h * 1.8);
    CHECK_NEAR(cs.ellipse.w, 4.0 * sig_maj, 1.5);
    CHECK_NEAR(cs.ellipse.h, 4.0 * sig_min, 1.0);

    // Scale invariance: uint8 [0..255] gives same angle and center
    std::vector<std::uint8_t> prob_u8(h * w);
    for (std::size_t i = 0; i < h * w; ++i) {
        prob_u8[i] = static_cast<std::uint8_t>(std::llround(prob[i] * 255.0));
    }
    const auto cs_u8 = slimcv::tracking::camshift(prob_u8.data(), h, w, init_win, 20, 0.5);
    CHECK_NEAR(cs_u8.ellipse.cx, cs.ellipse.cx, 0.2);
    CHECK_NEAR(cs_u8.ellipse.cy, cs.ellipse.cy, 0.2);
    CHECK_NEAR(cs_u8.ellipse.angle_deg, cs.ellipse.angle_deg, 1.0);
}

} // namespace

int main() {
    test_anisotropic_diffusion_pm_and_aos_stability();
    test_anisotropic_diffusion_ced();
    test_domain_transform_modes();
    test_steerable_pyramid_reconstruction_and_selectivity();
    test_correlation_trackers();
    test_mean_shift_and_camshift();
    std::cout << "All test_diff_track_native checks passed.\n";
    return 0;
}
