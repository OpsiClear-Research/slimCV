#include "slimcv/document_dewarp.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

template <typename Fn>
void expect_throws_invalid(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

template <typename Fn>
void expect_throws_runtime(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

// Renders synthetic skewed text-line bars with clockwise skew +angle_deg (dy/dx = tan(angle)).
std::vector<std::uint8_t> make_skewed_lines_u8(
    std::size_t h,
    std::size_t w,
    double angle_deg,
    bool dark_on_light = true) {
    const std::uint8_t bg = dark_on_light ? 255 : 0;
    const std::uint8_t fg = dark_on_light ? 15 : 240;
    std::vector<std::uint8_t> img(h * w, bg);

    const double rad = angle_deg * (kPi / 180.0);
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);

    for (std::size_t r = 0; r < h; ++r) {
        const double dy = static_cast<double>(r) - cy;
        for (std::size_t col = 0; col < w; ++col) {
            const double dx = static_cast<double>(col) - cx;
            // Inverse rotate by +angle so forward line tilts by +angle_deg (dy/dx = +tan(angle))
            const double u = dx * c + dy * s;
            const double v = -dx * s + dy * c;
            if (std::abs(u) < 0.36 * static_cast<double>(w) &&
                std::abs(v) < 0.36 * static_cast<double>(h)) {
                const double period = std::fmod(v + 500.0, 22.0);
                // Break line into word-like segments
                const double word = std::fmod(u + 500.0, 28.0);
                if (period < 5.0 && word < 21.0) {
                    img[r * w + col] = fg;
                }
            }
        }
    }
    return img;
}

void test_skew_estimation_and_deskew() {
    const std::size_t h = 240;
    const std::size_t w = 320;
    const std::array<double, 5> angles{-12.4, -5.2, 0.0, 7.35, 14.8};

    for (double true_ang : angles) {
        const auto img = make_skewed_lines_u8(h, w, true_ang, true);
        const double est = slimcv::estimate_skew_angle(img.data(), slimcv::PixelType::uint8, h, w, 1);
        assert(std::abs(est - true_ang) < 0.12);

        std::vector<std::uint8_t> deskewed(h * w, 0);
        const bool ok = slimcv::deskew_document_into(
            img.data(), deskewed.data(), slimcv::PixelType::uint8, h, w, 1);
        assert(ok);

        const double residual = slimcv::estimate_skew_angle(
            deskewed.data(), slimcv::PixelType::uint8, h, w, 1);
        assert(std::abs(residual) < 0.15);
    }

    // Bright-on-dark + RGB float32 test
    const auto dark_bg = make_skewed_lines_u8(h, w, 6.25, false);
    std::vector<float> rgb(h * w * 3, 0.0f);
    for (std::size_t i = 0; i < h * w; ++i) {
        const float v = static_cast<float>(dark_bg[i]) / 255.0f;
        rgb[i * 3 + 0] = v;
        rgb[i * 3 + 1] = v * 0.9f;
        rgb[i * 3 + 2] = v * 0.8f;
    }
    const double est_rgb = slimcv::estimate_skew_angle(rgb.data(), slimcv::PixelType::float32, h, w, 3);
    assert(std::abs(est_rgb - 6.25) < 0.12);

    std::vector<float> deskew_rgb(h * w * 3, 0.0f);
    slimcv::DocumentDeskewOptions dopts;
    dopts.cval = 0.0;
    assert(slimcv::deskew_document_into(
        rgb.data(), deskew_rgb.data(), slimcv::PixelType::float32, h, w, 3, dopts));
    const double res_rgb = slimcv::estimate_skew_angle(
        deskew_rgb.data(), slimcv::PixelType::float32, h, w, 3);
    assert(std::abs(res_rgb) < 0.15);

    // Blank image -> 0.0
    std::vector<std::uint8_t> blank(64 * 64, 200);
    assert(slimcv::estimate_skew_angle(blank.data(), slimcv::PixelType::uint8, 64, 64, 1) == 0.0);
}

bool point_in_quad(double x, double y, const std::array<std::array<double, 2>, 4>& q) {
    double sign = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& a = q[i];
        const auto& b = q[(i + 1) % 4];
        const double cr = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        if (sign == 0.0) sign = cr;
        else if (sign * cr < 0.0) return false;
    }
    return true;
}

void test_detect_and_warp_quad() {
    const std::size_t h = 240;
    const std::size_t w = 320;
    const std::array<std::array<double, 2>, 4> gt_quad{{
        {52.0, 34.0},
        {262.0, 48.0},
        {284.0, 202.0},
        {36.0, 192.0},
    }};

    std::vector<std::uint8_t> img(h * w, 20);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            if (point_in_quad(static_cast<double>(c), static_cast<double>(r), gt_quad)) {
                img[r * w + c] = 235;
            }
        }
    }
    // Add interior dark lines so detector must ignore internal features
    for (std::size_t r = 75; r < 165; r += 18) {
        for (std::size_t c = 90; c < 230; ++c) {
            for (std::size_t dr = 0; dr < 3; ++dr) {
                img[(r + dr) * w + c] = 30;
            }
        }
    }

    const auto detected = slimcv::detect_document_quad(
        img.data(), slimcv::PixelType::uint8, h, w, 1, 0.1);
    for (std::size_t i = 0; i < 4; ++i) {
        const double err = std::hypot(detected[i][0] - gt_quad[i][0], detected[i][1] - gt_quad[i][1]);
        assert(err < 3.5);
    }

    const auto auto_sz = slimcv::compute_quad_output_shape(detected);
    assert(auto_sz[0] > 140 && auto_sz[1] > 200);

    std::vector<std::uint8_t> rectified(auto_sz[0] * auto_sz[1], 0);
    assert(slimcv::warp_document_quad_into(
        img.data(), rectified.data(), slimcv::PixelType::uint8,
        h, w, 1, detected, auto_sz[0], auto_sz[1]));

    // Interior of rectified page should be bright (~235) away from dark lines
    double corner_sum = 0.0;
    corner_sum += static_cast<double>(rectified[10 * auto_sz[1] + 10]);
    corner_sum += static_cast<double>(rectified[10 * auto_sz[1] + (auto_sz[1] - 11)]);
    corner_sum += static_cast<double>(rectified[(auto_sz[0] - 11) * auto_sz[1] + 10]);
    corner_sum += static_cast<double>(rectified[(auto_sz[0] - 11) * auto_sz[1] + (auto_sz[1] - 11)]);
    assert(corner_sum / 4.0 > 200.0);

    // Blank image should throw runtime_error
    std::vector<std::uint8_t> blank(64 * 64, 128);
    expect_throws_runtime([&]() {
        (void)slimcv::detect_document_quad(blank.data(), slimcv::PixelType::uint8, 64, 64, 1, 0.1);
    });
}

void test_dewarp_sinusoidal_page() {
    const std::size_t h = 200;
    const std::size_t w = 320;
    const std::array<double, 4> y0s{40.0, 80.0, 120.0, 160.0};
    const double amp = 14.0;

    std::vector<std::uint8_t> img(h * w, 255);
    std::vector<slimcv::DocumentBaseline> baselines(y0s.size());

    for (std::size_t li = 0; li < y0s.size(); ++li) {
        const double y0 = y0s[li];
        for (std::size_t x = 20; x <= w - 20; x += 8) {
            const double y = y0 + amp * std::sin(2.0 * kPi * static_cast<double>(x) / static_cast<double>(w));
            baselines[li].push_back({static_cast<double>(x), y});
        }
        for (std::size_t x = 20; x < w - 20; ++x) {
            const double yc = y0 + amp * std::sin(2.0 * kPi * static_cast<double>(x) / static_cast<double>(w));
            const int iy = static_cast<int>(std::llround(yc));
            for (int dy = -1; dy <= 1; ++dy) {
                const int r = iy + dy;
                if (r >= 0 && r < static_cast<int>(h)) {
                    img[static_cast<std::size_t>(r) * w + x] = 0;
                }
            }
        }
    }

    auto measure_line_y_std = [&](const std::vector<std::uint8_t>& out) -> double {
        double max_std = 0.0;
        for (double y0 : y0s) {
            std::vector<double> ys;
            const std::size_t r_lo = static_cast<std::size_t>(std::max(0, static_cast<int>(y0) - 10));
            const std::size_t r_hi = static_cast<std::size_t>(std::min(static_cast<int>(h) - 1, static_cast<int>(y0) + 10));
            for (std::size_t x = 40; x < w - 40; ++x) {
                double wsum = 0.0;
                double ysum = 0.0;
                for (std::size_t r = r_lo; r <= r_hi; ++r) {
                    const double dark = 255.0 - static_cast<double>(out[r * w + x]);
                    if (dark > 64.0) {
                        wsum += dark;
                        ysum += dark * static_cast<double>(r);
                    }
                }
                if (wsum > 0.0) {
                    ys.push_back(ysum / wsum);
                }
            }
            assert(ys.size() > 100);
            double mean = 0.0;
            for (double y : ys) mean += y;
            mean /= static_cast<double>(ys.size());
            double var = 0.0;
            for (double y : ys) var += (y - mean) * (y - mean);
            max_std = std::max(max_std, std::sqrt(var / static_cast<double>(ys.size())));
        }
        return max_std;
    };

    // 1. Explicit baselines
    std::vector<std::uint8_t> out_explicit(h * w, 0);
    slimcv::DocumentDewarpOptions opts;
    opts.num_cols = 16;
    opts.num_rows = 16;
    opts.cval = 255.0;
    assert(slimcv::dewarp_page_into(
        img.data(), out_explicit.data(), slimcv::PixelType::uint8,
        h, w, 1, baselines, opts));
    assert(measure_line_y_std(out_explicit) < 0.75);

    // 2. Auto-detected baselines (empty span)
    std::vector<std::uint8_t> out_auto(h * w, 0);
    assert(slimcv::dewarp_page_into(
        img.data(), out_auto.data(), slimcv::PixelType::uint8,
        h, w, 1, {}, opts));
    assert(measure_line_y_std(out_auto) < 1.25);
}

void test_invalid_inputs() {
    std::vector<std::uint8_t> buf(32 * 32, 0);
    expect_throws_invalid([&]() {
        (void)slimcv::estimate_skew_angle(nullptr, slimcv::PixelType::uint8, 32, 32, 1);
    });
    expect_throws_invalid([&]() {
        slimcv::DocumentSkewOptions opts;
        opts.coarse_step = 0.0;
        (void)slimcv::estimate_skew_angle(buf.data(), slimcv::PixelType::uint8, 32, 32, 1, opts);
    });
    expect_throws_invalid([&]() {
        (void)slimcv::detect_document_quad(buf.data(), slimcv::PixelType::uint8, 32, 32, 1, 0.0);
    });
    expect_throws_invalid([&]() {
        std::array<std::array<double, 2>, 4> col_quad{{{0, 0}, {10, 0}, {20, 0}, {30, 0}}};
        (void)slimcv::warp_document_quad_into(
            buf.data(), buf.data(), slimcv::PixelType::uint8,
            32, 32, 1, col_quad, 32, 32);
    });
    expect_throws_invalid([&]() {
        slimcv::DocumentDewarpOptions dopts;
        dopts.num_cols = 1;
        (void)slimcv::dewarp_page_into(
            buf.data(), buf.data(), slimcv::PixelType::uint8,
            32, 32, 1, {}, dopts);
    });

    std::vector<double> nonfinite(16 * 16, 1.0);
    nonfinite[5] = std::numeric_limits<double>::quiet_NaN();
    expect_throws_invalid([&]() {
        (void)slimcv::estimate_skew_angle(nonfinite.data(), slimcv::PixelType::float64, 16, 16, 1);
    });
}

} // namespace

int main() {
    test_skew_estimation_and_deskew();
    test_detect_and_warp_quad();
    test_dewarp_sinusoidal_page();
    test_invalid_inputs();
    std::cout << "test_document_dewarp_native: all tests passed.\n";
    return 0;
}
