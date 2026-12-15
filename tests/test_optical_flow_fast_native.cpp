#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace slimcv;

namespace {

int g_checks = 0;

void require(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error("test_optical_flow_fast_native check " + std::to_string(g_checks) + " failed: " + msg);
    }
}

float eval_texture(double x, double y, double scale = 1.0) {
    // Rich multi-frequency 2D texture with strong corners at all orientations.
    const double v =
        0.35 * std::sin(0.18 * x) * std::cos(0.16 * y) +
        0.25 * std::cos(0.31 * x + 0.23 * y) +
        0.20 * std::sin(0.43 * x - 0.29 * y) +
        0.20 * std::cos(0.11 * x * 1.1) * std::sin(0.13 * y) +
        1.0;
    return static_cast<float>(0.5 * v * scale);
}

std::vector<float> make_shifted_texture(
    std::size_t h,
    std::size_t w,
    double dx,
    double dy,
    double scale = 1.0,
    double offset = 0.0) {
    std::vector<float> img(h * w);
    // Next image at (x, y) samples prev image at (x - dx, y - dy) so feature at (x, y) moves to (x + dx, y + dy).
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            img[r * w + c] = eval_texture(static_cast<double>(c) - dx, static_cast<double>(r) - dy, scale) +
                             static_cast<float>(offset);
        }
    }
    return img;
}

std::vector<float> make_rotated_texture(
    std::size_t h,
    std::size_t w,
    double theta,
    double cx,
    double cy,
    double scale = 1.0) {
    std::vector<float> img(h * w);
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    // Inverse map: next(x, y) = prev(R^-1 (p - c) + c) so point p in prev moves to R(p - c) + c in next.
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double rx = static_cast<double>(c) - cx;
            const double ry = static_cast<double>(r) - cy;
            const double sx = ct * rx + st * ry + cx;
            const double sy = -st * rx + ct * ry + cy;
            img[r * w + c] = eval_texture(sx, sy, scale);
        }
    }
    return img;
}

template <class T>
void test_pyrlk_shift() {
    constexpr std::size_t H = 128;
    constexpr std::size_t W = 128;
    const double dx = 3.25;
    const double dy = -2.40;
    const auto prev = make_shifted_texture(H, W, 0.0, 0.0, 255.0);
    const auto next = make_shifted_texture(H, W, dx, dy, 255.0);

    std::vector<T> prev_pts;
    for (int r = 28; r <= 100; r += 18) {
        for (int c = 28; c <= 100; c += 18) {
            prev_pts.push_back(static_cast<T>(c));
            prev_pts.push_back(static_cast<T>(r));
        }
    }
    const std::size_t n = prev_pts.size() / 2;
    std::vector<T> next_pts(2 * n, T(0));
    std::vector<std::uint8_t> status(n, 0);
    std::vector<T> err(n, T(0));

    PyrLkOptions opts;
    opts.win_w = 21;
    opts.win_h = 21;
    opts.max_level = 3;
    opts.max_iters = 30;
    opts.eps = 0.005;

    require(optical_flow_pyrlk_into<T>(
        prev.data(), next.data(), H, W,
        prev_pts.data(), next_pts.data(), status.data(), err.data(), n, false, opts),
        "pyrlk shift returns true");

    double max_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        require(status[i] == 1, "pyrlk shift point status == 1");
        const double ex = static_cast<double>(next_pts[2 * i]) - (static_cast<double>(prev_pts[2 * i]) + dx);
        const double ey = static_cast<double>(next_pts[2 * i + 1]) - (static_cast<double>(prev_pts[2 * i + 1]) + dy);
        const double dist = std::hypot(ex, ey);
        max_err = std::max(max_err, dist);
        require(std::isfinite(static_cast<double>(err[i])) && err[i] < static_cast<T>(5.0),
                "pyrlk shift patch error small");
    }
    std::cout << "pyrlk_shift<" << sizeof(T) << "> max_err=" << max_err << "\n";
    require(max_err < 0.05, "pyrlk shift max endpoint error < 0.05 px (got " + std::to_string(max_err) + ")");
}

void test_pyrlk_rotation() {
    constexpr std::size_t H = 128;
    constexpr std::size_t W = 128;
    const double theta = 0.02;
    const double cx = 64.0;
    const double cy = 64.0;
    const auto prev = make_rotated_texture(H, W, 0.0, cx, cy, 1.0);
    const auto next = make_rotated_texture(H, W, theta, cx, cy, 1.0);

    std::vector<double> prev_pts;
    for (int r = 32; r <= 96; r += 16) {
        for (int c = 32; c <= 96; c += 16) {
            prev_pts.push_back(static_cast<double>(c));
            prev_pts.push_back(static_cast<double>(r));
        }
    }
    const std::size_t n = prev_pts.size() / 2;
    std::vector<double> next_pts(2 * n, 0.0);
    std::vector<std::uint8_t> status(n, 0);
    std::vector<double> err(n, 0.0);

    PyrLkOptions opts;
    opts.win_w = 11;
    opts.win_h = 11;
    opts.max_level = 3;
    opts.max_iters = 30;
    opts.eps = 0.005;

    require(optical_flow_pyrlk_into<double>(
        prev.data(), next.data(), H, W,
        prev_pts.data(), next_pts.data(), status.data(), err.data(), n, false, opts),
        "pyrlk rotation returns true");

    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    double sum_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        require(status[i] == 1, "pyrlk rotation status == 1");
        const double rx = prev_pts[2 * i] - cx;
        const double ry = prev_pts[2 * i + 1] - cy;
        const double tx = ct * rx - st * ry + cx;
        const double ty = st * rx + ct * ry + cy;
        const double dist = std::hypot(next_pts[2 * i] - tx, next_pts[2 * i + 1] - ty);
        sum_err += dist;
    }
    const double mean_err = sum_err / static_cast<double>(n);
    std::cout << "pyrlk_rotation mean_err=" << mean_err << "\n";
    require(mean_err < 0.05, "pyrlk rotation mean error < 0.05 px (got " + std::to_string(mean_err) + ")");
}

void test_pyrlk_initial_guess_and_gating() {
    constexpr std::size_t H = 96;
    constexpr std::size_t W = 96;
    const double dx = 8.4;
    const double dy = -6.2;
    const auto prev = make_shifted_texture(H, W, 0.0, 0.0, 1.0);
    auto next = make_shifted_texture(H, W, dx, dy, 1.0);

    // Flat patch in top-left [0..24, 0..24] and vertical 1D stripe in [64..96, 0..32]
    auto flat_prev = prev;
    auto flat_next = next;
    for (std::size_t r = 0; r < 26; ++r) {
        for (std::size_t c = 0; c < 26; ++c) {
            flat_prev[r * W + c] = 0.5f;
            flat_next[r * W + c] = 0.5f;
        }
    }
    for (std::size_t r = 64; r < 96; ++r) {
        for (std::size_t c = 0; c < 32; ++c) {
            const float val = 0.5f + 0.3f * std::sin(0.3f * static_cast<float>(c));
            flat_prev[r * W + c] = val;
            flat_next[r * W + c] = val;
        }
    }

    // Point 0: good textured point with initial guess
    // Point 1: flat region (should fail min_eig_threshold)
    // Point 2: 1D stripe aperture problem (should fail min_eig_threshold)
    std::vector<double> prev_pts = {48.0, 48.0, 12.0, 12.0, 16.0, 80.0};
    std::vector<double> next_pts = {48.0 + dx - 1.1, 48.0 + dy + 0.9, 12.0, 12.0, 16.0, 80.0};
    std::vector<std::uint8_t> status(3, 0);
    std::vector<double> err(3, 0.0);

    PyrLkOptions opts;
    opts.win_w = 15;
    opts.win_h = 15;
    opts.max_level = 0;
    opts.max_iters = 30;
    opts.eps = 0.002;
    opts.min_eig_threshold = 1e-4;

    require(optical_flow_pyrlk_into<double>(
        flat_prev.data(), flat_next.data(), H, W,
        prev_pts.data(), next_pts.data(), status.data(), err.data(), 3, true, opts),
        "pyrlk initial guess + aperture test runs");

    require(status[0] == 1, "textured point tracked");
    require(std::hypot(next_pts[0] - (48.0 + dx), next_pts[1] - (48.0 + dy)) < 0.05,
            "initial guess converged within 0.05 px");
    require(status[1] == 0, "flat point rejected by min_eig_threshold");
    require(status[2] == 0, "1D edge aperture point rejected by min_eig_threshold");

    // Forward-backward occlusion gating: corrupt target neighborhood of point 0
    for (std::size_t r = 34; r < 52; ++r) {
        for (std::size_t c = 48; c < 66; ++c) {
            flat_next[r * W + c] = 0.1f * static_cast<float>((r + c) % 3);
        }
    }
    std::vector<double> p_fb = {48.0, 48.0};
    std::vector<double> n_fb = {48.0, 48.0};
    std::vector<std::uint8_t> s_fb(1, 0);
    std::vector<double> e_fb(1, 0.0);
    opts.max_level = 2;
    opts.fb_threshold = 0.5;
    require(optical_flow_pyrlk_into<double>(
        flat_prev.data(), flat_next.data(), H, W,
        p_fb.data(), n_fb.data(), s_fb.data(), e_fb.data(), 1, false, opts),
        "pyrlk fb gating runs");
    require(s_fb[0] == 0, "occluded point rejected by forward-backward consistency");

    // Empty point list
    require(optical_flow_pyrlk_into<float>(
        prev.data(), next.data(), H, W,
        nullptr, nullptr, nullptr, nullptr, 0, false, opts),
        "pyrlk handles empty points");
}

void test_dis_shift_and_presets() {
    constexpr std::size_t H = 128;
    constexpr std::size_t W = 128;
    const double dx = 2.35;
    const double dy = -1.75;

    const auto prev_u8 = make_shifted_texture(H, W, 0.0, 0.0, 255.0);
    const auto next_u8 = make_shifted_texture(H, W, dx, dy, 255.0);
    const auto prev_f = make_shifted_texture(H, W, 0.0, 0.0, 1.0);
    const auto next_f = make_shifted_texture(H, W, dx, dy, 1.0);

    const DisPreset presets[] = {DisPreset::ultrafast, DisPreset::fast, DisPreset::medium};
    for (int pi = 0; pi < 3; ++pi) {
        DisOptions opts;
        opts.preset = presets[pi];
        std::vector<float> flow(2 * H * W, 0.0f);
        require(optical_flow_dis_into(prev_u8.data(), next_u8.data(), flow.data(), H, W, opts),
                "dis shift returns true");

        double epe_sum = 0.0;
        std::size_t count = 0;
        for (std::size_t r = 16; r + 16 < H; ++r) {
            for (std::size_t c = 16; c + 16 < W; ++c) {
                const std::size_t idx = r * W + c;
                const double v_est = static_cast<double>(flow[idx]);
                const double u_est = static_cast<double>(flow[H * W + idx]);
                epe_sum += std::hypot(u_est - dx, v_est - dy);
                ++count;
            }
        }
        const double epe = epe_sum / static_cast<double>(count);
        std::cout << "dis_shift preset=" << pi << " epe=" << epe << "\n";
        require(epe < 0.25, "dis shift EPE < 0.25 px for preset " + std::to_string(pi) +
                             " (got " + std::to_string(epe) + ")");
    }

    // Verify [0, 1] normalized float input produces accurate flow too
    DisOptions opts_f;
    opts_f.preset = DisPreset::fast;
    std::vector<float> flow_f(2 * H * W, 0.0f);
    require(optical_flow_dis_into(prev_f.data(), next_f.data(), flow_f.data(), H, W, opts_f),
            "dis [0,1] float returns true");
    double epe_sum_f = 0.0;
    std::size_t count_f = 0;
    for (std::size_t r = 16; r + 16 < H; ++r) {
        for (std::size_t c = 16; c + 16 < W; ++c) {
            const std::size_t idx = r * W + c;
            epe_sum_f += std::hypot(
                static_cast<double>(flow_f[H * W + idx]) - dx,
                static_cast<double>(flow_f[idx]) - dy);
            ++count_f;
        }
    }
    const double epe_f = epe_sum_f / static_cast<double>(count_f);
    std::cout << "dis_shift[0,1] epe=" << epe_f << "\n";
    require(epe_f < 0.25, "dis [0,1] shift EPE < 0.25 px (got " + std::to_string(epe_f) + ")");

    // Brightness-offset invariance via mean-normalized patch search + gradient constancy
    const auto next_off = make_shifted_texture(H, W, dx, dy, 255.0, 20.0);
    DisOptions opts_off;
    opts_off.preset = DisPreset::fast;
    opts_off.delta = 0.0;
    std::vector<float> flow_off(2 * H * W, 0.0f);
    require(optical_flow_dis_into(prev_u8.data(), next_off.data(), flow_off.data(), H, W, opts_off),
            "dis brightness offset returns true");
    double epe_sum_off = 0.0;
    for (std::size_t r = 16; r + 16 < H; ++r) {
        for (std::size_t c = 16; c + 16 < W; ++c) {
            const std::size_t idx = r * W + c;
            epe_sum_off += std::hypot(
                static_cast<double>(flow_off[H * W + idx]) - dx,
                static_cast<double>(flow_off[idx]) - dy);
        }
    }
    const double epe_off = epe_sum_off / static_cast<double>(count_f);
    std::cout << "dis_brightness_offset epe=" << epe_off << "\n";
    require(epe_off < 0.15, "dis brightness offset EPE < 0.15 px (got " + std::to_string(epe_off) + ")");
}

void test_dis_rotation() {
    constexpr std::size_t H = 128;
    constexpr std::size_t W = 128;
    const double theta = 0.025;
    const double cx = 64.0;
    const double cy = 64.0;
    const auto prev = make_rotated_texture(H, W, 0.0, cx, cy, 255.0);
    const auto next = make_rotated_texture(H, W, theta, cx, cy, 255.0);

    DisOptions opts;
    opts.preset = DisPreset::fast;
    std::vector<float> flow(2 * H * W, 0.0f);
    require(optical_flow_dis_into(prev.data(), next.data(), flow.data(), H, W, opts),
            "dis rotation returns true");

    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    double epe_sum = 0.0;
    std::size_t count = 0;
    for (std::size_t r = 20; r + 20 < H; ++r) {
        for (std::size_t c = 20; c + 20 < W; ++c) {
            const double rx = static_cast<double>(c) - cx;
            const double ry = static_cast<double>(r) - cy;
            const double u_true = (ct * rx - st * ry + cx) - static_cast<double>(c);
            const double v_true = (st * rx + ct * ry + cy) - static_cast<double>(r);
            const std::size_t idx = r * W + c;
            const double v_est = static_cast<double>(flow[idx]);
            const double u_est = static_cast<double>(flow[H * W + idx]);
            epe_sum += std::hypot(u_est - u_true, v_est - v_true);
            ++count;
        }
    }
    const double epe = epe_sum / static_cast<double>(count);
    std::cout << "dis_rotation epe=" << epe << "\n";
    require(epe < 0.25, "dis rotation EPE < 0.25 px (got " + std::to_string(epe) + ")");
}

} // namespace

int main() {
    try {
        std::cout << "has_avx2=" << (slimcv::has_avx2() ? "1" : "0") << "\n";
        test_pyrlk_shift<float>();
        test_pyrlk_shift<double>();
        test_pyrlk_initial_guess_and_gating();
        test_dis_shift_and_presets();
        test_dis_rotation();
        test_pyrlk_rotation();
        std::cout << "All " << g_checks << " native optical flow checks passed!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}
