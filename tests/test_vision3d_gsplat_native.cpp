#include "slimcv/vision3d_gsplat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_gsplat_native failed: " + msg);
    }
}

template <class Fn>
void check_throws_invalid(Fn&& fn, const std::string& msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "expected std::invalid_argument for: " + msg);
}

double eval_weighted_loss(
    const v3d::GsplatForwardResult& fwd,
    const std::vector<double>& w_img,
    const std::vector<double>& w_depth,
    const std::vector<double>& w_alpha) {
    double loss = 0.0;
    for (std::size_t i = 0; i < fwd.image.size(); ++i) {
        loss += fwd.image[i] * w_img[i];
    }
    for (std::size_t i = 0; i < fwd.depth.size(); ++i) {
        loss += fwd.depth[i] * w_depth[i];
        loss += fwd.alpha[i] * w_alpha[i];
    }
    return loss;
}

void test_empty_and_culling() {
    const std::array<double, 16> eye4{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0};
    const std::array<double, 9> K{
        40.0, 0.0, 16.0,
        0.0, 40.0, 16.0,
        0.0, 0.0, 1.0};
    const std::array<double, 3> bg{0.15, 0.25, 0.35};

    const auto empty_fwd = v3d::rasterize_gaussians_3d(
        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        eye4.data(), K.data(), 32, 32, bg, 0.05, 0.3);
    check(empty_fwd.image.size() == 32 * 32 * 3, "empty image size");
    check(empty_fwd.depth.size() == 32 * 32, "empty depth size");
    check(empty_fwd.alpha.size() == 32 * 32, "empty alpha size");
    check(empty_fwd.radii.empty(), "empty radii size");
    for (std::size_t p = 0; p < 32 * 32; ++p) {
        check(std::abs(empty_fwd.image[p * 3 + 0] - bg[0]) < 1e-12, "empty bg R");
        check(std::abs(empty_fwd.image[p * 3 + 1] - bg[1]) < 1e-12, "empty bg G");
        check(std::abs(empty_fwd.image[p * 3 + 2] - bg[2]) < 1e-12, "empty bg B");
        check(empty_fwd.depth[p] == 0.0 && empty_fwd.alpha[p] == 0.0, "empty depth/alpha zero");
    }

    const auto empty_bwd = v3d::rasterize_gaussians_3d_backward(
        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        eye4.data(), K.data(), 32, 32, nullptr, nullptr, nullptr, bg, 0.05, 0.3);
    check(empty_bwd.d_means.empty() && empty_bwd.d_scales.empty() &&
          empty_bwd.d_quats.empty() && empty_bwd.d_opacities.empty() &&
          empty_bwd.d_colors.empty(), "empty backward sizes");

    // One Gaussian behind near_plane and one far off-screen.
    const std::vector<double> means{
        0.0, 0.0, -1.0,
        100.0, 100.0, 2.0};
    const std::vector<double> scales{0.2, 0.2, 0.2, 0.2, 0.2, 0.2};
    const std::vector<double> quats{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    const std::vector<double> opacities{0.8, 0.8};
    const std::vector<double> colors{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};

    const auto culled_fwd = v3d::rasterize_gaussians_3d(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        2, eye4.data(), K.data(), 32, 32, bg, 0.05, 0.3);
    check(culled_fwd.radii.size() == 2 && culled_fwd.radii[0] == 0 && culled_fwd.radii[1] == 0,
          "culled Gaussians should have radii == 0");

    const std::vector<double> ones_img(32 * 32 * 3, 1.0);
    const auto culled_bwd = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        2, eye4.data(), K.data(), 32, 32, ones_img.data(), nullptr, nullptr, bg, 0.05, 0.3);
    for (double v : culled_bwd.d_means) check(v == 0.0, "culled d_means zero");
    for (double v : culled_bwd.d_colors) check(v == 0.0, "culled d_colors zero");
}

void test_forward_compositing_and_anisotropy() {
    const std::array<double, 16> eye4{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0};
    const std::array<double, 9> K{
        60.0, 0.0, 16.0,
        0.0, 60.0, 16.0,
        0.0, 0.0, 1.0};
    const std::array<double, 3> bg{0.1, 0.2, 0.3};

    // Two overlapping Gaussians directly along the optical axis at z=2 (red) and z=4 (blue).
    const std::vector<double> means{
        0.0, 0.0, 4.0,  // intentionally placed out of order to test front-to-back sort
        0.0, 0.0, 2.0};
    const std::vector<double> scales{
        0.3, 0.3, 0.3,
        0.4, 0.1, 0.2};
    const std::vector<double> quats{
        1.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0};
    const std::vector<double> opacities{0.7, 0.5};
    const std::vector<double> colors{
        0.0, 0.0, 1.0,
        1.0, 0.0, 0.0};

    const auto fwd = v3d::rasterize_gaussians_3d(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        2, eye4.data(), K.data(), 33, 33, bg, 0.05, 0.3);

    check(fwd.radii[0] > 0 && fwd.radii[1] > 0, "visible Gaussians have positive radii");

    // At center pixel (16, 16), dx = dy = 0 so both Gaussians have gauss_val = 1.0.
    // Front Gaussian is index 1 (z=2, red, o=0.5), back is index 0 (z=4, blue, o=0.7).
    const std::size_t center = 16 * 33 + 16;
    const double exp_r = 0.5 * 1.0 + 0.5 * 0.7 * 0.0 + 0.5 * 0.3 * bg[0];
    const double exp_g = 0.5 * 0.3 * bg[1];
    const double exp_b = 0.5 * 0.7 * 1.0 + 0.5 * 0.3 * bg[2];
    const double exp_d = 0.5 * 2.0 + 0.5 * 0.7 * 4.0;
    const double exp_a = 1.0 - 0.5 * 0.3;

    check(std::abs(fwd.image[center * 3 + 0] - exp_r) < 1e-12, "center R");
    check(std::abs(fwd.image[center * 3 + 1] - exp_g) < 1e-12, "center G");
    check(std::abs(fwd.image[center * 3 + 2] - exp_b) < 1e-12, "center B");
    check(std::abs(fwd.depth[center] - exp_d) < 1e-12, "center depth");
    check(std::abs(fwd.alpha[center] - exp_a) < 1e-12, "center alpha");

    // Gaussian 1 is wider horizontally (scale_x=0.4) than vertically (scale_y=0.1).
    const double right_alpha = fwd.alpha[16 * 33 + 22];
    const double down_alpha = fwd.alpha[22 * 33 + 16];
    check(right_alpha > down_alpha, "anisotropic horizontal spread > vertical spread");
}

void test_finite_difference_gradient_parity() {
    // Non-trivial world-to-camera matrix (rotated + translated).
    const double th = 0.31;
    const double ph = -0.22;
    const double c1 = std::cos(th), s1 = std::sin(th);
    const double c2 = std::cos(ph), s2 = std::sin(ph);
    // R = R_y(th) * R_x(ph)
    const std::array<double, 16> viewmat{
        c1,  s1 * s2,  s1 * c2,  0.18,
        0.0, c2,      -s2,      -0.12,
       -s1,  c1 * s2,  c1 * c2,  3.20,
        0.0, 0.0,      0.0,      1.0};

    const std::size_t H = 32;
    const std::size_t W = 40;
    const std::array<double, 9> K{
        48.0, 0.0, 19.3,
        0.0, 52.0, 15.7,
        0.0, 0.0, 1.0};
    const std::array<double, 3> bg{0.12, 0.24, 0.36};

    // 4 overlapping rotated anisotropic Gaussians with non-unit quaternions,
    // including one partially near the FOV boundary.
    std::vector<double> means{
        -0.18,  0.14,  0.10,
        -0.05, -0.10, -0.35,
         0.22,  0.08,  0.45,
         1.35, -0.30, -0.15};
    std::vector<double> scales{
        0.38, 0.16, 0.24,
        0.25, 0.42, 0.18,
        0.30, 0.22, 0.45,
        0.45, 0.28, 0.35};
    std::vector<double> quats{
        1.4,  0.35, -0.52,  0.27,
        0.85, -0.40,  0.25,  0.65,
        1.10,  0.60,  0.15, -0.45,
        0.90, -0.25,  0.50,  0.30};
    std::vector<double> opacities{0.62, 0.48, 0.73, 0.55};
    std::vector<double> colors{
        0.85, 0.25, 0.15,
        0.20, 0.75, 0.40,
        0.15, 0.35, 0.90,
        0.70, 0.65, 0.20};

    const std::size_t n = 4;
    const double near_plane = 0.05;
    const double eps2d = 0.3;

    // Deterministic non-uniform upstream weights for image, depth, and alpha.
    std::vector<double> w_img(H * W * 3);
    std::vector<double> w_depth(H * W);
    std::vector<double> w_alpha(H * W);
    for (std::size_t py = 0; py < H; ++py) {
        for (std::size_t px = 0; px < W; ++px) {
            const std::size_t p = py * W + px;
            const double fx = static_cast<double>(px) / static_cast<double>(W);
            const double fy = static_cast<double>(py) / static_cast<double>(H);
            w_img[p * 3 + 0] = 0.6 + 0.4 * std::sin(3.1 * fx + 1.7 * fy);
            w_img[p * 3 + 1] = -0.3 + 0.5 * std::cos(2.3 * fx - 2.9 * fy);
            w_img[p * 3 + 2] = 0.4 - 0.7 * std::sin(1.9 * fx - 3.3 * fy);
            w_depth[p] = 0.25 * std::cos(2.1 * fx + 2.7 * fy);
            w_alpha[p] = 0.55 * std::sin(1.4 * fx + 3.8 * fy) + 0.2;
        }
    }

    const auto bwd = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, viewmat.data(), K.data(), H, W,
        w_img.data(), w_depth.data(), w_alpha.data(),
        bg, near_plane, eps2d);

    const double eps = 1e-6;
    auto check_fd = [&](std::vector<double>& param, const std::vector<double>& grad, const std::string& name) {
        double max_err = 0.0;
        for (std::size_t idx = 0; idx < param.size(); ++idx) {
            const double orig = param[idx];
            param[idx] = orig + eps;
            const auto fp = v3d::rasterize_gaussians_3d(
                means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
                n, viewmat.data(), K.data(), H, W, bg, near_plane, eps2d);
            const double lp = eval_weighted_loss(fp, w_img, w_depth, w_alpha);

            param[idx] = orig - eps;
            const auto fm = v3d::rasterize_gaussians_3d(
                means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
                n, viewmat.data(), K.data(), H, W, bg, near_plane, eps2d);
            const double lm = eval_weighted_loss(fm, w_img, w_depth, w_alpha);
            param[idx] = orig;

            const double fd = (lp - lm) / (2.0 * eps);
            const double an = grad[idx];
            const double abs_err = std::abs(fd - an);
            const double rel_err = abs_err / std::max(1.0, std::max(std::abs(fd), std::abs(an)));
            max_err = std::max(max_err, std::min(abs_err, rel_err));
            if (abs_err > 1e-6 && rel_err > 1e-5) {
                throw std::runtime_error(
                    name + "[" + std::to_string(idx) + "] FD mismatch: an=" +
                    std::to_string(an) + " fd=" + std::to_string(fd) +
                    " abs_err=" + std::to_string(abs_err) +
                    " rel_err=" + std::to_string(rel_err));
            }
        }
        check(max_err < 1e-5, name + " max_err < 1e-5");
    };

    check_fd(means, bwd.d_means, "d_means");
    check_fd(scales, bwd.d_scales, "d_scales");
    check_fd(quats, bwd.d_quats, "d_quats");
    check_fd(opacities, bwd.d_opacities, "d_opacities");
    check_fd(colors, bwd.d_colors, "d_colors");

    // Verify depth-only and alpha-only backward paths individually as well.
    const std::vector<double> zero_img(H * W * 3, 0.0);
    const auto bwd_depth_only = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, viewmat.data(), K.data(), H, W,
        zero_img.data(), w_depth.data(), nullptr,
        bg, near_plane, eps2d);
    const auto bwd_alpha_only = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, viewmat.data(), K.data(), H, W,
        nullptr, nullptr, w_alpha.data(),
        bg, near_plane, eps2d);
    for (std::size_t i = 0; i < n * 3; ++i) {
        check(bwd_depth_only.d_colors[i] == 0.0, "depth-only d_colors must be zero");
        check(bwd_alpha_only.d_colors[i] == 0.0, "alpha-only d_colors must be zero");
    }
    double max_mean_d = 0.0;
    double max_mean_a = 0.0;
    for (double v : bwd_depth_only.d_means) max_mean_d = std::max(max_mean_d, std::abs(v));
    for (double v : bwd_alpha_only.d_means) max_mean_a = std::max(max_mean_a, std::abs(v));
    check(max_mean_d > 1e-4 && max_mean_a > 1e-4, "depth-only and alpha-only produce non-trivial d_means");
}

void test_multitile_parallel_determinism() {
    const std::array<double, 16> eye4{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 3.5,
        0.0, 0.0, 0.0, 1.0};
    const std::size_t H = 256;
    const std::size_t W = 256;
    const std::array<double, 9> K{
        180.0, 0.0, 128.0,
        0.0, 180.0, 128.0,
        0.0, 0.0, 1.0};
    const std::array<double, 3> bg{0.05, 0.1, 0.15};

    const std::size_t n = 16;
    std::vector<double> means(n * 3);
    std::vector<double> scales(n * 3);
    std::vector<double> quats(n * 4);
    std::vector<double> opacities(n);
    std::vector<double> colors(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = 0.4 * static_cast<double>(i);
        means[i * 3 + 0] = 0.55 * std::cos(a);
        means[i * 3 + 1] = 0.55 * std::sin(a);
        means[i * 3 + 2] = -0.6 + 0.08 * static_cast<double>(i);
        scales[i * 3 + 0] = 0.18 + 0.02 * static_cast<double>(i % 4);
        scales[i * 3 + 1] = 0.12 + 0.03 * static_cast<double>(i % 3);
        scales[i * 3 + 2] = 0.20;
        quats[i * 4 + 0] = 1.0;
        quats[i * 4 + 1] = 0.2 * std::sin(a);
        quats[i * 4 + 2] = 0.3 * std::cos(a);
        quats[i * 4 + 3] = 0.15 * std::sin(2.0 * a);
        opacities[i] = 0.35 + 0.03 * static_cast<double>(i);
        colors[i * 3 + 0] = 0.2 + 0.05 * static_cast<double>(i);
        colors[i * 3 + 1] = 0.8 - 0.04 * static_cast<double>(i);
        colors[i * 3 + 2] = 0.3 + 0.04 * static_cast<double>(i % 5);
    }

    const auto f1 = v3d::rasterize_gaussians_3d(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, eye4.data(), K.data(), H, W, bg, 0.05, 0.3);
    const auto f2 = v3d::rasterize_gaussians_3d(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, eye4.data(), K.data(), H, W, bg, 0.05, 0.3);
    check(f1.image == f2.image && f1.depth == f2.depth && f1.alpha == f2.alpha && f1.radii == f2.radii,
          "multi-tile forward determinism");

    std::vector<double> d_img(H * W * 3, 0.01);
    std::vector<double> d_depth(H * W, 0.005);
    std::vector<double> d_alpha(H * W, 0.008);
    const auto b1 = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, eye4.data(), K.data(), H, W, d_img.data(), d_depth.data(), d_alpha.data(), bg, 0.05, 0.3);
    const auto b2 = v3d::rasterize_gaussians_3d_backward(
        means.data(), scales.data(), quats.data(), opacities.data(), colors.data(),
        n, eye4.data(), K.data(), H, W, d_img.data(), d_depth.data(), d_alpha.data(), bg, 0.05, 0.3);
    check(b1.d_means == b2.d_means && b1.d_scales == b2.d_scales &&
          b1.d_quats == b2.d_quats && b1.d_opacities == b2.d_opacities &&
          b1.d_colors == b2.d_colors,
          "multi-tile backward determinism");
}

void test_validation() {
    const std::array<double, 16> eye4{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0};
    const std::array<double, 9> K{
        40.0, 0.0, 16.0,
        0.0, 40.0, 16.0,
        0.0, 0.0, 1.0};
    const std::vector<double> m{0.0, 0.0, 2.0};
    const std::vector<double> s{0.2, 0.2, 0.2};
    const std::vector<double> q{1.0, 0.0, 0.0, 0.0};
    const std::vector<double> o{0.5};
    const std::vector<double> c{1.0, 0.0, 0.0};

    check_throws_invalid([&] {
        v3d::rasterize_gaussians_3d(m.data(), s.data(), q.data(), o.data(), c.data(), 1, eye4.data(), K.data(), 0, 16);
    }, "zero height");
    check_throws_invalid([&] {
        v3d::rasterize_gaussians_3d(m.data(), s.data(), q.data(), o.data(), c.data(), 1, eye4.data(), K.data(), 16, 16, {0, 0, 0}, 0.0, 0.3);
    }, "non-positive near_plane");
    check_throws_invalid([&] {
        v3d::rasterize_gaussians_3d(m.data(), s.data(), q.data(), o.data(), c.data(), 1, eye4.data(), K.data(), 16, 16, {0, 0, 0}, 0.05, -0.1);
    }, "negative eps2d");

    const std::vector<double> bad_s{0.0, 0.2, 0.2};
    check_throws_invalid([&] {
        v3d::rasterize_gaussians_3d(m.data(), bad_s.data(), q.data(), o.data(), c.data(), 1, eye4.data(), K.data(), 16, 16);
    }, "zero scale");

    const std::vector<double> bad_q{0.0, 0.0, 0.0, 0.0};
    check_throws_invalid([&] {
        v3d::rasterize_gaussians_3d(m.data(), s.data(), bad_q.data(), o.data(), c.data(), 1, eye4.data(), K.data(), 16, 16);
    }, "zero quaternion");
}

}  // namespace

int main() {
    try {
        test_empty_and_culling();
        test_forward_compositing_and_anisotropy();
        test_finite_difference_gradient_parity();
        test_multitile_parallel_determinism();
        test_validation();
        std::cout << "test_vision3d_gsplat_native: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
