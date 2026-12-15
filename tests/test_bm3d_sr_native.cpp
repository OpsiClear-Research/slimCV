#include "slimcv/denoise_bm3d.hpp"
#include "slimcv/superres_btv.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

double compute_rmse(const double* a, const double* b, std::size_t n) {
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        sse += d * d;
    }
    return std::sqrt(sse / static_cast<double>(n));
}

double compute_rmse_f(const float* a, const float* b, std::size_t n) {
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sse += d * d;
    }
    return std::sqrt(sse / static_cast<double>(n));
}

void blur_and_sample_lr(
    const std::vector<double>& hr,
    std::size_t hr_h,
    std::size_t hr_w,
    std::size_t channels,
    std::size_t scale,
    double psf_sigma,
    double dy_lr,
    double dx_lr,
    std::vector<double>& lr) {
    const std::size_t lr_h = hr_h / scale;
    const std::size_t lr_w = hr_w / scale;
    lr.resize(lr_h * lr_w * channels);

    auto clamp_i = [](std::ptrdiff_t v, std::size_t n) -> std::size_t {
        if (v <= 0) return 0;
        const std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(n - 1);
        return (v >= hi) ? (n - 1) : static_cast<std::size_t>(v);
    };

    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * psf_sigma)));
    std::vector<double> k(static_cast<std::size_t>(2 * radius + 1));
    double ksum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        k[static_cast<std::size_t>(i + radius)] = std::exp(-0.5 * static_cast<double>(i * i) / (psf_sigma * psf_sigma));
        ksum += k[static_cast<std::size_t>(i + radius)];
    }
    for (double& v : k) v /= ksum;

    for (std::size_t ch = 0; ch < channels; ++ch) {
        std::vector<double> tmp(hr_h * hr_w);
        std::vector<double> blurred(hr_h * hr_w);
        for (std::size_t y = 0; y < hr_h; ++y) {
            for (std::size_t x = 0; x < hr_w; ++x) {
                double acc = 0.0;
                for (int m = -radius; m <= radius; ++m) {
                    const std::size_t sx = clamp_i(static_cast<std::ptrdiff_t>(x) + m, hr_w);
                    acc += k[static_cast<std::size_t>(m + radius)] * hr[(y * hr_w + sx) * channels + ch];
                }
                tmp[y * hr_w + x] = acc;
            }
        }
        for (std::size_t y = 0; y < hr_h; ++y) {
            for (std::size_t x = 0; x < hr_w; ++x) {
                double acc = 0.0;
                for (int m = -radius; m <= radius; ++m) {
                    const std::size_t sy = clamp_i(static_cast<std::ptrdiff_t>(y) + m, hr_h);
                    acc += k[static_cast<std::size_t>(m + radius)] * tmp[sy * hr_w + x];
                }
                blurred[y * hr_w + x] = acc;
            }
        }

        const double dy_hr = dy_lr * static_cast<double>(scale);
        const double dx_hr = dx_lr * static_cast<double>(scale);
        for (std::size_t iy = 0; iy < lr_h; ++iy) {
            const double ys = static_cast<double>(iy * scale) + dy_hr;
            const std::ptrdiff_t y0s = static_cast<std::ptrdiff_t>(std::floor(ys));
            const double fy = ys - static_cast<double>(y0s);
            const std::size_t y0 = clamp_i(y0s, hr_h);
            const std::size_t y1 = clamp_i(y0s + 1, hr_h);
            for (std::size_t ix = 0; ix < lr_w; ++ix) {
                const double xs = static_cast<double>(ix * scale) + dx_hr;
                const std::ptrdiff_t x0s = static_cast<std::ptrdiff_t>(std::floor(xs));
                const double fx = xs - static_cast<double>(x0s);
                const std::size_t x0 = clamp_i(x0s, hr_w);
                const std::size_t x1 = clamp_i(x0s + 1, hr_w);
                const double val =
                    (1.0 - fy) * (1.0 - fx) * blurred[y0 * hr_w + x0] +
                    (1.0 - fy) * fx * blurred[y0 * hr_w + x1] +
                    fy * (1.0 - fx) * blurred[y1 * hr_w + x0] +
                    fy * fx * blurred[y1 * hr_w + x1];
                lr[(iy * lr_w + ix) * channels + ch] = val;
            }
        }
    }
}

void test_bm3d_grayscale_and_color() {
    const std::size_t h = 64, w = 64;
    std::vector<double> clean(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double pat = 0.5 + 0.3 * std::sin(0.22 * static_cast<double>(x)) *
                                     std::cos(0.18 * static_cast<double>(y));
            const double block = ((y >= 16 && y < 48 && x >= 16 && x < 48) ? 0.15 : -0.1);
            clean[y * w + x] = std::clamp(pat + block, 0.0, 1.0);
        }
    }

    std::mt19937 rng(42);
    const double sigma = 0.08;
    std::normal_distribution<double> dist(0.0, sigma);
    std::vector<double> noisy(h * w);
    for (std::size_t i = 0; i < h * w; ++i) {
        noisy[i] = clean[i] + dist(rng);
    }

    const double rmse_noisy = compute_rmse(noisy.data(), clean.data(), h * w);

    std::vector<double> out_hard(h * w);
    slimcv::Bm3dOptions opts_hard;
    opts_hard.stage = slimcv::Bm3dStage::hard;
    assert(slimcv::denoise_bm3d_into(noisy.data(), out_hard.data(), h, w, 1, sigma, opts_hard));
    const double rmse_hard = compute_rmse(out_hard.data(), clean.data(), h * w);

    std::vector<double> out_all(h * w);
    slimcv::Bm3dOptions opts_all;
    opts_all.stage = slimcv::Bm3dStage::all;
    assert(slimcv::denoise_bm3d_into(noisy.data(), out_all.data(), h, w, 1, sigma, opts_all));
    const double rmse_all = compute_rmse(out_all.data(), clean.data(), h * w);

    std::cout << "BM3D gray RMSE: noisy=" << rmse_noisy
              << " hard=" << rmse_hard
              << " all=" << rmse_all << std::endl;
    assert(rmse_hard < rmse_noisy * 0.5);
    assert(rmse_all <= rmse_hard + 1e-4);
    assert(rmse_all < rmse_noisy * 0.45);

    // Float32 overload check
    std::vector<float> noisy_f(h * w), clean_f(h * w), out_f(h * w);
    for (std::size_t i = 0; i < h * w; ++i) {
        noisy_f[i] = static_cast<float>(noisy[i]);
        clean_f[i] = static_cast<float>(clean[i]);
    }
    assert(slimcv::denoise_bm3d_into(noisy_f.data(), out_f.data(), h, w, 1, sigma, opts_all));
    const double rmse_f = compute_rmse_f(out_f.data(), clean_f.data(), h * w);
    assert(rmse_f < rmse_noisy * 0.45);

    // Zero sigma copies input exactly
    std::vector<double> out_zero(h * w);
    assert(slimcv::denoise_bm3d_into(clean.data(), out_zero.data(), h, w, 1, 0.0, opts_all));
    for (std::size_t i = 0; i < h * w; ++i) {
        assert(out_zero[i] == clean[i]);
    }

    // Color 3-channel C-BM3D
    std::vector<double> clean_rgb(h * w * 3), noisy_rgb(h * w * 3), out_rgb(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t i = y * w + x;
            clean_rgb[i * 3 + 0] = clean[i];
            clean_rgb[i * 3 + 1] = 0.5 + 0.3 * std::cos(0.2 * static_cast<double>(x));
            clean_rgb[i * 3 + 2] = 0.4 + 0.25 * std::sin(0.25 * static_cast<double>(y));
            for (std::size_t c = 0; c < 3; ++c) {
                noisy_rgb[i * 3 + c] = clean_rgb[i * 3 + c] + dist(rng);
            }
        }
    }
    const double rmse_rgb_noisy = compute_rmse(noisy_rgb.data(), clean_rgb.data(), h * w * 3);
    assert(slimcv::denoise_bm3d_into(noisy_rgb.data(), out_rgb.data(), h, w, 3, sigma, opts_all));
    const double rmse_rgb_all = compute_rmse(out_rgb.data(), clean_rgb.data(), h * w * 3);
    std::cout << "BM3D RGB RMSE: noisy=" << rmse_rgb_noisy << " all=" << rmse_rgb_all << std::endl;
    assert(rmse_rgb_all < rmse_rgb_noisy * 0.45);

    // Small image < patch_size
    std::vector<double> small_in(6 * 6, 0.5), small_out(6 * 6, 0.0);
    assert(slimcv::denoise_bm3d_into(small_in.data(), small_out.data(), 6, 6, 1, 0.05, opts_all));
    for (double v : small_out) {
        assert(std::isfinite(v));
        assert(std::abs(v - 0.5) < 1e-6);
    }

    // Invalid inputs
    assert(!slimcv::denoise_bm3d_into(nullptr, out_all.data(), h, w, 1, sigma, opts_all));
    assert(!slimcv::denoise_bm3d_into(noisy.data(), out_all.data(), h, w, 1, -0.1, opts_all));
    slimcv::Bm3dOptions bad_opts = opts_all;
    bad_opts.patch_size = 1;
    assert(!slimcv::denoise_bm3d_into(noisy.data(), out_all.data(), h, w, 1, sigma, bad_opts));
}

void test_superres_btv() {
    const std::size_t scale = 2;
    const std::size_t lr_h = 32, lr_w = 32;
    const std::size_t hr_h = lr_h * scale, hr_w = lr_w * scale;
    const double psf_sigma = 0.8;

    std::vector<double> hr_gt(hr_h * hr_w);
    for (std::size_t y = 0; y < hr_h; ++y) {
        for (std::size_t x = 0; x < hr_w; ++x) {
            const double dy = static_cast<double>(y) - 31.5;
            const double dx = static_cast<double>(x) - 31.5;
            const double r = std::sqrt(dy * dy + dx * dx);
            const double disk = (r < 18.0) ? 0.45 : 0.0;
            const double stripe = 0.25 * std::sin(0.32 * static_cast<double>(x) + 0.14 * static_cast<double>(y));
            hr_gt[y * hr_w + x] = std::clamp(0.3 + disk + stripe, 0.0, 1.0);
        }
    }

    const std::array<std::array<double, 2>, 4> shifts{{
        {0.0, 0.0},
        {0.0, 0.5},
        {0.5, 0.0},
        {0.5, 0.5},
    }};
    std::vector<std::vector<double>> lr_frames(4);
    std::vector<const double*> frame_ptrs(4);
    for (std::size_t k = 0; k < 4; ++k) {
        blur_and_sample_lr(hr_gt, hr_h, hr_w, 1, scale, psf_sigma, shifts[k][0], shifts[k][1], lr_frames[k]);
        frame_ptrs[k] = lr_frames[k].data();
    }

    // Compare against bilinear baseline (max_iters = 0 single frame)
    std::vector<double> hr_bilinear(hr_h * hr_w);
    slimcv::SuperresBtvOptions opt_bilin;
    opt_bilin.scale = scale;
    opt_bilin.max_iters = 0;
    std::array<const double*, 1> single_ptr{frame_ptrs[0]};
    assert(slimcv::superres_btv_into(single_ptr, lr_h, lr_w, 1, hr_bilinear.data(), opt_bilin));
    const double rmse_bilin = compute_rmse(hr_bilinear.data(), hr_gt.data(), hr_h * hr_w);

    // 1. Explicit shifts (with default lam = 0.05!)
    std::vector<double> hr_explicit(hr_h * hr_w);
    slimcv::SuperresBtvOptions opt_exp;
    opt_exp.scale = scale;
    opt_exp.psf_sigma = psf_sigma;
    opt_exp.lam = 0.05;
    opt_exp.alpha = 0.6;
    opt_exp.p_radius = 2;
    opt_exp.max_iters = 40;
    opt_exp.shifts = shifts;
    assert(slimcv::superres_btv_into(frame_ptrs, lr_h, lr_w, 1, hr_explicit.data(), opt_exp));
    const double rmse_explicit = compute_rmse(hr_explicit.data(), hr_gt.data(), hr_h * hr_w);

    // 2. Automatic shift estimation (shifts empty)
    std::vector<double> hr_auto(hr_h * hr_w);
    slimcv::SuperresBtvOptions opt_auto = opt_exp;
    opt_auto.shifts = {};
    assert(slimcv::superres_btv_into(frame_ptrs, lr_h, lr_w, 1, hr_auto.data(), opt_auto));
    const double rmse_auto = compute_rmse(hr_auto.data(), hr_gt.data(), hr_h * hr_w);

    std::cout << "SuperRes BTV RMSE: bilinear=" << rmse_bilin
              << " explicit=" << rmse_explicit
              << " auto=" << rmse_auto << std::endl;
    assert(rmse_explicit < rmse_bilin * 0.6);
    assert(rmse_auto < rmse_bilin * 0.7);

    // Float32 + RGB check
    std::vector<std::vector<float>> lr_f32(4, std::vector<float>(lr_h * lr_w * 3));
    std::vector<const float*> ptrs_f32(4);
    for (std::size_t k = 0; k < 4; ++k) {
        for (std::size_t i = 0; i < lr_h * lr_w; ++i) {
            const float v = static_cast<float>(lr_frames[k][i]);
            lr_f32[k][i * 3 + 0] = v;
            lr_f32[k][i * 3 + 1] = 0.8f * v + 0.1f;
            lr_f32[k][i * 3 + 2] = 0.6f * v + 0.2f;
        }
        ptrs_f32[k] = lr_f32[k].data();
    }
    std::vector<float> hr_f32(hr_h * hr_w * 3);
    assert(slimcv::superres_btv_into(ptrs_f32, lr_h, lr_w, 3, hr_f32.data(), opt_exp));
    for (float v : hr_f32) {
        assert(std::isfinite(v));
    }

    // Invalid inputs
    assert(!slimcv::superres_btv_into(std::span<const double* const>{}, lr_h, lr_w, 1, hr_auto.data(), opt_auto));
    slimcv::SuperresBtvOptions bad_opt = opt_auto;
    bad_opt.scale = 0;
    assert(!slimcv::superres_btv_into(frame_ptrs, lr_h, lr_w, 1, hr_auto.data(), bad_opt));
}

} // namespace

int main() {
    test_bm3d_grayscale_and_color();
    test_superres_btv();
    std::cout << "ALL BM3D & SUPERRES_BTV NATIVE TESTS PASSED\n";
    return 0;
}
