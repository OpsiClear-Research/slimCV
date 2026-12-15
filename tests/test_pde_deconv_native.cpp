#include "slimcv/deconvolve_admm.hpp"
#include "slimcv/fft.hpp"
#include "slimcv/inpaint_patchmatch.hpp"
#include "slimcv/level_set_narrow_band.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

double compute_iou(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    assert(a.size() == b.size());
    std::size_t inter = 0;
    std::size_t uni = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool ba = (a[i] != 0);
        const bool bb = (b[i] != 0);
        if (ba && bb) ++inter;
        if (ba || bb) ++uni;
    }
    return uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

double compute_mse(const std::vector<double>& a, const std::vector<double>& b) {
    assert(a.size() == b.size());
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return s / static_cast<double>(a.size());
}

void test_level_set_2d_chan_vese_and_gac() {
    const std::size_t H = 48, W = 48;
    std::vector<double> img(H * W, 0.1);
    std::vector<std::uint8_t> gt(H * W, 0);
    std::vector<double> init_outer(H * W, -1.0);

    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            const double dy = static_cast<double>(y) - 23.5;
            const double dx = static_cast<double>(x) - 23.5;
            const double r = std::hypot(dy, dx);
            if (r <= 10.0) {
                img[y * W + x] = 0.9;
                gt[y * W + x] = 1;
            }
            if (r <= 17.0) {
                init_outer[y * W + x] = 1.0;
            }
        }
    }

    // 1. Chan-Vese from default checkerboard initialization
    slimcv::NarrowBandLevelSetOptions cv_opt;
    cv_opt.method = slimcv::NarrowBandMethod::chan_vese;
    cv_opt.max_iters = 200;
    cv_opt.mu = 0.2;
    cv_opt.reinit_interval = 10;
    const std::size_t shape2d[2] = {H, W};
    auto cv_res = slimcv::level_set_narrow_band(img.data(), shape2d, nullptr, cv_opt);
    assert(cv_res.mask.size() == H * W);
    assert(cv_res.phi.size() == H * W);
    double iou_cv = compute_iou(cv_res.mask, gt);
    if (iou_cv < 0.85) {
        std::size_t ones = 0;
        for (auto m : cv_res.mask) ones += (m != 0);
        std::vector<std::uint8_t> inv(cv_res.mask.size());
        for (std::size_t i = 0; i < inv.size(); ++i) inv[i] = cv_res.mask[i] ? 0 : 1;
        std::cerr << "Chan-Vese 2D IoU too low: " << iou_cv << " ones=" << ones
                  << " inv_iou=" << compute_iou(inv, gt) << " iters=" << cv_res.iterations << "\n";
        assert(false);
    }

    // Check SDF property in narrow band around zero crossing
    std::size_t band_checked = 0;
    for (std::size_t y = 1; y + 1 < H; ++y) {
        for (std::size_t x = 1; x + 1 < W; ++x) {
            const double p = cv_res.phi[y * W + x];
            if (std::abs(p) <= 1.2) {
                const double gx = 0.5 * (cv_res.phi[y * W + (x + 1)] - cv_res.phi[y * W + (x - 1)]);
                const double gy = 0.5 * (cv_res.phi[(y + 1) * W + x] - cv_res.phi[(y - 1) * W + x]);
                const double gmag = std::hypot(gx, gy);
                assert(gmag > 0.4 && gmag < 1.8);
                ++band_checked;
            }
        }
    }
    assert(band_checked > 20);

    // 2. GAC shrinking from outer disk onto inner disk
    slimcv::NarrowBandLevelSetOptions gac_opt;
    gac_opt.method = slimcv::NarrowBandMethod::gac;
    gac_opt.max_iters = 200;
    gac_opt.mu = 0.2;
    gac_opt.lambda1 = 0.0;
    gac_opt.lambda2 = 1.0;
    gac_opt.dt = 0.5;
    gac_opt.reinit_interval = 10;
    auto gac_res = slimcv::level_set_narrow_band(img.data(), shape2d, init_outer.data(), gac_opt);
    double iou_gac = compute_iou(gac_res.mask, gt);
    if (iou_gac < 0.80) {
        std::cerr << "GAC 2D IoU too low: " << iou_gac << "\n";
        assert(false);
    }
}

void test_level_set_3d_and_no_1mp_cap() {
    // 3D sphere segmentation
    const std::size_t D = 18, H = 18, W = 18;
    std::vector<double> vol(D * H * W, 0.1);
    std::vector<std::uint8_t> gt(D * H * W, 0);
    std::vector<double> init_box(D * H * W, -1.0);
    for (std::size_t z = 0; z < D; ++z) {
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x) {
                const double dz = static_cast<double>(z) - 8.5;
                const double dy = static_cast<double>(y) - 8.5;
                const double dx = static_cast<double>(x) - 8.5;
                const double r = std::sqrt(dz * dz + dy * dy + dx * dx);
                const std::size_t idx = (z * H + y) * W + x;
                if (r <= 4.8) {
                    vol[idx] = 0.9;
                    gt[idx] = 1;
                }
                if (r <= 7.0) {
                    init_box[idx] = 1.0;
                }
            }
        }
    }
    const std::size_t shape3d[3] = {D, H, W};
    slimcv::NarrowBandLevelSetOptions opt3d;
    opt3d.max_iters = 120;
    opt3d.mu = 0.15;
    opt3d.reinit_interval = 10;
    auto res3d = slimcv::level_set_narrow_band(vol.data(), shape3d, init_box.data(), opt3d);
    double iou3 = compute_iou(res3d.mask, gt);
    if (iou3 < 0.80) {
        std::cerr << "Chan-Vese 3D IoU too low: " << iou3 << "\n";
        assert(false);
    }

    // Verify NO 1 MP cap (1025 * 1025 = 1,050,625 > 1,048,576)
    const std::size_t LH = 1025, LW = 1025;
    std::vector<double> large(LH * LW, 0.0);
    for (std::size_t y = 300; y < 700; ++y) {
        for (std::size_t x = 300; x < 700; ++x) {
            large[y * LW + x] = 1.0;
        }
    }
    const std::size_t lshape[2] = {LH, LW};
    slimcv::NarrowBandLevelSetOptions lopt;
    lopt.max_iters = 2;
    lopt.reinit_interval = 0;
    auto lres = slimcv::level_set_narrow_band(large.data(), lshape, nullptr, lopt);
    assert(lres.mask.size() == LH * LW);
}

std::vector<double> make_gaussian_psf(std::span<const std::size_t> shape, double sigma) {
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    std::vector<double> psf(n, 0.0);
    double sum = 0.0;
    if (shape.size() == 2) {
        const double cy = 0.5 * static_cast<double>(shape[0] - 1);
        const double cx = 0.5 * static_cast<double>(shape[1] - 1);
        for (std::size_t y = 0; y < shape[0]; ++y) {
            for (std::size_t x = 0; x < shape[1]; ++x) {
                const double dy = static_cast<double>(y) - cy;
                const double dx = static_cast<double>(x) - cx;
                const double v = std::exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma));
                psf[y * shape[1] + x] = v;
                sum += v;
            }
        }
    } else {
        const double cz = 0.5 * static_cast<double>(shape[0] - 1);
        const double cy = 0.5 * static_cast<double>(shape[1] - 1);
        const double cx = 0.5 * static_cast<double>(shape[2] - 1);
        for (std::size_t z = 0; z < shape[0]; ++z) {
            for (std::size_t y = 0; y < shape[1]; ++y) {
                for (std::size_t x = 0; x < shape[2]; ++x) {
                    const double dz = static_cast<double>(z) - cz;
                    const double dy = static_cast<double>(y) - cy;
                    const double dx = static_cast<double>(x) - cx;
                    const double v = std::exp(-(dz * dz + dy * dy + dx * dx) / (2.0 * sigma * sigma));
                    psf[(z * shape[1] + y) * shape[2] + x] = v;
                    sum += v;
                }
            }
        }
    }
    for (double& v : psf) v /= sum;
    return psf;
}

std::vector<double> convolve_circular_test(
    const std::vector<double>& img,
    std::span<const std::size_t> shape,
    const std::vector<double>& psf,
    std::span<const std::size_t> pshape) {
    const std::size_t n = img.size();
    std::vector<double> pad_psf(n, 0.0);
    if (shape.size() == 2) {
        const std::size_t cy = (pshape[0] - 1) / 2;
        const std::size_t cx = (pshape[1] - 1) / 2;
        for (std::size_t ky = 0; ky < pshape[0]; ++ky) {
            for (std::size_t kx = 0; kx < pshape[1]; ++kx) {
                const std::size_t fy = (ky + shape[0] - cy) % shape[0];
                const std::size_t fx = (kx + shape[1] - cx) % shape[1];
                pad_psf[fy * shape[1] + fx] = psf[ky * pshape[1] + kx];
            }
        }
    } else {
        const std::size_t cz = (pshape[0] - 1) / 2;
        const std::size_t cy = (pshape[1] - 1) / 2;
        const std::size_t cx = (pshape[2] - 1) / 2;
        for (std::size_t kz = 0; kz < pshape[0]; ++kz) {
            for (std::size_t ky = 0; ky < pshape[1]; ++ky) {
                for (std::size_t kx = 0; kx < pshape[2]; ++kx) {
                    const std::size_t fz = (kz + shape[0] - cz) % shape[0];
                    const std::size_t fy = (ky + shape[1] - cy) % shape[1];
                    const std::size_t fx = (kx + shape[2] - cx) % shape[2];
                    pad_psf[(fz * shape[1] + fy) * shape[2] + fx] =
                        psf[(kz * pshape[1] + ky) * pshape[2] + kx];
                }
            }
        }
    }

    std::size_t spec_n = shape.back() / 2 + 1;
    for (std::size_t d = 0; d + 1 < shape.size(); ++d) spec_n *= shape[d];
    std::vector<std::complex<double>> I_hat(spec_n), H_hat(spec_n);
    slimcv::rfftn_into(img.data(), I_hat.data(), shape);
    slimcv::rfftn_into(pad_psf.data(), H_hat.data(), shape);
    for (std::size_t i = 0; i < spec_n; ++i) I_hat[i] *= H_hat[i];
    std::vector<double> out(n);
    slimcv::irfftn_into(I_hat.data(), out.data(), shape);
    return out;
}

void test_richardson_lucy_and_tv_admm_2d_3d() {
    // 2D test
    const std::size_t H = 32, W = 32;
    const std::size_t s2[2] = {H, W};
    const std::size_t p2[2] = {5, 5};
    std::vector<double> sharp2(H * W, 0.05);
    for (std::size_t y = 8; y < 24; ++y) {
        for (std::size_t x = 8; x < 24; ++x) {
            sharp2[y * W + x] = 0.85;
        }
    }
    const auto psf2 = make_gaussian_psf(p2, 1.2);
    const auto blur2 = convolve_circular_test(sharp2, s2, psf2, p2);
    const double blur_mse2 = compute_mse(blur2, sharp2);

    slimcv::RichardsonLucy3DOptions rl_acc;
    rl_acc.num_iter = 20;
    rl_acc.accelerated = true;
    auto deconv_rl2 = slimcv::richardson_lucy_3d(blur2.data(), s2, psf2.data(), p2, rl_acc);
    const double rl_mse2 = compute_mse(deconv_rl2, sharp2);

    slimcv::RichardsonLucy3DOptions rl_plain = rl_acc;
    rl_plain.accelerated = false;
    auto deconv_rl2_plain = slimcv::richardson_lucy_3d(blur2.data(), s2, psf2.data(), p2, rl_plain);
    const double rl_mse2_plain = compute_mse(deconv_rl2_plain, sharp2);

    assert(rl_mse2 < blur_mse2 * 0.6);
    assert(rl_mse2 <= rl_mse2_plain + 1e-6);

    slimcv::DeconvolveTvAdmmOptions admm_iso;
    admm_iso.lam = 0.005;
    admm_iso.rho = 1.0;
    admm_iso.max_iters = 80;
    admm_iso.isotropic = true;
    auto deconv_admm2 = slimcv::deconvolve_tv_admm(blur2.data(), s2, psf2.data(), p2, admm_iso);
    const double admm_mse2 = compute_mse(deconv_admm2, sharp2);
    assert(admm_mse2 < blur_mse2 * 0.5);

    slimcv::DeconvolveTvAdmmOptions admm_aniso = admm_iso;
    admm_aniso.isotropic = false;
    auto deconv_admm2_a = slimcv::deconvolve_tv_admm(blur2.data(), s2, psf2.data(), p2, admm_aniso);
    assert(compute_mse(deconv_admm2_a, sharp2) < blur_mse2 * 0.5);

    // 3D test
    const std::size_t D3 = 12, H3 = 14, W3 = 14;
    const std::size_t s3[3] = {D3, H3, W3};
    const std::size_t p3[3] = {3, 3, 3};
    std::vector<double> sharp3(D3 * H3 * W3, 0.05);
    for (std::size_t z = 3; z < 9; ++z) {
        for (std::size_t y = 4; y < 10; ++y) {
            for (std::size_t x = 4; x < 10; ++x) {
                sharp3[(z * H3 + y) * W3 + x] = 0.90;
            }
        }
    }
    const auto psf3 = make_gaussian_psf(p3, 0.9);
    const auto blur3 = convolve_circular_test(sharp3, s3, psf3, p3);
    const double blur_mse3 = compute_mse(blur3, sharp3);

    auto deconv_rl3 = slimcv::richardson_lucy_3d(blur3.data(), s3, psf3.data(), p3, rl_acc);
    assert(compute_mse(deconv_rl3, sharp3) < blur_mse3 * 0.5);

    auto deconv_admm3 = slimcv::deconvolve_tv_admm(blur3.data(), s3, psf3.data(), p3, admm_iso);
    assert(compute_mse(deconv_admm3, sharp3) < blur_mse3 * 0.5);
}

void test_inpaint_patchmatch() {
    // 2D grayscale striped pattern with hole
    const std::size_t H = 32, W = 32;
    std::vector<double> gt(H * W, 0.0);
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            gt[y * W + x] = ((x / 4) % 2 == 0) ? 0.2 : 0.8;
        }
    }
    std::vector<double> corrupted = gt;
    std::vector<std::uint8_t> mask(H * W, 0);
    for (std::size_t y = 12; y < 20; ++y) {
        for (std::size_t x = 12; x < 20; ++x) {
            mask[y * W + x] = 1;
            corrupted[y * W + x] = 0.0;
        }
    }

    slimcv::PatchMatchInpaintOptions opt;
    opt.patch_size = 5;
    opt.num_iters = 5;
    opt.pyramid_levels = 3;
    opt.seed = 42;
    auto out = slimcv::inpaint_patchmatch(corrupted.data(), mask.data(), H, W, 1, opt);
    assert(out.size() == H * W);

    // Known pixels preserved identically
    for (std::size_t i = 0; i < H * W; ++i) {
        if (mask[i] == 0) {
            assert(out[i] == gt[i]);
        }
    }
    // Hole reconstructed close to stripe ground truth
    double hole_mse = 0.0;
    std::size_t hole_n = 0;
    for (std::size_t i = 0; i < H * W; ++i) {
        if (mask[i] != 0) {
            const double d = out[i] - gt[i];
            hole_mse += d * d;
            ++hole_n;
        }
    }
    hole_mse /= static_cast<double>(hole_n);
    if (hole_mse > 0.05) {
        std::cerr << "PatchMatch 2D hole MSE too high: " << hole_mse << "\n";
        assert(false);
    }

    // Determinism check
    auto out2 = slimcv::inpaint_patchmatch(corrupted.data(), mask.data(), H, W, 1, opt);
    assert(out == out2);

    // 3-channel RGB color test
    const std::size_t C = 3;
    std::vector<double> rgb(H * W * C, 0.0);
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            const double stripe = ((y / 4) % 2 == 0) ? 0.8 : 0.2;
            rgb[(y * W + x) * C + 0] = stripe;
            rgb[(y * W + x) * C + 1] = 0.4;
            rgb[(y * W + x) * C + 2] = 1.0 - stripe;
        }
    }
    std::vector<double> rgb_corr = rgb;
    for (std::size_t i = 0; i < H * W; ++i) {
        if (mask[i] != 0) {
            rgb_corr[i * C + 0] = 0.0;
            rgb_corr[i * C + 1] = 0.0;
            rgb_corr[i * C + 2] = 0.0;
        }
    }
    auto rgb_out = slimcv::inpaint_patchmatch(rgb_corr.data(), mask.data(), H, W, C, opt);
    assert(rgb_out.size() == H * W * C);
    double rgb_hole_mse = 0.0;
    for (std::size_t i = 0; i < H * W; ++i) {
        if (mask[i] == 0) {
            for (std::size_t c = 0; c < C; ++c) {
                assert(rgb_out[i * C + c] == rgb[i * C + c]);
            }
        } else {
            for (std::size_t c = 0; c < C; ++c) {
                const double d = rgb_out[i * C + c] - rgb[i * C + c];
                rgb_hole_mse += d * d;
            }
        }
    }
    rgb_hole_mse /= static_cast<double>(hole_n * C);
    assert(rgb_hole_mse < 0.05);

    // Empty mask returns exact copy
    std::vector<std::uint8_t> empty_mask(H * W, 0);
    auto untouched = slimcv::inpaint_patchmatch(rgb.data(), empty_mask.data(), H, W, C, opt);
    assert(untouched == rgb);

    // Invalid patch size throws
    bool threw = false;
    try {
        slimcv::PatchMatchInpaintOptions bad = opt;
        bad.patch_size = 4;
        (void)slimcv::inpaint_patchmatch(corrupted.data(), mask.data(), H, W, 1, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

} // namespace

int main() {
    test_level_set_2d_chan_vese_and_gac();
    test_level_set_3d_and_no_1mp_cap();
    test_richardson_lucy_and_tv_admm_2d_3d();
    test_inpaint_patchmatch();
    std::cout << "test_pde_deconv_native passed\n";
    return 0;
}
