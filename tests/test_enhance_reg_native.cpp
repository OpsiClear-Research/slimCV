#include "slimcv/ecc.hpp"
#include "slimcv/hdr_enhance.hpp"
#include "slimcv/poisson_inpaint.hpp"
#include "slimcv/remap.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <vector>

namespace {

double max_abs_laplacian_residual(
    const std::vector<double>& out,
    const std::vector<double>& src,
    const std::vector<std::uint8_t>& mask,
    std::size_t h,
    std::size_t w) {
    double max_res = 0.0;
    for (std::size_t y = 1; y + 1 < h; ++y) {
        for (std::size_t x = 1; x + 1 < w; ++x) {
            if (!mask[y * w + x]) continue;
            const std::size_t idx = y * w + x;
            const double lap_out = 4.0 * out[idx] - out[(y - 1) * w + x] - out[(y + 1) * w + x]
                                 - out[y * w + (x - 1)] - out[y * w + (x + 1)];
            const double lap_src = 4.0 * src[idx] - src[(y - 1) * w + x] - src[(y + 1) * w + x]
                                 - src[y * w + (x - 1)] - src[y * w + (x + 1)];
            max_res = std::max(max_res, std::abs(lap_out - lap_src));
        }
    }
    return max_res;
}

void test_poisson_blend() {
    const std::size_t h = 48, w = 56;
    std::vector<double> src(h * w);
    std::vector<double> dst(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = static_cast<double>(y) * 0.15;
            const double dx = static_cast<double>(x) * 0.12;
            src[y * w + x] = 100.0 + 30.0 * std::sin(dy) * std::cos(dx) + 0.5 * dy;
            dst[y * w + x] = 40.0 + 0.3 * static_cast<double>(y) - 0.2 * static_cast<double>(x);
        }
    }

    // 1. Rectangular mask -> O(N log N) DST-I exact solve
    std::vector<std::uint8_t> rect_mask(h * w, 0);
    for (std::size_t y = 10; y < 38; ++y) {
        for (std::size_t x = 12; x < 44; ++x) {
            rect_mask[y * w + x] = 1;
        }
    }
    std::vector<double> out_rect(h * w, 0.0);
    assert(slimcv::poisson_blend_into(
        src.data(), dst.data(), rect_mask.data(), out_rect.data(),
        h, w, h, w, 1, static_cast<std::ptrdiff_t>(24), static_cast<std::ptrdiff_t>(28),
        slimcv::PoissonBlendMethod::normal));

    const double res_rect = max_abs_laplacian_residual(out_rect, src, rect_mask, h, w);
    std::cout << "Poisson rect DST-I max Laplacian residual: " << res_rect << "\n";
    assert(res_rect < 1e-10);

    // Check outside mask matches dst exactly
    for (std::size_t i = 0; i < h * w; ++i) {
        if (!rect_mask[i]) {
            assert(out_rect[i] == dst[i]);
        }
    }

    // 2. Arbitrary (annular / circular) mask -> AMG-PCG solve
    std::vector<std::uint8_t> disk_mask(h * w, 0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = static_cast<double>(y) - 23.5;
            const double dx = static_cast<double>(x) - 27.5;
            const double r2 = dy * dy + dx * dx;
            if (r2 <= 14.0 * 14.0 && r2 >= 4.0 * 4.0) {
                disk_mask[y * w + x] = 1;
            }
        }
    }
    std::vector<double> out_disk(h * w, 0.0);
    assert(slimcv::poisson_blend_into(
        src.data(), dst.data(), disk_mask.data(), out_disk.data(),
        h, w, h, w, 1, static_cast<std::ptrdiff_t>(24), static_cast<std::ptrdiff_t>(28),
        slimcv::PoissonBlendMethod::normal));

    const double res_disk = max_abs_laplacian_residual(out_disk, src, disk_mask, h, w);
    std::cout << "Poisson arbitrary AMG-PCG max Laplacian residual: " << res_disk << "\n";
    assert(res_disk < 1e-10);

    // 3. Mixed & Monochrome 3-channel sanity
    std::vector<double> src3(h * w * 3), dst3(h * w * 3), out3(h * w * 3);
    for (std::size_t i = 0; i < h * w; ++i) {
        src3[i * 3 + 0] = src[i];
        src3[i * 3 + 1] = src[i] * 0.8 + 10.0;
        src3[i * 3 + 2] = src[i] * 0.5 + 20.0;
        dst3[i * 3 + 0] = dst[i];
        dst3[i * 3 + 1] = dst[i] + 15.0;
        dst3[i * 3 + 2] = dst[i] + 30.0;
    }
    assert(slimcv::poisson_blend_into(
        src3.data(), dst3.data(), rect_mask.data(), out3.data(),
        h, w, h, w, 3, 24, 28, slimcv::PoissonBlendMethod::mixed));
    assert(slimcv::poisson_blend_into(
        src3.data(), dst3.data(), rect_mask.data(), out3.data(),
        h, w, h, w, 3, 24, 28, slimcv::PoissonBlendMethod::monochrome));
    for (double v : out3) {
        assert(std::isfinite(v));
    }
}

void test_inpaint_telea() {
    // Linear ramp: Telea gradient extrapolation should reconstruct accurately
    const std::size_t h = 40, w = 48;
    std::vector<double> img(h * w);
    std::vector<double> gt(h * w);
    std::vector<std::uint8_t> mask(h * w, 0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double val = 10.0 + 1.5 * static_cast<double>(y) + 2.0 * static_cast<double>(x);
            gt[y * w + x] = val;
            if (y >= 15 && y < 25 && x >= 18 && x < 30) {
                mask[y * w + x] = 1;
                img[y * w + x] = 0.0;
            } else {
                img[y * w + x] = val;
            }
        }
    }
    std::vector<double> out(h * w, 0.0);
    assert(slimcv::inpaint_telea_into(img.data(), mask.data(), out.data(), h, w, 1, 3.0));
    double max_err = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        assert(std::isfinite(out[i]));
        max_err = std::max(max_err, std::abs(out[i] - gt[i]));
    }
    std::cout << "Telea linear ramp max error: " << max_err << "\n";
    assert(max_err < 1e-6);
}

void test_ecc_and_fourier_mellin() {
    const std::size_t h = 96, w = 96;
    std::vector<double> tmpl(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = (static_cast<double>(y) - 47.5) / 14.0;
            const double dx = (static_cast<double>(x) - 47.5) / 14.0;
            tmpl[y * w + x] = std::exp(-0.2 * (dx * dx + dy * dy)) *
                              (0.6 + 0.4 * std::sin(dx * 2.2) * std::cos(dy * 1.9) + 0.25 * std::cos(dx + 1.3 * dy));
        }
    }

    // Create input_image warped by known affine transform + gain 1.7 + bias 0.2
    const double true_tx = 3.2;
    const double true_ty = -2.4;
    const double angle = 0.07; // radians (~4 deg)
    const double ca = std::cos(angle);
    const double sa = std::sin(angle);
    const double true_m[6] = {ca, -sa, true_tx, sa, ca, true_ty};
    // Build input_image such that input(W(x, y)) = 1.7 * tmpl(x, y) + 0.2
    // => input(u, v) = 1.7 * tmpl(W^{-1}(u, v)) + 0.2
    const double inv_m00 = ca, inv_m01 = sa;
    const double inv_m10 = -sa, inv_m11 = ca;
    std::vector<double> map_y(h * w), map_x(h * w), input_img(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double u = static_cast<double>(x) - true_tx;
            const double v = static_cast<double>(y) - true_ty;
            map_x[y * w + x] = inv_m00 * u + inv_m01 * v;
            map_y[y * w + x] = inv_m10 * u + inv_m11 * v;
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::constant;
    ropts.cval = 0.0;
    assert(slimcv::remap_2d_into(
        tmpl.data(), map_y.data(), map_x.data(), input_img.data(),
        slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
        h, w, 1, h, w, ropts));
    for (double& v : input_img) {
        v = 1.7 * v + 0.2;
    }

    slimcv::EccResult ecc_res{};
    assert(slimcv::find_transform_ecc(
        tmpl.data(), h, w, input_img.data(), h, w,
        slimcv::EccMotionType::affine, 80, 1e-7, 0, nullptr, ecc_res));

    std::cout << "ECC cc (gain 1.7 + bias 0.2): " << ecc_res.cc << " iters=" << ecc_res.iterations << "\n";
    for (int i = 0; i < 6; ++i) {
        std::cout << "  M[" << i << "] = " << ecc_res.warp_matrix[i] << " vs true=" << true_m[i] << "\n";
    }
    std::cout << std::flush;
    assert(ecc_res.cc > 0.999);
    for (int i = 0; i < 6; ++i) {
        assert(std::abs(ecc_res.warp_matrix[i] - true_m[i]) < 0.05);
    }

    // Also test Fourier-Mellin similarity recovery (rotation + shift)
    const double fm_ang = 25.0 * std::numbers::pi / 180.0;
    const double fm_ca = std::cos(fm_ang), fm_sa = std::sin(fm_ang);
    const double cx = 47.5, cy = 47.5;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = static_cast<double>(x) - cx - 4.0;
            const double dy = static_cast<double>(y) - cy + 3.0;
            map_x[y * w + x] = fm_ca * dx + fm_sa * dy + cx;
            map_y[y * w + x] = -fm_sa * dx + fm_ca * dy + cy;
        }
    }
    std::vector<double> mov_img(h * w);
    assert(slimcv::remap_2d_into(
        tmpl.data(), map_y.data(), map_x.data(), mov_img.data(),
        slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
        h, w, 1, h, w, ropts));

    slimcv::FourierMellinResult fm_res{};
    assert(slimcv::fourier_mellin(tmpl.data(), mov_img.data(), h, w, fm_res));
    std::cout << "Fourier-Mellin angle=" << fm_res.angle << " scale=" << fm_res.scale
              << " shift=(" << fm_res.shift[0] << ", " << fm_res.shift[1] << ")\n" << std::flush;
    assert(std::abs(fm_res.angle - 25.0) < 2.5);
    assert(std::abs(fm_res.scale - 1.0) < 0.1);
    assert(std::abs(fm_res.shift[0] - 3.0) < 3.0 && std::abs(fm_res.shift[1] + 4.0) < 3.0);

    // Verify fm_res.matrix actually aligns mov_img onto tmpl!
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double xd = static_cast<double>(x);
            const double yd = static_cast<double>(y);
            map_x[y * w + x] = fm_res.matrix[0] * xd + fm_res.matrix[1] * yd + fm_res.matrix[2];
            map_y[y * w + x] = fm_res.matrix[3] * xd + fm_res.matrix[4] * yd + fm_res.matrix[5];
        }
    }
    std::vector<double> fm_aligned(h * w);
    assert(slimcv::remap_2d_into(
        mov_img.data(), map_y.data(), map_x.data(), fm_aligned.data(),
        slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
        h, w, 1, h, w, ropts));
    double fm_dot = 0.0, fm_nr = 0.0, fm_na = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        fm_dot += tmpl[i] * fm_aligned[i];
        fm_nr += tmpl[i] * tmpl[i];
        fm_na += fm_aligned[i] * fm_aligned[i];
    }
    const double fm_ncc = fm_dot / std::sqrt(fm_nr * fm_na);
    std::cout << "Fourier-Mellin aligned NCC: " << fm_ncc << "\n" << std::flush;
    assert(fm_ncc > 0.98);
}

void test_debevec_hdr_and_enhance() {
    const std::size_t h = 32, w = 32, ch = 3;
    const std::size_t n = h * w * ch;
    std::vector<double> true_hdr(n);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double val = std::exp(-2.5 + 5.0 * static_cast<double>(y * w + x) / static_cast<double>(h * w - 1));
            for (std::size_t c = 0; c < ch; ++c) {
                true_hdr[(y * w + x) * ch + c] = val * (1.0 + 0.1 * static_cast<double>(c));
            }
        }
    }

    // Synthetic CRF: Z = 255 * (E * dt / (1 + E * dt))^(1/2.2)
    const std::vector<double> times = {0.03125, 0.125, 0.5, 2.0, 8.0};
    const std::size_t P = times.size();
    std::vector<std::vector<std::uint8_t>> imgs(P, std::vector<std::uint8_t>(n));
    std::vector<const std::uint8_t*> ptrs(P);
    for (std::size_t j = 0; j < P; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            const double x = true_hdr[i] * times[j];
            const double f = std::pow(x / (1.0 + x), 1.0 / 2.2);
            imgs[j][i] = static_cast<std::uint8_t>(std::clamp(std::round(f * 255.0), 0.0, 255.0));
        }
        ptrs[j] = imgs[j].data();
    }

    std::vector<double> resp(256 * ch);
    assert(slimcv::calibrate_debevec_into(ptrs, times, h, w, ch, 10.0, 70, resp.data()));
    // Monotonicity in well-exposed region
    for (int z = 25; z < 230; ++z) {
        assert(resp[static_cast<std::size_t>(z + 1) * ch] >= resp[static_cast<std::size_t>(z) * ch] - 0.05);
    }

    std::vector<double> rec_hdr(n);
    assert(slimcv::merge_debevec_into(ptrs, times, resp.data(), h, w, ch, rec_hdr.data()));
    // Check correlation of log(rec_hdr) vs log(true_hdr) in non-saturated range
    double sum_a = 0.0, sum_b = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = n / 8; i < (7 * n) / 8; ++i) {
        sum_a += std::log(rec_hdr[i]);
        sum_b += std::log(true_hdr[i]);
        ++cnt;
    }
    const double mean_a = sum_a / static_cast<double>(cnt);
    const double mean_b = sum_b / static_cast<double>(cnt);
    double cov = 0.0, va = 0.0, vb = 0.0;
    for (std::size_t i = n / 8; i < (7 * n) / 8; ++i) {
        const double da = std::log(rec_hdr[i]) - mean_a;
        const double db = std::log(true_hdr[i]) - mean_b;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    const double r = cov / std::sqrt(va * vb);
    std::cout << "Debevec log-irradiance correlation: " << r << "\n";
    assert(r > 0.99);

    // Mertens exposure fusion + all 4 tonemaps + DCP + multiband_blend
    std::vector<std::vector<double>> imgs_d(P, std::vector<double>(n));
    std::vector<const double*> ptrs_d(P);
    for (std::size_t j = 0; j < P; ++j) {
        for (std::size_t i = 0; i < n; ++i) imgs_d[j][i] = static_cast<double>(imgs[j][i]) / 255.0;
        ptrs_d[j] = imgs_d[j].data();
    }
    std::vector<double> ldr(n);
    assert(slimcv::merge_mertens_into(ptrs_d, h, w, ch, 1.0, 1.0, 1.0, ldr.data()));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    assert(slimcv::tonemap_reinhard_into(true_hdr.data(), ldr.data(), h, w, ch));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    assert(slimcv::tonemap_drago_into(true_hdr.data(), ldr.data(), h, w, ch));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    assert(slimcv::tonemap_durand_into(true_hdr.data(), ldr.data(), h, w, ch, 1.0, 4.0, 1.0, 4.0, 0.4));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    assert(slimcv::tonemap_mantiuk_into(true_hdr.data(), ldr.data(), h, w, ch));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    assert(slimcv::dehaze_dcp_into(imgs_d[2].data(), ldr.data(), h, w, ch, 5, 0.95, 0.1, 8, 1e-3));
    for (double v : ldr) assert(std::isfinite(v) && v >= 0.0 && v <= 1.0);

    std::vector<double> mask_d(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = w / 2; x < w; ++x) mask_d[y * w + x] = 1.0;
    }
    std::vector<double> b1(n, 0.2), b2(n, 0.8);
    assert(slimcv::multiband_blend_into(b1.data(), b2.data(), mask_d.data(), ldr.data(), h, w, ch, 3));
    for (double v : ldr) assert(std::isfinite(v));
    std::cout << "Multiband blend left=" << ldr[0] << " right=" << ldr[(w - 1) * ch] << "\n" << std::flush;
    assert(ldr[0] < 0.3 && ldr[(w - 1) * ch] > 0.7);

    // Pyramid collapse constant identity check
    const std::size_t h0 = 17, w0 = 23;
    const std::size_t h1 = 9, w1 = 12;
    std::vector<double> lvl0(h0 * w0, 0.0);
    std::vector<double> lvl1(h1 * w1, 3.5);
    const double* lptrs[2] = {lvl0.data(), lvl1.data()};
    const std::size_t lh[2] = {h0, h1};
    const std::size_t lw[2] = {w0, w1};
    std::vector<double> collapsed(h0 * w0, 0.0);
    assert(slimcv::pyramid_collapse_into(lptrs, lh, lw, 1, collapsed.data()));
    for (double v : collapsed) assert(std::abs(v - 3.5) < 1e-12);
}

} // namespace

int main() {
    test_poisson_blend();
    test_inpaint_telea();
    test_ecc_and_fourier_mellin();
    test_debevec_hdr_and_enhance();
    std::cout << "ALL NATIVE ENHANCE/REG TESTS PASSED\n";
    return 0;
}
