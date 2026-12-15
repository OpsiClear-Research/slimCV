#include "slimcv/wavelets.hpp"
#include "slimcv/restoration_denoise.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";                 \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

const std::vector<std::string> k_all_wavelets = {
    "haar", "db1", "db2", "db3", "db4", "db5", "db6", "db7", "db8", "db9", "db10",
    "sym2", "sym3", "sym4", "sym5", "sym6", "sym7", "sym8",
    "coif1", "coif2", "coif3", "coif4", "coif5",
    "bior2.2", "bior5.3", "bior4.4", "bior9.7",
    "rbio2.2", "rbio5.3", "rbio4.4", "rbio9.7"
};

const std::vector<std::string> k_all_modes = {
    "symmetric", "reflect", "zero", "constant", "periodic", "periodization"
};

double max_abs_diff(const double* a, const double* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

int test_1d_all_wavelets_and_modes() {
    std::mt19937_64 rng(2026);
    std::normal_distribution<double> dist(0.0, 1.0);
    const std::vector<std::size_t> sizes = {1, 2, 3, 7, 16, 33, 64, 129};

    for (const auto& wname : k_all_wavelets) {
        const auto kind = slimcv::parse_wavelet(wname);
        for (const auto& mname : k_all_modes) {
            const auto mode = slimcv::parse_wavelet_mode(mname);
            for (std::size_t n : sizes) {
                std::vector<double> x(n);
                for (double& v : x) v = dist(rng);

                const auto [lo_len, hi_len] = slimcv::dwt_axis_lengths(n, kind, mode);
                std::vector<double> lo(lo_len), hi(hi_len);
                slimcv::dwt_1d(x.data(), lo.data(), hi.data(), n, kind, mode);

                const std::size_t rec_len = slimcv::idwt_axis_length(lo_len, hi_len, kind, mode);
                CHECK(rec_len >= n, "idwt_axis_length < n for " + wname);
                std::vector<double> rec(rec_len);
                slimcv::idwt_1d(lo.data(), hi.data(), rec.data(), lo_len, hi_len, rec_len, kind, mode);

                const double err = max_abs_diff(x.data(), rec.data(), n);
                if (err >= 1e-12) {
                    std::cerr << "1D PR error " << err << " for " << wname
                              << " mode=" << mname << " n=" << n << "\n";
                    return 1;
                }

                // Float32 roundtrip (exercises AVX2 8-wide float32 lanes when n >= 16)
                std::vector<float> xf(n);
                for (std::size_t i = 0; i < n; ++i) xf[i] = static_cast<float>(x[i]);
                std::vector<float> lof(lo_len), hif(hi_len), recf(rec_len);
                slimcv::dwt_1d(xf.data(), lof.data(), hif.data(), n, kind, mode);
                slimcv::idwt_1d(lof.data(), hif.data(), recf.data(), lo_len, hi_len, rec_len, kind, mode);
                float max_ferr = 0.0f;
                for (std::size_t i = 0; i < n; ++i) {
                    max_ferr = std::max(max_ferr, std::abs(xf[i] - recf[i]));
                }
                if (max_ferr >= 1e-4f) {
                    std::cerr << "1D f32 PR error " << max_ferr << " for " << wname
                              << " mode=" << mname << " n=" << n << "\n";
                    return 1;
                }
            }
        }
    }
    return 0;
}

int test_nd_1d_2d_3d_all_wavelets() {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);

    // 1D, 2D, 3D shapes (including odd extents for lifting & even extents for all)
    const std::vector<std::vector<std::size_t>> shapes = {
        {64},
        {32, 48},
        {16, 18, 20},
    };
    const std::vector<std::vector<std::size_t>> axes_list = {
        {0},
        {0, 1},
        {0, 1, 2},
    };

    for (const auto& wname : k_all_wavelets) {
        const auto kind = slimcv::parse_wavelet(wname);
        for (std::size_t s_idx = 0; s_idx < shapes.size(); ++s_idx) {
            const auto& shape = shapes[s_idx];
            const auto& axes = axes_list[s_idx];
            std::size_t numel = 1;
            for (std::size_t d : shape) numel *= d;

            std::vector<double> x(numel);
            for (double& v : x) v = dist(rng);

            // 1-level dwt_nd / idwt_nd
            auto bands = slimcv::dwt_nd(x.data(), shape, axes, kind, slimcv::WaveletMode::symmetric);
            std::vector<std::size_t> out_shape;
            auto rec = slimcv::idwt_nd<double>(bands, axes, kind, slimcv::WaveletMode::symmetric, out_shape);
            CHECK(out_shape == shape, "idwt_nd shape mismatch for " + wname);
            const double err1 = max_abs_diff(x.data(), rec.data(), numel);
            CHECK(err1 < 1e-12, "idwt_nd PR failed for " + wname);

            // multi-level wavedec_nd / waverec_nd
            auto decomp = slimcv::wavedec_nd(x.data(), shape, axes, kind, -1, slimcv::WaveletMode::symmetric);
            auto rec_ml = slimcv::waverec_nd(decomp, axes, kind, slimcv::WaveletMode::symmetric, out_shape);
            CHECK(out_shape == shape, "waverec_nd shape mismatch for " + wname);
            const double err_ml = max_abs_diff(x.data(), rec_ml.data(), numel);
            CHECK(err_ml < 1e-12, "waverec_nd PR failed for " + wname);

            // Float32 ND 1-level roundtrip
            std::vector<float> xf(numel);
            for (std::size_t i = 0; i < numel; ++i) xf[i] = static_cast<float>(x[i]);
            auto bands_f = slimcv::dwt_nd(xf.data(), shape, axes, kind, slimcv::WaveletMode::symmetric);
            auto rec_f = slimcv::idwt_nd<float>(bands_f, axes, kind, slimcv::WaveletMode::symmetric, out_shape);
            CHECK(out_shape == shape, "idwt_nd f32 shape mismatch for " + wname);
            float max_ferr = 0.0f;
            for (std::size_t i = 0; i < numel; ++i) max_ferr = std::max(max_ferr, std::abs(xf[i] - rec_f[i]));
            CHECK(max_ferr < 1e-4f, "idwt_nd f32 PR failed for " + wname);
        }
    }

    // Odd-sized 2D & 3D lifting roundtrip (exact shape preservation!)
    for (const auto& wname : {"bior2.2", "bior5.3", "bior4.4", "bior9.7", "rbio5.3", "rbio9.7"}) {
        const auto kind = slimcv::parse_wavelet(wname);
        const std::vector<std::size_t> shape3{13, 17, 19};
        const std::vector<std::size_t> axes3{0, 1, 2};
        std::vector<double> x(13 * 17 * 19);
        for (double& v : x) v = dist(rng);
        auto decomp = slimcv::wavedec_nd(x.data(), shape3, axes3, kind, 2, slimcv::WaveletMode::symmetric);
        std::vector<std::size_t> out_shape;
        auto rec = slimcv::waverec_nd(decomp, axes3, kind, slimcv::WaveletMode::symmetric, out_shape);
        CHECK(out_shape == shape3, "Odd 3D lifting waverec shape mismatch");
        CHECK(max_abs_diff(x.data(), rec.data(), x.size()) < 1e-12, "Odd 3D lifting PR error");
    }
    return 0;
}

int test_int16_cdf53_exact_bit_for_bit() {
    std::mt19937_64 rng(999);
    std::uniform_int_distribution<int> dist(-32768, 32767);

    // 1D tests across small, odd, even, and AVX2-sized arrays including extreme values
    for (const std::string& wname : {"bior5.3", "bior2.2", "rbio5.3"}) {
        const auto kind = slimcv::parse_wavelet(wname);
        for (const auto& mname : k_all_modes) {
            const auto mode = slimcv::parse_wavelet_mode(mname);
            for (std::size_t n : {1, 2, 3, 4, 5, 17, 31, 32, 33, 64, 127, 257}) {
                std::vector<std::int16_t> x(n);
                for (std::size_t i = 0; i < n; ++i) {
                    if (i % 7 == 0) x[i] = std::numeric_limits<std::int16_t>::min();
                    else if (i % 7 == 1) x[i] = std::numeric_limits<std::int16_t>::max();
                    else x[i] = static_cast<std::int16_t>(dist(rng));
                }
                const auto [lo_len, hi_len] = slimcv::dwt_axis_lengths(n, kind, mode);
                std::vector<std::int32_t> lo(lo_len), hi(hi_len);
                slimcv::dwt_1d_cdf53_i16(x.data(), lo.data(), hi.data(), n, kind, mode);

                const std::size_t rec_len = slimcv::idwt_axis_length(lo_len, hi_len, kind, mode);
                std::vector<std::int16_t> rec(rec_len);
                slimcv::idwt_1d_cdf53_i16(lo.data(), hi.data(), rec.data(), lo_len, hi_len, kind, mode);

                for (std::size_t i = 0; i < n; ++i) {
                    if (rec[i] != x[i]) {
                        std::cerr << "FAIL int16: w=" << wname << " m=" << mname
                                  << " n=" << n << " i=" << i
                                  << " exp=" << x[i] << " got=" << rec[i] << "\n";
                        return 1;
                    }
                }
            }
        }
    }

    // 2D and 3D int16 CDF 5/3 lossless roundtrip
    for (const auto& shape : {std::vector<std::size_t>{31, 47}, std::vector<std::size_t>{9, 13, 17}}) {
        std::vector<std::size_t> axes(shape.size());
        std::iota(axes.begin(), axes.end(), std::size_t{0});
        std::size_t numel = 1;
        for (std::size_t d : shape) numel *= d;
        std::vector<std::int16_t> x(numel);
        for (std::size_t i = 0; i < numel; ++i) {
            x[i] = (i % 13 == 0) ? std::int16_t(-32768)
                 : ((i % 13 == 1) ? std::int16_t(32767) : static_cast<std::int16_t>(dist(rng)));
        }
        auto bands = slimcv::dwt_nd_cdf53_i16(x.data(), shape, axes, slimcv::WaveletKind::bior53, slimcv::WaveletMode::symmetric);
        std::vector<std::size_t> out_shape;
        auto rec = slimcv::idwt_nd_cdf53_i16(bands, axes, slimcv::WaveletKind::bior53, slimcv::WaveletMode::symmetric, out_shape);
        CHECK(out_shape == shape, "ND int16 CDF 5/3 shape mismatch");
        CHECK(rec == x, "ND int16 CDF 5/3 bit-for-bit mismatch");
    }
    return 0;
}

int test_swt_1d_2d() {
    std::mt19937_64 rng(515);
    std::normal_distribution<double> dist(0.0, 1.0);

    // The adjoint undoes the half-filter shift of the centered circular convolution.
    for (const std::string& wname : {"haar", "db2", "db4", "sym4", "coif2"}) {
        const auto kind = slimcv::parse_wavelet(wname);
        const std::size_t n = 64;
        std::vector<double> x(n);
        for (double& v : x) v = dist(rng);

        auto swt_res = slimcv::swt_nd(x.data(), std::array<std::size_t, 1>{n},
                                      std::array<std::size_t, 1>{0}, kind, 3, 0);
        CHECK(swt_res.size() == 3, "1D SWT level count mismatch");
        for (const auto& lv : swt_res) {
            CHECK(lv.size() == 2, "1D SWT subband count mismatch");
            CHECK(lv[0].data.size() == n && lv[1].data.size() == n, "1D SWT length mismatch");
        }

        // Check finest level (swt_res.back(), step=1) perfect reconstruction via adjoint dual filter
        const auto dlo = slimcv::wavelet_dec_lo(kind);
        const auto dhi = slimcv::wavelet_dec_hi(kind);
        const std::size_t flen = dlo.size();
        const auto& cA1 = swt_res.back()[0].data;
        const auto& cD1 = swt_res.back()[1].data;
        double max_err = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t k = 0; k < flen; ++k) {
                const std::size_t idx = (i + n + k - flen / 2) % n;
                acc += dlo[k] * cA1[idx] + dhi[k] * cD1[idx];
            }
            max_err = std::max(max_err, std::abs(0.5 * acc - x[i]));
        }
        CHECK(max_err < 1e-12, "1D SWT dual identity failed for " + wname);
    }

    // 2D SWT
    const std::array<std::size_t, 2> shape2{32, 32};
    const std::array<std::size_t, 2> axes2{0, 1};
    std::vector<double> img(32 * 32);
    for (double& v : img) v = dist(rng);
    auto swt2 = slimcv::swt_nd(img.data(), shape2, axes2, slimcv::WaveletKind::db3, 2, 0);
    CHECK(swt2.size() == 2, "2D SWT level count mismatch");
    CHECK(swt2[0].size() == 4 && swt2[1].size() == 4, "2D SWT subband count mismatch");
    for (const auto& sb : swt2[0]) {
        CHECK(sb.shape[0] == 32 && sb.shape[1] == 32, "2D SWT shape mismatch");
    }
    return 0;
}

int test_denoise_wavelet_upgraded() {
    std::mt19937_64 rng(31415);
    std::normal_distribution<double> noise_dist(0.0, 0.1);

    // 2D RGB YCbCr denoising with sym4
    {
        const std::size_t h = 48, w = 48, ch = 3;
        std::vector<double> clean(h * w * ch), noisy(h * w * ch), out(h * w * ch);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const double base = 0.5 + 0.3 * std::sin(0.15 * x) * std::cos(0.15 * y);
                for (std::size_t c = 0; c < ch; ++c) {
                    const double v = std::clamp(base + 0.05 * static_cast<double>(c), 0.0, 1.0);
                    clean[(y * w + x) * ch + c] = v;
                    noisy[(y * w + x) * ch + c] = std::clamp(v + noise_dist(rng), 0.0, 1.0);
                }
            }
        }
        const std::array<std::size_t, 2> sp{h, w};
        const bool ok = slimcv::denoise_wavelet_nd(
            noisy.data(), out.data(), sp, ch, slimcv::WaveletKind::sym4, 2,
            0.1, false, true, true, true, true, nullptr);
        CHECK(ok, "denoise_wavelet_nd YCbCr sym4 failed");

        double mse_noisy = 0.0, mse_denoised = 0.0;
        for (std::size_t i = 0; i < clean.size(); ++i) {
            const double dn = noisy[i] - clean[i];
            const double dd = out[i] - clean[i];
            mse_noisy += dn * dn;
            mse_denoised += dd * dd;
        }
        CHECK(mse_denoised < mse_noisy * 0.5, "YCbCr sym4 denoising did not reduce MSE");
    }

    // 3D volume denoising with db4
    {
        const std::size_t d = 24, h = 32, w = 32;
        std::vector<double> clean(d * h * w), noisy(d * h * w), out(d * h * w);
        for (std::size_t z = 0; z < d; ++z) {
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    const double dx = static_cast<double>(x) - 16.0;
                    const double dy = static_cast<double>(y) - 16.0;
                    const double dz = static_cast<double>(z) - 12.0;
                    const double v = 0.2 + 0.7 * std::exp(-(dx * dx + dy * dy + dz * dz) / 72.0);
                    const std::size_t idx = (z * h + y) * w + x;
                    clean[idx] = v;
                    noisy[idx] = v + noise_dist(rng);
                }
            }
        }
        const std::array<std::size_t, 3> sp{d, h, w};
        const bool ok = slimcv::denoise_wavelet_nd(
            noisy.data(), out.data(), sp, 1, slimcv::WaveletKind::db4, 2,
            0.1, false, true, true, false, true, nullptr);
        CHECK(ok, "3D denoise_wavelet_nd db4 failed");
        double mse_noisy = 0.0, mse_denoised = 0.0;
        for (std::size_t i = 0; i < clean.size(); ++i) {
            const double dn = noisy[i] - clean[i];
            const double dd = out[i] - clean[i];
            mse_noisy += dn * dn;
            mse_denoised += dd * dd;
        }
        std::cout << "3D db4 (sigma=0.1) mse_noisy=" << mse_noisy << " mse_denoised=" << mse_denoised << "\n";
        CHECK(mse_denoised < mse_noisy * 0.5, "3D db4 denoising did not reduce MSE");

        // Also check automatic_sigma=true with haar level=2
        const bool ok_auto = slimcv::denoise_wavelet_nd(
            noisy.data(), out.data(), sp, 1, slimcv::WaveletKind::haar, 2,
            0.0, true, true, true, false, true, nullptr);
        CHECK(ok_auto, "3D denoise_wavelet_nd haar auto failed");
        double mse_auto = 0.0;
        for (std::size_t i = 0; i < clean.size(); ++i) {
            const double dd = out[i] - clean[i];
            mse_auto += dd * dd;
        }
        std::cout << "3D haar (auto) mse_denoised=" << mse_auto << "\n";
        CHECK(mse_auto < mse_noisy * 0.25, "3D haar auto denoising did not reduce MSE");
    }

    // Existing denoise_wavelet / estimate_sigma signature check
    {
        std::vector<double> img(32 * 32), out(32 * 32);
        for (double& v : img) v = 0.5 + noise_dist(rng);
        const double sig = slimcv::estimate_sigma(img.data(), 32, 32, 1, 0, true);
        CHECK(std::isfinite(sig) && sig > 0.05 && sig < 0.15, "estimate_sigma out of expected range");
        const bool ok = slimcv::denoise_wavelet(img.data(), out.data(), 32, 32, 1, true, 4, 2, 0.1, false, true, true);
        CHECK(ok, "existing denoise_wavelet failed");
    }
    return 0;
}

}  // namespace

int main() {
    std::cout << "has_avx2=" << (slimcv::has_avx2() ? 1 : 0) << "\n";
    if (test_1d_all_wavelets_and_modes() != 0) return 1;
    if (test_nd_1d_2d_3d_all_wavelets() != 0) return 1;
    if (test_int16_cdf53_exact_bit_for_bit() != 0) return 1;
    if (test_swt_1d_2d() != 0) return 1;
    if (test_denoise_wavelet_upgraded() != 0) return 1;
    std::cout << "ALL NATIVE WAVELET TESTS PASSED\n";
    return 0;
}
