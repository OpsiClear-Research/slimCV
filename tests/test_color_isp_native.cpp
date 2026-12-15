#include "slimcv/color_isp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace slimcv;

namespace {

int g_checks = 0;

void require(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error("test_color_isp_native check " + std::to_string(g_checks) + " failed: " + msg);
    }
}

void make_synthetic_bayer(
    std::size_t h,
    std::size_t w,
    BayerPattern pat,
    const std::vector<double>& gt_rgb,
    std::vector<double>& bayer) {
    bayer.resize(h * w);
    std::size_t ry = 0, rx = 0;
    switch (pat) {
        case BayerPattern::rggb: ry = 0; rx = 0; break;
        case BayerPattern::bggr: ry = 1; rx = 1; break;
        case BayerPattern::grbg: ry = 0; rx = 1; break;
        case BayerPattern::gbrg: ry = 1; rx = 0; break;
    }
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t py = (y & 1u) ^ ry;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t px = (x & 1u) ^ rx;
            const std::size_t c = (py == 0 && px == 0) ? 0 : ((py == 1 && px == 1) ? 2 : 1);
            bayer[y * w + x] = gt_rgb[(y * w + x) * 3 + c];
        }
    }
}

void test_demosaic_bayer() {
    const std::size_t h = 48;
    const std::size_t w = 52;
    std::vector<double> gt(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = static_cast<double>(y) / 14.0;
            const double dx = static_cast<double>(x) / 16.0;
            gt[(y * w + x) * 3 + 0] = 0.5 + 0.35 * std::sin(dx + 0.3 * dy);
            gt[(y * w + x) * 3 + 1] = 0.5 + 0.35 * std::cos(dx * 0.7 - dy * 0.9);
            gt[(y * w + x) * 3 + 2] = 0.5 + 0.35 * std::sin(dx * 1.1 + dy * 0.5 + 1.0);
        }
    }

    const std::array<BayerPattern, 4> patterns{
        BayerPattern::rggb, BayerPattern::bggr, BayerPattern::grbg, BayerPattern::gbrg
    };
    const std::array<DemosaicMethod, 2> methods{
        DemosaicMethod::malvar, DemosaicMethod::ahd
    };

    for (BayerPattern pat : patterns) {
        std::vector<double> bayer_d;
        make_synthetic_bayer(h, w, pat, gt, bayer_d);

        for (DemosaicMethod m : methods) {
            std::vector<double> out_d(h * w * 3, 0.0);
            require(demosaic_bayer_into(bayer_d.data(), out_d.data(), h, w, pat, m), "demosaic double ok");
            double interior_err = 0.0;
            std::size_t cnt = 0;
            for (std::size_t y = 4; y + 4 < h; ++y) {
                for (std::size_t x = 4; x + 4 < w; ++x) {
                    for (std::size_t c = 0; c < 3; ++c) {
                        interior_err += std::abs(out_d[(y * w + x) * 3 + c] - gt[(y * w + x) * 3 + c]);
                        ++cnt;
                    }
                }
            }
            const double mae = interior_err / static_cast<double>(cnt);
            require(mae < 0.015, "demosaic smooth image MAE < 0.015");

            // Check uint8, uint16, float32 overloads.
            std::vector<std::uint8_t> bayer_u8(h * w);
            std::vector<std::uint16_t> bayer_u16(h * w);
            std::vector<float> bayer_f32(h * w);
            for (std::size_t i = 0; i < h * w; ++i) {
                bayer_u8[i] = static_cast<std::uint8_t>(std::round(bayer_d[i] * 255.0));
                bayer_u16[i] = static_cast<std::uint16_t>(std::round(bayer_d[i] * 65535.0));
                bayer_f32[i] = static_cast<float>(bayer_d[i]);
            }
            std::vector<std::uint8_t> out_u8(h * w * 3);
            std::vector<std::uint16_t> out_u16(h * w * 3);
            std::vector<float> out_f32(h * w * 3);
            require(demosaic_bayer_into(bayer_u8.data(), out_u8.data(), h, w, pat, m), "demosaic u8 ok");
            require(demosaic_bayer_into(bayer_u16.data(), out_u16.data(), h, w, pat, m), "demosaic u16 ok");
            require(demosaic_bayer_into(bayer_f32.data(), out_f32.data(), h, w, pat, m), "demosaic f32 ok");
        }
    }

    // Small boundary sizes (1x1, 2x2, 3x3) and empty (0x0).
    std::vector<double> tiny_bayer{0.42};
    std::vector<double> tiny_rgb(3, 0.0);
    require(demosaic_bayer_into(tiny_bayer.data(), tiny_rgb.data(), 1, 1, BayerPattern::rggb, DemosaicMethod::malvar), "1x1 malvar");
    require(demosaic_bayer_into(tiny_bayer.data(), tiny_rgb.data(), 1, 1, BayerPattern::rggb, DemosaicMethod::ahd), "1x1 ahd");
    require(std::abs(tiny_rgb[0] - 0.42) < 1e-12 && std::abs(tiny_rgb[1] - 0.42) < 1e-12 && std::abs(tiny_rgb[2] - 0.42) < 1e-12,
            "1x1 constant preserves value");
    require(demosaic_bayer_into(static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0, 0), "0x0 ok");
}

void test_oklab_and_oklch() {
    // Reference values from Ottosson's specification:
    // White (1,1,1) -> (1, 0, 0); Black (0,0,0) -> (0, 0, 0);
    // Red (1,0,0) -> L ~ 0.627955, a ~ 0.224863, b ~ 0.125846.
    const std::vector<double> rgb{
        0.0, 0.0, 0.0,
        1.0, 1.0, 1.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.3, 0.6, 0.9
    };
    const std::size_t n = rgb.size() / 3;
    std::vector<double> lab(n * 3), back(n * 3), lch(n * 3), back_lch(n * 3);

    require(rgb2oklab_into(rgb.data(), lab.data(), n), "rgb2oklab ok");
    require(std::abs(lab[0]) < 1e-12 && std::abs(lab[1]) < 1e-12 && std::abs(lab[2]) < 1e-12, "black OKLab");
    require(std::abs(lab[3] - 1.0) < 1e-6 && std::abs(lab[4]) < 1e-6 && std::abs(lab[5]) < 1e-6, "white OKLab");
    require(std::abs(lab[6] - 0.627955) < 1e-4 && std::abs(lab[7] - 0.224863) < 1e-4 && std::abs(lab[8] - 0.125846) < 1e-4,
            "pure red OKLab");

    require(oklab2rgb_into(lab.data(), back.data(), n), "oklab2rgb ok");
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        require(std::abs(back[i] - rgb[i]) < 1e-12, "OKLab exact roundtrip");
    }

    // Unclipped out-of-gamut OKLab roundtrip.
    const std::vector<double> oog_lab{0.5, 0.35, -0.35, 0.9, -0.25, 0.30};
    std::vector<double> oog_rgb(6), oog_back(6);
    require(oklab2rgb_into(oog_lab.data(), oog_rgb.data(), 2), "oog oklab2rgb ok");
    require(rgb2oklab_into(oog_rgb.data(), oog_back.data(), 2), "oog rgb2oklab ok");
    for (std::size_t i = 0; i < oog_lab.size(); ++i) {
        require(std::abs(oog_back[i] - oog_lab[i]) < 1e-11, "out-of-gamut OKLab exact roundtrip without clipping");
    }

    // OKLCh check & roundtrip (float32 and float64).
    require(rgb2oklch_into(rgb.data(), lch.data(), n), "rgb2oklch ok");
    for (std::size_t i = 0; i < n; ++i) {
        require(std::abs(lch[i * 3 + 0] - lab[i * 3 + 0]) < 1e-12, "OKLCh L matches OKLab L");
        require(lch[i * 3 + 1] >= 0.0, "OKLCh C >= 0");
        require(lch[i * 3 + 2] >= 0.0 && lch[i * 3 + 2] < 6.28318530718, "OKLCh h_rad in [0, 2*pi)");
    }
    require(oklch2rgb_into(lch.data(), back_lch.data(), n), "oklch2rgb ok");
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        require(std::abs(back_lch[i] - rgb[i]) < 1e-12, "OKLCh exact roundtrip");
    }

    std::vector<float> rgb_f(rgb.size());
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb_f[i] = static_cast<float>(rgb[i]);
    std::vector<float> lab_f(n * 3), back_f(n * 3);
    require(rgb2oklab_into(rgb_f.data(), lab_f.data(), n), "rgb2oklab f32");
    require(oklab2rgb_into(lab_f.data(), back_f.data(), n), "oklab2rgb f32");
    for (std::size_t i = 0; i < rgb_f.size(); ++i) {
        require(std::abs(back_f[i] - rgb_f[i]) < 1e-5f, "OKLab f32 roundtrip");
    }
}

void test_ictcp() {
    const std::vector<double> rgb{
        0.0, 0.0, 0.0,
        1.0, 1.0, 1.0,
        1.0, 0.0, 0.0,
        0.2, 0.5, 0.8
    };
    const std::size_t n = rgb.size() / 3;
    std::vector<double> ictcp(n * 3), back(n * 3);

    // 10000 nits: white (1,1,1) -> (1, 0, 0)
    require(rgb2ictcp_into(rgb.data(), ictcp.data(), n, 10000.0), "rgb2ictcp 10000");
    require(std::abs(ictcp[3] - 1.0) < 1e-12 && std::abs(ictcp[4]) < 1e-12 && std::abs(ictcp[5]) < 1e-12,
            "ICtCp 10000 white == (1, 0, 0)");
    require(ictcp2rgb_into(ictcp.data(), back.data(), n, 10000.0), "ictcp2rgb 10000");
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        require(std::abs(back[i] - rgb[i]) < 1e-11, "ICtCp 10000 roundtrip");
    }

    // 100 nits SDR white -> PQ(0.01) ~ 0.5080784
    require(rgb2ictcp_into(rgb.data(), ictcp.data(), n, 100.0), "rgb2ictcp 100");
    require(std::abs(ictcp[3] - 0.5080784215) < 1e-6 && std::abs(ictcp[4]) < 1e-12 && std::abs(ictcp[5]) < 1e-12,
            "ICtCp 100 nit white PQ value");
    require(ictcp2rgb_into(ictcp.data(), back.data(), n, 100.0), "ictcp2rgb 100");
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        require(std::abs(back[i] - rgb[i]) < 1e-11, "ICtCp 100 roundtrip");
    }

    // Invalid peak_nits rejected
    require(!rgb2ictcp_into(rgb.data(), ictcp.data(), n, 0.0), "peak_nits=0 rejected");
    require(!ictcp2rgb_into(ictcp.data(), back.data(), n, -10.0), "peak_nits<0 rejected");
}

void test_white_balance() {
    // Biased RGB image: R boosted 1.5x, G 1.0x, B 0.5x on neutral gray pixels
    const std::vector<double> biased{
        0.60, 0.40, 0.20,
        0.30, 0.20, 0.10,
        0.75, 0.50, 0.25,
        0.15, 0.10, 0.05
    };
    const std::size_t n = biased.size() / 3;
    std::vector<double> out_gw(biased.size()), out_sog(biased.size());

    require(white_balance_into(biased.data(), out_gw.data(), n, WhiteBalanceMethod::gray_world), "gray_world ok");
    require(white_balance_into(biased.data(), out_sog.data(), n, WhiteBalanceMethod::shades_of_gray, 6.0), "shades_of_gray ok");

    for (std::size_t i = 0; i < n; ++i) {
        require(std::abs(out_gw[i * 3 + 0] - out_gw[i * 3 + 1]) < 1e-12 &&
                std::abs(out_gw[i * 3 + 1] - out_gw[i * 3 + 2]) < 1e-12,
                "gray_world neutralizes proportional color cast");
        require(std::abs(out_sog[i * 3 + 0] - out_sog[i * 3 + 1]) < 1e-12 &&
                std::abs(out_sog[i * 3 + 1] - out_sog[i * 3 + 2]) < 1e-12,
                "shades_of_gray neutralizes proportional color cast");
    }

    // uint8 and uint16 support
    std::vector<std::uint8_t> u8_in{150, 100, 50, 75, 50, 25};
    std::vector<std::uint8_t> u8_out(6);
    require(white_balance_into(u8_in.data(), u8_out.data(), 2, WhiteBalanceMethod::gray_world), "wb u8 ok");
    require(std::abs(int(u8_out[0]) - int(u8_out[1])) <= 1 && std::abs(int(u8_out[1]) - int(u8_out[2])) <= 1, "wb u8 neutralized");

    require(!white_balance_into(biased.data(), out_sog.data(), n, WhiteBalanceMethod::shades_of_gray, 0.0), "p=0 rejected");
}

void test_retinex_msrcr() {
    const std::size_t h = 64, w = 64;
    std::vector<double> img(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double tex = 0.5 + 0.35 * std::sin(static_cast<double>(x) / 3.0) * std::cos(static_cast<double>(y) / 4.0);
            const double illum = (x < w / 2) ? 0.1 : 1.0;
            const std::size_t idx = (y * w + x) * 3;
            img[idx + 0] = tex * illum;
            img[idx + 1] = 0.85 * tex * illum;
            img[idx + 2] = 0.65 * tex * illum;
        }
    }

    const std::array<double, 3> sigmas{15.0, 80.0, 250.0};
    std::vector<double> out(h * w * 3);
    require(retinex_msrcr_into(img.data(), out.data(), h, w, sigmas), "retinex_msrcr double ok");

    double dark_sum = 0.0, bright_sum = 0.0;
    std::size_t dark_n = 0, bright_n = 0;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const double v = out[(y * w + x) * 3 + c];
                require(std::isfinite(v) && v >= 0.0 && v <= 1.0, "MSRCR output in [0, 1]");
                if (x < w / 2) {
                    dark_sum += v;
                    ++dark_n;
                } else {
                    bright_sum += v;
                    ++bright_n;
                }
            }
        }
    }
    const double dark_mean = dark_sum / static_cast<double>(dark_n);
    const double bright_mean = bright_sum / static_cast<double>(bright_n);
    require(dark_mean > 0.15 && bright_mean > dark_mean, "MSRCR lifts shadow half cleanly");

    // Constant image remains bounded without NaN
    std::vector<float> flat(16 * 16 * 3, 0.5f);
    std::vector<float> flat_out(16 * 16 * 3, -1.0f);
    require(retinex_msrcr_into(flat.data(), flat_out.data(), 16, 16, sigmas), "MSRCR flat float32 ok");
    for (float v : flat_out) {
        require(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "MSRCR flat finite in [0, 1]");
    }

    // Invalid params rejected
    require(!retinex_msrcr_into(img.data(), out.data(), h, w, {}), "empty sigmas rejected");
    const std::array<double, 1> bad_sigmas{-5.0};
    require(!retinex_msrcr_into(img.data(), out.data(), h, w, bad_sigmas), "negative sigma rejected");
}

} // namespace

int main() {
    test_demosaic_bayer();
    test_oklab_and_oklch();
    test_ictcp();
    test_white_balance();
    test_retinex_msrcr();
    std::cout << "test_color_isp_native: " << g_checks << " checks passed\n";
    return 0;
}
