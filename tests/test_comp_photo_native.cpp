#include "slimcv/color_isp.hpp"
#include "slimcv/comp_photo.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace slimcv;

namespace {

int g_checks = 0;

void require(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error("test_comp_photo_native check " + std::to_string(g_checks) + " failed: " + msg);
    }
}

double compute_psnr(const std::vector<double>& a, const std::vector<double>& b, double peak = 1.0) {
    double mse = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        mse += d * d;
    }
    mse /= static_cast<double>(a.size());
    if (mse <= 1e-18) return 120.0;
    return 10.0 * std::log10((peak * peak) / mse);
}

void make_bayer(
    std::size_t h,
    std::size_t w,
    BayerPattern pat,
    const std::vector<double>& rgb,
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
            bayer[y * w + x] = rgb[(y * w + x) * 3 + c];
        }
    }
}

void test_rcd_demosaic() {
    const std::size_t h = 64;
    const std::size_t w = 64;
    std::vector<double> gt(h * w * 3);
    // Synthetic Bayer test chart with diagonal stripes, radial rings, and smooth color modulation.
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = static_cast<double>(y) - 31.5;
            const double dx = static_cast<double>(x) - 31.5;
            const double diag = 0.5 + 0.35 * std::sin(0.35 * (dx + dy));
            const double ring = 0.5 + 0.30 * std::cos(0.45 * std::hypot(dx, dy));
            gt[(y * w + x) * 3 + 0] = std::clamp(0.6 * diag + 0.4 * ring, 0.05, 0.95);
            gt[(y * w + x) * 3 + 1] = std::clamp(0.5 * diag + 0.5 * ring, 0.05, 0.95);
            gt[(y * w + x) * 3 + 2] = std::clamp(0.4 * diag + 0.6 * ring, 0.05, 0.95);
        }
    }

    const std::array<BayerPattern, 4> patterns{
        BayerPattern::rggb, BayerPattern::bggr, BayerPattern::grbg, BayerPattern::gbrg
    };
    for (BayerPattern pat : patterns) {
        std::vector<double> bayer;
        make_bayer(h, w, pat, gt, bayer);
        std::vector<double> out_rcd(h * w * 3, 0.0);
        require(demosaic_bayer_into(bayer.data(), out_rcd.data(), h, w, pat, DemosaicMethod::rcd),
                "rcd double ok");

        std::vector<double> gt_int, rcd_int;
        for (std::size_t y = 4; y + 4 < h; ++y) {
            for (std::size_t x = 4; x + 4 < w; ++x) {
                for (std::size_t c = 0; c < 3; ++c) {
                    gt_int.push_back(gt[(y * w + x) * 3 + c]);
                    rcd_int.push_back(out_rcd[(y * w + x) * 3 + c]);
                }
            }
        }
        const double psnr = compute_psnr(gt_int, rcd_int, 1.0);
        require(psnr > 30.0, "RCD PSNR > 30 dB on synthetic diagonal/ring chart (got " + std::to_string(psnr) + ")");

        // Verify uint8, uint16, float32 overloads.
        std::vector<std::uint8_t> b_u8(h * w);
        std::vector<std::uint16_t> b_u16(h * w);
        std::vector<float> b_f32(h * w);
        for (std::size_t i = 0; i < h * w; ++i) {
            b_u8[i] = static_cast<std::uint8_t>(std::round(bayer[i] * 255.0));
            b_u16[i] = static_cast<std::uint16_t>(std::round(bayer[i] * 65535.0));
            b_f32[i] = static_cast<float>(bayer[i]);
        }
        std::vector<std::uint8_t> o_u8(h * w * 3);
        std::vector<std::uint16_t> o_u16(h * w * 3);
        std::vector<float> o_f32(h * w * 3);
        require(demosaic_bayer_into(b_u8.data(), o_u8.data(), h, w, pat, DemosaicMethod::rcd), "rcd u8");
        require(demosaic_bayer_into(b_u16.data(), o_u16.data(), h, w, pat, DemosaicMethod::rcd), "rcd u16");
        require(demosaic_bayer_into(b_f32.data(), o_f32.data(), h, w, pat, DemosaicMethod::rcd), "rcd f32");
    }

    // 1x1 edge case
    double tiny_in = 0.5;
    double tiny_out[3]{};
    require(demosaic_bayer_into(&tiny_in, tiny_out, 1, 1, BayerPattern::rggb, DemosaicMethod::rcd), "1x1 rcd");
    require(std::abs(tiny_out[0] - 0.5) < 1e-12 && std::abs(tiny_out[1] - 0.5) < 1e-12 &&
                std::abs(tiny_out[2] - 0.5) < 1e-12,
            "1x1 rcd constant");
}

void box_blur_2d(const std::vector<double>& src, std::vector<double>& dst, std::size_t h, std::size_t w, int r) {
    dst.assign(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            int cnt = 0;
            for (int dy = -r; dy <= r; ++dy) {
                const std::ptrdiff_t yy = std::clamp<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(y) + dy, 0,
                                                                    static_cast<std::ptrdiff_t>(h - 1));
                for (int dx = -r; dx <= r; ++dx) {
                    const std::ptrdiff_t xx = std::clamp<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(x) + dx, 0,
                                                                        static_cast<std::ptrdiff_t>(w - 1));
                    acc += src[static_cast<std::size_t>(yy) * w + static_cast<std::size_t>(xx)];
                    ++cnt;
                }
            }
            dst[y * w + x] = acc / static_cast<double>(cnt);
        }
    }
}

void test_focus_stack() {
    const std::size_t h = 48;
    const std::size_t w = 64;
    std::vector<double> sharp(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            sharp[y * w + x] = 0.5 + 0.4 * std::sin(0.9 * static_cast<double>(x)) * std::cos(0.9 * static_cast<double>(y));
        }
    }
    std::vector<double> blurred;
    box_blur_2d(sharp, blurred, h, w, 3);

    // Frame 0: sharp on left half, blurred on right half.
    // Frame 1: blurred on left half, sharp on right half.
    std::vector<double> f0(h * w), f1(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t idx = y * w + x;
            f0[idx] = (x < w / 2) ? sharp[idx] : blurred[idx];
            f1[idx] = (x < w / 2) ? blurred[idx] : sharp[idx];
        }
    }

    const std::array<const double*, 2> ptrs{f0.data(), f1.data()};
    std::vector<double> fused(h * w, 0.0);
    require(focus_stack_into(ptrs, fused.data(), h, w, 1, 5, 4), "focus_stack_into ok");

    // Verify fused image closely matches sharp everywhere away from center seam.
    double mae_left = 0.0, mae_right = 0.0;
    std::size_t cnt_l = 0, cnt_r = 0;
    for (std::size_t y = 4; y + 4 < h; ++y) {
        for (std::size_t x = 4; x + 4 < w / 2 - 4; ++x) {
            mae_left += std::abs(fused[y * w + x] - sharp[y * w + x]);
            ++cnt_l;
        }
        for (std::size_t x = w / 2 + 4; x + 4 < w - 4; ++x) {
            mae_right += std::abs(fused[y * w + x] - sharp[y * w + x]);
            ++cnt_r;
        }
    }
    require(mae_left / static_cast<double>(cnt_l) < 0.02, "focus_stack selects sharp left half");
    require(mae_right / static_cast<double>(cnt_r) < 0.02, "focus_stack selects sharp right half");

    // Identical frames invariance
    const std::array<const double*, 2> same_ptrs{sharp.data(), sharp.data()};
    std::vector<double> fused_same(h * w, 0.0);
    require(focus_stack_into(same_ptrs, fused_same.data(), h, w, 1, 5, 4), "focus_stack identical ok");
    double max_diff = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        max_diff = std::max(max_diff, std::abs(fused_same[i] - sharp[i]));
    }
    require(max_diff < 1e-12, "focus_stack identical frames invariant");
}

void test_merge_burst_hdr_plus() {
    const std::size_t h = 48;
    const std::size_t w = 48;
    const std::size_t ch = 3;
    std::vector<double> gt(h * w * ch);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double v = 0.5 + 0.3 * std::sin(0.2 * static_cast<double>(x) + 0.15 * static_cast<double>(y));
            gt[(y * w + x) * 3 + 0] = v;
            gt[(y * w + x) * 3 + 1] = 0.8 * v + 0.1;
            gt[(y * w + x) * 3 + 2] = 0.6 * v + 0.2;
        }
    }

    const std::size_t n_frames = 8;
    const double sigma = 0.05;
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> noise(0.0, sigma);

    const std::array<std::pair<int, int>, 8> shifts{{
        {0, 0}, {1, 0}, {0, -1}, {-1, 1}, {2, -1}, {-1, -1}, {1, 2}, {0, 1}
    }};

    std::vector<std::vector<double>> frames(n_frames, std::vector<double>(h * w * ch));
    std::vector<const double*> ptrs(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        const int sdy = shifts[k].first;
        const int sdx = shifts[k].second;
        for (std::size_t y = 0; y < h; ++y) {
            const std::size_t sy = static_cast<std::size_t>(std::clamp<int>(static_cast<int>(y) - sdy, 0, static_cast<int>(h - 1)));
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t sx = static_cast<std::size_t>(std::clamp<int>(static_cast<int>(x) - sdx, 0, static_cast<int>(w - 1)));
                for (std::size_t c = 0; c < ch; ++c) {
                    frames[k][(y * w + x) * ch + c] = gt[(sy * w + sx) * ch + c] + noise(rng);
                }
            }
        }
        ptrs[k] = frames[k].data();
    }

    // Inject a ghosting outlier square into frame 3 to verify Wiener rejection.
    for (std::size_t y = 16; y < 28; ++y) {
        for (std::size_t x = 16; x < 28; ++x) {
            for (std::size_t c = 0; c < ch; ++c) {
                frames[3][(y * w + x) * ch + c] += 0.7;
            }
        }
    }

    std::vector<double> merged(h * w * ch, 0.0);
    require(merge_burst_hdr_plus_into(ptrs, merged.data(), h, w, ch, 16, sigma, 8.0),
            "merge_burst_hdr_plus_into ok");

    auto interior = [&](const std::vector<double>& img) {
        std::vector<double> out;
        for (std::size_t y = 4; y + 4 < h; ++y) {
            for (std::size_t x = 4; x + 4 < w; ++x) {
                for (std::size_t c = 0; c < ch; ++c) {
                    out.push_back(img[(y * w + x) * ch + c]);
                }
            }
        }
        return out;
    };

    const double psnr_ref = compute_psnr(interior(gt), interior(frames[0]), 1.0);
    const double psnr_merged = compute_psnr(interior(gt), interior(merged), 1.0);
    require(psnr_merged > psnr_ref + 4.0,
            "HDR+ burst improves PSNR significantly (ref=" + std::to_string(psnr_ref) +
            ", merged=" + std::to_string(psnr_merged) + ")");
}

void test_alpha_matting_closed_form() {
    const std::size_t h = 40;
    const std::size_t w = 40;
    std::vector<double> img(h * w * 3);
    std::vector<double> trimap(h * w);
    std::vector<double> alpha_gt(h * w);

    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            double a = 0.0;
            double tri = 0.0;
            if (x < 12) {
                a = 0.0;
                tri = 0.0;
            } else if (x >= 28) {
                a = 1.0;
                tri = 1.0;
            } else {
                a = static_cast<double>(x - 11) / 17.0;
                tri = 0.5;
            }
            alpha_gt[y * w + x] = a;
            trimap[y * w + x] = tri;

            // Distinct FG (warm orange) and BG (cool blue) colors with slight spatial variation
            const double fg[3]{0.95, 0.35 + 0.05 * std::sin(0.2 * y), 0.15};
            const double bg[3]{0.10, 0.25, 0.85 + 0.05 * std::cos(0.2 * y)};
            for (std::size_t c = 0; c < 3; ++c) {
                img[(y * w + x) * 3 + c] = a * fg[c] + (1.0 - a) * bg[c];
            }
        }
    }

    std::vector<double> alpha_est(h * w, 0.0);
    require(alpha_matting_closed_form_into(img.data(), trimap.data(), alpha_est.data(), h, w, 3, 1e-7, 1),
            "alpha_matting_closed_form_into ok");

    double mae = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        require(alpha_est[i] >= 0.0 && alpha_est[i] <= 1.0, "alpha in [0, 1]");
        mae += std::abs(alpha_est[i] - alpha_gt[i]);
    }
    mae /= static_cast<double>(h * w);
    require(mae < 0.02, "closed-form matting MAE < 0.02 (got " + std::to_string(mae) + ")");
}

void test_transfer_color_ot() {
    const std::size_t sh = 24, sw = 24;
    const std::size_t th = 20, tw = 20;
    std::vector<double> src(sh * sw * 3), tgt(th * tw * 3);
    std::mt19937_64 rng(7);
    std::normal_distribution<double> n0(0.0, 1.0);

    for (std::size_t i = 0; i < sh * sw; ++i) {
        src[i * 3 + 0] = 0.2 + 0.05 * n0(rng);
        src[i * 3 + 1] = 0.3 + 0.08 * n0(rng);
        src[i * 3 + 2] = 0.8 + 0.04 * n0(rng);
    }
    for (std::size_t i = 0; i < th * tw; ++i) {
        tgt[i * 3 + 0] = 0.75 + 0.10 * n0(rng);
        tgt[i * 3 + 1] = 0.50 + 0.04 * n0(rng);
        tgt[i * 3 + 2] = 0.20 + 0.09 * n0(rng);
    }

    std::vector<double> out(sh * sw * 3, 0.0);
    require(transfer_color_ot_into(src.data(), sh, sw, tgt.data(), th, tw, out.data(), 32, 12, 42),
            "transfer_color_ot_into ok");

    std::array<double, 3> m_out{0.0, 0.0, 0.0}, m_tgt{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < sh * sw; ++i) {
        for (int c = 0; c < 3; ++c) m_out[c] += out[i * 3 + c];
    }
    for (std::size_t i = 0; i < th * tw; ++i) {
        for (int c = 0; c < 3; ++c) m_tgt[c] += tgt[i * 3 + c];
    }
    for (int c = 0; c < 3; ++c) {
        m_out[c] /= static_cast<double>(sh * sw);
        m_tgt[c] /= static_cast<double>(th * tw);
        require(std::abs(m_out[c] - m_tgt[c]) < 0.01, "OT transferred mean matches target mean");
    }

    // Identity test
    std::vector<double> out_id(sh * sw * 3, 0.0);
    require(transfer_color_ot_into(src.data(), sh, sw, src.data(), sh, sw, out_id.data(), 16, 5, 0),
            "transfer_color_ot identity ok");
    double max_err = 0.0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        max_err = std::max(max_err, std::abs(out_id[i] - src[i]));
    }
    require(max_err < 1e-12, "OT self-transfer is exact identity");
}

void test_vignetting_and_ca() {
    const std::size_t h = 48;
    const std::size_t w = 64;
    std::vector<double> flat(h * w * 3, 0.8);
    std::vector<double> vig(h * w * 3, 0.0);
    std::vector<double> rec(h * w * 3, 0.0);

    require(correct_vignetting_into(flat.data(), vig.data(), h, w, 3, -0.3, 0.05, 0.0, std::nullopt, true),
            "vignetting inv=true ok");
    // Corner should be darkened by 1 - 0.3 + 0.05 = 0.75
    require(std::abs(vig[0] - 0.8 * 0.75) < 1e-12, "vignetting corner attenuation exact");
    require(correct_vignetting_into(vig.data(), rec.data(), h, w, 3, -0.3, 0.05, 0.0, std::nullopt, false),
            "vignetting inv=false ok");
    for (std::size_t i = 0; i < flat.size(); ++i) {
        require(std::abs(rec[i] - flat[i]) < 1e-12, "vignetting inverse restores exact flat field");
    }

    // Chromatic aberration test: synthesize lateral CA by radially displacing R and B relative to G
    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);
    const double red_scale = 1.02;
    const double blue_scale = 0.98;
    std::vector<double> ca_img(h * w * 3);
    std::vector<double> gt_img(h * w * 3);
    auto pattern_fn = [](double y, double x) {
        const double d = std::hypot(x - 31.5, y - 23.5);
        return 0.5 + 0.4 * std::exp(-0.02 * (d - 14.0) * (d - 14.0));
    };
    for (std::size_t y = 0; y < h; ++y) {
        const double dy = static_cast<double>(y) - cy;
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double g_val = pattern_fn(static_cast<double>(y), static_cast<double>(x));
            gt_img[(y * w + x) * 3 + 0] = g_val;
            gt_img[(y * w + x) * 3 + 1] = g_val;
            gt_img[(y * w + x) * 3 + 2] = g_val;

            // Lens magnifies R by red_scale => feature at (x, y) in R came from (cx + dx/red_scale, cy + dy/red_scale)
            ca_img[(y * w + x) * 3 + 0] = pattern_fn(cy + dy / red_scale, cx + dx / red_scale);
            ca_img[(y * w + x) * 3 + 1] = g_val;
            ca_img[(y * w + x) * 3 + 2] = pattern_fn(cy + dy / blue_scale, cx + dx / blue_scale);
        }
    }

    std::vector<double> ca_corr(h * w * 3, 0.0);
    require(correct_chromatic_aberration_into(ca_img.data(), ca_corr.data(), h, w, 3, red_scale, blue_scale, std::nullopt),
            "correct_chromatic_aberration_into ok");

    double err_before = 0.0, err_after = 0.0;
    std::size_t cnt = 0;
    for (std::size_t y = 4; y + 4 < h; ++y) {
        for (std::size_t x = 4; x + 4 < w; ++x) {
            const std::size_t idx = (y * w + x) * 3;
            require(ca_corr[idx + 1] == ca_img[idx + 1], "G channel preserved exactly");
            err_before += std::abs(ca_img[idx + 0] - ca_img[idx + 1]) + std::abs(ca_img[idx + 2] - ca_img[idx + 1]);
            err_after += std::abs(ca_corr[idx + 0] - ca_corr[idx + 1]) + std::abs(ca_corr[idx + 2] - ca_corr[idx + 1]);
            cnt += 2;
        }
    }
    require(err_after / static_cast<double>(cnt) < 0.002, "CA corrected R/B aligned cleanly to G");
    require(err_after < 0.1 * err_before, "CA correction dramatically reduces R/B-to-G channel error");
}

} // namespace

int main() {
    try {
        test_rcd_demosaic();
        test_focus_stack();
        test_merge_burst_hdr_plus();
        test_alpha_matting_closed_form();
        test_transfer_color_ot();
        test_vignetting_and_ca();
        std::cout << "test_comp_photo_native passed (" << g_checks << " checks)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
