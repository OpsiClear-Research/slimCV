#include "slimcv/fast_filters.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <chrono>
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
        throw std::runtime_error("test_fast_filters_native check " + std::to_string(g_checks) + " failed: " + msg);
    }
}

std::size_t reflect_idx(std::ptrdiff_t idx, std::size_t n) {
    if (n <= 1) return 0;
    const auto sn = static_cast<std::ptrdiff_t>(n);
    while (idx < 0 || idx >= sn) {
        idx = (idx < 0) ? (-idx - 1) : (2 * sn - idx - 1);
    }
    return static_cast<std::size_t>(idx);
}

std::vector<double> exact_gaussian_1d(const std::vector<double>& x, double sigma, int order) {
    const std::size_t n = x.size();
    const int r = static_cast<int>(std::ceil(6.0 * sigma));
    const int len = 2 * r + 1;
    std::vector<double> w(static_cast<std::size_t>(len));
    double sum = 0.0;
    const double v = sigma * sigma;
    for (int k = 0; k < len; ++k) {
        const double pos = static_cast<double>(k - r);
        w[static_cast<std::size_t>(k)] = std::exp(-0.5 * pos * pos / v);
        sum += w[static_cast<std::size_t>(k)];
    }
    for (double& wk : w) wk /= sum;
    if (order == 1) {
        for (int k = 0; k < len; ++k) {
            const double pos = static_cast<double>(k - r);
            w[static_cast<std::size_t>(k)] *= pos / v;
        }
    } else if (order == 2) {
        for (int k = 0; k < len; ++k) {
            const double pos = static_cast<double>(k - r);
            w[static_cast<std::size_t>(k)] *= (pos * pos - v) / (v * v);
        }
    }
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = 0; k < len; ++k) {
            acc += w[static_cast<std::size_t>(k)] * x[reflect_idx(static_cast<std::ptrdiff_t>(i) + k - r, n)];
        }
        out[i] = acc;
    }
    return out;
}

std::vector<double> exact_bilateral_2d(
    const std::vector<double>& src,
    const std::vector<double>& guide,
    std::size_t h,
    std::size_t w,
    std::size_t src_ch,
    std::size_t guide_ch,
    double sigma_spatial,
    double sigma_range) {
    std::vector<double> out(h * w * src_ch, 0.0);
    const int rad = static_cast<int>(std::ceil(3.5 * sigma_spatial));
    const double inv_2s2 = 0.5 / (sigma_spatial * sigma_spatial);
    const double inv_2r2 = 0.5 / (sigma_range * sigma_range);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t p = y * w + x;
            std::vector<double> acc(src_ch, 0.0);
            double wsum = 0.0;
            const int y0 = std::max(0, static_cast<int>(y) - rad);
            const int y1 = std::min(static_cast<int>(h) - 1, static_cast<int>(y) + rad);
            const int x0 = std::max(0, static_cast<int>(x) - rad);
            const int x1 = std::min(static_cast<int>(w) - 1, static_cast<int>(x) + rad);
            for (int yy = y0; yy <= y1; ++yy) {
                for (int xx = x0; xx <= x1; ++xx) {
                    const std::size_t q = static_cast<std::size_t>(yy) * w + static_cast<std::size_t>(xx);
                    const double dy = static_cast<double>(yy) - static_cast<double>(y);
                    const double dx = static_cast<double>(xx) - static_cast<double>(x);
                    double dr2 = 0.0;
                    for (std::size_t c = 0; c < guide_ch; ++c) {
                        const double d = guide[q * guide_ch + c] - guide[p * guide_ch + c];
                        dr2 += d * d;
                    }
                    const double wt = std::exp(-(dy * dy + dx * dx) * inv_2s2 - dr2 * inv_2r2);
                    wsum += wt;
                    for (std::size_t c = 0; c < src_ch; ++c) {
                        acc[c] += wt * src[q * src_ch + c];
                    }
                }
            }
            for (std::size_t c = 0; c < src_ch; ++c) {
                out[p * src_ch + c] = acc[c] / wsum;
            }
        }
    }
    return out;
}

void test_gaussian_iir() {
    // 1. YVV accuracy vs exact Gaussian across sigma = 5, 15, 50.
    const std::size_t n = 512;
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n);
        x[i] = std::sin(8.0 * t) + 0.4 * std::cos(19.0 * t);
    }

    for (double sigma : {5.0, 15.0, 50.0}) {
        const auto ref = exact_gaussian_1d(x, sigma, 0);
        std::vector<double> out(n, 0.0);
        const std::size_t shape[1] = {n};
        const double sigmas[1] = {sigma};
        require(gaussian_iir_into(x.data(), out.data(), PixelType::float64, PixelType::float64,
                                  shape, sigmas, 0, IirMethod::young_van_vliet),
                "YVV 1D call succeeded");
        double max_err = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_err = std::max(max_err, std::abs(out[i] - ref[i]));
        }
        require(max_err < 0.015, "YVV 1D matches exact Gaussian for sigma=" + std::to_string(sigma));
    }

    // 2. Deriche order 0, 1, 2 accuracy on smooth interior signal.
    for (int order : {0, 1, 2}) {
        const double sigma = 10.0;
        const auto ref = exact_gaussian_1d(x, sigma, order);
        std::vector<double> out(n, 0.0);
        const std::size_t shape[1] = {n};
        const double sigmas[1] = {sigma};
        require(gaussian_iir_into(x.data(), out.data(), PixelType::float64, PixelType::float64,
                                  shape, sigmas, order, IirMethod::deriche),
                "Deriche 1D call succeeded");
        double max_err = 0.0;
        double max_ref = 0.0;
        for (std::size_t i = 60; i < n - 60; ++i) {
            max_err = std::max(max_err, std::abs(out[i] - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        require(max_err < 0.06 * std::max(1e-6, max_ref), "Deriche interior matches exact derivative order=" + std::to_string(order));
    }

    // 3. Constant preservation & zero derivatives on constant signal.
    std::vector<double> c_in(128, 3.25), c_out(128, -1.0);
    const std::size_t c_shape[1] = {128};
    const double c_sig[1] = {12.0};
    for (IirMethod m : {IirMethod::young_van_vliet, IirMethod::deriche}) {
        require(gaussian_iir_into(c_in.data(), c_out.data(), PixelType::float64, PixelType::float64, c_shape, c_sig, 0, m), "const order 0");
        for (double v : c_out) require(std::abs(v - 3.25) < 1e-10, "const order 0 preserved");
        for (int ord : {1, 2}) {
            require(gaussian_iir_into(c_in.data(), c_out.data(), PixelType::float64, PixelType::float64, c_shape, c_sig, ord, m), "const deriv");
            for (double v : c_out) require(std::abs(v) < 1e-9, "const deriv is zero");
        }
    }

    // 4. 3D shape with sigma == 0 on channel axis & uint8/float32 types.
    const std::size_t h = 48, w = 64, ch = 3;
    std::vector<std::uint8_t> u8_in(h * w * ch);
    std::vector<std::uint8_t> u8_out(h * w * ch);
    for (std::size_t i = 0; i < h * w; ++i) {
        u8_in[i * 3 + 0] = 200;
        u8_in[i * 3 + 1] = 100;
        u8_in[i * 3 + 2] = 20;
    }
    const std::size_t sh3[3] = {h, w, ch};
    const double sig3[3] = {5.0, 5.0, 0.0};
    require(gaussian_iir_into(u8_in.data(), u8_out.data(), PixelType::uint8, PixelType::uint8, sh3, sig3), "uint8 3D");
    for (std::size_t i = 0; i < h * w; ++i) {
        require(u8_out[i * 3 + 0] == 200 && u8_out[i * 3 + 1] == 100 && u8_out[i * 3 + 2] == 20, "sigma=0 skips channel axis");
    }

    std::vector<float> f32_in(h * w, 1.5f), f32_out(h * w, 0.0f);
    const std::size_t sh2[2] = {h, w};
    const double sig2[2] = {6.0, 6.0};
    require(gaussian_iir_into(f32_in.data(), f32_out.data(), PixelType::float32, PixelType::float32, sh2, sig2), "float32 2D");
    for (float v : f32_out) require(std::abs(v - 1.5f) < 1e-5f, "float32 constant");

    // 5. Runtime O(1) invariance: sigma=5 vs sigma=100 on 512x512.
    const std::size_t bh = 512, bw = 512;
    std::vector<float> big_in(bh * bw), big_out(bh * bw);
    for (std::size_t i = 0; i < big_in.size(); ++i) big_in[i] = static_cast<float>((i * 37) % 251) / 251.0f;
    const std::size_t big_sh[2] = {bh, bw};
    const double s_small[2] = {5.0, 5.0};
    const double s_large[2] = {100.0, 100.0};

    // Warmup
    gaussian_iir_into(big_in.data(), big_out.data(), PixelType::float32, PixelType::float32, big_sh, s_small);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; ++r)
        gaussian_iir_into(big_in.data(), big_out.data(), PixelType::float32, PixelType::float32, big_sh, s_small);
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; ++r)
        gaussian_iir_into(big_in.data(), big_out.data(), PixelType::float32, PixelType::float32, big_sh, s_large);
    auto t2 = std::chrono::steady_clock::now();
    const double dt_small = std::chrono::duration<double>(t1 - t0).count();
    const double dt_large = std::chrono::duration<double>(t2 - t1).count();
    require(dt_large < std::max(dt_small * 3.0, dt_small + 0.05), "gaussian_iir runtime is O(1) in sigma");

    // 6. Invalid argument refusal.
    const double bad_sig[2] = {-1.0, 2.0};
    require(!gaussian_iir_into(f32_in.data(), f32_out.data(), PixelType::float32, PixelType::float32, sh2, bad_sig), "reject negative sigma");
    require(!gaussian_iir_into(f32_in.data(), f32_out.data(), PixelType::float32, PixelType::float32, sh2, sig2, 3), "reject order=3");
}

void test_guided_filter() {
    const std::size_t h = 64, w = 64;
    // Step edge with additive deterministic noise.
    std::vector<double> guide1(h * w), src1(h * w), dst1(h * w), dst_fast(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double step = (x < w / 2) ? 0.1 : 0.9;
            const double noise = 0.05 * std::sin(static_cast<double>(y * 13 + x * 29));
            guide1[y * w + x] = step;
            src1[y * w + x] = step + noise;
        }
    }
    require(guided_filter_into(guide1.data(), src1.data(), dst1.data(), h, w, 1, 1, 4, 1e-4, 1), "guided 1ch");
    require(guided_filter_into(guide1.data(), src1.data(), dst_fast.data(), h, w, 1, 1, 8, 1e-4, 4), "guided 1ch fast sub=4");

    // Edge preservation: jump across x=31->32 stays >= 0.78 while flat regions smooth.
    const double jump = dst1[32 * w + 32] - dst1[32 * w + 31];
    require(jump > 0.78, "guided 1ch preserves sharp step edge");
    double flat_err = 0.0;
    for (std::size_t x = 5; x < 25; ++x) flat_err += std::abs(dst1[32 * w + x] - 0.1);
    flat_err /= 20.0;
    require(flat_err < 0.015, "guided 1ch denoises flat region");
    require(dst_fast[32 * w + 32] - dst_fast[32 * w + 31] > 0.60, "guided fast sub=4 preserves edge");

    // 3-channel RGB guidance + float32 overload.
    std::vector<float> guide3(h * w * 3), src3(h * w * 3), dst3(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const float step = (x < w / 2) ? 0.2f : 0.8f;
            const float n = 0.04f * std::cos(static_cast<float>(y * 7 + x * 17));
            for (int c = 0; c < 3; ++c) {
                guide3[(y * w + x) * 3 + c] = step + 0.05f * static_cast<float>(c);
                src3[(y * w + x) * 3 + c] = step + 0.05f * static_cast<float>(c) + n;
            }
        }
    }
    require(guided_filter_into(guide3.data(), src3.data(), dst3.data(), h, w, 3, 3, 4, 1e-4, 1), "guided 3ch float32");
    require(dst3[(32 * w + 32) * 3] - dst3[(32 * w + 31) * 3] > 0.58f, "guided 3ch preserves edge");
}

void test_bilateral_grid_and_permutohedral() {
    // 1. Grayscale bilateral_grid vs exact brute-force bilateral on float64 & float32.
    const std::size_t h = 48, w = 48;
    std::vector<double> img(h * w), grid_out(h * w), perm_out(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double step = (x < w / 2) ? 0.0 : 1.0;
            const double noise = 0.08 * std::sin(static_cast<double>(y * 19 + x * 31));
            img[y * w + x] = step + noise;
        }
    }
    const double ss = 4.0, sr = 0.25;
    const auto exact = exact_bilateral_2d(img, img, h, w, 1, 1, ss, sr);
    require(bilateral_grid_into(img.data(), grid_out.data(), h, w, 1, ss, sr), "bilateral_grid f64");
    require(permutohedral_bilateral_2d_into(img.data(), nullptr, perm_out.data(), h, w, 1, 1, ss, sr), "permutohedral 2d f64");

    double mae_grid = 0.0, mae_perm = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        mae_grid += std::abs(grid_out[i] - exact[i]);
        mae_perm += std::abs(perm_out[i] - exact[i]);
    }
    mae_grid /= static_cast<double>(h * w);
    mae_perm /= static_cast<double>(h * w);
    require(mae_grid < 0.02, "bilateral_grid matches exact bilateral");
    require(mae_perm < 0.025, "permutohedral 2d matches exact bilateral");

    // float32 test
    std::vector<float> img_f(h * w);
    for (std::size_t i = 0; i < h * w; ++i) img_f[i] = static_cast<float>(img[i]);
    std::vector<float> grid_f(h * w), perm_f(h * w);
    require(bilateral_grid_into(img_f.data(), grid_f.data(), h, w, 1, ss, sr), "bilateral_grid f32");
    require(permutohedral_bilateral_2d_into(img_f.data(), nullptr, perm_f.data(), h, w, 1, 1, ss, sr), "permutohedral 2d f32");
    for (std::size_t i = 0; i < h * w; ++i) {
        require(std::abs(static_cast<double>(grid_f[i]) - grid_out[i]) < 1e-4, "f32/f64 bilateral_grid consistency");
    }

    // 2. 5D XY+RGB joint bilateral filter via permutohedral_bilateral_2d_into vs exact 5D bilateral.
    std::vector<double> rgb(h * w * 3), guide_rgb(h * w * 3), rgb_out(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t p = y * w + x;
            const double edge = (x < w / 2) ? 0.1 : 0.9;
            const double n = 0.06 * std::sin(static_cast<double>(y * 11 + x * 23));
            guide_rgb[p * 3 + 0] = edge;
            guide_rgb[p * 3 + 1] = 1.0 - edge;
            guide_rgb[p * 3 + 2] = 0.5;
            rgb[p * 3 + 0] = edge + n;
            rgb[p * 3 + 1] = (1.0 - edge) - n;
            rgb[p * 3 + 2] = 0.5 + 0.5 * n;
        }
    }
    const auto exact_rgb = exact_bilateral_2d(rgb, guide_rgb, h, w, 3, 3, 3.0, 0.3);
    require(permutohedral_bilateral_2d_into(rgb.data(), guide_rgb.data(), rgb_out.data(), h, w, 3, 3, 3.0, 0.3),
            "5D XY+RGB joint permutohedral");
    double mae_rgb = 0.0;
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        mae_rgb += std::abs(rgb_out[i] - exact_rgb[i]);
    }
    mae_rgb /= static_cast<double>(rgb.size());
    require(mae_rgb < 0.03, "5D XY+RGB permutohedral matches exact 5D bilateral");

    // 3. Arbitrary 8D permutohedral point cloud vs exact 8D Gaussian filter.
    const std::size_t n_pts = 300;
    const std::size_t fdim = 8;
    const std::size_t vdim = 2;
    std::vector<double> feats(n_pts * fdim), vals(n_pts * vdim), out_8d(n_pts * vdim);
    for (std::size_t p = 0; p < n_pts; ++p) {
        for (std::size_t d = 0; d < fdim; ++d) {
            feats[p * fdim + d] = std::fmod(static_cast<double>(p * (d + 3) * 17), 31.0) / 20.0;
        }
        vals[p * vdim + 0] = std::sin(feats[p * fdim]);
        vals[p * vdim + 1] = std::cos(feats[p * fdim + 1]);
    }
    require(permutohedral_filter_into(feats.data(), fdim, vals.data(), vdim, out_8d.data(), n_pts, 1.5),
            "8D permutohedral");
    double mae_8d = 0.0;
    for (std::size_t i = 0; i < n_pts; ++i) {
        double e0 = 0.0, e1 = 0.0, wsum = 0.0;
        for (std::size_t j = 0; j < n_pts; ++j) {
            double dist2 = 0.0;
            for (std::size_t d = 0; d < fdim; ++d) {
                const double df = feats[i * fdim + d] - feats[j * fdim + d];
                dist2 += df * df;
            }
            const double wt = std::exp(-0.5 * dist2 / (1.5 * 1.5));
            wsum += wt;
            e0 += wt * vals[j * vdim + 0];
            e1 += wt * vals[j * vdim + 1];
        }
        mae_8d += std::abs(out_8d[i * vdim + 0] - e0 / wsum);
        mae_8d += std::abs(out_8d[i * vdim + 1] - e1 / wsum);
    }
    mae_8d /= static_cast<double>(n_pts * vdim);
    require(mae_8d < 0.04, "8D permutohedral approximates exact 8D Gaussian");
}

} // namespace

int main() {
    try {
        set_num_threads(1);
        test_gaussian_iir();
        test_guided_filter();
        test_bilateral_grid_and_permutohedral();

        set_num_threads(4);
        test_gaussian_iir();
        test_guided_filter();
        test_bilateral_grid_and_permutohedral();
        set_num_threads(1);

        std::cout << "test_fast_filters_native: " << g_checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
