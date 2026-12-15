#include "slimcv/agast.hpp"
#include "slimcv/akaze.hpp"
#include "slimcv/corner_fast.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace slimcv;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

constexpr int kRingDy[16] = {
    0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
constexpr int kRingDx[16] = {
    3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

std::vector<double> reference_corner_fast_u8(
    const std::uint8_t* img, std::size_t rows, std::size_t cols, int n, double threshold) {
    std::vector<double> out(rows * cols, 0.0);
    if (rows < 7 || cols < 7) return out;
    const int h = static_cast<int>(rows);
    const int w = static_cast<int>(cols);
    int offsets[16];
    for (int k = 0; k < 16; ++k) {
        offsets[k] = kRingDy[k] * w + kRingDx[k];
    }
    constexpr double recip = 1.0 / 255.0;
    for (int r = 3; r < h - 3; ++r) {
        for (int c = 3; c < w - 3; ++c) {
            const std::uint8_t* center = img + r * w + c;
            const double cp = static_cast<double>(*center) * recip;
            const double hi = cp + threshold;
            const double lo = cp - threshold;
            double ring[16];
            for (int k = 0; k < 16; ++k) {
                ring[k] = static_cast<double>(center[offsets[k]]) * recip;
            }
            int br = 0, dr = 0;
            bool acc = false;
            for (int k = 0; k < 32; ++k) {
                const double v = ring[k & 15];
                br = (v > hi) ? (br + 1) : 0;
                dr = (v < lo) ? (dr + 1) : 0;
                if (br >= n || dr >= n) {
                    acc = true;
                    break;
                }
            }
            if (acc) {
                double sc = 0.0;
                for (int k = 0; k < 16; ++k) {
                    sc += std::abs(ring[k] - cp);
                }
                out[static_cast<std::size_t>(r) * w + c] = sc;
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> make_textured_image(std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> img(rows * cols, 20);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double y = static_cast<double>(r);
            const double x = static_cast<double>(c);
            double val = 25.0;
            // Checkerboard blocks
            if (r >= 24 && r < 104 && c >= 24 && c < 104) {
                if (((r / 16) + (c / 16)) % 2 == 0) val += 170.0;
            }
            // Circles / Gaussian blobs at distinct positions
            const double blobs[5][4] = {
                {40.0, 150.0, 6.0, 190.0},
                {85.0, 165.0, 9.0, 160.0},
                {140.0, 60.0, 7.0, 200.0},
                {150.0, 140.0, 5.0, 180.0},
                {115.0, 110.0, 11.0, 150.0},
            };
            for (const auto& b : blobs) {
                const double d2 = (y - b[0]) * (y - b[0]) + (x - b[1]) * (x - b[1]);
                val += b[3] * std::exp(-0.5 * d2 / (b[2] * b[2]));
            }
            // High-frequency corner pattern
            if (r >= 130 && r < 175 && c >= 90 && c < 125) {
                val = ((r % 12 < 6) ^ (c % 12 < 6)) ? 225.0 : 35.0;
            }
            img[r * cols + c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0l, 255l));
        }
    }
    return img;
}

std::vector<std::uint8_t> rotate_image(
    const std::vector<std::uint8_t>& src, std::size_t rows, std::size_t cols, double angle_rad) {
    std::vector<std::uint8_t> dst(rows * cols, 20);
    const double cy = 0.5 * static_cast<double>(rows - 1);
    const double cx = 0.5 * static_cast<double>(cols - 1);
    const double co = std::cos(angle_rad);
    const double si = std::sin(angle_rad);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double dy = static_cast<double>(r) - cy;
            const double dx = static_cast<double>(c) - cx;
            // Inverse map from rotated dst -> src
            const double sy = cy + (-dx * si + dy * co);
            const double sx = cx + (dx * co + dy * si);
            if (sy < 0.0 || sy >= static_cast<double>(rows - 1) ||
                sx < 0.0 || sx >= static_cast<double>(cols - 1)) {
                continue;
            }
            const int y0 = static_cast<int>(std::floor(sy));
            const int x0 = static_cast<int>(std::floor(sx));
            const double fy = sy - y0;
            const double fx = sx - x0;
            const double v00 = src[static_cast<std::size_t>(y0) * cols + x0];
            const double v01 = src[static_cast<std::size_t>(y0) * cols + x0 + 1];
            const double v10 = src[static_cast<std::size_t>(y0 + 1) * cols + x0];
            const double v11 = src[static_cast<std::size_t>(y0 + 1) * cols + x0 + 1];
            const double v = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy)
                           + (v10 * (1.0 - fx) + v11 * fx) * fy;
            dst[r * cols + c] = static_cast<std::uint8_t>(std::clamp(std::lround(v), 0l, 255l));
        }
    }
    return dst;
}

std::vector<std::uint8_t> blur_image_3x3(
    const std::vector<std::uint8_t>& src, std::size_t rows, std::size_t cols) {
    std::vector<std::uint8_t> dst = src;
    for (std::size_t r = 1; r + 1 < rows; ++r) {
        for (std::size_t c = 1; c + 1 < cols; ++c) {
            const double acc =
                src[(r - 1) * cols + c - 1] + 2.0 * src[(r - 1) * cols + c] + src[(r - 1) * cols + c + 1] +
                2.0 * src[r * cols + c - 1] + 4.0 * src[r * cols + c] + 2.0 * src[r * cols + c + 1] +
                src[(r + 1) * cols + c - 1] + 2.0 * src[(r + 1) * cols + c] + src[(r + 1) * cols + c + 1];
            dst[r * cols + c] = static_cast<std::uint8_t>(std::lround(acc / 16.0));
        }
    }
    return dst;
}

void test_corner_fast_parity() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    const std::size_t rows = 67;
    const std::size_t cols = 79;
    std::vector<std::uint8_t> img(rows * cols);
    for (auto& p : img) p = static_cast<std::uint8_t>(dist(rng));

    // Include sharp synthetic square corners too
    for (std::size_t r = 12; r < 28; ++r) {
        for (std::size_t c = 15; c < 35; ++c) {
            img[r * cols + c] = 240;
        }
    }

    const double thresholds[] = {0.0, 1.0 / 255.0, 10.0 / 255.0, 0.15, 0.5, 1.0, 2.0};
    const int ns[] = {7, 9, 12, 14};
    std::vector<double> actual(rows * cols);
    for (int n : ns) {
        for (double t : thresholds) {
            CHECK(corner_fast_u8_into(img.data(), rows, cols, n, t, actual.data()));
            auto expected = reference_corner_fast_u8(img.data(), rows, cols, n, t);
            CHECK(actual == expected);
        }
    }

    // Float32 and Float64 sanity
    std::vector<float> f32(rows * cols);
    std::vector<double> f64(rows * cols);
    for (std::size_t i = 0; i < img.size(); ++i) {
        f64[i] = static_cast<double>(img[i]) / 255.0;
        f32[i] = static_cast<float>(f64[i]);
    }
    std::vector<float> out_f32(rows * cols);
    std::vector<double> out_f64(rows * cols);
    CHECK(corner_fast_f32_into(f32.data(), rows, cols, 9, 0.15f, out_f32.data()));
    CHECK(corner_fast_f64_into(f64.data(), rows, cols, 9, 0.15, out_f64.data()));
    bool any_nz = false;
    for (double v : out_f64) {
        if (v > 0.0) any_nz = true;
    }
    CHECK(any_nz);
    std::cout << "test_corner_fast_parity PASSED (has_avx2=" << has_avx2() << ")\n";
}

#ifdef SLIMCV_AVX2
void test_simd_bitmask_vs_scalar() {
    if (!has_avx2()) {
        std::cout << "test_simd_bitmask_vs_scalar SKIPPED (runtime AVX2 disabled)\n";
        return;
    }
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist(0, 255);
    const std::size_t rows = 41;
    const std::size_t cols = 53;
    std::vector<std::uint8_t> img(rows * cols);
    for (auto& p : img) p = static_cast<std::uint8_t>(dist(rng));

    const std::uint8_t thresholds[] = {0, 1, 10, 50, 128, 254, 255};
    const int ns[] = {9, 12, 10, 8};
    for (int n : ns) {
        for (std::uint8_t t : thresholds) {
            for (std::size_t r = 3; r < rows - 3; ++r) {
                for (std::size_t c = 3; c + 16 <= cols - 3; c += 16) {
                    const std::uint16_t simd_m =
                        simd::fast_u8_bitmask_16_avx2(img.data() + r * cols + c, cols, t, n);
                    if (n == 9) {
                        const std::uint16_t simd_m9 =
                            simd::fast9_u8_bitmask_16_avx2(img.data() + r * cols + c, cols, t);
                        CHECK(simd_m == simd_m9);
                    }
                    std::uint16_t scalar_m = 0;
                    for (int lane = 0; lane < 16; ++lane) {
                        const std::uint8_t* ctr = img.data() + r * cols + c + lane;
                        const int cp = *ctr;
                        int br = 0, dr = 0;
                        bool ok = false;
                        for (int k = 0; k < 32; ++k) {
                            const int rk = k & 15;
                            const int v = *(ctr + kRingDy[rk] * static_cast<std::ptrdiff_t>(cols) + kRingDx[rk]);
                            br = (v > cp + t) ? (br + 1) : 0;
                            dr = (v < cp - t) ? (dr + 1) : 0;
                            if (br >= n || dr >= n) {
                                ok = true;
                                break;
                            }
                        }
                        if (ok) scalar_m |= static_cast<std::uint16_t>(1u << lane);
                    }
                    CHECK(simd_m == scalar_m);
                }
            }
        }
    }
    std::cout << "test_simd_bitmask_vs_scalar PASSED\n";
}
#endif

void test_fast_and_agast_detect() {
    // White square on black background: exact 4 corners at (15,15), (15,44), (44,15), (44,44).
    const std::size_t rows = 64, cols = 64;
    std::vector<std::uint8_t> sq(rows * cols, 0);
    for (std::size_t r = 15; r < 45; ++r) {
        for (std::size_t c = 15; c < 45; ++c) {
            sq[r * cols + c] = 200;
        }
    }

    auto fast9_nms = fast_detect(sq.data(), rows, cols, PixelType::uint8, 20.0, true, 9);
    auto fast9_raw = fast_detect(sq.data(), rows, cols, PixelType::uint8, 20.0, false, 9);
    CHECK(fast9_nms.count > 0 && fast9_nms.count <= fast9_raw.count);
    CHECK(fast9_nms.count == 4);
    for (double sc : fast9_nms.responses) {
        CHECK(sc >= 20.0);
    }

    auto oast = agast_detect(sq.data(), rows, cols, PixelType::uint8, 20.0, true, AgastType::oast_9_16);
    CHECK(oast.count == fast9_nms.count);
    CHECK(oast.keypoints == fast9_nms.keypoints);
    CHECK(oast.responses == fast9_nms.responses);

    for (AgastType t : {AgastType::agast_5_8, AgastType::agast_7_12d, AgastType::agast_7_12s, AgastType::oast_9_16}) {
        auto res = agast_detect(sq.data(), rows, cols, PixelType::uint8, 20.0, true, t);
        CHECK(res.count >= 4);
        CHECK(res.keypoints.size() == res.count * 2);
        CHECK(res.responses.size() == res.count);
    }

    // Float32 parity check + AVX2 u8 vs scalar f64 bit-exact check on textured image
    std::vector<float> sq_f32(rows * cols);
    for (std::size_t i = 0; i < sq.size(); ++i) sq_f32[i] = static_cast<float>(sq[i]);
    auto fast9_f32 = fast_detect(sq_f32.data(), rows, cols, PixelType::float32, 20.0, true, 9);
    CHECK(fast9_f32.count == 4);

    const std::size_t trows = 192, tcols = 192;
    auto tex = make_textured_image(trows, tcols);
    std::vector<double> tex_f64(tex.size());
    for (std::size_t i = 0; i < tex.size(); ++i) tex_f64[i] = static_cast<double>(tex[i]);
    for (int n : {9, 12}) {
        for (bool nms : {false, true}) {
            auto u8_kps = fast_detect(tex.data(), trows, tcols, PixelType::uint8, 12.0, nms, n);
            auto f64_kps = fast_detect(tex_f64.data(), trows, tcols, PixelType::float64, 12.0, nms, n);
            CHECK(u8_kps.count > 0);
            CHECK(u8_kps.count == f64_kps.count);
            CHECK(u8_kps.keypoints == f64_kps.keypoints);
        }
    }
    std::cout << "test_fast_and_agast_detect PASSED\n";
}

unsigned hamming_distance(const std::uint8_t* a, const std::uint8_t* b, std::size_t nbytes) noexcept {
    unsigned d = 0;
    for (std::size_t i = 0; i < nbytes; ++i) {
        d += static_cast<unsigned>(std::popcount(static_cast<unsigned>(a[i] ^ b[i])));
    }
    return d;
}

void test_akaze_features_and_repeatability() {
    const std::size_t rows = 192, cols = 192;
    std::vector<std::uint8_t> constant_img(rows * cols, 100);
    auto empty_res = akaze_detect_and_compute(constant_img.data(), rows, cols, PixelType::uint8);
    CHECK(empty_res.count == 0);
    CHECK(empty_res.descriptor_bytes == 61);

    auto img1 = make_textured_image(rows, cols);
    AkazeOptions opts;
    opts.threshold = 0.001;
    opts.n_octaves = 4;
    opts.n_sublevels = 4;

    for (AkazeDiffusivity diff : {AkazeDiffusivity::pm_g1, AkazeDiffusivity::pm_g2,
                                  AkazeDiffusivity::weickert, AkazeDiffusivity::charbonnier}) {
        opts.diffusivity = diff;
        auto res = akaze_detect_and_compute(img1.data(), rows, cols, PixelType::uint8, opts);
        CHECK(res.count >= 5);
        CHECK(res.descriptor_bytes == 61);
        CHECK(res.keypoints.size() == res.count * 2);
        CHECK(res.scales.size() == res.count);
        CHECK(res.angles.size() == res.count);
        CHECK(res.responses.size() == res.count);
        CHECK(res.descriptors.size() == res.count * 61);
    }

    // Custom descriptor size and channels
    opts.diffusivity = AkazeDiffusivity::pm_g2;
    opts.descriptor_size = 256;
    opts.descriptor_channels = 3;
    auto res256 = akaze_detect_and_compute(img1.data(), rows, cols, PixelType::uint8, opts);
    CHECK(res256.descriptor_bytes == 32);

    // Rotation repeatability & Hamming match test
    opts.descriptor_size = 0;
    const double angle = 0.35;  // ~20 degrees
    auto img_rot = rotate_image(img1, rows, cols, angle);
    auto r1 = akaze_detect_and_compute(img1.data(), rows, cols, PixelType::uint8, opts);
    auto r2 = akaze_detect_and_compute(img_rot.data(), rows, cols, PixelType::uint8, opts);
    CHECK(r1.count >= 5 && r2.count >= 5);

    const double cy = 0.5 * static_cast<double>(rows - 1);
    const double cx = 0.5 * static_cast<double>(cols - 1);
    const double co = std::cos(angle);
    const double si = std::sin(angle);
    std::size_t good_matches = 0;
    for (std::size_t i = 0; i < r1.count; ++i) {
        unsigned best_d = 999999;
        std::size_t best_j = 0;
        for (std::size_t j = 0; j < r2.count; ++j) {
            const unsigned d = hamming_distance(
                r1.descriptors.data() + i * r1.descriptor_bytes,
                r2.descriptors.data() + j * r2.descriptor_bytes,
                r1.descriptor_bytes);
            if (d < best_d) {
                best_d = d;
                best_j = j;
            }
        }
        const double y1 = r1.keypoints[2 * i] - cy;
        const double x1 = r1.keypoints[2 * i + 1] - cx;
        const double pred_y = cy + (x1 * si + y1 * co);
        const double pred_x = cx + (x1 * co - y1 * si);
        const double err = std::hypot(pred_y - r2.keypoints[2 * best_j],
                                      pred_x - r2.keypoints[2 * best_j + 1]);
        if (err <= 4.0) {
            ++good_matches;
        }
    }
    CHECK(good_matches >= 3);

    // Blur repeatability test
    auto img_blur = blur_image_3x3(img1, rows, cols);
    auto rb = akaze_detect_and_compute(img_blur.data(), rows, cols, PixelType::uint8, opts);
    CHECK(rb.count >= 5);
    std::size_t blur_matches = 0;
    for (std::size_t i = 0; i < r1.count; ++i) {
        unsigned best_d = 999999;
        std::size_t best_j = 0;
        for (std::size_t j = 0; j < rb.count; ++j) {
            const unsigned d = hamming_distance(
                r1.descriptors.data() + i * r1.descriptor_bytes,
                rb.descriptors.data() + j * rb.descriptor_bytes,
                r1.descriptor_bytes);
            if (d < best_d) {
                best_d = d;
                best_j = j;
            }
        }
        const double err = std::hypot(r1.keypoints[2 * i] - rb.keypoints[2 * best_j],
                                      r1.keypoints[2 * i + 1] - rb.keypoints[2 * best_j + 1]);
        if (err <= 3.0) {
            ++blur_matches;
        }
    }
    CHECK(blur_matches >= 4);
    std::cout << "test_akaze_features_and_repeatability PASSED (rot_matches="
              << good_matches << ", blur_matches=" << blur_matches << ")\n";
}

}  // namespace

int main() {
    try {
        test_corner_fast_parity();
#ifdef SLIMCV_AVX2
        test_simd_bitmask_vs_scalar();
#endif
        test_fast_and_agast_detect();
        test_akaze_features_and_repeatability();
        std::cout << "ALL test_features_modern_native tests PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST FAILED: " << e.what() << "\n";
        return 1;
    }
}
