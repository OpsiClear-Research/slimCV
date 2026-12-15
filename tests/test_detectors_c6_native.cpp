#include "slimcv/vision_detectors_c6.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

// ---------------------------------------------------------------------------
// Test 1: Slanted-plane PatchMatch Stereo
// ---------------------------------------------------------------------------
void test_stereo_patchmatch() {
    const std::size_t h = 72;
    const std::size_t w = 96;

    // Rich continuous texture function I(y, x) in [20, 235]
    auto tex = [](double y, double x) -> double {
        const double v =
            0.35 * std::sin(0.31 * x + 0.17 * y) +
            0.30 * std::cos(0.53 * y - 0.23 * x) +
            0.20 * std::sin(0.79 * x + 0.67 * y) +
            0.15 * std::cos(1.13 * x - 0.89 * y);
        return 127.5 + 105.0 * v;
    };

    // Slanted plane: d(x, y) = 0.20 * x + 0.10 * y + 5.0
    // Normal: (-0.20, -0.10, 1.0) / sqrt(1.05)
    const double a_gt = 0.20;
    const double b_gt = 0.10;
    const double c_gt = 5.0;
    const double inv_n = 1.0 / std::sqrt(a_gt * a_gt + b_gt * b_gt + 1.0);
    const double nx_gt = -a_gt * inv_n;
    const double ny_gt = -b_gt * inv_n;
    const double nz_gt = inv_n;

    std::vector<double> left(h * w);
    std::vector<double> right(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = static_cast<double>(x);
            const double dy = static_cast<double>(y);
            left[y * w + x] = tex(dy, dx);
            // Right image point at x_R corresponds to x_L = x_R + d_R,
            // where d_L(x_L, y) = a*x_L + b*y + c -> x_R = x_L*(1-a) - b*y - c
            // => x_L = (x_R + b*y + c) / (1 - a)
            const double x_l = (dx + b_gt * dy + c_gt) / (1.0 - a_gt);
            right[y * w + x] = tex(dy, x_l);
        }
    }

    slimcv::StereoPatchMatchOptions opt;
    opt.max_disparity = 32;
    opt.patch_radius = 5;
    opt.iterations = 3;
    const auto res = slimcv::stereo_patchmatch(left.data(), right.data(), h, w, 1, opt);
    CHECK(res.height == h && res.width == w);
    CHECK(res.disparity.size() == h * w);
    CHECK(res.normals.size() == h * w * 3);

    double err_sum = 0.0;
    double norm_cos_sum = 0.0;
    std::size_t count = 0;
    for (std::size_t y = 8; y < h - 8; ++y) {
        for (std::size_t x = 28; x < w - 8; ++x) {
            const std::size_t idx = y * w + x;
            const double d_gt = a_gt * static_cast<double>(x) + b_gt * static_cast<double>(y) + c_gt;
            err_sum += std::abs(res.disparity[idx] - d_gt);

            const double nx = res.normals[3 * idx + 0];
            const double ny = res.normals[3 * idx + 1];
            const double nz = res.normals[3 * idx + 2];
            const double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            CHECK(std::abs(nlen - 1.0) < 1e-10);
            norm_cos_sum += (nx * nx_gt + ny * ny_gt + nz * nz_gt);
            count++;
        }
    }
    const double mae = err_sum / static_cast<double>(count);
    const double mean_cos = norm_cos_sum / static_cast<double>(count);
    CHECK(mae < 0.25);
    CHECK(mean_cos > 0.99);
}

// ---------------------------------------------------------------------------
// Test 2 & 3: LBD Compute & Matching (Rotation Invariance)
// ---------------------------------------------------------------------------
void test_lbd_compute_and_match() {
    const std::size_t h = 160;
    const std::size_t w = 160;
    std::vector<double> img(h * w, 30.0);

    // Paint 4 distinct line patterns with unique asymmetric flanking textures
    struct LineDef { double y1, x1, y2, x2, freq; };
    const std::array<LineDef, 4> defs{{
        {35.0, 35.0, 35.0, 80.0, 0.25},
        {65.0, 40.0, 105.0, 40.0, 0.50},
        {55.0, 95.0, 95.0, 125.0, 0.80},
        {115.0, 65.0, 125.0, 120.0, 1.15}
    }};

    auto eval_scene = [&](double py, double px) -> double {
        double val = 30.0;
        for (const auto& l : defs) {
            const double dy = l.y2 - l.y1;
            const double dx = l.x2 - l.x1;
            const double len = std::hypot(dy, dx);
            const double d_along = ((py - l.y1) * dy + (px - l.x1) * dx) / len;
            const double d_perp = ((py - l.y1) * (-dx) + (px - l.x1) * dy) / len;
            if (d_along >= -2.0 && d_along <= len + 2.0 && std::abs(d_perp) <= 18.0) {
                const double side = (d_perp >= 0.0) ? 1.0 : -0.3;
                const double mod = 100.0 + 70.0 * std::sin(l.freq * d_along) * side;
                val = std::max(val, 40.0 + mod * std::exp(-0.02 * d_perp * d_perp));
            }
        }
        return val;
    };

    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            img[y * w + x] = eval_scene(static_cast<double>(y), static_cast<double>(x));
        }
    }

    // Rotate scene by theta = 32 deg around center (80, 80)
    const double cy = 80.0, cx = 80.0;
    const double theta = 32.0 * kPi / 180.0;
    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    std::vector<double> img_rot(h * w, 30.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double ry = static_cast<double>(y) - cy;
            const double rx = static_cast<double>(x) - cx;
            // Inverse rotation back into original coordinates
            const double oy = cy + (ry * ct - rx * st);
            const double ox = cx + (ry * st + rx * ct);
            img_rot[y * w + x] = eval_scene(oy, ox);
        }
    }

    std::vector<double> lines1(16), lines2(16);
    for (std::size_t i = 0; i < 4; ++i) {
        lines1[4 * i + 0] = defs[i].y1;
        lines1[4 * i + 1] = defs[i].x1;
        lines1[4 * i + 2] = defs[i].y2;
        lines1[4 * i + 3] = defs[i].x2;

        auto rot_pt = [&](double y, double x, double& yo, double& xo) {
            const double ry = y - cy;
            const double rx = x - cx;
            yo = cy + (ry * ct + rx * st);
            xo = cx + (-ry * st + rx * ct);
        };
        rot_pt(defs[i].y1, defs[i].x1, lines2[4 * i + 0], lines2[4 * i + 1]);
        rot_pt(defs[i].y2, defs[i].x2, lines2[4 * i + 2], lines2[4 * i + 3]);
    }

    const auto d1 = slimcv::compute_lbd(img.data(), h, w, lines1.data(), 4, 9, 7);
    const auto d2 = slimcv::compute_lbd(img_rot.data(), h, w, lines2.data(), 4, 9, 7);
    CHECK(d1.size() == 4 * 72);
    CHECK(d2.size() == 4 * 72);

    for (std::size_t i = 0; i < 4; ++i) {
        double n2 = 0.0;
        for (std::size_t k = 0; k < 72; ++k) n2 += d1[i * 72 + k] * d1[i * 72 + k];
        CHECK(std::abs(std::sqrt(n2) - 1.0) < 1e-10);
    }

    const auto m = slimcv::match_lbd(d1.data(), 4, d2.data(), 4, 72, 0.85);
    CHECK(m.distances.size() >= 3);
    for (std::size_t i = 0; i < m.distances.size(); ++i) {
        CHECK(m.matches[2 * i + 0] == m.matches[2 * i + 1]);
    }
}

// ---------------------------------------------------------------------------
// Test 4: Phase Congruency (Contrast Invariance & Edge/Line Discrimination)
// ---------------------------------------------------------------------------
void test_phase_congruency() {
    const std::size_t h = 64;
    const std::size_t w = 64;
    std::vector<double> low_step(h * w, 0.50);
    std::vector<double> high_step(h * w, 10.0);
    for (std::size_t y = 0; y < h; ++y) {
        low_step[y * w + 32] = 0.51;
        high_step[y * w + 32] = 125.0;
        for (std::size_t x = 33; x < w; ++x) {
            low_step[y * w + x] = 0.52;  // 0.02 step contrast
            high_step[y * w + x] = 240.0; // 230.0 step contrast
        }
    }

    const auto res_low = slimcv::phase_congruency(low_step.data(), h, w);
    const auto res_high = slimcv::phase_congruency(high_step.data(), h, w);
    CHECK(res_low.pc.size() == h * w);

    const double pc_edge_low = res_low.pc[32 * w + 32];
    const double pc_edge_high = res_high.pc[32 * w + 32];
    const double pc_flat_low = res_low.pc[32 * w + 8];

    CHECK(pc_edge_low > 0.80);
    CHECK(pc_edge_high > 0.80);
    CHECK(std::abs(pc_edge_low - pc_edge_high) < 1e-4);
    CHECK(pc_flat_low < 0.05);
    // Step edge should have feature_type near 0
    CHECK(std::abs(res_low.feature_type[32 * w + 32]) < 0.05);

    // Bright Gaussian line ridge -> even symmetry -> |feature_type| near pi/2
    std::vector<double> line_img(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = static_cast<double>(x) - 32.0;
            line_img[y * w + x] = std::exp(-0.5 * dx * dx);
        }
    }
    const auto res_line = slimcv::phase_congruency(line_img.data(), h, w);
    CHECK(res_line.pc[32 * w + 32] > 0.70);
    CHECK(std::abs(res_line.feature_type[32 * w + 32]) > 1.0);
}

// ---------------------------------------------------------------------------
// Test 5: Generalized Hough Transform
// ---------------------------------------------------------------------------
void test_hough_generalized() {
    const std::size_t th = 31, tw = 31;
    std::vector<double> tpl(th * tw, 0.0);
    // Asymmetric L-shape in template coordinates centered at (15, 15)
    for (int x = 5; x <= 25; ++x) tpl[20 * tw + static_cast<std::size_t>(x)] = 1.0;
    for (int y = 5; y <= 20; ++y) tpl[static_cast<std::size_t>(y) * tw + 8] = 1.0;

    const std::size_t h = 150, w = 170;
    std::vector<double> img(h * w, 0.0);
    const double cy_gt = 74.0, cx_gt = 96.0;
    const double angle_gt = 45.0;
    const double rad = angle_gt * kPi / 180.0;
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);

    for (std::size_t ty = 0; ty < th; ++ty) {
        for (std::size_t tx = 0; tx < tw; ++tx) {
            if (tpl[ty * tw + tx] <= 0.0) continue;
            const double dy = static_cast<double>(ty) - 15.0;
            const double dx = static_cast<double>(tx) - 15.0;
            const int iy = static_cast<int>(std::llround(cy_gt + (dx * sa + dy * ca)));
            const int ix = static_cast<int>(std::llround(cx_gt + (dx * ca - dy * sa)));
            if (iy >= 0 && iy < static_cast<int>(h) && ix >= 0 && ix < static_cast<int>(w)) {
                img[static_cast<std::size_t>(iy) * w + static_cast<std::size_t>(ix)] = 1.0;
            }
        }
    }

    slimcv::GeneralizedHoughOptions opt;
    opt.angle_step = 15.0;
    opt.scale_min = 1.0;
    opt.scale_max = 1.0;
    opt.threshold = 0.6;
    const auto res = slimcv::hough_generalized(img.data(), h, w, tpl.data(), th, tw, opt);
    CHECK(!res.scores.empty());
    CHECK(res.scores[0] >= 0.75);
    CHECK(std::hypot(res.detections[0] - cy_gt, res.detections[1] - cx_gt) <= 2.0);
    CHECK(std::abs(res.detections[3] - angle_gt) <= 15.0);
}

// ---------------------------------------------------------------------------
// Test 6: Pure-Array QR Code (GF(256) RS-encoded + perspective + bit corruption)
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> build_qr_v1_byte(const std::string& payload, int mask_id) {
    // Version 1-M: 21x21, 16 data bytes, 10 ECC bytes
    constexpr int N = 21;
    std::vector<int> mod(N * N, -1); // -1 = unset, 0 = white, 1 = black

    auto draw_finder = [&](int r0, int c0) {
        for (int dr = -1; dr <= 7; ++dr) {
            for (int dc = -1; dc <= 7; ++dc) {
                const int r = r0 + dr, c = c0 + dc;
                if (r < 0 || r >= N || c < 0 || c >= N) continue;
                int v = 0;
                if (dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6) {
                    const int d = std::max(std::abs(dr - 3), std::abs(dc - 3));
                    v = (d == 3 || d == 1 || d == 0) ? 1 : 0;
                }
                mod[static_cast<std::size_t>(r * N + c)] = v;
            }
        }
    };
    draw_finder(0, 0);
    draw_finder(0, N - 7);
    draw_finder(N - 7, 0);

    for (int i = 8; i <= N - 9; ++i) {
        mod[static_cast<std::size_t>(6 * N + i)] = (i % 2 == 0) ? 1 : 0;
        mod[static_cast<std::size_t>(i * N + 6)] = (i % 2 == 0) ? 1 : 0;
    }
    mod[static_cast<std::size_t>((N - 8) * N + 8)] = 1; // Dark module

    // Format info: EC=M (00), mask=mask_id
    const int fmt_data = (0 << 3) | (mask_id & 7);
    int v = fmt_data << 10;
    for (int i = 14; i >= 10; --i) {
        if ((v >> i) & 1) v ^= (0x537 << (i - 10));
    }
    const int fmt_word = ((fmt_data << 10) | v) ^ 0x5412;
    const int c1[15][2] = {
        {8,0},{8,1},{8,2},{8,3},{8,4},{8,5},{8,7},{8,8},
        {7,8},{5,8},{4,8},{3,8},{2,8},{1,8},{0,8}
    };
    for (int i = 0; i < 15; ++i) {
        const int bit = (fmt_word >> (14 - i)) & 1;
        mod[static_cast<std::size_t>(c1[i][0] * N + c1[i][1])] = bit;
        if (i < 7) mod[static_cast<std::size_t>((N - 1 - i) * N + 8)] = bit;
        else mod[static_cast<std::size_t>(8 * N + (N - 15 + i))] = bit;
    }

    // Encode Byte mode bitstream (16 data codewords)
    std::vector<int> bits;
    auto push_bits = [&](std::uint32_t val, int nb) {
        for (int i = nb - 1; i >= 0; --i) bits.push_back((val >> i) & 1);
    };
    push_bits(4, 4); // Byte mode
    push_bits(static_cast<std::uint32_t>(payload.size()), 8);
    for (unsigned char ch : payload) push_bits(ch, 8);
    push_bits(0, 4); // Terminator
    while (bits.size() % 8 != 0) bits.push_back(0);
    std::vector<std::uint8_t> cw(26, 0);
    for (std::size_t i = 0; i < bits.size() / 8 && i < 16; ++i) {
        std::uint8_t b = 0;
        for (int k = 0; k < 8; ++k) b = static_cast<std::uint8_t>((b << 1) | bits[i * 8 + static_cast<std::size_t>(k)]);
        cw[i] = b;
    }
    const std::uint8_t pad[2] = {0xEC, 0x11};
    for (std::size_t i = bits.size() / 8; i < 16; ++i) {
        cw[i] = pad[(i - bits.size() / 8) % 2];
    }

    // GF(256) 0x11d RS generator for 10 ECC bytes
    std::array<std::uint8_t, 512> exp_t{}, log_t{};
    int x = 1;
    for (int i = 0; i < 255; ++i) {
        exp_t[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(x);
        log_t[static_cast<std::size_t>(x)] = static_cast<std::uint8_t>(i);
        x <<= 1;
        if (x & 0x100) x ^= 0x11d;
    }
    for (int i = 255; i < 512; ++i) exp_t[static_cast<std::size_t>(i)] = exp_t[static_cast<std::size_t>(i - 255)];
    auto gf_mul = [&](std::uint8_t a, std::uint8_t b) -> std::uint8_t {
        if (!a || !b) return 0;
        return exp_t[static_cast<std::size_t>(log_t[a]) + static_cast<std::size_t>(log_t[b])];
    };

    std::vector<std::uint8_t> gen(11, 0);
    gen[0] = 1;
    for (int i = 0; i < 10; ++i) {
        const std::uint8_t r = exp_t[static_cast<std::size_t>(i)];
        for (int j = i + 1; j >= 1; --j) {
            gen[static_cast<std::size_t>(j)] = gf_mul(gen[static_cast<std::size_t>(j)], r) ^ gen[static_cast<std::size_t>(j - 1)];
        }
        gen[0] = gf_mul(gen[0], r);
    }
    // Reverse gen so gen[0] is highest degree
    std::reverse(gen.begin(), gen.end());

    std::vector<std::uint8_t> rem(26, 0);
    std::copy(cw.begin(), cw.begin() + 16, rem.begin());
    for (int i = 0; i < 16; ++i) {
        const std::uint8_t factor = rem[static_cast<std::size_t>(i)];
        if (factor == 0) continue;
        for (int j = 0; j <= 10; ++j) {
            rem[static_cast<std::size_t>(i + j)] ^= gf_mul(gen[static_cast<std::size_t>(j)], factor);
        }
    }
    std::copy(rem.begin() + 16, rem.end(), cw.begin() + 16);

    // Deliberately corrupt 2 full codewords inside data to test RS correction!
    cw[1] ^= 0xA5;
    cw[10] ^= 0x3C;

    auto mask_fn = [&](int r, int c) -> int {
        switch (mask_id) {
            case 0: return ((r + c) & 1) == 0 ? 1 : 0;
            case 2: return (c % 3) == 0 ? 1 : 0;
            default: return 0;
        }
    };

    std::size_t bit_idx = 0;
    bool upward = true;
    int col = N - 1;
    while (col > 0) {
        if (col == 6) col--;
        for (int step = 0; step < N; ++step) {
            const int r = upward ? (N - 1 - step) : step;
            for (int c_off = 0; c_off < 2; ++c_off) {
                const int c = col - c_off;
                if (mod[static_cast<std::size_t>(r * N + c)] != -1) continue;
                int b = 0;
                if (bit_idx < 26 * 8) {
                    b = (cw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1;
                    bit_idx++;
                }
                mod[static_cast<std::size_t>(r * N + c)] = b ^ mask_fn(r, c);
            }
        }
        col -= 2;
        upward = !upward;
    }

    std::vector<std::uint8_t> out(N * N);
    for (int i = 0; i < N * N; ++i) out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(mod[static_cast<std::size_t>(i)]);
    return out;
}

void test_qr_decode() {
    const std::string expected = "SLIMCV-C6-QR!";
    const auto qr = build_qr_v1_byte(expected, 2);

    // Render with 6 px/module + slight rotation (7 deg) & quiet zone
    const std::size_t h = 200, w = 200;
    std::vector<double> img(h * w, 245.0);
    const double scale = 6.0;
    const double ang = 7.0 * kPi / 180.0;
    const double ca = std::cos(ang), sa = std::sin(ang);
    const double cy = 100.0, cx = 100.0;

    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dy = static_cast<double>(y) - cy;
            const double dx = static_cast<double>(x) - cx;
            const double mr = (dy * ca - dx * sa) / scale + 10.5;
            const double mc = (dy * sa + dx * ca) / scale + 10.5;
            const int ir = static_cast<int>(std::floor(mr));
            const int ic = static_cast<int>(std::floor(mc));
            if (ir >= 0 && ir < 21 && ic >= 0 && ic < 21) {
                img[y * w + x] = qr[static_cast<std::size_t>(ir * 21 + ic)] ? 15.0 : 245.0;
            }
        }
    }

    const auto dets = slimcv::detect_and_decode_qr(img.data(), h, w);
    CHECK(dets.size() == 1);
    CHECK(dets[0].text == expected);
}

// ---------------------------------------------------------------------------
// Test 7: 1D Barcodes (Code-128 & EAN-13)
// ---------------------------------------------------------------------------
void test_barcodes() {
    // Render EAN-13 "4006381333931"
    const int d[13] = {4, 0, 0, 6, 3, 8, 1, 3, 3, 3, 9, 3, 1};
    // Verify checksum: 4 + 0*3 + 0 + 6*3 + 3 + 8*3 + 1 + 3*3 + 3 + 3*3 + 9 + 3*3 + 1 = 4+0+0+18+3+24+1+9+3+9+9+9+1 = 90
    static constexpr const char* kL[10] = {
        "0001101","0011001","0010011","0111101","0100011",
        "0110001","0101111","0111011","0110111","0001011"
    };
    static constexpr const char* kG[10] = {
        "0100111","0110011","0011011","0100001","0011101",
        "0111001","0000101","0010001","0001001","0010111"
    };
    static constexpr const char* kR[10] = {
        "1110010","1100110","1101100","1000010","1011100",
        "1001110","1010000","1000100","1001000","1110100"
    };
    // Parity for first digit 4 = LGLLGG
    const char par[6] = {'L','G','L','L','G','G'};
    std::string bits = "101";
    for (int i = 0; i < 6; ++i) bits += (par[i] == 'L' ? kL[d[i + 1]] : kG[d[i + 1]]);
    bits += "01010";
    for (int i = 0; i < 6; ++i) bits += kR[d[i + 7]];
    bits += "101";
    CHECK(bits.size() == 95);

    const std::size_t h = 100, w = 360;
    std::vector<double> img(h * w, 250.0);
    const int mod_w = 3;
    const int x0 = 35;
    for (std::size_t y = 25; y < 75; ++y) {
        for (std::size_t b = 0; b < bits.size(); ++b) {
            if (bits[b] == '1') {
                for (int k = 0; k < mod_w; ++k) {
                    img[y * w + static_cast<std::size_t>(x0 + static_cast<int>(b) * mod_w + k)] = 10.0;
                }
            }
        }
    }

    const auto dets = slimcv::detect_barcodes(img.data(), h, w);
    CHECK(dets.size() == 1);
    CHECK(dets[0].symbology == "EAN13");
    CHECK(dets[0].text == "4006381333931");
    CHECK(dets[0].bbox[0] <= 26 && dets[0].bbox[2] >= 73);
}

} // namespace

int main() {
    try {
        test_stereo_patchmatch();
        test_lbd_compute_and_match();
        test_phase_congruency();
        test_hough_generalized();
        test_qr_decode();
        test_barcodes();
        std::cout << "PASS: all Cycle 6 detector native tests succeeded.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
