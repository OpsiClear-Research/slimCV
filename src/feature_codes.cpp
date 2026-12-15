#include "slimcv/vision_detectors_c6.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

// ===========================================================================
// Shared image & geometry helpers
// ===========================================================================

std::vector<std::uint8_t> binarize_otsu(const double* img, std::size_t hw) {
    double min_v = img[0], max_v = img[0];
    for (std::size_t i = 1; i < hw; ++i) {
        if (std::isfinite(img[i])) {
            min_v = std::min(min_v, img[i]);
            max_v = std::max(max_v, img[i]);
        }
    }
    std::vector<std::uint8_t> bin(hw, 0);
    if (max_v - min_v <= 1e-12) return bin;

    std::array<std::size_t, 256> hist{};
    const double scale = 255.0 / (max_v - min_v);
    for (std::size_t i = 0; i < hw; ++i) {
        const double v = std::isfinite(img[i]) ? img[i] : min_v;
        const int b = std::clamp(static_cast<int>(std::llround((v - min_v) * scale)), 0, 255);
        hist[static_cast<std::size_t>(b)]++;
    }

    double sum_all = 0.0;
    for (int t = 0; t < 256; ++t) sum_all += static_cast<double>(t) * static_cast<double>(hist[static_cast<std::size_t>(t)]);

    double sum_bg = 0.0;
    std::size_t w_bg = 0;
    double best_var = -1.0;
    int best_t = 127;

    for (int t = 0; t < 256; ++t) {
        w_bg += hist[static_cast<std::size_t>(t)];
        if (w_bg == 0) continue;
        const std::size_t w_fg = hw - w_bg;
        if (w_fg == 0) break;
        sum_bg += static_cast<double>(t) * static_cast<double>(hist[static_cast<std::size_t>(t)]);
        const double m_bg = sum_bg / static_cast<double>(w_bg);
        const double m_fg = (sum_all - sum_bg) / static_cast<double>(w_fg);
        const double diff = m_bg - m_fg;
        const double var = static_cast<double>(w_bg) * static_cast<double>(w_fg) * diff * diff;
        if (var > best_var) {
            best_var = var;
            best_t = t;
        }
    }

    const double thresh = min_v + (static_cast<double>(best_t) + 0.5) / scale;
    for (std::size_t i = 0; i < hw; ++i) {
        // 1 = dark (black module), 0 = light (white background)
        bin[i] = (std::isfinite(img[i]) && img[i] < thresh) ? 1 : 0;
    }
    return bin;
}

std::vector<std::uint8_t> binarize_adaptive(
    const double* img, std::size_t h, std::size_t w, int radius, double offset) {
    std::vector<double> integ((h + 1) * (w + 1), 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        double row_sum = 0.0;
        for (std::size_t x = 0; x < w; ++x) {
            row_sum += std::isfinite(img[y * w + x]) ? img[y * w + x] : 0.0;
            integ[(y + 1) * (w + 1) + (x + 1)] = integ[y * (w + 1) + (x + 1)] + row_sum;
        }
    }

    std::vector<std::uint8_t> bin(h * w, 0);
    const int hi = static_cast<int>(h);
    const int wi = static_cast<int>(w);
    for (int y = 0; y < hi; ++y) {
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(hi - 1, y + radius);
        for (int x = 0; x < wi; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(wi - 1, x + radius);
            const double sum =
                integ[static_cast<std::size_t>(y1 + 1) * (w + 1) + static_cast<std::size_t>(x1 + 1)] -
                integ[static_cast<std::size_t>(y0) * (w + 1) + static_cast<std::size_t>(x1 + 1)] -
                integ[static_cast<std::size_t>(y1 + 1) * (w + 1) + static_cast<std::size_t>(x0)] +
                integ[static_cast<std::size_t>(y0) * (w + 1) + static_cast<std::size_t>(x0)];
            const double cnt = static_cast<double>((y1 - y0 + 1) * (x1 - x0 + 1));
            const double mean = sum / cnt;
            const double val = img[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)];
            bin[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] =
                (std::isfinite(val) && val < (mean - offset)) ? 1 : 0;
        }
    }
    return bin;
}

inline double sample_gray_bilinear(
    const double* img, std::size_t h, std::size_t w, double y, double x) noexcept {
    if (y < 0.0 || y > static_cast<double>(h - 1) ||
        x < 0.0 || x > static_cast<double>(w - 1)) {
        return 255.0;
    }
    const std::size_t y0 = static_cast<std::size_t>(y);
    const std::size_t x0 = static_cast<std::size_t>(x);
    const std::size_t y1 = std::min(h - 1, y0 + 1);
    const std::size_t x1 = std::min(w - 1, x0 + 1);
    const double fy = y - static_cast<double>(y0);
    const double fx = x - static_cast<double>(x0);
    return (1.0 - fy) * ((1.0 - fx) * img[y0 * w + x0] + fx * img[y0 * w + x1]) +
           fy * ((1.0 - fx) * img[y1 * w + x0] + fx * img[y1 * w + x1]);
}

bool solve_linear_system(std::vector<double>& A, std::vector<double>& b, int n) noexcept {
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double max_v = std::abs(A[static_cast<std::size_t>(i * n + i)]);
        for (int r = i + 1; r < n; ++r) {
            const double v = std::abs(A[static_cast<std::size_t>(r * n + i)]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-12) return false;
        if (piv != i) {
            for (int c = i; c < n; ++c) {
                std::swap(A[static_cast<std::size_t>(i * n + c)],
                          A[static_cast<std::size_t>(piv * n + c)]);
            }
            std::swap(b[static_cast<std::size_t>(i)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = A[static_cast<std::size_t>(i * n + i)];
        for (int r = i + 1; r < n; ++r) {
            const double f = A[static_cast<std::size_t>(r * n + i)] / diag;
            if (f == 0.0) continue;
            for (int c = i; c < n; ++c) {
                A[static_cast<std::size_t>(r * n + c)] -= f * A[static_cast<std::size_t>(i * n + c)];
            }
            b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(i)];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[static_cast<std::size_t>(i)];
        for (int c = i + 1; c < n; ++c) {
            s -= A[static_cast<std::size_t>(i * n + c)] * b[static_cast<std::size_t>(c)];
        }
        b[static_cast<std::size_t>(i)] = s / A[static_cast<std::size_t>(i * n + i)];
    }
    return true;
}

// Computes 3x3 homography mapping src[i] = (u, v) -> dst[i] = (y, x)
bool compute_homography_4pt(
    const std::array<std::array<double, 2>, 4>& src,
    const std::array<std::array<double, 2>, 4>& dst,
    std::array<double, 9>& H) noexcept {
    std::vector<double> A(64, 0.0);
    std::vector<double> rhs(8, 0.0);
    for (int i = 0; i < 4; ++i) {
        const double u = src[static_cast<std::size_t>(i)][0];
        const double v = src[static_cast<std::size_t>(i)][1];
        const double y = dst[static_cast<std::size_t>(i)][0];
        const double x = dst[static_cast<std::size_t>(i)][1];
        const int r0 = 2 * i;
        const int r1 = 2 * i + 1;
        A[static_cast<std::size_t>(r0 * 8 + 0)] = u;
        A[static_cast<std::size_t>(r0 * 8 + 1)] = v;
        A[static_cast<std::size_t>(r0 * 8 + 2)] = 1.0;
        A[static_cast<std::size_t>(r0 * 8 + 6)] = -u * y;
        A[static_cast<std::size_t>(r0 * 8 + 7)] = -v * y;
        rhs[static_cast<std::size_t>(r0)] = y;

        A[static_cast<std::size_t>(r1 * 8 + 3)] = u;
        A[static_cast<std::size_t>(r1 * 8 + 4)] = v;
        A[static_cast<std::size_t>(r1 * 8 + 5)] = 1.0;
        A[static_cast<std::size_t>(r1 * 8 + 6)] = -u * x;
        A[static_cast<std::size_t>(r1 * 8 + 7)] = -v * x;
        rhs[static_cast<std::size_t>(r1)] = x;
    }
    if (!solve_linear_system(A, rhs, 8)) return false;
    for (int i = 0; i < 8; ++i) H[static_cast<std::size_t>(i)] = rhs[static_cast<std::size_t>(i)];
    H[8] = 1.0;
    return true;
}

inline std::array<double, 2> apply_homography(
    const std::array<double, 9>& H, double u, double v) noexcept {
    const double w = H[6] * u + H[7] * v + H[8];
    const double inv_w = (std::abs(w) > 1e-12) ? (1.0 / w) : 1.0;
    return {(H[0] * u + H[1] * v + H[2]) * inv_w,
            (H[3] * u + H[4] * v + H[5]) * inv_w};
}

// ===========================================================================
// 6. QR Code Decoder (Version 1..4, GF(256) 0x11d RS, Byte/Numeric/Alnum)
// ===========================================================================

struct FinderCandidate {
    double y = 0.0;
    double x = 0.0;
    double module_size = 0.0;
    int count = 1;
};

bool check_finder_ratio(const int state[5]) noexcept {
    const int total = state[0] + state[1] + state[2] + state[3] + state[4];
    if (total < 7) return false;
    const double u = static_cast<double>(total) / 7.0;
    const double tol = 0.65 * u;
    return std::abs(static_cast<double>(state[0]) - u) <= tol &&
           std::abs(static_cast<double>(state[1]) - u) <= tol &&
           std::abs(static_cast<double>(state[2]) - 3.0 * u) <= 3.0 * tol &&
           std::abs(static_cast<double>(state[3]) - u) <= tol &&
           std::abs(static_cast<double>(state[4]) - u) <= tol;
}

double cross_check_vertical(
    const std::uint8_t* bin, std::size_t h, std::size_t w,
    int y_start, int x_center, int max_count, int horiz_total) noexcept {

    const int hi = static_cast<int>(h);
    int state[5]{0, 0, 0, 0, 0};
    int r = y_start;
    while (r >= 0 && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 1) {
        state[2]++;
        r--;
    }
    if (r < 0) return -1.0;
    while (r >= 0 && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 0 && state[1] <= max_count) {
        state[1]++;
        r--;
    }
    if (r < 0 || state[1] > max_count) return -1.0;
    while (r >= 0 && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 1 && state[0] <= max_count) {
        state[0]++;
        r--;
    }
    if (state[0] == 0 || state[0] > max_count) return -1.0;

    r = y_start + 1;
    while (r < hi && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 1) {
        state[2]++;
        r++;
    }
    if (r >= hi) return -1.0;
    while (r < hi && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 0 && state[3] <= max_count) {
        state[3]++;
        r++;
    }
    if (r >= hi || state[3] > max_count) return -1.0;
    while (r < hi && bin[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(x_center)] == 1 && state[4] <= max_count) {
        state[4]++;
        r++;
    }
    if (state[4] == 0 || state[4] > max_count) return -1.0;

    const int vert_total = state[0] + state[1] + state[2] + state[3] + state[4];
    if (5 * std::abs(vert_total - horiz_total) >= 2 * horiz_total) return -1.0;
    if (!check_finder_ratio(state)) return -1.0;
    return static_cast<double>(r - state[4] - state[3]) - 0.5 * static_cast<double>(state[2]);
}

bool cross_check_diagonal(
    const std::uint8_t* bin, std::size_t h, std::size_t w,
    int y_c, int x_c, int max_count) noexcept {
    const int hi = static_cast<int>(h);
    const int wi = static_cast<int>(w);
    int state[5]{0, 0, 0, 0, 0};
    int d = 0;
    while (y_c - d >= 0 && x_c - d >= 0 &&
           bin[static_cast<std::size_t>(y_c - d) * w + static_cast<std::size_t>(x_c - d)] == 1) {
        state[2]++;
        d++;
    }
    if (y_c - d < 0 || x_c - d < 0) return false;
    while (y_c - d >= 0 && x_c - d >= 0 &&
           bin[static_cast<std::size_t>(y_c - d) * w + static_cast<std::size_t>(x_c - d)] == 0 &&
           state[1] <= max_count) {
        state[1]++;
        d++;
    }
    if (y_c - d < 0 || x_c - d < 0 || state[1] > max_count) return false;
    while (y_c - d >= 0 && x_c - d >= 0 &&
           bin[static_cast<std::size_t>(y_c - d) * w + static_cast<std::size_t>(x_c - d)] == 1 &&
           state[0] <= max_count) {
        state[0]++;
        d++;
    }
    if (state[0] == 0 || state[0] > max_count) return false;

    d = 1;
    while (y_c + d < hi && x_c + d < wi &&
           bin[static_cast<std::size_t>(y_c + d) * w + static_cast<std::size_t>(x_c + d)] == 1) {
        state[2]++;
        d++;
    }
    if (y_c + d >= hi || x_c + d >= wi) return false;
    while (y_c + d < hi && x_c + d < wi &&
           bin[static_cast<std::size_t>(y_c + d) * w + static_cast<std::size_t>(x_c + d)] == 0 &&
           state[3] <= max_count) {
        state[3]++;
        d++;
    }
    if (y_c + d >= hi || x_c + d >= wi || state[3] > max_count) return false;
    while (y_c + d < hi && x_c + d < wi &&
           bin[static_cast<std::size_t>(y_c + d) * w + static_cast<std::size_t>(x_c + d)] == 1 &&
           state[4] <= max_count) {
        state[4]++;
        d++;
    }
    if (state[4] == 0 || state[4] > max_count) return false;
    return check_finder_ratio(state);
}

std::vector<FinderCandidate> find_finder_patterns(
    const std::uint8_t* bin, std::size_t h, std::size_t w) {

    std::vector<FinderCandidate> cands;
    const int hi = static_cast<int>(h);
    const int wi = static_cast<int>(w);

    for (int y = 0; y < hi; y += 2) {
        int state[5]{0, 0, 0, 0, 0};
        int cur = 0; // 0=B, 1=W, 2=B, 3=W, 4=B
        const std::uint8_t* row = bin + static_cast<std::size_t>(y) * w;

        auto try_confirm = [&](int x_end) {
            if (!check_finder_ratio(state)) return false;
            const int total = state[0] + state[1] + state[2] + state[3] + state[4];
            const double xc = static_cast<double>(x_end - state[4] - state[3]) - 0.5 * static_cast<double>(state[2]);
            const int xci = std::clamp(static_cast<int>(std::llround(xc)), 0, wi - 1);
            const double yc = cross_check_vertical(bin, h, w, y, xci, state[2], total);
            if (yc < 0.0) return false;
            const int yci = std::clamp(static_cast<int>(std::llround(yc)), 0, hi - 1);
            if (!cross_check_diagonal(bin, h, w, yci, xci, state[2])) return false;

            const double mod_sz = static_cast<double>(total) / 7.0;
            for (auto& c : cands) {
                if (std::hypot(c.y - yc, c.x - xc) <= std::max(5.0, 2.5 * mod_sz) &&
                    std::abs(c.module_size - mod_sz) <= std::max(1.0, 0.4 * c.module_size)) {
                    const double n = static_cast<double>(c.count);
                    c.y = (c.y * n + yc) / (n + 1.0);
                    c.x = (c.x * n + xc) / (n + 1.0);
                    c.module_size = (c.module_size * n + mod_sz) / (n + 1.0);
                    c.count++;
                    return true;
                }
            }
            cands.push_back(FinderCandidate{yc, xc, mod_sz, 1});
            return true;
        };

        for (int x = 0; x < wi; ++x) {
            const std::uint8_t px = row[x];
            if (cur == 0 && state[0] == 0 && px == 0) {
                continue;
            }
            if (px == 1) {
                if ((cur & 1) == 1) cur++;
                state[cur]++;
            } else {
                if ((cur & 1) == 0) {
                    if (cur == 4) {
                        if (try_confirm(x)) {
                            state[0] = state[2];
                            state[1] = state[3];
                            state[2] = state[4];
                            state[3] = 1;
                            state[4] = 0;
                            cur = 3;
                        } else {
                            state[0] = state[2];
                            state[1] = state[3];
                            state[2] = state[4];
                            state[3] = 1;
                            state[4] = 0;
                            cur = 3;
                        }
                    } else {
                        cur++;
                        state[cur]++;
                    }
                } else {
                    state[cur]++;
                }
            }
        }
        if (cur == 4) {
            try_confirm(wi);
        }
    }

    // Keep candidates with >= 2 confirmations when available
    std::sort(cands.begin(), cands.end(),
              [](const FinderCandidate& a, const FinderCandidate& b) { return a.count > b.count; });
    return cands;
}

// Refine BR corner by maximizing agreement on QR fixed function patterns
std::array<double, 2> refine_br_corner(
    const double* gray,
    std::size_t h,
    std::size_t w,
    const std::array<double, 2>& tl,
    const std::array<double, 2>& tr,
    const std::array<double, 2>& bl,
    int version,
    double thresh) noexcept {

    const int n = 21 + 4 * (version - 1);
    const double nf = static_cast<double>(n);
    const std::array<std::array<double, 2>, 4> mod_pts{{
        {3.5, 3.5},
        {3.5, nf - 3.5},
        {nf - 3.5, 3.5},
        {nf - 3.5, nf - 3.5}
    }};

    std::array<double, 2> best_br{tr[0] + bl[0] - tl[0], tr[1] + bl[1] - tl[1]};
    const double u_est = (std::hypot(tr[0] - tl[0], tr[1] - tl[1]) +
                          std::hypot(bl[0] - tl[0], bl[1] - tl[1])) / (2.0 * (nf - 7.0));

    auto eval_br = [&](const std::array<double, 2>& br_cand) -> double {
        std::array<double, 9> H{};
        const std::array<std::array<double, 2>, 4> img_pts{tl, tr, bl, br_cand};
        if (!compute_homography_4pt(mod_pts, img_pts, H)) return -1e9;

        double score = 0.0;
        auto check_mod_pt = [&](double mr, double mc, bool expect_dark, double weight) {
            const auto pt = apply_homography(H, mr, mc);
            if (pt[0] < 0.0 || pt[0] > static_cast<double>(h - 1) ||
                pt[1] < 0.0 || pt[1] > static_cast<double>(w - 1)) {
                score -= weight;
                return;
            }
            const double val = sample_gray_bilinear(gray, h, w, pt[0], pt[1]);
            const bool is_dark = val < thresh;
            score += (is_dark == expect_dark) ? weight : -weight;
        };

        // Timing patterns along row 6 and col 6 (between 8 and N-9)
        for (int i = 8; i <= n - 9; ++i) {
            const bool dark = (i % 2 == 0);
            check_mod_pt(6.5, static_cast<double>(i) + 0.5, dark, 1.5);
            check_mod_pt(static_cast<double>(i) + 0.5, 6.5, dark, 1.5);
        }
        // Dark module
        check_mod_pt(static_cast<double>(n - 8) + 0.5, 8.5, true, 2.0);

        // 3 Finder pattern outer ring + white separator points (sensitive to perspective)
        const std::array<std::array<int, 2>, 3> finders{{
            {0, 0}, {0, n - 7}, {n - 7, 0}
        }};
        for (const auto& f : finders) {
            const double r0 = static_cast<double>(f[0]);
            const double c0 = static_cast<double>(f[1]);
            for (int k = 0; k < 7; k += 2) {
                const double kd = static_cast<double>(k) + 0.5;
                check_mod_pt(r0 + 0.5, c0 + kd, true, 0.5);
                check_mod_pt(r0 + 6.5, c0 + kd, true, 0.5);
                check_mod_pt(r0 + kd, c0 + 0.5, true, 0.5);
                check_mod_pt(r0 + kd, c0 + 6.5, true, 0.5);
            }
        }
        // Inner white separators around finders
        for (int k = 0; k < 8; k += 2) {
            const double kd = static_cast<double>(k) + 0.5;
            check_mod_pt(7.5, kd, false, 0.7);
            check_mod_pt(kd, 7.5, false, 0.7);
            check_mod_pt(7.5, nf - 8.0 + kd, false, 0.7);
            check_mod_pt(kd, nf - 7.5, false, 0.7);
            check_mod_pt(nf - 7.5, kd, false, 0.7);
            check_mod_pt(nf - 8.0 + kd, 7.5, false, 0.7);
        }

        // Alignment pattern (5x5 centered at (N-7, N-7)) for version >= 2
        if (version >= 2) {
            const int ac = n - 7;
            for (int dr = -2; dr <= 2; ++dr) {
                for (int dc = -2; dc <= 2; ++dc) {
                    const int d = std::max(std::abs(dr), std::abs(dc));
                    const bool expect_dark = (d == 0 || d == 2);
                    check_mod_pt(static_cast<double>(ac + dr) + 0.5,
                                 static_cast<double>(ac + dc) + 0.5,
                                 expect_dark, 3.0);
                }
            }
        }
        return score;
    };

    double best_score = eval_br(best_br);
    const double max_shift = std::max(4.0, 0.35 * nf * u_est);
    double step = std::max(1.0, 0.15 * max_shift);
    double radius = max_shift;
    while (step >= 0.4) {
        std::array<double, 2> cur_center = best_br;
        for (double dy = -radius; dy <= radius + 1e-9; dy += step) {
            for (double dx = -radius; dx <= radius + 1e-9; dx += step) {
                const std::array<double, 2> cand{cur_center[0] + dy, cur_center[1] + dx};
                const double s = eval_br(cand);
                if (s > best_score + 1e-6) {
                    best_score = s;
                    best_br = cand;
                }
            }
        }
        radius = step * 1.5;
        step *= 0.45;
    }
    return best_br;
}

bool is_function_module(int r, int c, int n, int version) noexcept {
    // TL, TR, BL 8x8 finder + separator regions
    if (r <= 8 && c <= 8) return true;
    if (r <= 8 && c >= n - 8) return true;
    if (r >= n - 8 && c <= 8) return true;
    // Timing patterns
    if (r == 6 || c == 6) return true;
    // Dark module (4*v + 9, 8) == (n - 8, 8) -> already in r >= n - 8 && c <= 8
    // Alignment pattern for version 2..4
    if (version >= 2) {
        const int ac = n - 7;
        if (r >= ac - 2 && r <= ac + 2 && c >= ac - 2 && c <= ac + 2) return true;
    }
    return false;
}

bool qr_mask_bit(int mask_id, int r, int c) noexcept {
    switch (mask_id) {
        case 0: return ((r + c) & 1) == 0;
        case 1: return (r & 1) == 0;
        case 2: return (c % 3) == 0;
        case 3: return ((r + c) % 3) == 0;
        case 4: return (((r / 2) + (c / 3)) & 1) == 0;
        case 5: return (((r * c) & 1) + ((r * c) % 3)) == 0;
        case 6: return ((((r * c) & 1) + ((r * c) % 3)) & 1) == 0;
        case 7: return ((((r + c) & 1) + ((r * c) % 3)) & 1) == 0;
        default: return false;
    }
}

bool decode_format_info(int fmt15_a, int fmt15_b, int& ec_level, int& mask_id) noexcept {
    constexpr int kFormatMask = 0x5412;
    constexpr int kBchGen = 0x537;

    int best_dist = 16;
    int best_data = -1;
    for (int d = 0; d < 32; ++d) {
        int v = d << 10;
        for (int i = 14; i >= 10; --i) {
            if ((v >> i) & 1) v ^= (kBchGen << (i - 10));
        }
        const int word = ((d << 10) | v) ^ kFormatMask;

        const int diff_a = word ^ fmt15_a;
        const int diff_b = word ^ fmt15_b;
        int dist_a = 0, dist_b = 0;
        for (int b = 0; b < 15; ++b) {
            dist_a += (diff_a >> b) & 1;
            dist_b += (diff_b >> b) & 1;
        }
        const int dist = std::min(dist_a, dist_b);
        if (dist < best_dist) {
            best_dist = dist;
            best_data = d;
        }
    }
    if (best_dist > 3 || best_data < 0) return false;
    ec_level = (best_data >> 3) & 0x3; // 1=L, 0=M, 3=Q, 2=H
    mask_id = best_data & 0x7;
    return true;
}

// GF(256) with primitive polynomial 0x11d (x^8 + x^4 + x^3 + x^2 + 1)
struct Gf256 {
    std::array<std::uint8_t, 512> exp{};
    std::array<std::uint8_t, 256> log{};

    Gf256() noexcept {
        int x = 1;
        for (int i = 0; i < 255; ++i) {
            exp[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(x);
            log[static_cast<std::size_t>(x)] = static_cast<std::uint8_t>(i);
            x <<= 1;
            if (x & 0x100) x ^= 0x11d;
        }
        for (int i = 255; i < 512; ++i) {
            exp[static_cast<std::size_t>(i)] = exp[static_cast<std::size_t>(i - 255)];
        }
        log[0] = 0;
    }

    std::uint8_t mul(std::uint8_t a, std::uint8_t b) const noexcept {
        if (a == 0 || b == 0) return 0;
        return exp[static_cast<std::size_t>(log[a]) + static_cast<std::size_t>(log[b])];
    }

    std::uint8_t div(std::uint8_t a, std::uint8_t b) const noexcept {
        if (a == 0) return 0;
        if (b == 0) return 0;
        const int idx = static_cast<int>(log[a]) - static_cast<int>(log[b]) + 255;
        return exp[static_cast<std::size_t>(idx)];
    }

    std::uint8_t pow_alpha(int p) const noexcept {
        int idx = p % 255;
        if (idx < 0) idx += 255;
        return exp[static_cast<std::size_t>(idx)];
    }
};

bool rs_correct_block(std::vector<std::uint8_t>& block, int n_ecc, const Gf256& gf) noexcept {
    const int n = static_cast<int>(block.size());
    if (n_ecc <= 0 || n <= n_ecc) return false;

    std::vector<std::uint8_t> syn(static_cast<std::size_t>(n_ecc), 0);
    bool has_error = false;
    for (int j = 0; j < n_ecc; ++j) {
        const std::uint8_t root = gf.pow_alpha(j);
        std::uint8_t s = 0;
        for (int i = 0; i < n; ++i) {
            s = gf.mul(s, root) ^ block[static_cast<std::size_t>(i)];
        }
        syn[static_cast<std::size_t>(j)] = s;
        if (s != 0) has_error = true;
    }
    if (!has_error) return true;

    // Berlekamp-Massey
    std::vector<std::uint8_t> C(static_cast<std::size_t>(n_ecc + 1), 0);
    std::vector<std::uint8_t> B(static_cast<std::size_t>(n_ecc + 1), 0);
    C[0] = 1;
    B[0] = 1;
    int L = 0;
    int m = 1;
    std::uint8_t b = 1;

    for (int iter = 0; iter < n_ecc; ++iter) {
        std::uint8_t d = syn[static_cast<std::size_t>(iter)];
        for (int i = 1; i <= L; ++i) {
            d ^= gf.mul(C[static_cast<std::size_t>(i)], syn[static_cast<std::size_t>(iter - i)]);
        }
        if (d == 0) {
            m++;
        } else {
            std::vector<std::uint8_t> T = C;
            const std::uint8_t coef = gf.div(d, b);
            for (int i = 0; i + m <= n_ecc; ++i) {
                C[static_cast<std::size_t>(i + m)] ^= gf.mul(coef, B[static_cast<std::size_t>(i)]);
            }
            if (2 * L <= iter) {
                L = iter + 1 - L;
                B = std::move(T);
                b = d;
                m = 1;
            } else {
                m++;
            }
        }
    }

    if (L == 0 || L * 2 > n_ecc) return false;

    // Chien search for roots X_k^{-1} = alpha^{-p}
    std::vector<int> err_pos;
    for (int p = 0; p < n; ++p) {
        const std::uint8_t x_inv = gf.pow_alpha(-p);
        std::uint8_t eval = 0;
        std::uint8_t xp = 1;
        for (int i = 0; i <= L; ++i) {
            eval ^= gf.mul(C[static_cast<std::size_t>(i)], xp);
            xp = gf.mul(xp, x_inv);
        }
        if (eval == 0) {
            err_pos.push_back(p);
        }
    }
    if (static_cast<int>(err_pos.size()) != L) return false;

    // Error evaluator Omega(x) = (S(x) * C(x)) mod x^{n_ecc}
    std::vector<std::uint8_t> omega(static_cast<std::size_t>(n_ecc), 0);
    for (int i = 0; i < n_ecc; ++i) {
        std::uint8_t val = 0;
        for (int j = 0; j <= std::min(i, L); ++j) {
            val ^= gf.mul(syn[static_cast<std::size_t>(i - j)], C[static_cast<std::size_t>(j)]);
        }
        omega[static_cast<std::size_t>(i)] = val;
    }

    // Forney magnitudes
    for (int p : err_pos) {
        const std::uint8_t xk = gf.pow_alpha(p);
        const std::uint8_t xk_inv = gf.pow_alpha(-p);

        std::uint8_t num = 0;
        std::uint8_t xp = 1;
        for (int i = 0; i < n_ecc; ++i) {
            num ^= gf.mul(omega[static_cast<std::size_t>(i)], xp);
            xp = gf.mul(xp, xk_inv);
        }

        std::uint8_t den = 0;
        xp = 1;
        for (int i = 1; i <= L; i += 2) {
            den ^= gf.mul(C[static_cast<std::size_t>(i)], xp);
            xp = gf.mul(xp, gf.mul(xk_inv, xk_inv));
        }
        if (den == 0) return false;
        const std::uint8_t mag = gf.mul(xk, gf.div(num, den));
        block[static_cast<std::size_t>(n - 1 - p)] ^= mag;
    }

    // Verify syndromes are all zero after correction
    for (int j = 0; j < n_ecc; ++j) {
        const std::uint8_t root = gf.pow_alpha(j);
        std::uint8_t s = 0;
        for (int i = 0; i < n; ++i) {
            s = gf.mul(s, root) ^ block[static_cast<std::size_t>(i)];
        }
        if (s != 0) return false;
    }
    return true;
}

bool decode_qr_payload(const std::vector<std::uint8_t>& data_bytes, std::string& out_text) {
    out_text.clear();
    const std::size_t total_bits = data_bytes.size() * 8;
    std::size_t bit_pos = 0;

    auto read_bits = [&](std::size_t n_bits, std::uint32_t& val) -> bool {
        if (bit_pos + n_bits > total_bits) return false;
        val = 0;
        for (std::size_t i = 0; i < n_bits; ++i) {
            const std::size_t byte_idx = (bit_pos + i) >> 3;
            const std::size_t bit_idx = 7 - ((bit_pos + i) & 7);
            val = (val << 1) | ((data_bytes[byte_idx] >> bit_idx) & 1u);
        }
        bit_pos += n_bits;
        return true;
    };

    static constexpr char kAlnumTable[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

    while (bit_pos + 4 <= total_bits) {
        std::uint32_t mode = 0;
        if (!read_bits(4, mode)) return false;
        if (mode == 0) break; // Terminator

        if (mode == 1) {
            // Numeric (10-bit count for V1..V9)
            std::uint32_t count = 0;
            if (!read_bits(10, count)) return false;
            std::uint32_t rem = count;
            while (rem >= 3) {
                std::uint32_t v = 0;
                if (!read_bits(10, v) || v >= 1000) return false;
                out_text.push_back(static_cast<char>('0' + (v / 100)));
                out_text.push_back(static_cast<char>('0' + ((v / 10) % 10)));
                out_text.push_back(static_cast<char>('0' + (v % 10)));
                rem -= 3;
            }
            if (rem == 2) {
                std::uint32_t v = 0;
                if (!read_bits(7, v) || v >= 100) return false;
                out_text.push_back(static_cast<char>('0' + (v / 10)));
                out_text.push_back(static_cast<char>('0' + (v % 10)));
            } else if (rem == 1) {
                std::uint32_t v = 0;
                if (!read_bits(4, v) || v >= 10) return false;
                out_text.push_back(static_cast<char>('0' + v));
            }
        } else if (mode == 2) {
            // Alphanumeric (9-bit count for V1..V9)
            std::uint32_t count = 0;
            if (!read_bits(9, count)) return false;
            std::uint32_t rem = count;
            while (rem >= 2) {
                std::uint32_t v = 0;
                if (!read_bits(11, v) || v >= 45 * 45) return false;
                out_text.push_back(kAlnumTable[v / 45]);
                out_text.push_back(kAlnumTable[v % 45]);
                rem -= 2;
            }
            if (rem == 1) {
                std::uint32_t v = 0;
                if (!read_bits(6, v) || v >= 45) return false;
                out_text.push_back(kAlnumTable[v]);
            }
        } else if (mode == 4) {
            // Byte (8-bit count for V1..V9)
            std::uint32_t count = 0;
            if (!read_bits(8, count)) return false;
            for (std::uint32_t i = 0; i < count; ++i) {
                std::uint32_t ch = 0;
                if (!read_bits(8, ch)) return false;
                out_text.push_back(static_cast<char>(ch));
            }
        } else if (mode == 7) {
            // ECI assignment
            std::uint32_t first = 0;
            if (!read_bits(8, first)) return false;
            if ((first & 0x80u) != 0) {
                std::uint32_t dummy = 0;
                if ((first & 0xC0u) == 0x80u) {
                    if (!read_bits(8, dummy)) return false;
                } else if ((first & 0xE0u) == 0xC0u) {
                    if (!read_bits(16, dummy)) return false;
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }
    }
    return !out_text.empty() || bit_pos > 0;
}

bool try_decode_qr_triplet(
    const double* gray,
    std::size_t h,
    std::size_t w,
    const FinderCandidate& f0,
    const FinderCandidate& f1,
    const FinderCandidate& f2,
    const Gf256& gf,
    QrDetection& out_det) {

    // Order 3 finder centers: longest side connects TR and BL; opposite is TL
    const double d01 = std::hypot(f0.y - f1.y, f0.x - f1.x);
    const double d12 = std::hypot(f1.y - f2.y, f1.x - f2.x);
    const double d20 = std::hypot(f2.y - f0.y, f2.x - f0.x);

    FinderCandidate tl{}, tr{}, bl{};
    if (d12 >= d01 && d12 >= d20) {
        tl = f0; tr = f1; bl = f2;
    } else if (d20 >= d01 && d20 >= d12) {
        tl = f1; tr = f0; bl = f2;
    } else {
        tl = f2; tr = f0; bl = f1;
    }

    // Orient TR and BL so (TR - TL) x (BL - TL) > 0 in (y down, x right) coords
    const double cross = (tr.x - tl.x) * (bl.y - tl.y) - (tr.y - tl.y) * (bl.x - tl.x);
    if (cross < 0.0) std::swap(tr, bl);
    if (std::abs(cross) < 1e-3) return false;

    const double u_avg = (tl.module_size + tr.module_size + bl.module_size) / 3.0;
    if (u_avg < 1.0) return false;
    const double d_top = std::hypot(tr.y - tl.y, tr.x - tl.x);
    const double d_left = std::hypot(bl.y - tl.y, bl.x - tl.x);
    const int est_n = static_cast<int>(std::llround((d_top + d_left) / (2.0 * u_avg))) + 7;

    // Candidate versions in V1..V4 sorted by proximity to est_n
    std::array<int, 4> versions{1, 2, 3, 4};
    std::sort(versions.begin(), versions.end(), [&](int va, int vb) {
        return std::abs((21 + 4 * (va - 1)) - est_n) < std::abs((21 + 4 * (vb - 1)) - est_n);
    });

    // Estimate black/white intensity threshold from the 3 finder pattern centers & white rings
    double dark_sum = 0.0, light_sum = 0.0;
    int dark_cnt = 0, light_cnt = 0;
    for (const FinderCandidate* fp : {&tl, &tr, &bl}) {
        dark_sum += sample_gray_bilinear(gray, h, w, fp->y, fp->x);
        dark_cnt++;
        for (double ang : {0.0, 1.5708, 3.1416, 4.7124}) {
            const double wy = fp->y + 2.0 * fp->module_size * std::sin(ang);
            const double wx = fp->x + 2.0 * fp->module_size * std::cos(ang);
            if (wy >= 0.0 && wy <= static_cast<double>(h - 1) &&
                wx >= 0.0 && wx <= static_cast<double>(w - 1)) {
                light_sum += sample_gray_bilinear(gray, h, w, wy, wx);
                light_cnt++;
            }
        }
    }
    const double thresh = 0.5 * ((dark_sum / std::max(1, dark_cnt)) +
                                 (light_sum / std::max(1, light_cnt)));

    // Block structures for V1..V4 x EC(0=M, 1=L, 2=H, 3=Q)
    struct EcBlockSpec {
        int total_cw;
        int n_blocks;
        int data_per_block;
        int ecc_per_block;
    };
    static constexpr EcBlockSpec kBlockTable[4][4] = {
        // EC: 0=M, 1=L, 2=H, 3=Q
        {{26, 1, 16, 10}, {26, 1, 19, 7},  {26, 1, 9, 17},  {26, 1, 13, 13}},  // V1
        {{44, 1, 28, 16}, {44, 1, 34, 10}, {44, 1, 16, 28}, {44, 1, 22, 22}},  // V2
        {{70, 1, 44, 26}, {70, 1, 55, 15}, {70, 2, 13, 22}, {70, 2, 17, 18}},  // V3
        {{100, 2, 32, 18}, {100, 1, 80, 20}, {100, 4, 9, 16}, {100, 2, 24, 26}} // V4
    };

    for (int vi = 0; vi < 2; ++vi) {
        const int version = versions[static_cast<std::size_t>(vi)];
        const int n = 21 + 4 * (version - 1);
        if (std::abs(n - est_n) > 6) continue;

        const double nf = static_cast<double>(n);
        const std::array<std::array<double, 2>, 4> mod_pts{{
            {3.5, 3.5},
            {3.5, nf - 3.5},
            {nf - 3.5, 3.5},
            {nf - 3.5, nf - 3.5}
        }};

        auto try_br_candidate = [&](const std::array<double, 2>& br_cand,
                                    std::vector<std::uint8_t>& grid_out,
                                    std::array<double, 9>& H_out,
                                    std::string& text_out) -> bool {
            const std::array<std::array<double, 2>, 4> img_pts{{
                {tl.y, tl.x}, {tr.y, tr.x}, {bl.y, bl.x}, br_cand
            }};
            if (!compute_homography_4pt(mod_pts, img_pts, H_out)) return false;

            grid_out.assign(static_cast<std::size_t>(n * n), 0);
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ++c) {
                    const auto pt = apply_homography(
                        H_out, static_cast<double>(r) + 0.5, static_cast<double>(c) + 0.5);
                    const double val = sample_gray_bilinear(gray, h, w, pt[0], pt[1]);
                    grid_out[static_cast<std::size_t>(r * n + c)] = (val < thresh) ? 1 : 0;
                }
            }

            auto bit_at = [&](int r, int c) -> int {
                return static_cast<int>(grid_out[static_cast<std::size_t>(r * n + c)]);
            };
            const int copy1_coords[15][2] = {
                {8, 0}, {8, 1}, {8, 2}, {8, 3}, {8, 4}, {8, 5}, {8, 7}, {8, 8},
                {7, 8}, {5, 8}, {4, 8}, {3, 8}, {2, 8}, {1, 8}, {0, 8}
            };
            int fmt_a = 0, fmt_b = 0;
            for (int i = 0; i < 15; ++i) {
                fmt_a = (fmt_a << 1) | bit_at(copy1_coords[i][0], copy1_coords[i][1]);
                if (i < 7) {
                    fmt_b = (fmt_b << 1) | bit_at(n - 1 - i, 8);
                } else {
                    fmt_b = (fmt_b << 1) | bit_at(8, n - 15 + i);
                }
            }

            int ec_level = 0, mask_id = 0;
            if (!decode_format_info(fmt_a, fmt_b, ec_level, mask_id)) return false;

            const EcBlockSpec spec = kBlockTable[version - 1][ec_level];
            std::vector<std::uint8_t> raw_cw;
            raw_cw.reserve(static_cast<std::size_t>(spec.total_cw));

            std::uint8_t cur_byte = 0;
            int bit_cnt = 0;
            bool upward = true;
            int col = n - 1;
            while (col > 0) {
                if (col == 6) col--;
                for (int step = 0; step < n; ++step) {
                    const int r = upward ? (n - 1 - step) : step;
                    for (int c_off = 0; c_off < 2; ++c_off) {
                        const int c = col - c_off;
                        if (is_function_module(r, c, n, version)) continue;
                        const int bit = bit_at(r, c) ^ (qr_mask_bit(mask_id, r, c) ? 1 : 0);
                        cur_byte = static_cast<std::uint8_t>((cur_byte << 1) | bit);
                        bit_cnt++;
                        if (bit_cnt == 8) {
                            raw_cw.push_back(cur_byte);
                            cur_byte = 0;
                            bit_cnt = 0;
                        }
                    }
                }
                col -= 2;
                upward = !upward;
            }
            if (static_cast<int>(raw_cw.size()) < spec.total_cw) return false;

            const int nb = spec.n_blocks;
            const int dpb = spec.data_per_block;
            const int epb = spec.ecc_per_block;
            std::vector<std::vector<std::uint8_t>> blocks(
                static_cast<std::size_t>(nb),
                std::vector<std::uint8_t>(static_cast<std::size_t>(dpb + epb), 0));

            std::size_t pos = 0;
            for (int i = 0; i < dpb; ++i) {
                for (int b = 0; b < nb; ++b) {
                    blocks[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)] = raw_cw[pos++];
                }
            }
            for (int i = 0; i < epb; ++i) {
                for (int b = 0; b < nb; ++b) {
                    blocks[static_cast<std::size_t>(b)][static_cast<std::size_t>(dpb + i)] = raw_cw[pos++];
                }
            }

            std::vector<std::uint8_t> corrected_data;
            corrected_data.reserve(static_cast<std::size_t>(nb * dpb));
            for (int b = 0; b < nb; ++b) {
                if (!rs_correct_block(blocks[static_cast<std::size_t>(b)], epb, gf)) {
                    return false;
                }
                corrected_data.insert(
                    corrected_data.end(),
                    blocks[static_cast<std::size_t>(b)].begin(),
                    blocks[static_cast<std::size_t>(b)].begin() + dpb);
            }

            return decode_qr_payload(corrected_data, text_out);
        };

        std::vector<std::uint8_t> grid;
        std::array<double, 9> H{};
        std::string text;
        std::array<double, 2> br_best{tr.y + bl.y - tl.y, tr.x + bl.x - tl.x};
        bool decoded = try_br_candidate(br_best, grid, H, text);

        if (!decoded) {
            br_best = refine_br_corner(
                gray, h, w, {tl.y, tl.x}, {tr.y, tr.x}, {bl.y, bl.x}, version, thresh);
            decoded = try_br_candidate(br_best, grid, H, text);
        }

        if (!decoded) {
            // Coarse-to-fine search around affine BR when perspective warp shifts BR
            const std::array<double, 2> br_aff{tr.y + bl.y - tl.y, tr.x + bl.x - tl.x};
            const double step_u = std::max(1.5, 0.75 * u_avg);
            for (int r_ring = 1; r_ring <= 4 && !decoded; ++r_ring) {
                for (int iy = -r_ring; iy <= r_ring && !decoded; ++iy) {
                    for (int ix = -r_ring; ix <= r_ring && !decoded; ++ix) {
                        if (std::max(std::abs(iy), std::abs(ix)) != r_ring) continue;
                        const std::array<double, 2> cand{
                            br_aff[0] + static_cast<double>(iy) * step_u,
                            br_aff[1] + static_cast<double>(ix) * step_u
                        };
                        if (try_br_candidate(cand, grid, H, text)) {
                            br_best = cand;
                            decoded = true;
                        }
                    }
                }
            }
        }

        if (!decoded) continue;

        // Subpixel quad refinement using decoded grid agreement across module interiors
        auto score_grid = [&](const std::array<double, 2>& br_c) -> double {
            std::array<double, 9> Hc{};
            const std::array<std::array<double, 2>, 4> img_pts{{
                {tl.y, tl.x}, {tr.y, tr.x}, {bl.y, bl.x}, br_c
            }};
            if (!compute_homography_4pt(mod_pts, img_pts, Hc)) return -1e9;
            double sc = 0.0;
            constexpr double kOffsets[2] = {0.2, 0.8};
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ++c) {
                    const bool expect_dark = grid[static_cast<std::size_t>(r * n + c)] != 0;
                    for (double oy : kOffsets) {
                        for (double ox : kOffsets) {
                            const auto pt = apply_homography(
                                Hc, static_cast<double>(r) + oy, static_cast<double>(c) + ox);
                            const double val = sample_gray_bilinear(gray, h, w, pt[0], pt[1]);
                            const double margin = expect_dark ? (thresh - val) : (val - thresh);
                            sc += std::clamp(margin, -40.0, 40.0);
                        }
                    }
                }
            }
            return sc;
        };
        double cur_sc = score_grid(br_best);
        double ref_step = std::max(0.5, 0.5 * u_avg);
        for (int it = 0; it < 4; ++it) {
            std::array<double, 2> center = br_best;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const std::array<double, 2> cand{center[0] + dy * ref_step, center[1] + dx * ref_step};
                    const double sc = score_grid(cand);
                    if (sc > cur_sc) {
                        cur_sc = sc;
                        br_best = cand;
                    }
                }
            }
            ref_step *= 0.5;
        }
        const std::array<std::array<double, 2>, 4> final_pts{{
            {tl.y, tl.x}, {tr.y, tr.x}, {bl.y, bl.x}, br_best
        }};
        compute_homography_4pt(mod_pts, final_pts, H);

        out_det.text = std::move(text);
        out_det.quad[0] = apply_homography(H, 0.0, 0.0);
        out_det.quad[1] = apply_homography(H, 0.0, nf);
        out_det.quad[2] = apply_homography(H, nf, nf);
        out_det.quad[3] = apply_homography(H, nf, 0.0);
        return true;
    }

    return false;
}

} // namespace

std::vector<QrDetection> detect_and_decode_qr(
    const double* image,
    std::size_t height,
    std::size_t width) {

    if (!image) {
        throw std::invalid_argument("detect_and_decode_qr: image must not be null");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("detect_and_decode_qr: image dimensions must be positive");
    }

    const Gf256 gf;
    std::vector<QrDetection> results;
    const std::size_t hw = height * width;

    const auto bin_otsu = binarize_otsu(image, hw);
    const int adapt_r = std::clamp(static_cast<int>(std::min(height, width) / 8), 7, 31);
    const auto bin_adapt = binarize_adaptive(image, height, width, adapt_r, 5.0);

    for (const auto* bin : {bin_otsu.data(), bin_adapt.data()}) {
        const auto cands = find_finder_patterns(bin, height, width);
        if (cands.size() < 3) continue;

        const std::size_t limit = std::min<std::size_t>(cands.size(), 15);
        std::vector<bool> used(limit, false);

        for (std::size_t i = 0; i < limit; ++i) {
            if (used[i]) continue;
            for (std::size_t j = i + 1; j < limit; ++j) {
                if (used[j]) continue;
                const double ratio_ij = std::max(cands[i].module_size, cands[j].module_size) /
                                        std::max(1e-6, std::min(cands[i].module_size, cands[j].module_size));
                if (ratio_ij > 2.2) continue;

                for (std::size_t k = j + 1; k < limit; ++k) {
                    if (used[k]) continue;
                    const double ratio_ik = std::max(cands[i].module_size, cands[k].module_size) /
                                            std::max(1e-6, std::min(cands[i].module_size, cands[k].module_size));
                    if (ratio_ik > 2.2) continue;

                    QrDetection det;
                    if (try_decode_qr_triplet(image, height, width, cands[i], cands[j], cands[k], gf, det)) {
                        // Deduplicate against already found QR codes
                        double cy = 0.0, cx = 0.0;
                        for (int q = 0; q < 4; ++q) {
                            cy += det.quad[static_cast<std::size_t>(q)][0];
                            cx += det.quad[static_cast<std::size_t>(q)][1];
                        }
                        cy *= 0.25;
                        cx *= 0.25;
                        bool dup = false;
                        for (const auto& prev : results) {
                            double py = 0.0, px = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                py += prev.quad[static_cast<std::size_t>(q)][0];
                                px += prev.quad[static_cast<std::size_t>(q)][1];
                            }
                            if (std::hypot(cy - 0.25 * py, cx - 0.25 * px) < 10.0 && prev.text == det.text) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            results.push_back(std::move(det));
                        }
                        used[i] = used[j] = used[k] = true;
                        break;
                    }
                }
                if (used[i]) break;
            }
        }
        if (!results.empty()) break;
    }

    return results;
}

// ===========================================================================
// 7. 1D Barcode Decoder (Code-128 A/B/C, Code-39, EAN-13)
// ===========================================================================

namespace {

struct RunSegment {
    bool is_black;
    double length;
    double x_start;
    double x_end;
};

std::vector<RunSegment> extract_scanline_runs(const double* row, std::size_t width) {
    std::vector<RunSegment> runs;
    if (width < 8) return runs;

    double min_v = row[0], max_v = row[0];
    for (std::size_t x = 1; x < width; ++x) {
        if (std::isfinite(row[x])) {
            min_v = std::min(min_v, row[x]);
            max_v = std::max(max_v, row[x]);
        }
    }
    if (max_v - min_v < 10.0) return runs;

    const double thresh = 0.5 * (min_v + max_v);

    bool cur_black = (row[0] < thresh);
    double prev_x = 0.0;
    for (std::size_t x = 1; x < width; ++x) {
        const bool b = (row[x] < thresh);
        if (b != cur_black) {
            const double v0 = row[x - 1];
            const double v1 = row[x];
            const double denom = v1 - v0;
            double frac = 0.5;
            if (std::abs(denom) > 1e-9) {
                frac = std::clamp((thresh - v0) / denom, 0.0, 1.0);
            }
            const double x_cross = static_cast<double>(x - 1) + frac;
            runs.push_back(RunSegment{cur_black, x_cross - prev_x, prev_x, x_cross});
            cur_black = b;
            prev_x = x_cross;
        }
    }
    runs.push_back(RunSegment{cur_black, static_cast<double>(width) - prev_x, prev_x, static_cast<double>(width)});
    return runs;
}

// ---------- Code-128 ----------
constexpr std::array<std::array<std::uint8_t, 6>, 106> kCode128Patterns{{
    {2,1,2,2,2,2}, {2,2,2,1,2,2}, {2,2,2,2,2,1}, {1,2,1,2,2,3}, {1,2,1,3,2,2},
    {1,3,1,2,2,2}, {1,2,2,2,1,3}, {1,2,2,3,1,2}, {1,3,2,2,1,2}, {2,2,1,2,1,3},
    {2,2,1,3,1,2}, {2,3,1,2,1,2}, {1,1,2,2,3,2}, {1,2,2,1,3,2}, {1,2,2,2,3,1},
    {1,1,3,2,2,2}, {1,2,3,1,2,2}, {1,2,3,2,2,1}, {2,2,3,2,1,1}, {2,2,1,1,3,2},
    {2,2,1,2,3,1}, {2,1,3,2,1,2}, {2,2,3,1,1,2}, {3,1,2,1,3,1}, {3,1,1,2,2,2},
    {3,2,1,1,2,2}, {3,2,1,2,2,1}, {3,1,2,2,1,2}, {3,2,2,1,1,2}, {3,2,2,2,1,1},
    {2,1,2,1,2,3}, {2,1,2,3,2,1}, {2,3,2,1,2,1}, {1,1,1,3,2,3}, {1,3,1,1,2,3},
    {1,3,1,3,2,1}, {1,1,2,3,1,3}, {1,3,2,1,1,3}, {1,3,2,3,1,1}, {2,1,1,3,1,3},
    {2,3,1,1,1,3}, {2,3,1,3,1,1}, {1,1,2,1,3,3}, {1,1,2,3,3,1}, {1,3,2,1,3,1},
    {1,1,3,1,2,3}, {1,1,3,3,2,1}, {1,3,3,1,2,1}, {3,1,3,1,2,1}, {2,1,1,3,3,1},
    {2,3,1,1,3,1}, {2,1,3,1,1,3}, {2,1,3,3,1,1}, {2,1,3,1,3,1}, {3,1,1,1,2,3},
    {3,1,1,3,2,1}, {3,3,1,1,2,1}, {3,1,2,1,1,3}, {3,1,2,3,1,1}, {3,3,2,1,1,1},
    {3,1,4,1,1,1}, {2,2,1,4,1,1}, {4,3,1,1,1,1}, {1,1,1,2,2,4}, {1,1,1,4,2,2},
    {1,2,1,1,2,4}, {1,2,1,4,2,1}, {1,4,1,1,2,2}, {1,4,1,2,2,1}, {1,1,2,2,1,4},
    {1,1,2,4,1,2}, {1,2,2,1,1,4}, {1,2,2,4,1,1}, {1,4,2,1,1,2}, {1,4,2,2,1,1},
    {2,4,1,2,1,1}, {2,2,1,1,1,4}, {4,1,3,1,1,1}, {2,4,1,1,1,2}, {1,3,4,1,1,1},
    {1,1,1,2,4,2}, {1,2,1,1,4,2}, {1,2,1,2,4,1}, {1,1,4,2,1,2}, {1,2,4,1,1,2},
    {1,2,4,2,1,1}, {4,1,1,2,1,2}, {4,2,1,1,1,2}, {4,2,1,2,1,1}, {2,1,2,1,4,1},
    {2,1,4,1,2,1}, {4,1,2,1,2,1}, {1,1,1,1,4,3}, {1,1,1,3,4,1}, {1,3,1,1,4,1},
    {1,1,4,1,1,3}, {1,1,4,3,1,1}, {4,1,1,1,1,3}, {4,1,1,3,1,1}, {1,1,3,1,4,1},
    {1,1,4,1,3,1}, {3,1,1,1,4,1}, {4,1,1,1,3,1}, {2,1,1,4,1,2}, {2,1,1,2,1,4},
    {2,1,1,2,3,2}
}};

int match_code128_symbol(const RunSegment* r, double& unit_out) noexcept {
    double sum = 0.0;
    for (int i = 0; i < 6; ++i) sum += r[i].length;
    if (sum <= 1.0) return -1;
    const double u = sum / 11.0;

    int best_code = -1;
    double best_err = 0.55; // max relative total L1 error
    for (int code = 0; code < 106; ++code) {
        double err = 0.0;
        double max_ind = 0.0;
        for (int i = 0; i < 6; ++i) {
            const double norm = r[i].length / u;
            const double diff = std::abs(norm - static_cast<double>(kCode128Patterns[static_cast<std::size_t>(code)][static_cast<std::size_t>(i)]));
            err += diff;
            if (diff > max_ind) max_ind = diff;
        }
        if (max_ind < 0.45 && (err / 11.0) < best_err) {
            best_err = err / 11.0;
            best_code = code;
        }
    }
    unit_out = u;
    return best_code;
}

bool is_code128_stop(const RunSegment* r, double u) noexcept {
    static constexpr int kStop[7] = {2, 3, 3, 1, 1, 1, 2};
    double err = 0.0;
    for (int i = 0; i < 7; ++i) {
        const double diff = std::abs(r[i].length / u - static_cast<double>(kStop[i]));
        if (diff > 0.5) return false;
        err += diff;
    }
    return (err / 13.0) < 0.35;
}

bool try_decode_code128(
    const std::vector<RunSegment>& runs,
    std::string& out_text,
    double& x_min_out,
    double& x_max_out) {

    const std::size_t n = runs.size();
    if (n < 25) return false;

    for (std::size_t i = 0; i + 19 <= n; ++i) {
        if (!runs[i].is_black) continue;
        double u0 = 0.0;
        const int start_code = match_code128_symbol(&runs[i], u0);
        if (start_code < 103 || start_code > 105) continue;

        // Quiet zone check before start bar
        if (i > 0 && runs[i - 1].length < 2.0 * u0) continue;

        std::vector<int> codes;
        codes.push_back(start_code);
        std::size_t pos = i + 6;
        bool found_stop = false;
        double end_x = 0.0;

        while (pos + 7 <= n) {
            if (is_code128_stop(&runs[pos], u0)) {
                found_stop = true;
                end_x = runs[pos + 6].x_end;
                break;
            }
            if (pos + 6 > n) break;
            double u_cur = 0.0;
            const int c = match_code128_symbol(&runs[pos], u_cur);
            if (c < 0 || c >= 103) break;
            if (std::abs(u_cur - u0) > 0.35 * u0) break;
            codes.push_back(c);
            pos += 6;
        }
        if (!found_stop || codes.size() < 3) continue;

        // Verify mod-103 checksum (last code before Stop is checksum)
        const int check_val = codes.back();
        int sum = codes[0];
        for (std::size_t k = 1; k + 1 < codes.size(); ++k) {
            sum += static_cast<int>(k) * codes[k];
        }
        if ((sum % 103) != check_val) continue;

        // Interpret payload codes
        int subset = (start_code == 103) ? 0 : (start_code == 104 ? 1 : 2); // 0=A, 1=B, 2=C
        bool shift_next = false;
        std::string text;
        for (std::size_t k = 1; k + 1 < codes.size(); ++k) {
            const int c = codes[k];
            const int active = shift_next ? (subset == 0 ? 1 : 0) : subset;
            shift_next = false;

            if (active == 2) {
                if (c < 100) {
                    text.push_back(static_cast<char>('0' + (c / 10)));
                    text.push_back(static_cast<char>('0' + (c % 10)));
                } else if (c == 100) {
                    subset = 1;
                } else if (c == 101) {
                    subset = 0;
                }
            } else if (active == 1) {
                if (c < 95) {
                    text.push_back(static_cast<char>(c + 32));
                } else if (c == 98) {
                    shift_next = true;
                } else if (c == 99) {
                    subset = 2;
                } else if (c == 101) {
                    subset = 0;
                }
            } else { // subset A
                if (c < 64) {
                    text.push_back(static_cast<char>(c + 32));
                } else if (c < 96) {
                    text.push_back(static_cast<char>(c - 64));
                } else if (c == 98) {
                    shift_next = true;
                } else if (c == 99) {
                    subset = 2;
                } else if (c == 100) {
                    subset = 1;
                }
            }
        }
        if (!text.empty()) {
            out_text = std::move(text);
            x_min_out = runs[i].x_start;
            x_max_out = end_x;
            return true;
        }
    }
    return false;
}

// ---------- Code-39 ----------
struct Code39Entry {
    char ch;
    std::uint16_t mask;
};

constexpr std::array<Code39Entry, 44> kCode39Table{{
    {'0', 0x034}, {'1', 0x121}, {'2', 0x061}, {'3', 0x160}, {'4', 0x031},
    {'5', 0x130}, {'6', 0x070}, {'7', 0x025}, {'8', 0x124}, {'9', 0x064},
    {'A', 0x109}, {'B', 0x049}, {'C', 0x148}, {'D', 0x019}, {'E', 0x118},
    {'F', 0x058}, {'G', 0x00D}, {'H', 0x10C}, {'I', 0x04C}, {'J', 0x01C},
    {'K', 0x103}, {'L', 0x043}, {'M', 0x142}, {'N', 0x013}, {'O', 0x112},
    {'P', 0x052}, {'Q', 0x007}, {'R', 0x106}, {'S', 0x046}, {'T', 0x016},
    {'U', 0x181}, {'V', 0x0C1}, {'W', 0x1C0}, {'X', 0x091}, {'Y', 0x190},
    {'Z', 0x0D0}, {'-', 0x085}, {'.', 0x184}, {' ', 0x0C4}, {'*', 0x094},
    {'$', 0x0A8}, {'/', 0x0A2}, {'+', 0x08A}, {'%', 0x02A}
}};

char match_code39_char(const RunSegment* r) noexcept {
    double sorted[9];
    for (int i = 0; i < 9; ++i) sorted[i] = r[i].length;
    std::sort(sorted, sorted + 9);
    // 6 narrow elements, 3 wide elements
    const double narrow_max = sorted[5];
    const double wide_min = sorted[6];
    if (wide_min < 1.35 * narrow_max) return '\0';
    const double thresh = 0.5 * (narrow_max + wide_min);

    std::uint16_t mask = 0;
    for (int i = 0; i < 9; ++i) {
        mask = static_cast<std::uint16_t>((mask << 1) | (r[i].length > thresh ? 1u : 0u));
    }
    for (const auto& e : kCode39Table) {
        if (e.mask == mask) return e.ch;
    }
    return '\0';
}

bool try_decode_code39(
    const std::vector<RunSegment>& runs,
    std::string& out_text,
    double& x_min_out,
    double& x_max_out) {

    const std::size_t n = runs.size();
    if (n < 29) return false;

    for (std::size_t i = 0; i + 29 <= n; ++i) {
        if (!runs[i].is_black) continue;
        if (match_code39_char(&runs[i]) != '*') continue;

        double total_start = 0.0;
        for (int k = 0; k < 9; ++k) total_start += runs[i + static_cast<std::size_t>(k)].length;
        // 6 narrow + 3 wide (~2.5*n) => total ~ 12..15 * narrow
        const double narrow_est = total_start / 13.5;

        if (i > 0 && runs[i - 1].length < 1.5 * narrow_est) continue;

        std::string text;
        std::size_t pos = i + 9;
        bool closed = false;
        double end_x = 0.0;

        while (pos + 10 <= n) {
            if (runs[pos].is_black) break; // inter-char gap must be white
            if (runs[pos].length > 3.5 * narrow_est) break;
            pos += 1;
            if (pos + 9 > n) break;
            const char ch = match_code39_char(&runs[pos]);
            if (ch == '\0') break;
            if (ch == '*') {
                closed = true;
                end_x = runs[pos + 8].x_end;
                break;
            }
            text.push_back(ch);
            pos += 9;
        }

        if (closed && !text.empty()) {
            out_text = std::move(text);
            x_min_out = runs[i].x_start;
            x_max_out = end_x;
            return true;
        }
    }
    return false;
}

// ---------- EAN-13 ----------
constexpr std::array<std::array<std::uint8_t, 4>, 10> kEanLPatterns{{
    {3, 2, 1, 1}, {2, 2, 2, 1}, {2, 1, 2, 2}, {1, 4, 1, 1}, {1, 1, 3, 2},
    {1, 2, 3, 1}, {1, 1, 1, 4}, {1, 3, 1, 2}, {1, 2, 1, 3}, {3, 1, 1, 2}
}};

int match_ean_digit(const RunSegment* r, double u, bool& is_g_parity) noexcept {
    double sum = r[0].length + r[1].length + r[2].length + r[3].length;
    if (std::abs(sum - 7.0 * u) > 2.2 * u) return -1;
    const double u_local = sum / 7.0;

    int best_d = -1;
    bool best_g = false;
    double best_err = 1.4;
    for (int d = 0; d < 10; ++d) {
        double err_l = 0.0, err_g = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double val = r[k].length / u_local;
            err_l += std::abs(val - static_cast<double>(kEanLPatterns[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)]));
            err_g += std::abs(val - static_cast<double>(kEanLPatterns[static_cast<std::size_t>(d)][static_cast<std::size_t>(3 - k)]));
        }
        if (err_l < best_err) {
            best_err = err_l;
            best_d = d;
            best_g = false;
        }
        if (err_g < best_err) {
            best_err = err_g;
            best_d = d;
            best_g = true;
        }
    }
    is_g_parity = best_g;
    return best_d;
}

bool try_decode_ean13(
    const std::vector<RunSegment>& runs,
    std::string& out_text,
    double& x_min_out,
    double& x_max_out) {

    // Total runs for EAN-13: 3 (L guard) + 24 (L) + 5 (C guard) + 24 (R) + 3 (R guard) = 59
    const std::size_t n = runs.size();
    if (n < 59) return false;

    static constexpr int kFirstDigitParity[10] = {
        0b000000, // 0: LLLLLL
        0b001011, // 1: LLGLGG
        0b001101, // 2: LLGGLG
        0b001110, // 3: LLGGGL
        0b010011, // 4: LGLLGG
        0b011001, // 5: LGGLLG
        0b011100, // 6: LGGGLL
        0b010101, // 7: LGLGLG
        0b010110, // 8: LGLGGL
        0b011010  // 9: LGGLGL
    };

    for (std::size_t i = 0; i + 59 <= n; ++i) {
        if (!runs[i].is_black) continue;

        // Left guard 1:1:1 (B W B)
        const double u = (runs[i].length + runs[i + 1].length + runs[i + 2].length) / 3.0;
        if (u < 1.0) continue;
        if (std::abs(runs[i].length - u) > 0.45 * u ||
            std::abs(runs[i + 1].length - u) > 0.45 * u ||
            std::abs(runs[i + 2].length - u) > 0.45 * u) {
            continue;
        }
        if (i > 0 && runs[i - 1].length < 2.5 * u) continue;

        // Center guard 1:1:1:1:1 at i + 27 .. i + 31
        bool center_ok = true;
        for (int k = 0; k < 5; ++k) {
            if (std::abs(runs[i + 27 + static_cast<std::size_t>(k)].length - u) > 0.55 * u) {
                center_ok = false;
                break;
            }
        }
        if (!center_ok) continue;

        // Right guard 1:1:1 at i + 56 .. i + 58
        bool right_ok = true;
        for (int k = 0; k < 3; ++k) {
            if (std::abs(runs[i + 56 + static_cast<std::size_t>(k)].length - u) > 0.55 * u) {
                right_ok = false;
                break;
            }
        }
        if (!right_ok) continue;

        int digits[13]{};
        int parity_mask = 0;
        bool ok = true;
        for (int d = 0; d < 6; ++d) {
            bool is_g = false;
            const int val = match_ean_digit(&runs[i + 3 + static_cast<std::size_t>(d * 4)], u, is_g);
            if (val < 0) {
                ok = false;
                break;
            }
            digits[d + 1] = val;
            parity_mask = (parity_mask << 1) | (is_g ? 1 : 0);
        }
        if (!ok) continue;

        int first_digit = -1;
        for (int d = 0; d < 10; ++d) {
            if (kFirstDigitParity[d] == parity_mask) {
                first_digit = d;
                break;
            }
        }
        if (first_digit < 0) continue;
        digits[0] = first_digit;

        for (int d = 0; d < 6; ++d) {
            bool is_g = false;
            const int val = match_ean_digit(&runs[i + 32 + static_cast<std::size_t>(d * 4)], u, is_g);
            if (val < 0 || is_g) {
                ok = false;
                break;
            }
            digits[d + 7] = val;
        }
        if (!ok) continue;

        // Mod-10 checksum
        int sum = 0;
        for (int d = 0; d < 12; ++d) {
            sum += digits[d] * ((d % 2 == 0) ? 1 : 3);
        }
        const int check = (10 - (sum % 10)) % 10;
        if (check != digits[12]) continue;

        out_text.clear();
        for (int d = 0; d < 13; ++d) {
            out_text.push_back(static_cast<char>('0' + digits[d]));
        }
        x_min_out = runs[i].x_start;
        x_max_out = runs[i + 58].x_end;
        return true;
    }
    return false;
}

bool decode_scanline_any(
    const double* row_ptr,
    std::size_t width,
    std::string& symbology,
    std::string& text,
    double& x_min_out,
    double& x_max_out) {

    auto runs = extract_scanline_runs(row_ptr, width);
    if (runs.size() < 20) return false;

    auto try_all = [&](const std::vector<RunSegment>& r_vec, bool reversed) -> bool {
        double xmin = 0.0, xmax = 0.0;
        if (try_decode_code128(r_vec, text, xmin, xmax)) {
            symbology = "CODE128";
            x_min_out = reversed ? (static_cast<double>(width) - xmax) : xmin;
            x_max_out = reversed ? (static_cast<double>(width) - xmin) : xmax;
            return true;
        }
        if (try_decode_ean13(r_vec, text, xmin, xmax)) {
            symbology = "EAN13";
            x_min_out = reversed ? (static_cast<double>(width) - xmax) : xmin;
            x_max_out = reversed ? (static_cast<double>(width) - xmin) : xmax;
            return true;
        }
        if (try_decode_code39(r_vec, text, xmin, xmax)) {
            symbology = "CODE39";
            x_min_out = reversed ? (static_cast<double>(width) - xmax) : xmin;
            x_max_out = reversed ? (static_cast<double>(width) - xmin) : xmax;
            return true;
        }
        return false;
    };

    if (try_all(runs, false)) return true;

    std::vector<RunSegment> rev_runs;
    rev_runs.reserve(runs.size());
    for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
        rev_runs.push_back(RunSegment{
            it->is_black,
            it->length,
            static_cast<double>(width) - it->x_end,
            static_cast<double>(width) - it->x_start
        });
    }
    return try_all(rev_runs, true);
}

struct BarcodeRegion {
    int y_min;
    int x_min;
    int y_max;
    int x_max;
};

std::vector<BarcodeRegion> localize_barcode_regions(
    const double* img, std::size_t h, std::size_t w) {

    const std::size_t hw = h * w;
    std::vector<double> score(hw, 0.0);
    const int hi = static_cast<int>(h);
    const int wi = static_cast<int>(w);

    for (int y = 0; y < hi; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(hi - 1, y + 1);
        for (int x = 0; x < wi; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(wi - 1, x + 1);
            const double dx = std::abs(
                img[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(xp)] -
                img[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(xm)]);
            const double dy = std::abs(
                img[static_cast<std::size_t>(yp) * w + static_cast<std::size_t>(x)] -
                img[static_cast<std::size_t>(ym) * w + static_cast<std::size_t>(x)]);
            score[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] = std::max(0.0, dx - dy);
        }
    }

    // Integral image box smooth (radius ry=4, rx=10)
    std::vector<double> integ((h + 1) * (w + 1), 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        double rs = 0.0;
        for (std::size_t x = 0; x < w; ++x) {
            rs += score[y * w + x];
            integ[(y + 1) * (w + 1) + (x + 1)] = integ[y * (w + 1) + (x + 1)] + rs;
        }
    }

    std::vector<double> smooth(hw, 0.0);
    double max_sm = 0.0;
    const int ry = std::clamp(hi / 20, 2, 8);
    const int rx = std::clamp(wi / 14, 16, 28);
    for (int y = 0; y < hi; ++y) {
        const int y0 = std::max(0, y - ry);
        const int y1 = std::min(hi - 1, y + ry);
        for (int x = 0; x < wi; ++x) {
            const int x0 = std::max(0, x - rx);
            const int x1 = std::min(wi - 1, x + rx);
            const double s =
                integ[static_cast<std::size_t>(y1 + 1) * (w + 1) + static_cast<std::size_t>(x1 + 1)] -
                integ[static_cast<std::size_t>(y0) * (w + 1) + static_cast<std::size_t>(x1 + 1)] -
                integ[static_cast<std::size_t>(y1 + 1) * (w + 1) + static_cast<std::size_t>(x0)] +
                integ[static_cast<std::size_t>(y0) * (w + 1) + static_cast<std::size_t>(x0)];
            const double mean = s / static_cast<double>((y1 - y0 + 1) * (x1 - x0 + 1));
            smooth[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] = mean;
            if (mean > max_sm) max_sm = mean;
        }
    }

    std::vector<BarcodeRegion> regions;
    if (max_sm <= 1e-6) return regions;

    const double thr = 0.3 * max_sm;
    std::vector<std::uint8_t> mask(hw, 0);
    for (std::size_t i = 0; i < hw; ++i) {
        if (smooth[i] >= thr) mask[i] = 1;
    }

    // BFS connected components
    std::vector<std::uint8_t> vis(hw, 0);
    std::vector<int> q_y, q_x;
    for (int y = 0; y < hi; ++y) {
        for (int x = 0; x < wi; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);
            if (!mask[idx] || vis[idx]) continue;

            q_y.clear();
            q_x.clear();
            q_y.push_back(y);
            q_x.push_back(x);
            vis[idx] = 1;
            int min_y = y, max_y = y, min_x = x, max_x = x;

            for (std::size_t qi = 0; qi < q_y.size(); ++qi) {
                const int cy = q_y[qi];
                const int cx = q_x[qi];
                min_y = std::min(min_y, cy);
                max_y = std::max(max_y, cy);
                min_x = std::min(min_x, cx);
                max_x = std::max(max_x, cx);

                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = cy + dy;
                    if (ny < 0 || ny >= hi) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = cx + dx;
                        if (nx < 0 || nx >= wi) continue;
                        const std::size_t nidx = static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
                        if (mask[nidx] && !vis[nidx]) {
                            vis[nidx] = 1;
                            q_y.push_back(ny);
                            q_x.push_back(nx);
                        }
                    }
                }
            }
            if ((max_x - min_x + 1) >= 30 && (max_y - min_y + 1) >= 4) {
                regions.push_back(BarcodeRegion{
                    std::max(0, min_y - 2),
                    std::max(0, min_x - rx),
                    std::min(hi - 1, max_y + 2),
                    std::min(wi - 1, max_x + rx)
                });
            }
        }
    }
    return regions;
}

} // namespace

std::vector<BarcodeDetection> detect_barcodes(
    const double* image,
    std::size_t height,
    std::size_t width) {

    if (!image) {
        throw std::invalid_argument("detect_barcodes: image must not be null");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("detect_barcodes: image dimensions must be positive");
    }

    auto regions = localize_barcode_regions(image, height, width);
    if (regions.empty()) {
        regions.push_back(BarcodeRegion{
            0, 0, static_cast<int>(height) - 1, static_cast<int>(width) - 1});
    }

    std::vector<BarcodeDetection> results;
    std::vector<double> scanline;

    for (const auto& reg : regions) {
        const std::size_t rw = static_cast<std::size_t>(reg.x_max - reg.x_min + 1);
        if (rw < 30) continue;

        scanline.resize(rw);
        const int rh = reg.y_max - reg.y_min + 1;
        const int n_probes = std::min(rh, 9);

        bool decoded = false;
        std::string best_sym, best_txt;
        double best_xmin = 0.0, best_xmax = 0.0;

        for (int p = 0; p < n_probes; ++p) {
            const int y = reg.y_min + ((p + 1) * rh) / (n_probes + 1);
            const double* src = image + static_cast<std::size_t>(y) * width + static_cast<std::size_t>(reg.x_min);
            for (std::size_t x = 0; x < rw; ++x) scanline[x] = src[x];

            std::string sym, txt;
            double xmin = 0.0, xmax = 0.0;
            if (decode_scanline_any(scanline.data(), rw, sym, txt, xmin, xmax)) {
                decoded = true;
                best_sym = std::move(sym);
                best_txt = std::move(txt);
                best_xmin = static_cast<double>(reg.x_min) + xmin;
                best_xmax = static_cast<double>(reg.x_min) + xmax;
                break;
            }
        }

        if (decoded) {
            const std::int64_t bx0 = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor(best_xmin)), 0, static_cast<std::int64_t>(width - 1));
            const std::int64_t bx1 = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::ceil(best_xmax)), 0, static_cast<std::int64_t>(width - 1));
            bool dup = false;
            for (const auto& prev : results) {
                if (prev.symbology == best_sym && prev.text == best_txt &&
                    std::abs(prev.bbox[0] - reg.y_min) <= 10 &&
                    std::abs(prev.bbox[1] - bx0) <= 20) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                results.push_back(BarcodeDetection{
                    std::move(best_sym),
                    std::move(best_txt),
                    {reg.y_min, bx0, reg.y_max, bx1}
                });
            }
        }
    }

    return results;
}

} // namespace slimcv
