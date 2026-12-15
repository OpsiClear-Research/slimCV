#include "slimcv/warp_vectorize.hpp"
#include "slimcv/remap.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

// ============================================================================
// PixelType Read / Write Helpers
// ============================================================================

double read_pixel_as_double(const void* data, PixelType type, std::size_t idx) {
    switch (type) {
        case PixelType::boolean:
        case PixelType::uint8:
            return static_cast<double>(static_cast<const std::uint8_t*>(data)[idx]);
        case PixelType::int8:
            return static_cast<double>(static_cast<const std::int8_t*>(data)[idx]);
        case PixelType::uint16:
            return static_cast<double>(static_cast<const std::uint16_t*>(data)[idx]);
        case PixelType::int16:
            return static_cast<double>(static_cast<const std::int16_t*>(data)[idx]);
        case PixelType::uint32:
            return static_cast<double>(static_cast<const std::uint32_t*>(data)[idx]);
        case PixelType::int32:
            return static_cast<double>(static_cast<const std::int32_t*>(data)[idx]);
        case PixelType::uint64:
            return static_cast<double>(static_cast<const std::uint64_t*>(data)[idx]);
        case PixelType::int64:
            return static_cast<double>(static_cast<const std::int64_t*>(data)[idx]);
        case PixelType::float32:
            return static_cast<double>(static_cast<const float*>(data)[idx]);
        case PixelType::float64:
            return static_cast<const double*>(data)[idx];
    }
    throw std::invalid_argument("Unsupported PixelType");
}

template <typename IntT>
IntT round_clamp_int(double v) {
    const double lo = static_cast<double>(std::numeric_limits<IntT>::min());
    const double hi = static_cast<double>(std::numeric_limits<IntT>::max());
    if (!std::isfinite(v)) {
        return IntT{0};
    }
    const double c = std::clamp(std::round(v), lo, hi);
    return static_cast<IntT>(c);
}

void write_double_to_pixel(void* data, PixelType type, std::size_t idx, double v) {
    switch (type) {
        case PixelType::boolean:
            static_cast<std::uint8_t*>(data)[idx] = (v >= 0.5) ? std::uint8_t{1} : std::uint8_t{0};
            return;
        case PixelType::uint8:
            static_cast<std::uint8_t*>(data)[idx] = round_clamp_int<std::uint8_t>(v);
            return;
        case PixelType::int8:
            static_cast<std::int8_t*>(data)[idx] = round_clamp_int<std::int8_t>(v);
            return;
        case PixelType::uint16:
            static_cast<std::uint16_t*>(data)[idx] = round_clamp_int<std::uint16_t>(v);
            return;
        case PixelType::int16:
            static_cast<std::int16_t*>(data)[idx] = round_clamp_int<std::int16_t>(v);
            return;
        case PixelType::uint32:
            static_cast<std::uint32_t*>(data)[idx] = round_clamp_int<std::uint32_t>(v);
            return;
        case PixelType::int32:
            static_cast<std::int32_t*>(data)[idx] = round_clamp_int<std::int32_t>(v);
            return;
        case PixelType::uint64: {
            const double hi = 18446744073709549568.0; // largest double < 2^64
            const double c = std::isfinite(v) ? std::clamp(std::round(v), 0.0, hi) : 0.0;
            static_cast<std::uint64_t*>(data)[idx] = static_cast<std::uint64_t>(c);
            return;
        }
        case PixelType::int64: {
            const double lo = -9223372036854775808.0;
            const double hi = 9223372036854774784.0;
            const double c = std::isfinite(v) ? std::clamp(std::round(v), lo, hi) : 0.0;
            static_cast<std::int64_t*>(data)[idx] = static_cast<std::int64_t>(c);
            return;
        }
        case PixelType::float32:
            static_cast<float*>(data)[idx] = static_cast<float>(v);
            return;
        case PixelType::float64:
            static_cast<double*>(data)[idx] = v;
            return;
    }
    throw std::invalid_argument("Unsupported PixelType");
}

// ============================================================================
// 1. Seam Carving Helpers
// ============================================================================

constexpr double kProtectEnergy = 1.0e9;
constexpr double kRemoveEnergy = -1.0e6;

double pixel_diff_l1(
    const std::vector<double>& img,
    std::size_t w,
    std::size_t ch,
    std::size_t r0,
    std::size_t c0,
    std::size_t r1,
    std::size_t c1) noexcept {
    const double* p0 = img.data() + (r0 * w + c0) * ch;
    const double* p1 = img.data() + (r1 * w + c1) * ch;
    double sum = 0.0;
    for (std::size_t k = 0; k < ch; ++k) {
        sum += std::abs(p0[k] - p1[k]);
    }
    return sum / static_cast<double>(ch);
}

std::vector<std::size_t> find_vertical_seam(
    const std::vector<double>& img,
    std::size_t h,
    std::size_t w,
    std::size_t ch,
    SeamEnergyMode mode,
    const std::vector<std::uint8_t>* protect_mask,
    const std::vector<std::uint8_t>* remove_mask) {
    std::vector<double> dp(h * w, 0.0);
    std::vector<std::int32_t> parent(h * w, -1);

    auto bias_at = [&](std::size_t idx) noexcept -> double {
        double b = 0.0;
        if (protect_mask && (*protect_mask)[idx] != 0) {
            b += kProtectEnergy;
        }
        if (remove_mask && (*remove_mask)[idx] != 0) {
            b += kRemoveEnergy;
        }
        return b;
    };

    if (mode == SeamEnergyMode::forward) {
        // Row 0
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t cl = (c > 0) ? (c - 1) : 0;
            const std::size_t cr = (c + 1 < w) ? (c + 1) : (w - 1);
            dp[c] = bias_at(c) + pixel_diff_l1(img, w, ch, 0, cl, 0, cr);
        }
        // Rows 1 .. h - 1
        for (std::size_t r = 1; r < h; ++r) {
            const std::size_t row_off = r * w;
            const std::size_t prev_off = (r - 1) * w;
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t cl = (c > 0) ? (c - 1) : 0;
                const std::size_t cr = (c + 1 < w) ? (c + 1) : (w - 1);
                const double cu = pixel_diff_l1(img, w, ch, r, cl, r, cr);

                double best = dp[prev_off + c] + cu;
                std::int32_t best_c = static_cast<std::int32_t>(c);

                if (c > 0) {
                    const double cand =
                        dp[prev_off + c - 1] + cu + pixel_diff_l1(img, w, ch, r - 1, c, r, c - 1);
                    if (cand < best) {
                        best = cand;
                        best_c = static_cast<std::int32_t>(c - 1);
                    }
                }
                if (c + 1 < w) {
                    const double cand =
                        dp[prev_off + c + 1] + cu + pixel_diff_l1(img, w, ch, r - 1, c, r, c + 1);
                    if (cand < best) {
                        best = cand;
                        best_c = static_cast<std::int32_t>(c + 1);
                    }
                }
                dp[row_off + c] = bias_at(row_off + c) + best;
                parent[row_off + c] = best_c;
            }
        }
    } else {
        // Backward gradient energy
        std::vector<double> e(h * w, 0.0);
        for (std::size_t r = 0; r < h; ++r) {
            const std::size_t ru = (r > 0) ? (r - 1) : 0;
            const std::size_t rd = (r + 1 < h) ? (r + 1) : (h - 1);
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t cl = (c > 0) ? (c - 1) : 0;
                const std::size_t cr = (c + 1 < w) ? (c + 1) : (w - 1);
                const double gx = pixel_diff_l1(img, w, ch, r, cl, r, cr);
                const double gy = pixel_diff_l1(img, w, ch, ru, c, rd, c);
                e[r * w + c] = gx + gy + bias_at(r * w + c);
            }
        }
        for (std::size_t c = 0; c < w; ++c) {
            dp[c] = e[c];
        }
        for (std::size_t r = 1; r < h; ++r) {
            const std::size_t row_off = r * w;
            const std::size_t prev_off = (r - 1) * w;
            for (std::size_t c = 0; c < w; ++c) {
                double best = dp[prev_off + c];
                std::int32_t best_c = static_cast<std::int32_t>(c);
                if (c > 0 && dp[prev_off + c - 1] < best) {
                    best = dp[prev_off + c - 1];
                    best_c = static_cast<std::int32_t>(c - 1);
                }
                if (c + 1 < w && dp[prev_off + c + 1] < best) {
                    best = dp[prev_off + c + 1];
                    best_c = static_cast<std::int32_t>(c + 1);
                }
                dp[row_off + c] = e[row_off + c] + best;
                parent[row_off + c] = best_c;
            }
        }
    }

    std::size_t end_c = 0;
    double best_total = dp[(h - 1) * w];
    for (std::size_t c = 1; c < w; ++c) {
        if (dp[(h - 1) * w + c] < best_total) {
            best_total = dp[(h - 1) * w + c];
            end_c = c;
        }
    }

    std::vector<std::size_t> seam(h, 0);
    std::int32_t cur_c = static_cast<std::int32_t>(end_c);
    for (std::size_t r = h; r-- > 0;) {
        seam[r] = static_cast<std::size_t>(cur_c);
        cur_c = parent[r * w + static_cast<std::size_t>(cur_c)];
    }
    return seam;
}

void remove_vertical_seam_inplace(
    std::vector<double>& img,
    std::size_t h,
    std::size_t& w,
    std::size_t ch,
    const std::vector<std::size_t>& seam,
    std::vector<std::uint8_t>* protect_mask,
    std::vector<std::uint8_t>* remove_mask,
    std::vector<std::size_t>* orig_cols) {
    const std::size_t nw = w - 1;
    for (std::size_t r = 0; r < h; ++r) {
        const std::size_t drop_c = seam[r];
        double* dst_img = img.data() + r * nw * ch;
        const double* src_img = img.data() + r * w * ch;
        if (drop_c > 0) {
            std::memmove(dst_img, src_img, drop_c * ch * sizeof(double));
        }
        if (drop_c + 1 < w) {
            std::memmove(
                dst_img + drop_c * ch,
                src_img + (drop_c + 1) * ch,
                (w - drop_c - 1) * ch * sizeof(double));
        }
        if (protect_mask) {
            std::uint8_t* dst_p = protect_mask->data() + r * nw;
            const std::uint8_t* src_p = protect_mask->data() + r * w;
            if (drop_c > 0) {
                std::memmove(dst_p, src_p, drop_c);
            }
            if (drop_c + 1 < w) {
                std::memmove(dst_p + drop_c, src_p + drop_c + 1, w - drop_c - 1);
            }
        }
        if (remove_mask) {
            std::uint8_t* dst_r = remove_mask->data() + r * nw;
            const std::uint8_t* src_r = remove_mask->data() + r * w;
            if (drop_c > 0) {
                std::memmove(dst_r, src_r, drop_c);
            }
            if (drop_c + 1 < w) {
                std::memmove(dst_r + drop_c, src_r + drop_c + 1, w - drop_c - 1);
            }
        }
        if (orig_cols) {
            std::size_t* dst_o = orig_cols->data() + r * nw;
            const std::size_t* src_o = orig_cols->data() + r * w;
            if (drop_c > 0) {
                std::memmove(dst_o, src_o, drop_c * sizeof(std::size_t));
            }
            if (drop_c + 1 < w) {
                std::memmove(dst_o + drop_c, src_o + drop_c + 1, (w - drop_c - 1) * sizeof(std::size_t));
            }
        }
    }
    w = nw;
    img.resize(h * w * ch);
    if (protect_mask) protect_mask->resize(h * w);
    if (remove_mask) remove_mask->resize(h * w);
    if (orig_cols) orig_cols->resize(h * w);
}

void carve_width(
    std::vector<double>& img,
    std::size_t h,
    std::size_t& w,
    std::size_t ch,
    std::size_t target_w,
    SeamEnergyMode mode,
    std::vector<std::uint8_t>* protect_mask,
    std::vector<std::uint8_t>* remove_mask) {
    while (w > target_w) {
        const auto seam = find_vertical_seam(img, h, w, ch, mode, protect_mask, remove_mask);
        remove_vertical_seam_inplace(img, h, w, ch, seam, protect_mask, remove_mask, nullptr);
    }
    while (w < target_w) {
        // Multi-seam insertion pass (never collapse to duplicating 1 seam).
        const std::size_t rem = target_w - w;
        const std::size_t batch = std::min(rem, (w > 1) ? (w - 1) : std::size_t{1});

        std::vector<double> work_img = img;
        std::vector<std::uint8_t> work_pm;
        std::vector<std::uint8_t>* work_pm_ptr = nullptr;
        if (protect_mask) {
            work_pm = *protect_mask;
            work_pm_ptr = &work_pm;
        }
        std::size_t work_w = w;
        std::vector<std::size_t> orig_cols(h * w);
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                orig_cols[r * w + c] = c;
            }
        }

        std::vector<std::vector<std::size_t>> inserted(h);
        for (std::size_t r = 0; r < h; ++r) {
            inserted[r].reserve(batch);
        }
        for (std::size_t s = 0; s < batch; ++s) {
            const auto seam = find_vertical_seam(
                work_img, h, work_w, ch, mode, work_pm_ptr, nullptr);
            for (std::size_t r = 0; r < h; ++r) {
                inserted[r].push_back(orig_cols[r * work_w + seam[r]]);
            }
            remove_vertical_seam_inplace(
                work_img, h, work_w, ch, seam, work_pm_ptr, nullptr, &orig_cols);
        }

        const std::size_t nw = w + batch;
        std::vector<double> next_img(h * nw * ch);
        std::vector<std::uint8_t> next_pm;
        std::vector<std::uint8_t> next_rm;
        if (protect_mask) next_pm.assign(h * nw, 0);
        if (remove_mask) next_rm.assign(h * nw, 0);

        for (std::size_t r = 0; r < h; ++r) {
            auto& cols = inserted[r];
            std::sort(cols.begin(), cols.end());
            std::size_t ins_idx = 0;
            std::size_t out_c = 0;
            for (std::size_t c = 0; c < w; ++c) {
                const double* src_px = img.data() + (r * w + c) * ch;
                double* dst_px = next_img.data() + (r * nw + out_c) * ch;
                std::memcpy(dst_px, src_px, ch * sizeof(double));
                if (protect_mask) next_pm[r * nw + out_c] = (*protect_mask)[r * w + c];
                if (remove_mask) next_rm[r * nw + out_c] = (*remove_mask)[r * w + c];
                ++out_c;

                while (ins_idx < cols.size() && cols[ins_idx] == c) {
                    const std::size_t c_nbr = (c + 1 < w) ? (c + 1) : (c > 0 ? c - 1 : 0);
                    const double* nbr_px = img.data() + (r * w + c_nbr) * ch;
                    double* syn_px = next_img.data() + (r * nw + out_c) * ch;
                    for (std::size_t k = 0; k < ch; ++k) {
                        syn_px[k] = 0.5 * (src_px[k] + nbr_px[k]);
                    }
                    if (protect_mask) next_pm[r * nw + out_c] = (*protect_mask)[r * w + c];
                    if (remove_mask) next_rm[r * nw + out_c] = 0;
                    ++out_c;
                    ++ins_idx;
                }
            }
        }
        img.swap(next_img);
        if (protect_mask) protect_mask->swap(next_pm);
        if (remove_mask) remove_mask->swap(next_rm);
        w = nw;
    }
}

void transpose_image(
    const std::vector<double>& src,
    std::size_t h,
    std::size_t w,
    std::size_t ch,
    std::vector<double>& dst) {
    dst.resize(w * h * ch);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            std::memcpy(
                dst.data() + (c * h + r) * ch,
                src.data() + (r * w + c) * ch,
                ch * sizeof(double));
        }
    }
}

void transpose_mask(
    const std::vector<std::uint8_t>& src,
    std::size_t h,
    std::size_t w,
    std::vector<std::uint8_t>& dst) {
    dst.resize(w * h);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            dst[c * h + r] = src[r * w + c];
        }
    }
}

// ============================================================================
// 2. Moving Least Squares (Schaefer, McPhail, Warren 2006)
// ============================================================================

struct MlsEvalPoint {
    double x = 0.0;
    double y = 0.0;
};

MlsEvalPoint evaluate_mls(
    double vx,
    double vy,
    const double* p_pts,
    const double* q_pts,
    std::size_t k,
    MlsMode mode,
    double alpha) {
    if (k == 1) {
        return {vx - p_pts[0] + q_pts[0], vy - p_pts[1] + q_pts[1]};
    }

    double sum_w = 0.0;
    double p_star_x = 0.0;
    double p_star_y = 0.0;
    double q_star_x = 0.0;
    double q_star_y = 0.0;

    // Fast stack storage for common K <= 64, heap fallback otherwise
    std::array<double, 64> w_stack{};
    std::vector<double> w_heap;
    double* w_buf = w_stack.data();
    if (k > w_stack.size()) {
        w_heap.resize(k);
        w_buf = w_heap.data();
    }

    for (std::size_t i = 0; i < k; ++i) {
        const double dx = p_pts[2 * i + 0] - vx;
        const double dy = p_pts[2 * i + 1] - vy;
        const double d2 = dx * dx + dy * dy;
        if (d2 <= 1.0e-24) {
            return {q_pts[2 * i + 0], q_pts[2 * i + 1]};
        }
        const double w = (alpha == 1.0) ? (1.0 / d2) : std::pow(d2, -alpha);
        w_buf[i] = w;
        sum_w += w;
        p_star_x += w * p_pts[2 * i + 0];
        p_star_y += w * p_pts[2 * i + 1];
        q_star_x += w * q_pts[2 * i + 0];
        q_star_y += w * q_pts[2 * i + 1];
    }

    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        return {vx, vy};
    }

    const double inv_w = 1.0 / sum_w;
    p_star_x *= inv_w;
    p_star_y *= inv_w;
    q_star_x *= inv_w;
    q_star_y *= inv_w;

    const double dvx = vx - p_star_x;
    const double dvy = vy - p_star_y;

    if (mode == MlsMode::affine) {
        double pxx = 0.0, pxy = 0.0, pyy = 0.0;
        double bxx = 0.0, bxy = 0.0, byx = 0.0, byy = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double w = w_buf[i];
            const double phx = p_pts[2 * i + 0] - p_star_x;
            const double phy = p_pts[2 * i + 1] - p_star_y;
            const double qhx = q_pts[2 * i + 0] - q_star_x;
            const double qhy = q_pts[2 * i + 1] - q_star_y;
            pxx += w * phx * phx;
            pxy += w * phx * phy;
            pyy += w * phy * phy;
            bxx += w * qhx * phx;
            bxy += w * qhx * phy;
            byx += w * qhy * phx;
            byy += w * qhy * phy;
        }
        const double det = pxx * pyy - pxy * pxy;
        const double trace = pxx + pyy;
        if (det > 1.0e-12 * trace * trace) {
            const double inv_det = 1.0 / det;
            const double ixx = pyy * inv_det;
            const double ixy = -pxy * inv_det;
            const double iyy = pxx * inv_det;
            const double axx = bxx * ixx + bxy * ixy;
            const double axy = bxx * ixy + bxy * iyy;
            const double ayx = byx * ixx + byy * ixy;
            const double ayy = byx * ixy + byy * iyy;
            return {
                q_star_x + axx * dvx + axy * dvy,
                q_star_y + ayx * dvx + ayy * dvy
            };
        }
        // Rank-deficient (e.g., K == 2 or collinear points): fall through to similarity
        mode = MlsMode::similarity;
    }

    double mu_s = 0.0;
    double sx = 0.0;
    double sy = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const double w = w_buf[i];
        const double phx = p_pts[2 * i + 0] - p_star_x;
        const double phy = p_pts[2 * i + 1] - p_star_y;
        const double qhx = q_pts[2 * i + 0] - q_star_x;
        const double qhy = q_pts[2 * i + 1] - q_star_y;
        mu_s += w * (phx * phx + phy * phy);
        // p_hat . q_hat and (p_hat)^perp . q_hat where (x, y)^perp = (-y, x)
        sx += w * (phx * qhx + phy * qhy);
        sy += w * (-phy * qhx + phx * qhy);
    }

    if (mode == MlsMode::similarity) {
        if (mu_s <= 1.0e-24) {
            return {q_star_x + dvx, q_star_y + dvy};
        }
        const double a = sx / mu_s;
        const double b = sy / mu_s;
        return {
            q_star_x + a * dvx - b * dvy,
            q_star_y + b * dvx + a * dvy
        };
    }

    // MlsMode::rigid
    const double mu_r = std::hypot(sx, sy);
    if (mu_r <= 1.0e-24) {
        return {q_star_x + dvx, q_star_y + dvy};
    }
    const double c = sx / mu_r;
    const double s = sy / mu_r;
    return {
        q_star_x + c * dvx - s * dvy,
        q_star_y + s * dvx + c * dvy
    };
}

// ============================================================================
// 3. Potrace-Inspired Contour Vectorization to Cubic Beziers
// ============================================================================

struct Pt2D {
    double x = 0.0;
    double y = 0.0;
};

struct IntPt2 {
    std::int32_t x = 0;
    std::int32_t y = 0;
};

inline Pt2D operator+(Pt2D a, Pt2D b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Pt2D operator-(Pt2D a, Pt2D b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Pt2D operator*(double s, Pt2D a) noexcept { return {s * a.x, s * a.y}; }
inline double dot2(Pt2D a, Pt2D b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross2(Pt2D a, Pt2D b) noexcept { return a.x * b.y - a.y * b.x; }

inline std::int64_t cross_i64(std::int64_t ax, std::int64_t ay, std::int64_t bx, std::int64_t by) noexcept {
    return ax * by - ay * bx;
}

struct GridLoop {
    std::vector<IntPt2> pts;
    std::int64_t signed_area2 = 0; // > 0 outer (CW in screen y-down), < 0 hole
};

std::vector<GridLoop> extract_grid_loops(
    const std::uint8_t* mask,
    std::size_t h,
    std::size_t w,
    std::size_t turdsize) {
    auto is_fg = [&](std::int64_t r, std::int64_t c) noexcept -> bool {
        if (r < 0 || c < 0 || static_cast<std::size_t>(r) >= h || static_cast<std::size_t>(c) >= w) {
            return false;
        }
        return mask[static_cast<std::size_t>(r) * w + static_cast<std::size_t>(c)] != 0;
    };

    const std::size_t gw = w + 1;
    const std::size_t gh = h + 1;
    // Direction bits: 0=+x (1,0), 1=+y (0,1), 2=-x (-1,0), 3=-y (0,-1)
    std::vector<std::uint8_t> out_edges(gh * gw, 0);

    for (std::size_t gy = 0; gy < gh; ++gy) {
        const auto y = static_cast<std::int64_t>(gy);
        for (std::size_t gx = 0; gx < gw; ++gx) {
            const auto x = static_cast<std::int64_t>(gx);
            std::uint8_t bits = 0;
            // +x: fg = (y, x), bg = (y-1, x)
            if (is_fg(y, x) && !is_fg(y - 1, x)) bits |= 1U;
            // +y: fg = (y, x-1), bg = (y, x)
            if (is_fg(y, x - 1) && !is_fg(y, x)) bits |= 2U;
            // -x: fg = (y-1, x-1), bg = (y, x-1)
            if (is_fg(y - 1, x - 1) && !is_fg(y, x - 1)) bits |= 4U;
            // -y: fg = (y-1, x), bg = (y-1, x-1)
            if (is_fg(y - 1, x) && !is_fg(y - 1, x - 1)) bits |= 8U;
            out_edges[gy * gw + gx] = bits;
        }
    }

    constexpr std::int32_t kDx[4]{1, 0, -1, 0};
    constexpr std::int32_t kDy[4]{0, 1, 0, -1};

    std::vector<GridLoop> loops;
    for (std::size_t sy = 0; sy < gh; ++sy) {
        for (std::size_t sx = 0; sx < gw; ++sx) {
            while (out_edges[sy * gw + sx] != 0) {
                int start_dir = 0;
                for (int d = 0; d < 4; ++d) {
                    if (out_edges[sy * gw + sx] & static_cast<std::uint8_t>(1U << d)) {
                        start_dir = d;
                        break;
                    }
                }

                std::vector<IntPt2> pts;
                std::int32_t x = static_cast<std::int32_t>(sx);
                std::int32_t y = static_cast<std::int32_t>(sy);
                int dir = start_dir;

                const std::size_t max_steps = 4 * h * w + 16;
                for (std::size_t step = 0; step < max_steps; ++step) {
                    const std::size_t v_idx = static_cast<std::size_t>(y) * gw + static_cast<std::size_t>(x);
                    out_edges[v_idx] &= static_cast<std::uint8_t>(~(1U << dir));
                    pts.push_back({x, y});
                    x += kDx[dir];
                    y += kDy[dir];
                    if (x == static_cast<std::int32_t>(sx) && y == static_cast<std::int32_t>(sy)) {
                        break;
                    }
                    const std::uint8_t avail =
                        out_edges[static_cast<std::size_t>(y) * gw + static_cast<std::size_t>(x)];
                    // Prefer right turn (keeping 4-connected foreground regions disjoint),
                    // then straight, then left, then back.
                    const int prefs[4]{
                        (dir + 1) & 3,
                        dir,
                        (dir + 3) & 3,
                        (dir + 2) & 3
                    };
                    int next_dir = -1;
                    for (int cand : prefs) {
                        if (avail & static_cast<std::uint8_t>(1U << cand)) {
                            next_dir = cand;
                            break;
                        }
                    }
                    if (next_dir < 0) {
                        break;
                    }
                    dir = next_dir;
                }

                if (pts.size() >= 4) {
                    std::int64_t area2 = 0;
                    const std::size_t n = pts.size();
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t j = (i + 1) % n;
                        area2 += static_cast<std::int64_t>(pts[i].x) * pts[j].y -
                                 static_cast<std::int64_t>(pts[j].x) * pts[i].y;
                    }
                    const std::int64_t abs_area2 = (area2 < 0) ? -area2 : area2;
                    if (abs_area2 >= static_cast<std::int64_t>(2 * turdsize) && abs_area2 > 0) {
                        loops.push_back({std::move(pts), area2});
                    }
                }
            }
        }
    }
    return loops;
}

struct PathSums {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> xx;
    std::vector<double> xy;
    std::vector<double> yy;
    std::size_t n = 0;
};

PathSums build_path_sums(const std::vector<IntPt2>& pts) {
    const std::size_t n = pts.size();
    PathSums s;
    s.n = n;
    // Duplicate path to 2*n for O(1) wrap-around range queries
    s.x.assign(2 * n + 1, 0.0);
    s.y.assign(2 * n + 1, 0.0);
    s.xx.assign(2 * n + 1, 0.0);
    s.xy.assign(2 * n + 1, 0.0);
    s.yy.assign(2 * n + 1, 0.0);

    const double x0 = static_cast<double>(pts[0].x);
    const double y0 = static_cast<double>(pts[0].y);
    for (std::size_t i = 0; i < 2 * n; ++i) {
        const double px = static_cast<double>(pts[i % n].x) - x0;
        const double py = static_cast<double>(pts[i % n].y) - y0;
        s.x[i + 1] = s.x[i] + px;
        s.y[i + 1] = s.y[i] + py;
        s.xx[i + 1] = s.xx[i] + px * px;
        s.xy[i + 1] = s.xy[i] + px * py;
        s.yy[i + 1] = s.yy[i] + py * py;
    }
    return s;
}

double segment_penalty3(const std::vector<IntPt2>& pts, const PathSums& s, std::size_t i, std::size_t j_unwrapped) {
    const std::size_t n = s.n;
    const std::size_t count = j_unwrapped - i + 1;
    if (count <= 2) {
        return 0.0;
    }
    const auto& p0 = pts[i % n];
    const auto& p1 = pts[j_unwrapped % n];
    const double dx = static_cast<double>(p1.x - p0.x);
    const double dy = static_cast<double>(p1.y - p0.y);
    const double len2 = dx * dx + dy * dy;
    if (len2 <= 1.0e-12) {
        return 1.0e6;
    }

    const double x0 = static_cast<double>(pts[0].x);
    const double y0 = static_cast<double>(pts[0].y);
    const double px = static_cast<double>(p0.x) - x0;
    const double py = static_cast<double>(p0.y) - y0;

    const double sx = s.x[j_unwrapped + 1] - s.x[i] - static_cast<double>(count) * px;
    const double sy = s.y[j_unwrapped + 1] - s.y[i] - static_cast<double>(count) * py;
    const double sxx = s.xx[j_unwrapped + 1] - s.xx[i] - 2.0 * px * (s.x[j_unwrapped + 1] - s.x[i]) +
                       static_cast<double>(count) * px * px;
    const double sxy = s.xy[j_unwrapped + 1] - s.xy[i] - px * (s.y[j_unwrapped + 1] - s.y[i]) -
                       py * (s.x[j_unwrapped + 1] - s.x[i]) + static_cast<double>(count) * px * py;
    const double syy = s.yy[j_unwrapped + 1] - s.yy[i] - 2.0 * py * (s.y[j_unwrapped + 1] - s.y[i]) +
                       static_cast<double>(count) * py * py;

    // Sum of squared perpendicular distances from line p0->p1:
    // sum (dx * (y - y0) - dy * (x - x0))^2 / len2
    const double sum_sq =
        (dx * dx * syy - 2.0 * dx * dy * sxy + dy * dy * sxx) / len2;
    (void)sx;
    (void)sy;
    return std::sqrt(std::max(0.0, sum_sq / static_cast<double>(count)));
}

std::vector<std::size_t> compute_lon(const std::vector<IntPt2>& pts) {
    const std::size_t n = pts.size();
    std::vector<std::size_t> lon(n, 1);

    for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t dir_mask = 0;
        bool has_cone = false;
        std::int64_t clo_x = 0, clo_y = 0;
        std::int64_t chi_x = 0, chi_y = 0;
        std::size_t max_len = 1;

        for (std::size_t step = 1; step + 1 < n; ++step) {
            const auto& prev = pts[(i + step - 1) % n];
            const auto& cur = pts[(i + step) % n];
            const std::int32_t sx = cur.x - prev.x;
            const std::int32_t sy = cur.y - prev.y;
            if (sx > 0) dir_mask |= 1U;
            else if (sx < 0) dir_mask |= 2U;
            else if (sy > 0) dir_mask |= 4U;
            else dir_mask |= 8U;

            if (dir_mask == 15U) {
                break;
            }

            const std::int64_t dx = static_cast<std::int64_t>(cur.x) - pts[i].x;
            const std::int64_t dy = static_cast<std::int64_t>(cur.y) - pts[i].y;
            if (dx == 0 && dy == 0) {
                break;
            }

            // Scaled by 2: square around 2*d is [2*dx - 1, 2*dx + 1] x [2*dy - 1, 2*dy + 1]
            const std::int64_t cx[4]{2 * dx - 1, 2 * dx + 1, 2 * dx + 1, 2 * dx - 1};
            const std::int64_t cy[4]{2 * dy - 1, 2 * dy - 1, 2 * dy + 1, 2 * dy + 1};

            int lo_idx = 0;
            int hi_idx = 0;
            for (int c = 1; c < 4; ++c) {
                if (cross_i64(cx[c], cy[c], cx[lo_idx], cy[lo_idx]) > 0) {
                    lo_idx = c;
                }
                if (cross_i64(cx[hi_idx], cy[hi_idx], cx[c], cy[c]) > 0) {
                    hi_idx = c;
                }
            }
            const std::int64_t lo_x = cx[lo_idx], lo_y = cy[lo_idx];
            const std::int64_t hi_x = cx[hi_idx], hi_y = cy[hi_idx];

            if (!has_cone) {
                clo_x = lo_x;
                clo_y = lo_y;
                chi_x = hi_x;
                chi_y = hi_y;
                has_cone = true;
            } else {
                if (cross_i64(clo_x, clo_y, hi_x, hi_y) < 0 ||
                    cross_i64(lo_x, lo_y, chi_x, chi_y) < 0) {
                    break;
                }
                if (cross_i64(clo_x, clo_y, lo_x, lo_y) > 0) {
                    clo_x = lo_x;
                    clo_y = lo_y;
                }
                if (cross_i64(hi_x, hi_y, chi_x, chi_y) > 0) {
                    chi_x = hi_x;
                    chi_y = hi_y;
                }
            }
            max_len = step;
        }
        lon[i] = std::max<std::size_t>(1, max_len);
    }
    return lon;
}

std::vector<std::size_t> best_cyclic_polygon(
    const std::vector<IntPt2>& pts,
    const PathSums& sums,
    const std::vector<std::size_t>& lon) {
    const std::size_t n = pts.size();
    // Try starting vertices in [0, min(lon[0], n - 1)] (since every cyclic partition
    // must hit at least one vertex reachable from 0).
    const std::size_t try_limit = std::min<std::size_t>(lon[0] + 1, n);

    std::size_t best_m = std::numeric_limits<std::size_t>::max();
    double best_pen = std::numeric_limits<double>::infinity();
    std::vector<std::size_t> best_poly;

    std::vector<std::size_t> dp_len(n + 1);
    std::vector<double> dp_pen(n + 1);
    std::vector<std::size_t> dp_prev(n + 1);

    for (std::size_t start = 0; start < try_limit; ++start) {
        std::fill(dp_len.begin(), dp_len.end(), std::numeric_limits<std::size_t>::max());
        std::fill(dp_pen.begin(), dp_pen.end(), std::numeric_limits<double>::infinity());
        std::fill(dp_prev.begin(), dp_prev.end(), 0);
        dp_len[0] = 0;
        dp_pen[0] = 0.0;

        for (std::size_t u = 0; u < n; ++u) {
            if (dp_len[u] == std::numeric_limits<std::size_t>::max()) {
                continue;
            }
            const std::size_t idx = (start + u) % n;
            const std::size_t max_step = std::min(lon[idx], n - u);
            for (std::size_t step = 1; step <= max_step; ++step) {
                const std::size_t v = u + step;
                const std::size_t cand_len = dp_len[u] + 1;
                if (v == n && cand_len < 3) {
                    continue;
                }
                if (cand_len > dp_len[v]) {
                    continue;
                }
                const double seg_pen = segment_penalty3(pts, sums, start + u, start + v);
                const double cand_pen = dp_pen[u] + seg_pen;
                if (cand_len < dp_len[v] || cand_pen < dp_pen[v]) {
                    dp_len[v] = cand_len;
                    dp_pen[v] = cand_pen;
                    dp_prev[v] = u;
                }
            }
        }

        if (dp_len[n] < best_m || (dp_len[n] == best_m && dp_pen[n] < best_pen)) {
            best_m = dp_len[n];
            best_pen = dp_pen[n];
            best_poly.clear();
            std::size_t cur = n;
            while (cur > 0) {
                const std::size_t prev = dp_prev[cur];
                best_poly.push_back((start + prev) % n);
                cur = prev;
            }
            std::reverse(best_poly.begin(), best_poly.end());
        }
    }

    if (best_poly.size() < 3) {
        // Fallback: keep all vertices
        best_poly.resize(n);
        std::iota(best_poly.begin(), best_poly.end(), std::size_t{0});
    }
    return best_poly;
}

struct LineFit {
    Pt2D point;
    Pt2D dir; // unit direction
};

LineFit fit_line_range(
    const std::vector<IntPt2>& pts,
    const PathSums& sums,
    std::size_t idx_a,
    std::size_t idx_b) {
    const std::size_t n = pts.size();
    const std::size_t j = (idx_b >= idx_a) ? idx_b : (idx_b + n);
    const std::size_t count = j - idx_a + 1;

    const double x0 = static_cast<double>(pts[0].x);
    const double y0 = static_cast<double>(pts[0].y);
    const double sx = sums.x[j + 1] - sums.x[idx_a];
    const double sy = sums.y[j + 1] - sums.y[idx_a];
    const double mx = sx / static_cast<double>(count);
    const double my = sy / static_cast<double>(count);

    const double cxx = (sums.xx[j + 1] - sums.xx[idx_a]) / static_cast<double>(count) - mx * mx;
    const double cxy = (sums.xy[j + 1] - sums.xy[idx_a]) / static_cast<double>(count) - mx * my;
    const double cyy = (sums.yy[j + 1] - sums.yy[idx_a]) / static_cast<double>(count) - my * my;

    // Principal eigenvector of 2x2 symmetric covariance matrix
    const double diff = cxx - cyy;
    const double disc = std::hypot(diff, 2.0 * cxy);
    double vx = 0.0, vy = 0.0;
    if (disc > 1.0e-12) {
        if (diff >= 0.0) {
            vx = diff + disc;
            vy = 2.0 * cxy;
        } else {
            vx = 2.0 * cxy;
            vy = -diff + disc;
        }
        const double l = std::hypot(vx, vy);
        vx /= l;
        vy /= l;
    } else {
        vx = static_cast<double>(pts[idx_b % n].x - pts[idx_a % n].x);
        vy = static_cast<double>(pts[idx_b % n].y - pts[idx_a % n].y);
        const double l = std::hypot(vx, vy);
        if (l > 0.0) {
            vx /= l;
            vy /= l;
        } else {
            vx = 1.0;
            vy = 0.0;
        }
    }

    // Orient dir consistently with pts[idx_a] -> pts[idx_b]
    const double d_ab_x = static_cast<double>(pts[idx_b % n].x - pts[idx_a % n].x);
    const double d_ab_y = static_cast<double>(pts[idx_b % n].y - pts[idx_a % n].y);
    if (vx * d_ab_x + vy * d_ab_y < 0.0) {
        vx = -vx;
        vy = -vy;
    }

    // Clamp line normal offset to the 0.5-pixel L_inf corridor of all vertices in [idx_a, idx_b]
    const double nx = -vy;
    const double ny = vx;
    const double r_inf = 0.5 * (std::abs(vx) + std::abs(vy));
    double s_min = std::numeric_limits<double>::infinity();
    double s_max = -std::numeric_limits<double>::infinity();
    for (std::size_t k = idx_a; k <= j; ++k) {
        const auto& pk = pts[k % n];
        const double sk = static_cast<double>(pk.x) * nx + static_cast<double>(pk.y) * ny;
        s_min = std::min(s_min, sk);
        s_max = std::max(s_max, sk);
    }
    const double lo_s = s_max - r_inf;
    const double hi_s = s_min + r_inf;
    double px_out = x0 + mx;
    double py_out = y0 + my;
    const double cur_s = px_out * nx + py_out * ny;
    double target_s = cur_s;
    if (lo_s <= hi_s) {
        target_s = std::clamp(cur_s, lo_s, hi_s);
    } else {
        target_s = 0.5 * (lo_s + hi_s);
    }
    px_out += (target_s - cur_s) * nx;
    py_out += (target_s - cur_s) * ny;

    return {{px_out, py_out}, {vx, vy}};
}

std::vector<Pt2D> adjust_polygon_vertices(
    const std::vector<IntPt2>& pts,
    const PathSums& sums,
    const std::vector<std::size_t>& poly) {
    const std::size_t m = poly.size();
    std::vector<LineFit> lines(m);
    for (std::size_t k = 0; k < m; ++k) {
        lines[k] = fit_line_range(pts, sums, poly[k], poly[(k + 1) % m]);
    }

    std::vector<Pt2D> adjusted(m);
    for (std::size_t k = 0; k < m; ++k) {
        const LineFit& l0 = lines[(k + m - 1) % m];
        const LineFit& l1 = lines[k];
        const Pt2D base{
            static_cast<double>(pts[poly[k]].x),
            static_cast<double>(pts[poly[k]].y)
        };

        const double denom = cross2(l0.dir, l1.dir);
        Pt2D corner = base;
        if (std::abs(denom) > 1.0e-6) {
            const Pt2D diff = l1.point - l0.point;
            const double t = cross2(diff, l1.dir) / denom;
            const Pt2D cand = l0.point + t * l0.dir;
            if (std::abs(cand.x - base.x) <= 0.5 && std::abs(cand.y - base.y) <= 0.5) {
                corner = cand;
            } else {
                // Clamp along line or clamp to [-0.5, 0.5]^2 box around grid vertex
                corner.x = std::clamp(cand.x, base.x - 0.5, base.x + 0.5);
                corner.y = std::clamp(cand.y, base.y - 0.5, base.y + 0.5);
            }
        }
        // Shift by (-0.5, -0.5) so pixel (r, c) is centered at (c, r)
        adjusted[k] = {corner.x - 0.5, corner.y - 0.5};
    }
    return adjusted;
}

inline Pt2D eval_cubic_bezier(Pt2D p0, Pt2D p1, Pt2D p2, Pt2D p3, double t) noexcept {
    const double u = 1.0 - t;
    const double b0 = u * u * u;
    const double b1 = 3.0 * u * u * t;
    const double b2 = 3.0 * u * t * t;
    const double b3 = t * t * t;
    return {
        b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
        b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y
    };
}

inline double point_to_segment_dist(Pt2D p, Pt2D a, Pt2D b) noexcept {
    const Pt2D ab = b - a;
    const double l2 = dot2(ab, ab);
    if (l2 <= 1.0e-18) {
        return std::hypot(p.x - a.x, p.y - a.y);
    }
    const double t = std::clamp(dot2(p - a, ab) / l2, 0.0, 1.0);
    const Pt2D proj = a + t * ab;
    return std::hypot(p.x - proj.x, p.y - proj.y);
}

struct CubicSeg {
    Pt2D p0, p1, p2, p3;
};

bool try_merge_smooth_arc(
    const std::vector<Pt2D>& verts,
    const std::vector<Pt2D>& mids,
    const std::vector<CubicSeg>& elem_segs,
    std::size_t i,
    std::size_t j,
    double opttolerance,
    CubicSeg& merged,
    double& out_penalty) {
    const std::size_t m = verts.size();
    if (j <= i + 1) {
        return false;
    }

    const Pt2D p0 = mids[i % m];
    const Pt2D p3 = mids[j % m];
    const Pt2D t0_raw = verts[(i + 1) % m] - p0;
    const Pt2D t1_raw = p3 - verts[j % m];
    const double l0 = std::hypot(t0_raw.x, t0_raw.y);
    const double l1 = std::hypot(t1_raw.x, t1_raw.y);
    if (l0 <= 1.0e-12 || l1 <= 1.0e-12) {
        return false;
    }
    const Pt2D t0{(1.0 / l0) * t0_raw.x, (1.0 / l0) * t0_raw.y};
    const Pt2D t1{(1.0 / l1) * t1_raw.x, (1.0 / l1) * t1_raw.y};

    // Check consistent convexity and total turning angle < 175 deg
    const double chord_len = std::hypot(p3.x - p0.x, p3.y - p0.y);
    if (chord_len <= 1.0e-12) {
        return false;
    }
    const double main_turn = cross2(t0, t1);
    if (std::abs(main_turn) <= 1.0e-6) {
        return false;
    }
    const int expected_sign = (main_turn > 0.0) ? 1 : -1;
    double sum_angle = 0.0;
    for (std::size_t k = i + 1; k <= j; ++k) {
        const Pt2D a = verts[(k + m - 1) % m];
        const Pt2D b = verts[k % m];
        const Pt2D c = verts[(k + 1) % m];
        const Pt2D e0 = b - a;
        const Pt2D e1 = c - b;
        const double cr = cross2(e0, e1);
        if (cr * static_cast<double>(expected_sign) < -1.0e-12) {
            return false;
        }
        const double ang = std::atan2(std::abs(cr), dot2(e0, e1));
        sum_angle += ang;
    }
    if (sum_angle > 3.05) { // ~175 degrees
        return false;
    }

    // Intersect rays p0 + s * t0 and p3 - u * t1
    const double denom = cross2(t0, t1);
    const Pt2D diff = p3 - p0;
    const double s_ray = cross2(diff, t1) / denom;
    const double u_ray = -cross2(diff, t0) / denom;
    if (s_ray <= 1.0e-6 || u_ray <= 1.0e-6) {
        return false;
    }
    const Pt2D q = p0 + s_ray * t0;

    // Fit scalar handle ratio along p0->q and p3->q to match midpoint of sub-arc
    const std::vector<Pt2D> samples = [&]() {
        std::vector<Pt2D> pts_s;
        for (std::size_t k = i + 1; k <= j; ++k) {
            const CubicSeg& seg = elem_segs[k % m];
            pts_s.push_back(eval_cubic_bezier(seg.p0, seg.p1, seg.p2, seg.p3, 0.25));
            pts_s.push_back(eval_cubic_bezier(seg.p0, seg.p1, seg.p2, seg.p3, 0.5));
            pts_s.push_back(eval_cubic_bezier(seg.p0, seg.p1, seg.p2, seg.p3, 0.75));
            if (k < j) {
                pts_s.push_back(seg.p3);
            }
        }
        return pts_s;
    }();

    // Closed-form least-squares fit of (alpha0, alpha1) where
    // p1 = p0 + alpha0 * (q - p0), p2 = p3 + alpha1 * (q - p3)
    const Pt2D v0 = q - p0;
    const Pt2D v1 = q - p3;
    double a00 = 0.0, a01 = 0.0, a11 = 0.0, rhs0 = 0.0, rhs1 = 0.0;
    const std::size_t ns = samples.size();
    for (std::size_t idx = 0; idx < ns; ++idx) {
        const double t = static_cast<double>(idx + 1) / static_cast<double>(ns + 1);
        const double u = 1.0 - t;
        const double w1 = 3.0 * u * u * t;
        const double w2 = 3.0 * u * t * t;
        const Pt2D base = (u * u * u + w1) * p0 + (t * t * t + w2) * p3;
        const Pt2D target = samples[idx] - base;
        const Pt2D c0 = w1 * v0;
        const Pt2D c1 = w2 * v1;
        a00 += dot2(c0, c0);
        a01 += dot2(c0, c1);
        a11 += dot2(c1, c1);
        rhs0 += dot2(c0, target);
        rhs1 += dot2(c1, target);
    }
    const double det = a00 * a11 - a01 * a01;
    double alpha0 = 0.55;
    double alpha1 = 0.55;
    if (det > 1.0e-12 * (a00 + a11) * (a00 + a11)) {
        alpha0 = (rhs0 * a11 - rhs1 * a01) / det;
        alpha1 = (a00 * rhs1 - a01 * rhs0) / det;
    }
    if (alpha0 <= 0.05 || alpha0 >= 1.25 || alpha1 <= 0.05 || alpha1 >= 1.25) {
        return false;
    }

    const Pt2D p1 = p0 + alpha0 * v0;
    const Pt2D p2 = p3 + alpha1 * v1;

    // Sample candidate merged cubic and measure max distance to samples
    constexpr int kEvalSamples = 24;
    std::array<Pt2D, kEvalSamples + 1> curve{};
    for (int e = 0; e <= kEvalSamples; ++e) {
        curve[static_cast<std::size_t>(e)] =
            eval_cubic_bezier(p0, p1, p2, p3, static_cast<double>(e) / static_cast<double>(kEvalSamples));
    }

    double max_err = 0.0;
    double sq_err = 0.0;
    for (const Pt2D& sp : samples) {
        double dmin = std::numeric_limits<double>::infinity();
        for (int e = 0; e < kEvalSamples; ++e) {
            dmin = std::min(
                dmin,
                point_to_segment_dist(
                    sp, curve[static_cast<std::size_t>(e)], curve[static_cast<std::size_t>(e + 1)]));
        }
        max_err = std::max(max_err, dmin);
        sq_err += dmin * dmin;
    }

    if (max_err > opttolerance) {
        return false;
    }

    merged = {p0, p1, p2, p3};
    out_penalty = std::sqrt(sq_err / static_cast<double>(std::max<std::size_t>(1, ns)));
    return true;
}

BezierContour vectorize_loop_to_bezier(
    const GridLoop& loop,
    double alphamax,
    double opttolerance) {
    const PathSums sums = build_path_sums(loop.pts);
    const auto lon = compute_lon(loop.pts);
    const auto poly_idx = best_cyclic_polygon(loop.pts, sums, lon);
    const auto verts = adjust_polygon_vertices(loop.pts, sums, poly_idx);

    const std::size_t m = verts.size();
    std::vector<Pt2D> mids(m);
    for (std::size_t k = 0; k < m; ++k) {
        mids[k] = 0.5 * (verts[k] + verts[(k + 1) % m]);
    }

    std::vector<bool> is_corner(m, false);
    std::vector<CubicSeg> elem_segs(m);
    for (std::size_t k = 0; k < m; ++k) {
        const Pt2D m_prev = mids[(k + m - 1) % m];
        const Pt2D p_cur = verts[k];
        const Pt2D m_cur = mids[k];
        const Pt2D u = m_cur - m_prev;
        const double l1_u = std::abs(u.x) + std::abs(u.y);
        double alpha = 0.0;
        if (l1_u > 1.0e-12) {
            const double dd = std::abs(cross2(u, p_cur - m_prev)) / l1_u;
            if (dd > 0.5) {
                alpha = (4.0 / 3.0) * (dd - 0.5) / dd;
            }
        }
        if (alpha > alphamax) {
            is_corner[k] = true;
        } else {
            alpha = std::max(0.55, alpha);
            const Pt2D a = (1.0 - alpha) * m_prev + alpha * p_cur;
            const Pt2D b = (1.0 - alpha) * m_cur + alpha * p_cur;
            elem_segs[k] = {m_prev, a, b, m_cur};
        }
    }

    auto make_line_seg = [](Pt2D a, Pt2D b) noexcept -> CubicSeg {
        return {
            a,
            a + (1.0 / 3.0) * (b - a),
            a + (2.0 / 3.0) * (b - a),
            b
        };
    };

    std::vector<CubicSeg> out_segs;
    bool any_corner = false;
    std::size_t first_corner = 0;
    for (std::size_t k = 0; k < m; ++k) {
        if (is_corner[k]) {
            any_corner = true;
            first_corner = k;
            break;
        }
    }

    auto emit_smooth_run = [&](std::size_t start_mid, std::size_t count) {
        // Smooth vertices are start_mid + 1 .. start_mid + count
        // Segment k in [1..count] is elem_segs[(start_mid + k) % m]
        if (count == 0) {
            return;
        }
        if (count == 1 || opttolerance <= 0.0) {
            for (std::size_t k = 1; k <= count; ++k) {
                out_segs.push_back(elem_segs[(start_mid + k) % m]);
            }
            return;
        }

        std::vector<std::size_t> dp_len(count + 1, std::numeric_limits<std::size_t>::max());
        std::vector<double> dp_pen(count + 1, std::numeric_limits<double>::infinity());
        std::vector<std::size_t> dp_prev(count + 1, 0);
        std::vector<CubicSeg> dp_seg(count + 1);
        dp_len[0] = 0;
        dp_pen[0] = 0.0;

        for (std::size_t i = 0; i < count; ++i) {
            if (dp_len[i] == std::numeric_limits<std::size_t>::max()) {
                continue;
            }
            // Single elementary segment
            if (dp_len[i] + 1 < dp_len[i + 1] ||
                (dp_len[i] + 1 == dp_len[i + 1] && dp_pen[i] < dp_pen[i + 1])) {
                dp_len[i + 1] = dp_len[i] + 1;
                dp_pen[i + 1] = dp_pen[i];
                dp_prev[i + 1] = i;
                dp_seg[i + 1] = elem_segs[(start_mid + i + 1) % m];
            }
            // Merged spans
            for (std::size_t j = i + 2; j <= count; ++j) {
                CubicSeg merged{};
                double pen = 0.0;
                if (!try_merge_smooth_arc(
                        verts, mids, elem_segs, start_mid + i, start_mid + j,
                        opttolerance, merged, pen)) {
                    break;
                }
                const std::size_t cand_len = dp_len[i] + 1;
                const double cand_pen = dp_pen[i] + pen;
                if (cand_len < dp_len[j] || (cand_len == dp_len[j] && cand_pen < dp_pen[j])) {
                    dp_len[j] = cand_len;
                    dp_pen[j] = cand_pen;
                    dp_prev[j] = i;
                    dp_seg[j] = merged;
                }
            }
        }

        std::vector<CubicSeg> run_segs;
        std::size_t cur = count;
        while (cur > 0) {
            run_segs.push_back(dp_seg[cur]);
            cur = dp_prev[cur];
        }
        std::reverse(run_segs.begin(), run_segs.end());
        for (const auto& s : run_segs) {
            out_segs.push_back(s);
        }
    };

    if (!any_corner) {
        emit_smooth_run(m - 1, m);
    } else {
        std::size_t k = 0;
        while (k < m) {
            const std::size_t cur_v = (first_corner + k) % m;
            const std::size_t nxt_v = (first_corner + k + 1) % m;
            // cur_v is guaranteed to be a corner here
            if (is_corner[nxt_v]) {
                // Direct straight edge between two adjacent corners
                out_segs.push_back(make_line_seg(verts[cur_v], verts[nxt_v]));
                ++k;
            } else {
                // Corner cur_v -> midpoint cur_v, then smooth run until next corner
                out_segs.push_back(make_line_seg(verts[cur_v], mids[cur_v]));
                std::size_t smooth_cnt = 0;
                while (k + 1 + smooth_cnt < m &&
                       !is_corner[(first_corner + k + 1 + smooth_cnt) % m]) {
                    ++smooth_cnt;
                }
                emit_smooth_run(cur_v, smooth_cnt);
                const std::size_t last_smooth_mid = (cur_v + smooth_cnt) % m;
                const std::size_t next_corner_v = (cur_v + smooth_cnt + 1) % m;
                out_segs.push_back(make_line_seg(mids[last_smooth_mid], verts[next_corner_v]));
                k += smooth_cnt + 1;
            }
        }
    }

    // Enforce closed-loop invariant P3[i] == P0[(i + 1) % N]
    const std::size_t ns = out_segs.size();
    for (std::size_t i = 0; i < ns; ++i) {
        out_segs[(i + 1) % ns].p0 = out_segs[i].p3;
    }

    BezierContour res;
    res.num_segments = ns;
    res.is_hole = (loop.signed_area2 < 0);
    res.control_points.resize(ns * 8);
    for (std::size_t i = 0; i < ns; ++i) {
        double* dst = res.control_points.data() + i * 8;
        dst[0] = out_segs[i].p0.x;
        dst[1] = out_segs[i].p0.y;
        dst[2] = out_segs[i].p1.x;
        dst[3] = out_segs[i].p1.y;
        dst[4] = out_segs[i].p2.x;
        dst[5] = out_segs[i].p2.y;
        dst[6] = out_segs[i].p3.x;
        dst[7] = out_segs[i].p3.y;
    }
    return res;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

SeamEnergyMode parse_seam_energy_mode(std::string_view mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "forward") return SeamEnergyMode::forward;
    if (key == "backward") return SeamEnergyMode::backward;
    throw std::invalid_argument("energy_mode must be 'forward' or 'backward'");
}

bool seam_carve_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::size_t target_height,
    std::size_t target_width,
    SeamEnergyMode energy_mode,
    const std::uint8_t* protect_mask,
    const std::uint8_t* remove_mask) {
    if (image == nullptr || output == nullptr ||
        height == 0 || width == 0 || channels == 0 ||
        target_height == 0 || target_width == 0) {
        return false;
    }

    if (target_height == height && target_width == width) {
        const std::size_t bytes = height * width * channels * pixel_size(type);
        std::memcpy(output, image, bytes);
        return true;
    }

    const std::size_t n_elem = height * width * channels;
    std::vector<double> buf(n_elem);
    for (std::size_t i = 0; i < n_elem; ++i) {
        buf[i] = read_pixel_as_double(image, type, i);
    }

    std::vector<std::uint8_t> pm;
    std::vector<std::uint8_t>* pm_ptr = nullptr;
    if (protect_mask) {
        pm.assign(protect_mask, protect_mask + height * width);
        pm_ptr = &pm;
    }
    std::vector<std::uint8_t> rm;
    std::vector<std::uint8_t>* rm_ptr = nullptr;
    if (remove_mask) {
        rm.assign(remove_mask, remove_mask + height * width);
        rm_ptr = &rm;
    }

    std::size_t cur_h = height;
    std::size_t cur_w = width;

    if (target_width != cur_w) {
        carve_width(buf, cur_h, cur_w, channels, target_width, energy_mode, pm_ptr, rm_ptr);
    }

    if (target_height != cur_h) {
        std::vector<double> t_buf;
        transpose_image(buf, cur_h, cur_w, channels, t_buf);
        std::vector<std::uint8_t> t_pm;
        std::vector<std::uint8_t>* t_pm_ptr = nullptr;
        if (pm_ptr) {
            transpose_mask(*pm_ptr, cur_h, cur_w, t_pm);
            t_pm_ptr = &t_pm;
        }
        std::vector<std::uint8_t> t_rm;
        std::vector<std::uint8_t>* t_rm_ptr = nullptr;
        if (rm_ptr) {
            transpose_mask(*rm_ptr, cur_h, cur_w, t_rm);
            t_rm_ptr = &t_rm;
        }

        std::size_t th = cur_w;
        std::size_t tw = cur_h;
        carve_width(t_buf, th, tw, channels, target_height, energy_mode, t_pm_ptr, t_rm_ptr);
        transpose_image(t_buf, th, tw, channels, buf);
        cur_h = tw;
        cur_w = th;
    }

    const std::size_t out_elem = cur_h * cur_w * channels;
    for (std::size_t i = 0; i < out_elem; ++i) {
        write_double_to_pixel(output, type, i, buf[i]);
    }
    return true;
}

MlsMode parse_mls_mode(std::string_view mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "affine") return MlsMode::affine;
    if (key == "similarity") return MlsMode::similarity;
    if (key == "rigid") return MlsMode::rigid;
    throw std::invalid_argument("mode must be 'affine', 'similarity', or 'rigid'");
}

bool warp_mls_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double* src_pts,
    const double* dst_pts,
    std::size_t num_pts,
    MlsMode mode,
    double alpha,
    std::size_t grid_step) {
    if (image == nullptr || output == nullptr ||
        src_pts == nullptr || dst_pts == nullptr ||
        height == 0 || width == 0 || channels == 0 ||
        num_pts == 0 || grid_step == 0 ||
        !std::isfinite(alpha) || alpha <= 0.0) {
        return false;
    }
    for (std::size_t i = 0; i < 2 * num_pts; ++i) {
        if (!std::isfinite(src_pts[i]) || !std::isfinite(dst_pts[i])) {
            return false;
        }
    }

    const std::size_t n_px = height * width;
    std::vector<double> map_x(n_px);
    std::vector<double> map_y(n_px);

    if (grid_step == 1) {
        // Direct per-pixel inverse MLS evaluation (dst -> src)
        for (std::size_t y = 0; y < height; ++y) {
            const double vy = static_cast<double>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const MlsEvalPoint p = evaluate_mls(
                    static_cast<double>(x), vy, dst_pts, src_pts, num_pts, mode, alpha);
                map_x[y * width + x] = p.x;
                map_y[y * width + x] = p.y;
            }
        }
    } else {
        const std::size_t gw = (width <= 1) ? 1 : ((width - 1 + grid_step - 1) / grid_step + 1);
        const std::size_t gh = (height <= 1) ? 1 : ((height - 1 + grid_step - 1) / grid_step + 1);
        std::vector<double> gx_map(gh * gw);
        std::vector<double> gy_map(gh * gw);

        for (std::size_t gy = 0; gy < gh; ++gy) {
            const double vy = static_cast<double>(gy * grid_step);
            for (std::size_t gx = 0; gx < gw; ++gx) {
                const MlsEvalPoint p = evaluate_mls(
                    static_cast<double>(gx * grid_step), vy, dst_pts, src_pts, num_pts, mode, alpha);
                gx_map[gy * gw + gx] = p.x;
                gy_map[gy * gw + gx] = p.y;
            }
        }

        const double inv_step = 1.0 / static_cast<double>(grid_step);
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t gy0 = (gh == 1) ? 0 : std::min(y / grid_step, gh - 2);
            const std::size_t gy1 = (gh == 1) ? 0 : (gy0 + 1);
            const double ty = (gh == 1) ? 0.0 : (static_cast<double>(y - gy0 * grid_step) * inv_step);
            const double wy0 = 1.0 - ty;
            const double wy1 = ty;

            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t gx0 = (gw == 1) ? 0 : std::min(x / grid_step, gw - 2);
                const std::size_t gx1 = (gw == 1) ? 0 : (gx0 + 1);
                const double tx = (gw == 1) ? 0.0 : (static_cast<double>(x - gx0 * grid_step) * inv_step);
                const double wx0 = 1.0 - tx;
                const double wx1 = tx;

                const std::size_t i00 = gy0 * gw + gx0;
                const std::size_t i01 = gy0 * gw + gx1;
                const std::size_t i10 = gy1 * gw + gx0;
                const std::size_t i11 = gy1 * gw + gx1;

                map_x[y * width + x] =
                    wy0 * (wx0 * gx_map[i00] + wx1 * gx_map[i01]) +
                    wy1 * (wx0 * gx_map[i10] + wx1 * gx_map[i11]);
                map_y[y * width + x] =
                    wy0 * (wx0 * gy_map[i00] + wx1 * gy_map[i01]) +
                    wy1 * (wx0 * gy_map[i10] + wx1 * gy_map[i11]);
            }
        }
    }

    RemapOptions ropts;
    ropts.order = RemapOrder::linear;
    ropts.border = GaussianBorder::constant;
    ropts.cval = 0.0;
    return remap_2d_into(
        image,
        map_y.data(),
        map_x.data(),
        output,
        type,
        PixelType::float64,
        type,
        height,
        width,
        channels,
        height,
        width,
        ropts);
}

std::vector<BezierContour> trace_contours_bezier(
    const std::uint8_t* mask,
    std::size_t height,
    std::size_t width,
    std::size_t turdsize,
    double alphamax,
    double opttolerance) {
    if (!std::isfinite(alphamax) || alphamax < 0.0) {
        throw std::invalid_argument("alphamax must be finite and non-negative");
    }
    if (!std::isfinite(opttolerance) || opttolerance < 0.0) {
        throw std::invalid_argument("opttolerance must be finite and non-negative");
    }
    if (height == 0 || width == 0) {
        return {};
    }
    if (mask == nullptr) {
        throw std::invalid_argument("mask pointer must not be null");
    }

    const auto loops = extract_grid_loops(mask, height, width, turdsize);
    std::vector<BezierContour> contours;
    contours.reserve(loops.size());
    for (const auto& loop : loops) {
        contours.push_back(vectorize_loop_to_bezier(loop, alphamax, opttolerance));
    }
    return contours;
}

} // namespace slimcv
