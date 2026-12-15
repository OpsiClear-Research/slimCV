#include "slimcv/lsd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kNotDef = -1024.0;

enum PixelState : std::uint8_t {
    kNotUsed = 0,
    kUsed = 1
};

inline std::size_t reflect_index(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - 1 - idx;
    }
    return static_cast<std::size_t>(idx);
}

inline double angle_diff(double a, double b) noexcept {
    double d = a - b;
    while (d <= -kPi) d += kTwoPi;
    while (d > kPi) d -= kTwoPi;
    return std::abs(d);
}

inline double angle_diff_signed(double a, double b) noexcept {
    double d = a - b;
    while (d <= -kPi) d += kTwoPi;
    while (d > kPi) d -= kTwoPi;
    return d;
}

inline bool is_aligned(double angle, double theta, double prec) noexcept {
    if (angle == kNotDef) return false;
    double d = std::abs(theta - angle);
    if (d > kPi) d = kTwoPi - d;
    return d <= prec;
}

std::vector<double> normalize_to_255(const double* image, std::size_t n) {
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = image[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("detect_line_segments: image contains non-finite values");
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    const double scale = (min_v >= -1e-6 && max_v <= 1.0 + 1e-6 && max_v > 0.0) ? 255.0 : 1.0;
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = image[i] * scale;
    }
    return out;
}

void gaussian_subsample(
    const double* src, std::size_t src_h, std::size_t src_w,
    double scale, double sigma_scale,
    std::vector<double>& dst, std::size_t& dst_h, std::size_t& dst_w) {

    const double sigma = (scale < 1.0) ? (sigma_scale / scale) : sigma_scale;
    const double prec = 3.0;
    const int rad = std::max(1, static_cast<int>(std::ceil(sigma * std::sqrt(2.0 * prec * std::log(10.0)))));

    dst_h = static_cast<std::size_t>(std::max<std::ptrdiff_t>(2, static_cast<std::ptrdiff_t>(std::ceil(static_cast<double>(src_h) * scale))));
    dst_w = static_cast<std::size_t>(std::max<std::ptrdiff_t>(2, static_cast<std::ptrdiff_t>(std::ceil(static_cast<double>(src_w) * scale))));

    if (std::abs(scale - 1.0) < 1e-9 && sigma <= 1e-6) {
        dst_h = src_h;
        dst_w = src_w;
        dst.assign(src, src + src_h * src_w);
        return;
    }

    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    std::vector<double> tmp(src_h * dst_w, 0.0);

    // Horizontal pass
    std::vector<int> k_x_start(dst_w);
    std::vector<int> k_x_end(dst_w);
    std::vector<double> weights_x;
    std::vector<std::size_t> w_x_off(dst_w + 1, 0);
    for (std::size_t xc = 0; xc < dst_w; ++xc) {
        const double xs = (static_cast<double>(xc) + 0.5) / scale - 0.5;
        const int c_int = static_cast<int>(std::floor(xs + 0.5));
        const int k0 = c_int - rad;
        const int k1 = c_int + rad;
        k_x_start[xc] = k0;
        k_x_end[xc] = k1;
        double wsum = 0.0;
        const std::size_t base = weights_x.size();
        for (int k = k0; k <= k1; ++k) {
            const double d = static_cast<double>(k) - xs;
            const double w = std::exp(-d * d * inv_2s2);
            weights_x.push_back(w);
            wsum += w;
        }
        const double inv = (wsum > 0.0) ? (1.0 / wsum) : 1.0;
        for (std::size_t idx = base; idx < weights_x.size(); ++idx) {
            weights_x[idx] *= inv;
        }
        w_x_off[xc + 1] = weights_x.size();
    }

    for (std::size_t y = 0; y < src_h; ++y) {
        const double* row_in = src + y * src_w;
        double* row_tmp = tmp.data() + y * dst_w;
        for (std::size_t xc = 0; xc < dst_w; ++xc) {
            double acc = 0.0;
            const int k0 = k_x_start[xc];
            const int k1 = k_x_end[xc];
            std::size_t wi = w_x_off[xc];
            for (int k = k0; k <= k1; ++k, ++wi) {
                acc += row_in[reflect_index(k, src_w)] * weights_x[wi];
            }
            row_tmp[xc] = acc;
        }
    }

    // Vertical pass
    dst.assign(dst_h * dst_w, 0.0);
    std::vector<double> col_weights;
    for (std::size_t yr = 0; yr < dst_h; ++yr) {
        const double ys = (static_cast<double>(yr) + 0.5) / scale - 0.5;
        const int r_int = static_cast<int>(std::floor(ys + 0.5));
        const int k0 = r_int - rad;
        const int k1 = r_int + rad;
        col_weights.resize(static_cast<std::size_t>(k1 - k0 + 1));
        double wsum = 0.0;
        for (int k = k0; k <= k1; ++k) {
            const double d = static_cast<double>(k) - ys;
            const double w = std::exp(-d * d * inv_2s2);
            col_weights[static_cast<std::size_t>(k - k0)] = w;
            wsum += w;
        }
        const double inv = (wsum > 0.0) ? (1.0 / wsum) : 1.0;
        for (double& w : col_weights) w *= inv;

        double* row_out = dst.data() + yr * dst_w;
        for (int k = k0; k <= k1; ++k) {
            const double w = col_weights[static_cast<std::size_t>(k - k0)];
            const double* row_in = tmp.data() + reflect_index(k, src_h) * dst_w;
            for (std::size_t xc = 0; xc < dst_w; ++xc) {
                row_out[xc] += row_in[xc] * w;
            }
        }
    }
}

struct Rect {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    double width = 0.0;
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0;
    double dx = 0.0;
    double dy = 0.0;
    double prec = 0.0;
    double p = 0.0;
};

struct RegPoint {
    int x = 0;
    int y = 0;
    double angle = 0.0;
    double modgrad = 0.0;
};

double log_nfa(int n, int k, double p, double log_nt) {
    if (n <= 0 || k <= 0) return -log_nt;
    if (k > n) k = n;
    if (static_cast<double>(k) <= static_cast<double>(n) * p) return -log_nt;

    const double log_p = std::log(p);
    const double log_1mp = std::log(1.0 - p);
    if (k == n) {
        const double log10_prob = (static_cast<double>(n) * log_p) / std::log(10.0);
        return -log_nt - log10_prob;
    }

    const double lgn1 = std::lgamma(static_cast<double>(n) + 1.0);
    double log_term = lgn1 - std::lgamma(static_cast<double>(k) + 1.0)
                    - std::lgamma(static_cast<double>(n - k) + 1.0)
                    + static_cast<double>(k) * log_p
                    + static_cast<double>(n - k) * log_1mp;

    const double ratio_base = p / (1.0 - p);
    const double max_log_term = log_term;
    double sum_rel = 1.0;
    double cur = 1.0;
    for (int i = k; i < n; ++i) {
        cur *= (static_cast<double>(n - i) / static_cast<double>(i + 1)) * ratio_base;
        sum_rel += cur;
        if (cur < 1e-16 * sum_rel) break;
    }
    const double log_prob = max_log_term + std::log(sum_rel);
    const double log10_prob = log_prob / std::log(10.0);
    return -log_nt - log10_prob;
}

double rect_nfa(
    const Rect& rec,
    const std::vector<double>& angles,
    std::size_t h,
    std::size_t w,
    double log_nt) {

    const double hw = 0.5 * rec.width;
    const std::array<double, 4> cx{
        rec.x1 - rec.dy * hw,
        rec.x2 - rec.dy * hw,
        rec.x2 + rec.dy * hw,
        rec.x1 + rec.dy * hw
    };
    const std::array<double, 4> cy{
        rec.y1 + rec.dx * hw,
        rec.y2 + rec.dx * hw,
        rec.y2 - rec.dx * hw,
        rec.y1 - rec.dx * hw
    };

    const int min_x = std::max(0, static_cast<int>(std::floor(std::min({cx[0], cx[1], cx[2], cx[3]}))));
    const int max_x = std::min(static_cast<int>(w) - 1, static_cast<int>(std::ceil(std::max({cx[0], cx[1], cx[2], cx[3]}))));
    const int min_y = std::max(0, static_cast<int>(std::floor(std::min({cy[0], cy[1], cy[2], cy[3]}))));
    const int max_y = std::min(static_cast<int>(h) - 1, static_cast<int>(std::ceil(std::max({cy[0], cy[1], cy[2], cy[3]}))));

    if (min_x > max_x || min_y > max_y) return -log_nt;

    const double len = std::hypot(rec.x2 - rec.x1, rec.y2 - rec.y1);
    const double half_len = 0.5 * len;
    const double mx = 0.5 * (rec.x1 + rec.x2);
    const double my = 0.5 * (rec.y1 + rec.y2);

    int total_pts = 0;
    int aligned_pts = 0;

    for (int y = min_y; y <= max_y; ++y) {
        const double dy = static_cast<double>(y) - my;
        const std::size_t row_off = static_cast<std::size_t>(y) * w;
        for (int x = min_x; x <= max_x; ++x) {
            const double dx = static_cast<double>(x) - mx;
            const double proj_len = std::abs(dx * rec.dx + dy * rec.dy);
            const double proj_wid = std::abs(-dx * rec.dy + dy * rec.dx);
            if (proj_len <= half_len + 1e-6 && proj_wid <= hw + 1e-6) {
                ++total_pts;
                if (is_aligned(angles[row_off + static_cast<std::size_t>(x)], rec.theta, rec.prec)) {
                    ++aligned_pts;
                }
            }
        }
    }
    return log_nfa(total_pts, aligned_pts, rec.p, log_nt);
}

double get_theta(const std::vector<RegPoint>& reg, double x, double y, double reg_angle, double prec) {
    double ixx = 0.0, ixy = 0.0, iyy = 0.0;
    for (const auto& pt : reg) {
        const double dx = static_cast<double>(pt.x) - x;
        const double dy = static_cast<double>(pt.y) - y;
        ixx += dy * dy * pt.modgrad;
        iyy += dx * dx * pt.modgrad;
        ixy -= dx * dy * pt.modgrad;
    }
    // Eigenvalue of [[ixx, ixy], [ixy, iyy]] corresponding to major axis (smaller eigenvalue)
    const double disc = std::hypot(ixx - iyy, 2.0 * ixy);
    const double lambda = 0.5 * (ixx + iyy - disc);
    double theta = (std::abs(ixx) > std::abs(iyy))
        ? std::atan2(lambda - ixx, ixy)
        : std::atan2(ixy, lambda - iyy);

    if (angle_diff(theta, reg_angle) > prec) {
        theta += kPi;
    }
    while (theta <= -kPi) theta += kTwoPi;
    while (theta > kPi) theta -= kTwoPi;
    return theta;
}

void region2rect(
    const std::vector<RegPoint>& reg,
    double reg_angle,
    double prec,
    double p,
    Rect& rec) {

    double x = 0.0, y = 0.0, sum_w = 0.0;
    for (const auto& pt : reg) {
        x += static_cast<double>(pt.x) * pt.modgrad;
        y += static_cast<double>(pt.y) * pt.modgrad;
        sum_w += pt.modgrad;
    }
    if (sum_w <= 0.0) return;
    x /= sum_w;
    y /= sum_w;

    const double theta = get_theta(reg, x, y, reg_angle, prec);
    const double dx = std::cos(theta);
    const double dy = std::sin(theta);

    double l_min = 0.0, l_max = 0.0, w_min = 0.0, w_max = 0.0;
    for (const auto& pt : reg) {
        const double px = static_cast<double>(pt.x) - x;
        const double py = static_cast<double>(pt.y) - y;
        const double l = px * dx + py * dy;
        const double w = -px * dy + py * dx;
        if (l > l_max) l_max = l;
        if (l < l_min) l_min = l;
        if (w > w_max) w_max = w;
        if (w < w_min) w_min = w;
    }

    rec.x = x;
    rec.y = y;
    rec.theta = theta;
    rec.dx = dx;
    rec.dy = dy;
    rec.x1 = x + l_min * dx;
    rec.y1 = y + l_min * dy;
    rec.x2 = x + l_max * dx;
    rec.y2 = y + l_max * dy;
    rec.width = std::max(1.0, w_max - w_min);
    rec.prec = prec;
    rec.p = p;
}

bool reduce_region_radius(
    std::vector<RegPoint>& reg,
    double& reg_angle,
    double prec,
    double p,
    Rect& rec,
    std::vector<PixelState>& used,
    std::size_t w,
    double density_th) {

    const double density = static_cast<double>(reg.size())
                         / (std::hypot(rec.x2 - rec.x1, rec.y2 - rec.y1) * rec.width);
    if (density >= density_th) return true;

    const double xc = static_cast<double>(reg.front().x);
    const double yc = static_cast<double>(reg.front().y);
    double rad1 = std::hypot(xc - rec.x1, yc - rec.y1);
    double rad2 = std::hypot(xc - rec.x2, yc - rec.y2);
    double rad = std::max(rad1, rad2);

    while (static_cast<double>(reg.size())
           / (std::max(1e-9, std::hypot(rec.x2 - rec.x1, rec.y2 - rec.y1)) * rec.width) < density_th) {
        rad *= 0.75;
        std::size_t write = 0;
        for (std::size_t i = 0; i < reg.size(); ++i) {
            if (std::hypot(static_cast<double>(reg[i].x) - xc,
                           static_cast<double>(reg[i].y) - yc) <= rad) {
                reg[write++] = reg[i];
            } else {
                used[static_cast<std::size_t>(reg[i].y) * w + static_cast<std::size_t>(reg[i].x)] = kNotUsed;
            }
        }
        reg.resize(write);
        if (reg.size() < 2) return false;
        region2rect(reg, reg_angle, prec, p, rec);
    }
    return true;
}

bool refine_region(
    std::vector<RegPoint>& reg,
    double& reg_angle,
    double prec,
    double p,
    Rect& rec,
    const std::vector<double>& angles,
    const std::vector<double>& modgrad,
    std::vector<PixelState>& used,
    std::size_t h,
    std::size_t w,
    double density_th) {

    const double density = static_cast<double>(reg.size())
                         / (std::max(1e-9, std::hypot(rec.x2 - rec.x1, rec.y2 - rec.y1)) * rec.width);
    if (density >= density_th) return true;

    // Estimate angle spread near seed
    const double xc = static_cast<double>(reg.front().x);
    const double yc = static_cast<double>(reg.front().y);
    const double ang_c = reg.front().angle;
    double sum_s = 0.0;
    int cnt = 0;
    for (const auto& pt : reg) {
        if (std::hypot(static_cast<double>(pt.x) - xc, static_cast<double>(pt.y) - yc) < rec.width) {
            const double d = angle_diff_signed(pt.angle, ang_c);
            sum_s += d * d;
            ++cnt;
        }
    }
    double mean_ang = (cnt > 0) ? 2.0 * std::sqrt(sum_s / static_cast<double>(cnt)) : prec;
    if (mean_ang < 0.05) mean_ang = 0.05;

    // Clear used marks & re-grow with stricter tolerance
    for (const auto& pt : reg) {
        used[static_cast<std::size_t>(pt.y) * w + static_cast<std::size_t>(pt.x)] = kNotUsed;
    }

    const int sx = reg.front().x;
    const int sy = reg.front().y;
    reg.clear();
    const std::size_t s_idx = static_cast<std::size_t>(sy) * w + static_cast<std::size_t>(sx);
    used[s_idx] = kUsed;
    reg.push_back({sx, sy, angles[s_idx], modgrad[s_idx]});
    double sumdx = std::cos(angles[s_idx]);
    double sumdy = std::sin(angles[s_idx]);
    reg_angle = angles[s_idx];

    for (std::size_t i = 0; i < reg.size(); ++i) {
        const int cx = reg[i].x;
        const int cy = reg[i].y;
        const int x0 = std::max(0, cx - 1);
        const int x1 = std::min(static_cast<int>(w) - 1, cx + 1);
        const int y0 = std::max(0, cy - 1);
        const int y1 = std::min(static_cast<int>(h) - 1, cy + 1);
        for (int yy = y0; yy <= y1; ++yy) {
            for (int xx = x0; xx <= x1; ++xx) {
                const std::size_t idx = static_cast<std::size_t>(yy) * w + static_cast<std::size_t>(xx);
                if (used[idx] == kNotUsed && is_aligned(angles[idx], reg_angle, mean_ang)) {
                    used[idx] = kUsed;
                    reg.push_back({xx, yy, angles[idx], modgrad[idx]});
                    sumdx += std::cos(angles[idx]);
                    sumdy += std::sin(angles[idx]);
                    reg_angle = std::atan2(sumdy, sumdx);
                }
            }
        }
    }

    if (reg.size() < 2) return false;
    region2rect(reg, reg_angle, prec, p, rec);
    return reduce_region_radius(reg, reg_angle, prec, p, rec, used, w, density_th);
}

double rect_improve(
    Rect& rec,
    const std::vector<double>& angles,
    std::size_t h,
    std::size_t w,
    double log_nt,
    double log_eps) {

    double nfa_val = rect_nfa(rec, angles, h, w, log_nt);
    if (nfa_val > log_eps) return nfa_val;

    Rect r = rec;
    for (int n = 0; n < 5; ++n) {
        r.p *= 0.5;
        r.prec = r.p * kPi;
        const double v = rect_nfa(r, angles, h, w, log_nt);
        if (v > nfa_val) {
            nfa_val = v;
            rec = r;
        }
    }
    if (nfa_val > log_eps) return nfa_val;

    r = rec;
    for (int n = 0; n < 5; ++n) {
        r.width -= 0.5;
        if (r.width < 0.5) break;
        const double v = rect_nfa(r, angles, h, w, log_nt);
        if (v > nfa_val) {
            nfa_val = v;
            rec = r;
        }
    }
    if (nfa_val > log_eps) return nfa_val;

    // Try trimming one side
    r = rec;
    for (int n = 0; n < 5; ++n) {
        r.width -= 0.5;
        if (r.width < 0.5) break;
        r.x1 += -0.25 * r.dy;
        r.y1 += 0.25 * r.dx;
        r.x2 += -0.25 * r.dy;
        r.y2 += 0.25 * r.dx;
        const double v = rect_nfa(r, angles, h, w, log_nt);
        if (v > nfa_val) {
            nfa_val = v;
            rec = r;
        }
    }
    if (nfa_val > log_eps) return nfa_val;

    r = rec;
    for (int n = 0; n < 5; ++n) {
        r.width -= 0.5;
        if (r.width < 0.5) break;
        r.x1 += 0.25 * r.dy;
        r.y1 += -0.25 * r.dx;
        r.x2 += 0.25 * r.dy;
        r.y2 += -0.25 * r.dx;
        const double v = rect_nfa(r, angles, h, w, log_nt);
        if (v > nfa_val) {
            nfa_val = v;
            rec = r;
        }
    }
    return nfa_val;
}

} // namespace

std::vector<LineSegment> detect_line_segments(
    const double* image, std::size_t height, std::size_t width,
    const LsdOptions& options) {

    if (!image) {
        throw std::invalid_argument("detect_line_segments: null image pointer");
    }
    if (height < 2 || width < 2) {
        return {};
    }
    if (!(options.scale > 0.0) || !std::isfinite(options.scale)) {
        throw std::invalid_argument("detect_line_segments: scale must be positive");
    }
    if (!(options.sigma_scale >= 0.0) || !std::isfinite(options.sigma_scale)) {
        throw std::invalid_argument("detect_line_segments: sigma_scale must be non-negative");
    }
    if (!(options.quant >= 0.0) || !std::isfinite(options.quant)) {
        throw std::invalid_argument("detect_line_segments: quant must be non-negative");
    }
    if (!(options.ang_th > 0.0 && options.ang_th < 180.0) || !std::isfinite(options.ang_th)) {
        throw std::invalid_argument("detect_line_segments: ang_th must be in (0, 180)");
    }
    if (!(options.density_th >= 0.0 && options.density_th <= 1.0) || !std::isfinite(options.density_th)) {
        throw std::invalid_argument("detect_line_segments: density_th must be in [0, 1]");
    }

    const std::vector<double> img255 = normalize_to_255(image, height * width);

    std::vector<double> scaled;
    std::size_t h = height;
    std::size_t w = width;
    gaussian_subsample(img255.data(), height, width, options.scale, options.sigma_scale, scaled, h, w);
    if (h < 2 || w < 2) return {};

    const double prec = kPi * options.ang_th / 180.0;
    const double p = options.ang_th / 180.0;
    const double threshold = options.quant / std::sin(prec);
    const std::size_t n_pix = h * w;

    std::vector<double> angles(n_pix, kNotDef);
    std::vector<double> modgrad(n_pix, 0.0);
    std::vector<PixelState> used(n_pix, kNotUsed);

    double max_grad = 0.0;
    for (std::size_t y = 0; y < h - 1; ++y) {
        const std::size_t r0 = y * w;
        const std::size_t r1 = (y + 1) * w;
        for (std::size_t x = 0; x < w - 1; ++x) {
            const double a = scaled[r0 + x];
            const double b = scaled[r0 + x + 1];
            const double c = scaled[r1 + x];
            const double d = scaled[r1 + x + 1];
            const double gx = 0.5 * (b + d - a - c);
            const double gy = 0.5 * (c + d - a - b);
            const double norm = std::hypot(gx, gy);
            modgrad[r0 + x] = norm;
            if (norm <= threshold) {
                used[r0 + x] = kUsed;
            } else {
                angles[r0 + x] = std::atan2(gx, -gy);
                if (norm > max_grad) max_grad = norm;
            }
        }
        used[r0 + w - 1] = kUsed;
    }
    for (std::size_t x = 0; x < w; ++x) {
        used[(h - 1) * w + x] = kUsed;
    }

    if (!(max_grad > threshold)) {
        return {};
    }

    // O(N) bin pseudo-ordering by gradient magnitude
    const int n_bins = std::max(16, options.n_bins);
    std::vector<std::vector<std::size_t>> bins(static_cast<std::size_t>(n_bins));
    const double bin_scale = static_cast<double>(n_bins - 1) / max_grad;
    for (std::size_t y = 0; y < h - 1; ++y) {
        for (std::size_t x = 0; x < w - 1; ++x) {
            const std::size_t idx = y * w + x;
            if (used[idx] == kNotUsed) {
                int bi = static_cast<int>(modgrad[idx] * bin_scale);
                bi = std::clamp(bi, 0, n_bins - 1);
                bins[static_cast<std::size_t>(bi)].push_back(idx);
            }
        }
    }

    const double log_nt = 5.0 * (std::log10(static_cast<double>(w)) + std::log10(static_cast<double>(h))) * 0.5
                        + std::log10(11.0);
    const std::size_t min_reg_size = static_cast<std::size_t>(std::max(2.0, std::ceil(-log_nt / std::log10(p))));

    std::vector<LineSegment> results;
    std::vector<RegPoint> reg;

    for (int bi = n_bins - 1; bi >= 0; --bi) {
        for (const std::size_t seed : bins[static_cast<std::size_t>(bi)]) {
            if (used[seed] != kNotUsed) continue;

            const int sy = static_cast<int>(seed / w);
            const int sx = static_cast<int>(seed % w);
            reg.clear();
            used[seed] = kUsed;
            reg.push_back({sx, sy, angles[seed], modgrad[seed]});
            double sumdx = std::cos(angles[seed]);
            double sumdy = std::sin(angles[seed]);
            double reg_angle = angles[seed];

            for (std::size_t i = 0; i < reg.size(); ++i) {
                const int cx = reg[i].x;
                const int cy = reg[i].y;
                const int x0 = std::max(0, cx - 1);
                const int x1 = std::min(static_cast<int>(w) - 1, cx + 1);
                const int y0 = std::max(0, cy - 1);
                const int y1 = std::min(static_cast<int>(h) - 1, cy + 1);
                for (int yy = y0; yy <= y1; ++yy) {
                    for (int xx = x0; xx <= x1; ++xx) {
                        const std::size_t idx = static_cast<std::size_t>(yy) * w + static_cast<std::size_t>(xx);
                        if (used[idx] == kNotUsed && is_aligned(angles[idx], reg_angle, prec)) {
                            used[idx] = kUsed;
                            reg.push_back({xx, yy, angles[idx], modgrad[idx]});
                            sumdx += std::cos(angles[idx]);
                            sumdy += std::sin(angles[idx]);
                            reg_angle = std::atan2(sumdy, sumdx);
                        }
                    }
                }
            }

            if (reg.size() < min_reg_size) continue;

            Rect rec;
            region2rect(reg, reg_angle, prec, p, rec);
            if (!refine_region(reg, reg_angle, prec, p, rec, angles, modgrad, used, h, w, options.density_th)) {
                continue;
            }

            const double nfa_val = rect_improve(rec, angles, h, w, log_nt, options.log_eps);
            if (nfa_val <= options.log_eps) continue;

            // Convert 2x2 cell coordinates (+0.5 in scaled grid) back to original pixel coordinates
            const double inv_scale = 1.0 / options.scale;
            LineSegment seg;
            seg.x1 = (rec.x1 + 1.0) * inv_scale - 0.5;
            seg.y1 = (rec.y1 + 1.0) * inv_scale - 0.5;
            seg.x2 = (rec.x2 + 1.0) * inv_scale - 0.5;
            seg.y2 = (rec.y2 + 1.0) * inv_scale - 0.5;
            seg.width = rec.width * inv_scale;
            seg.precision = p;
            seg.nfa = nfa_val;
            results.push_back(seg);
        }
    }

    return results;
}

} // namespace slimcv
