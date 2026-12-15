#include "slimcv/geometry_detectors.hpp"
#include "slimcv/geometric_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

inline std::size_t clamp_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (idx < 0) return 0;
    const std::size_t u = static_cast<std::size_t>(idx);
    return (u >= len) ? (len - 1) : u;
}

inline std::size_t reflect_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx - 1;
        if (idx >= n) idx = 2 * n - 1 - idx;
    }
    return static_cast<std::size_t>(idx);
}

inline double sample_bilinear_clamped(
    const double* buf, std::size_t h, std::size_t w, double y, double x) noexcept {
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y1 = std::min(h - 1, y0 + 1);
    const std::size_t x1 = std::min(w - 1, x0 + 1);
    const double wy = yc - static_cast<double>(y0);
    const double wx = xc - static_cast<double>(x0);
    const double v00 = buf[y0 * w + x0];
    const double v01 = buf[y0 * w + x1];
    const double v10 = buf[y1 * w + x0];
    const double v11 = buf[y1 * w + x1];
    const double top = v00 + wx * (v01 - v00);
    const double bot = v10 + wx * (v11 - v10);
    return top + wy * (bot - top);
}

std::vector<double> normalize_to_255(const double* image, std::size_t n, const char* fn_name) {
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = image[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument(std::string(fn_name) + ": image contains non-finite values");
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

std::vector<double> gaussian_blur_separable(
    const double* src, std::size_t h, std::size_t w, double sigma) {
    if (sigma <= 0.0) {
        return std::vector<double>(src, src + h * w);
    }
    const int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kern(static_cast<std::size_t>(2 * rad + 1));
    double ksum = 0.0;
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for (int k = -rad; k <= rad; ++k) {
        const double v = std::exp(-static_cast<double>(k * k) * inv_2s2);
        kern[static_cast<std::size_t>(k + rad)] = v;
        ksum += v;
    }
    for (double& v : kern) v /= ksum;

    std::vector<double> tmp(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        const double* r_in = src + y * w;
        double* r_out = tmp.data() + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            for (int k = -rad; k <= rad; ++k) {
                acc += r_in[reflect_idx(static_cast<std::ptrdiff_t>(x) + k, w)]
                     * kern[static_cast<std::size_t>(k + rad)];
            }
            r_out[x] = acc;
        }
    }

    std::vector<double> dst(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        double* r_out = dst.data() + y * w;
        for (int k = -rad; k <= rad; ++k) {
            const double wk = kern[static_cast<std::size_t>(k + rad)];
            const double* r_in = tmp.data() + reflect_idx(static_cast<std::ptrdiff_t>(y) + k, h) * w;
            for (std::size_t x = 0; x < w; ++x) {
                r_out[x] += r_in[x] * wk;
            }
        }
    }
    return dst;
}

// Compute Scharr gradients scaled by 1/4 (magnitude scale comparable to 3x3 Sobel).
void compute_scharr_gradients(
    const double* src, std::size_t h, std::size_t w,
    std::vector<double>& gx, std::vector<double>& gy, std::vector<double>& mag) {

    const std::size_t n = h * w;
    gx.assign(n, 0.0);
    gy.assign(n, 0.0);
    mag.assign(n, 0.0);

    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = clamp_idx(static_cast<std::ptrdiff_t>(y) - 1, h);
        const std::size_t yp = clamp_idx(static_cast<std::ptrdiff_t>(y) + 1, h);
        const double* r0 = src + ym * w;
        const double* r1 = src + y * w;
        const double* r2 = src + yp * w;
        const std::size_t off = y * w;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = clamp_idx(static_cast<std::ptrdiff_t>(x) - 1, w);
            const std::size_t xp = clamp_idx(static_cast<std::ptrdiff_t>(x) + 1, w);
            const double vx = 0.25 * (3.0 * (r0[xp] - r0[xm]) + 10.0 * (r1[xp] - r1[xm]) + 3.0 * (r2[xp] - r2[xm]));
            const double vy = 0.25 * (3.0 * (r2[xm] - r0[xm]) + 10.0 * (r2[x] - r0[x]) + 3.0 * (r2[xp] - r0[xp]));
            gx[off + x] = vx;
            gy[off + x] = vy;
            mag[off + x] = std::hypot(vx, vy);
        }
    }
}

struct EdgePoint {
    std::size_t row = 0;
    std::size_t col = 0;
    double y = 0.0; // subpixel row
    double x = 0.0; // subpixel col
    double uy = 0.0;
    double ux = 0.0;
    double mag = 0.0;
};

std::vector<EdgePoint> extract_canny_subpixel_edges(
    const double* smooth, std::size_t h, std::size_t w,
    const std::vector<double>& gx, const std::vector<double>& gy, const std::vector<double>& mag,
    double high_th, double low_th) {
    (void)smooth;
    const std::size_t n = h * w;
    std::vector<std::uint8_t> state(n, 0); // 0=none, 1=weak, 2=strong
    std::vector<std::size_t> strong_queue;

    for (std::size_t y = 1; y + 1 < h; ++y) {
        for (std::size_t x = 1; x + 1 < w; ++x) {
            const std::size_t idx = y * w + x;
            const double m = mag[idx];
            if (m < low_th) continue;

            const double vx = gx[idx];
            const double vy = gy[idx];
            const double ax = std::abs(vx);
            const double ay = std::abs(vy);

            double m1 = 0.0, m2 = 0.0;
            if (ax > 2.41421356 * ay) {
                m1 = mag[y * w + (x - 1)];
                m2 = mag[y * w + (x + 1)];
            } else if (ay > 2.41421356 * ax) {
                m1 = mag[(y - 1) * w + x];
                m2 = mag[(y + 1) * w + x];
            } else if (vx * vy > 0.0) {
                m1 = mag[(y - 1) * w + (x - 1)];
                m2 = mag[(y + 1) * w + (x + 1)];
            } else {
                m1 = mag[(y - 1) * w + (x + 1)];
                m2 = mag[(y + 1) * w + (x - 1)];
            }

            if (m >= m1 && m >= m2 && (m > m1 || m > m2 || m >= high_th)) {
                if (m >= high_th) {
                    state[idx] = 2;
                    strong_queue.push_back(idx);
                } else {
                    state[idx] = 1;
                }
            }
        }
    }

    // Hysteresis BFS
    for (std::size_t head = 0; head < strong_queue.size(); ++head) {
        const std::size_t idx = strong_queue[head];
        const std::size_t cy = idx / w;
        const std::size_t cx = idx % w;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dy == 0 && dx == 0) continue;
                const std::size_t ny = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cy) + dy);
                const std::size_t nx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cx) + dx);
                if (ny >= h || nx >= w) continue;
                const std::size_t nidx = ny * w + nx;
                if (state[nidx] == 1) {
                    state[nidx] = 2;
                    strong_queue.push_back(nidx);
                }
            }
        }
    }

    std::vector<EdgePoint> edges;
    edges.reserve(strong_queue.size());
    for (std::size_t y = 1; y + 1 < h; ++y) {
        for (std::size_t x = 1; x + 1 < w; ++x) {
            const std::size_t idx = y * w + x;
            if (state[idx] != 2) continue;
            const double m = mag[idx];
            if (m <= 1e-12) continue;
            const double ux = gx[idx] / m;
            const double uy = gy[idx] / m;
            // Subpixel offset via quadratic interpolation of gradient magnitude along gradient normal
            const double m_minus = sample_bilinear_clamped(mag.data(), h, w, static_cast<double>(y) - uy, static_cast<double>(x) - ux);
            const double m_plus = sample_bilinear_clamped(mag.data(), h, w, static_cast<double>(y) + uy, static_cast<double>(x) + ux);
            const double denom = 2.0 * (m_minus - 2.0 * m + m_plus);
            double offset = 0.0;
            if (std::abs(denom) > 1e-9) {
                offset = std::clamp((m_minus - m_plus) / denom, -0.5, 0.5);
            }
            edges.push_back({
                y, x,
                static_cast<double>(y) + offset * uy,
                static_cast<double>(x) + offset * ux,
                uy, ux, m
            });
        }
    }
    return edges;
}

} // namespace

std::vector<CircleDetection> hough_circles_gradient(
    const double* image, std::size_t height, std::size_t width,
    const HoughCirclesGradientOptions& options) {

    if (!image) {
        throw std::invalid_argument("hough_circles_gradient: null image pointer");
    }
    if (!(options.dp > 0.0) || !std::isfinite(options.dp)) {
        throw std::invalid_argument("hough_circles_gradient: dp must be positive");
    }
    if (!(options.min_dist >= 0.0) || !std::isfinite(options.min_dist)) {
        throw std::invalid_argument("hough_circles_gradient: min_dist must be non-negative");
    }
    if (!(options.param1 > 0.0) || !std::isfinite(options.param1)) {
        throw std::invalid_argument("hough_circles_gradient: param1 must be positive");
    }
    if (!(options.param2 > 0.0 && options.param2 <= 1.0) || !std::isfinite(options.param2)) {
        throw std::invalid_argument("hough_circles_gradient: param2 must be in (0, 1]");
    }
    if (options.min_radius < 0) {
        throw std::invalid_argument("hough_circles_gradient: min_radius must be non-negative");
    }
    if (height < 5 || width < 5) {
        return {};
    }

    const int min_r = std::max(1, options.min_radius);
    const int diag_half = static_cast<int>(std::ceil(0.5 * std::hypot(static_cast<double>(height), static_cast<double>(width))));
    const int max_r = (options.max_radius > 0) ? options.max_radius : diag_half;
    if (max_r < min_r) {
        return {};
    }

    const std::vector<double> img255 = normalize_to_255(image, height * width, "hough_circles_gradient");
    const std::vector<double> smooth = gaussian_blur_separable(img255.data(), height, width, 1.0);
    std::vector<double> gx, gy, mag;
    compute_scharr_gradients(smooth.data(), height, width, gx, gy, mag);

    const std::vector<EdgePoint> edges = extract_canny_subpixel_edges(
        smooth.data(), height, width, gx, gy, mag, options.param1, 0.5 * options.param1);
    if (edges.size() < 8) {
        return {};
    }

    const double inv_dp = 1.0 / options.dp;
    const std::size_t acc_h = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(static_cast<double>(height) * inv_dp)));
    const std::size_t acc_w = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(static_cast<double>(width) * inv_dp)));
    std::vector<double> acc(acc_h * acc_w, 0.0);

    // Gradient-ray voting along both +u and -u
    for (const auto& ep : edges) {
        for (int dir : {-1, 1}) {
            const double sy = static_cast<double>(dir) * ep.uy;
            const double sx = static_cast<double>(dir) * ep.ux;
            std::size_t prev_cell = std::numeric_limits<std::size_t>::max();
            for (int r = min_r; r <= max_r; ++r) {
                const double cy = ep.y + static_cast<double>(r) * sy;
                const double cx = ep.x + static_cast<double>(r) * sx;
                const double ay_f = cy * inv_dp;
                const double ax_f = cx * inv_dp;
                if (ay_f < 0.0 || ax_f < 0.0) break;
                const std::size_t ay = static_cast<std::size_t>(std::floor(ay_f + 0.5));
                const std::size_t ax = static_cast<std::size_t>(std::floor(ax_f + 0.5));
                if (ay >= acc_h || ax >= acc_w) break;
                const std::size_t cell = ay * acc_w + ax;
                if (cell != prev_cell) {
                    acc[cell] += 1.0;
                    prev_cell = cell;
                }
            }
        }
    }

    // Mild 3x3 accumulator smoothing to pool subpixel ray jitter
    std::vector<double> acc_smooth(acc_h * acc_w, 0.0);
    for (std::size_t y = 0; y < acc_h; ++y) {
        const std::size_t ym = (y > 0) ? y - 1 : 0;
        const std::size_t yp = (y + 1 < acc_h) ? y + 1 : acc_h - 1;
        for (std::size_t x = 0; x < acc_w; ++x) {
            const std::size_t xm = (x > 0) ? x - 1 : 0;
            const std::size_t xp = (x + 1 < acc_w) ? x + 1 : acc_w - 1;
            acc_smooth[y * acc_w + x] =
                4.0 * acc[y * acc_w + x]
                + 2.0 * (acc[ym * acc_w + x] + acc[yp * acc_w + x] + acc[y * acc_w + xm] + acc[y * acc_w + xp])
                + (acc[ym * acc_w + xm] + acc[ym * acc_w + xp] + acc[yp * acc_w + xm] + acc[yp * acc_w + xp]);
        }
    }

    struct CenterCandidate {
        double cy = 0.0;
        double cx = 0.0;
        double votes = 0.0;
    };
    std::vector<CenterCandidate> centers;
    const double min_votes = std::max(8.0, 2.0 * kPi * static_cast<double>(min_r) * options.param2 * 0.12) * 16.0;
    for (std::size_t y = 0; y < acc_h; ++y) {
        for (std::size_t x = 0; x < acc_w; ++x) {
            const double v = acc_smooth[y * acc_w + x];
            if (v < min_votes) continue;
            bool is_peak = true;
            for (int dy = -1; dy <= 1 && is_peak; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(y) + dy;
                    const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(x) + dx;
                    if (ny >= 0 && nx >= 0 && ny < static_cast<std::ptrdiff_t>(acc_h) && nx < static_cast<std::ptrdiff_t>(acc_w)) {
                        const double nv = acc_smooth[static_cast<std::size_t>(ny) * acc_w + static_cast<std::size_t>(nx)];
                        if (nv > v || (nv == v && (dy < 0 || (dy == 0 && dx < 0)))) {
                            is_peak = false;
                            break;
                        }
                    }
                }
            }
            if (is_peak) {
                centers.push_back({
                    static_cast<double>(y) * options.dp,
                    static_cast<double>(x) * options.dp,
                    v
                });
            }
        }
    }

    std::sort(centers.begin(), centers.end(), [](const CenterCandidate& a, const CenterCandidate& b) {
        return a.votes > b.votes;
    });

    const std::size_t max_centers = std::min<std::size_t>(centers.size(), 512);
    const int hist_len = max_r - min_r + 1;
    std::vector<double> r_hist(static_cast<std::size_t>(hist_len), 0.0);
    std::vector<double> r_hist_s(static_cast<std::size_t>(hist_len), 0.0);
    std::vector<CircleDetection> results;

    for (std::size_t ci = 0; ci < max_centers; ++ci) {
        const double cy0 = centers[ci].cy;
        const double cx0 = centers[ci].cx;

        if (options.min_dist > 0.0) {
            bool too_close = false;
            for (const auto& det : results) {
                if (std::hypot(det.cy - cy0, det.cx - cx0) < options.min_dist) {
                    too_close = true;
                    break;
                }
            }
            if (too_close) continue;
        }

        std::fill(r_hist.begin(), r_hist.end(), 0.0);
        std::vector<std::pair<std::size_t, double>> local_edges;
        const double r_lo = static_cast<double>(min_r) - 2.0;
        const double r_hi = static_cast<double>(max_r) + 2.0;

        for (std::size_t ei = 0; ei < edges.size(); ++ei) {
            const double dy = edges[ei].y - cy0;
            const double dx = edges[ei].x - cx0;
            const double d = std::hypot(dy, dx);
            if (d < r_lo || d > r_hi || d <= 1e-6) continue;
            // Radial gradient alignment check
            const double cos_align = std::abs((dy * edges[ei].uy + dx * edges[ei].ux) / d);
            if (cos_align < 0.85) continue;
            local_edges.emplace_back(ei, d);
            const int r_bin = static_cast<int>(std::floor(d + 0.5)) - min_r;
            if (r_bin >= 0 && r_bin < hist_len) {
                r_hist[static_cast<std::size_t>(r_bin)] += cos_align;
            }
        }

        if (local_edges.size() < 6) continue;

        // Smooth 1D radius histogram
        for (int i = 0; i < hist_len; ++i) {
            const double vm = (i > 0) ? r_hist[static_cast<std::size_t>(i - 1)] : 0.0;
            const double v0 = r_hist[static_cast<std::size_t>(i)];
            const double vp = (i + 1 < hist_len) ? r_hist[static_cast<std::size_t>(i + 1)] : 0.0;
            r_hist_s[static_cast<std::size_t>(i)] = 0.25 * vm + 0.5 * v0 + 0.25 * vp;
        }

        // Collect top radius peaks
        std::vector<std::pair<double, int>> r_peaks;
        for (int i = 0; i < hist_len; ++i) {
            const double v = r_hist_s[static_cast<std::size_t>(i)];
            if (v < 3.0) continue;
            const double vm = (i > 0) ? r_hist_s[static_cast<std::size_t>(i - 1)] : 0.0;
            const double vp = (i + 1 < hist_len) ? r_hist_s[static_cast<std::size_t>(i + 1)] : 0.0;
            if (v >= vm && v >= vp) {
                r_peaks.emplace_back(v, min_r + i);
            }
        }
        std::sort(r_peaks.begin(), r_peaks.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        const std::size_t n_try = std::min<std::size_t>(r_peaks.size(), 4);
        CircleDetection best_for_center;
        bool found_for_center = false;

        for (std::size_t pi = 0; pi < n_try; ++pi) {
            const double r0 = static_cast<double>(r_peaks[pi].second);
            const double tol = std::max(2.5, 0.05 * r0 + 0.5 * options.dp);

            std::vector<double> pts_xy;
            for (const auto& [ei, d] : local_edges) {
                if (std::abs(d - r0) <= tol) {
                    pts_xy.push_back(edges[ei].x);
                    pts_xy.push_back(edges[ei].y);
                }
            }
            if (pts_xy.size() < 12) continue;

            CircleParameters model;
            if (!fit_circle(pts_xy.data(), pts_xy.size() / 2, model)) continue;
            if (std::hypot(model.center[1] - cy0, model.center[0] - cx0) >
                std::max(6.0, 0.15 * model.radius + 2.0 * options.dp)) {
                continue;
            }

            // Second refinement pass with tighter band around fitted circle
            const double tight_tol = std::max(1.8, 0.03 * model.radius);
            pts_xy.clear();
            std::vector<double> inlier_angles;
            double align_sum = 0.0;
            for (const auto& ep : edges) {
                const double dy = ep.y - model.center[1];
                const double dx = ep.x - model.center[0];
                const double d = std::hypot(dy, dx);
                if (std::abs(d - model.radius) <= tight_tol && d > 1e-6) {
                    const double cos_a = std::abs((dy * ep.uy + dx * ep.ux) / d);
                    if (cos_a >= 0.88) {
                        pts_xy.push_back(ep.x);
                        pts_xy.push_back(ep.y);
                        inlier_angles.push_back(std::atan2(dy, dx));
                        align_sum += cos_a;
                    }
                }
            }
            if (pts_xy.size() < 12) continue;

            CircleParameters refined;
            if (!fit_circle(pts_xy.data(), pts_xy.size() / 2, refined)) continue;
            if (refined.radius < static_cast<double>(min_r) - 0.5 ||
                refined.radius > static_cast<double>(max_r) + 0.5) {
                continue;
            }
            if (refined.center[1] < -0.5 * static_cast<double>(height) ||
                refined.center[1] > 1.5 * static_cast<double>(height) ||
                refined.center[0] < -0.5 * static_cast<double>(width) ||
                refined.center[0] > 1.5 * static_cast<double>(width)) {
                continue;
            }

            // Angular completeness score (bin width ~2.5-3px so 8-connected diagonal edges don't leave gaps)
            const int n_ang = std::clamp(static_cast<int>(std::round(kTwoPi * refined.radius / 2.5)), 24, 72);
            std::vector<std::uint8_t> filled(static_cast<std::size_t>(n_ang), 0);
            int filled_count = 0;
            for (double ang : inlier_angles) {
                if (ang < 0.0) ang += kTwoPi;
                const int bin = std::clamp(static_cast<int>(ang / kTwoPi * static_cast<double>(n_ang)), 0, n_ang - 1);
                if (!filled[static_cast<std::size_t>(bin)]) {
                    filled[static_cast<std::size_t>(bin)] = 1;
                    ++filled_count;
                }
            }
            const double completeness = static_cast<double>(filled_count) / static_cast<double>(n_ang);
            const double mean_align = align_sum / static_cast<double>(inlier_angles.size());
            const double score = completeness * (0.6 + 0.4 * mean_align);
            if (score < options.param2) continue;

            const CircleDetection cand{refined.center[1], refined.center[0], refined.radius, score};
            if (options.min_dist <= 0.0) {
                bool dup = false;
                for (const auto& prev : results) {
                    if (std::hypot(prev.cy - cand.cy, prev.cx - cand.cx) < 2.0 &&
                        std::abs(prev.radius - cand.radius) < 2.0) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) results.push_back(cand);
            } else if (!found_for_center || cand.score > best_for_center.score) {
                best_for_center = cand;
                found_for_center = true;
            }
        }

        if (options.min_dist > 0.0 && found_for_center) {
            bool too_close = false;
            for (const auto& det : results) {
                if (std::hypot(det.cy - best_for_center.cy, det.cx - best_for_center.cx) < options.min_dist) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) {
                results.push_back(best_for_center);
            }
        }
    }

    std::sort(results.begin(), results.end(), [](const CircleDetection& a, const CircleDetection& b) {
        return a.score > b.score;
    });
    return results;
}

namespace {

struct ArcSegment {
    std::vector<std::size_t> indices; // indices into edges
    double mid_y = 0.0;
    double mid_x = 0.0;
    double in_ny = 0.0; // inward normal toward center of curvature
    double in_nx = 0.0;
    double chord_len = 0.0;
    double turn_angle = 0.0;
};

std::vector<ArcSegment> extract_arc_segments(
    const std::vector<EdgePoint>& edges,
    std::size_t h,
    std::size_t w) {

    std::vector<std::ptrdiff_t> edge_grid(h * w, -1);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        edge_grid[edges[i].row * w + edges[i].col] = static_cast<std::ptrdiff_t>(i);
    }

    std::vector<std::uint8_t> visited(edges.size(), 0);
    std::vector<ArcSegment> arcs;

    auto trace_chain = [&](std::size_t start) {
        std::vector<std::size_t> forward;
        forward.push_back(start);
        visited[start] = 1;

        auto step_next = [&](std::size_t cur, double prev_ty, double prev_tx, bool has_dir) -> std::ptrdiff_t {
            const std::size_t cy = edges[cur].row;
            const std::size_t cx = edges[cur].col;
            std::ptrdiff_t best = -1;
            double best_score = -2.0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const std::size_t ny = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cy) + dy);
                    const std::size_t nx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cx) + dx);
                    if (ny >= h || nx >= w) continue;
                    const std::ptrdiff_t nid = edge_grid[ny * w + nx];
                    if (nid < 0 || visited[static_cast<std::size_t>(nid)]) continue;
                    // Gradient orientation consistency prevents mixing inner/outer ring edges
                    const double grad_dot = edges[cur].ux * edges[static_cast<std::size_t>(nid)].ux
                                          + edges[cur].uy * edges[static_cast<std::size_t>(nid)].uy;
                    if (grad_dot < 0.7) continue;
                    const double dlen = std::hypot(static_cast<double>(dx), static_cast<double>(dy));
                    const double ty = static_cast<double>(dy) / dlen;
                    const double tx = static_cast<double>(dx) / dlen;
                    double sc = grad_dot;
                    if (has_dir) {
                        const double dir_dot = prev_ty * ty + prev_tx * tx;
                        if (dir_dot < 0.5) continue;
                        sc += dir_dot;
                    }
                    if (sc > best_score) {
                        best_score = sc;
                        best = nid;
                    }
                }
            }
            return best;
        };

        // Trace forward
        while (true) {
            const std::size_t cur = forward.back();
            double ty = 0.0, tx = 0.0;
            bool has_dir = false;
            if (forward.size() >= 2) {
                const auto& p0 = edges[forward[forward.size() - 2]];
                const auto& p1 = edges[cur];
                const double d = std::hypot(p1.y - p0.y, p1.x - p0.x);
                if (d > 1e-6) {
                    ty = (p1.y - p0.y) / d;
                    tx = (p1.x - p0.x) / d;
                    has_dir = true;
                }
            }
            const std::ptrdiff_t nxt = step_next(cur, ty, tx, has_dir);
            if (nxt < 0) break;
            visited[static_cast<std::size_t>(nxt)] = 1;
            forward.push_back(static_cast<std::size_t>(nxt));
        }

        // Trace backward from start
        std::vector<std::size_t> backward;
        std::size_t cur = start;
        while (true) {
            double ty = 0.0, tx = 0.0;
            bool has_dir = false;
            if (!backward.empty()) {
                const std::size_t prev = (backward.size() >= 2) ? backward[backward.size() - 2] : start;
                const auto& p0 = edges[prev];
                const auto& p1 = edges[cur];
                const double d = std::hypot(p1.y - p0.y, p1.x - p0.x);
                if (d > 1e-6) {
                    ty = (p1.y - p0.y) / d;
                    tx = (p1.x - p0.x) / d;
                    has_dir = true;
                }
            } else if (forward.size() >= 2) {
                const auto& p0 = edges[forward[1]];
                const auto& p1 = edges[start];
                const double d = std::hypot(p1.y - p0.y, p1.x - p0.x);
                if (d > 1e-6) {
                    ty = (p1.y - p0.y) / d;
                    tx = (p1.x - p0.x) / d;
                    has_dir = true;
                }
            }
            const std::ptrdiff_t nxt = step_next(cur, ty, tx, has_dir);
            if (nxt < 0) break;
            visited[static_cast<std::size_t>(nxt)] = 1;
            backward.push_back(static_cast<std::size_t>(nxt));
            cur = static_cast<std::size_t>(nxt);
        }

        std::reverse(backward.begin(), backward.end());
        backward.insert(backward.end(), forward.begin(), forward.end());
        return backward;
    };

    auto finalize_arc = [&](std::vector<std::size_t>&& chain_slice) {
        if (chain_slice.size() < 6) return;
        const auto& p_start = edges[chain_slice.front()];
        const auto& p_end = edges[chain_slice.back()];
        const double cy = p_end.y - p_start.y;
        const double cx = p_end.x - p_start.x;
        const double chord = std::hypot(cy, cx);
        if (chord < 3.0) {
            // Closed loop or nearly closed arc: keep directly if big enough
            if (chain_slice.size() < 12) return;
        }

        // Measure max chord deviation to reject straight lines
        double max_dev = 0.0;
        double sum_signed_dev = 0.0;
        if (chord > 1e-6) {
            const double ny = -cx / chord;
            const double nx = cy / chord;
            for (const std::size_t id : chain_slice) {
                const double s = (edges[id].y - p_start.y) * ny + (edges[id].x - p_start.x) * nx;
                sum_signed_dev += s;
                max_dev = std::max(max_dev, std::abs(s));
            }
        } else {
            max_dev = 2.0;
        }
        if (max_dev < 0.7) return;

        // Turning angle from tangent directions
        const std::size_t step = std::max<std::size_t>(1, chain_slice.size() / 6);
        const auto& a0 = edges[chain_slice.front()];
        const auto& a1 = edges[chain_slice[step]];
        const auto& b0 = edges[chain_slice[chain_slice.size() - 1 - step]];
        const auto& b1 = edges[chain_slice.back()];
        const double t0 = std::atan2(a1.y - a0.y, a1.x - a0.x);
        const double t1 = std::atan2(b1.y - b0.y, b1.x - b0.x);
        double dtheta = std::abs(t1 - t0);
        if (dtheta > kPi) dtheta = kTwoPi - dtheta;
        if (dtheta < 0.25 && chain_slice.size() < 20) return;

        ArcSegment arc;
        arc.mid_y = edges[chain_slice[chain_slice.size() / 2]].y;
        arc.mid_x = edges[chain_slice[chain_slice.size() / 2]].x;
        if (chord > 1e-6) {
            const double ny = -cx / chord;
            const double nx = cy / chord;
            const double sgn = (sum_signed_dev >= 0.0) ? -1.0 : 1.0;
            arc.in_ny = sgn * ny;
            arc.in_nx = sgn * nx;
        } else {
            double mean_y = 0.0, mean_x = 0.0;
            for (const std::size_t id : chain_slice) {
                mean_y += edges[id].y;
                mean_x += edges[id].x;
            }
            mean_y /= static_cast<double>(chain_slice.size());
            mean_x /= static_cast<double>(chain_slice.size());
            const double dy = mean_y - arc.mid_y;
            const double dx = mean_x - arc.mid_x;
            const double n = std::hypot(dy, dx);
            arc.in_ny = (n > 1e-6) ? (dy / n) : 0.0;
            arc.in_nx = (n > 1e-6) ? (dx / n) : 1.0;
        }
        arc.chord_len = chord;
        arc.turn_angle = dtheta;
        arc.indices = std::move(chain_slice);
        arcs.push_back(std::move(arc));
    };

    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (visited[i]) continue;
        std::vector<std::size_t> chain = trace_chain(i);
        if (chain.size() < 6) continue;

        // Split chain at inflection points (step=3 chord tangent turning sign change)
        const std::size_t win = 3;
        if (chain.size() <= 2 * win + 2) {
            finalize_arc(std::move(chain));
            continue;
        }

        std::size_t seg_start = 0;
        int prev_sign = 0;
        for (std::size_t k = win; k + win < chain.size(); ++k) {
            const auto& pm = edges[chain[k - win]];
            const auto& p0 = edges[chain[k]];
            const auto& pp = edges[chain[k + win]];
            const double cross = (p0.x - pm.x) * (pp.y - p0.y) - (p0.y - pm.y) * (pp.x - p0.x);
            const double l1 = std::hypot(p0.x - pm.x, p0.y - pm.y);
            const double l2 = std::hypot(pp.x - p0.x, pp.y - p0.y);
            const double sin_turn = (l1 * l2 > 1e-6) ? (cross / (l1 * l2)) : 0.0;
            if (std::abs(sin_turn) > 0.08) {
                const int sgn = (sin_turn > 0.0) ? 1 : -1;
                if (prev_sign != 0 && sgn != prev_sign) {
                    std::vector<std::size_t> slice(chain.begin() + static_cast<std::ptrdiff_t>(seg_start),
                                                   chain.begin() + static_cast<std::ptrdiff_t>(k + 1));
                    finalize_arc(std::move(slice));
                    seg_start = k;
                }
                prev_sign = sgn;
            }
        }
        std::vector<std::size_t> tail(chain.begin() + static_cast<std::ptrdiff_t>(seg_start), chain.end());
        finalize_arc(std::move(tail));
    }

    return arcs;
}

} // namespace

std::vector<EllipseDetection> detect_ellipses(
    const double* image, std::size_t height, std::size_t width,
    const EllipseDetectOptions& options) {

    if (!image) {
        throw std::invalid_argument("detect_ellipses: null image pointer");
    }
    if (!(options.edge_threshold > 0.0) || !std::isfinite(options.edge_threshold)) {
        throw std::invalid_argument("detect_ellipses: edge_threshold must be positive");
    }
    if (!(options.min_major_axis > 0.0) || !std::isfinite(options.min_major_axis)) {
        throw std::invalid_argument("detect_ellipses: min_major_axis must be positive");
    }
    if (!(options.score_threshold > 0.0 && options.score_threshold <= 1.0) || !std::isfinite(options.score_threshold)) {
        throw std::invalid_argument("detect_ellipses: score_threshold must be in (0, 1]");
    }
    if (height < 8 || width < 8) {
        return {};
    }

    const std::vector<double> img255 = normalize_to_255(image, height * width, "detect_ellipses");
    const std::vector<double> smooth = gaussian_blur_separable(img255.data(), height, width, 1.0);
    std::vector<double> gx, gy, mag;
    compute_scharr_gradients(smooth.data(), height, width, gx, gy, mag);

    const std::vector<EdgePoint> edges = extract_canny_subpixel_edges(
        smooth.data(), height, width, gx, gy, mag, options.edge_threshold, 0.5 * options.edge_threshold);
    if (edges.size() < 12) {
        return {};
    }

    // Spatial bin lookup for O(1) region inlier collection
    constexpr std::size_t kCell = 8;
    const std::size_t grid_h = (height + kCell - 1) / kCell;
    const std::size_t grid_w = (width + kCell - 1) / kCell;
    std::vector<std::vector<std::size_t>> spatial_bins(grid_h * grid_w);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const std::size_t by = std::min(grid_h - 1, edges[i].row / kCell);
        const std::size_t bx = std::min(grid_w - 1, edges[i].col / kCell);
        spatial_bins[by * grid_w + bx].push_back(i);
    }

    std::vector<ArcSegment> arcs = extract_arc_segments(edges, height, width);
    std::sort(arcs.begin(), arcs.end(), [](const ArcSegment& a, const ArcSegment& b) {
        return a.indices.size() > b.indices.size();
    });

    std::vector<EllipseDetection> candidates;

    auto evaluate_hypothesis = [&](const std::vector<double>& seed_xy) {
        EllipseParameters model;
        if (!fit_ellipse(seed_xy.data(), seed_xy.size() / 2, model)) return;

        auto valid_geom = [&](const EllipseParameters& m) -> bool {
            const double a = m.axis_lengths[0];
            const double b = m.axis_lengths[1];
            if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(m.theta)) return false;
            if (a < options.min_major_axis || b < 2.0) return false;
            if (a > static_cast<double>(std::max(height, width)) * 1.5) return false;
            if (a / b > 20.0) return false;
            if (m.center[0] < -0.5 * static_cast<double>(width) || m.center[0] > 1.5 * static_cast<double>(width)) return false;
            if (m.center[1] < -0.5 * static_cast<double>(height) || m.center[1] > 1.5 * static_cast<double>(height)) return false;
            return true;
        };

        if (!valid_geom(model)) return;

        // Verify seed points have low residual before full refinement
        std::vector<double> res(seed_xy.size() / 2);
        if (!ellipse_residuals(seed_xy.data(), seed_xy.size() / 2, model, res.data())) return;
        double rms = 0.0;
        for (double r : res) rms += r * r;
        rms = std::sqrt(rms / static_cast<double>(res.size()));
        if (rms > std::max(2.0, 0.04 * model.axis_lengths[0])) return;

        // Two-pass inlier expansion & refit
        std::vector<double> inlier_xy;
        std::vector<std::size_t> inlier_idx;
        double align_sum = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            const double a = model.axis_lengths[0];
            const double b = model.axis_lengths[1];
            const double tol = (pass == 0) ? std::max(2.2, 0.04 * a) : std::max(1.6, 0.025 * a);
            const double cos_t = std::cos(model.theta);
            const double sin_t = std::sin(model.theta);
            const double pad = a + tol + 2.0;

            const std::size_t y0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                0, static_cast<std::ptrdiff_t>(std::floor((model.center[1] - pad) / static_cast<double>(kCell)))));
            const std::size_t y1 = std::min(grid_h - 1, static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                0, static_cast<std::ptrdiff_t>(std::floor((model.center[1] + pad) / static_cast<double>(kCell))))));
            const std::size_t x0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                0, static_cast<std::ptrdiff_t>(std::floor((model.center[0] - pad) / static_cast<double>(kCell)))));
            const std::size_t x1 = std::min(grid_w - 1, static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                0, static_cast<std::ptrdiff_t>(std::floor((model.center[0] + pad) / static_cast<double>(kCell))))));

            std::vector<double> local_xy;
            std::vector<std::size_t> local_ids;
            for (std::size_t by = y0; by <= y1; ++by) {
                for (std::size_t bx = x0; bx <= x1; ++bx) {
                    for (const std::size_t ei : spatial_bins[by * grid_w + bx]) {
                        const auto& ep = edges[ei];
                        if (std::abs(ep.x - model.center[0]) <= pad && std::abs(ep.y - model.center[1]) <= pad) {
                            local_xy.push_back(ep.x);
                            local_xy.push_back(ep.y);
                            local_ids.push_back(ei);
                        }
                    }
                }
            }
            if (local_ids.size() < 8) return;

            std::vector<double> dvec(local_ids.size());
            if (!ellipse_residuals(local_xy.data(), local_ids.size(), model, dvec.data())) return;

            inlier_xy.clear();
            inlier_idx.clear();
            align_sum = 0.0;
            int pos_sign = 0, neg_sign = 0;
            std::vector<double> signed_aligns;

            for (std::size_t k = 0; k < local_ids.size(); ++k) {
                if (dvec[k] > tol) continue;
                const auto& ep = edges[local_ids[k]];
                const double dx = ep.x - model.center[0];
                const double dy = ep.y - model.center[1];
                // Analytical ellipse outward normal in rotated frame: (u / a^2, v / b^2)
                const double u = cos_t * dx + sin_t * dy;
                const double v = -sin_t * dx + cos_t * dy;
                const double nu = u / (a * a);
                const double nv = v / (b * b);
                const double nx = cos_t * nu - sin_t * nv;
                const double ny = sin_t * nu + cos_t * nv;
                const double nlen = std::hypot(nx, ny);
                if (nlen <= 1e-12) continue;
                const double dot_g = (nx * ep.ux + ny * ep.uy) / nlen;
                if (std::abs(dot_g) >= 0.84) {
                    signed_aligns.push_back(dot_g);
                    if (dot_g >= 0.0) ++pos_sign;
                    else ++neg_sign;
                    inlier_idx.push_back(local_ids[k]);
                }
            }

            // Enforce consistent gradient polarity (all outward or all inward)
            const bool want_pos = (pos_sign >= neg_sign);
            std::vector<std::size_t> polar_idx;
            for (std::size_t k = 0; k < inlier_idx.size(); ++k) {
                if ((signed_aligns[k] >= 0.0) == want_pos) {
                    const auto& ep = edges[inlier_idx[k]];
                    inlier_xy.push_back(ep.x);
                    inlier_xy.push_back(ep.y);
                    polar_idx.push_back(inlier_idx[k]);
                    align_sum += std::abs(signed_aligns[k]);
                }
            }
            inlier_idx.swap(polar_idx);
            if (inlier_idx.size() < 8) return;

            EllipseParameters refit;
            if (!fit_ellipse(inlier_xy.data(), inlier_idx.size(), refit) || !valid_geom(refit)) return;
            model = refit;
        }

        const double a = model.axis_lengths[0];
        const double b = model.axis_lengths[1];
        const double cos_t = std::cos(model.theta);
        const double sin_t = std::sin(model.theta);
        const double approx_perim = kTwoPi * std::sqrt(0.5 * (a * a + b * b));
        const int n_bins = std::clamp(static_cast<int>(std::round(approx_perim / 2.5)), 24, 72);
        std::vector<std::uint8_t> filled(static_cast<std::size_t>(n_bins), 0);
        int filled_count = 0;
        for (const std::size_t ei : inlier_idx) {
            const double dx = edges[ei].x - model.center[0];
            const double dy = edges[ei].y - model.center[1];
            const double u = cos_t * dx + sin_t * dy;
            const double v = -sin_t * dx + cos_t * dy;
            double t = std::atan2(v / b, u / a);
            if (t < 0.0) t += kTwoPi;
            const int bin = std::clamp(static_cast<int>(t / kTwoPi * static_cast<double>(n_bins)), 0, n_bins - 1);
            if (!filled[static_cast<std::size_t>(bin)]) {
                filled[static_cast<std::size_t>(bin)] = 1;
                ++filled_count;
            }
        }
        const double completeness = static_cast<double>(filled_count) / static_cast<double>(n_bins);
        const double mean_align = align_sum / static_cast<double>(inlier_idx.size());
        const double score = completeness * (0.65 + 0.35 * mean_align);
        if (score >= options.score_threshold) {
            candidates.push_back({model.center[1], model.center[0], a, b, model.theta, score});
        }
    };

    // Single-arc hypotheses (large arcs or full loops)
    const std::size_t max_arcs = std::min<std::size_t>(arcs.size(), 96);
    for (std::size_t i = 0; i < max_arcs; ++i) {
        if (arcs[i].indices.size() >= 10 && (arcs[i].turn_angle >= 0.9 || arcs[i].chord_len < 6.0)) {
            std::vector<double> xy;
            xy.reserve(arcs[i].indices.size() * 2);
            for (const std::size_t eid : arcs[i].indices) {
                xy.push_back(edges[eid].x);
                xy.push_back(edges[eid].y);
            }
            evaluate_hypothesis(xy);
        }
    }

    // Arc-pair grouping hypotheses
    for (std::size_t i = 0; i < max_arcs; ++i) {
        for (std::size_t j = i + 1; j < max_arcs; ++j) {
            const auto& A = arcs[i];
            const auto& B = arcs[j];
            const double dy = B.mid_y - A.mid_y;
            const double dx = B.mid_x - A.mid_x;
            const double dist = std::hypot(dy, dx);
            if (dist < 4.0) continue;
            if (dist > 3.0 * std::max(A.chord_len, B.chord_len) + 120.0) continue;
            // Mutual inward curvature test
            if (dy * A.in_ny + dx * A.in_nx <= 0.0) continue;
            if (-dy * B.in_ny - dx * B.in_nx <= 0.0) continue;

            std::vector<double> xy;
            xy.reserve((A.indices.size() + B.indices.size()) * 2);
            for (const std::size_t eid : A.indices) {
                xy.push_back(edges[eid].x);
                xy.push_back(edges[eid].y);
            }
            for (const std::size_t eid : B.indices) {
                xy.push_back(edges[eid].x);
                xy.push_back(edges[eid].y);
            }
            evaluate_hypothesis(xy);
        }
    }

    // Non-maximum suppression / deduplication
    std::sort(candidates.begin(), candidates.end(), [](const EllipseDetection& x, const EllipseDetection& y) {
        return x.score > y.score;
    });
    std::vector<EllipseDetection> results;
    for (const auto& c : candidates) {
        bool dup = false;
        for (const auto& kept : results) {
            const double cdist = std::hypot(c.cy - kept.cy, c.cx - kept.cx);
            const double ref_a = std::max(c.a, kept.a);
            if (cdist < std::max(4.0, 0.25 * ref_a) &&
                std::abs(c.a - kept.a) < std::max(3.0, 0.25 * ref_a) &&
                std::abs(c.b - kept.b) < std::max(3.0, 0.25 * ref_a)) {
                dup = true;
                break;
            }
        }
        if (!dup) results.push_back(c);
    }

    return results;
}

std::vector<double> corner_subpix_iter(
    const double* image, std::size_t height, std::size_t width,
    const double* corners, std::size_t count,
    const CornerSubpixOptions& options) {

    if (!image) {
        throw std::invalid_argument("corner_subpix_iter: null image pointer");
    }
    if (count > 0 && !corners) {
        throw std::invalid_argument("corner_subpix_iter: null corners pointer");
    }
    if (options.win_y < 1 || options.win_x < 1) {
        throw std::invalid_argument("corner_subpix_iter: win_size dimensions must be >= 1");
    }
    if (options.max_iters < 1) {
        throw std::invalid_argument("corner_subpix_iter: max_iters must be >= 1");
    }
    if (!(options.eps > 0.0) || !std::isfinite(options.eps)) {
        throw std::invalid_argument("corner_subpix_iter: eps must be positive");
    }

    std::vector<double> out(corners, corners + count * 2);
    if (count == 0 || height < 2 || width < 2) {
        return out;
    }

    for (std::size_t i = 0; i < height * width; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("corner_subpix_iter: image contains non-finite values");
        }
    }

    std::vector<double> gx, gy, mag;
    compute_scharr_gradients(image, height, width, gx, gy, mag);

    const double sy = std::max(1.0, 0.5 * static_cast<double>(options.win_y));
    const double sx = std::max(1.0, 0.5 * static_cast<double>(options.win_x));
    const double inv_2sy2 = 1.0 / (2.0 * sy * sy);
    const double inv_2sx2 = 1.0 / (2.0 * sx * sx);

    std::vector<double> mask(
        static_cast<std::size_t>((2 * options.win_y + 1) * (2 * options.win_x + 1)), 0.0);
    const int wstride = 2 * options.win_x + 1;
    for (int dy = -options.win_y; dy <= options.win_y; ++dy) {
        for (int dx = -options.win_x; dx <= options.win_x; ++dx) {
            if (options.zero_y >= 0 && options.zero_x >= 0 &&
                std::abs(dy) <= options.zero_y && std::abs(dx) <= options.zero_x) {
                continue;
            }
            const double w = std::exp(-(static_cast<double>(dy * dy) * inv_2sy2 +
                                        static_cast<double>(dx * dx) * inv_2sx2));
            mask[static_cast<std::size_t>((dy + options.win_y) * wstride + (dx + options.win_x))] = w;
        }
    }

    for (std::size_t ci = 0; ci < count; ++ci) {
        const double cy0 = corners[2 * ci];
        const double cx0 = corners[2 * ci + 1];
        if (!std::isfinite(cy0) || !std::isfinite(cx0) ||
            cy0 < 0.0 || cy0 > static_cast<double>(height - 1) ||
            cx0 < 0.0 || cx0 > static_cast<double>(width - 1)) {
            continue;
        }

        double cy = cy0;
        double cx = cx0;
        for (int iter = 0; iter < options.max_iters; ++iter) {
            double s_yy = 0.0, s_yx = 0.0, s_xx = 0.0;
            double b_y = 0.0, b_x = 0.0;

            for (int dy = -options.win_y; dy <= options.win_y; ++dy) {
                const double py = cy + static_cast<double>(dy);
                for (int dx = -options.win_x; dx <= options.win_x; ++dx) {
                    const double w = mask[static_cast<std::size_t>((dy + options.win_y) * wstride + (dx + options.win_x))];
                    if (w == 0.0) continue;
                    const double px = cx + static_cast<double>(dx);
                    const double g_y = sample_bilinear_clamped(gy.data(), height, width, py, px);
                    const double g_x = sample_bilinear_clamped(gx.data(), height, width, py, px);
                    const double g_dot_d = g_y * static_cast<double>(dy) + g_x * static_cast<double>(dx);
                    s_yy += w * g_y * g_y;
                    s_yx += w * g_y * g_x;
                    s_xx += w * g_x * g_x;
                    b_y += w * g_y * g_dot_d;
                    b_x += w * g_x * g_dot_d;
                }
            }

            const double trace = s_yy + s_xx;
            const double det = s_yy * s_xx - s_yx * s_yx;
            if (trace <= 1e-12 || det <= 1e-12 * trace * trace) {
                break;
            }

            const double step_y = (s_xx * b_y - s_yx * b_x) / det;
            const double step_x = (s_yy * b_x - s_yx * b_y) / det;
            if (!std::isfinite(step_y) || !std::isfinite(step_x)) {
                break;
            }

            const double next_y = cy + step_y;
            const double next_x = cx + step_x;
            if (std::abs(next_y - cy0) > static_cast<double>(options.win_y) ||
                std::abs(next_x - cx0) > static_cast<double>(options.win_x) ||
                next_y < 0.0 || next_y > static_cast<double>(height - 1) ||
                next_x < 0.0 || next_x > static_cast<double>(width - 1)) {
                break;
            }

            cy = next_y;
            cx = next_x;
            if (std::hypot(step_y, step_x) < options.eps) {
                break;
            }
        }

        out[2 * ci] = cy;
        out[2 * ci + 1] = cx;
    }

    return out;
}

} // namespace slimcv
