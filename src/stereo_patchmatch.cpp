#include "slimcv/vision_detectors_c6.hpp"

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

struct Plane {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double nx = 0.0;
    double ny = 0.0;
    double nz = 1.0;
};

// Deterministic SplitMix64 PRNG for reproducible PatchMatch initialization/refinement.
struct FastRng {
    std::uint64_t state;

    explicit FastRng(std::uint64_t seed) noexcept : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1)
    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform in [lo, hi]
    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_unit();
    }
};

struct ExpLut {
    static constexpr int kSize = 4096;
    static constexpr double kMaxArg = 16.0;
    double table[kSize + 1]{};

    ExpLut() noexcept {
        for (int i = 0; i <= kSize; ++i) {
            const double x = (static_cast<double>(i) / static_cast<double>(kSize)) * kMaxArg;
            table[i] = std::exp(-x);
        }
    }

    double eval_neg(double x) const noexcept {
        if (x <= 0.0) return 1.0;
        if (x >= kMaxArg) return 0.0;
        const double pos = x * (static_cast<double>(kSize) / kMaxArg);
        const int idx = static_cast<int>(pos);
        const double frac = pos - static_cast<double>(idx);
        return table[idx] + frac * (table[idx + 1] - table[idx]);
    }
};

struct ViewBuffers {
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;
    std::vector<double> color; // H * W * C
    std::vector<double> gray;  // H * W
    std::vector<double> gx;    // H * W
    std::vector<double> gy;    // H * W
    std::vector<double> sum_w; // H * W
};

ViewBuffers build_view_buffers(
    const double* img,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int radius,
    double gamma,
    const ExpLut& exp_lut) {

    ViewBuffers vb;
    vb.height = height;
    vb.width = width;
    vb.channels = channels;
    const std::size_t hw = height * width;
    vb.color.assign(img, img + hw * channels);
    vb.gray.resize(hw);
    vb.gx.resize(hw);
    vb.gy.resize(hw);
    vb.sum_w.resize(hw, 0.0);

    for (std::size_t i = 0; i < hw; ++i) {
        if (channels == 1) {
            vb.gray[i] = img[i];
        } else {
            const double* px = img + i * 3;
            vb.gray[i] = 0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2];
        }
    }

    const int h_i = static_cast<int>(height);
    const int w_i = static_cast<int>(width);
    for (int y = 0; y < h_i; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(h_i - 1, y + 1);
        for (int x = 0; x < w_i; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(w_i - 1, x + 1);
            const std::size_t idx = static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x);
            const double dx_scale = (xp == xm) ? 1.0 : (xp - xm == 1 ? 1.0 : 0.5);
            const double dy_scale = (yp == ym) ? 1.0 : (yp - ym == 1 ? 1.0 : 0.5);
            vb.gx[idx] = (vb.gray[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xp)] -
                          vb.gray[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xm)]) * dx_scale;
            vb.gy[idx] = (vb.gray[static_cast<std::size_t>(yp) * width + static_cast<std::size_t>(x)] -
                          vb.gray[static_cast<std::size_t>(ym) * width + static_cast<std::size_t>(x)]) * dy_scale;
        }
    }

    const double inv_gamma = 1.0 / gamma;
    const double inv_ch = 1.0 / static_cast<double>(channels);
    for (int py = 0; py < h_i; ++py) {
        const int y0 = std::max(0, py - radius);
        const int y1 = std::min(h_i - 1, py + radius);
        for (int px = 0; px < w_i; ++px) {
            const int x0 = std::max(0, px - radius);
            const int x1 = std::min(w_i - 1, px + radius);
            const std::size_t pidx = static_cast<std::size_t>(py) * width + static_cast<std::size_t>(px);
            const double* pcol = vb.color.data() + pidx * channels;
            double sw = 0.0;
            for (int qy = y0; qy <= y1; ++qy) {
                const std::size_t row_off = static_cast<std::size_t>(qy) * width;
                for (int qx = x0; qx <= x1; ++qx) {
                    const std::size_t qidx = row_off + static_cast<std::size_t>(qx);
                    double diff = 0.0;
                    if (channels == 1) {
                        diff = std::abs(pcol[0] - vb.color[qidx]);
                    } else {
                        const double* qcol = vb.color.data() + qidx * 3;
                        diff = (std::abs(pcol[0] - qcol[0]) +
                                std::abs(pcol[1] - qcol[1]) +
                                std::abs(pcol[2] - qcol[2])) * inv_ch;
                    }
                    sw += exp_lut.eval_neg(diff * inv_gamma);
                }
            }
            vb.sum_w[pidx] = std::max(sw, 1e-12);
        }
    }
    return vb;
}

Plane make_plane_from_disp_normal(double x, double y, double d, double nx, double ny, double nz) noexcept {
    const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (norm < 1e-12) {
        return Plane{0.0, 0.0, d, 0.0, 0.0, 1.0};
    }
    double unx = nx / norm;
    double uny = ny / norm;
    double unz = nz / norm;
    if (unz < 0.0) {
        unx = -unx;
        uny = -uny;
        unz = -unz;
    }
    if (unz < 0.05) {
        unz = 0.05;
        const double renorm = std::sqrt(unx * unx + uny * uny + unz * unz);
        unx /= renorm;
        uny /= renorm;
        unz /= renorm;
    }
    const double a = -unx / unz;
    const double b = -uny / unz;
    const double c = d - a * x - b * y;
    return Plane{a, b, c, unx, uny, unz};
}

bool make_plane_from_abc(double a, double b, double c, Plane& out) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
        return false;
    }
    const double inv_n = 1.0 / std::sqrt(a * a + b * b + 1.0);
    if (inv_n < 0.05) {
        return false;
    }
    out.a = a;
    out.b = b;
    out.c = c;
    out.nx = -a * inv_n;
    out.ny = -b * inv_n;
    out.nz = inv_n;
    return true;
}

// Evaluates raw (unnormalized by sum_w) PatchMatch cost for plane `pl` at (px, py)
// in `ref` against `tgt`. `sign == -1.0` for left->right (tx = qx - d),
// `sign == +1.0` for right->left (tx = qx + d).
double eval_plane_raw_cost(
    const ViewBuffers& ref,
    const ViewBuffers& tgt,
    int px,
    int py,
    const Plane& pl,
    double sign,
    int max_disparity,
    int radius,
    double gamma,
    double alpha,
    double tau_col,
    double tau_grad,
    const ExpLut& exp_lut,
    double prune_threshold) noexcept {

    const double d_center = pl.a * static_cast<double>(px) + pl.b * static_cast<double>(py) + pl.c;
    if (!std::isfinite(d_center) || d_center < 0.0 || d_center > static_cast<double>(max_disparity)) {
        return std::numeric_limits<double>::infinity();
    }

    const int h_i = static_cast<int>(ref.height);
    const int w_i = static_cast<int>(ref.width);
    const std::size_t ch = ref.channels;
    const double inv_ch = 1.0 / static_cast<double>(ch);
    const double inv_gamma = 1.0 / gamma;
    const double one_minus_alpha = 1.0 - alpha;
    const double border_pen = one_minus_alpha * tau_col + alpha * tau_grad;
    const double max_x = static_cast<double>(w_i - 1);

    const std::size_t pidx = static_cast<std::size_t>(py) * ref.width + static_cast<std::size_t>(px);
    const double* pcol = ref.color.data() + pidx * ch;

    const int y0 = std::max(0, py - radius);
    const int y1 = std::min(h_i - 1, py + radius);
    const int x0 = std::max(0, px - radius);
    const int x1 = std::min(w_i - 1, px + radius);

    double total = 0.0;
    for (int qy = y0; qy <= y1; ++qy) {
        const std::size_t row_off = static_cast<std::size_t>(qy) * ref.width;
        const double row_base = pl.b * static_cast<double>(qy) + pl.c;
        for (int qx = x0; qx <= x1; ++qx) {
            const std::size_t qidx = row_off + static_cast<std::size_t>(qx);

            double cdiff = 0.0;
            if (ch == 1) {
                cdiff = std::abs(pcol[0] - ref.color[qidx]);
            } else {
                const double* qcol = ref.color.data() + qidx * 3;
                cdiff = (std::abs(pcol[0] - qcol[0]) +
                         std::abs(pcol[1] - qcol[1]) +
                         std::abs(pcol[2] - qcol[2])) * inv_ch;
            }
            const double w = exp_lut.eval_neg(cdiff * inv_gamma);

            const double d = pl.a * static_cast<double>(qx) + row_base;
            const double tx = static_cast<double>(qx) + sign * d;
            if (tx < 0.0 || tx > max_x) {
                total += w * border_pen;
            } else {
                const int x_lo = static_cast<int>(tx);
                const int x_hi = std::min(w_i - 1, x_lo + 1);
                const double fx = tx - static_cast<double>(x_lo);
                const double fx0 = 1.0 - fx;

                const std::size_t tidx0 = row_off + static_cast<std::size_t>(x_lo);
                const std::size_t tidx1 = row_off + static_cast<std::size_t>(x_hi);

                double col_err = 0.0;
                if (ch == 1) {
                    const double tv = fx0 * tgt.color[tidx0] + fx * tgt.color[tidx1];
                    col_err = std::abs(ref.color[qidx] - tv);
                } else {
                    const double* qcol = ref.color.data() + qidx * 3;
                    const double* tcol0 = tgt.color.data() + tidx0 * 3;
                    const double* tcol1 = tgt.color.data() + tidx1 * 3;
                    const double t0 = fx0 * tcol0[0] + fx * tcol1[0];
                    const double t1 = fx0 * tcol0[1] + fx * tcol1[1];
                    const double t2 = fx0 * tcol0[2] + fx * tcol1[2];
                    col_err = (std::abs(qcol[0] - t0) +
                               std::abs(qcol[1] - t1) +
                               std::abs(qcol[2] - t2)) * inv_ch;
                }
                const double tgx = fx0 * tgt.gx[tidx0] + fx * tgt.gx[tidx1];
                const double tgy = fx0 * tgt.gy[tidx0] + fx * tgt.gy[tidx1];
                const double grad_err = 0.5 * (std::abs(ref.gx[qidx] - tgx) +
                                               std::abs(ref.gy[qidx] - tgy));

                const double rho = one_minus_alpha * std::min(col_err, tau_col) +
                                   alpha * std::min(grad_err, tau_grad);
                total += w * rho;
            }

            if (total >= prune_threshold) {
                return total;
            }
        }
    }
    return total;
}

void try_update_pixel(
    const ViewBuffers& ref,
    const ViewBuffers& tgt,
    int px,
    int py,
    const Plane& cand,
    double sign,
    int max_disparity,
    int radius,
    double gamma,
    double alpha,
    double tau_col,
    double tau_grad,
    const ExpLut& exp_lut,
    Plane& best_plane,
    double& best_cost) noexcept {

    const double cost = eval_plane_raw_cost(
        ref, tgt, px, py, cand, sign, max_disparity, radius,
        gamma, alpha, tau_col, tau_grad, exp_lut, best_cost);
    if (cost < best_cost) {
        best_cost = cost;
        best_plane = cand;
    }
}

void process_view_iteration(
    const ViewBuffers& ref,
    const ViewBuffers& tgt,
    const std::vector<Plane>& other_planes,
    double sign,
    bool forward,
    int max_disparity,
    int radius,
    double gamma,
    double alpha,
    double tau_col,
    double tau_grad,
    const ExpLut& exp_lut,
    std::vector<Plane>& planes,
    std::vector<double>& costs,
    FastRng& rng) noexcept {

    const int h_i = static_cast<int>(ref.height);
    const int w_i = static_cast<int>(ref.width);
    const int step = forward ? 1 : -1;
    const int y_start = forward ? 0 : (h_i - 1);
    const int y_end = forward ? h_i : -1;
    const int x_start = forward ? 0 : (w_i - 1);
    const int x_end = forward ? w_i : -1;

    for (int py = y_start; py != y_end; py += step) {
        for (int px = x_start; px != x_end; px += step) {
            const std::size_t pidx = static_cast<std::size_t>(py) * ref.width + static_cast<std::size_t>(px);
            Plane& cur_p = planes[pidx];
            double& cur_c = costs[pidx];

            // 1. Spatial propagation from already-updated neighbors
            const int nx1 = px - step;
            if (nx1 >= 0 && nx1 < w_i) {
                const Plane& np = planes[static_cast<std::size_t>(py) * ref.width + static_cast<std::size_t>(nx1)];
                try_update_pixel(ref, tgt, px, py, np, sign, max_disparity, radius,
                                 gamma, alpha, tau_col, tau_grad, exp_lut, cur_p, cur_c);
            }
            const int ny1 = py - step;
            if (ny1 >= 0 && ny1 < h_i) {
                const Plane& np = planes[static_cast<std::size_t>(ny1) * ref.width + static_cast<std::size_t>(px)];
                try_update_pixel(ref, tgt, px, py, np, sign, max_disparity, radius,
                                 gamma, alpha, tau_col, tau_grad, exp_lut, cur_p, cur_c);
            }

            // 2. View propagation (pull from corresponding pixel in other view)
            const double d_curr = cur_p.a * static_cast<double>(px) + cur_p.b * static_cast<double>(py) + cur_p.c;
            const int ox = static_cast<int>(std::llround(static_cast<double>(px) + sign * d_curr));
            if (ox >= 0 && ox < w_i) {
                const Plane& op = other_planes[static_cast<std::size_t>(py) * ref.width + static_cast<std::size_t>(ox)];
                // Left->Right (sign == -1): pulling from Right (a') -> Left: denom = 1 + a'
                // Right->Left (sign == +1): pulling from Left (a) -> Right: denom = 1 - a
                const double denom = (sign < 0.0) ? (1.0 + op.a) : (1.0 - op.a);
                if (std::abs(denom) > 1e-4) {
                    Plane transformed{};
                    if (make_plane_from_abc(op.a / denom, op.b / denom, op.c / denom, transformed)) {
                        try_update_pixel(ref, tgt, px, py, transformed, sign, max_disparity, radius,
                                         gamma, alpha, tau_col, tau_grad, exp_lut, cur_p, cur_c);
                    }
                }
            }

            // 3. Random plane refinement (exponentially shrinking search radius)
            double delta_d = static_cast<double>(max_disparity) * 0.5;
            double delta_n = 1.0;
            while (delta_d >= 0.05) {
                const double d_now = cur_p.a * static_cast<double>(px) + cur_p.b * static_cast<double>(py) + cur_p.c;
                const double d_cand = d_now + rng.uniform(-delta_d, delta_d);
                if (d_cand >= 0.0 && d_cand <= static_cast<double>(max_disparity)) {
                    const double nx_cand = cur_p.nx + rng.uniform(-delta_n, delta_n);
                    const double ny_cand = cur_p.ny + rng.uniform(-delta_n, delta_n);
                    const double nz_cand = cur_p.nz + rng.uniform(-delta_n, delta_n);
                    const Plane cand = make_plane_from_disp_normal(
                        static_cast<double>(px), static_cast<double>(py),
                        d_cand, nx_cand, ny_cand, nz_cand);
                    try_update_pixel(ref, tgt, px, py, cand, sign, max_disparity, radius,
                                     gamma, alpha, tau_col, tau_grad, exp_lut, cur_p, cur_c);
                }
                delta_d *= 0.5;
                delta_n *= 0.5;
            }
        }
    }
}

void view_propagation_push(
    const ViewBuffers& src_vb,
    const ViewBuffers& dst_vb,
    const std::vector<Plane>& src_planes,
    double src_sign,
    double dst_sign,
    int max_disparity,
    int radius,
    double gamma,
    double alpha,
    double tau_col,
    double tau_grad,
    const ExpLut& exp_lut,
    std::vector<Plane>& dst_planes,
    std::vector<double>& dst_costs) noexcept {

    const int h_i = static_cast<int>(src_vb.height);
    const int w_i = static_cast<int>(src_vb.width);
    for (int py = 0; py < h_i; ++py) {
        const std::size_t row_off = static_cast<std::size_t>(py) * src_vb.width;
        for (int px = 0; px < w_i; ++px) {
            const Plane& sp = src_planes[row_off + static_cast<std::size_t>(px)];
            const double d = sp.a * static_cast<double>(px) + sp.b * static_cast<double>(py) + sp.c;
            const int tx = static_cast<int>(std::llround(static_cast<double>(px) + src_sign * d));
            if (tx < 0 || tx >= w_i) continue;

            // src_sign == -1 (Left -> Right): denom = 1 - a
            // src_sign == +1 (Right -> Left): denom = 1 + a'
            const double denom = (src_sign < 0.0) ? (1.0 - sp.a) : (1.0 + sp.a);
            if (std::abs(denom) <= 1e-4) continue;

            Plane transformed{};
            if (!make_plane_from_abc(sp.a / denom, sp.b / denom, sp.c / denom, transformed)) {
                continue;
            }
            const std::size_t tidx = row_off + static_cast<std::size_t>(tx);
            try_update_pixel(
                dst_vb, src_vb, tx, py, transformed, dst_sign, max_disparity, radius,
                gamma, alpha, tau_col, tau_grad, exp_lut, dst_planes[tidx], dst_costs[tidx]);
        }
    }
}

double weighted_median(std::vector<std::pair<double, double>>& items) noexcept {
    if (items.empty()) return 0.0;
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    double total_w = 0.0;
    for (const auto& it : items) total_w += it.second;
    const double half_w = 0.5 * total_w;
    double acc = 0.0;
    for (const auto& it : items) {
        acc += it.second;
        if (acc >= half_w) return it.first;
    }
    return items.back().first;
}

} // namespace

StereoPatchMatchResult stereo_patchmatch(
    const double* left,
    const double* right,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const StereoPatchMatchOptions& options) {

    if (!left || !right) {
        throw std::invalid_argument("stereo_patchmatch: left and right images must not be null");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("stereo_patchmatch: image dimensions must be positive");
    }
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("stereo_patchmatch: channels must be 1 or 3");
    }
    if (options.max_disparity <= 0) {
        throw std::invalid_argument("stereo_patchmatch: max_disparity must be positive");
    }
    if (options.patch_radius < 1) {
        throw std::invalid_argument("stereo_patchmatch: patch_radius must be >= 1");
    }
    if (options.iterations < 1) {
        throw std::invalid_argument("stereo_patchmatch: iterations must be >= 1");
    }
    if (!std::isfinite(options.gamma) || options.gamma <= 0.0) {
        throw std::invalid_argument("stereo_patchmatch: gamma must be finite and positive");
    }
    if (!std::isfinite(options.alpha) || options.alpha < 0.0 || options.alpha > 1.0) {
        throw std::invalid_argument("stereo_patchmatch: alpha must be in [0, 1]");
    }
    if (!std::isfinite(options.tau_col) || options.tau_col <= 0.0 ||
        !std::isfinite(options.tau_grad) || options.tau_grad <= 0.0) {
        throw std::invalid_argument("stereo_patchmatch: tau_col and tau_grad must be finite and positive");
    }

    const ExpLut exp_lut;
    const ViewBuffers left_vb = build_view_buffers(
        left, height, width, channels, options.patch_radius, options.gamma, exp_lut);
    const ViewBuffers right_vb = build_view_buffers(
        right, height, width, channels, options.patch_radius, options.gamma, exp_lut);

    const std::size_t hw = height * width;
    std::vector<Plane> left_planes(hw);
    std::vector<Plane> right_planes(hw);
    std::vector<double> left_costs(hw, std::numeric_limits<double>::infinity());
    std::vector<double> right_costs(hw, std::numeric_limits<double>::infinity());

    FastRng rng_l(0x123456789abcdef0ULL);
    FastRng rng_r(0xfedcba9876543210ULL);
    const double max_d = static_cast<double>(options.max_disparity);

    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double dx = static_cast<double>(x);
            const double dy = static_cast<double>(y);

            const double dl = rng_l.uniform(0.0, max_d);
            left_planes[idx] = make_plane_from_disp_normal(
                dx, dy, dl,
                rng_l.uniform(-0.8, 0.8), rng_l.uniform(-0.8, 0.8), rng_l.uniform(0.3, 1.0));
            left_costs[idx] = eval_plane_raw_cost(
                left_vb, right_vb, static_cast<int>(x), static_cast<int>(y),
                left_planes[idx], -1.0, options.max_disparity, options.patch_radius,
                options.gamma, options.alpha, options.tau_col, options.tau_grad,
                exp_lut, std::numeric_limits<double>::infinity());

            const double dr = rng_r.uniform(0.0, max_d);
            right_planes[idx] = make_plane_from_disp_normal(
                dx, dy, dr,
                rng_r.uniform(-0.8, 0.8), rng_r.uniform(-0.8, 0.8), rng_r.uniform(0.3, 1.0));
            right_costs[idx] = eval_plane_raw_cost(
                right_vb, left_vb, static_cast<int>(x), static_cast<int>(y),
                right_planes[idx], +1.0, options.max_disparity, options.patch_radius,
                options.gamma, options.alpha, options.tau_col, options.tau_grad,
                exp_lut, std::numeric_limits<double>::infinity());
        }
    }

    for (int it = 0; it < options.iterations; ++it) {
        const bool forward = (it % 2 == 0);
        process_view_iteration(
            left_vb, right_vb, right_planes, -1.0, forward,
            options.max_disparity, options.patch_radius, options.gamma,
            options.alpha, options.tau_col, options.tau_grad, exp_lut,
            left_planes, left_costs, rng_l);
        process_view_iteration(
            right_vb, left_vb, left_planes, +1.0, forward,
            options.max_disparity, options.patch_radius, options.gamma,
            options.alpha, options.tau_col, options.tau_grad, exp_lut,
            right_planes, right_costs, rng_r);

        view_propagation_push(
            left_vb, right_vb, left_planes, -1.0, +1.0,
            options.max_disparity, options.patch_radius, options.gamma,
            options.alpha, options.tau_col, options.tau_grad, exp_lut,
            right_planes, right_costs);
        view_propagation_push(
            right_vb, left_vb, right_planes, +1.0, -1.0,
            options.max_disparity, options.patch_radius, options.gamma,
            options.alpha, options.tau_col, options.tau_grad, exp_lut,
            left_planes, left_costs);
    }

    // Left-right consistency check & background-plane extrapolation (Bleyer 2011 Sec. 3.4)
    std::vector<double> disp_l(hw);
    std::vector<double> disp_r(hw);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double dx = static_cast<double>(x);
            const double dy = static_cast<double>(y);
            disp_l[idx] = std::clamp(
                left_planes[idx].a * dx + left_planes[idx].b * dy + left_planes[idx].c, 0.0, max_d);
            disp_r[idx] = std::clamp(
                right_planes[idx].a * dx + right_planes[idx].b * dy + right_planes[idx].c, 0.0, max_d);
        }
    }

    std::vector<std::uint8_t> valid(hw, 0);
    const double max_x = static_cast<double>(width - 1);
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t row_off = y * width;
        for (std::size_t x = 0; x < width; ++x) {
            const double dl = disp_l[row_off + x];
            const double xr = static_cast<double>(x) - dl;
            if (xr >= 0.0 && xr <= max_x) {
                const std::size_t x0 = static_cast<std::size_t>(xr);
                const std::size_t x1 = std::min(width - 1, x0 + 1);
                const double fx = xr - static_cast<double>(x0);
                const double dr = (1.0 - fx) * disp_r[row_off + x0] + fx * disp_r[row_off + x1];
                if (std::abs(dl - dr) <= 1.0) {
                    valid[row_off + x] = 1;
                }
            }
        }
    }

    std::vector<Plane> filled_planes = left_planes;
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t row_off = y * width;
        for (std::size_t x = 0; x < width; ++x) {
            if (valid[row_off + x]) continue;

            int xl = -1;
            for (int k = static_cast<int>(x) - 1; k >= 0; --k) {
                if (valid[row_off + static_cast<std::size_t>(k)]) {
                    xl = k;
                    break;
                }
            }
            int xr = -1;
            for (std::size_t k = x + 1; k < width; ++k) {
                if (valid[row_off + k]) {
                    xr = static_cast<int>(k);
                    break;
                }
            }
            if (xl < 0 && xr < 0) continue;

            std::size_t chosen_x = 0;
            if (xl >= 0 && xr >= 0) {
                const double dl = disp_l[row_off + static_cast<std::size_t>(xl)];
                const double dr = disp_l[row_off + static_cast<std::size_t>(xr)];
                chosen_x = (dl <= dr) ? static_cast<std::size_t>(xl) : static_cast<std::size_t>(xr);
            } else {
                chosen_x = (xl >= 0) ? static_cast<std::size_t>(xl) : static_cast<std::size_t>(xr);
            }
            filled_planes[row_off + x] = left_planes[row_off + chosen_x];
        }
    }

    // Plane-aware 3x3 weighted median filter for invalid pixels (and outlier suppression)
    StereoPatchMatchResult result;
    result.height = height;
    result.width = width;
    result.disparity.resize(hw);
    result.normals.resize(hw * 3);

    const int h_i = static_cast<int>(height);
    const int w_i = static_cast<int>(width);
    const double inv_gamma = 1.0 / options.gamma;
    const double inv_ch = 1.0 / static_cast<double>(channels);
    std::vector<std::pair<double, double>> med_buf;
    med_buf.reserve(25);

    for (int py = 0; py < h_i; ++py) {
        for (int px = 0; px < w_i; ++px) {
            const std::size_t pidx = static_cast<std::size_t>(py) * width + static_cast<std::size_t>(px);
            const double d_raw = std::clamp(
                filled_planes[pidx].a * static_cast<double>(px) +
                filled_planes[pidx].b * static_cast<double>(py) +
                filled_planes[pidx].c, 0.0, max_d);

            if (valid[pidx]) {
                result.disparity[pidx] = d_raw;
                result.normals[3 * pidx + 0] = filled_planes[pidx].nx;
                result.normals[3 * pidx + 1] = filled_planes[pidx].ny;
                result.normals[3 * pidx + 2] = filled_planes[pidx].nz;
            } else {
                med_buf.clear();
                const double* pcol = left_vb.color.data() + pidx * channels;
                const int y0 = std::max(0, py - 2);
                const int y1 = std::min(h_i - 1, py + 2);
                const int x0 = std::max(0, px - 2);
                const int x1 = std::min(w_i - 1, px + 2);
                for (int qy = y0; qy <= y1; ++qy) {
                    const std::size_t row_off = static_cast<std::size_t>(qy) * width;
                    for (int qx = x0; qx <= x1; ++qx) {
                        const std::size_t qidx = row_off + static_cast<std::size_t>(qx);
                        double cdiff = 0.0;
                        if (channels == 1) {
                            cdiff = std::abs(pcol[0] - left_vb.color[qidx]);
                        } else {
                            const double* qcol = left_vb.color.data() + qidx * 3;
                            cdiff = (std::abs(pcol[0] - qcol[0]) +
                                     std::abs(pcol[1] - qcol[1]) +
                                     std::abs(pcol[2] - qcol[2])) * inv_ch;
                        }
                        const double w = exp_lut.eval_neg(cdiff * inv_gamma);
                        const Plane& qp = filled_planes[qidx];
                        const double d_eval = std::clamp(
                            qp.a * static_cast<double>(px) + qp.b * static_cast<double>(py) + qp.c,
                            0.0, max_d);
                        med_buf.emplace_back(d_eval, w);
                    }
                }
                result.disparity[pidx] = weighted_median(med_buf);
                result.normals[3 * pidx + 0] = filled_planes[pidx].nx;
                result.normals[3 * pidx + 1] = filled_planes[pidx].ny;
                result.normals[3 * pidx + 2] = filled_planes[pidx].nz;
            }
        }
    }

    return result;
}

} // namespace slimcv
