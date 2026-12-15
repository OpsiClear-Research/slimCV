#include "slimcv/inpaint_patchmatch.hpp"
#include "slimcv/distance_transform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

struct LevelData {
    std::size_t h = 0;
    std::size_t w = 0;
    std::vector<double> img;       // h * w * c
    std::vector<std::uint8_t> mask; // h * w (0 = known, 1 = unknown)
};

LevelData downsample_level(const LevelData& fine, std::size_t channels) {
    LevelData coarse;
    coarse.h = (fine.h + 1) / 2;
    coarse.w = (fine.w + 1) / 2;
    coarse.img.assign(coarse.h * coarse.w * channels, 0.0);
    coarse.mask.assign(coarse.h * coarse.w, 1);

    for (std::size_t cy = 0; cy < coarse.h; ++cy) {
        const std::size_t fy0 = 2 * cy;
        const std::size_t fy1 = std::min(fy0 + 1, fine.h - 1);
        for (std::size_t cx = 0; cx < coarse.w; ++cx) {
            const std::size_t fx0 = 2 * cx;
            const std::size_t fx1 = std::min(fx0 + 1, fine.w - 1);

            const std::array<std::size_t, 4> f_idx = {
                fy0 * fine.w + fx0,
                fy0 * fine.w + fx1,
                fy1 * fine.w + fx0,
                fy1 * fine.w + fx1,
            };

            std::size_t known_cnt = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                if (fine.mask[f_idx[k]] == 0) {
                    ++known_cnt;
                }
            }

            const std::size_t c_idx = cy * coarse.w + cx;
            if (known_cnt > 0) {
                coarse.mask[c_idx] = 0;
                const double inv = 1.0 / static_cast<double>(known_cnt);
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    double sum = 0.0;
                    for (std::size_t k = 0; k < 4; ++k) {
                        if (fine.mask[f_idx[k]] == 0) {
                            sum += fine.img[f_idx[k] * channels + ch];
                        }
                    }
                    coarse.img[c_idx * channels + ch] = sum * inv;
                }
            } else {
                coarse.mask[c_idx] = 1;
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    double sum = 0.0;
                    for (std::size_t k = 0; k < 4; ++k) {
                        sum += fine.img[f_idx[k] * channels + ch];
                    }
                    coarse.img[c_idx * channels + ch] = 0.25 * sum;
                }
            }
        }
    }
    return coarse;
}

void init_unknown_nearest(LevelData& lvl, std::size_t channels) {
    const std::size_t n = lvl.h * lvl.w;
    const std::size_t shape[2] = {lvl.h, lvl.w};
    std::vector<std::uint64_t> flat_idx(n, 0);
    const bool has_known = distance_transform_edt_flat_into(
        lvl.mask.data(), shape, {}, nullptr, flat_idx.data());
    if (!has_known) {
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (lvl.mask[i] != 0) {
            const std::size_t src = static_cast<std::size_t>(flat_idx[i]);
            for (std::size_t ch = 0; ch < channels; ++ch) {
                lvl.img[i * channels + ch] = lvl.img[src * channels + ch];
            }
        }
    }
    // Light Jacobi smoothing on unknown pixels to soften Voronoi seams before EM.
    std::vector<double> tmp = lvl.img;
    for (int pass = 0; pass < 4; ++pass) {
        for (std::size_t y = 0; y < lvl.h; ++y) {
            const std::size_t ym = (y > 0) ? (y - 1) : 0;
            const std::size_t yp = (y + 1 < lvl.h) ? (y + 1) : (lvl.h - 1);
            for (std::size_t x = 0; x < lvl.w; ++x) {
                const std::size_t idx = y * lvl.w + x;
                if (lvl.mask[idx] == 0) continue;
                const std::size_t xm = (x > 0) ? (x - 1) : 0;
                const std::size_t xp = (x + 1 < lvl.w) ? (x + 1) : (lvl.w - 1);
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    tmp[idx * channels + ch] = 0.25 * (
                        lvl.img[(ym * lvl.w + x) * channels + ch] +
                        lvl.img[(yp * lvl.w + x) * channels + ch] +
                        lvl.img[(y * lvl.w + xm) * channels + ch] +
                        lvl.img[(y * lvl.w + xp) * channels + ch]);
                }
            }
        }
        lvl.img.swap(tmp);
    }
}

void upsample_into_unknown(const LevelData& coarse, LevelData& fine, std::size_t channels) {
    for (std::size_t fy = 0; fy < fine.h; ++fy) {
        const double cy_f = std::clamp(0.5 * static_cast<double>(fy), 0.0, static_cast<double>(coarse.h - 1));
        const std::size_t cy0 = static_cast<std::size_t>(std::floor(cy_f));
        const std::size_t cy1 = std::min(cy0 + 1, coarse.h - 1);
        const double wy = cy_f - static_cast<double>(cy0);

        for (std::size_t fx = 0; fx < fine.w; ++fx) {
            const std::size_t f_idx = fy * fine.w + fx;
            if (fine.mask[f_idx] == 0) continue;

            const double cx_f = std::clamp(0.5 * static_cast<double>(fx), 0.0, static_cast<double>(coarse.w - 1));
            const std::size_t cx0 = static_cast<std::size_t>(std::floor(cx_f));
            const std::size_t cx1 = std::min(cx0 + 1, coarse.w - 1);
            const double wx = cx_f - static_cast<double>(cx0);

            const double w00 = (1.0 - wy) * (1.0 - wx);
            const double w01 = (1.0 - wy) * wx;
            const double w10 = wy * (1.0 - wx);
            const double w11 = wy * wx;

            const std::size_t c00 = (cy0 * coarse.w + cx0) * channels;
            const std::size_t c01 = (cy0 * coarse.w + cx1) * channels;
            const std::size_t c10 = (cy1 * coarse.w + cx0) * channels;
            const std::size_t c11 = (cy1 * coarse.w + cx1) * channels;
            double* dst = fine.img.data() + f_idx * channels;

            for (std::size_t ch = 0; ch < channels; ++ch) {
                dst[ch] = w00 * coarse.img[c00 + ch] +
                          w01 * coarse.img[c01 + ch] +
                          w10 * coarse.img[c10 + ch] +
                          w11 * coarse.img[c11 + ch];
            }
        }
    }
}

void run_level_em(
    LevelData& lvl,
    std::size_t channels,
    std::size_t patch_size,
    std::size_t num_iters,
    std::size_t em_steps,
    std::mt19937_64& rng) {
    const std::size_t H = lvl.h;
    const std::size_t W = lvl.w;
    const std::size_t n = H * W;

    std::size_t half = patch_size / 2;
    const std::size_t min_hw = std::min(H, W);
    if (min_hw < 2 * half + 1) {
        half = (min_hw > 0) ? ((min_hw - 1) / 2) : 0;
    }
    const std::size_t eff_patch = 2 * half + 1;
    const double inv_patch_elems = 1.0 / static_cast<double>(eff_patch * eff_patch * channels);

    // Build valid source patch mask and list.
    std::vector<std::uint8_t> valid_src(n, 0);
    std::vector<std::size_t> src_list;
    src_list.reserve(n);

    for (std::size_t y = half; y + half < H; ++y) {
        for (std::size_t x = half; x + half < W; ++x) {
            bool all_known = true;
            for (std::size_t py = y - half; py <= y + half && all_known; ++py) {
                for (std::size_t px = x - half; px <= x + half; ++px) {
                    if (lvl.mask[py * W + px] != 0) {
                        all_known = false;
                        break;
                    }
                }
            }
            if (all_known) {
                const std::size_t idx = y * W + x;
                valid_src[idx] = 1;
                src_list.push_back(idx);
            }
        }
    }

    // Fallback if hole is large relative to image size.
    if (src_list.empty()) {
        for (std::size_t y = half; y + half < H; ++y) {
            for (std::size_t x = half; x + half < W; ++x) {
                const std::size_t idx = y * W + x;
                if (lvl.mask[idx] == 0) {
                    valid_src[idx] = 1;
                    src_list.push_back(idx);
                }
            }
        }
    }
    if (src_list.empty()) {
        return;
    }

    // Target patches: centers in [half, H - half) x [half, W - half) overlapping the mask.
    std::vector<std::uint8_t> is_target(n, 0);
    std::size_t ty_min = H, ty_max = 0, tx_min = W, tx_max = 0;
    bool any_target = false;
    for (std::size_t y = half; y + half < H; ++y) {
        for (std::size_t x = half; x + half < W; ++x) {
            bool touches_hole = false;
            for (std::size_t py = y - half; py <= y + half && !touches_hole; ++py) {
                for (std::size_t px = x - half; px <= x + half; ++px) {
                    if (lvl.mask[py * W + px] != 0) {
                        touches_hole = true;
                        break;
                    }
                }
            }
            if (touches_hole) {
                is_target[y * W + x] = 1;
                ty_min = std::min(ty_min, y);
                ty_max = std::max(ty_max, y);
                tx_min = std::min(tx_min, x);
                tx_max = std::max(tx_max, x);
                any_target = true;
            }
        }
    }
    if (!any_target) {
        return;
    }

    // Precompute spatial Gaussian weights within patch.
    std::vector<double> spatial_w(eff_patch * eff_patch, 1.0);
    if (half > 0) {
        const double s2 = 2.0 * static_cast<double>(half * half);
        for (std::size_t dy = 0; dy < eff_patch; ++dy) {
            const double ry = static_cast<double>(dy) - static_cast<double>(half);
            for (std::size_t dx = 0; dx < eff_patch; ++dx) {
                const double rx = static_cast<double>(dx) - static_cast<double>(half);
                spatial_w[dy * eff_patch + dx] = std::exp(-(ry * ry + rx * rx) / s2);
            }
        }
    }

    const std::vector<double> known_orig = lvl.img;

    std::vector<std::size_t> nnf_y(n, 0);
    std::vector<std::size_t> nnf_x(n, 0);
    std::vector<double> nnf_cost(n, std::numeric_limits<double>::infinity());

    auto patch_cost = [&](std::size_t ty, std::size_t tx, std::size_t sy, std::size_t sx, double limit) -> double {
        double ssd = 0.0;
        for (std::size_t dy = 0; dy < eff_patch; ++dy) {
            const std::size_t r_t = ty - half + dy;
            const std::size_t r_s = sy - half + dy;
            for (std::size_t dx = 0; dx < eff_patch; ++dx) {
                const std::size_t c_t = tx - half + dx;
                const std::size_t c_s = sx - half + dx;
                const std::size_t t_pix = r_t * W + c_t;
                const std::size_t s_pix = r_s * W + c_s;
                const double w_know = (lvl.mask[t_pix] == 0) ? 2.0 : 1.0;
                const double* pt = lvl.img.data() + t_pix * channels;
                const double* ps = lvl.img.data() + s_pix * channels;
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    const double diff = pt[ch] - ps[ch];
                    ssd += w_know * diff * diff;
                }
            }
            if (ssd * inv_patch_elems >= limit) {
                return std::numeric_limits<double>::infinity();
            }
        }
        return ssd * inv_patch_elems;
    };

    std::uniform_int_distribution<std::size_t> src_dist(0, src_list.size() - 1);
    for (std::size_t y = ty_min; y <= ty_max; ++y) {
        for (std::size_t x = tx_min; x <= tx_max; ++x) {
            const std::size_t idx = y * W + x;
            if (!is_target[idx]) continue;
            std::size_t pick_pos = src_dist(rng);
            if (src_list.size() > 1 && src_list[pick_pos] == idx) {
                pick_pos = (pick_pos + 1) % src_list.size();
            }
            const std::size_t pick = src_list[pick_pos];
            const std::size_t sy = pick / W;
            const std::size_t sx = pick % W;
            nnf_y[idx] = sy;
            nnf_x[idx] = sx;
            nnf_cost[idx] = patch_cost(y, x, sy, sx, std::numeric_limits<double>::infinity());
        }
    }

    std::vector<double> accum_val(n * channels, 0.0);
    std::vector<double> accum_w(n, 0.0);
    const std::size_t max_radius = std::max<std::size_t>(1, std::max(H, W) / 2);

    for (std::size_t em = 0; em < em_steps; ++em) {
        // Recompute NNF costs on updated image for em > 0.
        if (em > 0) {
            for (std::size_t y = ty_min; y <= ty_max; ++y) {
                for (std::size_t x = tx_min; x <= tx_max; ++x) {
                    const std::size_t idx = y * W + x;
                    if (!is_target[idx]) continue;
                    nnf_cost[idx] = patch_cost(y, x, nnf_y[idx], nnf_x[idx],
                                               std::numeric_limits<double>::infinity());
                }
            }
        }

        // Barnes PatchMatch iterations: alternating scanline propagation + random search.
        for (std::size_t it = 0; it < num_iters; ++it) {
            const bool forward = (it % 2 == 0);
            const std::size_t y_count = ty_max - ty_min + 1;
            const std::size_t x_count = tx_max - tx_min + 1;

            for (std::size_t yi = 0; yi < y_count; ++yi) {
                const std::size_t y = forward ? (ty_min + yi) : (ty_max - yi);
                for (std::size_t xi = 0; xi < x_count; ++xi) {
                    const std::size_t x = forward ? (tx_min + xi) : (tx_max - xi);
                    const std::size_t idx = y * W + x;
                    if (!is_target[idx]) continue;

                    double best_c = nnf_cost[idx];
                    std::size_t best_y = nnf_y[idx];
                    std::size_t best_x = nnf_x[idx];

                    auto try_candidate = [&](std::ptrdiff_t cy, std::ptrdiff_t cx) {
                        if (cy < static_cast<std::ptrdiff_t>(half) ||
                            cy >= static_cast<std::ptrdiff_t>(H - half) ||
                            cx < static_cast<std::ptrdiff_t>(half) ||
                            cx >= static_cast<std::ptrdiff_t>(W - half)) {
                            return;
                        }
                        const std::size_t sy = static_cast<std::size_t>(cy);
                        const std::size_t sx = static_cast<std::size_t>(cx);
                        const std::size_t s_idx = sy * W + sx;
                        if (!valid_src[s_idx]) return;
                        if (src_list.size() > 1 && sy == y && sx == x) return;
                        const double c = patch_cost(y, x, sy, sx, best_c);
                        if (c < best_c) {
                            best_c = c;
                            best_y = sy;
                            best_x = sx;
                        }
                    };

                    // Propagation along scan order.
                    if (forward) {
                        if (y > ty_min && is_target[(y - 1) * W + x]) {
                            const std::size_t n_idx = (y - 1) * W + x;
                            try_candidate(static_cast<std::ptrdiff_t>(nnf_y[n_idx]) + 1,
                                          static_cast<std::ptrdiff_t>(nnf_x[n_idx]));
                        }
                        if (x > tx_min && is_target[y * W + (x - 1)]) {
                            const std::size_t n_idx = y * W + (x - 1);
                            try_candidate(static_cast<std::ptrdiff_t>(nnf_y[n_idx]),
                                          static_cast<std::ptrdiff_t>(nnf_x[n_idx]) + 1);
                        }
                    } else {
                        if (y < ty_max && is_target[(y + 1) * W + x]) {
                            const std::size_t n_idx = (y + 1) * W + x;
                            try_candidate(static_cast<std::ptrdiff_t>(nnf_y[n_idx]) - 1,
                                          static_cast<std::ptrdiff_t>(nnf_x[n_idx]));
                        }
                        if (x < tx_max && is_target[y * W + (x + 1)]) {
                            const std::size_t n_idx = y * W + (x + 1);
                            try_candidate(static_cast<std::ptrdiff_t>(nnf_y[n_idx]),
                                          static_cast<std::ptrdiff_t>(nnf_x[n_idx]) - 1);
                        }
                    }

                    // Random search with exponentially decaying window radius.
                    for (std::size_t rad = max_radius; rad >= 1; rad >>= 1) {
                        const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(rad);
                        const std::ptrdiff_t y_lo = std::max<std::ptrdiff_t>(
                            static_cast<std::ptrdiff_t>(half),
                            static_cast<std::ptrdiff_t>(best_y) - r);
                        const std::ptrdiff_t y_hi = std::min<std::ptrdiff_t>(
                            static_cast<std::ptrdiff_t>(H - half - 1),
                            static_cast<std::ptrdiff_t>(best_y) + r);
                        const std::ptrdiff_t x_lo = std::max<std::ptrdiff_t>(
                            static_cast<std::ptrdiff_t>(half),
                            static_cast<std::ptrdiff_t>(best_x) - r);
                        const std::ptrdiff_t x_hi = std::min<std::ptrdiff_t>(
                            static_cast<std::ptrdiff_t>(W - half - 1),
                            static_cast<std::ptrdiff_t>(best_x) + r);
                        if (y_lo <= y_hi && x_lo <= x_hi) {
                            std::uniform_int_distribution<std::ptrdiff_t> dy_dist(y_lo, y_hi);
                            std::uniform_int_distribution<std::ptrdiff_t> dx_dist(x_lo, x_hi);
                            try_candidate(dy_dist(rng), dx_dist(rng));
                        }
                        if (rad == 1) break;
                    }

                    nnf_cost[idx] = best_c;
                    nnf_y[idx] = best_y;
                    nnf_x[idx] = best_x;
                }
            }
        }

        // EM patch voting reconstruction.
        std::vector<double> costs_sample;
        for (std::size_t y = ty_min; y <= ty_max; ++y) {
            for (std::size_t x = tx_min; x <= tx_max; ++x) {
                const std::size_t idx = y * W + x;
                if (is_target[idx] && std::isfinite(nnf_cost[idx])) {
                    costs_sample.push_back(nnf_cost[idx]);
                }
            }
        }
        double scale_cost = 1e-6;
        if (!costs_sample.empty()) {
            const std::size_t mid = costs_sample.size() / 2;
            std::nth_element(costs_sample.begin(), costs_sample.begin() + static_cast<std::ptrdiff_t>(mid), costs_sample.end());
            scale_cost = std::max(costs_sample[mid], 1e-6);
        }

        std::fill(accum_val.begin(), accum_val.end(), 0.0);
        std::fill(accum_w.begin(), accum_w.end(), 0.0);

        for (std::size_t y = ty_min; y <= ty_max; ++y) {
            for (std::size_t x = tx_min; x <= tx_max; ++x) {
                const std::size_t idx = y * W + x;
                if (!is_target[idx] || !std::isfinite(nnf_cost[idx])) continue;
                const std::size_t sy = nnf_y[idx];
                const std::size_t sx = nnf_x[idx];
                const double sim_w = std::exp(-nnf_cost[idx] / (2.0 * scale_cost));

                for (std::size_t dy = 0; dy < eff_patch; ++dy) {
                    const std::size_t r_t = y - half + dy;
                    const std::size_t r_s = sy - half + dy;
                    for (std::size_t dx = 0; dx < eff_patch; ++dx) {
                        const std::size_t c_t = x - half + dx;
                        const std::size_t t_pix = r_t * W + c_t;
                        if (lvl.mask[t_pix] == 0) continue;

                        const std::size_t c_s = sx - half + dx;
                        const std::size_t s_pix = r_s * W + c_s;
                        const double w = sim_w * spatial_w[dy * eff_patch + dx];
                        accum_w[t_pix] += w;
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            accum_val[t_pix * channels + ch] += w * lvl.img[s_pix * channels + ch];
                        }
                    }
                }
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            if (lvl.mask[i] != 0 && accum_w[i] > 0.0) {
                const double inv_w = 1.0 / accum_w[i];
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    lvl.img[i * channels + ch] = accum_val[i * channels + ch] * inv_w;
                }
            } else if (lvl.mask[i] == 0) {
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    lvl.img[i * channels + ch] = known_orig[i * channels + ch];
                }
            }
        }
    }
}

} // namespace

std::vector<double> inpaint_patchmatch(
    const double* image,
    const std::uint8_t* mask,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const PatchMatchInpaintOptions& options) {
    if (!image || !mask) {
        throw std::invalid_argument("inpaint_patchmatch image and mask must be non-null");
    }
    if (height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("inpaint_patchmatch dimensions and channels must be positive");
    }
    if (options.patch_size < 3 || (options.patch_size % 2) == 0) {
        throw std::invalid_argument("inpaint_patchmatch patch_size must be an odd integer >= 3");
    }
    if (options.num_iters == 0) {
        throw std::invalid_argument("inpaint_patchmatch num_iters must be >= 1");
    }
    if (options.pyramid_levels == 0) {
        throw std::invalid_argument("inpaint_patchmatch pyramid_levels must be >= 1");
    }

    const std::size_t n = height * width;
    const std::size_t total = n * channels;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::domain_error("inpaint_patchmatch image contains non-finite values");
        }
    }

    std::size_t unknown_count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (mask[i] != 0) {
            ++unknown_count;
        }
    }
    std::vector<double> result(image, image + total);
    if (unknown_count == 0 || unknown_count == n) {
        return result;
    }

    // Build Gaussian-like mask-aware image pyramid.
    std::vector<LevelData> pyramid;
    LevelData base;
    base.h = height;
    base.w = width;
    base.img = result;
    base.mask.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        base.mask[i] = (mask[i] != 0) ? 1 : 0;
    }
    pyramid.push_back(std::move(base));

    const std::size_t min_coarse_extent = std::max<std::size_t>(options.patch_size, 5);
    for (std::size_t l = 1; l < options.pyramid_levels; ++l) {
        const auto& prev = pyramid.back();
        const std::size_t nh = (prev.h + 1) / 2;
        const std::size_t nw = (prev.w + 1) / 2;
        if (nh < min_coarse_extent || nw < min_coarse_extent) {
            break;
        }
        pyramid.push_back(downsample_level(prev, channels));
    }

    std::mt19937_64 rng(options.seed);

    // Initialize coarsest level via nearest known pixel + smoothing.
    init_unknown_nearest(pyramid.back(), channels);

    for (std::size_t l = pyramid.size(); l-- > 0;) {
        if (l + 1 < pyramid.size()) {
            upsample_into_unknown(pyramid[l + 1], pyramid[l], channels);
        }
        const std::size_t em_steps = (l == 0) ? 2 : 3;
        run_level_em(pyramid[l], channels, options.patch_size, options.num_iters, em_steps, rng);
    }

    std::vector<double> out = std::move(pyramid[0].img);
    return out;
}

} // namespace slimcv
