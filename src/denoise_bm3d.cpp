#include "slimcv/denoise_bm3d.hpp"
#include "slimcv/fft.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace slimcv {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
constexpr double kInvSqrt3 = 0.57735026918962576450914878050196;
constexpr double kInvSqrt6 = 0.40824829046386301636621401245098;

double bessel_i0(double x) noexcept {
    const double ax = std::abs(x);
    double sum = 1.0;
    double term = 1.0;
    const double half_x2 = 0.25 * ax * ax;
    for (int k = 1; k <= 32; ++k) {
        term *= half_x2 / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term <= sum * 1e-16) {
            break;
        }
    }
    return sum;
}

std::vector<double> make_kaiser_2d(std::size_t patch_size, double beta) {
    std::vector<double> k1d(patch_size, 1.0);
    const double denom = bessel_i0(beta);
    if (patch_size > 1) {
        const double inv_m = 2.0 / static_cast<double>(patch_size - 1);
        for (std::size_t i = 0; i < patch_size; ++i) {
            const double t = static_cast<double>(i) * inv_m - 1.0;
            const double arg = std::max(0.0, 1.0 - t * t);
            k1d[i] = bessel_i0(beta * std::sqrt(arg)) / denom;
        }
    }
    std::vector<double> k2d(patch_size * patch_size);
    for (std::size_t y = 0; y < patch_size; ++y) {
        for (std::size_t x = 0; x < patch_size; ++x) {
            k2d[y * patch_size + x] = k1d[y] * k1d[x];
        }
    }
    return k2d;
}

std::vector<std::size_t> build_grid_coords(std::size_t limit, std::size_t step) {
    std::vector<std::size_t> coords;
    coords.reserve(limit / step + 2);
    for (std::size_t c = 0; c <= limit; c += step) {
        coords.push_back(c);
    }
    if (coords.empty() || coords.back() < limit) {
        coords.push_back(limit);
    }
    return coords;
}

std::size_t reflect_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

void haar_1d_forward(double* data, std::size_t len, double* scratch) noexcept {
    for (std::size_t n = len; n >= 2; n >>= 1) {
        const std::size_t half = n >> 1;
        for (std::size_t i = 0; i < half; ++i) {
            const double a = data[2 * i];
            const double b = data[2 * i + 1];
            scratch[i] = (a + b) * kInvSqrt2;
            scratch[half + i] = (a - b) * kInvSqrt2;
        }
        std::copy_n(scratch, n, data);
    }
}

void haar_1d_inverse(double* data, std::size_t len, double* scratch) noexcept {
    for (std::size_t n = 2; n <= len; n <<= 1) {
        const std::size_t half = n >> 1;
        for (std::size_t i = 0; i < half; ++i) {
            const double a = data[i];
            const double d = data[half + i];
            scratch[2 * i] = (a + d) * kInvSqrt2;
            scratch[2 * i + 1] = (a - d) * kInvSqrt2;
        }
        std::copy_n(scratch, n, data);
    }
}

struct MatchCandidate {
    double sse;
    std::size_t y;
    std::size_t x;
};

struct MatchHeapCmp {
    bool operator()(const MatchCandidate& a, const MatchCandidate& b) const noexcept {
        return a.sse < b.sse;
    }
};

struct RefGroup {
    std::size_t offset = 0;
    std::size_t count = 1;
    std::vector<std::pair<std::size_t, std::size_t>> coords;
};

void find_matches(
    const double* match_plane,
    std::size_t height,
    std::size_t width,
    std::size_t patch_size,
    std::size_t search_window,
    std::size_t max_matches,
    double tau_mse,
    std::size_t ry,
    std::size_t rx,
    std::vector<MatchCandidate>& heap,
    std::vector<std::pair<std::size_t, std::size_t>>& out_coords) {
    out_coords.clear();
    out_coords.emplace_back(ry, rx);
    if (max_matches <= 1) {
        return;
    }

    const std::size_t pp = patch_size * patch_size;
    const double tau_sse = tau_mse * static_cast<double>(pp);
    const std::size_t max_others = max_matches - 1;
    const std::size_t half_win = search_window / 2;

    const std::size_t y_min = (ry > half_win) ? (ry - half_win) : 0;
    const std::size_t y_max = std::min(height - patch_size, ry + half_win);
    const std::size_t x_min = (rx > half_win) ? (rx - half_win) : 0;
    const std::size_t x_max = std::min(width - patch_size, rx + half_win);

    heap.clear();
    double cutoff = tau_sse;

    for (std::size_t cy = y_min; cy <= y_max; ++cy) {
        for (std::size_t cx = x_min; cx <= x_max; ++cx) {
            if (cy == ry && cx == rx) {
                continue;
            }
            double sse = 0.0;
            bool aborted = false;
            for (std::size_t dy = 0; dy < patch_size; ++dy) {
                const double* p_ref = match_plane + (ry + dy) * width + rx;
                const double* p_cand = match_plane + (cy + dy) * width + cx;
                for (std::size_t dx = 0; dx < patch_size; ++dx) {
                    const double diff = p_ref[dx] - p_cand[dx];
                    sse += diff * diff;
                }
                if (sse > cutoff) {
                    aborted = true;
                    break;
                }
            }
            if (aborted || sse > cutoff) {
                continue;
            }
            if (heap.size() < max_others) {
                heap.push_back({sse, cy, cx});
                std::push_heap(heap.begin(), heap.end(), MatchHeapCmp{});
                if (heap.size() == max_others) {
                    cutoff = std::min(tau_sse, heap.front().sse);
                }
            } else if (sse < heap.front().sse) {
                std::pop_heap(heap.begin(), heap.end(), MatchHeapCmp{});
                heap.back() = {sse, cy, cx};
                std::push_heap(heap.begin(), heap.end(), MatchHeapCmp{});
                cutoff = std::min(tau_sse, heap.front().sse);
            }
        }
    }

    const std::size_t total_found = 1 + heap.size();
    const std::size_t keep_k = std::bit_floor(total_found);
    if (keep_k <= 1) {
        return;
    }

    std::sort(heap.begin(), heap.end(), [](const MatchCandidate& a, const MatchCandidate& b) {
        return a.sse < b.sse;
    });
    const std::size_t keep_others = keep_k - 1;
    out_coords.reserve(keep_k);
    for (std::size_t i = 0; i < keep_others; ++i) {
        out_coords.emplace_back(heap[i].y, heap[i].x);
    }
}

void run_bm3d_group(
    const std::vector<std::vector<double>>& noisy_planes,
    std::vector<std::vector<double>>& out_planes,
    std::size_t height,
    std::size_t width,
    double sigma,
    const Bm3dOptions& options) {
    const std::size_t n_ch = noisy_planes.size();
    const std::size_t hw = height * width;
    const std::size_t p = options.patch_size;
    const std::size_t pp = p * p;

    double min_v = noisy_planes[0][0];
    double max_v = noisy_planes[0][0];
    for (std::size_t c = 0; c < n_ch; ++c) {
        for (double v : noisy_planes[c]) {
            min_v = std::min(min_v, v);
            max_v = std::max(max_v, v);
        }
    }
    const double unit = std::max(max_v - min_v, 6.0 * sigma);
    const double tau_ht = std::max(4.5 * sigma * sigma, (0.18 * unit) * (0.18 * unit));
    const double tau_wien = std::max(1.0 * sigma * sigma, (0.08 * unit) * (0.08 * unit));
    constexpr double kLambda3d = 2.7;
    const double thresh_ht = kLambda3d * sigma;
    const double sigma2 = sigma * sigma;

    const auto kaiser = make_kaiser_2d(p, 2.0);
    const auto ry_list = build_grid_coords(height - p, options.step);
    const auto rx_list = build_grid_coords(width - p, options.step);

    std::vector<std::vector<double>> basic_planes(n_ch, std::vector<double>(hw, 0.0));
    std::vector<std::vector<double>> num_bufs(n_ch, std::vector<double>(hw, 0.0));
    std::vector<std::vector<double>> den_bufs(n_ch, std::vector<double>(hw, 0.0));

    std::vector<MatchCandidate> heap;
    std::vector<RefGroup> row_groups(rx_list.size());
    std::vector<double> patch_spatial;
    std::vector<double> patch_dct;
    std::vector<double> basic_spatial;
    std::vector<double> basic_dct;
    std::vector<double> col_noisy(options.max_matches);
    std::vector<double> col_basic(options.max_matches);
    std::vector<double> haar_scratch(options.max_matches);

    // -------------------------------------------------------------------------
    // Stage 1: Collaborative Hard Thresholding (2D DCT + 1D Haar)
    // -------------------------------------------------------------------------
    for (std::size_t ry : ry_list) {
        std::size_t total_k = 0;
        for (std::size_t i = 0; i < rx_list.size(); ++i) {
            row_groups[i].offset = total_k;
            find_matches(
                noisy_planes[0].data(), height, width, p,
                options.search_window, options.max_matches, tau_ht,
                ry, rx_list[i], heap, row_groups[i].coords);
            row_groups[i].count = row_groups[i].coords.size();
            total_k += row_groups[i].count;
        }

        patch_spatial.resize(total_k * pp);
        patch_dct.resize(total_k * pp);
        const std::array<std::size_t, 3> dct_shape{total_k, p, p};
        const std::array<std::size_t, 2> dct_axes{1, 2};

        for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const double* src = noisy_planes[ch].data();
            double* num = num_bufs[ch].data();
            double* den = den_bufs[ch].data();

            for (const auto& grp : row_groups) {
                for (std::size_t k = 0; k < grp.count; ++k) {
                    const std::size_t cy = grp.coords[k].first;
                    const std::size_t cx = grp.coords[k].second;
                    double* dst = patch_spatial.data() + (grp.offset + k) * pp;
                    for (std::size_t dy = 0; dy < p; ++dy) {
                        std::copy_n(src + (cy + dy) * width + cx, p, dst + dy * p);
                    }
                }
            }

            dctn_into(patch_spatial.data(), patch_dct.data(), dct_shape, dct_axes, 2, DctNorm::ortho);

            std::vector<double> group_weights(row_groups.size(), 1.0);
            for (std::size_t gi = 0; gi < row_groups.size(); ++gi) {
                const auto& grp = row_groups[gi];
                const std::size_t K = grp.count;
                std::size_t n_nonzero = 0;

                for (std::size_t f = 0; f < pp; ++f) {
                    for (std::size_t k = 0; k < K; ++k) {
                        col_noisy[k] = patch_dct[(grp.offset + k) * pp + f];
                    }
                    if (K > 1) {
                        haar_1d_forward(col_noisy.data(), K, haar_scratch.data());
                    }
                    for (std::size_t k = 0; k < K; ++k) {
                        if (f == 0 && k == 0) {
                            ++n_nonzero;
                        } else if (std::abs(col_noisy[k]) < thresh_ht) {
                            col_noisy[k] = 0.0;
                        } else {
                            ++n_nonzero;
                        }
                    }
                    if (K > 1) {
                        haar_1d_inverse(col_noisy.data(), K, haar_scratch.data());
                    }
                    for (std::size_t k = 0; k < K; ++k) {
                        patch_dct[(grp.offset + k) * pp + f] = col_noisy[k];
                    }
                }
                group_weights[gi] = 1.0 / static_cast<double>(std::max<std::size_t>(1, n_nonzero));
            }

            idctn_into(patch_dct.data(), patch_spatial.data(), dct_shape, dct_axes, 2, DctNorm::ortho);

            for (std::size_t gi = 0; gi < row_groups.size(); ++gi) {
                const auto& grp = row_groups[gi];
                const double w_grp = group_weights[gi];
                for (std::size_t k = 0; k < grp.count; ++k) {
                    const std::size_t cy = grp.coords[k].first;
                    const std::size_t cx = grp.coords[k].second;
                    const double* rec = patch_spatial.data() + (grp.offset + k) * pp;
                    for (std::size_t dy = 0; dy < p; ++dy) {
                        const std::size_t row_off = (cy + dy) * width + cx;
                        const double* k_row = kaiser.data() + dy * p;
                        const double* r_row = rec + dy * p;
                        for (std::size_t dx = 0; dx < p; ++dx) {
                            const double w = w_grp * k_row[dx];
                            num[row_off + dx] += w * r_row[dx];
                            den[row_off + dx] += w;
                        }
                    }
                }
            }
        }
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
        for (std::size_t i = 0; i < hw; ++i) {
            basic_planes[ch][i] = (den_bufs[ch][i] > 0.0)
                ? (num_bufs[ch][i] / den_bufs[ch][i])
                : noisy_planes[ch][i];
        }
    }

    if (options.stage == Bm3dStage::hard) {
        out_planes = std::move(basic_planes);
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Collaborative Empirical Wiener Filtering
    // -------------------------------------------------------------------------
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
        std::fill(num_bufs[ch].begin(), num_bufs[ch].end(), 0.0);
        std::fill(den_bufs[ch].begin(), den_bufs[ch].end(), 0.0);
    }

    for (std::size_t ry : ry_list) {
        std::size_t total_k = 0;
        for (std::size_t i = 0; i < rx_list.size(); ++i) {
            row_groups[i].offset = total_k;
            find_matches(
                basic_planes[0].data(), height, width, p,
                options.search_window, options.max_matches, tau_wien,
                ry, rx_list[i], heap, row_groups[i].coords);
            row_groups[i].count = row_groups[i].coords.size();
            total_k += row_groups[i].count;
        }

        patch_spatial.resize(total_k * pp);
        patch_dct.resize(total_k * pp);
        basic_spatial.resize(total_k * pp);
        basic_dct.resize(total_k * pp);
        const std::array<std::size_t, 3> dct_shape{total_k, p, p};
        const std::array<std::size_t, 2> dct_axes{1, 2};

        for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const double* src_noisy = noisy_planes[ch].data();
            const double* src_basic = basic_planes[ch].data();
            double* num = num_bufs[ch].data();
            double* den = den_bufs[ch].data();

            for (const auto& grp : row_groups) {
                for (std::size_t k = 0; k < grp.count; ++k) {
                    const std::size_t cy = grp.coords[k].first;
                    const std::size_t cx = grp.coords[k].second;
                    double* dst_n = patch_spatial.data() + (grp.offset + k) * pp;
                    double* dst_b = basic_spatial.data() + (grp.offset + k) * pp;
                    for (std::size_t dy = 0; dy < p; ++dy) {
                        std::copy_n(src_noisy + (cy + dy) * width + cx, p, dst_n + dy * p);
                        std::copy_n(src_basic + (cy + dy) * width + cx, p, dst_b + dy * p);
                    }
                }
            }

            dctn_into(patch_spatial.data(), patch_dct.data(), dct_shape, dct_axes, 2, DctNorm::ortho);
            dctn_into(basic_spatial.data(), basic_dct.data(), dct_shape, dct_axes, 2, DctNorm::ortho);

            std::vector<double> group_weights(row_groups.size(), 1.0);
            for (std::size_t gi = 0; gi < row_groups.size(); ++gi) {
                const auto& grp = row_groups[gi];
                const std::size_t K = grp.count;
                double w_sum = 0.0;

                for (std::size_t f = 0; f < pp; ++f) {
                    for (std::size_t k = 0; k < K; ++k) {
                        col_noisy[k] = patch_dct[(grp.offset + k) * pp + f];
                        col_basic[k] = basic_dct[(grp.offset + k) * pp + f];
                    }
                    if (K > 1) {
                        haar_1d_forward(col_noisy.data(), K, haar_scratch.data());
                        haar_1d_forward(col_basic.data(), K, haar_scratch.data());
                    }
                    for (std::size_t k = 0; k < K; ++k) {
                        double w = 1.0;
                        if (!(f == 0 && k == 0)) {
                            const double b2 = col_basic[k] * col_basic[k];
                            w = b2 / (b2 + sigma2);
                        }
                        col_noisy[k] *= w;
                        w_sum += w * w;
                    }
                    if (K > 1) {
                        haar_1d_inverse(col_noisy.data(), K, haar_scratch.data());
                    }
                    for (std::size_t k = 0; k < K; ++k) {
                        patch_dct[(grp.offset + k) * pp + f] = col_noisy[k];
                    }
                }
                group_weights[gi] = 1.0 / std::max(w_sum, 1e-12);
            }

            idctn_into(patch_dct.data(), patch_spatial.data(), dct_shape, dct_axes, 2, DctNorm::ortho);

            for (std::size_t gi = 0; gi < row_groups.size(); ++gi) {
                const auto& grp = row_groups[gi];
                const double w_grp = group_weights[gi];
                for (std::size_t k = 0; k < grp.count; ++k) {
                    const std::size_t cy = grp.coords[k].first;
                    const std::size_t cx = grp.coords[k].second;
                    const double* rec = patch_spatial.data() + (grp.offset + k) * pp;
                    for (std::size_t dy = 0; dy < p; ++dy) {
                        const std::size_t row_off = (cy + dy) * width + cx;
                        const double* k_row = kaiser.data() + dy * p;
                        const double* r_row = rec + dy * p;
                        for (std::size_t dx = 0; dx < p; ++dx) {
                            const double w = w_grp * k_row[dx];
                            num[row_off + dx] += w * r_row[dx];
                            den[row_off + dx] += w;
                        }
                    }
                }
            }
        }
    }

    out_planes.resize(n_ch);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
        out_planes[ch].resize(hw);
        for (std::size_t i = 0; i < hw; ++i) {
            out_planes[ch][i] = (den_bufs[ch][i] > 0.0)
                ? (num_bufs[ch][i] / den_bufs[ch][i])
                : basic_planes[ch][i];
        }
    }
}

template <typename T>
bool denoise_bm3d_impl(
    const T* image,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma,
    const Bm3dOptions& options) {
    if (!image || !out || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        return false;
    }
    if (options.patch_size < 2 || options.search_window < 1 || options.max_matches < 1 || options.step < 1) {
        return false;
    }
    if (height > std::numeric_limits<std::size_t>::max() / width ||
        (height * width) > std::numeric_limits<std::size_t>::max() / channels) {
        return false;
    }

    const std::size_t hw = height * width;
    const std::size_t total = hw * channels;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(static_cast<double>(image[i]))) {
            return false;
        }
    }

    if (sigma == 0.0) {
        std::copy_n(image, total, out);
        return true;
    }

    const std::size_t eff_h = std::max(height, options.patch_size);
    const std::size_t eff_w = std::max(width, options.patch_size);
    const std::size_t eff_hw = eff_h * eff_w;

    auto extract_plane = [&](std::size_t ch) {
        std::vector<double> plane(eff_hw);
        for (std::size_t y = 0; y < eff_h; ++y) {
            const std::size_t sy = reflect_idx(static_cast<std::ptrdiff_t>(y), height);
            for (std::size_t x = 0; x < eff_w; ++x) {
                const std::size_t sx = reflect_idx(static_cast<std::ptrdiff_t>(x), width);
                plane[y * eff_w + x] = static_cast<double>(image[(sy * width + sx) * channels + ch]);
            }
        }
        return plane;
    };

    if (channels == 3 || channels == 4) {
        // Orthonormal opponent color transform for RGB channels (0, 1, 2)
        std::vector<std::vector<double>> opp_in(3, std::vector<double>(eff_hw));
        for (std::size_t y = 0; y < eff_h; ++y) {
            const std::size_t sy = reflect_idx(static_cast<std::ptrdiff_t>(y), height);
            for (std::size_t x = 0; x < eff_w; ++x) {
                const std::size_t sx = reflect_idx(static_cast<std::ptrdiff_t>(x), width);
                const std::size_t src_off = (sy * width + sx) * channels;
                const double r = static_cast<double>(image[src_off + 0]);
                const double g = static_cast<double>(image[src_off + 1]);
                const double b = static_cast<double>(image[src_off + 2]);
                const std::size_t idx = y * eff_w + x;
                opp_in[0][idx] = (r + g + b) * kInvSqrt3;
                opp_in[1][idx] = (r - b) * kInvSqrt2;
                opp_in[2][idx] = (r - 2.0 * g + b) * kInvSqrt6;
            }
        }
        std::vector<std::vector<double>> opp_out;
        run_bm3d_group(opp_in, opp_out, eff_h, eff_w, sigma, options);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t idx = y * eff_w + x;
                const double yv = opp_out[0][idx];
                const double uv = opp_out[1][idx];
                const double vv = opp_out[2][idx];
                const std::size_t dst_off = (y * width + x) * channels;
                out[dst_off + 0] = static_cast<T>(yv * kInvSqrt3 + uv * kInvSqrt2 + vv * kInvSqrt6);
                out[dst_off + 1] = static_cast<T>(yv * kInvSqrt3 - 2.0 * vv * kInvSqrt6);
                out[dst_off + 2] = static_cast<T>(yv * kInvSqrt3 - uv * kInvSqrt2 + vv * kInvSqrt6);
            }
        }
        if (channels == 4) {
            std::vector<std::vector<double>> alpha_in(1);
            alpha_in[0] = extract_plane(3);
            std::vector<std::vector<double>> alpha_out;
            run_bm3d_group(alpha_in, alpha_out, eff_h, eff_w, sigma, options);
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    out[(y * width + x) * channels + 3] = static_cast<T>(alpha_out[0][y * eff_w + x]);
                }
            }
        }
        return true;
    }

    for (std::size_t ch = 0; ch < channels; ++ch) {
        std::vector<std::vector<double>> ch_in(1);
        ch_in[0] = extract_plane(ch);
        std::vector<std::vector<double>> ch_out;
        run_bm3d_group(ch_in, ch_out, eff_h, eff_w, sigma, options);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                out[(y * width + x) * channels + ch] = static_cast<T>(ch_out[0][y * eff_w + x]);
            }
        }
    }
    return true;
}

} // namespace

bool denoise_bm3d_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma,
    const Bm3dOptions& options) {
    return denoise_bm3d_impl(image, out, height, width, channels, sigma, options);
}

bool denoise_bm3d_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma,
    const Bm3dOptions& options) {
    return denoise_bm3d_impl(image, out, height, width, channels, sigma, options);
}

} // namespace slimcv
