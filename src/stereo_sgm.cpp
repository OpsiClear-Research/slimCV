#include "slimcv/stereo.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {

void sgm_scanline_horiz_u16_avx2(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    std::uint16_t* slot_a,
    std::uint16_t* slot_b,
    std::size_t width,
    std::size_t d_pad,
    bool forward_x,
    std::uint16_t p1,
    std::uint16_t p2) noexcept;

void sgm_scanline_vert_u16_avx2(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    const std::uint16_t* prev_row_base,
    std::uint16_t* curr_row_base,
    std::size_t width,
    std::size_t d_pad,
    std::size_t slot_stride,
    int pred_dx,
    bool is_first_row,
    std::uint16_t p1,
    std::uint16_t p2) noexcept;

} // namespace slimcv::simd
#endif

namespace slimcv {
namespace {

constexpr std::uint16_t kOobCensusCost = 120u;

inline std::uint16_t sat_add_u16(std::uint16_t a, std::uint16_t b) noexcept {
    const std::uint32_t s = static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b);
    return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
}

inline void sgm_dp_init_u16_scalar(
    const std::uint16_t* cost,
    std::uint16_t* curr,
    std::uint32_t* agg,
    std::size_t d_pad) noexcept {
    for (std::size_t k = 0; k < d_pad; ++k) {
        const std::uint16_t c = cost[k];
        curr[k] = c;
        agg[k] += static_cast<std::uint32_t>(c);
    }
}

inline void sgm_dp_step_u16_scalar(
    const std::uint16_t* prev,
    const std::uint16_t* cost,
    std::uint16_t* curr,
    std::uint32_t* agg,
    std::size_t d_pad,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    std::uint16_t m_prev = 0xFFFFu;
    for (std::size_t k = 0; k < d_pad; ++k) {
        if (prev[k] < m_prev) m_prev = prev[k];
    }
    const std::uint16_t p2_base = sat_add_u16(m_prev, p2);
    for (std::size_t k = 0; k < d_pad; ++k) {
        const std::uint16_t c0 = prev[k];
        const std::uint16_t c_left = sat_add_u16(prev[static_cast<std::ptrdiff_t>(k) - 1], p1);
        const std::uint16_t c_right = sat_add_u16(prev[k + 1], p1);
        std::uint16_t m_step = std::min(c0, p2_base);
        m_step = std::min(m_step, c_left);
        m_step = std::min(m_step, c_right);
        const std::uint16_t diff = static_cast<std::uint16_t>(m_step - m_prev);
        const std::uint16_t val = sat_add_u16(cost[k], diff);
        curr[k] = val;
        agg[k] += static_cast<std::uint32_t>(val);
    }
}

void sgm_scanline_horiz_u16_scalar(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    std::uint16_t* slot_a,
    std::uint16_t* slot_b,
    std::size_t width,
    std::size_t d_pad,
    bool forward_x,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    if (width == 0 || d_pad == 0) return;

    std::uint16_t* prev = slot_a;
    std::uint16_t* curr = slot_b;

    if (forward_x) {
        sgm_dp_init_u16_scalar(cost_row, prev, agg_row, d_pad);
        for (std::size_t x = 1; x < width; ++x) {
            sgm_dp_step_u16_scalar(
                prev,
                cost_row + x * d_pad,
                curr,
                agg_row + x * d_pad,
                d_pad, p1, p2);
            std::swap(prev, curr);
        }
    } else {
        const std::size_t last = width - 1;
        sgm_dp_init_u16_scalar(cost_row + last * d_pad, prev, agg_row + last * d_pad, d_pad);
        for (std::size_t x = last; x > 0; --x) {
            const std::size_t xi = x - 1;
            sgm_dp_step_u16_scalar(
                prev,
                cost_row + xi * d_pad,
                curr,
                agg_row + xi * d_pad,
                d_pad, p1, p2);
            std::swap(prev, curr);
        }
    }
}

void sgm_scanline_vert_u16_scalar(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    const std::uint16_t* prev_row_base,
    std::uint16_t* curr_row_base,
    std::size_t width,
    std::size_t d_pad,
    std::size_t slot_stride,
    int pred_dx,
    bool is_first_row,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    if (width == 0 || d_pad == 0) return;

    if (is_first_row) {
        for (std::size_t x = 0; x < width; ++x) {
            sgm_dp_init_u16_scalar(
                cost_row + x * d_pad,
                curr_row_base + x * slot_stride + 16,
                agg_row + x * d_pad,
                d_pad);
        }
        return;
    }

    for (std::size_t x = 0; x < width; ++x) {
        const std::ptrdiff_t src_x = static_cast<std::ptrdiff_t>(x) + static_cast<std::ptrdiff_t>(pred_dx);
        std::uint16_t* curr = curr_row_base + x * slot_stride + 16;
        const std::uint16_t* cost = cost_row + x * d_pad;
        std::uint32_t* agg = agg_row + x * d_pad;

        if (src_x < 0 || src_x >= static_cast<std::ptrdiff_t>(width)) {
            sgm_dp_init_u16_scalar(cost, curr, agg, d_pad);
        } else {
            const std::uint16_t* prev = prev_row_base + static_cast<std::size_t>(src_x) * slot_stride + 16;
            sgm_dp_step_u16_scalar(prev, cost, curr, agg, d_pad, p1, p2);
        }
    }
}

void remove_speckles(
    double* disp,
    std::size_t height,
    std::size_t width,
    double invalid_val,
    int speckle_window_size,
    int speckle_range) {
    if (speckle_window_size <= 0 || speckle_range < 0 || height == 0 || width == 0) {
        return;
    }

    const std::size_t total = height * width;
    const std::size_t min_size = static_cast<std::size_t>(speckle_window_size);
    const double max_diff = static_cast<double>(speckle_range);

    std::vector<std::uint8_t> visited(total, 0);
    std::vector<std::size_t> queue;
    queue.reserve(std::min<std::size_t>(total, 4096));

    auto is_valid = [invalid_val](double d) noexcept {
        return std::isfinite(d) && d > invalid_val + 1e-6;
    };

    for (std::size_t seed = 0; seed < total; ++seed) {
        if (visited[seed] || !is_valid(disp[seed])) continue;

        queue.clear();
        queue.push_back(seed);
        visited[seed] = 1;

        for (std::size_t head = 0; head < queue.size(); ++head) {
            const std::size_t cur = queue[head];
            const std::size_t y = cur / width;
            const std::size_t x = cur % width;
            const double dc = disp[cur];

            auto try_push = [&](std::size_t nb) {
                if (visited[nb]) return;
                const double dn = disp[nb];
                if (!is_valid(dn)) return;
                if (std::abs(dc - dn) <= max_diff) {
                    visited[nb] = 1;
                    queue.push_back(nb);
                }
            };

            if (y > 0) try_push(cur - width);
            if (y + 1 < height) try_push(cur + width);
            if (x > 0) try_push(cur - 1);
            if (x + 1 < width) try_push(cur + 1);
        }

        if (queue.size() < min_size) {
            for (std::size_t idx : queue) {
                disp[idx] = invalid_val;
            }
        }
    }
}

void write_q4_from_double(
    const double* disp_px,
    std::int16_t* disp_q4,
    std::size_t total,
    int min_disparity) noexcept {
    const double invalid_px = static_cast<double>(min_disparity) - 1.0;
    const std::int16_t invalid_q4 = static_cast<std::int16_t>((min_disparity - 1) * 16);
    for (std::size_t i = 0; i < total; ++i) {
        const double d = disp_px[i];
        if (!std::isfinite(d) || d <= invalid_px + 1e-6) {
            disp_q4[i] = invalid_q4;
        } else {
            const long long q = std::llround(d * 16.0);
            const long long clamped = std::clamp<long long>(q, -32768LL, 32767LL);
            disp_q4[i] = static_cast<std::int16_t>(clamped);
        }
    }
}

void prefilter_xsobel_u8(
    const std::uint8_t* src,
    std::uint8_t* dst,
    std::size_t height,
    std::size_t width,
    int cap) noexcept {
    if (cap <= 0) {
        std::memcpy(dst, src, height * width);
        return;
    }
    const int c = std::min(cap, 63);
    const std::ptrdiff_t h = static_cast<std::ptrdiff_t>(height);
    const std::ptrdiff_t w = static_cast<std::ptrdiff_t>(width);

    auto at = [&](std::ptrdiff_t y, std::ptrdiff_t x) noexcept -> int {
        const std::ptrdiff_t yy = std::clamp<std::ptrdiff_t>(y, 0, h - 1);
        const std::ptrdiff_t xx = std::clamp<std::ptrdiff_t>(x, 0, w - 1);
        return static_cast<int>(src[static_cast<std::size_t>(yy) * width + static_cast<std::size_t>(xx)]);
    };

    for (std::ptrdiff_t y = 0; y < h; ++y) {
        for (std::ptrdiff_t x = 0; x < w; ++x) {
            const int g = (at(y - 1, x + 1) - at(y - 1, x - 1))
                        + 2 * (at(y, x + 1) - at(y, x - 1))
                        + (at(y + 1, x + 1) - at(y + 1, x - 1));
            const int clamped = std::clamp(g, -c, c) + c;
            dst[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] =
                static_cast<std::uint8_t>(clamped);
        }
    }
}

void compute_census_u64(
    const std::uint8_t* img,
    std::uint64_t* census,
    std::size_t height,
    std::size_t width,
    int rx,
    int ry,
    int threads) {
    const std::ptrdiff_t h = static_cast<std::ptrdiff_t>(height);
    const std::ptrdiff_t w = static_cast<std::ptrdiff_t>(width);

    detail::partition(height, threads, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
        for (std::size_t yu = y_begin; yu < y_end; ++yu) {
            const std::ptrdiff_t y = static_cast<std::ptrdiff_t>(yu);
            for (std::ptrdiff_t x = 0; x < w; ++x) {
                const std::uint8_t center = img[yu * width + static_cast<std::size_t>(x)];
                std::uint64_t bits = 0;
                int bit = 0;
                for (int dy = -ry; dy <= ry; ++dy) {
                    const std::ptrdiff_t yy = std::clamp<std::ptrdiff_t>(y + dy, 0, h - 1);
                    const std::uint8_t* row_ptr = img + static_cast<std::size_t>(yy) * width;
                    for (int dx = -rx; dx <= rx; ++dx) {
                        if (dy == 0 && dx == 0) continue;
                        const std::ptrdiff_t xx = std::clamp<std::ptrdiff_t>(x + dx, 0, w - 1);
                        if (row_ptr[xx] < center) {
                            bits |= (std::uint64_t{1} << bit);
                        }
                        ++bit;
                    }
                }
                census[yu * width + static_cast<std::size_t>(x)] = bits;
            }
        }
    });
}

void compute_census_cost_row(
    const std::uint64_t* census_l_row,
    const std::uint64_t* census_r_row,
    std::size_t width,
    int min_disp,
    std::size_t num_disp,
    std::size_t d_pad,
    std::uint16_t* cost_row) noexcept {
    for (std::size_t x = 0; x < width; ++x) {
        const std::uint64_t cl = census_l_row[x];
        std::uint16_t* dst = cost_row + x * d_pad;
        for (std::size_t k = 0; k < num_disp; ++k) {
            const std::ptrdiff_t xr =
                static_cast<std::ptrdiff_t>(x) - (static_cast<std::ptrdiff_t>(min_disp) + static_cast<std::ptrdiff_t>(k));
            if (xr >= 0 && xr < static_cast<std::ptrdiff_t>(width)) {
                const std::uint64_t xored = cl ^ census_r_row[static_cast<std::size_t>(xr)];
                dst[k] = static_cast<std::uint16_t>(std::popcount(xored));
            } else {
                dst[k] = kOobCensusCost;
            }
        }
        for (std::size_t k = num_disp; k < d_pad; ++k) {
            dst[k] = 0xFFFFu;
        }
    }
}

void sgm_postprocess_wta(
    const std::uint32_t* agg,
    std::size_t height,
    std::size_t width,
    std::size_t D,
    std::size_t agg_stride,
    const StereoSgmOptions& options,
    int threads,
    double* disparity_out) {
    const int d_min = options.min_disparity;
    const double invalid_val = static_cast<double>(d_min) - 1.0;

    // Left WTA + Uniqueness + Parabolic Subpixel + Optional L-R Consistency Check
    detail::partition(height, threads, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
        std::vector<double> disp_r;
        if (options.disp12_max_diff >= 0) {
            disp_r.resize(width);
        }

        for (std::size_t y = y_begin; y < y_end; ++y) {
            const std::uint32_t* row_agg = agg + y * width * agg_stride;
            double* row_out = disparity_out + y * width;

            for (std::size_t x = 0; x < width; ++x) {
                const std::uint32_t* costs = row_agg + x * agg_stride;
                std::size_t best_k = 0;
                std::uint32_t best_c = costs[0];
                for (std::size_t k = 1; k < D; ++k) {
                    if (costs[k] < best_c) {
                        best_c = costs[k];
                        best_k = k;
                    }
                }

                const std::ptrdiff_t best_d = static_cast<std::ptrdiff_t>(d_min) + static_cast<std::ptrdiff_t>(best_k);
                const std::ptrdiff_t xr = static_cast<std::ptrdiff_t>(x) - best_d;
                if (xr < 0 || xr >= static_cast<std::ptrdiff_t>(width)) {
                    row_out[x] = invalid_val;
                    continue;
                }

                if (options.uniqueness_ratio > 0) {
                    std::uint32_t second_c = std::numeric_limits<std::uint32_t>::max();
                    bool has_second = false;
                    for (std::size_t k = 0; k < D; ++k) {
                        if (k + 1 >= best_k && k <= best_k + 1) continue;
                        if (costs[k] < second_c) {
                            second_c = costs[k];
                            has_second = true;
                        }
                    }
                    if (!has_second ||
                        (best_c == 0 && second_c == 0) ||
                        (static_cast<std::uint64_t>(second_c) * 100ULL <
                         static_cast<std::uint64_t>(best_c) * static_cast<std::uint64_t>(100 + options.uniqueness_ratio))) {
                        row_out[x] = invalid_val;
                        continue;
                    }
                }

                double d_sub = static_cast<double>(best_d);
                if (best_k > 0 && best_k + 1 < D) {
                    const double c_prev = static_cast<double>(costs[best_k - 1]);
                    const double c_curr = static_cast<double>(best_c);
                    const double c_next = static_cast<double>(costs[best_k + 1]);
                    const double denom = 2.0 * (c_prev - 2.0 * c_curr + c_next);
                    if (denom > 1e-12) {
                        d_sub += std::clamp((c_prev - c_next) / denom, -0.5, 0.5);
                    }
                }
                row_out[x] = d_sub;
            }

            if (options.disp12_max_diff >= 0) {
                for (std::size_t xr = 0; xr < width; ++xr) {
                    std::size_t best_k = 0;
                    std::uint32_t best_c = std::numeric_limits<std::uint32_t>::max();
                    bool found = false;
                    for (std::size_t k = 0; k < D; ++k) {
                        const std::ptrdiff_t d = static_cast<std::ptrdiff_t>(d_min) + static_cast<std::ptrdiff_t>(k);
                        const std::ptrdiff_t xl = static_cast<std::ptrdiff_t>(xr) + d;
                        if (xl < 0 || xl >= static_cast<std::ptrdiff_t>(width)) continue;
                        const std::uint32_t c = row_agg[static_cast<std::size_t>(xl) * agg_stride + k];
                        if (!found || c < best_c) {
                            best_c = c;
                            best_k = k;
                            found = true;
                        }
                    }
                    if (!found) {
                        disp_r[xr] = invalid_val;
                        continue;
                    }

                    const std::ptrdiff_t best_d = static_cast<std::ptrdiff_t>(d_min) + static_cast<std::ptrdiff_t>(best_k);
                    double d_sub_r = static_cast<double>(best_d);
                    if (best_k > 0 && best_k + 1 < D) {
                        const std::ptrdiff_t xl_prev = static_cast<std::ptrdiff_t>(xr) + best_d - 1;
                        const std::ptrdiff_t xl_next = static_cast<std::ptrdiff_t>(xr) + best_d + 1;
                        if (xl_prev >= 0 && xl_next < static_cast<std::ptrdiff_t>(width)) {
                            const double c_prev = static_cast<double>(row_agg[static_cast<std::size_t>(xl_prev) * agg_stride + best_k - 1]);
                            const double c_curr = static_cast<double>(best_c);
                            const double c_next = static_cast<double>(row_agg[static_cast<std::size_t>(xl_next) * agg_stride + best_k + 1]);
                            const double denom = 2.0 * (c_prev - 2.0 * c_curr + c_next);
                            if (denom > 1e-12) {
                                d_sub_r += std::clamp((c_prev - c_next) / denom, -0.5, 0.5);
                            }
                        }
                    }
                    disp_r[xr] = d_sub_r;
                }

                const double max_lr_diff = static_cast<double>(options.disp12_max_diff);
                for (std::size_t x = 0; x < width; ++x) {
                    const double dl = row_out[x];
                    if (dl <= invalid_val + 1e-6) continue;
                    const std::ptrdiff_t xr = static_cast<std::ptrdiff_t>(std::llround(static_cast<double>(x) - dl));
                    if (xr < 0 || xr >= static_cast<std::ptrdiff_t>(width)) {
                        row_out[x] = invalid_val;
                        continue;
                    }
                    const double dr = disp_r[static_cast<std::size_t>(xr)];
                    if (dr <= invalid_val + 1e-6 || std::abs(dl - dr) > max_lr_diff) {
                        row_out[x] = invalid_val;
                    }
                }
            }
        }
    });

    remove_speckles(
        disparity_out, height, width, invalid_val,
        options.speckle_window_size, options.speckle_range);
}

bool try_stereo_sgm_cuda(
    const std::uint8_t* left,
    const std::uint8_t* right,
    std::size_t height,
    std::size_t width,
    std::size_t D,
    const StereoSgmOptions& options,
    int threads,
    double* disparity_out) {
    if (D > 8000) {
        return false;
    }
    const std::size_t disp_blocks = D / 16 + 1;
    std::size_t work_units = std::numeric_limits<std::size_t>::max();
    if (height <= std::numeric_limits<std::size_t>::max() / width) {
        const std::size_t hw = height * width;
        if (hw <= std::numeric_limits<std::size_t>::max() / disp_blocks) {
            work_units = hw * disp_blocks;
        }
    }
    const auto gpu_backend = slimcv::gpu::select_gpu_backend(work_units, 131072);
    if (gpu_backend == slimcv::gpu::GpuBackend::cpu) {
        return false;
    }
    if (gpu_backend == slimcv::gpu::GpuBackend::vulkan && D > 512) {
        return false;
    }

    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (height > int_lim / width) return false;
    const std::size_t pixels = height * width;
    if (pixels > int_lim / D) return false;
    const std::size_t total = pixels * D;

    int rx = 2, ry = 2;
    if (options.census_radius == 1) {
        rx = 1; ry = 1;
    } else if (options.census_radius == 2) {
        rx = 2; ry = 2;
    } else if (options.census_radius == 3) {
        rx = 3; ry = 3;
    } else {
        rx = 4; ry = 3;
    }

    std::vector<std::uint64_t> census_l(pixels);
    std::vector<std::uint64_t> census_r(pixels);
    compute_census_u64(left, census_l.data(), height, width, rx, ry, threads);
    compute_census_u64(right, census_r.data(), height, width, rx, ry, threads);

    std::vector<std::uint16_t> cost(total);
    detail::partition(height, threads, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
        for (std::size_t y = y_begin; y < y_end; ++y) {
            compute_census_cost_row(
                census_l.data() + y * width,
                census_r.data() + y * width,
                width, options.min_disparity, D, D,
                cost.data() + y * width * D);
        }
    });

    std::vector<std::uint32_t> agg(total, 0u);
    const std::uint16_t p1 = static_cast<std::uint16_t>(std::min(options.P1, 65535));
    const std::uint16_t p2 = static_cast<std::uint16_t>(std::min(options.P2, 65535));

    struct Dir { int dx; int dy; };
    const Dir dirs_4[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const Dir dirs_5[] = {{1, 0}, {0, 1}, {1, 1}, {-1, 1}, {-1, 0}};
    const Dir dirs_8[] = {{1, 0}, {0, 1}, {1, 1}, {-1, 1}, {-1, 0}, {0, -1}, {-1, -1}, {1, -1}};

    const Dir* active_dirs = dirs_8;
    std::size_t n_dirs = 8;
    if (options.mode == StereoSgmMode::sgm_4path) {
        active_dirs = dirs_4;
        n_dirs = 4;
    } else if (options.mode == StereoSgmMode::sgm_5path) {
        active_dirs = dirs_5;
        n_dirs = 5;
    }

    for (std::size_t i = 0; i < n_dirs; ++i) {
        const bool ok = (gpu_backend == slimcv::gpu::GpuBackend::cuda)
            ? pipeline::backend::cuda_sgm_pass(
                  cost.data(), agg.data(), height, width, D,
                  active_dirs[i].dx, active_dirs[i].dy, p1, p2)
            : pipeline::backend::vulkan_sgm_pass(
                  cost.data(), agg.data(), height, width, D,
                  active_dirs[i].dx, active_dirs[i].dy, p1, p2);
        if (!ok) {
            return false;
        }
    }

    sgm_postprocess_wta(agg.data(), height, width, D, D, options, threads, disparity_out);
    return true;
}

} // namespace

bool stereo_bm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    double* disparity_out,
    const StereoBmOptions& options) {
    if (options.num_disparities <= 0 || options.block_size < 3 || (options.block_size % 2) == 0 ||
        options.uniqueness_ratio < 0 || options.speckle_window_size < 0 ||
        options.speckle_range < 0 || options.prefilter_cap < 0) {
        return false;
    }
    if (height == 0 || width == 0) {
        return true;
    }
    if (!left || !right || !disparity_out) {
        return false;
    }

    const std::size_t D = static_cast<std::size_t>(options.num_disparities);
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(options.block_size / 2);
    const std::ptrdiff_t h = static_cast<std::ptrdiff_t>(height);
    const std::ptrdiff_t w = static_cast<std::ptrdiff_t>(width);
    const int d_min = options.min_disparity;
    const double invalid_val = static_cast<double>(d_min) - 1.0;

    std::vector<std::uint8_t> pf_l(height * width);
    std::vector<std::uint8_t> pf_r(height * width);
    prefilter_xsobel_u8(left, pf_l.data(), height, width, options.prefilter_cap);
    prefilter_xsobel_u8(right, pf_r.data(), height, width, options.prefilter_cap);

    const int oob_penalty = (options.prefilter_cap > 0) ? (2 * std::min(options.prefilter_cap, 63) + 1) : 255;

    auto pixel_cost = [&](std::ptrdiff_t yy, std::ptrdiff_t xx, std::size_t k) noexcept -> std::uint32_t {
        const std::ptrdiff_t cy = std::clamp<std::ptrdiff_t>(yy, 0, h - 1);
        const std::ptrdiff_t cx = std::clamp<std::ptrdiff_t>(xx, 0, w - 1);
        const std::ptrdiff_t d = static_cast<std::ptrdiff_t>(d_min) + static_cast<std::ptrdiff_t>(k);
        const std::ptrdiff_t xr = cx - d;
        if (xr < 0 || xr >= w) {
            return static_cast<std::uint32_t>(oob_penalty);
        }
        const int vl = static_cast<int>(pf_l[static_cast<std::size_t>(cy) * width + static_cast<std::size_t>(cx)]);
        const int vr = static_cast<int>(pf_r[static_cast<std::size_t>(cy) * width + static_cast<std::size_t>(xr)]);
        return static_cast<std::uint32_t>(std::abs(vl - vr));
    };

    // O(W * D) rolling column sums for sliding block_size x block_size SAD.
    std::vector<std::uint32_t> col_sum(width * D, 0);
    for (std::ptrdiff_t dy = -r; dy <= r; ++dy) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t k = 0; k < D; ++k) {
                col_sum[x * D + k] += pixel_cost(dy, static_cast<std::ptrdiff_t>(x), k);
            }
        }
    }

    std::vector<std::uint32_t> box_row(width * D, 0);
    std::vector<std::uint32_t> acc(D, 0);

    for (std::size_t y = 0; y < height; ++y) {
        // Horizontal sliding box sum over col_sum
        std::fill(acc.begin(), acc.end(), 0u);
        for (std::ptrdiff_t dx = -r; dx <= r; ++dx) {
            const std::size_t cx = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(dx, 0, w - 1));
            for (std::size_t k = 0; k < D; ++k) {
                acc[k] += col_sum[cx * D + k];
            }
        }
        std::memcpy(box_row.data(), acc.data(), D * sizeof(std::uint32_t));

        for (std::ptrdiff_t x = 1; x < w; ++x) {
            const std::size_t x_add = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(x + r, 0, w - 1));
            const std::size_t x_sub = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(x - r - 1, 0, w - 1));
            const std::uint32_t* add_p = col_sum.data() + x_add * D;
            const std::uint32_t* sub_p = col_sum.data() + x_sub * D;
            std::uint32_t* dst_p = box_row.data() + static_cast<std::size_t>(x) * D;
            for (std::size_t k = 0; k < D; ++k) {
                acc[k] = acc[k] + add_p[k] - sub_p[k];
                dst_p[k] = acc[k];
            }
        }

        // Winner-take-all + uniqueness + parabolic subpixel
        for (std::size_t x = 0; x < width; ++x) {
            const std::uint32_t* costs = box_row.data() + x * D;
            std::size_t best_k = 0;
            std::uint32_t best_c = costs[0];
            for (std::size_t k = 1; k < D; ++k) {
                if (costs[k] < best_c) {
                    best_c = costs[k];
                    best_k = k;
                }
            }

            const std::ptrdiff_t best_d = static_cast<std::ptrdiff_t>(d_min) + static_cast<std::ptrdiff_t>(best_k);
            const std::ptrdiff_t xr = static_cast<std::ptrdiff_t>(x) - best_d;
            if (xr < 0 || xr >= w) {
                disparity_out[y * width + x] = invalid_val;
                continue;
            }

            if (options.uniqueness_ratio > 0) {
                std::uint32_t second_c = std::numeric_limits<std::uint32_t>::max();
                bool has_second = false;
                for (std::size_t k = 0; k < D; ++k) {
                    if (k + 1 >= best_k && k <= best_k + 1) continue;
                    if (costs[k] < second_c) {
                        second_c = costs[k];
                        has_second = true;
                    }
                }
                if (!has_second ||
                    (best_c == 0 && second_c == 0) ||
                    (static_cast<std::uint64_t>(second_c) * 100ULL <
                     static_cast<std::uint64_t>(best_c) * static_cast<std::uint64_t>(100 + options.uniqueness_ratio))) {
                    disparity_out[y * width + x] = invalid_val;
                    continue;
                }
            }

            double d_sub = static_cast<double>(best_d);
            if (best_k > 0 && best_k + 1 < D) {
                const double c_prev = static_cast<double>(costs[best_k - 1]);
                const double c_curr = static_cast<double>(best_c);
                const double c_next = static_cast<double>(costs[best_k + 1]);
                const double denom = 2.0 * (c_prev - 2.0 * c_curr + c_next);
                if (denom > 1e-12) {
                    d_sub += std::clamp((c_prev - c_next) / denom, -0.5, 0.5);
                }
            }
            disparity_out[y * width + x] = d_sub;
        }

        // Advance rolling column sum to row y + 1
        if (y + 1 < height) {
            const std::ptrdiff_t y_add = static_cast<std::ptrdiff_t>(y) + 1 + r;
            const std::ptrdiff_t y_sub = static_cast<std::ptrdiff_t>(y) - r;
            for (std::size_t x = 0; x < width; ++x) {
                const std::ptrdiff_t xx = static_cast<std::ptrdiff_t>(x);
                for (std::size_t k = 0; k < D; ++k) {
                    col_sum[x * D + k] = col_sum[x * D + k] + pixel_cost(y_add, xx, k) - pixel_cost(y_sub, xx, k);
                }
            }
        }
    }

    remove_speckles(
        disparity_out, height, width, invalid_val,
        options.speckle_window_size, options.speckle_range);

    return true;
}

bool stereo_bm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    std::int16_t* disparity_q4_out,
    const StereoBmOptions& options) {
    if (height == 0 || width == 0) {
        return stereo_bm_into(left, right, height, width, static_cast<double*>(nullptr), options);
    }
    if (!disparity_q4_out) return false;
    std::vector<double> tmp(height * width);
    if (!stereo_bm_into(left, right, height, width, tmp.data(), options)) {
        return false;
    }
    write_q4_from_double(tmp.data(), disparity_q4_out, height * width, options.min_disparity);
    return true;
}

bool stereo_sgm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    double* disparity_out,
    const StereoSgmOptions& options) {
    if (options.num_disparities <= 0 || options.P1 < 0 || options.P2 < options.P1 ||
        options.census_radius < 1 || options.uniqueness_ratio < 0 ||
        options.speckle_window_size < 0 || options.speckle_range < 0) {
        return false;
    }
    if (height == 0 || width == 0) {
        return true;
    }
    if (!left || !right || !disparity_out) {
        return false;
    }

    const int threads = slimcv::get_num_threads();
    const std::size_t D = static_cast<std::size_t>(options.num_disparities);
    if (try_stereo_sgm_cuda(left, right, height, width, D, options, threads, disparity_out)) {
        return true;
    }
    const std::size_t d_pad = ((D + 15) / 16) * 16;
    const std::size_t slot_stride = d_pad + 32;
    const std::uint16_t p1 = static_cast<std::uint16_t>(std::min(options.P1, 65535));
    const std::uint16_t p2 = static_cast<std::uint16_t>(std::min(options.P2, 65535));

    // Census radii: r=1 -> 3x3 (8b), r=2 -> 5x5 (24b), r=3 -> 7x7 (48b), r>=4 -> 9x7 (62b)
    int rx = 2, ry = 2;
    if (options.census_radius == 1) {
        rx = 1; ry = 1;
    } else if (options.census_radius == 2) {
        rx = 2; ry = 2;
    } else if (options.census_radius == 3) {
        rx = 3; ry = 3;
    } else {
        rx = 4; ry = 3;
    }

    std::vector<std::uint64_t> census_l(height * width);
    std::vector<std::uint64_t> census_r(height * width);
    compute_census_u64(left, census_l.data(), height, width, rx, ry, threads);
    compute_census_u64(right, census_r.data(), height, width, rx, ry, threads);

    // Aggregated cost S(y, x, d) accumulated across all paths in uint32_t.
    std::vector<std::uint32_t> agg(height * width * d_pad, 0u);
    std::vector<std::uint16_t> cost_row(width * d_pad, 0xFFFFu);

    // O(W * D) ping-pong DP buffers with 16x 0xFFFF sentinels before and after each slot.
    std::vector<std::uint16_t> h_slot_a(slot_stride, 0xFFFFu);
    std::vector<std::uint16_t> h_slot_b(slot_stride, 0xFFFFu);

    const bool use_5path = (options.mode == StereoSgmMode::sgm_5path);
    const bool use_8path = (options.mode == StereoSgmMode::sgm_8path);

    // 3 vertical/diagonal directions per pass when 5/8-path, or 1 when 4-path
    const int num_vert_dirs = (use_5path || use_8path) ? 3 : 1;
    std::vector<std::vector<std::uint16_t>> v_prev(static_cast<std::size_t>(num_vert_dirs));
    std::vector<std::vector<std::uint16_t>> v_curr(static_cast<std::size_t>(num_vert_dirs));
    for (int i = 0; i < num_vert_dirs; ++i) {
        v_prev[static_cast<std::size_t>(i)].assign(width * slot_stride, 0xFFFFu);
        v_curr[static_cast<std::size_t>(i)].assign(width * slot_stride, 0xFFFFu);
    }

#ifdef SLIMCV_AVX2
    const bool use_avx2 = slimcv::has_avx2();
#else
    constexpr bool use_avx2 = false;
#endif

    auto run_horiz = [&](const std::uint16_t* c_row, std::uint32_t* a_row, bool forward_x) {
#ifdef SLIMCV_AVX2
        if (use_avx2) {
            slimcv::simd::sgm_scanline_horiz_u16_avx2(
                c_row, a_row, h_slot_a.data() + 16, h_slot_b.data() + 16,
                width, d_pad, forward_x, p1, p2);
            return;
        }
#endif
        sgm_scanline_horiz_u16_scalar(
            c_row, a_row, h_slot_a.data() + 16, h_slot_b.data() + 16,
            width, d_pad, forward_x, p1, p2);
    };

    auto run_vert = [&](const std::uint16_t* c_row, std::uint32_t* a_row,
                        const std::uint16_t* prev_base, std::uint16_t* curr_base,
                        int pred_dx, bool is_first_row) {
#ifdef SLIMCV_AVX2
        if (use_avx2) {
            slimcv::simd::sgm_scanline_vert_u16_avx2(
                c_row, a_row, prev_base, curr_base,
                width, d_pad, slot_stride, pred_dx, is_first_row, p1, p2);
            return;
        }
#endif
        sgm_scanline_vert_u16_scalar(
            c_row, a_row, prev_base, curr_base,
            width, d_pad, slot_stride, pred_dx, is_first_row, p1, p2);
    };

    // Forward pass: y = 0 .. height - 1 (L->R, T->B, and optionally TL->BR, TR->BL)
    const int fwd_dx[3] = {0, -1, 1};
    for (std::size_t y = 0; y < height; ++y) {
        compute_census_cost_row(
            census_l.data() + y * width,
            census_r.data() + y * width,
            width, options.min_disparity, D, d_pad, cost_row.data());
        std::uint32_t* agg_row = agg.data() + y * width * d_pad;

        run_horiz(cost_row.data(), agg_row, true);
        for (int dir = 0; dir < num_vert_dirs; ++dir) {
            const std::size_t di = static_cast<std::size_t>(dir);
            run_vert(cost_row.data(), agg_row,
                     v_prev[di].data(), v_curr[di].data(),
                     fwd_dx[dir], y == 0);
            v_prev[di].swap(v_curr[di]);
        }
    }

    // Backward pass: y = height - 1 .. 0 (R->L, and for 4/8-path: B->T, BR->TL, BL->TR)
    const int bwd_dx[3] = {0, 1, -1};
    const int num_bwd_vert = use_8path ? 3 : (use_5path ? 0 : 1);
    for (std::size_t yr = height; yr > 0; --yr) {
        const std::size_t y = yr - 1;
        compute_census_cost_row(
            census_l.data() + y * width,
            census_r.data() + y * width,
            width, options.min_disparity, D, d_pad, cost_row.data());
        std::uint32_t* agg_row = agg.data() + y * width * d_pad;

        run_horiz(cost_row.data(), agg_row, false);
        for (int dir = 0; dir < num_bwd_vert; ++dir) {
            const std::size_t di = static_cast<std::size_t>(dir);
            run_vert(cost_row.data(), agg_row,
                     v_prev[di].data(), v_curr[di].data(),
                     bwd_dx[dir], yr == height);
            v_prev[di].swap(v_curr[di]);
        }
    }

    sgm_postprocess_wta(agg.data(), height, width, D, d_pad, options, threads, disparity_out);
    return true;
}

bool stereo_sgm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    std::int16_t* disparity_q4_out,
    const StereoSgmOptions& options) {
    if (height == 0 || width == 0) {
        return stereo_sgm_into(left, right, height, width, static_cast<double*>(nullptr), options);
    }
    if (!disparity_q4_out) return false;
    std::vector<double> tmp(height * width);
    if (!stereo_sgm_into(left, right, height, width, tmp.data(), options)) {
        return false;
    }
    write_q4_from_double(tmp.data(), disparity_q4_out, height * width, options.min_disparity);
    return true;
}

bool filter_disparity_wls_into(
    const double* disparity,
    const double* guide,
    std::size_t height, std::size_t width, std::size_t guide_channels,
    double* out,
    double lambda_reg,
    double sigma_color,
    int min_disparity) {
    if (!std::isfinite(lambda_reg) || lambda_reg < 0.0 ||
        !std::isfinite(sigma_color) || sigma_color <= 0.0 ||
        guide_channels == 0) {
        return false;
    }
    if (height == 0 || width == 0) {
        return true;
    }
    if (!disparity || !guide || !out) {
        return false;
    }

    const double min_disp = static_cast<double>(min_disparity);
    const double invalid_val = min_disp - 1.0;
    const std::size_t total = height * width;
    std::vector<double> num(total);
    std::vector<double> den(total);

    for (std::size_t i = 0; i < total; ++i) {
        const double d = disparity[i];
        if (std::isfinite(d) && d >= min_disp) {
            num[i] = d;
            den[i] = 1.0;
        }
    }

    // Precompute edge-stopping affinities from guide image.
    const double inv_sigma = 1.0 / sigma_color;
    const double inv_ch = 1.0 / static_cast<double>(guide_channels);

    std::vector<double> ax(total, 0.0);
    std::vector<double> ay(total, 0.0);

    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x + 1 < width; ++x) {
            const std::size_t idx = y * width + x;
            const double* g0 = guide + idx * guide_channels;
            const double* g1 = guide + (idx + 1) * guide_channels;
            double diff = 0.0;
            for (std::size_t c = 0; c < guide_channels; ++c) {
                diff += std::abs(g0[c] - g1[c]);
            }
            ax[idx] = std::exp(-(diff * inv_ch) * inv_sigma);
        }
    }

    for (std::size_t y = 0; y + 1 < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double* g0 = guide + idx * guide_channels;
            const double* g1 = guide + (idx + width) * guide_channels;
            double diff = 0.0;
            for (std::size_t c = 0; c < guide_channels; ++c) {
                diff += std::abs(g0[c] - g1[c]);
            }
            ay[idx] = std::exp(-(diff * inv_ch) * inv_sigma);
        }
    }

    constexpr int kIterations = 3;
    const std::size_t max_dim = std::max(height, width);
    std::vector<double> c_prime(max_dim);
    std::vector<double> rhs_n(max_dim);
    std::vector<double> rhs_d(max_dim);

    for (int iter = 0; iter < kIterations; ++iter) {
        const double lambda_t =
            lambda_reg * 1.5 * std::pow(4.0, static_cast<double>(kIterations - 1 - iter)) / 63.0;

        // Horizontal 1D tridiagonal WLS sweeps
        if (width > 1) {
            for (std::size_t y = 0; y < height; ++y) {
                const std::size_t row_off = y * width;
                double s_prev = 0.0;
                for (std::size_t x = 0; x < width; ++x) {
                    const double s_next = (x + 1 < width) ? (lambda_t * ax[row_off + x]) : 0.0;
                    const double diag = 1.0 + s_prev + s_next;
                    const double upper = -s_next;
                    const double lower = -s_prev;

                    const double denom = (x == 0) ? diag : (diag - lower * c_prime[x - 1]);
                    const double inv_denom = 1.0 / denom;
                    c_prime[x] = (x + 1 < width) ? (upper * inv_denom) : 0.0;

                    if (x == 0) {
                        rhs_n[0] = num[row_off] * inv_denom;
                        rhs_d[0] = den[row_off] * inv_denom;
                    } else {
                        rhs_n[x] = (num[row_off + x] - lower * rhs_n[x - 1]) * inv_denom;
                        rhs_d[x] = (den[row_off + x] - lower * rhs_d[x - 1]) * inv_denom;
                    }
                    s_prev = s_next;
                }

                num[row_off + width - 1] = rhs_n[width - 1];
                den[row_off + width - 1] = rhs_d[width - 1];
                for (std::size_t xr = width - 1; xr > 0; --xr) {
                    const std::size_t x = xr - 1;
                    const double cp = c_prime[x];
                    num[row_off + x] = rhs_n[x] - cp * num[row_off + x + 1];
                    den[row_off + x] = rhs_d[x] - cp * den[row_off + x + 1];
                }
            }
        }

        // Vertical 1D tridiagonal WLS sweeps
        if (height > 1) {
            for (std::size_t x = 0; x < width; ++x) {
                double s_prev = 0.0;
                for (std::size_t y = 0; y < height; ++y) {
                    const std::size_t idx = y * width + x;
                    const double s_next = (y + 1 < height) ? (lambda_t * ay[idx]) : 0.0;
                    const double diag = 1.0 + s_prev + s_next;
                    const double upper = -s_next;
                    const double lower = -s_prev;

                    const double denom = (y == 0) ? diag : (diag - lower * c_prime[y - 1]);
                    const double inv_denom = 1.0 / denom;
                    c_prime[y] = (y + 1 < height) ? (upper * inv_denom) : 0.0;

                    if (y == 0) {
                        rhs_n[0] = num[idx] * inv_denom;
                        rhs_d[0] = den[idx] * inv_denom;
                    } else {
                        rhs_n[y] = (num[idx] - lower * rhs_n[y - 1]) * inv_denom;
                        rhs_d[y] = (den[idx] - lower * rhs_d[y - 1]) * inv_denom;
                    }
                    s_prev = s_next;
                }

                const std::size_t last_idx = (height - 1) * width + x;
                num[last_idx] = rhs_n[height - 1];
                den[last_idx] = rhs_d[height - 1];
                for (std::size_t yr = height - 1; yr > 0; --yr) {
                    const std::size_t y = yr - 1;
                    const std::size_t idx = y * width + x;
                    const double cp = c_prime[y];
                    num[idx] = rhs_n[y] - cp * num[idx + width];
                    den[idx] = rhs_d[y] - cp * den[idx + width];
                }
            }
        }
    }

    for (std::size_t i = 0; i < total; ++i) {
        // Roundoff in the weighted mean must not turn a valid minimum into a hole.
        out[i] = den[i] > 1e-12 ? std::max(num[i] / den[i], min_disp) : invalid_val;
    }

    return true;
}

} // namespace slimcv
