#include <slimcv/corner_fast.hpp>
#include <slimcv/agast.hpp>
#include <slimcv/runtime.hpp>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace slimcv {
namespace {

constexpr int kRingDy[16] = {
    0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
constexpr int kRingDx[16] = {
    3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

template <typename T>
bool fast_ring_accept(const T* center, const int (&offsets)[16], int n, T hi, T lo) noexcept {
    if (n == 9) {
        return detail::eval_id3_dag(detail::kId3Fast9, [&](int k) noexcept -> int {
            const T v = center[offsets[k]];
            return (v > hi) ? 1 : ((v < lo) ? -1 : 0);
        });
    }
    if (n == 12) {
        return detail::eval_id3_dag(detail::kId3Fast12, [&](int k) noexcept -> int {
            const T v = center[offsets[k]];
            return (v > hi) ? 1 : ((v < lo) ? -1 : 0);
        });
    }

    if (n >= 12) {
        const T v0 = center[offsets[0]];
        const T v4 = center[offsets[4]];
        const T v8 = center[offsets[8]];
        const T v12 = center[offsets[12]];
        const int bright = (v0 > hi) + (v4 > hi) + (v8 > hi) + (v12 > hi);
        const int dark = (v0 < lo) + (v4 < lo) + (v8 < lo) + (v12 < lo);
        if (bright < 3 && dark < 3) {
            return false;
        }
    } else if (n >= 9) {
        const T v0 = center[offsets[0]];
        const T v4 = center[offsets[4]];
        const T v8 = center[offsets[8]];
        const T v12 = center[offsets[12]];
        const bool b0 = v0 > hi, b4 = v4 > hi, b8 = v8 > hi, b12 = v12 > hi;
        const bool d0 = v0 < lo, d4 = v4 < lo, d8 = v8 < lo, d12 = v12 < lo;
        const bool ok_b = (b0 && b4) || (b4 && b8) || (b8 && b12) || (b12 && b0);
        const bool ok_d = (d0 && d4) || (d4 && d8) || (d8 && d12) || (d12 && d0);
        if (!ok_b && !ok_d) {
            return false;
        }
    }

    int bright_run = 0;
    int dark_run = 0;
    for (int k = 0; k < 32; ++k) {
        const T v = center[offsets[k & 15]];
        bright_run = (v > hi) ? (bright_run + 1) : 0;
        dark_run = (v < lo) ? (dark_run + 1) : 0;
        if (bright_run >= n || dark_run >= n) {
            return true;
        }
    }
    return false;
}

template <typename T>
bool corner_fast_impl(const T* pixels, std::size_t rows, std::size_t columns,
    int n, T threshold, T* response) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    std::fill_n(response, rows * columns, T(0));
    if (rows < 7 || columns < 7) {
        return true;
    }

    const int height = static_cast<int>(rows);
    const int width = static_cast<int>(columns);
    int offsets[16];
    for (int k = 0; k < 16; ++k) {
        offsets[k] = kRingDy[k] * width + kRingDx[k];
    }

    for (int r = 3; r < height - 3; ++r) {
        for (int c = 3; c < width - 3; ++c) {
            const T* center = pixels + r * width + c;
            const T cp = *center;
            const T hi = cp + threshold;
            const T lo = cp - threshold;
            if (fast_ring_accept(center, offsets, n, hi, lo)) {
                T score = T(0);
                for (int k = 0; k < 16; ++k) {
                    score += std::abs(center[offsets[k]] - cp);
                }
                response[r * width + c] = score;
            }
        }
    }
    return true;
}

inline void verify_and_score_u8_candidate(
    const std::uint8_t* center, double* out_cell, const int (&offsets)[16],
    int n, double threshold, const double (&recip_lut)[256]) noexcept {
    const double cp = recip_lut[*center];
    const double hi = cp + threshold;
    const double lo = cp - threshold;

    bool accepted = false;
    if (n == 9) {
        accepted = detail::eval_id3_dag(detail::kId3Fast9, [&](int k) noexcept -> int {
            const double v = recip_lut[center[offsets[k]]];
            return (v > hi) ? 1 : ((v < lo) ? -1 : 0);
        });
    } else if (n == 12) {
        accepted = detail::eval_id3_dag(detail::kId3Fast12, [&](int k) noexcept -> int {
            const double v = recip_lut[center[offsets[k]]];
            return (v > hi) ? 1 : ((v < lo) ? -1 : 0);
        });
    } else {
        int bright_run = 0;
        int dark_run = 0;
        for (int k = 0; k < 32; ++k) {
            const double v = recip_lut[center[offsets[k & 15]]];
            bright_run = (v > hi) ? (bright_run + 1) : 0;
            dark_run = (v < lo) ? (dark_run + 1) : 0;
            if (bright_run >= n || dark_run >= n) {
                accepted = true;
                break;
            }
        }
    }

    if (accepted) {
        double score = 0.0;
        for (int k = 0; k < 16; ++k) {
            score += std::abs(recip_lut[center[offsets[k]]] - cp);
        }
        *out_cell = score;
    }
}

template <typename T>
bool valid_floating_inputs(const T* pixels, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const T v = pixels[i];
        if (!std::isfinite(v) || v < T(-256) || v > T(256)) {
            return false;
        }
    }
    return true;
}

bool valid_common(const void* image, const void* response, std::size_t rows,
    std::size_t columns, int n, double threshold) {
    return image && response && corner_fast_shape_supported(rows, columns)
        && n >= corner_fast_min_n && n <= corner_fast_max_n
        && std::isfinite(threshold) && threshold >= 0.0
        && threshold <= corner_fast_max_threshold
        && std::fegetround() == FE_TONEAREST;
}

}  // namespace

bool corner_fast_u8_into(const std::uint8_t* image, std::size_t rows,
    std::size_t columns, int n, double threshold, double* response) {
    if (!valid_common(image, response, rows, columns, n, threshold)) {
        return false;
    }
    std::fill_n(response, rows * columns, 0.0);
    if (rows < 7 || columns < 7 || threshold >= 1.5) {
        return true;
    }

    constexpr double reciprocal = 1.0 / 255.0;
    double recip_lut[256];
    for (int i = 0; i < 256; ++i) {
        recip_lut[i] = static_cast<double>(i) * reciprocal;
    }

    const double scaled = threshold * 255.0;
    const int t_fast = (scaled > 1.0) ? static_cast<int>(std::floor(scaled - 1e-6)) : 0;
    if (t_fast >= 255) {
        return true;
    }

    const int height = static_cast<int>(rows);
    const int width = static_cast<int>(columns);
    int offsets[16];
    for (int k = 0; k < 16; ++k) {
        offsets[k] = kRingDy[k] * width + kRingDx[k];
    }

#ifdef SLIMCV_AVX2
    const bool use_avx2 = (t_fast >= 1) && has_avx2();
#endif

    for (int r = 3; r < height - 3; ++r) {
        const std::uint8_t* row_in = image + static_cast<std::size_t>(r) * width;
        double* row_out = response + static_cast<std::size_t>(r) * width;
        int c = 3;

#ifdef SLIMCV_AVX2
        if (use_avx2) {
            const std::uint8_t t_u8 = static_cast<std::uint8_t>(t_fast);
            for (; c + 16 <= width - 3; c += 16) {
                std::uint16_t mask = simd::fast_u8_bitmask_16_avx2(row_in + c, width, t_u8, n);
                while (mask != 0) {
                    const int bit = std::countr_zero(mask);
                    verify_and_score_u8_candidate(
                        row_in + c + bit, row_out + c + bit, offsets, n, threshold, recip_lut);
                    mask &= static_cast<std::uint16_t>(mask - 1);
                }
            }
        }
#endif

        for (; c < width - 3; ++c) {
            const std::uint8_t* center = row_in + c;
            if (t_fast >= 1 && (n == 9 || n == 12)) {
                const int cp_i = static_cast<int>(*center);
                const int hi_i = cp_i + t_fast;
                const int lo_i = cp_i - t_fast;
                const detail::Id3Node* tree = (n == 9) ? detail::kId3Fast9 : detail::kId3Fast12;
                const bool may_pass = detail::eval_id3_dag(tree, [&](int k) noexcept -> int {
                    const int v = static_cast<int>(center[offsets[k]]);
                    return (v > hi_i) ? 1 : ((v < lo_i) ? -1 : 0);
                });
                if (!may_pass) {
                    continue;
                }
            }
            verify_and_score_u8_candidate(
                center, row_out + c, offsets, n, threshold, recip_lut);
        }
    }
    return true;
}

bool corner_fast_f32_into(const float* image, std::size_t rows,
    std::size_t columns, int n, float threshold, float* response) {
    if (!valid_common(image, response, rows, columns, n, static_cast<double>(threshold))
        || !valid_floating_inputs(image, rows * columns)) {
        return false;
    }
    return corner_fast_impl(image, rows, columns, n, threshold, response);
}

bool corner_fast_f64_into(const double* image, std::size_t rows,
    std::size_t columns, int n, double threshold, double* response) {
    if (!valid_common(image, response, rows, columns, n, threshold)
        || !valid_floating_inputs(image, rows * columns)) {
        return false;
    }
    return corner_fast_impl(image, rows, columns, n, threshold, response);
}

}  // namespace slimcv

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
