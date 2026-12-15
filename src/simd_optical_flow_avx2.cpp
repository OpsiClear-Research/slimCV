#include "slimcv/optical_flow_fast.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace slimcv::simd {

namespace {

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s1 = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s1);
    const __m128 s2 = _mm_add_ps(s1, shuf);
    const __m128 shuf2 = _mm_movehl_ps(s2, s2);
    const __m128 s3 = _mm_add_ss(s2, shuf2);
    return _mm_cvtss_f32(s3);
}

inline float sample_clamped_scalar(
    const float* img,
    std::size_t height,
    std::size_t width,
    float x,
    float y) noexcept {
    const float max_x = static_cast<float>(width - 1);
    const float max_y = static_cast<float>(height - 1);
    const float cx = std::clamp(x, 0.0f, max_x);
    const float cy = std::clamp(y, 0.0f, max_y);
    const std::size_t x0 = static_cast<std::size_t>(cx);
    const std::size_t y0 = static_cast<std::size_t>(cy);
    const std::size_t x1 = (x0 + 1 < width) ? (x0 + 1) : x0;
    const std::size_t y1 = (y0 + 1 < height) ? (y0 + 1) : y0;
    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const float* r0 = img + y0 * width;
    const float* r1 = img + y1 * width;
    const float a = r0[x0] * (1.0f - fx) + r0[x1] * fx;
    const float b = r1[x0] * (1.0f - fx) + r1[x1] * fx;
    return a * (1.0f - fy) + b * fy;
}

} // namespace

void dis_patch_template_stats_avx2(
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float& sum_tx,
    float& sum_ty,
    float& sum_txx,
    float& sum_txy,
    float& sum_tyy) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const std::size_t count = static_cast<std::size_t>(patch_size) * static_cast<std::size_t>(patch_size);
    __m256 acc_x = _mm256_setzero_ps();
    __m256 acc_y = _mm256_setzero_ps();
    __m256 acc_xx = _mm256_setzero_ps();
    __m256 acc_xy = _mm256_setzero_ps();
    __m256 acc_yy = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 tx = _mm256_loadu_ps(tpl_dx + i);
        const __m256 ty = _mm256_loadu_ps(tpl_dy + i);
        acc_x = _mm256_add_ps(acc_x, tx);
        acc_y = _mm256_add_ps(acc_y, ty);
        acc_xx = _mm256_add_ps(acc_xx, _mm256_mul_ps(tx, tx));
        acc_xy = _mm256_add_ps(acc_xy, _mm256_mul_ps(tx, ty));
        acc_yy = _mm256_add_ps(acc_yy, _mm256_mul_ps(ty, ty));
    }

    float sx = hsum256_ps(acc_x);
    float sy = hsum256_ps(acc_y);
    float sxx = hsum256_ps(acc_xx);
    float sxy = hsum256_ps(acc_xy);
    float syy = hsum256_ps(acc_yy);

    for (; i < count; ++i) {
        const float tx = tpl_dx[i];
        const float ty = tpl_dy[i];
        sx += tx;
        sy += ty;
        sxx += tx * tx;
        sxy += tx * ty;
        syy += ty * ty;
    }

    sum_tx = sx;
    sum_ty = sy;
    sum_txx = sxx;
    sum_txy = sxy;
    sum_tyy = syy;
}

void dis_patch_bilinear_grad_stats_avx2(
    const float* img1,
    std::size_t height,
    std::size_t width,
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float x0,
    float y0,
    float& out_sum_d,
    float& out_sum_dx,
    float& out_sum_dy,
    float& out_sum_d2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int max_ix = static_cast<int>(width) - 1;
    const int max_iy = static_cast<int>(height) - 1;
    const int ix = static_cast<int>(std::floor(x0));
    const int iy = static_cast<int>(std::floor(y0));

    if (ix >= 0 && iy >= 0 && ix + patch_size <= max_ix && iy + patch_size <= max_iy) {
        const float fx = x0 - static_cast<float>(ix);
        const float fy = y0 - static_cast<float>(iy);
        const float w00_s = (1.0f - fx) * (1.0f - fy);
        const float w01_s = fx * (1.0f - fy);
        const float w10_s = (1.0f - fx) * fy;
        const float w11_s = fx * fy;

        const __m256 w00 = _mm256_set1_ps(w00_s);
        const __m256 w01 = _mm256_set1_ps(w01_s);
        const __m256 w10 = _mm256_set1_ps(w10_s);
        const __m256 w11 = _mm256_set1_ps(w11_s);

        __m256 acc_d = _mm256_setzero_ps();
        __m256 acc_dx = _mm256_setzero_ps();
        __m256 acc_dy = _mm256_setzero_ps();
        __m256 acc_d2 = _mm256_setzero_ps();

        float tail_d = 0.0f;
        float tail_dx = 0.0f;
        float tail_dy = 0.0f;
        float tail_d2 = 0.0f;

        for (int r = 0; r < patch_size; ++r) {
            const float* row0 = img1 + static_cast<std::size_t>(iy + r) * width + static_cast<std::size_t>(ix);
            const float* row1 = row0 + width;
            const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(patch_size);
            int c = 0;
            for (; c + 8 <= patch_size; c += 8) {
                const __m256 v00 = _mm256_loadu_ps(row0 + c);
                const __m256 v01 = _mm256_loadu_ps(row0 + c + 1);
                const __m256 v10 = _mm256_loadu_ps(row1 + c);
                const __m256 v11 = _mm256_loadu_ps(row1 + c + 1);
                const __m256 top = _mm256_add_ps(_mm256_mul_ps(w00, v00), _mm256_mul_ps(w01, v01));
                const __m256 bot = _mm256_add_ps(_mm256_mul_ps(w10, v10), _mm256_mul_ps(w11, v11));
                const __m256 warped = _mm256_add_ps(top, bot);

                const std::size_t k = row_off + static_cast<std::size_t>(c);
                const __m256 t = _mm256_loadu_ps(tpl + k);
                const __m256 tx = _mm256_loadu_ps(tpl_dx + k);
                const __m256 ty = _mm256_loadu_ps(tpl_dy + k);
                const __m256 d = _mm256_sub_ps(warped, t);

                acc_d = _mm256_add_ps(acc_d, d);
                acc_dx = _mm256_add_ps(acc_dx, _mm256_mul_ps(tx, d));
                acc_dy = _mm256_add_ps(acc_dy, _mm256_mul_ps(ty, d));
                acc_d2 = _mm256_add_ps(acc_d2, _mm256_mul_ps(d, d));
            }
            for (; c < patch_size; ++c) {
                const float warped =
                    w00_s * row0[c] + w01_s * row0[c + 1] +
                    w10_s * row1[c] + w11_s * row1[c + 1];
                const std::size_t k = row_off + static_cast<std::size_t>(c);
                const float d = warped - tpl[k];
                tail_d += d;
                tail_dx += tpl_dx[k] * d;
                tail_dy += tpl_dy[k] * d;
                tail_d2 += d * d;
            }
        }

        out_sum_d = hsum256_ps(acc_d) + tail_d;
        out_sum_dx = hsum256_ps(acc_dx) + tail_dx;
        out_sum_dy = hsum256_ps(acc_dy) + tail_dy;
        out_sum_d2 = hsum256_ps(acc_d2) + tail_d2;
        return;
    }

    float sd = 0.0f;
    float sdx = 0.0f;
    float sdy = 0.0f;
    float sd2 = 0.0f;
    for (int r = 0; r < patch_size; ++r) {
        const float sy = y0 + static_cast<float>(r);
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(patch_size);
        for (int c = 0; c < patch_size; ++c) {
            const float sx = x0 + static_cast<float>(c);
            const float warped = sample_clamped_scalar(img1, height, width, sx, sy);
            const std::size_t k = row_off + static_cast<std::size_t>(c);
            const float d = warped - tpl[k];
            sd += d;
            sdx += tpl_dx[k] * d;
            sdy += tpl_dy[k] * d;
            sd2 += d * d;
        }
    }
    out_sum_d = sd;
    out_sum_dx = sdx;
    out_sum_dy = sdy;
    out_sum_d2 = sd2;
}

float lk_patch_grad_dot_avx2(
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    const float* warped,
    std::size_t count,
    float& out_bx,
    float& out_by) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 acc_bx = _mm256_setzero_ps();
    __m256 acc_by = _mm256_setzero_ps();
    __m256 acc_l1 = _mm256_setzero_ps();

    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 t = _mm256_loadu_ps(tpl + i);
        const __m256 w = _mm256_loadu_ps(warped + i);
        const __m256 tx = _mm256_loadu_ps(tpl_dx + i);
        const __m256 ty = _mm256_loadu_ps(tpl_dy + i);
        const __m256 diff = _mm256_sub_ps(t, w);
        acc_bx = _mm256_add_ps(acc_bx, _mm256_mul_ps(tx, diff));
        acc_by = _mm256_add_ps(acc_by, _mm256_mul_ps(ty, diff));
        acc_l1 = _mm256_add_ps(acc_l1, _mm256_andnot_ps(sign_mask, diff));
    }

    float bx = hsum256_ps(acc_bx);
    float by = hsum256_ps(acc_by);
    float l1 = hsum256_ps(acc_l1);

    for (; i < count; ++i) {
        const float diff = tpl[i] - warped[i];
        bx += tpl_dx[i] * diff;
        by += tpl_dy[i] * diff;
        l1 += std::abs(diff);
    }

    out_bx = bx;
    out_by = by;
    return l1;
}

} // namespace slimcv::simd

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
