#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef SLIMCV_AVX2
#include <immintrin.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv::simd {
namespace {

constexpr std::size_t kMaxModes = 5;
constexpr float kVarInit = 15.0f;
constexpr float kVarMin = 4.0f;
constexpr float kVarMax = 75.0f;
constexpr float kBgRatio = 0.9f;
constexpr float kCt = 0.05f;
constexpr float kTau = 0.5f;

template <std::size_t C>
inline void mog2_scalar_pixel(
    const float* pix,
    std::size_t stride_N,
    std::size_t idx,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows) noexcept {
    std::size_t m = static_cast<std::size_t>(nmodes[idx]);
    if (m == 0) {
        if (alpha > 0.0f) {
            weights[idx] = 1.0f;
            vars[idx] = kVarInit;
            for (std::size_t c = 0; c < C; ++c) {
                means[c * stride_N + idx] = pix[c];
            }
            for (std::size_t k = 1; k < kMaxModes; ++k) {
                weights[k * stride_N + idx] = 0.0f;
                vars[k * stride_N + idx] = kVarInit;
                for (std::size_t c = 0; c < C; ++c) {
                    means[(k * C + c) * stride_N + idx] = 0.0f;
                }
            }
            nmodes[idx] = 1;
        }
        out_mask[idx] = 0;
        return;
    }

    int matched = -1;
    bool is_bg = false;
    float cum_w = 0.0f;
    float w_local[kMaxModes];
    float v_local[kMaxModes];
    float m_local[kMaxModes * C];

    for (std::size_t k = 0; k < m; ++k) {
        w_local[k] = weights[k * stride_N + idx];
        v_local[k] = vars[k * stride_N + idx];
        float d2 = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            const float mu = means[(k * C + c) * stride_N + idx];
            m_local[k * C + c] = mu;
            const float diff = pix[c] - mu;
            d2 += diff * diff;
        }
        if (matched < 0 && d2 < var_threshold * v_local[k]) {
            matched = static_cast<int>(k);
            if (cum_w < kBgRatio) {
                is_bg = true;
            }
        }
        cum_w += w_local[k];
    }

    std::uint8_t label = is_bg ? 0u : 255u;
    if (!is_bg && detect_shadows) {
        float x_norm2 = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            x_norm2 += pix[c] * pix[c];
        }
        float bg_w = 0.0f;
        for (std::size_t k = 0; k < m && bg_w < kBgRatio; ++k) {
            float mu_norm2 = 0.0f;
            float dot = 0.0f;
            for (std::size_t c = 0; c < C; ++c) {
                const float mu = m_local[k * C + c];
                mu_norm2 += mu * mu;
                dot += pix[c] * mu;
            }
            if (mu_norm2 > 1e-6f) {
                const float a = dot / mu_norm2;
                if (a >= kTau && a <= 1.0f) {
                    const float d_chrom2 = std::max(0.0f, x_norm2 - a * dot);
                    if (d_chrom2 < var_threshold * v_local[k]) {
                        label = 127u;
                        break;
                    }
                }
            }
            bg_w += w_local[k];
        }
    }
    out_mask[idx] = label;

    if (alpha <= 0.0f) {
        return;
    }

    const float one_minus_alpha = 1.0f - alpha;
    const float prune_bias = alpha * kCt;

    if (matched >= 0) {
        const std::size_t mk = static_cast<std::size_t>(matched);
        float d2_match = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            const float diff = pix[c] - m_local[mk * C + c];
            d2_match += diff * diff;
        }
        for (std::size_t k = 0; k < m; ++k) {
            if (k == mk) {
                w_local[k] = one_minus_alpha * w_local[k] + alpha - prune_bias;
            } else {
                w_local[k] = one_minus_alpha * w_local[k] - prune_bias;
            }
        }
        const float w_safe = std::max(w_local[mk], 1e-4f);
        const float rho = std::clamp(alpha / w_safe, alpha, 1.0f);
        for (std::size_t c = 0; c < C; ++c) {
            m_local[mk * C + c] += rho * (pix[c] - m_local[mk * C + c]);
        }
        v_local[mk] = std::clamp(v_local[mk] + rho * (d2_match - v_local[mk]), kVarMin, kVarMax);
    } else {
        for (std::size_t k = 0; k < m; ++k) {
            w_local[k] = one_minus_alpha * w_local[k] - prune_bias;
        }
        const std::size_t slot = (m < kMaxModes) ? m++ : (kMaxModes - 1);
        w_local[slot] = alpha;
        v_local[slot] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[slot * C + c] = pix[c];
        }
    }

    // Prune non-positive modes (keeping at least 1 mode) and normalize
    std::size_t keep = 0;
    float w_sum = 0.0f;
    for (std::size_t k = 0; k < m; ++k) {
        if (w_local[k] > 0.0f) {
            if (keep != k) {
                w_local[keep] = w_local[k];
                v_local[keep] = v_local[k];
                for (std::size_t c = 0; c < C; ++c) {
                    m_local[keep * C + c] = m_local[k * C + c];
                }
            }
            w_sum += w_local[keep];
            ++keep;
        }
    }
    if (keep == 0) {
        keep = 1;
        w_local[0] = 1.0f;
        v_local[0] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[c] = pix[c];
        }
        w_sum = 1.0f;
    } else {
        const float inv_sum = 1.0f / w_sum;
        for (std::size_t k = 0; k < keep; ++k) {
            w_local[k] *= inv_sum;
        }
    }

    // Insertion sort descending by weight
    for (std::size_t k = 1; k < keep; ++k) {
        const float wk = w_local[k];
        const float vk = v_local[k];
        float mk_buf[C];
        for (std::size_t c = 0; c < C; ++c) {
            mk_buf[c] = m_local[k * C + c];
        }
        std::size_t j = k;
        while (j > 0 && w_local[j - 1] < wk) {
            w_local[j] = w_local[j - 1];
            v_local[j] = v_local[j - 1];
            for (std::size_t c = 0; c < C; ++c) {
                m_local[j * C + c] = m_local[(j - 1) * C + c];
            }
            --j;
        }
        w_local[j] = wk;
        v_local[j] = vk;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[j * C + c] = mk_buf[c];
        }
    }

    nmodes[idx] = static_cast<std::uint8_t>(keep);
    for (std::size_t k = 0; k < keep; ++k) {
        weights[k * stride_N + idx] = w_local[k];
        vars[k * stride_N + idx] = v_local[k];
        for (std::size_t c = 0; c < C; ++c) {
            means[(k * C + c) * stride_N + idx] = m_local[k * C + c];
        }
    }
    for (std::size_t k = keep; k < kMaxModes; ++k) {
        weights[k * stride_N + idx] = 0.0f;
        vars[k * stride_N + idx] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            means[(k * C + c) * stride_N + idx] = 0.0f;
        }
    }
}

} // namespace

void mog2_process_c1_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_thresh = _mm256_set1_ps(var_threshold);
    const __m256 v_bg_ratio = _mm256_set1_ps(kBgRatio);
    const __m256 v_alpha = _mm256_set1_ps(alpha);
    const __m256 v_oma = _mm256_set1_ps(1.0f - alpha);
    const __m256 v_prune = _mm256_set1_ps(alpha * kCt);
    const __m256 v_vmin = _mm256_set1_ps(kVarMin);
    const __m256 v_vmax = _mm256_set1_ps(kVarMax);
    const __m256 v_eps_w = _mm256_set1_ps(1e-4f);

    std::size_t p = 0;
    for (; p + 8 <= n_pixels; p += 8) {
        const std::size_t idx = pixel_offset + p;
        const __m256 x = _mm256_loadu_ps(row_in + p);

        __m256 w[kMaxModes];
        __m256 v[kMaxModes];
        __m256 m[kMaxModes];
        __m256 match_mask[kMaxModes];

        __m256 matched_any = v_zero;
        __m256 is_bg = v_zero;
        __m256 cum_w = v_zero;
        __m256 matched_d2 = v_zero;

        for (std::size_t k = 0; k < kMaxModes; ++k) {
            w[k] = _mm256_loadu_ps(weights + k * stride_N + idx);
            v[k] = _mm256_loadu_ps(vars + k * stride_N + idx);
            m[k] = _mm256_loadu_ps(means + k * stride_N + idx);

            const __m256 active = _mm256_cmp_ps(w[k], v_zero, _CMP_GT_OQ);
            const __m256 diff = _mm256_sub_ps(x, m[k]);
            const __m256 d2 = _mm256_mul_ps(diff, diff);
            const __m256 thr_v = _mm256_mul_ps(v_thresh, v[k]);
            const __m256 in_gate = _mm256_cmp_ps(d2, thr_v, _CMP_LT_OQ);
            const __m256 not_yet = _mm256_xor_ps(matched_any, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
            const __m256 mk = _mm256_and_ps(_mm256_and_ps(active, in_gate), not_yet);
            match_mask[k] = mk;

            const __m256 bg_cand = _mm256_cmp_ps(cum_w, v_bg_ratio, _CMP_LT_OQ);
            is_bg = _mm256_or_ps(is_bg, _mm256_and_ps(mk, bg_cand));
            matched_any = _mm256_or_ps(matched_any, mk);
            matched_d2 = _mm256_blendv_ps(matched_d2, d2, mk);
            cum_w = _mm256_add_ps(cum_w, w[k]);
        }

        const int matched_bits = _mm256_movemask_ps(matched_any);
        const int bg_bits = _mm256_movemask_ps(is_bg);

        if (alpha <= 0.0f) {
            if (bg_bits == 0xFF || !detect_shadows) {
                for (int lane = 0; lane < 8; ++lane) {
                    out_mask[idx + static_cast<std::size_t>(lane)] =
                        ((bg_bits >> lane) & 1) ? 0u : 255u;
                }
                continue;
            }
            for (std::size_t lane = 0; lane < 8; ++lane) {
                mog2_scalar_pixel<1>(
                    row_in + p + lane, stride_N, idx + lane,
                    weights, vars, means, nmodes, out_mask,
                    alpha, var_threshold, detect_shadows);
            }
            continue;
        }

        if (matched_bits == 0xFF && (bg_bits == 0xFF || !detect_shadows)) {
            __m256 w_new[kMaxModes];
            __m256 w_sum = v_zero;
            int need_scalar = 0;

            for (std::size_t k = 0; k < kMaxModes; ++k) {
                const __m256 active = _mm256_cmp_ps(w[k], v_zero, _CMP_GT_OQ);
                const __m256 w_dec = _mm256_sub_ps(_mm256_mul_ps(v_oma, w[k]), v_prune);
                const __m256 w_inc = _mm256_add_ps(w_dec, v_alpha);
                __m256 wn = _mm256_blendv_ps(w_dec, w_inc, match_mask[k]);
                wn = _mm256_and_ps(wn, active);
                w_new[k] = wn;
                w_sum = _mm256_add_ps(w_sum, wn);
                // If an active mode became <= 0, need scalar pruning
                const __m256 dropped = _mm256_and_ps(active, _mm256_cmp_ps(wn, v_zero, _CMP_LE_OQ));
                need_scalar |= _mm256_movemask_ps(dropped);
            }

            for (std::size_t k = 0; k + 1 < kMaxModes; ++k) {
                const __m256 inverted = _mm256_cmp_ps(w_new[k], w_new[k + 1], _CMP_LT_OQ);
                need_scalar |= _mm256_movemask_ps(inverted);
            }

            if (!need_scalar) {
                const __m256 inv_sum = _mm256_div_ps(v_one, w_sum);
                for (std::size_t k = 0; k < kMaxModes; ++k) {
                    const __m256 wn_norm = _mm256_mul_ps(w_new[k], inv_sum);
                    _mm256_storeu_ps(weights + k * stride_N + idx, wn_norm);

                    const __m256 w_safe = _mm256_max_ps(w_new[k], v_eps_w);
                    const __m256 rho = _mm256_min_ps(v_one, _mm256_max_ps(v_alpha, _mm256_div_ps(v_alpha, w_safe)));

                    const __m256 m_upd = _mm256_add_ps(m[k], _mm256_mul_ps(rho, _mm256_sub_ps(x, m[k])));
                    const __m256 m_out = _mm256_blendv_ps(m[k], m_upd, match_mask[k]);
                    _mm256_storeu_ps(means + k * stride_N + idx, m_out);

                    const __m256 v_upd = _mm256_min_ps(
                        v_vmax,
                        _mm256_max_ps(
                            v_vmin,
                            _mm256_add_ps(v[k], _mm256_mul_ps(rho, _mm256_sub_ps(matched_d2, v[k])))));
                    const __m256 v_out = _mm256_blendv_ps(v[k], v_upd, match_mask[k]);
                    _mm256_storeu_ps(vars + k * stride_N + idx, v_out);
                }
                for (int lane = 0; lane < 8; ++lane) {
                    out_mask[idx + static_cast<std::size_t>(lane)] =
                        ((bg_bits >> lane) & 1) ? 0u : 255u;
                }
                continue;
            }
        }

        for (std::size_t lane = 0; lane < 8; ++lane) {
            mog2_scalar_pixel<1>(
                row_in + p + lane, stride_N, idx + lane,
                weights, vars, means, nmodes, out_mask,
                alpha, var_threshold, detect_shadows);
        }
    }

    for (; p < n_pixels; ++p) {
        mog2_scalar_pixel<1>(
            row_in + p, stride_N, pixel_offset + p,
            weights, vars, means, nmodes, out_mask,
            alpha, var_threshold, detect_shadows);
    }
}

void mog2_process_c3_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_thresh = _mm256_set1_ps(var_threshold);
    const __m256 v_bg_ratio = _mm256_set1_ps(kBgRatio);
    const __m256 v_alpha = _mm256_set1_ps(alpha);
    const __m256 v_oma = _mm256_set1_ps(1.0f - alpha);
    const __m256 v_prune = _mm256_set1_ps(alpha * kCt);
    const __m256 v_vmin = _mm256_set1_ps(kVarMin);
    const __m256 v_vmax = _mm256_set1_ps(kVarMax);
    const __m256 v_eps_w = _mm256_set1_ps(1e-4f);

    std::size_t p = 0;
    for (; p + 8 <= n_pixels; p += 8) {
        const std::size_t idx = pixel_offset + p;
        const float* in = row_in + p * 3;
        const __m256 x0 = _mm256_setr_ps(in[0], in[3], in[6], in[9], in[12], in[15], in[18], in[21]);
        const __m256 x1 = _mm256_setr_ps(in[1], in[4], in[7], in[10], in[13], in[16], in[19], in[22]);
        const __m256 x2 = _mm256_setr_ps(in[2], in[5], in[8], in[11], in[14], in[17], in[20], in[23]);

        __m256 w[kMaxModes];
        __m256 v[kMaxModes];
        __m256 m0[kMaxModes];
        __m256 m1[kMaxModes];
        __m256 m2[kMaxModes];
        __m256 match_mask[kMaxModes];

        __m256 matched_any = v_zero;
        __m256 is_bg = v_zero;
        __m256 cum_w = v_zero;
        __m256 matched_d2 = v_zero;

        for (std::size_t k = 0; k < kMaxModes; ++k) {
            w[k] = _mm256_loadu_ps(weights + k * stride_N + idx);
            v[k] = _mm256_loadu_ps(vars + k * stride_N + idx);
            m0[k] = _mm256_loadu_ps(means + (k * 3 + 0) * stride_N + idx);
            m1[k] = _mm256_loadu_ps(means + (k * 3 + 1) * stride_N + idx);
            m2[k] = _mm256_loadu_ps(means + (k * 3 + 2) * stride_N + idx);

            const __m256 active = _mm256_cmp_ps(w[k], v_zero, _CMP_GT_OQ);
            const __m256 d0 = _mm256_sub_ps(x0, m0[k]);
            const __m256 d1 = _mm256_sub_ps(x1, m1[k]);
            const __m256 d2_c = _mm256_sub_ps(x2, m2[k]);
            const __m256 d2 = _mm256_add_ps(
                _mm256_mul_ps(d0, d0),
                _mm256_add_ps(_mm256_mul_ps(d1, d1), _mm256_mul_ps(d2_c, d2_c)));
            const __m256 thr_v = _mm256_mul_ps(v_thresh, v[k]);
            const __m256 in_gate = _mm256_cmp_ps(d2, thr_v, _CMP_LT_OQ);
            const __m256 not_yet = _mm256_xor_ps(matched_any, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
            const __m256 mk = _mm256_and_ps(_mm256_and_ps(active, in_gate), not_yet);
            match_mask[k] = mk;

            const __m256 bg_cand = _mm256_cmp_ps(cum_w, v_bg_ratio, _CMP_LT_OQ);
            is_bg = _mm256_or_ps(is_bg, _mm256_and_ps(mk, bg_cand));
            matched_any = _mm256_or_ps(matched_any, mk);
            matched_d2 = _mm256_blendv_ps(matched_d2, d2, mk);
            cum_w = _mm256_add_ps(cum_w, w[k]);
        }

        const int matched_bits = _mm256_movemask_ps(matched_any);
        const int bg_bits = _mm256_movemask_ps(is_bg);

        if (alpha <= 0.0f) {
            if (bg_bits == 0xFF || !detect_shadows) {
                for (int lane = 0; lane < 8; ++lane) {
                    out_mask[idx + static_cast<std::size_t>(lane)] =
                        ((bg_bits >> lane) & 1) ? 0u : 255u;
                }
                continue;
            }
            for (std::size_t lane = 0; lane < 8; ++lane) {
                mog2_scalar_pixel<3>(
                    row_in + (p + lane) * 3, stride_N, idx + lane,
                    weights, vars, means, nmodes, out_mask,
                    alpha, var_threshold, detect_shadows);
            }
            continue;
        }

        if (matched_bits == 0xFF && (bg_bits == 0xFF || !detect_shadows)) {
            __m256 w_new[kMaxModes];
            __m256 w_sum = v_zero;
            int need_scalar = 0;

            for (std::size_t k = 0; k < kMaxModes; ++k) {
                const __m256 active = _mm256_cmp_ps(w[k], v_zero, _CMP_GT_OQ);
                const __m256 w_dec = _mm256_sub_ps(_mm256_mul_ps(v_oma, w[k]), v_prune);
                const __m256 w_inc = _mm256_add_ps(w_dec, v_alpha);
                __m256 wn = _mm256_blendv_ps(w_dec, w_inc, match_mask[k]);
                wn = _mm256_and_ps(wn, active);
                w_new[k] = wn;
                w_sum = _mm256_add_ps(w_sum, wn);
                const __m256 dropped = _mm256_and_ps(active, _mm256_cmp_ps(wn, v_zero, _CMP_LE_OQ));
                need_scalar |= _mm256_movemask_ps(dropped);
            }

            for (std::size_t k = 0; k + 1 < kMaxModes; ++k) {
                const __m256 inverted = _mm256_cmp_ps(w_new[k], w_new[k + 1], _CMP_LT_OQ);
                need_scalar |= _mm256_movemask_ps(inverted);
            }

            if (!need_scalar) {
                const __m256 inv_sum = _mm256_div_ps(v_one, w_sum);
                for (std::size_t k = 0; k < kMaxModes; ++k) {
                    const __m256 wn_norm = _mm256_mul_ps(w_new[k], inv_sum);
                    _mm256_storeu_ps(weights + k * stride_N + idx, wn_norm);

                    const __m256 w_safe = _mm256_max_ps(w_new[k], v_eps_w);
                    const __m256 rho = _mm256_min_ps(v_one, _mm256_max_ps(v_alpha, _mm256_div_ps(v_alpha, w_safe)));

                    _mm256_storeu_ps(
                        means + (k * 3 + 0) * stride_N + idx,
                        _mm256_blendv_ps(m0[k], _mm256_add_ps(m0[k], _mm256_mul_ps(rho, _mm256_sub_ps(x0, m0[k]))), match_mask[k]));
                    _mm256_storeu_ps(
                        means + (k * 3 + 1) * stride_N + idx,
                        _mm256_blendv_ps(m1[k], _mm256_add_ps(m1[k], _mm256_mul_ps(rho, _mm256_sub_ps(x1, m1[k]))), match_mask[k]));
                    _mm256_storeu_ps(
                        means + (k * 3 + 2) * stride_N + idx,
                        _mm256_blendv_ps(m2[k], _mm256_add_ps(m2[k], _mm256_mul_ps(rho, _mm256_sub_ps(x2, m2[k]))), match_mask[k]));

                    const __m256 v_upd = _mm256_min_ps(
                        v_vmax,
                        _mm256_max_ps(
                            v_vmin,
                            _mm256_add_ps(v[k], _mm256_mul_ps(rho, _mm256_sub_ps(matched_d2, v[k])))));
                    _mm256_storeu_ps(vars + k * stride_N + idx, _mm256_blendv_ps(v[k], v_upd, match_mask[k]));
                }
                for (int lane = 0; lane < 8; ++lane) {
                    out_mask[idx + static_cast<std::size_t>(lane)] =
                        ((bg_bits >> lane) & 1) ? 0u : 255u;
                }
                continue;
            }
        }

        for (std::size_t lane = 0; lane < 8; ++lane) {
            mog2_scalar_pixel<3>(
                row_in + (p + lane) * 3, stride_N, idx + lane,
                weights, vars, means, nmodes, out_mask,
                alpha, var_threshold, detect_shadows);
        }
    }

    for (; p < n_pixels; ++p) {
        mog2_scalar_pixel<3>(
            row_in + p * 3, stride_N, pixel_offset + p,
            weights, vars, means, nmodes, out_mask,
            alpha, var_threshold, detect_shadows);
    }
}

void knn_count_matches_c1_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    const float* samples,
    std::size_t n_samples,
    float dist2_threshold,
    std::int32_t* out_counts) {
    const __m256 v_thr = _mm256_set1_ps(dist2_threshold);
    std::size_t p = 0;
    for (; p + 8 <= n_pixels; p += 8) {
        const std::size_t idx = pixel_offset + p;
        const __m256 x = _mm256_loadu_ps(row_in + p);
        __m256i cnt = _mm256_setzero_si256();
        for (std::size_t s = 0; s < n_samples; ++s) {
            const __m256 smp = _mm256_loadu_ps(samples + s * stride_N + idx);
            const __m256 diff = _mm256_sub_ps(x, smp);
            const __m256 d2 = _mm256_mul_ps(diff, diff);
            const __m256 hit = _mm256_cmp_ps(d2, v_thr, _CMP_LT_OQ);
            cnt = _mm256_sub_epi32(cnt, _mm256_castps_si256(hit));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_counts + p), cnt);
    }
    for (; p < n_pixels; ++p) {
        const std::size_t idx = pixel_offset + p;
        const float x = row_in[p];
        std::int32_t cnt = 0;
        for (std::size_t s = 0; s < n_samples; ++s) {
            const float diff = x - samples[s * stride_N + idx];
            if (diff * diff < dist2_threshold) {
                ++cnt;
            }
        }
        out_counts[p] = cnt;
    }
}

void knn_count_matches_c3_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    const float* samples,
    std::size_t n_samples,
    float dist2_threshold,
    std::int32_t* out_counts) {
    const __m256 v_thr = _mm256_set1_ps(dist2_threshold);
    std::size_t p = 0;
    for (; p + 8 <= n_pixels; p += 8) {
        const std::size_t idx = pixel_offset + p;
        const float* in = row_in + p * 3;
        const __m256 x0 = _mm256_setr_ps(in[0], in[3], in[6], in[9], in[12], in[15], in[18], in[21]);
        const __m256 x1 = _mm256_setr_ps(in[1], in[4], in[7], in[10], in[13], in[16], in[19], in[22]);
        const __m256 x2 = _mm256_setr_ps(in[2], in[5], in[8], in[11], in[14], in[17], in[20], in[23]);
        __m256i cnt = _mm256_setzero_si256();
        for (std::size_t s = 0; s < n_samples; ++s) {
            const __m256 s0 = _mm256_loadu_ps(samples + (s * 3 + 0) * stride_N + idx);
            const __m256 s1 = _mm256_loadu_ps(samples + (s * 3 + 1) * stride_N + idx);
            const __m256 s2 = _mm256_loadu_ps(samples + (s * 3 + 2) * stride_N + idx);
            const __m256 d0 = _mm256_sub_ps(x0, s0);
            const __m256 d1 = _mm256_sub_ps(x1, s1);
            const __m256 d2_c = _mm256_sub_ps(x2, s2);
            const __m256 d2 = _mm256_add_ps(
                _mm256_mul_ps(d0, d0),
                _mm256_add_ps(_mm256_mul_ps(d1, d1), _mm256_mul_ps(d2_c, d2_c)));
            const __m256 hit = _mm256_cmp_ps(d2, v_thr, _CMP_LT_OQ);
            cnt = _mm256_sub_epi32(cnt, _mm256_castps_si256(hit));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_counts + p), cnt);
    }
    for (; p < n_pixels; ++p) {
        const std::size_t idx = pixel_offset + p;
        const float* x = row_in + p * 3;
        std::int32_t cnt = 0;
        for (std::size_t s = 0; s < n_samples; ++s) {
            const float d0 = x[0] - samples[(s * 3 + 0) * stride_N + idx];
            const float d1 = x[1] - samples[(s * 3 + 1) * stride_N + idx];
            const float d2 = x[2] - samples[(s * 3 + 2) * stride_N + idx];
            if (d0 * d0 + d1 * d1 + d2 * d2 < dist2_threshold) {
                ++cnt;
            }
        }
        out_counts[p] = cnt;
    }
}

} // namespace slimcv::simd

#endif // SLIMCV_AVX2
