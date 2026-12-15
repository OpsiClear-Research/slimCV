#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace slimcv::detail::wavelets_avx2 {

namespace {

inline __m256d deinterleave_even_pd(__m256d v0, __m256d v1) noexcept {
    return _mm256_permute4x64_pd(_mm256_unpacklo_pd(v0, v1), 0xD8);
}

inline __m256d deinterleave_odd_pd(__m256d v0, __m256d v1) noexcept {
    return _mm256_permute4x64_pd(_mm256_unpackhi_pd(v0, v1), 0xD8);
}

inline __m256 deinterleave_even_ps(__m256 v0, __m256 v1) noexcept {
    const __m256 lo = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
    const __m256i idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_permutevar8x32_ps(lo, idx);
}

inline __m256 deinterleave_odd_ps(__m256 v0, __m256 v1) noexcept {
    const __m256 hi = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
    const __m256i idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    return _mm256_permutevar8x32_ps(hi, idx);
}

inline void interleave_store_pd(double* dst, __m256d even, __m256d odd) noexcept {
    const __m256d u0 = _mm256_unpacklo_pd(even, odd);
    const __m256d u1 = _mm256_unpackhi_pd(even, odd);
    _mm256_storeu_pd(dst, _mm256_permute2f128_pd(u0, u1, 0x20));
    _mm256_storeu_pd(dst + 4, _mm256_permute2f128_pd(u0, u1, 0x31));
}

inline void interleave_store_ps(float* dst, __m256 even, __m256 odd) noexcept {
    const __m256 u0 = _mm256_unpacklo_ps(even, odd);
    const __m256 u1 = _mm256_unpackhi_ps(even, odd);
    _mm256_storeu_ps(dst, _mm256_permute2f128_ps(u0, u1, 0x20));
    _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(u0, u1, 0x31));
}

}  // namespace

std::size_t dwt_fir_interior(
    const double* in,
    double* lo,
    double* hi,
    std::size_t i_begin,
    std::size_t i_end,
    const double* dec_lo,
    const double* dec_hi,
    std::size_t flen) noexcept {
    std::size_t i = i_begin;
    const std::size_t pairs = flen / 2;
    for (; i + 4 <= i_end; i += 4) {
        __m256d acc_lo = _mm256_setzero_pd();
        __m256d acc_hi = _mm256_setzero_pd();
        const std::size_t base = 2 * i + 2 - flen;
        for (std::size_t m = 0; m < pairs; ++m) {
            const __m256d v0 = _mm256_loadu_pd(in + base + 2 * m);
            const __m256d v1 = _mm256_loadu_pd(in + base + 2 * m + 4);
            const __m256d ev = deinterleave_even_pd(v0, v1);
            const __m256d od = deinterleave_odd_pd(v0, v1);

            const std::size_t k0 = flen - 1 - 2 * m;
            const std::size_t k1 = k0 - 1;
            acc_lo = _mm256_add_pd(acc_lo, _mm256_mul_pd(_mm256_set1_pd(dec_lo[k0]), ev));
            acc_lo = _mm256_add_pd(acc_lo, _mm256_mul_pd(_mm256_set1_pd(dec_lo[k1]), od));
            acc_hi = _mm256_add_pd(acc_hi, _mm256_mul_pd(_mm256_set1_pd(dec_hi[k0]), ev));
            acc_hi = _mm256_add_pd(acc_hi, _mm256_mul_pd(_mm256_set1_pd(dec_hi[k1]), od));
        }
        _mm256_storeu_pd(lo + i, acc_lo);
        _mm256_storeu_pd(hi + i, acc_hi);
    }
    return i;
}

std::size_t dwt_fir_interior(
    const float* in,
    float* lo,
    float* hi,
    std::size_t i_begin,
    std::size_t i_end,
    const double* dec_lo,
    const double* dec_hi,
    std::size_t flen) noexcept {
    std::size_t i = i_begin;
    const std::size_t pairs = flen / 2;
    for (; i + 8 <= i_end; i += 8) {
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        const std::size_t base = 2 * i + 2 - flen;
        for (std::size_t m = 0; m < pairs; ++m) {
            const __m256 v0 = _mm256_loadu_ps(in + base + 2 * m);
            const __m256 v1 = _mm256_loadu_ps(in + base + 2 * m + 8);
            const __m256 ev = deinterleave_even_ps(v0, v1);
            const __m256 od = deinterleave_odd_ps(v0, v1);

            const std::size_t k0 = flen - 1 - 2 * m;
            const std::size_t k1 = k0 - 1;
            acc_lo = _mm256_add_ps(acc_lo, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_lo[k0])), ev));
            acc_lo = _mm256_add_ps(acc_lo, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_lo[k1])), od));
            acc_hi = _mm256_add_ps(acc_hi, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_hi[k0])), ev));
            acc_hi = _mm256_add_ps(acc_hi, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_hi[k1])), od));
        }
        _mm256_storeu_ps(lo + i, acc_lo);
        _mm256_storeu_ps(hi + i, acc_hi);
    }
    return i;
}

std::size_t idwt_fir_interior(
    const double* lo,
    const double* hi,
    double* out,
    std::size_t j_end,
    const double* rec_lo,
    const double* rec_hi,
    std::size_t flen) noexcept {
    std::size_t j = 0;
    const std::size_t pairs = flen / 2;
    for (; j + 4 <= j_end; j += 4) {
        __m256d acc_even = _mm256_setzero_pd();
        __m256d acc_odd = _mm256_setzero_pd();
        for (std::size_t m = 0; m < pairs; ++m) {
            const __m256d lv = _mm256_loadu_pd(lo + j + m);
            const __m256d hv = _mm256_loadu_pd(hi + j + m);
            acc_even = _mm256_add_pd(acc_even, _mm256_mul_pd(_mm256_set1_pd(rec_lo[2 * m + 1]), lv));
            acc_even = _mm256_add_pd(acc_even, _mm256_mul_pd(_mm256_set1_pd(rec_hi[2 * m + 1]), hv));
            acc_odd = _mm256_add_pd(acc_odd, _mm256_mul_pd(_mm256_set1_pd(rec_lo[2 * m]), lv));
            acc_odd = _mm256_add_pd(acc_odd, _mm256_mul_pd(_mm256_set1_pd(rec_hi[2 * m]), hv));
        }
        interleave_store_pd(out + 2 * j, acc_even, acc_odd);
    }
    return j;
}

std::size_t idwt_fir_interior(
    const float* lo,
    const float* hi,
    float* out,
    std::size_t j_end,
    const double* rec_lo,
    const double* rec_hi,
    std::size_t flen) noexcept {
    std::size_t j = 0;
    const std::size_t pairs = flen / 2;
    for (; j + 8 <= j_end; j += 8) {
        __m256 acc_even = _mm256_setzero_ps();
        __m256 acc_odd = _mm256_setzero_ps();
        for (std::size_t m = 0; m < pairs; ++m) {
            const __m256 lv = _mm256_loadu_ps(lo + j + m);
            const __m256 hv = _mm256_loadu_ps(hi + j + m);
            acc_even = _mm256_add_ps(acc_even, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(rec_lo[2 * m + 1])), lv));
            acc_even = _mm256_add_ps(acc_even, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(rec_hi[2 * m + 1])), hv));
            acc_odd = _mm256_add_ps(acc_odd, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(rec_lo[2 * m])), lv));
            acc_odd = _mm256_add_ps(acc_odd, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(rec_hi[2 * m])), hv));
        }
        interleave_store_ps(out + 2 * j, acc_even, acc_odd);
    }
    return j;
}

std::size_t lifting_split(const double* in, double* lo, double* hi, std::size_t pairs) noexcept {
    std::size_t k = 0;
    for (; k + 4 <= pairs; k += 4) {
        const __m256d v0 = _mm256_loadu_pd(in + 2 * k);
        const __m256d v1 = _mm256_loadu_pd(in + 2 * k + 4);
        _mm256_storeu_pd(lo + k, deinterleave_even_pd(v0, v1));
        _mm256_storeu_pd(hi + k, deinterleave_odd_pd(v0, v1));
    }
    return k;
}

std::size_t lifting_split(const float* in, float* lo, float* hi, std::size_t pairs) noexcept {
    std::size_t k = 0;
    for (; k + 8 <= pairs; k += 8) {
        const __m256 v0 = _mm256_loadu_ps(in + 2 * k);
        const __m256 v1 = _mm256_loadu_ps(in + 2 * k + 8);
        _mm256_storeu_ps(lo + k, deinterleave_even_ps(v0, v1));
        _mm256_storeu_ps(hi + k, deinterleave_odd_ps(v0, v1));
    }
    return k;
}

std::size_t lifting_merge(const double* lo, const double* hi, double* out, std::size_t pairs) noexcept {
    std::size_t k = 0;
    for (; k + 4 <= pairs; k += 4) {
        interleave_store_pd(out + 2 * k, _mm256_loadu_pd(lo + k), _mm256_loadu_pd(hi + k));
    }
    return k;
}

std::size_t lifting_merge(const float* lo, const float* hi, float* out, std::size_t pairs) noexcept {
    std::size_t k = 0;
    for (; k + 8 <= pairs; k += 8) {
        interleave_store_ps(out + 2 * k, _mm256_loadu_ps(lo + k), _mm256_loadu_ps(hi + k));
    }
    return k;
}

std::size_t lifting_step_pair(double* dst, const double* src, std::size_t count, double coeff) noexcept {
    const __m256d c = _mm256_set1_pd(coeff);
    std::size_t k = 0;
    for (; k + 4 <= count; k += 4) {
        const __m256d s0 = _mm256_loadu_pd(src + k);
        const __m256d s1 = _mm256_loadu_pd(src + k + 1);
        const __m256d d = _mm256_loadu_pd(dst + k);
        _mm256_storeu_pd(dst + k, _mm256_add_pd(d, _mm256_mul_pd(c, _mm256_add_pd(s0, s1))));
    }
    return k;
}

std::size_t lifting_step_pair(float* dst, const float* src, std::size_t count, float coeff) noexcept {
    const __m256 c = _mm256_set1_ps(coeff);
    std::size_t k = 0;
    for (; k + 8 <= count; k += 8) {
        const __m256 s0 = _mm256_loadu_ps(src + k);
        const __m256 s1 = _mm256_loadu_ps(src + k + 1);
        const __m256 d = _mm256_loadu_ps(dst + k);
        _mm256_storeu_ps(dst + k, _mm256_add_ps(d, _mm256_mul_ps(c, _mm256_add_ps(s0, s1))));
    }
    return k;
}

std::size_t lifting_scale(double* lo, double* hi, std::size_t n_even, std::size_t n_odd, double k_lo, double k_hi) noexcept {
    const __m256d klo = _mm256_set1_pd(k_lo);
    const __m256d khi = _mm256_set1_pd(k_hi);
    std::size_t k = 0;
    for (; k + 4 <= n_even; k += 4) {
        _mm256_storeu_pd(lo + k, _mm256_mul_pd(_mm256_loadu_pd(lo + k), klo));
    }
    for (std::size_t m = 0; m + 4 <= n_odd; m += 4) {
        _mm256_storeu_pd(hi + m, _mm256_mul_pd(_mm256_loadu_pd(hi + m), khi));
    }
    return k;
}

std::size_t lifting_scale(float* lo, float* hi, std::size_t n_even, std::size_t n_odd, float k_lo, float k_hi) noexcept {
    const __m256 klo = _mm256_set1_ps(k_lo);
    const __m256 khi = _mm256_set1_ps(k_hi);
    std::size_t k = 0;
    for (; k + 8 <= n_even; k += 8) {
        _mm256_storeu_ps(lo + k, _mm256_mul_ps(_mm256_loadu_ps(lo + k), klo));
    }
    for (std::size_t m = 0; m + 8 <= n_odd; m += 8) {
        _mm256_storeu_ps(hi + m, _mm256_mul_ps(_mm256_loadu_ps(hi + m), khi));
    }
    return k;
}

void cdf53_forward_i16_avx2(const std::int16_t* in, std::int32_t* lo, std::int32_t* hi, std::size_t n) noexcept {
    if (n == 0) return;
    if (n == 1) {
        lo[0] = static_cast<std::int32_t>(in[0]);
        return;
    }
    const std::size_t n_even = (n + 1) / 2;
    const std::size_t n_odd = n / 2;
    const __m256i mask_lo16 = _mm256_set1_epi32(0x0000FFFF);

    std::size_t k = 0;
    for (; k + 8 <= n_odd; k += 8) {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 2 * k));
        // Sign-extend even int16 lanes via (packed << 16) >> 16, odd int16 lanes via packed >> 16.
        const __m256i ev = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_and_si256(packed, mask_lo16), 16), 16);
        const __m256i od = _mm256_srai_epi32(packed, 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + k), ev);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + k), od);
    }
    for (; k < n_odd; ++k) {
        lo[k] = static_cast<std::int32_t>(in[2 * k]);
        hi[k] = static_cast<std::int32_t>(in[2 * k + 1]);
    }
    if (n_even > n_odd) {
        lo[n_odd] = static_cast<std::int32_t>(in[2 * n_odd]);
    }

    // Predict: d[k] = odd[k] - ((lo[k] + lo[k+1]) >> 1)
    const std::size_t pred_limit = (n_even > n_odd) ? n_odd : (n_odd > 0 ? n_odd - 1 : 0);
    k = 0;
    for (; k + 8 <= pred_limit; k += 8) {
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + k));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + k + 1));
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + k));
        const __m256i pred = _mm256_srai_epi32(_mm256_add_epi32(s0, s1), 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + k), _mm256_sub_epi32(d0, pred));
    }
    for (; k < n_odd; ++k) {
        const std::size_t k_next = (k + 1 < n_even) ? (k + 1) : (n_even - 1);
        hi[k] -= (lo[k] + lo[k_next]) >> 1;
    }

    // Update: s[k] += (d_left + d_right + 2) >> 2
    if (n_even > 0) {
        lo[0] += (hi[0] + hi[0] + 2) >> 2;
        const std::size_t upd_limit = std::min(n_even, n_odd);
        k = 1;
        const __m256i two = _mm256_set1_epi32(2);
        for (; k + 8 <= upd_limit; k += 8) {
            const __m256i dl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + k - 1));
            const __m256i dr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + k));
            const __m256i sk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + k));
            const __m256i u = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(dl, dr), two), 2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + k), _mm256_add_epi32(sk, u));
        }
        for (; k < n_even; ++k) {
            const std::int32_t d_left = hi[k - 1];
            const std::int32_t d_right = (k < n_odd) ? hi[k] : hi[n_odd - 1];
            lo[k] += (d_left + d_right + 2) >> 2;
        }
    }
}

void cdf53_inverse_i16_avx2(const std::int32_t* lo, const std::int32_t* hi, std::int16_t* out, std::size_t n) noexcept {
    if (n == 0) return;
    if (n == 1) {
        out[0] = static_cast<std::int16_t>(lo[0]);
        return;
    }
    const std::size_t n_even = (n + 1) / 2;
    const std::size_t n_odd = n / 2;
    const __m256i two = _mm256_set1_epi32(2);
    const __m256i mask_lo16 = _mm256_set1_epi32(0x0000FFFF);

    auto undo_update = [&](std::size_t k) -> std::int32_t {
        const std::int32_t d_left = (k == 0) ? hi[0] : hi[k - 1];
        const std::int32_t d_right = (k < n_odd) ? hi[k] : hi[n_odd - 1];
        return lo[k] - ((d_left + d_right + 2) >> 2);
    };

    alignas(32) std::int32_t s_buf[65];
    for (std::size_t base = 0; base < n_odd; base += 64) {
        const std::size_t cnt = std::min<std::size_t>(64, n_odd - base);
        std::size_t m = 0;
        if (base == 0) {
            s_buf[0] = undo_update(0);
            m = 1;
        }
        const std::size_t vec_end = (base + cnt <= n_odd) ? cnt : (n_odd - base);
        for (; m + 8 <= vec_end && base + m + 8 <= n_odd; m += 8) {
            const std::size_t k = base + m;
            const __m256i dl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + k - 1));
            const __m256i dr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + k));
            const __m256i sk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + k));
            const __m256i u = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(dl, dr), two), 2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(s_buf + m), _mm256_sub_epi32(sk, u));
        }
        for (; m < cnt; ++m) {
            s_buf[m] = undo_update(base + m);
        }
        // Compute s_buf[cnt] = s[min(base + cnt, n_even - 1)]
        if (base + cnt < n_even) {
            s_buf[cnt] = undo_update(base + cnt);
        } else {
            s_buf[cnt] = s_buf[cnt - 1];
        }

        m = 0;
        for (; m + 8 <= cnt; m += 8) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_buf + m));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_buf + m + 1));
            const __m256i dv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + base + m));
            const __m256i od = _mm256_add_epi32(dv, _mm256_srai_epi32(_mm256_add_epi32(s0, s1), 1));
            const __m256i packed = _mm256_or_si256(_mm256_and_si256(s0, mask_lo16), _mm256_slli_epi32(od, 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 2 * (base + m)), packed);
        }
        for (; m < cnt; ++m) {
            const std::int32_t s0 = s_buf[m];
            const std::int32_t s1 = s_buf[m + 1];
            out[2 * (base + m)] = static_cast<std::int16_t>(s0);
            out[2 * (base + m) + 1] = static_cast<std::int16_t>(hi[base + m] + ((s0 + s1) >> 1));
        }
    }
    if (n_even > n_odd) {
        out[n - 1] = static_cast<std::int16_t>(undo_update(n_odd));
    }
}

std::size_t swt_1d_interior(
    const double* padded,
    double* lo,
    double* hi,
    std::size_t n,
    std::size_t step,
    const double* dec_lo,
    const double* dec_hi,
    std::size_t flen) noexcept {
    // padded has length n + (flen - 1) * step; element at original index i lives at i + (flen - 1) * step
    const std::size_t base_off = (flen - 1) * step;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d acc_lo = _mm256_setzero_pd();
        __m256d acc_hi = _mm256_setzero_pd();
        for (std::size_t k = 0; k < flen; ++k) {
            const __m256d x = _mm256_loadu_pd(padded + base_off + i - k * step);
            acc_lo = _mm256_add_pd(acc_lo, _mm256_mul_pd(_mm256_set1_pd(dec_lo[k]), x));
            acc_hi = _mm256_add_pd(acc_hi, _mm256_mul_pd(_mm256_set1_pd(dec_hi[k]), x));
        }
        _mm256_storeu_pd(lo + i, acc_lo);
        _mm256_storeu_pd(hi + i, acc_hi);
    }
    return i;
}

std::size_t swt_1d_interior(
    const float* padded,
    float* lo,
    float* hi,
    std::size_t n,
    std::size_t step,
    const double* dec_lo,
    const double* dec_hi,
    std::size_t flen) noexcept {
    const std::size_t base_off = (flen - 1) * step;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 acc_lo = _mm256_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        for (std::size_t k = 0; k < flen; ++k) {
            const __m256 x = _mm256_loadu_ps(padded + base_off + i - k * step);
            acc_lo = _mm256_add_ps(acc_lo, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_lo[k])), x));
            acc_hi = _mm256_add_ps(acc_hi, _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(dec_hi[k])), x));
        }
        _mm256_storeu_ps(lo + i, acc_lo);
        _mm256_storeu_ps(hi + i, acc_hi);
    }
    return i;
}

}  // namespace slimcv::detail::wavelets_avx2
