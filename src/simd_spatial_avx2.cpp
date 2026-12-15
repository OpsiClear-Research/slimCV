#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef SLIMCV_AVX2
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv::simd {
namespace {

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    return _mm_cvtsd_f64(sum1);
}

inline std::uint32_t popcnt64_hw(std::uint64_t x) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
    return static_cast<std::uint32_t>(_mm_popcnt_u64(x));
#else
    return static_cast<std::uint32_t>(std::popcount(x));
#endif
}

inline std::uint64_t load_u64_unaligned(const std::uint8_t* p) noexcept {
    std::uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

} // namespace

float l2_sq_f32(const float* a, const float* b, std::size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 va = _mm256_loadu_ps(a + d);
        const __m256 vb = _mm256_loadu_ps(b + d);
        const __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    float total = hsum256_ps(acc);
    for (; d < dim; ++d) {
        const float diff = a[d] - b[d];
        total += diff * diff;
    }
    return total;
}

double l2_sq_f64(const double* a, const double* b, std::size_t dim) {
    __m256d acc = _mm256_setzero_pd();
    std::size_t d = 0;
    for (; d + 4 <= dim; d += 4) {
        const __m256d va = _mm256_loadu_pd(a + d);
        const __m256d vb = _mm256_loadu_pd(b + d);
        const __m256d diff = _mm256_sub_pd(va, vb);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(diff, diff));
    }
    double total = hsum256_pd(acc);
    for (; d < dim; ++d) {
        const double diff = a[d] - b[d];
        total += diff * diff;
    }
    return total;
}

float l1_f32(const float* a, const float* b, std::size_t dim) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 acc = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 va = _mm256_loadu_ps(a + d);
        const __m256 vb = _mm256_loadu_ps(b + d);
        const __m256 diff = _mm256_and_ps(_mm256_sub_ps(va, vb), abs_mask);
        acc = _mm256_add_ps(acc, diff);
    }
    float total = hsum256_ps(acc);
    for (; d < dim; ++d) {
        const float diff = a[d] - b[d];
        total += diff < 0.0f ? -diff : diff;
    }
    return total;
}

float dot_f32(const float* a, const float* b, std::size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 va = _mm256_loadu_ps(a + d);
        const __m256 vb = _mm256_loadu_ps(b + d);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }
    float total = hsum256_ps(acc);
    for (; d < dim; ++d) {
        total += a[d] * b[d];
    }
    return total;
}

void l2_sq_batch_f32(const float* queries, std::size_t n_q,
                     const float* database, std::size_t n_db,
                     std::size_t dim, float* out_dists) {
    std::size_t i = 0;
    for (; i + 2 <= n_q; i += 2) {
        const float* q0 = queries + i * dim;
        const float* q1 = queries + (i + 1) * dim;
        float* out0 = out_dists + i * n_db;
        float* out1 = out_dists + (i + 1) * n_db;

        std::size_t j = 0;
        for (; j + 4 <= n_db; j += 4) {
            const float* d0 = database + j * dim;
            const float* d1 = database + (j + 1) * dim;
            const float* d2 = database + (j + 2) * dim;
            const float* d3 = database + (j + 3) * dim;

            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

            std::size_t k = 0;
            for (; k + 8 <= dim; k += 8) {
                const __m256 vq0 = _mm256_loadu_ps(q0 + k);
                const __m256 vq1 = _mm256_loadu_ps(q1 + k);

                const __m256 vd0 = _mm256_loadu_ps(d0 + k);
                __m256 t0 = _mm256_sub_ps(vq0, vd0);
                __m256 t1 = _mm256_sub_ps(vq1, vd0);
                a00 = _mm256_add_ps(a00, _mm256_mul_ps(t0, t0));
                a10 = _mm256_add_ps(a10, _mm256_mul_ps(t1, t1));

                const __m256 vd1 = _mm256_loadu_ps(d1 + k);
                t0 = _mm256_sub_ps(vq0, vd1);
                t1 = _mm256_sub_ps(vq1, vd1);
                a01 = _mm256_add_ps(a01, _mm256_mul_ps(t0, t0));
                a11 = _mm256_add_ps(a11, _mm256_mul_ps(t1, t1));

                const __m256 vd2 = _mm256_loadu_ps(d2 + k);
                t0 = _mm256_sub_ps(vq0, vd2);
                t1 = _mm256_sub_ps(vq1, vd2);
                a02 = _mm256_add_ps(a02, _mm256_mul_ps(t0, t0));
                a12 = _mm256_add_ps(a12, _mm256_mul_ps(t1, t1));

                const __m256 vd3 = _mm256_loadu_ps(d3 + k);
                t0 = _mm256_sub_ps(vq0, vd3);
                t1 = _mm256_sub_ps(vq1, vd3);
                a03 = _mm256_add_ps(a03, _mm256_mul_ps(t0, t0));
                a13 = _mm256_add_ps(a13, _mm256_mul_ps(t1, t1));
            }

            float s00 = hsum256_ps(a00), s01 = hsum256_ps(a01);
            float s02 = hsum256_ps(a02), s03 = hsum256_ps(a03);
            float s10 = hsum256_ps(a10), s11 = hsum256_ps(a11);
            float s12 = hsum256_ps(a12), s13 = hsum256_ps(a13);

            for (; k < dim; ++k) {
                const float x0 = q0[k], x1 = q1[k];
                const float y0 = d0[k], y1 = d1[k], y2 = d2[k], y3 = d3[k];
                const float u00 = x0 - y0, u01 = x0 - y1, u02 = x0 - y2, u03 = x0 - y3;
                const float u10 = x1 - y0, u11 = x1 - y1, u12 = x1 - y2, u13 = x1 - y3;
                s00 += u00 * u00; s01 += u01 * u01; s02 += u02 * u02; s03 += u03 * u03;
                s10 += u10 * u10; s11 += u11 * u11; s12 += u12 * u12; s13 += u13 * u13;
            }
            out0[j] = s00; out0[j + 1] = s01; out0[j + 2] = s02; out0[j + 3] = s03;
            out1[j] = s10; out1[j + 1] = s11; out1[j + 2] = s12; out1[j + 3] = s13;
        }
        for (; j < n_db; ++j) {
            const float* dj = database + j * dim;
            out0[j] = l2_sq_f32(q0, dj, dim);
            out1[j] = l2_sq_f32(q1, dj, dim);
        }
    }
    for (; i < n_q; ++i) {
        const float* qi = queries + i * dim;
        float* out = out_dists + i * n_db;
        for (std::size_t j = 0; j < n_db; ++j) {
            out[j] = l2_sq_f32(qi, database + j * dim, dim);
        }
    }
}

void l1_batch_f32(const float* queries, std::size_t n_q,
                  const float* database, std::size_t n_db,
                  std::size_t dim, float* out_dists) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    std::size_t i = 0;
    for (; i + 2 <= n_q; i += 2) {
        const float* q0 = queries + i * dim;
        const float* q1 = queries + (i + 1) * dim;
        float* out0 = out_dists + i * n_db;
        float* out1 = out_dists + (i + 1) * n_db;

        std::size_t j = 0;
        for (; j + 4 <= n_db; j += 4) {
            const float* d0 = database + j * dim;
            const float* d1 = database + (j + 1) * dim;
            const float* d2 = database + (j + 2) * dim;
            const float* d3 = database + (j + 3) * dim;

            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

            std::size_t k = 0;
            for (; k + 8 <= dim; k += 8) {
                const __m256 vq0 = _mm256_loadu_ps(q0 + k);
                const __m256 vq1 = _mm256_loadu_ps(q1 + k);

                const __m256 vd0 = _mm256_loadu_ps(d0 + k);
                a00 = _mm256_add_ps(a00, _mm256_and_ps(_mm256_sub_ps(vq0, vd0), abs_mask));
                a10 = _mm256_add_ps(a10, _mm256_and_ps(_mm256_sub_ps(vq1, vd0), abs_mask));

                const __m256 vd1 = _mm256_loadu_ps(d1 + k);
                a01 = _mm256_add_ps(a01, _mm256_and_ps(_mm256_sub_ps(vq0, vd1), abs_mask));
                a11 = _mm256_add_ps(a11, _mm256_and_ps(_mm256_sub_ps(vq1, vd1), abs_mask));

                const __m256 vd2 = _mm256_loadu_ps(d2 + k);
                a02 = _mm256_add_ps(a02, _mm256_and_ps(_mm256_sub_ps(vq0, vd2), abs_mask));
                a12 = _mm256_add_ps(a12, _mm256_and_ps(_mm256_sub_ps(vq1, vd2), abs_mask));

                const __m256 vd3 = _mm256_loadu_ps(d3 + k);
                a03 = _mm256_add_ps(a03, _mm256_and_ps(_mm256_sub_ps(vq0, vd3), abs_mask));
                a13 = _mm256_add_ps(a13, _mm256_and_ps(_mm256_sub_ps(vq1, vd3), abs_mask));
            }

            float s00 = hsum256_ps(a00), s01 = hsum256_ps(a01);
            float s02 = hsum256_ps(a02), s03 = hsum256_ps(a03);
            float s10 = hsum256_ps(a10), s11 = hsum256_ps(a11);
            float s12 = hsum256_ps(a12), s13 = hsum256_ps(a13);

            auto absf = [](float x) noexcept { return x < 0.0f ? -x : x; };
            for (; k < dim; ++k) {
                const float x0 = q0[k], x1 = q1[k];
                const float y0 = d0[k], y1 = d1[k], y2 = d2[k], y3 = d3[k];
                s00 += absf(x0 - y0); s01 += absf(x0 - y1); s02 += absf(x0 - y2); s03 += absf(x0 - y3);
                s10 += absf(x1 - y0); s11 += absf(x1 - y1); s12 += absf(x1 - y2); s13 += absf(x1 - y3);
            }
            out0[j] = s00; out0[j + 1] = s01; out0[j + 2] = s02; out0[j + 3] = s03;
            out1[j] = s10; out1[j + 1] = s11; out1[j + 2] = s12; out1[j + 3] = s13;
        }
        for (; j < n_db; ++j) {
            const float* dj = database + j * dim;
            out0[j] = l1_f32(q0, dj, dim);
            out1[j] = l1_f32(q1, dj, dim);
        }
    }
    for (; i < n_q; ++i) {
        const float* qi = queries + i * dim;
        float* out = out_dists + i * n_db;
        for (std::size_t j = 0; j < n_db; ++j) {
            out[j] = l1_f32(qi, database + j * dim, dim);
        }
    }
}

void dot_batch_f32(const float* queries, std::size_t n_q,
                   const float* database, std::size_t n_db,
                   std::size_t dim, float* out_dots) {
    std::size_t i = 0;
    for (; i + 2 <= n_q; i += 2) {
        const float* q0 = queries + i * dim;
        const float* q1 = queries + (i + 1) * dim;
        float* out0 = out_dots + i * n_db;
        float* out1 = out_dots + (i + 1) * n_db;

        std::size_t j = 0;
        for (; j + 4 <= n_db; j += 4) {
            const float* d0 = database + j * dim;
            const float* d1 = database + (j + 1) * dim;
            const float* d2 = database + (j + 2) * dim;
            const float* d3 = database + (j + 3) * dim;

            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();

            std::size_t k = 0;
            for (; k + 8 <= dim; k += 8) {
                const __m256 vq0 = _mm256_loadu_ps(q0 + k);
                const __m256 vq1 = _mm256_loadu_ps(q1 + k);

                const __m256 vd0 = _mm256_loadu_ps(d0 + k);
                a00 = _mm256_add_ps(a00, _mm256_mul_ps(vq0, vd0));
                a10 = _mm256_add_ps(a10, _mm256_mul_ps(vq1, vd0));

                const __m256 vd1 = _mm256_loadu_ps(d1 + k);
                a01 = _mm256_add_ps(a01, _mm256_mul_ps(vq0, vd1));
                a11 = _mm256_add_ps(a11, _mm256_mul_ps(vq1, vd1));

                const __m256 vd2 = _mm256_loadu_ps(d2 + k);
                a02 = _mm256_add_ps(a02, _mm256_mul_ps(vq0, vd2));
                a12 = _mm256_add_ps(a12, _mm256_mul_ps(vq1, vd2));

                const __m256 vd3 = _mm256_loadu_ps(d3 + k);
                a03 = _mm256_add_ps(a03, _mm256_mul_ps(vq0, vd3));
                a13 = _mm256_add_ps(a13, _mm256_mul_ps(vq1, vd3));
            }

            float s00 = hsum256_ps(a00), s01 = hsum256_ps(a01);
            float s02 = hsum256_ps(a02), s03 = hsum256_ps(a03);
            float s10 = hsum256_ps(a10), s11 = hsum256_ps(a11);
            float s12 = hsum256_ps(a12), s13 = hsum256_ps(a13);

            for (; k < dim; ++k) {
                const float x0 = q0[k], x1 = q1[k];
                const float y0 = d0[k], y1 = d1[k], y2 = d2[k], y3 = d3[k];
                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
            }
            out0[j] = s00; out0[j + 1] = s01; out0[j + 2] = s02; out0[j + 3] = s03;
            out1[j] = s10; out1[j + 1] = s11; out1[j + 2] = s12; out1[j + 3] = s13;
        }
        for (; j < n_db; ++j) {
            const float* dj = database + j * dim;
            out0[j] = dot_f32(q0, dj, dim);
            out1[j] = dot_f32(q1, dj, dim);
        }
    }
    for (; i < n_q; ++i) {
        const float* qi = queries + i * dim;
        float* out = out_dots + i * n_db;
        for (std::size_t j = 0; j < n_db; ++j) {
            out[j] = dot_f32(qi, database + j * dim, dim);
        }
    }
}

std::uint32_t hamming_bytes_popcnt(const std::uint8_t* a, const std::uint8_t* b, std::size_t bytes) {
    std::uint32_t dist = 0;
    std::size_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        const std::uint64_t x0 = load_u64_unaligned(a + i) ^ load_u64_unaligned(b + i);
        const std::uint64_t x1 = load_u64_unaligned(a + i + 8) ^ load_u64_unaligned(b + i + 8);
        const std::uint64_t x2 = load_u64_unaligned(a + i + 16) ^ load_u64_unaligned(b + i + 16);
        const std::uint64_t x3 = load_u64_unaligned(a + i + 24) ^ load_u64_unaligned(b + i + 24);
        dist += popcnt64_hw(x0) + popcnt64_hw(x1) + popcnt64_hw(x2) + popcnt64_hw(x3);
    }
    for (; i + 8 <= bytes; i += 8) {
        dist += popcnt64_hw(load_u64_unaligned(a + i) ^ load_u64_unaligned(b + i));
    }
    for (; i < bytes; ++i) {
        dist += static_cast<std::uint32_t>(std::popcount(static_cast<unsigned>(a[i] ^ b[i])));
    }
    return dist;
}

void hamming_batch_popcnt(const std::uint8_t* queries, std::size_t n_q,
                          const std::uint8_t* database, std::size_t n_db,
                          std::size_t bytes, std::uint32_t* out_dists) {
    std::size_t i = 0;
    for (; i + 2 <= n_q; i += 2) {
        const std::uint8_t* q0 = queries + i * bytes;
        const std::uint8_t* q1 = queries + (i + 1) * bytes;
        std::uint32_t* out0 = out_dists + i * n_db;
        std::uint32_t* out1 = out_dists + (i + 1) * n_db;
        std::size_t j = 0;
        for (; j + 4 <= n_db; j += 4) {
            const std::uint8_t* d0 = database + j * bytes;
            const std::uint8_t* d1 = database + (j + 1) * bytes;
            const std::uint8_t* d2 = database + (j + 2) * bytes;
            const std::uint8_t* d3 = database + (j + 3) * bytes;
            std::uint32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0;
            std::uint32_t s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            std::size_t k = 0;
            for (; k + 8 <= bytes; k += 8) {
                const std::uint64_t u0 = load_u64_unaligned(q0 + k);
                const std::uint64_t u1 = load_u64_unaligned(q1 + k);
                const std::uint64_t v0 = load_u64_unaligned(d0 + k);
                const std::uint64_t v1 = load_u64_unaligned(d1 + k);
                const std::uint64_t v2 = load_u64_unaligned(d2 + k);
                const std::uint64_t v3 = load_u64_unaligned(d3 + k);
                s00 += popcnt64_hw(u0 ^ v0); s01 += popcnt64_hw(u0 ^ v1);
                s02 += popcnt64_hw(u0 ^ v2); s03 += popcnt64_hw(u0 ^ v3);
                s10 += popcnt64_hw(u1 ^ v0); s11 += popcnt64_hw(u1 ^ v1);
                s12 += popcnt64_hw(u1 ^ v2); s13 += popcnt64_hw(u1 ^ v3);
            }
            for (; k < bytes; ++k) {
                const unsigned u0 = q0[k], u1 = q1[k];
                const unsigned v0 = d0[k], v1 = d1[k], v2 = d2[k], v3 = d3[k];
                s00 += static_cast<std::uint32_t>(std::popcount(u0 ^ v0));
                s01 += static_cast<std::uint32_t>(std::popcount(u0 ^ v1));
                s02 += static_cast<std::uint32_t>(std::popcount(u0 ^ v2));
                s03 += static_cast<std::uint32_t>(std::popcount(u0 ^ v3));
                s10 += static_cast<std::uint32_t>(std::popcount(u1 ^ v0));
                s11 += static_cast<std::uint32_t>(std::popcount(u1 ^ v1));
                s12 += static_cast<std::uint32_t>(std::popcount(u1 ^ v2));
                s13 += static_cast<std::uint32_t>(std::popcount(u1 ^ v3));
            }
            out0[j] = s00; out0[j + 1] = s01; out0[j + 2] = s02; out0[j + 3] = s03;
            out1[j] = s10; out1[j + 1] = s11; out1[j + 2] = s12; out1[j + 3] = s13;
        }
        for (; j < n_db; ++j) {
            const std::uint8_t* dj = database + j * bytes;
            out0[j] = hamming_bytes_popcnt(q0, dj, bytes);
            out1[j] = hamming_bytes_popcnt(q1, dj, bytes);
        }
    }
    for (; i < n_q; ++i) {
        const std::uint8_t* qi = queries + i * bytes;
        std::uint32_t* out = out_dists + i * n_db;
        for (std::size_t j = 0; j < n_db; ++j) {
            out[j] = hamming_bytes_popcnt(qi, database + j * bytes, bytes);
        }
    }
}

} // namespace slimcv::simd

#endif // SLIMCV_AVX2
