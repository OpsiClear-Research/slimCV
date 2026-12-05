#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <immintrin.h>
#include <iterator>
#include <limits>
#include <numeric>
#include <type_traits>

namespace slimcv::simd {
namespace {
template<class T> struct GibbsVector256;
template<class T> struct GibbsVector128;

#define GIBBS_VECTOR_OPS(PREFIX, SUFFIX, LANES) \
    static constexpr std::size_t lanes = LANES; \
    static V set(T x) { return PREFIX##_set1_##SUFFIX(x); } \
    static V load(const T* p) { return PREFIX##_loadu_##SUFFIX(p); } \
    static V add(V a, V b) { return PREFIX##_add_##SUFFIX(a, b); } \
    static V sub(V a, V b) { return PREFIX##_sub_##SUFFIX(a, b); } \
    static V mul(V a, V b) { return PREFIX##_mul_##SUFFIX(a, b); } \
    static V div(V a, V b) { return PREFIX##_div_##SUFFIX(a, b); } \
    static V sqrt(V a) { return PREFIX##_sqrt_##SUFFIX(a); } \
    static V norm2(V re, V im) { return add(mul(re, re), mul(im, im)); } \
    static void store(T* p, V a) { PREFIX##_storeu_##SUFFIX(p, a); } \
    static double sum(V a) { \
        T values[lanes]; \
        PREFIX##_storeu_##SUFFIX(values, a); \
        return std::accumulate(std::begin(values), std::end(values), 0.0); \
    }

template<> struct GibbsVector256<double> {
    using T = double;
    using V = __m256d;
    GIBBS_VECTOR_OPS(_mm256, pd, 4)

    static V normals(const double* p) { return load(p); }
    static void complex_load(const std::complex<T>* p, V& re, V& im) {
        const auto* values = reinterpret_cast<const T*>(p);
        const auto lo = load(values), hi = load(values + 4);
        re = _mm256_permute4x64_pd(_mm256_unpacklo_pd(lo, hi), 0xd8);
        im = _mm256_permute4x64_pd(_mm256_unpackhi_pd(lo, hi), 0xd8);
    }
    static void complex_store(std::complex<T>* p, V re, V im) {
        auto* values = reinterpret_cast<T*>(p);
        const auto lo = _mm256_unpacklo_pd(re, im), hi = _mm256_unpackhi_pd(re, im);
        _mm256_storeu_pd(values, _mm256_permute2f128_pd(lo, hi, 0x20));
        _mm256_storeu_pd(values + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
    }
};

template<> struct GibbsVector256<float> {
    using T = float;
    using V = __m256;
    GIBBS_VECTOR_OPS(_mm256, ps, 8)

    static V normals(const double* p) {
        return _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(p + 4)),
                              _mm256_cvtpd_ps(_mm256_loadu_pd(p)));
    }
    static void complex_load(const std::complex<T>* p, V& re, V& im) {
        const auto* values = reinterpret_cast<const T*>(p);
        const auto lo = load(values), hi = load(values + 8);
        const auto order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        re = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(lo, hi, 0x88), order);
        im = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(lo, hi, 0xdd), order);
    }
    static void complex_store(std::complex<T>* p, V re, V im) {
        auto* values = reinterpret_cast<T*>(p);
        const auto lo = _mm256_unpacklo_ps(re, im), hi = _mm256_unpackhi_ps(re, im);
        _mm256_storeu_ps(values, _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(values + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
};
template<> struct GibbsVector128<double> {
    using T = double;
    using V = __m128d;
    GIBBS_VECTOR_OPS(_mm, pd, 2)

    static V normals(const double* p) { return load(p); }
    static void complex_load(const std::complex<T>* p, V& re, V& im) {
        const auto* values = reinterpret_cast<const T*>(p);
        const auto lo = load(values), hi = load(values + 2);
        re = _mm_unpacklo_pd(lo, hi);
        im = _mm_unpackhi_pd(lo, hi);
    }
    static void complex_store(std::complex<T>* p, V re, V im) {
        auto* values = reinterpret_cast<T*>(p);
        _mm_storeu_pd(values, _mm_unpacklo_pd(re, im));
        _mm_storeu_pd(values + 2, _mm_unpackhi_pd(re, im));
    }
};

template<> struct GibbsVector128<float> {
    using T = float;
    using V = __m128;
    GIBBS_VECTOR_OPS(_mm, ps, 4)

    static V normals(const double* p) {
        return _mm_movelh_ps(_mm_cvtpd_ps(_mm_loadu_pd(p)), _mm_cvtpd_ps(_mm_loadu_pd(p + 2)));
    }
    static void complex_load(const std::complex<T>* p, V& re, V& im) {
        const auto* values = reinterpret_cast<const T*>(p);
        const auto lo = load(values), hi = load(values + 4);
        re = _mm_shuffle_ps(lo, hi, 0x88);
        im = _mm_shuffle_ps(lo, hi, 0xdd);
    }
    static void complex_store(std::complex<T>* p, V re, V im) {
        auto* values = reinterpret_cast<T*>(p);
        _mm_storeu_ps(values, _mm_unpacklo_ps(re, im));
        _mm_storeu_ps(values + 4, _mm_unpackhi_ps(re, im));
    }
};
#undef GIBBS_VECTOR_OPS

template<class T>
bool normal_reciprocal(typename GibbsVector128<T>::V reciprocal) {
    using A = GibbsVector128<T>;
    const auto low = A::set(T(2) * std::numeric_limits<T>::min());
    const auto high = A::set(std::numeric_limits<T>::max());
    if constexpr (std::is_same_v<T, float>) {
        return _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(reciprocal, low),
                                         _mm_cmple_ps(reciprocal, high))) == 15;
    } else {
        return _mm_movemask_pd(_mm_and_pd(_mm_cmpge_pd(reciprocal, low),
                                         _mm_cmple_pd(reciprocal, high))) == 3;
    }
}

__m128 lower(__m256 v) { return _mm256_castps256_ps128(v); }
__m128 upper(__m256 v) { return _mm256_extractf128_ps(v, 1); }
__m128d lower(__m256d v) { return _mm256_castpd256_pd128(v); }
__m128d upper(__m256d v) { return _mm256_extractf128_pd(v, 1); }
__m256 join(__m128 lo, __m128 hi) { return _mm256_set_m128(hi, lo); }
__m256d join(__m128d lo, __m128d hi) { return _mm256_set_m128d(hi, lo); }

template<class T, class A, bool Narrow>
typename A::V variance(typename A::V reciprocal, typename A::V precision, typename A::V half) {
    using N = GibbsVector128<T>;
    if constexpr (std::is_same_v<A, N>) {
        return normal_reciprocal<T>(reciprocal) ? A::mul(half, reciprocal) : A::div(half, precision);
    } else if constexpr (Narrow) {
        // Baseline builds used separate 128-bit decisions. Avoid dividing or
        // multiplying the opposite half when only one half takes that path.
        const bool low = normal_reciprocal<T>(lower(reciprocal));
        const bool high = normal_reciprocal<T>(upper(reciprocal));
        if (low == high) return low ? A::mul(half, reciprocal) : A::div(half, precision);
        return join(low ? N::mul(lower(half), lower(reciprocal)) : N::div(lower(half), lower(precision)),
                    high ? N::mul(upper(half), upper(reciprocal)) : N::div(upper(half), upper(precision)));
    } else {
        const auto low = A::set(T(2) * std::numeric_limits<T>::min());
        const auto high = A::set(std::numeric_limits<T>::max());
        int mask;
        if constexpr (std::is_same_v<T, float>) {
            mask = _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(reciprocal, low, _CMP_GE_OQ),
                                                   _mm256_cmp_ps(reciprocal, high, _CMP_LE_OQ)));
        } else {
            mask = _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(reciprocal, low, _CMP_GE_OQ),
                                                   _mm256_cmp_pd(reciprocal, high, _CMP_LE_OQ)));
        }
        return mask == (1 << A::lanes) - 1 ? A::mul(half, reciprocal) : A::div(half, precision);
    }
}

template<class T>
struct GibbsInputs {
    const std::complex<T>* data;
    const std::complex<T>* transfer;
    const T* reg;
    const T* power;
    const T* reg_power;
    const double* nr;
    const double* ni;
    std::complex<T>* total;
    T noise, prior, previous_count, delta_divisor;
};

template<bool Accumulate, bool MeasureDelta, bool Narrow, class T>
struct GibbsRow {
    using Reduction = std::conditional_t<Narrow, GibbsVector128<T>, GibbsVector256<T>>;
    using R = typename Reduction::V;
    const GibbsInputs<T>& inputs;
    std::array<double, 4>& sums;
    R noise = Reduction::set(0), prior = noise, change = noise, magnitude = noise;

    template<class A, bool Squared>
    void add_norm(typename A::V re, typename A::V im, R& accumulator, double& sum) {
        if constexpr (std::is_same_v<T, float>) {
            T real[A::lanes], imag[A::lanes];
            A::store(real, re);
            A::store(imag, im);
            for (std::size_t lane = 0; lane < A::lanes; ++lane) {
                const double x = real[lane], y = imag[lane];
                const double square = x * x + y * y;
                sum += Squared ? square : (std::isfinite(square) ? std::sqrt(square) : std::hypot(x, y));
            }
        } else {
            auto value = A::norm2(re, im);
            if constexpr (!Squared) value = A::sqrt(value);
            if constexpr (std::is_same_v<A, Reduction>) {
                accumulator = Reduction::add(accumulator, value);
            } else {
                // Keep the original two-lane summation order on baseline x86.
                accumulator = Reduction::add(accumulator, lower(value));
                accumulator = Reduction::add(accumulator, upper(value));
            }
        }
    }

    template<class A>
    std::size_t blocks(std::size_t i, std::size_t end) {
        using V = typename A::V;
        const auto& [data, transfer, reg, power, reg_power, nr, ni, total, noise_value, prior_value,
                     previous_count, delta_divisor] = inputs;
        const auto one = A::set(1), half = A::set(0.5);
        const auto noise_work = A::set(noise_value), neg_noise = A::set(-noise_value);
        const auto prior_work = A::set(prior_value);
        const auto previous = A::set(previous_count), divisor = A::set(delta_divisor);
        for (; i < end && end - i >= A::lanes; i += A::lanes) {
            V hr, hi, re, im;
            A::complex_load(transfer + i, hr, hi);
            A::complex_load(data + i, re, im);
            const auto precision = A::add(A::mul(noise_work, A::load(power + i)),
                                          A::mul(prior_work, A::load(reg_power + i)));
            const auto reciprocal = A::div(one, precision);
            const auto fr = A::mul(A::mul(noise_work, hr), reciprocal);
            const auto fi = A::mul(A::mul(neg_noise, hi), reciprocal);
            const auto scale = A::sqrt(variance<T, A, Narrow>(reciprocal, precision, half));
            const auto sr = A::add(A::sub(A::mul(fr, re), A::mul(fi, im)),
                                   A::mul(scale, A::normals(nr + i)));
            const auto si = A::add(A::add(A::mul(fr, im), A::mul(fi, re)),
                                   A::mul(scale, A::normals(ni + i)));
            const auto rr = A::sub(re, A::sub(A::mul(sr, hr), A::mul(si, hi)));
            const auto ri = A::sub(im, A::add(A::mul(sr, hi), A::mul(si, hr)));
            const auto regularizer = A::load(reg + i);
            const auto pr = A::mul(sr, regularizer), pi = A::mul(si, regularizer);
            add_norm<A, true>(rr, ri, noise, sums[0]);
            add_norm<A, true>(pr, pi, prior, sums[1]);
            if constexpr (Accumulate) {
                V old_re, old_im;
                A::complex_load(total + i, old_re, old_im);
                const auto new_re = A::add(old_re, sr), new_im = A::add(old_im, si);
                A::complex_store(total + i, new_re, new_im);
                if constexpr (MeasureDelta) {
                    const auto dr = A::div(A::sub(A::mul(previous, sr), old_re), divisor);
                    const auto di = A::div(A::sub(A::mul(previous, si), old_im), divisor);
                    add_norm<A, false>(dr, di, change, sums[2]);
                    add_norm<A, false>(new_re, new_im, magnitude, sums[3]);
                }
            }
        }
        return i;
    }

    std::size_t run(std::size_t i, std::size_t end) {
        i = blocks<GibbsVector256<T>>(i, end);
        if constexpr (Narrow) i = blocks<GibbsVector128<T>>(i, end);
        sums[0] += Reduction::sum(noise);
        sums[1] += Reduction::sum(prior);
        if constexpr (MeasureDelta) {
            sums[2] += Reduction::sum(change);
            sums[3] += Reduction::sum(magnitude);
        }
        return i;
    }
};
} // namespace

template<bool Accumulate, bool MeasureDelta, class T>
std::size_t gibbs_vector_avx2(const std::complex<T>* data, const std::complex<T>* transfer,
    const T* reg, const T* power, const T* reg_power, const double* nr, const double* ni,
    std::complex<T>* total, T noise, T prior, T previous_count, T delta_divisor,
    std::size_t i, std::size_t end, bool narrow, std::array<double, 4>& sums) {
    const GibbsInputs<T> inputs{data, transfer, reg, power, reg_power, nr, ni, total,
                                noise, prior, previous_count, delta_divisor};
    if (narrow) return GibbsRow<Accumulate, MeasureDelta, true, T>{inputs, sums}.run(i, end);
    return GibbsRow<Accumulate, MeasureDelta, false, T>{inputs, sums}.run(i, end);
}

#define INSTANTIATE_GIBBS(T, ACCUMULATE, DELTA) \
    template std::size_t gibbs_vector_avx2<ACCUMULATE, DELTA, T>(const std::complex<T>*, \
        const std::complex<T>*, const T*, const T*, const T*, const double*, const double*, \
        std::complex<T>*, T, T, T, T, std::size_t, std::size_t, bool, std::array<double, 4>&)
INSTANTIATE_GIBBS(float, false, false);
INSTANTIATE_GIBBS(float, true, false);
INSTANTIATE_GIBBS(float, true, true);
INSTANTIATE_GIBBS(double, false, false);
INSTANTIATE_GIBBS(double, true, false);
INSTANTIATE_GIBBS(double, true, true);
#undef INSTANTIATE_GIBBS
} // namespace slimcv::simd
