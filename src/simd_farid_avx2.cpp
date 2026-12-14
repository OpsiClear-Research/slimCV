#include "farid_simd.hpp"
#include "gradient_factored.hpp"
#include "gradient_nd_detail.hpp"
#include "simd.hpp"
#include "slimcv/pipeline_resources.hpp"
#include <immintrin.h>
#include <cstring>
#include <type_traits>
namespace slimcv::simd {
namespace {
__m256d load(const double* p) {return _mm256_loadu_pd(p);}
__m256d load(const float* p) {return _mm256_cvtps_pd(_mm_loadu_ps(p));}
__m256d load(const std::uint8_t* p) {
    std::uint32_t bytes;std::memcpy(&bytes,p,4);
    return _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(bytes)))),_mm256_set1_pd(1.0/255.0));
}

// If the samples lie on a sufficiently coarse binary grid, the full Sobel
// contraction fits eight signed lanes. Keep the two factors of 1/4 out of
// the strip, then restore the scale at the component rounding boundary.
struct Sobel8 {
    static constexpr std::size_t lanes = 8;
    static __m256i load(const std::int32_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store(std::int32_t* p, __m256i x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x);
    }
    static __m256i add(__m256i a, __m256i b) { return _mm256_add_epi32(a, b); }
    static __m256 add(__m256 a, __m256 b) { return _mm256_add_ps(a, b); }
    static __m256i sub(__m256i a, __m256i b) { return _mm256_sub_epi32(a, b); }
    static void finish(float* p, __m256 sum, float divisor) {
        _mm256_storeu_ps(p, _mm256_div_ps(_mm256_sqrt_ps(sum), _mm256_set1_ps(divisor)));
    }

    struct Taps {
        using Storage = std::int32_t;
        float scale, unit, divisor;

        __m256i sample(const Sobel8&, const float* p) const {
            return _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), _mm256_set1_ps(scale)));
        }
        double sample(detail::factored::Scalar, const float* p) const { return double(*p) * scale; }

        template<class V, class D>
        static auto smooth(V v, D a, D b, D c) {
            return v.add(v.add(a, c), v.add(b, b));
        }

        __m256 square(const Sobel8&, __m256i x) const {
            const auto f = _mm256_mul_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(unit));
            return _mm256_mul_ps(f, f);
        }
        float square(detail::factored::Scalar v, double x) const { return v.square(x * unit); }
    };
};

struct Gradient4 {
    static constexpr std::size_t lanes = 4;
    template<class T> static __m256d load(const T* p) { return simd::load(p); }
    static void store(double* p, __m256d x) { _mm256_storeu_pd(p, x); }
    static __m256d add(__m256d a, __m256d b) { return _mm256_add_pd(a, b); }
    static __m128 add(__m128 a, __m128 b) { return _mm_add_ps(a, b); }
    static __m256d sub(__m256d a, __m256d b) { return _mm256_sub_pd(a, b); }
    static __m256d mul(__m256d a, double b) { return _mm256_mul_pd(a, _mm256_set1_pd(b)); }
    static __m128 square(__m256d x) {
        const auto f = _mm256_cvtpd_ps(x);
        return _mm_mul_ps(f, f);
    }
    static void finish(float* p, __m128 sum, float divisor) {
        _mm_storeu_ps(p, _mm_div_ps(_mm_sqrt_ps(sum), _mm_set1_ps(divisor)));
    }

    static std::size_t range(const float* src, std::size_t count, detail::factored::Range& r, bool sobel3) {
        if (count < 8) {
            r.quantum = 0; // scalar scan only
            return 0;
        }
        auto low = _mm256_set1_epi32(-1), high = _mm256_setzero_si256(), quantum = low;
        const auto mask = _mm256_set1_epi32(0x7fffffff);
        const auto inspect = [&](std::size_t i) {
            const auto mag = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(src + i)), mask);
            const auto below = _mm256_sub_epi32(mag, _mm256_set1_epi32(1));
            low = _mm256_min_epu32(low, below);
            high = _mm256_max_epu32(high, mag);
            if (sobel3) {
                // The low set bit of the significand is 2^k (including the
                // implicit bit). Convert only that exact integer, never the
                // unchecked input. Adding its exponent to 'below' bounds
                // e+k from below, by one extra bit for exact powers of two.
                // Zero stays UINT32_MAX and does not constrain the grid.
                const auto bit = _mm256_min_epu32(_mm256_andnot_si256(below, mag), _mm256_set1_epi32(1 << 23));
                const auto power = _mm256_castps_si256(_mm256_cvtepi32_ps(bit));
                quantum = _mm256_min_epu32(quantum, _mm256_add_epi32(below, power));
            }
        };
        for (std::size_t i = 0; i < count - 8; i += 8) inspect(i);
        inspect(count - 8);
        alignas(32) std::uint32_t lows[8], highs[8], units[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lows), low);
        _mm256_store_si256(reinterpret_cast<__m256i*>(highs), high);
        _mm256_store_si256(reinterpret_cast<__m256i*>(units), quantum);
        for (int j = 0; j < 8; ++j) {
            r.low = std::min(r.low, lows[j]);
            r.high = std::max(r.high, highs[j]);
            r.quantum = std::min(r.quantum, units[j]);
        }
        return count;
    }

    static bool integer_sobel(const float* src, float* dst, std::span<const std::size_t> shape,
                              float divisor, std::size_t begin, std::size_t end,
                              const detail::factored::Range& bounds) {
        // The original double-exactness check has already passed. A sample's
        // least significant bit is 2^(e+k-23). In units of 2^q every sample
        // must be integral and strictly below 2^26 in magnitude, so even the
        // full integer L1 norm (2*4*4) keeps every partial sum below 2^31.
        const int high = int(bounds.high >> 23) - 127;
        const int q = high - 25;
        const int least = int(bounds.quantum >> 23) - 2 * 127 - 23;
        // With normal scales and normal nonzero responses, float rounding
        // commutes with rescaling. The derivative magnitude is at most 2*max.
        if (least < q || q - 4 < -126 || high > 126) return false;
        const Sobel8::Taps taps{std::ldexp(1.f, -q), std::ldexp(1.f, q - 4), divisor};
        detail::factored::apply<3, Sobel8>(src, dst, shape, taps, begin, end);
        return true;
    }
};

void store(float* output,__m256d value,bool replace,bool square) {
    auto result=_mm256_cvtpd_ps(value);
    if(square)result=_mm_mul_ps(result,result);
    if(!replace)result=_mm_add_ps(_mm_loadu_ps(output),result);
    _mm_storeu_ps(output,result);
}
void store(double* output,__m256d value,bool replace,bool square) {
    if(square)value=_mm256_mul_pd(value,value);
    if(!replace)value=_mm256_add_pd(_mm256_loadu_pd(output),value);
    _mm256_storeu_pd(output,value);
}
template<class Input, class Output>
std::size_t line(const Input* input, Output* output, std::size_t x, std::size_t end) {
    // MSVC can fold a packed +0 even under /fp:strict. Load the initial
    // accumulator once so both paths retain the scalar (+0, -0) zero sign.
    volatile Output identity = 0;
    const auto zero = identity;
    if constexpr (std::is_same_v<Input, float>) {
        // A finite binary32 sum near a rounding boundary is exact in
        // binary64 (at most 24 + 25 + 1 bits). At larger exponent gaps
        // the smaller term can't reach a midpoint, but still sets inexact.
        // Subnormal sums are exact multiples of 2^-149. Keep +0 - left
        // instead of right - left so (+0, -0) still produces positive zero.
        if (x + 8 <= end && pipeline::resource::standard_fp()) {
            const auto magnitude = [](__m256 v) {
                return _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x7fffffff));
            };
            for (; x + 8 <= end; x += 8) {
                const auto a = _mm256_loadu_ps(input + x - 1);
                const auto b = _mm256_loadu_ps(input + x + 1);
                const auto high = _mm256_max_epi32(magnitude(a), magnitude(b));
                // Let the original ordered products handle nonfinite values
                // (including signaling NaNs) before doing any arithmetic.
                const auto special = _mm256_cmpgt_epi32(high, _mm256_set1_epi32(0x7f7fffff));
                if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) break;
                const auto neg = _mm256_sub_ps(_mm256_set1_ps(zero), a);
                _mm256_storeu_ps(output + x, _mm256_add_ps(neg, b));
            }
        }
    }
    const auto left = _mm256_set1_pd(-1.), right = _mm256_set1_pd(1.);
    for (; x + 4 <= end; x += 4) {
        auto sum = _mm256_add_pd(_mm256_set1_pd(zero), _mm256_mul_pd(load(input + x - 1), left));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(load(input + x + 1), right));
        store(output + x, sum, true, false);
    }
    return x;
}

template<class Input,class Output> std::size_t row(const void* const* sources,const std::ptrdiff_t* shifts,
    const double* weights,std::size_t taps,Output* output,std::size_t width,std::size_t x,std::size_t end,
    double cval,bool replace,bool square) {
    const auto constant=_mm256_set1_pd(cval);
    // Four independent accumulators hide the dependent-add latency without
    // reassociating any individual output's lexicographic coefficient sequence.
    for(;x+16<=end && x+18<=width;x+=16) {
        auto a=_mm256_setzero_pd(),b=a,c=a,d=a;
        for(std::size_t tap=0;tap<taps;++tap) {
            const auto weight=_mm256_set1_pd(weights[tap]);
            const auto* source=static_cast<const Input*>(sources[tap]);
            if(source) {
                const auto* p=source+std::ptrdiff_t(x)+shifts[tap];
                a=_mm256_add_pd(a,_mm256_mul_pd(load(p),weight));
                b=_mm256_add_pd(b,_mm256_mul_pd(load(p+4),weight));
                c=_mm256_add_pd(c,_mm256_mul_pd(load(p+8),weight));
                d=_mm256_add_pd(d,_mm256_mul_pd(load(p+12),weight));
            } else {
                const auto value=_mm256_mul_pd(constant,weight);
                a=_mm256_add_pd(a,value);b=_mm256_add_pd(b,value);
                c=_mm256_add_pd(c,value);d=_mm256_add_pd(d,value);
            }
        }
        store(output+x,a,replace,square);store(output+x+4,b,replace,square);
        store(output+x+8,c,replace,square);store(output+x+12,d,replace,square);
    }
    for(;x+4<=end && x+6<=width;x+=4) {
        auto sum=_mm256_setzero_pd();
        for(std::size_t tap=0;tap<taps;++tap) {
            const auto* source=static_cast<const Input*>(sources[tap]);
            const auto value=source ? load(source+std::ptrdiff_t(x)+shifts[tap]) : constant;
            sum=_mm256_add_pd(sum,_mm256_mul_pd(value,_mm256_set1_pd(weights[tap])));
        }
        store(output+x,sum,replace,square);
    }
    return x;
}

template<class Load>
__m256d smooth_strip(const Load& value) {
    const auto w0 = _mm256_set1_pd(detail::farid_smooth[0]);
    const auto w1 = _mm256_set1_pd(detail::farid_smooth[1]);
    const auto w2 = _mm256_set1_pd(detail::farid_smooth[2]);
    auto sum = _mm256_add_pd(_mm256_setzero_pd(), _mm256_mul_pd(value(0), w0));
    sum = _mm256_add_pd(sum, _mm256_mul_pd(value(1), w1));
    sum = _mm256_add_pd(sum, _mm256_mul_pd(value(2), w2));
    sum = _mm256_add_pd(sum, _mm256_mul_pd(value(3), w1));
    return _mm256_add_pd(sum, _mm256_mul_pd(value(4), w0));
}

template<class Input>
std::size_t hsmooth_strip(const Input* src, double* dst, std::size_t cols) {
    std::size_t x = 0;
    for (; x + 4 <= cols; x += 4) {
        const auto sum = smooth_strip([&](std::size_t tap) { return load(src + x + tap); });
        _mm256_storeu_pd(dst + x, sum);
    }
    return x;
}

template<class Input>
std::size_t vsmooth_strip(const Input* const* rows, double* dst, std::size_t cols, double cval) {
    const auto fill = _mm256_set1_pd(cval);
    std::size_t x = 0;
    for (; x + 4 <= cols; x += 4) {
        const auto sum = smooth_strip([&](std::size_t tap) {
            return rows[tap] ? load(rows[tap] + x) : fill;
        });
        _mm256_storeu_pd(dst + x, sum);
    }
    return x;
}

template<class Source, class Output>
std::size_t edge_strip(const Source& source, Output* dst, std::size_t cols,
                       const double* weights, bool directional, bool square) {
    const auto w0 = _mm256_set1_pd(weights[4]);
    const auto w1 = _mm256_set1_pd(weights[3]);
    const auto w3 = _mm256_set1_pd(weights[1]);
    const auto w4 = _mm256_set1_pd(weights[0]);
    std::size_t x = 0;
    for (; x + 4 <= cols; x += 4) {
        // Keep axis_response's ordered products, including its initial zero.
        auto sum = _mm256_add_pd(_mm256_setzero_pd(), _mm256_mul_pd(load(source(0) + x), w0));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(load(source(1) + x), w1));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(load(source(3) + x), w3));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(load(source(4) + x), w4));
        store(dst + x, sum, directional, square);
    }
    return x;
}
}

std::size_t farid_2d_hsmooth_u8(const std::uint8_t* src, double* dst, std::size_t cols) {
    return hsmooth_strip(src, dst, cols);
}
std::size_t farid_2d_hsmooth_f32(const float* src, double* dst, std::size_t cols) {
    return hsmooth_strip(src, dst, cols);
}
std::size_t farid_2d_hsmooth_f64(const double* src, double* dst, std::size_t cols) {
    return hsmooth_strip(src, dst, cols);
}

std::size_t farid_2d_vsmooth(const std::uint8_t* const* rows, double* dst, std::size_t cols, double cval) {
    return vsmooth_strip(rows, dst, cols, cval);
}
std::size_t farid_2d_vsmooth(const float* const* rows, double* dst, std::size_t cols, double cval) {
    return vsmooth_strip(rows, dst, cols, cval);
}
std::size_t farid_2d_vsmooth(const double* const* rows, double* dst, std::size_t cols, double cval) {
    return vsmooth_strip(rows, dst, cols, cval);
}

std::size_t farid_2d_hedge(const double* src, float* dst, std::size_t cols,
                         const double* weights, bool directional, bool square) {
    return edge_strip([&](std::size_t tap) { return src + tap; }, dst, cols, weights, directional, square);
}
std::size_t farid_2d_hedge(const double* src, double* dst, std::size_t cols,
                         const double* weights, bool directional, bool square) {
    return edge_strip([&](std::size_t tap) { return src + tap; }, dst, cols, weights, directional, square);
}
std::size_t farid_2d_vedge(const double* const* rows, float* dst, std::size_t cols,
                         const double* weights, bool directional, bool square) {
    return edge_strip([&](std::size_t tap) { return rows[tap]; }, dst, cols, weights, directional, square);
}
std::size_t farid_2d_vedge(const double* const* rows, double* dst, std::size_t cols,
                         const double* weights, bool directional, bool square) {
    return edge_strip([&](std::size_t tap) { return rows[tap]; }, dst, cols, weights, directional, square);
}

bool factored_gradient(const float* src, float* dst, std::span<const std::size_t> shape,
                       EdgeFilter filter, int workers) {
    return detail::factored::try_apply<Gradient4>(src, dst, shape, filter, workers);
}

std::size_t gradient_line(const float* input, float* output, std::size_t x, std::size_t end) {
    return line(input, output, x, end);
}
std::size_t gradient_line(const double* input, double* output, std::size_t x, std::size_t end) {
    return line(input, output, x, end);
}
std::size_t gradient_line(const std::uint8_t* input, double* output, std::size_t x, std::size_t end) {
    return line(input, output, x, end);
}

std::size_t farid_row(const void* const* rows,const std::ptrdiff_t* shifts,const double* weights,std::size_t taps,
    void* output,PixelType type,std::size_t width,std::size_t begin,std::size_t end,double cval,bool replace,bool square) {
    if(type==PixelType::float32)return row<float>(rows,shifts,weights,taps,static_cast<float*>(output),width,begin,end,cval,replace,square);
    if(type==PixelType::float64)return row<double>(rows,shifts,weights,taps,static_cast<double*>(output),width,begin,end,cval,replace,square);
    return row<std::uint8_t>(rows,shifts,weights,taps,static_cast<double*>(output),width,begin,end,cval,replace,square);
}
std::size_t farid_finish(float* output,std::size_t count,double divisor) {
    std::size_t i=0;const auto denominator=_mm256_set1_ps(float(divisor));
    for(;i+8<=count;i+=8)_mm256_storeu_ps(output+i,_mm256_div_ps(_mm256_sqrt_ps(_mm256_loadu_ps(output+i)),denominator));
    return i;
}
std::size_t farid_finish(double* output,std::size_t count,double divisor) {
    std::size_t i=0;const auto denominator=_mm256_set1_pd(divisor);
    for(;i+4<=count;i+=4)_mm256_storeu_pd(output+i,_mm256_div_pd(_mm256_sqrt_pd(_mm256_loadu_pd(output+i)),denominator));
    return i;
}
}
