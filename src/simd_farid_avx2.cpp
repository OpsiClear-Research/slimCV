#include "farid_simd.hpp"
#include "simd.hpp"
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
