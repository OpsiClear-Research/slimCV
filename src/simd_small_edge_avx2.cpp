#include "simd.hpp"
#include "simd_small_edge_avx2.hpp"
#include "slimcv/image.hpp"
#include <algorithm>
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <type_traits>
namespace slimcv::simd {
namespace {
__m256d load(const double* p) {return _mm256_loadu_pd(p);}
__m256d load(const float* p) {return _mm256_cvtps_pd(_mm_loadu_ps(p));}
__m256d load(const std::uint8_t* p) {
    std::uint32_t bits;std::memcpy(&bits,p,4);
    return _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(bits)))),_mm256_set1_pd(1.0/255.0));
}
void store(double* p,__m256d x) {_mm256_storeu_pd(p,x);}
void store(float* p,__m256d x) {_mm_storeu_ps(p,_mm256_cvtpd_ps(x));}
template<class Input,class Output> std::size_t run(const Input* top,const Input* mid,const Input* bottom,Output* output,
    std::size_t width,std::size_t x,std::size_t end,int operation) {
    const auto divisor=_mm256_set1_pd(std::sqrt(2.0));
    for(;x+4<=end && x+4<width;x+=4) {
        if(operation==0) {
            auto sum=_mm256_sub_pd(_mm256_setzero_pd(),load(top+x));
            sum=_mm256_sub_pd(sum,load(mid+x-1));
            sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_set1_pd(4),load(mid+x)));
            sum=_mm256_sub_pd(sum,load(mid+x+1));sum=_mm256_sub_pd(sum,load(bottom+x));
            store(output+x,sum);
        } else {
            auto a=_mm256_sub_pd(_mm256_add_pd(_mm256_setzero_pd(),load(bottom+x+1)),load(mid+x));
            auto b=_mm256_sub_pd(_mm256_add_pd(_mm256_setzero_pd(),load(bottom+x)),load(mid+x+1));
            a=_mm256_andnot_pd(_mm256_cmp_pd(a,_mm256_setzero_pd(),_CMP_EQ_OQ),a);
            b=_mm256_andnot_pd(_mm256_cmp_pd(b,_mm256_setzero_pd(),_CMP_EQ_OQ),b);
            if(operation==2)store(output+x,a);
            else if(operation==3)store(output+x,b);
            else if constexpr(std::is_same_v<Output,float>) {
                const auto af=_mm256_cvtpd_ps(a),bf=_mm256_cvtpd_ps(b);
                const auto sum=_mm_add_ps(_mm_mul_ps(af,af),_mm_mul_ps(bf,bf));
                store(output+x,_mm256_div_pd(_mm256_cvtps_pd(_mm_sqrt_ps(sum)),divisor));
            } else {
                const auto sum=_mm256_add_pd(_mm256_mul_pd(a,a),_mm256_mul_pd(b,b));
                store(output+x,_mm256_div_pd(_mm256_sqrt_pd(sum),divisor));
            }
        }
    }
    return x;
}
}
#define SMALL_EDGE(Input,Output) std::size_t small_edge(const Input* top,const Input* mid,const Input* bottom,Output* output,std::size_t width,std::size_t begin,std::size_t end,int operation) {return run(top,mid,bottom,output,width,begin,end,operation);}
SMALL_EDGE(float,float)
SMALL_EDGE(double,double)
SMALL_EDGE(std::uint8_t,double)
#undef SMALL_EDGE
namespace {
template<class Input,class Output> std::size_t column_run(const Input* input,Output* output,
    std::size_t height,std::size_t y,std::size_t end,int operation) {
    const auto divisor=_mm256_set1_pd(std::sqrt(2.0));
    for(;y+4<=end && y+4<height;y+=4) {
        const auto current=load(input+y),next=load(input+y+1);
        if(operation==0) {
            auto sum=_mm256_sub_pd(_mm256_setzero_pd(),load(input+y-1));
            sum=_mm256_sub_pd(sum,current);sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_set1_pd(4),current));
            sum=_mm256_sub_pd(sum,current);sum=_mm256_sub_pd(sum,next);
            sum=_mm256_andnot_pd(_mm256_cmp_pd(sum,_mm256_setzero_pd(),_CMP_EQ_OQ),sum);
            store(output+y,sum);
        } else {
            auto gradient=_mm256_sub_pd(_mm256_add_pd(_mm256_setzero_pd(),next),current);
            gradient=_mm256_andnot_pd(_mm256_cmp_pd(gradient,_mm256_setzero_pd(),_CMP_EQ_OQ),gradient);
            if(operation!=1)store(output+y,gradient);
            else if constexpr(std::is_same_v<Output,float>) {
                const auto g=_mm256_cvtpd_ps(gradient),square=_mm_mul_ps(g,g);
                store(output+y,_mm256_div_pd(_mm256_cvtps_pd(_mm_sqrt_ps(_mm_add_ps(square,square))),divisor));
            } else {
                const auto square=_mm256_mul_pd(gradient,gradient);
                store(output+y,_mm256_div_pd(_mm256_sqrt_pd(_mm256_add_pd(square,square)),divisor));
            }
        }
    }
    return y;
}
}
#define COLUMN_EDGE(Input,Output) std::size_t small_edge_column(const Input* input,Output* output,std::size_t height,std::size_t begin,std::size_t end,int operation) {return column_run(input,output,height,begin,end,operation);}
COLUMN_EDGE(float,float)
COLUMN_EDGE(double,double)
COLUMN_EDGE(std::uint8_t,double)
#undef COLUMN_EDGE
namespace {
template<class Input,class Output> std::size_t laplace_run(const Input* const* negative,const Input* const* positive,
    const Input* mid,Output* output,std::size_t width,std::size_t x,std::size_t end,std::size_t outer,std::size_t singletons) {
    const auto center=_mm256_set1_pd(double(2*(outer+singletons+1)));
    for(;x+4<=end && x+4<width;x+=4) {
        auto sum=_mm256_setzero_pd();
        for(std::size_t axis=0;axis<outer;++axis)sum=_mm256_sub_pd(sum,load(negative[axis]+x));
        sum=_mm256_sub_pd(sum,load(mid+x-1));
        const auto pixel=load(mid+x);
        for(std::size_t axis=0;axis<singletons;++axis)sum=_mm256_sub_pd(sum,pixel);
        sum=_mm256_add_pd(sum,_mm256_mul_pd(center,pixel));
        for(std::size_t axis=0;axis<singletons;++axis)sum=_mm256_sub_pd(sum,pixel);
        sum=_mm256_sub_pd(sum,load(mid+x+1));
        for(std::size_t axis=outer;axis>0;--axis)sum=_mm256_sub_pd(sum,load(positive[axis-1]+x));
        sum=_mm256_andnot_pd(_mm256_cmp_pd(sum,_mm256_setzero_pd(),_CMP_EQ_OQ),sum);
        store(output+x,sum);
    }
    return x;
}
}
#define LAPLACE_ND(Input,Output) std::size_t laplace_nd(const Input* const* negative,const Input* const* positive,const Input* mid,Output* output,std::size_t width,std::size_t begin,std::size_t end,std::size_t outer,std::size_t singletons) {return laplace_run(negative,positive,mid,output,width,begin,end,outer,singletons);}
LAPLACE_ND(float,float)
LAPLACE_ND(double,double)
LAPLACE_ND(std::uint8_t,double)
#undef LAPLACE_ND

std::size_t edge_half(const std::uint16_t* input,float* output,std::size_t count) {
    std::size_t i=0;
    for(;i+8<=count;i+=8) {
        const auto raw=_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(input+i)));
        const auto sign=_mm256_slli_epi32(_mm256_and_si256(raw,_mm256_set1_epi32(0x8000)),16);
        const auto exponent=_mm256_and_si256(_mm256_srli_epi32(raw,10),_mm256_set1_epi32(31));
        const auto fraction=_mm256_and_si256(raw,_mm256_set1_epi32(1023));
        auto bits=_mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(exponent,_mm256_set1_epi32(112)),23),_mm256_slli_epi32(fraction,13));
        const auto small=_mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(fraction),_mm256_set1_ps(0.000000059604644775390625f)));
        bits=_mm256_blendv_epi8(bits,small,_mm256_cmpeq_epi32(exponent,_mm256_setzero_si256()));
        const auto special=_mm256_or_si256(_mm256_set1_epi32(0x7f800000),_mm256_slli_epi32(fraction,13));
        bits=_mm256_blendv_epi8(bits,special,_mm256_cmpeq_epi32(exponent,_mm256_set1_epi32(31)));
        _mm256_storeu_ps(output+i,_mm256_castsi256_ps(_mm256_or_si256(sign,bits)));
    }
    return i;
}
std::size_t edge_swap(const unsigned char* input,unsigned char* output,std::size_t count,std::size_t bytes) {
    const auto shuffle128=bytes==2 ? _mm_setr_epi8(1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14) :
        bytes==4 ? _mm_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12) :
        _mm_setr_epi8(7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8);
    const auto shuffle=_mm256_broadcastsi128_si256(shuffle128);
    const auto lanes=32/bytes;std::size_t i=0;
    for(;i+lanes<=count;i+=lanes) {
        const auto value=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(input+i*bytes));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output+i*bytes),_mm256_shuffle_epi8(value,shuffle));
    }
    return i;
}
std::size_t edge_mask(float* output,const unsigned char* mask,std::size_t count,std::ptrdiff_t stride) {
    std::size_t i=0;
    for(;i+8<=count;i+=8) {
        __m256i values;
        if(stride==0)values=_mm256_set1_epi32(mask[0]!=0);
        else if(stride==1)values=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mask+i)));
        else {
            alignas(32) std::int32_t gathered[8];
            for(int j=0;j<8;++j)gathered[j]=mask[std::ptrdiff_t(i+std::size_t(j))*stride]!=0;
            values=_mm256_load_si256(reinterpret_cast<const __m256i*>(gathered));
        }
        values=_mm256_andnot_si256(_mm256_cmpeq_epi32(values,_mm256_setzero_si256()),_mm256_set1_epi32(1));
        _mm256_storeu_ps(output+i,_mm256_mul_ps(_mm256_loadu_ps(output+i),_mm256_cvtepi32_ps(values)));
    }
    return i;
}
std::size_t edge_mask(double* output,const unsigned char* mask,std::size_t count,std::ptrdiff_t stride) {
    std::size_t i=0;
    for(;i+4<=count;i+=4) {
        __m128i values;
        if(stride==0)values=_mm_set1_epi32(mask[0]!=0);
        else if(stride==1) {
            std::uint32_t bytes;std::memcpy(&bytes,mask+i,4);
            values=_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(bytes)));
        } else values=_mm_setr_epi32(mask[std::ptrdiff_t(i)*stride]!=0,mask[std::ptrdiff_t(i+1)*stride]!=0,
            mask[std::ptrdiff_t(i+2)*stride]!=0,mask[std::ptrdiff_t(i+3)*stride]!=0);
        values=_mm_andnot_si128(_mm_cmpeq_epi32(values,_mm_setzero_si128()),_mm_set1_epi32(1));
        _mm256_storeu_pd(output+i,_mm256_mul_pd(_mm256_loadu_pd(output+i),_mm256_cvtepi32_pd(values)));
    }
    return i;
}

namespace {
template<class Input, class Output>
inline Output sobel_scalar_pixel(const Input* top, const Input* mid, const Input* bot,
                                 std::size_t x, std::size_t w) {
    const std::size_t lx = x ? x - 1 : 0;
    const std::size_t rx = x + 1 < w ? x + 1 : w - 1;
    if constexpr (std::is_same_v<Input, std::uint8_t>) {
        const int tl = int(top[lx]), tc = int(top[x]), tr = int(top[rx]);
        const int ml = int(mid[lx]),                   mr = int(mid[rx]);
        const int bl = int(bot[lx]), bc = int(bot[x]), br = int(bot[rx]);
        const int dx_i = (tr - tl) + 2 * (mr - ml) + (br - bl);
        const int dy_i = (bl - tl) + 2 * (bc - tc) + (br - tr);
        return double(std::sqrt(double(dx_i * dx_i + dy_i * dy_i)) / (1020.0 * std::sqrt(2.0)));
    } else if constexpr (std::is_same_v<Input, float>) {
        const float tl = top[lx], tc = top[x], tr = top[rx];
        const float ml = mid[lx],              mr = mid[rx];
        const float bl = bot[lx], bc = bot[x], br = bot[rx];
        const float dx = ((tr - tl) * 0.25f + (mr - ml) * 0.5f) + (br - bl) * 0.25f;
        const float dy = ((bl - tl) * 0.25f + (bc - tc) * 0.5f) + (br - tr) * 0.25f;
        return std::sqrt(dx * dx + dy * dy) / float(std::sqrt(2.0));
    } else {
        const double tl = top[lx], tc = top[x], tr = top[rx];
        const double ml = mid[lx],              mr = mid[rx];
        const double bl = bot[lx], bc = bot[x], br = bot[rx];
        const double dx = ((tr - tl) * 0.25 + (mr - ml) * 0.5) + (br - bl) * 0.25;
        const double dy = ((bl - tl) * 0.25 + (bc - tc) * 0.5) + (br - tr) * 0.25;
        return std::sqrt(dx * dx + dy * dy) / std::sqrt(2.0);
    }
}

struct GradientRow { __m256 l, c, r; };
struct GradientWeights { __m256 outer, center, divisor; };

inline __m256 gradient_f32(const GradientRow& t, const GradientRow& m, const GradientRow& b,
                           const GradientWeights& k) {
    const auto dx = _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(t.r, t.l), k.outer),
                      _mm256_mul_ps(_mm256_sub_ps(m.r, m.l), k.center)),
        _mm256_mul_ps(_mm256_sub_ps(b.r, b.l), k.outer));
    const auto dy = _mm256_add_ps(
        _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(b.l, t.l), k.outer),
                      _mm256_mul_ps(_mm256_sub_ps(b.c, t.c), k.center)),
        _mm256_mul_ps(_mm256_sub_ps(b.r, t.r), k.outer));
    const auto mag2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    return _mm256_div_ps(_mm256_sqrt_ps(mag2), k.divisor);
}

inline GradientRow interior_row(const float* p) {
    return {_mm256_loadu_ps(p - 1), _mm256_loadu_ps(p), _mm256_loadu_ps(p + 1)};
}

inline void sobel_f32_vec(const float* top, const float* mid, const float* bot,
                          float* dst, std::size_t x, __m256 q, __m256 half, __m256 divisor) {
    _mm256_storeu_ps(dst + x, gradient_f32(interior_row(top + x), interior_row(mid + x),
                                          interior_row(bot + x), {q, half, divisor}));
}

// Slide down eight columns so each row's reflected neighbors are formed just once.
enum class Strip { first, interior, last, whole, partial };

template<Strip strip>
__m256 gradient_strip(const float* src, float* dst, std::size_t h, std::size_t w,
                      const GradientWeights& k) {
    constexpr bool partial = strip == Strip::partial;
    constexpr bool first = strip == Strip::first || strip == Strip::whole || partial;
    constexpr bool last = strip == Strip::last || strip == Strip::whole || partial;
    auto left = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    auto right = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
    const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto active = _mm256_cmpgt_epi32(_mm256_set1_epi32(int(w)), lanes);
    if constexpr (partial) {
        // Clamp the last active neighbor and keep all three inactive taps zero.
        left = _mm256_blendv_epi8(lanes, left, active);
        right = _mm256_blendv_epi8(lanes, right, _mm256_cmpgt_epi32(_mm256_set1_epi32(int(w)-1), lanes));
    }
    const auto sample = [&](const float* p) -> GradientRow {
        if constexpr (strip == Strip::interior) return interior_row(p);
        const auto c = partial ? _mm256_maskload_ps(p, active) : _mm256_loadu_ps(p);
        return {first ? _mm256_permutevar8x32_ps(c, left) : _mm256_loadu_ps(p - 1), c,
                last ? _mm256_permutevar8x32_ps(c, right) : _mm256_loadu_ps(p + 1)};
    };

    auto mid = sample(src), top = mid;
    auto unordered = _mm256_setzero_ps();
    for (std::size_t y = 0; y < h; ++y) {
        const auto bot = y + 1 < h ? sample(src + (y + 1) * w) : mid;
        unordered = _mm256_or_ps(unordered, _mm256_cmp_ps(mid.c, mid.c, _CMP_UNORD_Q));
        const auto value = gradient_f32(top, mid, bot, k);
        if constexpr (partial) _mm256_maskstore_ps(dst + y * w, active, value);
        else _mm256_storeu_ps(dst + y * w, value);
        top = mid;
        mid = bot;
    }
    return unordered;
}

inline void sobel_f64_vec(const double* top, const double* mid, const double* bot,
                          double* dst, std::size_t x,
                          __m256d q, __m256d half, __m256d divisor) {
    const auto tl = _mm256_loadu_pd(top + x - 1);
    const auto tc = _mm256_loadu_pd(top + x);
    const auto tr = _mm256_loadu_pd(top + x + 1);
    const auto ml = _mm256_loadu_pd(mid + x - 1);
    const auto mr = _mm256_loadu_pd(mid + x + 1);
    const auto bl = _mm256_loadu_pd(bot + x - 1);
    const auto bc = _mm256_loadu_pd(bot + x);
    const auto br = _mm256_loadu_pd(bot + x + 1);

    const auto dx = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(tr, tl), q),
                      _mm256_mul_pd(_mm256_sub_pd(mr, ml), half)),
        _mm256_mul_pd(_mm256_sub_pd(br, bl), q));
    const auto dy = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(bl, tl), q),
                      _mm256_mul_pd(_mm256_sub_pd(bc, tc), half)),
        _mm256_mul_pd(_mm256_sub_pd(br, tr), q));
    const auto mag2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
    _mm256_storeu_pd(dst + x, _mm256_div_pd(_mm256_sqrt_pd(mag2), divisor));
}

inline __m128i load_4_u8_to_i32(const std::uint8_t* p) {
    std::uint32_t bits;
    std::memcpy(&bits, p, 4);
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(bits)));
}

inline void sobel_u8_vec4(const std::uint8_t* top, const std::uint8_t* mid, const std::uint8_t* bot,
                          double* dst, std::size_t x, __m256d divisor) {
    const auto tl = load_4_u8_to_i32(top + x - 1);
    const auto tc = load_4_u8_to_i32(top + x);
    const auto tr = load_4_u8_to_i32(top + x + 1);
    const auto ml = load_4_u8_to_i32(mid + x - 1);
    const auto mr = load_4_u8_to_i32(mid + x + 1);
    const auto bl = load_4_u8_to_i32(bot + x - 1);
    const auto bc = load_4_u8_to_i32(bot + x);
    const auto br = load_4_u8_to_i32(bot + x + 1);

    const auto mr_ml = _mm_sub_epi32(mr, ml);
    const auto dx_i = _mm_add_epi32(_mm_add_epi32(_mm_sub_epi32(tr, tl), _mm_slli_epi32(mr_ml, 1)), _mm_sub_epi32(br, bl));
    const auto bc_tc = _mm_sub_epi32(bc, tc);
    const auto dy_i = _mm_add_epi32(_mm_add_epi32(_mm_sub_epi32(bl, tl), _mm_slli_epi32(bc_tc, 1)), _mm_sub_epi32(br, tr));
    const auto mag2_i = _mm_add_epi32(_mm_mullo_epi32(dx_i, dx_i), _mm_mullo_epi32(dy_i, dy_i));
    const auto mag2_d = _mm256_cvtepi32_pd(mag2_i);
    _mm256_storeu_pd(dst + x, _mm256_div_pd(_mm256_sqrt_pd(mag2_d), divisor));
}
} // namespace

void sobel_2d_avx2(const float* image, float* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y) {
    if (begin_y >= end_y || w == 0) return;
    const auto q = _mm256_set1_ps(0.25f);
    const auto half = _mm256_set1_ps(0.5f);
    const auto divisor = _mm256_set1_ps(float(std::sqrt(2.0)));
    for (std::size_t y = begin_y; y < end_y; ++y) {
        const float* top = image + (y ? y - 1 : 0) * w;
        const float* mid = image + y * w;
        const float* bot = image + std::min(y + 1, h - 1) * w;
        float* dst = output + y * w;
        dst[0] = sobel_scalar_pixel<float, float>(top, mid, bot, 0, w);
        if (w >= 2) {
            constexpr std::size_t lanes = 8;
            if (w >= lanes + 2) {
                std::size_t x = 1;
                for (; x + lanes <= w - 1; x += lanes) sobel_f32_vec(top, mid, bot, dst, x, q, half, divisor);
                if (x < w - 1) sobel_f32_vec(top, mid, bot, dst, w - 1 - lanes, q, half, divisor);
            } else {
                for (std::size_t x = 1; x < w - 1; ++x) dst[x] = sobel_scalar_pixel<float, float>(top, mid, bot, x, w);
            }
            dst[w - 1] = sobel_scalar_pixel<float, float>(top, mid, bot, w - 1, w);
        }
    }
}

void sobel_2d_avx2(const double* image, double* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y) {
    if (begin_y >= end_y || w == 0) return;
    const auto q = _mm256_set1_pd(0.25);
    const auto half = _mm256_set1_pd(0.5);
    const auto divisor = _mm256_set1_pd(std::sqrt(2.0));
    for (std::size_t y = begin_y; y < end_y; ++y) {
        const double* top = image + (y ? y - 1 : 0) * w;
        const double* mid = image + y * w;
        const double* bot = image + std::min(y + 1, h - 1) * w;
        double* dst = output + y * w;
        dst[0] = sobel_scalar_pixel<double, double>(top, mid, bot, 0, w);
        if (w >= 2) {
            constexpr std::size_t lanes = 4;
            if (w >= lanes + 2) {
                std::size_t x = 1;
                for (; x + lanes <= w - 1; x += lanes) sobel_f64_vec(top, mid, bot, dst, x, q, half, divisor);
                if (x < w - 1) sobel_f64_vec(top, mid, bot, dst, w - 1 - lanes, q, half, divisor);
            } else {
                for (std::size_t x = 1; x < w - 1; ++x) dst[x] = sobel_scalar_pixel<double, double>(top, mid, bot, x, w);
            }
            dst[w - 1] = sobel_scalar_pixel<double, double>(top, mid, bot, w - 1, w);
        }
    }
}

void sobel_2d_avx2(const std::uint8_t* image, double* output,
                   std::size_t h, std::size_t w,
                   std::size_t begin_y, std::size_t end_y) {
    if (begin_y >= end_y || w == 0) return;
    const auto divisor = _mm256_set1_pd(1020.0 * std::sqrt(2.0));
    for (std::size_t y = begin_y; y < end_y; ++y) {
        const std::uint8_t* top = image + (y ? y - 1 : 0) * w;
        const std::uint8_t* mid = image + y * w;
        const std::uint8_t* bot = image + std::min(y + 1, h - 1) * w;
        double* dst = output + y * w;
        dst[0] = sobel_scalar_pixel<std::uint8_t, double>(top, mid, bot, 0, w);
        if (w >= 2) {
            constexpr std::size_t lanes = 4;
            if (w >= lanes + 2) {
                std::size_t x = 1;
                for (; x + lanes <= w - 1; x += lanes) sobel_u8_vec4(top, mid, bot, dst, x, divisor);
                if (x < w - 1) sobel_u8_vec4(top, mid, bot, dst, w - 1 - lanes, divisor);
            } else {
                for (std::size_t x = 1; x < w - 1; ++x) dst[x] = sobel_scalar_pixel<std::uint8_t, double>(top, mid, bot, x, w);
            }
            dst[w - 1] = sobel_scalar_pixel<std::uint8_t, double>(top, mid, bot, w - 1, w);
        }
    }
}
} // namespace slimcv::simd

namespace slimcv::detail {
bool dense_gradient_2d(const float* src, float* result, std::size_t h, std::size_t w, EdgeFilter filter) {
    if (!h || !w) return false;
    float outer, center;
    switch (filter) {
        case EdgeFilter::sobel: outer = 0.25f; center = 0.5f; break;
        case EdgeFilter::prewitt: outer = center = float(1.0 / 3.0); break;
        case EdgeFilter::scharr: outer = 3.0f / 16.0f; center = 10.0f / 16.0f; break;
        default: return false;
    }
    const simd::GradientWeights k{_mm256_set1_ps(outer), _mm256_set1_ps(center),
                                  _mm256_set1_ps(float(std::sqrt(2.0)))};
    using simd::Strip;
    using simd::gradient_strip;
    __m256 unordered;
    if (w == 8) unordered = gradient_strip<Strip::whole>(src, result, h, w, k);
    else if (w < 8) unordered = gradient_strip<Strip::partial>(src, result, h, w, k);
    else {
        unordered = gradient_strip<Strip::first>(src, result, h, w, k);
        for (std::size_t x = 8; x < w - 8; x += 8)
            unordered = _mm256_or_ps(unordered, gradient_strip<Strip::interior>(src + x, result + x, h, w, k));
        // Overlap the previous strip rather than read past the right edge.
        const auto x = w - 8;
        unordered = _mm256_or_ps(unordered, gradient_strip<Strip::last>(src + x, result + x, h, w, k));
    }
    // Scalar borders and vector interiors can select different NaN payloads.
    // Check the samples already in registers, not a separate scan of the plane.
    if (_mm256_movemask_ps(unordered)) gradient_into(src, result, h, w, filter);
    return true;
}
} // namespace slimcv::detail
