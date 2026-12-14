#include "simd.hpp"
#include "simd_gaussian_nd_avx2.hpp"
#include <immintrin.h>
#include <cstring>
#include <limits>
#include <type_traits>
#include "resize_cast.hpp"
#include "resize_gaussian.hpp"
namespace slimcv::simd {
namespace {
__m128i low32(__m256i x) {x=_mm256_shuffle_epi32(x,_MM_SHUFFLE(2,0,2,0));return _mm_unpacklo_epi64(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));}
__m256d unsigned32(__m128i x) {
    return _mm256_add_pd(_mm256_cvtepi32_pd(x),_mm256_mul_pd(_mm256_cvtepi32_pd(_mm_srli_epi32(x,31)),_mm256_set1_pd(4294967296.0)));
}
template<class T> __m256d raw(const T* p) {
    if constexpr(sizeof(T)==1) {
        std::uint32_t value;std::memcpy(&value,p,4);const auto bytes=_mm_cvtsi32_si128(int(value));
        return _mm256_cvtepi32_pd(std::is_signed_v<T> ? _mm_cvtepi8_epi32(bytes) : _mm_cvtepu8_epi32(bytes));
    } else if constexpr(sizeof(T)==2) {
        const auto words=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm256_cvtepi32_pd(std::is_signed_v<T> ? _mm_cvtepi16_epi32(words) : _mm_cvtepu16_epi32(words));
    } else if constexpr(sizeof(T)==4) {
        const auto values=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        return std::is_signed_v<T> ? _mm256_cvtepi32_pd(values) : unsigned32(values);
    } else {
        const auto values=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto lo=unsigned32(low32(values));const auto high=low32(_mm256_srli_epi64(values,32));
        const auto hi=std::is_signed_v<T> ? _mm256_cvtepi32_pd(high) : unsigned32(high);
        return _mm256_add_pd(_mm256_mul_pd(hi,_mm256_set1_pd(4294967296.0)),lo);
    }
}
template<class T,bool Boolean=false> std::size_t convert(const void* source,double* output,std::size_t count,bool preserve) {
    const auto* input=static_cast<const T*>(source);std::size_t i=0;
    const auto scale=_mm256_set1_pd(1.0/double(std::numeric_limits<T>::max())),negative_one=_mm256_set1_pd(-1);
    for(;i+4<=count;i+=4) {
        auto value=raw(input+i);
        if constexpr(Boolean)value=_mm256_and_pd(_mm256_cmp_pd(value,_mm256_setzero_pd(),_CMP_NEQ_OQ),_mm256_set1_pd(1));
        else if(!preserve) {value=_mm256_mul_pd(value,scale);if constexpr(std::is_signed_v<T>)value=_mm256_max_pd(value,negative_one);}
        _mm256_storeu_pd(output+i,value);
    }
    return i;
}
template<class T> void store_raw(T* output,__m256d value) {
    if constexpr(sizeof(T)==8) {
        alignas(32) double values[4];_mm256_store_pd(values,value);
        for(int lane=0;lane<4;++lane)output[lane]=detail::resize_raw_cast<T>(values[lane]);
    } else {
        auto high_bit=_mm_setzero_si128();int safe_bits=15;
        auto safe_value=value;
        if constexpr(std::is_same_v<T,std::uint32_t>) {
            const auto safe=_mm256_and_pd(_mm256_cmp_pd(value,_mm256_set1_pd(-0x1p31),_CMP_GE_OQ),
                                         _mm256_cmp_pd(value,_mm256_set1_pd(0x1p32),_CMP_LT_OQ));
            safe_bits=_mm256_movemask_pd(safe);safe_value=_mm256_and_pd(value,safe);
            const auto upper=_mm256_cmp_pd(safe_value,_mm256_set1_pd(0x1p31),_CMP_GE_OQ);
            safe_value=_mm256_sub_pd(safe_value,_mm256_and_pd(upper,_mm256_set1_pd(0x1p31)));
            const int mask=_mm256_movemask_pd(upper);
            high_bit=_mm_set_epi32(mask&8 ? std::numeric_limits<std::int32_t>::min() : 0,
                                  mask&4 ? std::numeric_limits<std::int32_t>::min() : 0,
                                  mask&2 ? std::numeric_limits<std::int32_t>::min() : 0,
                                  mask&1 ? std::numeric_limits<std::int32_t>::min() : 0);
        }
        auto integers=_mm_xor_si128(_mm256_cvttpd_epi32(safe_value),high_bit);
        if constexpr(sizeof(T)==4)_mm_storeu_si128(reinterpret_cast<__m128i*>(output),integers);
        else if constexpr(sizeof(T)==2) {
            integers=_mm_and_si128(integers,_mm_set1_epi32(65535));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(output),_mm_packus_epi32(integers,_mm_setzero_si128()));
        } else {
            integers=_mm_and_si128(integers,_mm_set1_epi32(255));
            const auto words=_mm_packus_epi32(integers,_mm_setzero_si128());
            const auto bytes=_mm_packus_epi16(words,_mm_setzero_si128());
            const auto packed=_mm_cvtsi128_si32(bytes);std::memcpy(output,&packed,4);
        }
        if constexpr(std::is_same_v<T,std::uint32_t>)if(safe_bits!=15) {
            alignas(32) double values[4];_mm256_store_pd(values,value);
            for(int lane=0;lane<4;++lane)if(!(safe_bits&(1<<lane)))output[lane]=detail::resize_raw_cast<T>(values[lane]);
        }
    }
}
template<class T> std::size_t raw_rows(const void* const* left,const void* const* right,
    const void* center,void* output,std::size_t count,std::size_t radius,
    const double* weights,double center_weight,double cval) {
    const auto constant=_mm256_set1_pd(cval),weight=_mm256_set1_pd(center_weight);
    std::size_t i=0;
    for(;i+4<=count;i+=4) {
        auto sum=_mm256_mul_pd(raw(static_cast<const T*>(center)+i),weight);
        for(std::size_t j=0;j<radius;++j) {
            const auto a=left[j] ? raw(static_cast<const T*>(left[j])+i) : constant;
            const auto b=right[j] ? raw(static_cast<const T*>(right[j])+i) : constant;
            sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(a,b),_mm256_set1_pd(weights[j])));
        }
        store_raw(static_cast<T*>(output)+i,sum);
    }
    return i;
}
template<bool Single> __m256d load(const void* data,std::size_t offset) {
    if constexpr(Single)return _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(data)+offset));
    else return _mm256_loadu_pd(static_cast<const double*>(data)+offset);
}
template<bool Single> void store(void* data,std::size_t offset,__m256d value) {
    if constexpr(Single)_mm_storeu_ps(static_cast<float*>(data)+offset,_mm256_cvtpd_ps(value));
    else _mm256_storeu_pd(static_cast<double*>(data)+offset,value);
}
void store(void* data,std::size_t offset,bool single,__m256d value) {
    if(single)store<true>(data,offset,value);
    else store<false>(data,offset,value);
}
}
std::size_t gaussian_prepare(const void* input,double* output,std::size_t count,PixelType type,bool preserve) {
    switch(type) {
    case PixelType::boolean:return convert<std::uint8_t,true>(input,output,count,preserve);
#define RAW(tag,T) case PixelType::tag:return convert<T>(input,output,count,preserve);
    RAW(uint8,std::uint8_t) RAW(int8,std::int8_t) RAW(uint16,std::uint16_t) RAW(int16,std::int16_t)
    RAW(uint32,std::uint32_t) RAW(int32,std::int32_t) RAW(uint64,std::uint64_t) RAW(int64,std::int64_t)
    default:return 0;
    }
#undef RAW
}
std::size_t gaussian_raw_rows(const void* const* left,const void* const* right,const void* center,void* output,
    std::size_t count,std::size_t radius,const double* weights,double center_weight,double cval,PixelType type) {
    switch(type) {
        #define RAW_ROWS(tag,T) case PixelType::tag:return raw_rows<T>(left,right,center,output,count,radius,weights,center_weight,cval);
        RAW_ROWS(uint8,std::uint8_t) RAW_ROWS(int8,std::int8_t) RAW_ROWS(uint16,std::uint16_t) RAW_ROWS(int16,std::int16_t)
        RAW_ROWS(uint32,std::uint32_t) RAW_ROWS(int32,std::int32_t) RAW_ROWS(uint64,std::uint64_t) RAW_ROWS(int64,std::int64_t)
        #undef RAW_ROWS
        default:return 0;
    }
}
namespace {
struct FourTaps { __m256d a,b,c,d; };

// A tap in one output is the next tap in its neighbor. Widen each input
// once, keeping the two center-first, outside-in sums independent.
template<bool Single, std::size_t FixedRadius>
std::size_t rows_pair(const void* const* left, const void* const* right, void* first,
                      void* second, std::size_t count, std::size_t r, const double* weights) {
    const auto radius = FixedRadius ? FixedRadius : r;
    const auto middle = _mm256_set1_pd(weights[radius]);
    std::size_t x = 0;
    for (; x+4 <= count; x+=4) {
        const auto c0 = load<Single>(left[radius], x), c1 = load<Single>(right[radius], x);
        auto a = _mm256_mul_pd(c0, middle), b = _mm256_mul_pd(c1, middle);
        auto lo = load<Single>(left[0], x), hi = load<Single>(right[0], x);
        for (std::size_t j = 0; j < radius; ++j) {
            const auto l = j+1 == radius ? c0 : load<Single>(left[j+1], x);
            const auto h = j+1 == radius ? c1 : load<Single>(right[j+1], x);
            const auto w = _mm256_set1_pd(weights[j]);
            a = _mm256_add_pd(a, _mm256_mul_pd(_mm256_add_pd(lo, h), w));
            b = _mm256_add_pd(b, _mm256_mul_pd(_mm256_add_pd(l, hi), w));
            lo = l;
            hi = h;
        }
        store<Single>(first, x, a);
        store<Single>(second, x, b);
    }
    return x;
}

inline __m256d shift1_pd(__m256d p, __m256d q) {
    return _mm256_shuffle_pd(p, _mm256_permute2f128_pd(p, q, 0x21), 0x5);
}
inline __m256d shift2_pd(__m256d p, __m256d q) {
    return _mm256_permute2f128_pd(p, q, 0x21);
}
inline __m256d shift3_pd(__m256d p, __m256d q) {
    return _mm256_shuffle_pd(_mm256_permute2f128_pd(p, q, 0x21), q, 0x5);
}

template<bool InputSingle,bool OutputSingle,bool Interior>
std::size_t gaussian_rows_impl(const void* const* left,const void* const* right,const void* center,void* output,
    std::size_t count,std::size_t radius,const double* weights,double center_weight,double cval) {
    const auto middle=_mm256_set1_pd(center_weight),constant=_mm256_set1_pd(cval);std::size_t x=0;
    const auto tap=[&](const void* row,std::size_t offset) {
        if constexpr(Interior)return load<InputSingle>(row,offset);
        else return row ? load<InputSingle>(row,offset) : constant;
    };
    const auto block=[&](const void* row,std::size_t offset) -> FourTaps {
        if constexpr(!Interior) {
            if(!row)return {constant,constant,constant,constant};
        }
        return {load<InputSingle>(row,offset),load<InputSingle>(row,offset+4),
                load<InputSingle>(row,offset+8),load<InputSingle>(row,offset+12)};
    };
    if constexpr(Interior) {
        if(radius==4) {
            const auto w0=_mm256_set1_pd(weights[0]),w1=_mm256_set1_pd(weights[1]),
                       w2=_mm256_set1_pd(weights[2]),w3=_mm256_set1_pd(weights[3]);
            constexpr std::size_t elem_size=InputSingle ? sizeof(float) : sizeof(double);
            const auto* c_bytes=static_cast<const char*>(center);
            const bool unit_horiz=left[0]==c_bytes-4*std::ptrdiff_t(elem_size) &&
                                  left[1]==c_bytes-3*std::ptrdiff_t(elem_size) &&
                                  left[2]==c_bytes-2*std::ptrdiff_t(elem_size) &&
                                  left[3]==c_bytes-1*std::ptrdiff_t(elem_size) &&
                                  right[3]==c_bytes+1*std::ptrdiff_t(elem_size) &&
                                  right[2]==c_bytes+2*std::ptrdiff_t(elem_size) &&
                                  right[1]==c_bytes+3*std::ptrdiff_t(elem_size) &&
                                  right[0]==c_bytes+4*std::ptrdiff_t(elem_size);
            if(unit_horiz && count>=4) {
                __m256d c_prev=load<InputSingle>(left[0],0);
                __m256d c_cur=load<InputSingle>(center,0);
                for(;x+16<=count;x+=16) {
                    const auto c2=load<InputSingle>(center,x+4);
                    const auto c3=load<InputSingle>(center,x+8);
                    const auto c4=load<InputSingle>(center,x+12);
                    const auto c5=load<InputSingle>(right[0],x+12);
                    auto a=_mm256_mul_pd(c_cur,middle);
                    auto b=_mm256_mul_pd(c2,middle);
                    auto c=_mm256_mul_pd(c3,middle);
                    auto d=_mm256_mul_pd(c4,middle);
                    a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(c_prev,c2),w0));
                    b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(c_cur,c3),w0));
                    c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(c2,c4),w0));
                    d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(c3,c5),w0));
                    a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(shift1_pd(c_prev,c_cur),shift3_pd(c_cur,c2)),w1));
                    b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(shift1_pd(c_cur,c2),shift3_pd(c2,c3)),w1));
                    c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(shift1_pd(c2,c3),shift3_pd(c3,c4)),w1));
                    d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(shift1_pd(c3,c4),shift3_pd(c4,c5)),w1));
                    a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(shift2_pd(c_prev,c_cur),shift2_pd(c_cur,c2)),w2));
                    b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(shift2_pd(c_cur,c2),shift2_pd(c2,c3)),w2));
                    c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(shift2_pd(c2,c3),shift2_pd(c3,c4)),w2));
                    d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(shift2_pd(c3,c4),shift2_pd(c4,c5)),w2));
                    a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(shift3_pd(c_prev,c_cur),shift1_pd(c_cur,c2)),w3));
                    b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(shift3_pd(c_cur,c2),shift1_pd(c2,c3)),w3));
                    c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(shift3_pd(c2,c3),shift1_pd(c3,c4)),w3));
                    d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(shift3_pd(c3,c4),shift1_pd(c4,c5)),w3));
                    store<OutputSingle>(output,x,a);store<OutputSingle>(output,x+4,b);
                    store<OutputSingle>(output,x+8,c);store<OutputSingle>(output,x+12,d);
                    c_prev=c4;c_cur=c5;
                }
                for(;x+4<=count;x+=4) {
                    const auto c_next=load<InputSingle>(right[0],x);
                    auto sum=_mm256_mul_pd(c_cur,middle);
                    sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(c_prev,c_next),w0));
                    sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(shift1_pd(c_prev,c_cur),shift3_pd(c_cur,c_next)),w1));
                    sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(shift2_pd(c_prev,c_cur),shift2_pd(c_cur,c_next)),w2));
                    sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(shift3_pd(c_prev,c_cur),shift1_pd(c_cur,c_next)),w3));
                    store<OutputSingle>(output,x,sum);
                    c_prev=c_cur;c_cur=c_next;
                }
                return x;
            }
            for(;x+16<=count;x+=16) {
                auto a=_mm256_mul_pd(load<InputSingle>(center,x),middle),b=_mm256_mul_pd(load<InputSingle>(center,x+4),middle);
                auto c=_mm256_mul_pd(load<InputSingle>(center,x+8),middle),d=_mm256_mul_pd(load<InputSingle>(center,x+12),middle);
                const auto l0=block(left[0],x),r0=block(right[0],x);
                a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(l0.a,r0.a),w0));b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(l0.b,r0.b),w0));
                c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(l0.c,r0.c),w0));d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(l0.d,r0.d),w0));
                const auto l1=block(left[1],x),r1=block(right[1],x);
                a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(l1.a,r1.a),w1));b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(l1.b,r1.b),w1));
                c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(l1.c,r1.c),w1));d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(l1.d,r1.d),w1));
                const auto l2=block(left[2],x),r2=block(right[2],x);
                a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(l2.a,r2.a),w2));b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(l2.b,r2.b),w2));
                c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(l2.c,r2.c),w2));d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(l2.d,r2.d),w2));
                const auto l3=block(left[3],x),r3=block(right[3],x);
                a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(l3.a,r3.a),w3));b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(l3.b,r3.b),w3));
                c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(l3.c,r3.c),w3));d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(l3.d,r3.d),w3));
                store<OutputSingle>(output,x,a);store<OutputSingle>(output,x+4,b);
                store<OutputSingle>(output,x+8,c);store<OutputSingle>(output,x+12,d);
            }
            for(;x+4<=count;x+=4) {
                auto sum=_mm256_mul_pd(load<InputSingle>(center,x),middle);
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(load<InputSingle>(left[0],x),load<InputSingle>(right[0],x)),w0));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(load<InputSingle>(left[1],x),load<InputSingle>(right[1],x)),w1));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(load<InputSingle>(left[2],x),load<InputSingle>(right[2],x)),w2));
                sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(load<InputSingle>(left[3],x),load<InputSingle>(right[3],x)),w3));
                store<OutputSingle>(output,x,sum);
            }
            return x;
        }
    }
    for(;x+16<=count;x+=16) {
        auto a=_mm256_mul_pd(load<InputSingle>(center,x),middle),b=_mm256_mul_pd(load<InputSingle>(center,x+4),middle);
        auto c=_mm256_mul_pd(load<InputSingle>(center,x+8),middle),d=_mm256_mul_pd(load<InputSingle>(center,x+12),middle);
        for(std::size_t j=0;j<radius;++j) {
            const auto weight=_mm256_set1_pd(weights[j]);
            const auto l=block(left[j],x),r=block(right[j],x);
            a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_add_pd(l.a,r.a),weight));
            b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_add_pd(l.b,r.b),weight));
            c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_add_pd(l.c,r.c),weight));
            d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_add_pd(l.d,r.d),weight));
        }
        store<OutputSingle>(output,x,a);store<OutputSingle>(output,x+4,b);
        store<OutputSingle>(output,x+8,c);store<OutputSingle>(output,x+12,d);
    }
    for(;x+4<=count;x+=4) {
        auto sum=_mm256_mul_pd(load<InputSingle>(center,x),middle);
        for(std::size_t j=0;j<radius;++j) {
            const auto first=tap(left[j],x),second=tap(right[j],x);
            sum=_mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(first,second),_mm256_set1_pd(weights[j])));
        }
        store<OutputSingle>(output,x,sum);
    }
    return x;
}
}
std::size_t gaussian_rows_pair(const void* const* left, const void* const* right,
                               void* first, void* second, std::size_t count,
                               std::size_t radius, const double* weights, bool single) {
    const auto run = [&](auto kind) {
        constexpr bool Single = decltype(kind)::value;
        if (radius == 4) return rows_pair<Single, 4>(left, right, first, second, count, radius, weights);
        return rows_pair<Single, 0>(left, right, first, second, count, radius, weights);
    };
    return single ? run(std::true_type{}) : run(std::false_type{});
}
std::size_t gaussian_rows(const void* const* left,const void* const* right,const void* center,void* output,
    std::size_t count,std::size_t radius,const double* weights,double center_weight,double cval,
    bool input_single,bool output_single,bool interior) {
    const auto run=[&](auto input_kind,auto output_kind) {
        constexpr bool InputSingle=decltype(input_kind)::value,OutputSingle=decltype(output_kind)::value;
        if(interior)return gaussian_rows_impl<InputSingle,OutputSingle,true>(
            left,right,center,output,count,radius,weights,center_weight,cval);
        return gaussian_rows_impl<InputSingle,OutputSingle,false>(
            left,right,center,output,count,radius,weights,center_weight,cval);
    };
    if(input_single)return output_single ? run(std::true_type{},std::true_type{}) : run(std::true_type{},std::false_type{});
    return output_single ? run(std::false_type{},std::true_type{}) : run(std::false_type{},std::false_type{});
}
std::size_t gaussian_rows(const void* const* left,const void* const* right,const void* center,void* output,
    std::size_t count,std::size_t radius,const double* weights,double center_weight,double cval,
    bool input_single,bool output_single) {
    return gaussian_rows(left,right,center,output,count,radius,weights,center_weight,cval,input_single,output_single,false);
}
namespace {
template<bool InputSingle, bool OutputSingle>
std::size_t nearest_edge_left_impl(const void* row, void* output, std::size_t start_x,
                                   std::size_t count, std::size_t radius,
                                   const double* weights, double center_weight) {
    const auto middle = _mm256_set1_pd(center_weight);
    const auto r0 = load<InputSingle>(row, 0);
    const auto c_all0 = _mm256_permute4x64_pd(r0, 0x00);
    const auto c_0001 = _mm256_permute4x64_pd(r0, 0x40);
    const auto c_0012 = _mm256_permute4x64_pd(r0, 0x90);
    if (radius == 4 && start_x == 0 && count >= 4) {
        auto sum = _mm256_mul_pd(r0, middle);
        const auto b0 = load<InputSingle>(row, 4);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(c_all0, b0), _mm256_set1_pd(weights[0])));
        const auto b1 = load<InputSingle>(row, 3);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(c_all0, b1), _mm256_set1_pd(weights[1])));
        const auto b2 = load<InputSingle>(row, 2);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(c_0001, b2), _mm256_set1_pd(weights[2])));
        const auto b3 = load<InputSingle>(row, 1);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(c_0012, b3), _mm256_set1_pd(weights[3])));
        store<OutputSingle>(output, 0, sum);
        return 4;
    }
    std::size_t done = 0;
    for (; done + 4 <= count; done += 4) {
        const std::size_t x0 = start_x + done;
        auto sum = _mm256_mul_pd(load<InputSingle>(row, x0), middle);
        for (std::size_t j = 0; j < radius; ++j) {
            const std::size_t distance = radius - j;
            const auto b = load<InputSingle>(row, x0 + distance);
            __m256d a;
            if (x0 >= distance) a = load<InputSingle>(row, x0 - distance);
            else {
                const std::size_t under = distance - x0;
                a = under >= 3 ? c_all0 : under == 2 ? c_0001 : c_0012;
            }
            sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a, b), _mm256_set1_pd(weights[j])));
        }
        store<OutputSingle>(output, x0, sum);
    }
    return done;
}
template<bool InputSingle, bool OutputSingle>
std::size_t nearest_edge_right_impl(const void* row, void* output, std::size_t length,
                                    std::size_t start_x, std::size_t count, std::size_t radius,
                                    const double* weights, double center_weight) {
    const auto middle = _mm256_set1_pd(center_weight);
    const auto r_end = load<InputSingle>(row, length - 4);
    const auto c_all3 = _mm256_permute4x64_pd(r_end, 0xFF);
    const auto c_2333 = _mm256_permute4x64_pd(r_end, 0xFE);
    const auto c_1233 = _mm256_permute4x64_pd(r_end, 0xF9);
    if (radius == 4 && start_x + 4 == length && count >= 4) {
        auto sum = _mm256_mul_pd(r_end, middle);
        const auto a0 = load<InputSingle>(row, length - 8);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a0, c_all3), _mm256_set1_pd(weights[0])));
        const auto a1 = load<InputSingle>(row, length - 7);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a1, c_all3), _mm256_set1_pd(weights[1])));
        const auto a2 = load<InputSingle>(row, length - 6);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a2, c_2333), _mm256_set1_pd(weights[2])));
        const auto a3 = load<InputSingle>(row, length - 5);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a3, c_1233), _mm256_set1_pd(weights[3])));
        store<OutputSingle>(output, length - 4, sum);
        return 4;
    }
    std::size_t done = 0;
    for (; done + 4 <= count; done += 4) {
        const std::size_t x0 = start_x + done;
        auto sum = _mm256_mul_pd(load<InputSingle>(row, x0), middle);
        for (std::size_t j = 0; j < radius; ++j) {
            const std::size_t distance = radius - j;
            const auto a = load<InputSingle>(row, x0 - distance);
            __m256d b;
            const std::size_t max_pos = x0 + 3 + distance;
            if (max_pos < length) b = load<InputSingle>(row, x0 + distance);
            else {
                const std::size_t over = max_pos - (length - 1);
                b = over >= 3 ? c_all3 : over == 2 ? c_2333 : c_1233;
            }
            sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_add_pd(a, b), _mm256_set1_pd(weights[j])));
        }
        store<OutputSingle>(output, x0, sum);
    }
    return done;
}
} // namespace
std::size_t gaussian_nearest_edge_left(const void* row, void* output, std::size_t start_x,
                                       std::size_t count, std::size_t radius,
                                       const double* weights, double center_weight,
                                       bool input_single, bool output_single) {
    if (input_single) {
        return output_single
            ? nearest_edge_left_impl<true, true>(row, output, start_x, count, radius, weights, center_weight)
            : nearest_edge_left_impl<true, false>(row, output, start_x, count, radius, weights, center_weight);
    }
    return output_single
        ? nearest_edge_left_impl<false, true>(row, output, start_x, count, radius, weights, center_weight)
        : nearest_edge_left_impl<false, false>(row, output, start_x, count, radius, weights, center_weight);
}
std::size_t gaussian_nearest_edge_right(const void* row, void* output, std::size_t length,
                                        std::size_t start_x, std::size_t count, std::size_t radius,
                                        const double* weights, double center_weight,
                                        bool input_single, bool output_single) {
    if (input_single) {
        return output_single
            ? nearest_edge_right_impl<true, true>(row, output, length, start_x, count, radius, weights, center_weight)
            : nearest_edge_right_impl<true, false>(row, output, length, start_x, count, radius, weights, center_weight);
    }
    return output_single
        ? nearest_edge_right_impl<false, true>(row, output, length, start_x, count, radius, weights, center_weight)
        : nearest_edge_right_impl<false, false>(row, output, length, start_x, count, radius, weights, center_weight);
}
namespace {
__m256d clip_double(__m256d value,double lower) {
    const auto low=_mm256_set1_pd(lower),one=_mm256_set1_pd(1);
    value=_mm256_blendv_pd(value,low,_mm256_cmp_pd(value,low,_CMP_LT_OQ));
    return _mm256_blendv_pd(value,one,_mm256_cmp_pd(value,one,_CMP_GT_OQ));
}
}
std::size_t gaussian_difference(const void* first,const void* second,void* output,std::size_t count,bool single) {
    std::size_t i=0;
    if(single)for(;i+8<=count;i+=8)_mm256_storeu_ps(static_cast<float*>(output)+i,_mm256_sub_ps(_mm256_loadu_ps(static_cast<const float*>(first)+i),_mm256_loadu_ps(static_cast<const float*>(second)+i)));
    else for(;i+4<=count;i+=4)_mm256_storeu_pd(static_cast<double*>(output)+i,_mm256_sub_pd(_mm256_loadu_pd(static_cast<const double*>(first)+i),_mm256_loadu_pd(static_cast<const double*>(second)+i)));
    return i;
}
std::size_t gaussian_unsharp(const void* image,const void* blur,void* output,std::size_t count,bool input_single,bool output_single,
    double amount,bool wide,bool clip,double lower) {
    std::size_t i=0;const auto scale=_mm256_set1_pd(amount);
    if(input_single && !wide) {
        const auto factor=_mm256_set1_ps(float(amount)),lo=_mm256_set1_ps(float(lower)),hi=_mm256_set1_ps(1);
        for(;i+8<=count;i+=8) {
            const auto original=_mm256_loadu_ps(static_cast<const float*>(image)+i);
            const auto delta=_mm256_sub_ps(original,_mm256_loadu_ps(static_cast<const float*>(blur)+i));
            auto value=_mm256_add_ps(original,_mm256_mul_ps(delta,factor));
            if(clip) {value=_mm256_blendv_ps(value,lo,_mm256_cmp_ps(value,lo,_CMP_LT_OQ));value=_mm256_blendv_ps(value,hi,_mm256_cmp_ps(value,hi,_CMP_GT_OQ));}
            if(output_single)_mm256_storeu_ps(static_cast<float*>(output)+i,value);
            else {_mm256_storeu_pd(static_cast<double*>(output)+i,_mm256_cvtps_pd(_mm256_castps256_ps128(value)));_mm256_storeu_pd(static_cast<double*>(output)+i+4,_mm256_cvtps_pd(_mm256_extractf128_ps(value,1)));}
        }
    } else {
        for(;i+4<=count;i+=4) {
            __m256d original,delta;
            if(input_single) {
                const auto value=_mm_loadu_ps(static_cast<const float*>(image)+i);
                delta=_mm256_cvtps_pd(_mm_sub_ps(value,_mm_loadu_ps(static_cast<const float*>(blur)+i)));original=_mm256_cvtps_pd(value);
            } else {original=_mm256_loadu_pd(static_cast<const double*>(image)+i);delta=_mm256_sub_pd(original,_mm256_loadu_pd(static_cast<const double*>(blur)+i));}
            auto value=_mm256_add_pd(original,_mm256_mul_pd(delta,scale));if(clip)value=clip_double(value,lower);
            store(output,i,output_single,value);
        }
    }
    return i;
}

}
