#include "simd.hpp"
#include <array>
#include <immintrin.h>
#include <type_traits>
#include <cstring>
namespace slimcv::simd {
namespace {
constexpr auto byte_masks = [] {
    std::array<std::uint32_t, 16> masks{};
    for (std::uint32_t bits = 0; bits < masks.size(); ++bits) {
        masks[bits] = (bits & 1) | ((bits & 2) << 7) |
                      ((bits & 4) << 14) | ((bits & 8) << 21);
    }
    return masks;
}();

template<class T> __m256i splat(T value) {
    if constexpr(sizeof(T)==1)return _mm256_set1_epi8(char(value));
    else if constexpr(sizeof(T)==2)return _mm256_set1_epi16(short(value));
    else if constexpr(sizeof(T)==4)return _mm256_set1_epi32(int(value));
    else return _mm256_set1_epi64x(static_cast<long long>(value));
}

template<class T> __m256i greater_than(__m256i a,__m256i b) {
    if constexpr(sizeof(T)==1)return _mm256_cmpgt_epi8(a,b);
    else if constexpr(sizeof(T)==2)return _mm256_cmpgt_epi16(a,b);
    else if constexpr(sizeof(T)==4)return _mm256_cmpgt_epi32(a,b);
    else return _mm256_cmpgt_epi64(a,b);
}

template<class T> std::uint32_t lane_bits(__m256i lanes) {
    if constexpr(sizeof(T)==1)return static_cast<std::uint32_t>(_mm256_movemask_epi8(lanes));
    else if constexpr(sizeof(T)==2) {
        const auto bits=static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_packs_epi16(lanes,_mm256_setzero_si256())));
        return (bits & 0xffu) | ((bits>>8) & 0xff00u);
    } else if constexpr(sizeof(T)==4)return static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(lanes)));
    else return static_cast<std::uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(lanes)));
}

template<class T> void pack_integers(const T* image,T weak,T strong,bool logical,
                                     std::uint64_t& w,std::uint64_t& s) {
    constexpr auto lanes=32/sizeof(T);
    using U=std::make_unsigned_t<T>;
    constexpr U sign=U(U(1)<<(8*sizeof(T)-1));
    const auto bias=std::is_signed_v<T> ? _mm256_setzero_si256() : splat(sign);
    const auto lo=_mm256_xor_si256(splat(weak),bias),hi=_mm256_xor_si256(splat(strong),bias);
    for(std::size_t i=0;i<64;i+=lanes) {
        auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(image+i));
        if(logical)x=_mm256_andnot_si256(_mm256_cmpeq_epi8(x,_mm256_setzero_si256()),_mm256_set1_epi8(1));
        x=_mm256_xor_si256(x,bias);
        w |= std::uint64_t(lane_bits<T>(greater_than<T>(x,lo)))<<i;
        s |= std::uint64_t(lane_bits<T>(greater_than<T>(x,hi)))<<i;
    }
}

template<class T> bool pack_floats(const T* image,T weak,T strong,bool reject_signaling,
                                   std::uint64_t& w,std::uint64_t& s) {
    constexpr auto lanes=32/sizeof(T);
    const auto broadcast=[](T x) {
        if constexpr(sizeof(T)==4)return _mm256_set1_ps(x);
        else return _mm256_set1_pd(x);
    };
    const auto lo=broadcast(weak),hi=broadcast(strong);
    for(std::size_t i=0;i<64;i+=lanes) {
        if constexpr(sizeof(T)==4) {
            const auto x=_mm256_loadu_ps(image+i);
            if(reject_signaling) {
                const auto magnitude=_mm256_and_si256(_mm256_castps_si256(x),_mm256_set1_epi32(0x7fffffff));
                const auto nan=_mm256_cmpgt_epi32(magnitude,_mm256_set1_epi32(0x7f800000));
                const auto signaling=_mm256_cmpgt_epi32(_mm256_set1_epi32(0x7fc00000),magnitude);
                if(!_mm256_testz_si256(nan,signaling))return false;
            }
            w |= std::uint64_t(_mm256_movemask_ps(_mm256_cmp_ps(x,lo,_CMP_GT_OQ)))<<i;
            s |= std::uint64_t(_mm256_movemask_ps(_mm256_cmp_ps(x,hi,_CMP_GT_OQ)))<<i;
        } else {
            const auto x=_mm256_loadu_pd(image+i);
            if(reject_signaling) {
                const auto magnitude=_mm256_and_si256(_mm256_castpd_si256(x),_mm256_set1_epi64x(0x7fffffffffffffffLL));
                const auto nan=_mm256_cmpgt_epi64(magnitude,_mm256_set1_epi64x(0x7ff0000000000000LL));
                const auto signaling=_mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7ff8000000000000LL),magnitude);
                if(!_mm256_testz_si256(nan,signaling))return false;
            }
            w |= std::uint64_t(_mm256_movemask_pd(_mm256_cmp_pd(x,lo,_CMP_GT_OQ)))<<i;
            s |= std::uint64_t(_mm256_movemask_pd(_mm256_cmp_pd(x,hi,_CMP_GT_OQ)))<<i;
        }
    }
    return true;
}

template<class T> std::size_t integers(const void* a,const void* b,void* output,std::size_t count,std::ptrdiff_t ap,std::ptrdiff_t bp,bool minimum,bool logical) {
    const auto* x=static_cast<const T*>(a);const auto* y=static_cast<const T*>(b);constexpr auto lanes=32/sizeof(T);
    const auto scalar=[](T value){return splat(value);};
    using U=std::make_unsigned_t<T>;const auto sign=U(U(1)<<(8*sizeof(T)-1));T sign_value;std::memcpy(&sign_value,&sign,sizeof(T));
    const auto bias=scalar(sign_value),one=_mm256_set1_epi8(1),zero=_mm256_setzero_si256();
    std::size_t i=0;
    for(;i+lanes<=count;i+=lanes){auto av=ap ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i)) : scalar(x[0]);auto bv=bp ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+i)) : scalar(y[0]);
        if(logical){av=_mm256_andnot_si256(_mm256_cmpeq_epi8(av,zero),one);bv=_mm256_andnot_si256(_mm256_cmpeq_epi8(bv,zero),one);}
        auto ca=av,cb=bv;if constexpr(!std::is_signed_v<T>){ca=_mm256_xor_si256(ca,bias);cb=_mm256_xor_si256(cb,bias);}
        const auto greater=greater_than<T>(ca,cb);
        if(minimum)_mm256_storeu_si256(reinterpret_cast<__m256i*>(static_cast<T*>(output)+i),_mm256_blendv_epi8(av,bv,greater));
        else {const auto bits=std::uint32_t(_mm256_movemask_epi8(greater));for(std::size_t k=0;k<lanes;++k)static_cast<std::uint8_t*>(output)[i+k]=(bits>>(k*sizeof(T)))&1;}
    }return i;
}
}
std::uint64_t hysteresis_pack64(const std::uint8_t* input) {
    const auto zero = _mm256_setzero_si256();
    const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
    const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + 32));
    const auto lo_zero = std::uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(lo, zero)));
    const auto hi_zero = std::uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(hi, zero)));
    return ~(std::uint64_t(lo_zero) | (std::uint64_t(hi_zero) << 32));
}

bool hysteresis_compare64(const void* image,const void* weak,const void* strong,PixelType type,
                          bool reject_signaling,std::uint64_t& w,std::uint64_t& s) {
    switch(type) {
#define COMPARE(tag,T) case PixelType::tag: \
        pack_integers(static_cast<const T*>(image),*static_cast<const T*>(weak), \
                      *static_cast<const T*>(strong),type==PixelType::boolean,w,s);return true;
        COMPARE(boolean,std::uint8_t) COMPARE(uint8,std::uint8_t) COMPARE(int8,std::int8_t)
        COMPARE(uint16,std::uint16_t) COMPARE(int16,std::int16_t) COMPARE(uint32,std::uint32_t)
        COMPARE(int32,std::int32_t) COMPARE(uint64,std::uint64_t) COMPARE(int64,std::int64_t)
#undef COMPARE
    case PixelType::float32:
        return pack_floats(static_cast<const float*>(image),*static_cast<const float*>(weak),
                           *static_cast<const float*>(strong),reject_signaling,w,s);
    case PixelType::float64:
        return pack_floats(static_cast<const double*>(image),*static_cast<const double*>(weak),
                           *static_cast<const double*>(strong),reject_signaling,w,s);
    }
    return false;
}

std::size_t hysteresis_map(const void* a,const void* b,void* output,std::size_t count,PixelType type,
    std::ptrdiff_t ap,std::ptrdiff_t bp,bool minimum) {
    std::size_t i=0;
    if(type==PixelType::float32) {
        const auto* x=static_cast<const float*>(a);const auto* y=static_cast<const float*>(b);
        for(;i+8<=count;i+=8){const auto av=ap ? _mm256_loadu_ps(x+i) : _mm256_set1_ps(x[0]),bv=bp ? _mm256_loadu_ps(y+i) : _mm256_set1_ps(y[0]);
            if(minimum)_mm256_storeu_ps(static_cast<float*>(output)+i,_mm256_blendv_ps(_mm256_min_ps(av,bv),av,_mm256_cmp_ps(av,av,_CMP_UNORD_Q)));
            else {const auto bits=_mm256_movemask_ps(_mm256_cmp_ps(av,bv,_CMP_GT_OQ));for(int k=0;k<8;++k)static_cast<std::uint8_t*>(output)[i+k]=(bits>>k)&1;}
        }
    } else if(type==PixelType::float64) {
        if (count < 4) return 0;
        const auto* x=static_cast<const double*>(a);const auto* y=static_cast<const double*>(b);
        const auto broadcast = bp ? _mm256_setzero_pd() : _mm256_set1_pd(y[0]);
        for(;i+4<=count;i+=4){const auto av=ap ? _mm256_loadu_pd(x+i) : _mm256_set1_pd(x[0]),bv=bp ? _mm256_loadu_pd(y+i) : broadcast;
            if(minimum)_mm256_storeu_pd(static_cast<double*>(output)+i,_mm256_blendv_pd(_mm256_min_pd(av,bv),av,_mm256_cmp_pd(av,av,_CMP_UNORD_Q)));
            else {
                const auto bits = _mm256_movemask_pd(_mm256_cmp_pd(av,bv,_CMP_GT_OQ));
                std::memcpy(static_cast<std::uint8_t*>(output) + i, &byte_masks[bits], 4);
            }
        }
    } else {
        switch(type) {
#define INTEGER(tag,T) case PixelType::tag:return integers<T>(a,b,output,count,ap,bp,minimum,type==PixelType::boolean);
        INTEGER(boolean,std::uint8_t) INTEGER(uint8,std::uint8_t) INTEGER(int8,std::int8_t) INTEGER(uint16,std::uint16_t) INTEGER(int16,std::int16_t)
        INTEGER(uint32,std::uint32_t) INTEGER(int32,std::int32_t) INTEGER(uint64,std::uint64_t) INTEGER(int64,std::int64_t)
#undef INTEGER
        default:break;
        }
    }
    return i;
}
}
