#include "rank_simd.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstring>
namespace slimcv::simd {
namespace {
__m256i prefix4(__m256i value) {
    const auto zero=_mm256_setzero_si256();
    const auto previous=_mm256_blend_epi32(_mm256_permute4x64_epi64(value,_MM_SHUFFLE(2,1,0,0)),zero,0x03);
    const auto pairs=_mm256_add_epi64(value,previous);
    const auto previous_pairs=_mm256_blend_epi32(_mm256_permute4x64_epi64(pairs,_MM_SHUFFLE(1,0,0,0)),zero,0x0f);
    return _mm256_add_epi64(pairs,previous_pairs);
}
__m256i gather4(const std::int64_t* counts,const std::uint32_t* indices) {
    return _mm256_i32gather_epi64(reinterpret_cast<const long long*>(counts),_mm_loadu_si128(reinterpret_cast<const __m128i*>(indices)),8);
}
std::int64_t sum_lanes(__m256i values) {
    const auto pairs = _mm_add_epi64(_mm256_castsi256_si128(values),
                                    _mm256_extracti128_si256(values, 1));
    return _mm_cvtsi128_si64(_mm_add_epi64(pairs, _mm_srli_si128(pairs, 8)));
}
}
void rank_decision_prefix4(const std::int64_t* counts,const std::uint32_t* indices,std::int64_t q,std::int64_t moment,std::int64_t* qout,std::int64_t* mout) {
    const auto values=gather4(counts,indices);
    const auto bins=_mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(indices)));
    const auto low=_mm256_mul_epu32(values,bins);
    const auto high=_mm256_slli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(values,32),bins),32);
    const auto weighted=_mm256_add_epi64(low,high);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(qout),_mm256_add_epi64(prefix4(values),_mm256_set1_epi64x(q)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mout),_mm256_add_epi64(prefix4(weighted),_mm256_set1_epi64x(moment)));
}
void rank_majority4(const std::int64_t* counts,const std::uint32_t* indices,std::int64_t& votes,std::int64_t& candidate) {
    const auto values=gather4(counts,indices);
    auto maximum=values;
    auto other=_mm256_permute4x64_epi64(maximum,_MM_SHUFFLE(1,0,3,2));
    maximum=_mm256_blendv_epi8(maximum,other,_mm256_cmpgt_epi64(other,maximum));
    other=_mm256_permute4x64_epi64(maximum,_MM_SHUFFLE(2,3,0,1));
    maximum=_mm256_blendv_epi8(maximum,other,_mm256_cmpgt_epi64(other,maximum));
    const auto best=std::int64_t(_mm_cvtsi128_si64(_mm256_castsi256_si128(maximum)));
    if(best>votes) {
        const unsigned mask=unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(values,maximum))));
        unsigned lane=0;while(!(mask&(1u<<lane)))++lane;
        votes=best;candidate=indices[lane]; // indices arrive strictly ascending
    }
}
std::size_t rank_histogram_normalized(const std::int64_t* counts,void* output,std::size_t count,double scale,bool narrow) {
    std::size_t i=0;const auto factor=_mm256_set1_pd(scale);
    const auto order=_mm256_setr_epi32(0,2,4,6,0,0,0,0);
    for(;i+4<=count;i+=4) {
        const auto words=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(counts+i));
        const auto integers=_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(words,order));
        const auto values=_mm256_mul_pd(_mm256_cvtepi32_pd(integers),factor);
        if(narrow)_mm_storeu_ps(reinterpret_cast<float*>(output)+i,_mm256_cvtpd_ps(values));
        else _mm256_storeu_pd(reinterpret_cast<double*>(output)+i,values);
    }
    return i;
}
std::size_t rank_histogram_normalized_i32(const std::int32_t* counts,void* output,std::size_t count,double scale,bool narrow) {
    const auto factor=_mm256_set1_pd(scale);
    std::size_t i=0;
    for(;i+4<=count;i+=4) {
        const auto integers=_mm_loadu_si128(reinterpret_cast<const __m128i*>(counts+i));
        const auto values=_mm256_mul_pd(_mm256_cvtepi32_pd(integers),factor);
        if(narrow)_mm_storeu_ps(static_cast<float*>(output)+i,_mm256_cvtpd_ps(values));
        else _mm256_storeu_pd(static_cast<double*>(output)+i,values);
    }
    return i;
}
std::size_t rank_equalize_3x3_u8(const std::uint8_t* window,const std::uint8_t* centers,std::ptrdiff_t stride,
                               std::uint8_t* output,std::size_t count,const std::uint8_t* lut) {
    const auto table=_mm256_broadcastsi128_si256(
        _mm_setr_epi8(lut[0],lut[1],lut[2],lut[3],lut[4],lut[5],lut[6],lut[7],lut[8],lut[9],0,0,0,0,0,0));
    std::size_t i=0;
    for(;i+32<=count;i+=32) {
        const auto center=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(centers+i));
        auto prefix=_mm256_setzero_si256();
        for(int y=0;y<3;++y)for(int x=0;x<3;++x) {
            const auto sample=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(window+y*stride+i+x));
            const auto le=_mm256_cmpeq_epi8(_mm256_max_epu8(sample,center),center);
            prefix=_mm256_sub_epi8(prefix,le);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output+i),_mm256_shuffle_epi8(table,prefix));
    }
    return i;
}

namespace {
__m256i median9(__m256i (&values)[9]) {
    const auto exchange=[&](int a,int b) {
        const auto low=_mm256_min_epu8(values[a],values[b]);
        values[b]=_mm256_max_epu8(values[a],values[b]);
        values[a]=low;
    };
    exchange(0,7); exchange(1,2); exchange(3,5); exchange(4,8);
    exchange(0,2); exchange(1,5); exchange(3,8); exchange(4,7);
    exchange(0,3); exchange(1,4); exchange(2,8); exchange(5,7);
    exchange(3,4); exchange(5,6);
    exchange(2,5); exchange(4,6);
    exchange(2,3); exchange(4,5);
    exchange(3,4);
    return values[4];
}

template<bool Minimum>
__m256i extrema9(const __m256i (&values)[9]) {
    const auto reduce=[](__m256i a,__m256i b) {
        if constexpr(Minimum)return _mm256_min_epu8(a,b);
        else return _mm256_max_epu8(a,b);
    };
    const auto first=reduce(reduce(values[0],values[1]),reduce(values[2],values[3]));
    const auto second=reduce(reduce(values[4],values[5]),reduce(values[6],values[7]));
    return reduce(reduce(first,second),values[8]);
}

void store_rank_doubles(unsigned char* output,__m256i integers) {
    _mm256_storeu_pd(reinterpret_cast<double*>(output),
                     _mm256_cvtepi32_pd(_mm256_castsi256_si128(integers)));
    _mm256_storeu_pd(reinterpret_cast<double*>(output+4*sizeof(double)),
                     _mm256_cvtepi32_pd(_mm256_extracti128_si256(integers,1)));
}

void store_rank_bytes(unsigned char* output,__m256i values,PixelType type) {
    if(type==PixelType::uint8) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output),values);
        return;
    }
    const auto low=_mm256_castsi256_si128(values);
    const auto high=_mm256_extracti128_si256(values,1);
    if(type==PixelType::uint16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output),_mm256_cvtepu8_epi16(low));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output+16*sizeof(std::uint16_t)),
                            _mm256_cvtepu8_epi16(high));
        return;
    }
    const __m256i integers[]{
        _mm256_cvtepu8_epi32(low),_mm256_cvtepu8_epi32(_mm_srli_si128(low,8)),
        _mm256_cvtepu8_epi32(high),_mm256_cvtepu8_epi32(_mm_srli_si128(high,8))
    };
    for(std::size_t group=0;group<4;++group) {
        if(type==PixelType::float32)
            _mm256_storeu_ps(reinterpret_cast<float*>(output+group*8*sizeof(float)),
                             _mm256_cvtepi32_ps(integers[group]));
        else
            store_rank_doubles(output+group*8*sizeof(double),integers[group]);
    }
}

template<RankOperation Op>
std::size_t rank_3x3_blocks(const std::uint8_t* window,std::ptrdiff_t stride,
                            unsigned char* output,std::size_t count,PixelType type,std::size_t itemsize) {
    const auto load=[](const std::uint8_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto blocks=count-count%32;
    for(std::size_t x=0;x<blocks;x+=32) {
        const auto* top=window+x;
        const auto* middle=top+stride;
        const auto* bottom=middle+stride;
        __m256i values[9]{
            load(top),load(top+1),load(top+2),
            load(middle),load(middle+1),load(middle+2),
            load(bottom),load(bottom+1),load(bottom+2)
        };
        __m256i result;
        if constexpr(Op==RankOperation::median)result=median9(values);
        else if constexpr(Op==RankOperation::minimum)result=extrema9<true>(values);
        else if constexpr(Op==RankOperation::maximum)result=extrema9<false>(values);
        else result=_mm256_sub_epi8(extrema9<false>(values),extrema9<true>(values));
        store_rank_bytes(output+x*itemsize,result,type);
    }
    return blocks;
}
}

std::size_t rank_3x3_u8(const std::uint8_t* window,std::ptrdiff_t stride,
                       unsigned char* output,std::size_t count,
                       RankOperation operation,PixelType type,std::size_t itemsize) {
    using R=RankOperation;
    switch(operation) {
        case R::median:return rank_3x3_blocks<R::median>(window,stride,output,count,type,itemsize);
        case R::minimum:return rank_3x3_blocks<R::minimum>(window,stride,output,count,type,itemsize);
        case R::maximum:return rank_3x3_blocks<R::maximum>(window,stride,output,count,type,itemsize);
        case R::gradient:return rank_3x3_blocks<R::gradient>(window,stride,output,count,type,itemsize);
        default:return 0;
    }
}

std::int64_t rank_count_prefix(const std::int64_t* data,std::size_t count) {
    std::int64_t result = 0;
    std::size_t i = 0;
    if (count >= 4) {
        auto sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
        for (i = 4; i + 4 <= count; i += 4)
            sums = _mm256_add_epi64(sums, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i)));
        result = sum_lanes(sums);
    }
    for (; i < count; ++i) result += data[i];
    return result;
}
void rank_weighted_prefix(const std::int64_t* data,std::size_t count,std::size_t first,std::int64_t& population,std::int64_t& weighted) {
    std::size_t i = 0;
    if (count >= 4) {
        auto sums = _mm256_setzero_si256();
        auto products = _mm256_setzero_si256();
        // Duplicate each bin in both halves. The low 32 bits of the high-half
        // product belong in the high half of the reconstructed 64-bit lane.
        auto bins = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(first)),
                                    _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
        const auto step = _mm256_set1_epi32(4);
        for (; i + 4 <= count; i += 4) {
            const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            const auto low = _mm256_mul_epu32(values, bins);
            const auto high = _mm256_blend_epi32(_mm256_setzero_si256(),
                                                 _mm256_mullo_epi32(values, bins), 0xaa);
            sums = _mm256_add_epi64(sums, values);
            products = _mm256_add_epi64(products, _mm256_add_epi64(low, high));
            bins = _mm256_add_epi32(bins, step);
        }
        population += sum_lanes(sums);
        weighted += sum_lanes(products);
    }
    for (; i < count; ++i) {
        population += data[i];
        weighted += data[i] * std::int64_t(first + i);
    }
}
std::uint64_t rank_sum(const void* input,std::size_t count,bool wide) {
    std::uint64_t result=0;std::size_t i=0;
    if(!wide) {
        const auto* data=static_cast<const std::uint8_t*>(input);auto sums=_mm256_setzero_si256();
        for(;i+32<=count;i+=32)sums=_mm256_add_epi64(sums,_mm256_sad_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+i)),_mm256_setzero_si256()));
        alignas(32) std::uint64_t lanes[4];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),sums);for(auto value:lanes)result+=value;
        for(;i<count;++i)result+=data[i];
    } else {
        const auto* data=static_cast<const std::uint16_t*>(input);
        for(;i+16<=count;i+=16) {
            const auto v=_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+i)),_mm256_set1_epi16(short(-32768)));
            const auto pairs=_mm256_madd_epi16(v,_mm256_set1_epi16(1));
            alignas(32) std::int32_t lanes[8];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),pairs);
            std::int64_t sum=16*32768;for(auto value:lanes)sum+=value;result+=std::uint64_t(sum);
        }
        for(;i<count;++i){std::uint16_t value;std::memcpy(&value,reinterpret_cast<const unsigned char*>(data)+i*2,2);result+=value;}
    }
    return result;
}
bool rank_uniform(const void* data,bool wide,std::uint32_t& value) {
    if(wide){std::uint16_t first;std::memcpy(&first,data,2);value=first;}else value=*static_cast<const std::uint8_t*>(data);
    const auto repeated=wide ? _mm256_set1_epi16(short(value)):_mm256_set1_epi8(char(value));
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(static_cast<const __m256i*>(data)),repeated))==-1;
}
std::uint16_t rank_max_u16(const std::uint16_t* data,std::size_t count) {
    auto maximum=_mm256_setzero_si256();std::size_t i=0;
    for(;i+16<=count;i+=16)maximum=_mm256_max_epu16(maximum,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+i)));
    alignas(32) std::uint16_t lanes[16];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),maximum);
    std::uint16_t result=0;for(auto value:lanes)result=std::max(result,value);for(;i<count;++i){std::uint16_t value;std::memcpy(&value,reinterpret_cast<const unsigned char*>(data)+i*2,2);result=std::max(result,value);}return result;
}
std::size_t rank_positive(const void* source,std::uint8_t* output,std::size_t count,PixelType type) {
    std::size_t i=0;
    if(type==PixelType::uint8 || type==PixelType::boolean) {
        const auto* data=static_cast<const std::uint8_t*>(source);for(;i+32<=count;i+=32)_mm256_storeu_si256(reinterpret_cast<__m256i*>(output+i),_mm256_xor_si256(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+i)),_mm256_setzero_si256()),_mm256_set1_epi8(-1)));
    }
    return i;
}
}
