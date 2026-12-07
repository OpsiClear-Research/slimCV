#include "simd.hpp"
#include "simd_li_avx2.hpp"
#include "li_detail.hpp"
#include "simd_pack_tables_avx2.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace slimcv::simd {
namespace {
template<class T> struct Vector;
#define LI_VECTOR(TYPE,REG,SFX,LANES) \
template<>struct Vector<TYPE>{ \
    using R=REG;static constexpr std::size_t lanes=LANES; \
    static R set(TYPE x){return _mm256_set1_##SFX(x);} \
    static R load(const TYPE* x){return _mm256_loadu_##SFX(x);} \
    static void store(TYPE* x,R v){_mm256_storeu_##SFX(x,v);} \
    static R add(R a,R b){return _mm256_add_##SFX(a,b);} \
    static R sub(R a,R b){return _mm256_sub_##SFX(a,b);} \
    static R minimum(R a,R b){return _mm256_min_##SFX(a,b);} \
    static R maximum(R a,R b){return _mm256_max_##SFX(a,b);} \
    static R abs(R x){return _mm256_andnot_##SFX(set(TYPE(-0.)),x);} \
    static R le(R a,R b){return _mm256_cmp_##SFX(a,b,_CMP_LE_OQ);} \
    static R gt(R a,R b){return _mm256_cmp_##SFX(a,b,_CMP_GT_OQ);} \
    static R eq(R a,R b){return _mm256_cmp_##SFX(a,b,_CMP_EQ_OQ);} \
    static R valid(R x){return _mm256_cmp_##SFX(x,x,_CMP_ORD_Q);} \
    static R choose(R no,R yes,R mask){return _mm256_blendv_##SFX(no,yes,mask);} \
    static unsigned bits(R x){return unsigned(_mm256_movemask_##SFX(x));} \
};
LI_VECTOR(float,__m256,ps,8)
LI_VECTOR(double,__m256d,pd,4)
#undef LI_VECTOR

template<class T> bool constant_input(const T* input,std::size_t n) {
    using V=Vector<T>;const auto first=V::set(input[0]);std::size_t i=0;
    constexpr auto all=unsigned((std::size_t{1}<<V::lanes)-1);
    for(;i+V::lanes<=n;i+=V::lanes)if(V::bits(V::eq(V::load(input+i),first))!=all)return false;
    for(;i<n;++i)if(input[i]!=input[0])return false;
    return true;
}

template<class T> std::size_t scan(const T* input,std::size_t n,T first,detail::LiScan& out) {
    using V=Vector<T>;const auto& order=pack_table<V::lanes>();
    const auto inf=V::set(std::numeric_limits<T>::infinity()),negative_inf=V::set(-std::numeric_limits<T>::infinity());
    const auto limit=V::set(std::numeric_limits<T>::max()),initial=V::set(first);
    auto low=inf,high=negative_inf;std::size_t i=0;
    for(;i+V::lanes<=n;i+=V::lanes) {
        const auto value=V::load(input+i),finite=V::le(V::abs(value),limit);
        const auto valid=V::bits(V::valid(value)),mask=V::bits(finite);
        out.valid+=order.counts[valid];out.finite+=order.counts[mask];
        if(valid&~V::bits(V::eq(value,initial)))out.constant=false;
        low=V::minimum(low,V::choose(inf,value,finite));high=V::maximum(high,V::choose(negative_inf,value,finite));
    }
    T lo[V::lanes],hi[V::lanes];V::store(lo,low);V::store(hi,high);
    for(std::size_t j=0;j<V::lanes;++j){out.low=std::min(out.low,double(lo[j]));out.high=std::max(out.high,double(hi[j]));}
    return i;
}
template<class T> std::size_t shift(const T* input,T* output,std::size_t n,T low) {
    using V=Vector<T>;const auto offset=V::set(low);std::size_t i=0;
    for(;i+V::lanes<=n;i+=V::lanes)V::store(output+i,V::sub(V::load(input+i),offset));
    return i;
}
template<class T> double ordered_sum_block(const T* input,std::size_t n) {
    if(n<8){T total=-T(0);for(std::size_t i=0;i<n;++i)total=T(total+input[i]);return double(total);}
    using V=Vector<T>;auto first=V::load(input);typename V::R second{};
    if constexpr(std::is_same_v<T,double>)second=V::load(input+4);
    std::size_t i=8;
    for(;i+8<=n;i+=8) {
        first=V::add(first,V::load(input+i));
        if constexpr(std::is_same_v<T,double>)second=V::add(second,V::load(input+i+4));
    }
    T r[8];V::store(r,first);if constexpr(std::is_same_v<T,double>)V::store(r+4,second);
    T total=T(T(T(r[0]+r[1])+T(r[2]+r[3]))+T(T(r[4]+r[5])+T(r[6]+r[7])));
    for(;i<n;++i)total=T(total+input[i]);
    return double(total);
}
template<class T> std::size_t count(const T* input,std::size_t n,T pivot,std::size_t& out) {
    using V=Vector<T>;const auto& order=pack_table<V::lanes>();const auto threshold=V::set(pivot);std::size_t i=0;
    for(;i+V::lanes<=n;i+=V::lanes)out+=order.counts[V::bits(V::le(V::load(input+i),threshold))];
    return i;
}
template<class T> std::size_t partition(const T* input,std::size_t n,T pivot,T* low,T* high,std::size_t low_cap,std::size_t high_cap,std::size_t& left,std::size_t& right) {
    using V=Vector<T>;const auto& order=pack_table<V::lanes>();
    constexpr auto all=unsigned((std::size_t{1}<<V::lanes)-1);const auto threshold=V::set(pivot);std::size_t i=0;
    if(low_cap>=left+n && high_cap>=right+n) {
        for(;i+V::lanes<=n;i+=V::lanes) {
            const auto value=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(input+i));
            const auto mask=V::bits(V::le(V::load(input+i),threshold)),other=all^mask;
            const auto packed_low=_mm256_permutevar8x32_epi32(value,_mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[mask].data())));
            const auto packed_high=_mm256_permutevar8x32_epi32(value,_mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[other].data())));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(low+left),packed_low);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(high+right),packed_high);
            left+=order.counts[mask];right+=order.counts[other];
        }
        return i;
    }
    auto store=[](T* output,__m256i packed,std::size_t available,std::size_t selected) {
        if(available>=V::lanes)_mm256_storeu_si256(reinterpret_cast<__m256i*>(output),packed);
        else {alignas(32) T lanes[V::lanes];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),packed);std::memcpy(output,lanes,selected*sizeof(T));}
    };
    for(;i+V::lanes<=n;i+=V::lanes) {
        const auto value=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(input+i));
        const auto mask=V::bits(V::le(V::load(input+i),threshold)),other=all^mask;
        const auto packed_low=_mm256_permutevar8x32_epi32(value,_mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[mask].data())));
        const auto packed_high=_mm256_permutevar8x32_epi32(value,_mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[other].data())));
        store(low+left,packed_low,low_cap-left,order.counts[mask]);store(high+right,packed_high,high_cap-right,order.counts[other]);
        left+=order.counts[mask];right+=order.counts[other];
    }
    return i;
}
}
bool li_uniform(const void* input,std::size_t n,bool single) {
    return single ? constant_input(static_cast<const float*>(input),n) : constant_input(static_cast<const double*>(input),n);
}
std::size_t li_scan(const void* input,std::size_t n,bool single,double first,detail::LiScan& out) {
    return single ? scan(static_cast<const float*>(input),n,float(first),out) : scan(static_cast<const double*>(input),n,first,out);
}
std::size_t li_shift(const void* input,void* output,std::size_t n,bool single,double low) {
    return single ? shift(static_cast<const float*>(input),static_cast<float*>(output),n,float(low)) : shift(static_cast<const double*>(input),static_cast<double*>(output),n,low);
}
double li_sum(const void* input,std::size_t n,bool single) {
    return single ? ordered_sum_block(static_cast<const float*>(input),n) : ordered_sum_block(static_cast<const double*>(input),n);
}
std::size_t li_count(const void* input,std::size_t n,bool single,double pivot,std::size_t& out) {return single ? count(static_cast<const float*>(input),n,float(pivot),out) : count(static_cast<const double*>(input),n,pivot,out);}
std::size_t li_partition(const void* input,std::size_t n,bool single,double pivot,void* low,void* high,std::size_t low_cap,std::size_t high_cap,std::size_t& left,std::size_t& right) {
    return single ? partition(static_cast<const float*>(input),n,float(pivot),static_cast<float*>(low),static_cast<float*>(high),low_cap,high_cap,left,right) : partition(static_cast<const double*>(input),n,pivot,static_cast<double*>(low),static_cast<double*>(high),low_cap,high_cap,left,right);
}
namespace {
__m256 reverse_vec(__m256 v) {
    const auto idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    return _mm256_permutevar8x32_ps(v, idx);
}
__m256d reverse_vec(__m256d v) {
    return _mm256_permute4x64_pd(v, 0x1B);
}
__m256 merge_vec(__m256 v) {
    auto p = _mm256_permute2f128_ps(v, v, 0x01);
    auto lo = _mm256_min_ps(v, p), hi = _mm256_max_ps(v, p);
    v = _mm256_blend_ps(lo, hi, 0xF0);
    p = _mm256_shuffle_ps(v, v, 0x4E);
    lo = _mm256_min_ps(v, p); hi = _mm256_max_ps(v, p);
    v = _mm256_blend_ps(lo, hi, 0xCC);
    p = _mm256_shuffle_ps(v, v, 0xB1);
    lo = _mm256_min_ps(v, p); hi = _mm256_max_ps(v, p);
    return _mm256_blend_ps(lo, hi, 0xAA);
}
__m256d merge_vec(__m256d v) {
    auto p = _mm256_permute4x64_pd(v, 0x4E);
    auto lo = _mm256_min_pd(v, p), hi = _mm256_max_pd(v, p);
    v = _mm256_blend_pd(lo, hi, 0xC);
    p = _mm256_permute_pd(v, 0x5);
    lo = _mm256_min_pd(v, p); hi = _mm256_max_pd(v, p);
    return _mm256_blend_pd(lo, hi, 0xA);
}
__m256 sort_vec(__m256 v) {
    auto p = _mm256_shuffle_ps(v, v, 0xB1);
    auto lo = _mm256_min_ps(v, p), hi = _mm256_max_ps(v, p);
    v = _mm256_blend_ps(lo, hi, 0x66);
    p = _mm256_shuffle_ps(v, v, 0x4E);
    lo = _mm256_min_ps(v, p); hi = _mm256_max_ps(v, p);
    v = _mm256_blend_ps(lo, hi, 0x3C);
    p = _mm256_shuffle_ps(v, v, 0xB1);
    lo = _mm256_min_ps(v, p); hi = _mm256_max_ps(v, p);
    v = _mm256_blend_ps(lo, hi, 0x5A);
    return merge_vec(v);
}
__m256d sort_vec(__m256d v) {
    auto p = _mm256_permute_pd(v, 0x5);
    auto lo = _mm256_min_pd(v, p), hi = _mm256_max_pd(v, p);
    v = _mm256_blend_pd(lo, hi, 0x6);
    return merge_vec(v);
}
template<class T> void bitonic_sort_avx2(T* data, std::size_t n) {
    using V = Vector<T>;
    std::size_t padded = V::lanes;
    while (padded < n) padded <<= 1;
    const T pad_inf = std::numeric_limits<T>::infinity();
    for (std::size_t k = n; k < padded; ++k) data[k] = pad_inf;
    const std::size_t nv = padded / V::lanes;
    for (std::size_t idx = 0; idx < nv; ++idx)
        V::store(data + idx * V::lanes, sort_vec(V::load(data + idx * V::lanes)));
    for (std::size_t block_vecs = 1; block_vecs < nv; block_vecs <<= 1) {
        const std::size_t group_vecs = block_vecs * 2;
        for (std::size_t g = 0; g < nv; g += group_vecs) {
            for (std::size_t v = 0; v < block_vecs; ++v) {
                const std::size_t lo_idx = (g + v) * V::lanes;
                const std::size_t hi_idx = (g + group_vecs - 1 - v) * V::lanes;
                const auto a = V::load(data + lo_idx);
                const auto b = reverse_vec(V::load(data + hi_idx));
                V::store(data + lo_idx, V::minimum(a, b));
                V::store(data + hi_idx, reverse_vec(V::maximum(a, b)));
            }
        }
        for (std::size_t stride_vecs = block_vecs >> 1; stride_vecs > 0; stride_vecs >>= 1) {
            const std::size_t sub_group = stride_vecs * 2;
            for (std::size_t g = 0; g < nv; g += sub_group) {
                for (std::size_t v = 0; v < stride_vecs; ++v) {
                    const std::size_t lo_idx = (g + v) * V::lanes;
                    const std::size_t hi_idx = (g + v + stride_vecs) * V::lanes;
                    const auto x = V::load(data + lo_idx);
                    const auto y = V::load(data + hi_idx);
                    V::store(data + lo_idx, V::minimum(x, y));
                    V::store(data + hi_idx, V::maximum(x, y));
                }
            }
        }
        for (std::size_t idx = 0; idx < nv; ++idx)
            V::store(data + idx * V::lanes, merge_vec(V::load(data + idx * V::lanes)));
    }
}
template<class T> T pairwise_local(const T* values, std::size_t n) {
    if (n <= 128) return T(ordered_sum_block<T>(values, n));
    auto half = n / 2;
    half -= half % 8;
    return T(pairwise_local(values, half) + pairwise_local(values + half, n - half));
}
} // namespace
double li_pairwise_sum(const void* input, std::size_t n, bool single) {
    return single ? double(pairwise_local(static_cast<const float*>(input), n))
                  : pairwise_local(static_cast<const double*>(input), n);
}

namespace {
template<class T> T mean_local(const T* values, std::size_t n, std::size_t block) {
    if (!n) return std::numeric_limits<T>::quiet_NaN();
    T total = 0;
    if (block && n > block) {
        const auto chunks = n / block + (n % block != 0);
        T partial[1024];
        for (std::size_t i = 0; i < chunks; ++i)
            partial[i] = pairwise_local(values + i * block, std::min(block, n - i * block));
        for (std::size_t i = 0; i < chunks; ++i)
            total = T(total + partial[i]);
    } else {
        total = pairwise_local(values, n);
    }
    return T(double(total) / double(n));
}
template<class T> T* partition_local(const T* input, std::size_t n, T pivot, T* scratch) {
    using V = Vector<T>;
    const auto& order = pack_table<V::lanes>();
    constexpr auto all = unsigned((std::size_t{1} << V::lanes) - 1);
    const auto threshold = V::set(pivot);
    auto* back = scratch;
    // One spare vector keeps the two full-width stores disjoint, even on the
    // final input vector. Only the selected lanes advance either pointer.
    auto* const fore_end = scratch + n + V::lanes;
    auto* fore = fore_end;
    std::size_t i = 0;
    for (; i + V::lanes <= n; i += V::lanes) {
        const auto value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
        const auto mask = V::bits(V::le(V::load(input + i), threshold));
        const auto other = all ^ mask;
        const auto packed_back = _mm256_permutevar8x32_epi32(value,
            _mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[mask].data())));
        auto packed_fore = _mm256_permutevar8x32_epi32(value,
            _mm256_load_si256(reinterpret_cast<const __m256i*>(order.indices[other].data())));
        if constexpr (std::is_same_v<T, float>) {
            packed_fore = _mm256_castps_si256(reverse_vec(_mm256_castsi256_ps(packed_fore)));
        } else {
            packed_fore = _mm256_castpd_si256(reverse_vec(_mm256_castsi256_pd(packed_fore)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(back), packed_back);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(fore - V::lanes), packed_fore);
        back += order.counts[mask];
        fore -= order.counts[other];
    }
    for (; i < n; ++i) {
        const auto value = input[i];
        if (value <= pivot) *back++ = value;
        else *--fore = value;
    }
    // Restore the input order before the pairwise reduction.
    std::reverse(fore, fore_end);
    return fore;
}
template<class T> LiDirectResult direct_floating_impl(const T* input, std::size_t n,
                                                      const LiMath* math, detail::LiLogPairFn log_pair_fn) {
    using V = Vector<T>;
    const auto inf = V::set(std::numeric_limits<T>::infinity());
    const auto neg_inf = V::set(-std::numeric_limits<T>::infinity());
    const auto limit = V::set(std::numeric_limits<T>::max());
    const auto first_v = V::set(input[0]);
    constexpr unsigned all_bits = unsigned((std::size_t{1} << V::lanes) - 1);
    auto vmin = inf, vmax = neg_inf;
    bool any_nonfinite = false, all_eq_first = true;
    std::size_t i = 0;
    for (; i + V::lanes <= n; i += V::lanes) {
        const auto v = V::load(input + i);
        if (V::bits(V::le(V::abs(v), limit)) != all_bits) { any_nonfinite = true; break; }
        if (V::bits(V::eq(v, first_v)) != all_bits) all_eq_first = false;
        vmin = V::minimum(v, vmin);
        vmax = V::maximum(vmax, v);
    }
    alignas(32) T values[1024];
    std::size_t finite_count = 0;
    T low = 0;
    if (!any_nonfinite) {
        double low_d = std::numeric_limits<double>::infinity();
        double high_d = -std::numeric_limits<double>::infinity();
        if (i > 0) {
            alignas(32) T lo_lanes[V::lanes], hi_lanes[V::lanes];
            V::store(lo_lanes, vmin);
            V::store(hi_lanes, vmax);
            for (std::size_t k = 0; k < V::lanes; ++k) {
                low_d = std::min(low_d, double(lo_lanes[k]));
                high_d = std::max(high_d, double(hi_lanes[k]));
            }
        }
        for (std::size_t k = i; k < n; ++k) {
            const T v = input[k];
            if (!std::isfinite(v)) { any_nonfinite = true; break; }
            if (v != input[0]) all_eq_first = false;
            low_d = std::min(low_d, double(v));
            high_d = std::max(high_d, double(v));
        }
        if (!any_nonfinite) {
            if (all_eq_first) return {LiKind::constant, double(input[0]), false, 0u, false};
            low = T(low_d);
            const double high_shifted = double(T(T(high_d) - low));
            if (!std::isfinite(high_shifted)) return {LiKind::unsupported, 0.0, false, 0u, false};
            if (n <= 1) return {LiKind::ready, 0.0, false, 0u, true};
            finite_count = n;
            const auto offset = V::set(low);
            std::size_t j = 0;
            for (; j + V::lanes <= n; j += V::lanes)
                V::store(values + j, V::sub(V::load(input + j), offset));
            for (; j < n; ++j)
                values[j] = T(input[j] - low);
        }
    }
    if (any_nonfinite) {
        bool has_valid = false, all_equal = true;
        T first_valid = 0;
        double low_d = std::numeric_limits<double>::infinity();
        double high_d = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < n; ++k) {
            const T v = input[k];
            if (std::isnan(v)) continue;
            if (!has_valid) { first_valid = v; has_valid = true; }
            else if (v != first_valid) all_equal = false;
            if (!std::isfinite(v)) continue;
            ++finite_count;
            low_d = std::min(low_d, double(v));
            high_d = std::max(high_d, double(v));
        }
        if (!has_valid) return {LiKind::empty, 0.0, false, 0u, false};
        if (all_equal) return {LiKind::constant, double(first_valid), false, 0u, false};
        if (!finite_count) return {LiKind::infinities, 0.0, false, 0u, false};
        low = T(low_d);
        const double high_shifted = double(T(T(high_d) - low));
        if (!std::isfinite(high_shifted)) return {LiKind::unsupported, 0.0, false, 0u, false};
        if (finite_count <= 1) return {LiKind::ready, 0.0, false, 0u, true};
        std::size_t dst = 0;
        for (std::size_t k = 0; k < n; ++k)
            if (std::isfinite(input[k])) values[dst++] = T(input[k] - low);
    }

    alignas(32) T scratch[1024 + V::lanes];
    auto* const sorted = scratch;
    std::copy_n(values, finite_count, sorted);
    bitonic_sort_avx2(sorted, finite_count);

    const auto zero = V::set(T(0));
    auto vmin_sp = inf;
    std::size_t sp_i = 0;
    for (; sp_i + V::lanes < finite_count; sp_i += V::lanes) {
        const auto diff = V::sub(V::load(sorted + sp_i + 1), V::load(sorted + sp_i));
        const auto pos = V::gt(diff, zero);
        vmin_sp = V::minimum(vmin_sp, V::choose(inf, diff, pos));
    }
    T sp_min = std::numeric_limits<T>::infinity();
    if (sp_i > 0) {
        alignas(32) T sp_lanes[V::lanes];
        V::store(sp_lanes, vmin_sp);
        for (std::size_t k = 0; k < V::lanes; ++k)
            sp_min = std::min(sp_min, sp_lanes[k]);
    }
    for (; sp_i + 1 < finite_count; ++sp_i) {
        const T diff = T(sorted[sp_i + 1] - sorted[sp_i]);
        if (diff > T(0)) sp_min = std::min(sp_min, diff);
    }
    if (!std::isfinite(sp_min)) return {LiKind::ready, 0.0, false, 0u, true};
    const double sp = double(sp_min);
    if constexpr (std::is_same_v<T, float>) {
        if (sp < 2.0 * static_cast<double>(std::numeric_limits<float>::min()))
            return {LiKind::ready, sp, false, 128u, false};
    }
    const double tolerance = sp * 0.5;
    const auto block = math ? math->reduction_block : 0;
    T next = mean_local(values, finite_count, block);
    if (!std::isfinite(next)) return {LiKind::ready, 0.0, false, 32u, false};
    if (math && math->iteration) math->iteration(double(T(next + low)), false, math->context);
    LiDirectResult res;
    bool first = true;
    T current = 0;
    std::size_t iterations = 0;
    while ((first ? std::abs(double(next) + 2 * tolerance) : double(std::abs(T(next - current)))) > tolerance) {
        first = false;
        current = next;
        const auto* fore = partition_local(values, finite_count, current, scratch);
        const auto right = std::size_t(scratch + finite_count + V::lanes - fore);
        const auto left = finite_count - right;
        const auto mean_fore = mean_local(fore, right, block);
        const auto mean_back = mean_local(scratch, left, block);
        if (!right) res.status |= 1;
        if (!std::isfinite(mean_back) || (!std::isfinite(mean_fore) && right))
            return {LiKind::ready, 0.0, false, 32u, false};
        if (mean_back == 0) break;
        T log_back = 0, log_fore = 0;
        if (log_pair_fn && math && math->log) {
            double oa = 0, ob = 0;
            log_pair_fn(double(mean_back), double(mean_fore), std::is_same_v<T, float>, math->context, oa, ob);
            log_back = T(oa);
            log_fore = T(ob);
        } else if (math && math->log) {
            log_back = T(math->log(double(mean_back), std::is_same_v<T, float>, math->context));
            log_fore = T(math->log(double(mean_fore), std::is_same_v<T, float>, math->context));
        } else {
            log_back = std::log(mean_back);
            log_fore = std::log(mean_fore);
        }
        const auto numerator = T(mean_back - mean_fore), denominator = T(log_back - log_fore);
        next = T(numerator / denominator);
        res.updated = true;
        if (math && math->iteration) math->iteration(double(T(next + low)), true, math->context);
        if (math && math->poll && (++iterations % 1024) == 0) math->poll(math->context);
    }
    res.value = double(T(next + low));
    return res;
}
} // namespace
LiDirectResult li_direct_floating_avx2(const void* source, std::size_t n, bool single,
                                       const LiMath* math, detail::LiLogPairFn log_pair_fn) {
    return single ? direct_floating_impl(static_cast<const float*>(source), n, math, log_pair_fn)
                  : direct_floating_impl(static_cast<const double*>(source), n, math, log_pair_fn);
}
}
