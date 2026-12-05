#pragma once
#include "slimcv/morphology.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace slimcv::detail {
bool boolean_rectangle_into(const std::uint8_t*,std::uint8_t*,std::size_t,std::size_t,
    const std::vector<std::ptrdiff_t>&,const std::vector<std::ptrdiff_t>&,bool,bool,int);
// SciPy's generic grayscale buffers are double, including 64-bit integers.
// Make the observed x86 cast boundaries explicit rather than invoking C++ UB.
template<class T> T morphology_cast(double v) {
    if constexpr (std::is_floating_point_v<T>) return T(v);
    else if constexpr (std::is_same_v<T,std::int64_t>)
        return v >= 9223372036854775808.0 || v < -9223372036854775808.0 || !std::isfinite(v) ? std::numeric_limits<T>::min() : T(v);
    else if constexpr (std::is_same_v<T,std::uint64_t>) {
        if (std::isnan(v) || v >= 18446744073709551616.0) return 0;
        if (v < 0) {
            // SciPy's x86 min/max output casts convert through a signed register.
            return v >= -9223372036854775808.0 ? T(std::int64_t(v)) : T(1)<<63;
        }
        return T(v);
    }
    else if constexpr (std::is_same_v<T,std::int32_t>)
        return v >= 2147483648.0 || v < -2147483648.0 || !std::isfinite(v) ? std::numeric_limits<T>::min() : T(v);
    else if constexpr (std::is_same_v<T,std::uint32_t>) {
        if (!std::isfinite(v) || v >= 9223372036854775808.0 || v < -9223372036854775808.0) return 0;
        double r = std::fmod(std::trunc(v),4294967296.0);
        if (r < 0) r += 4294967296.0;
        return T(r);
    } else {
        const auto integer = morphology_cast<std::int32_t>(v);
        using U = std::make_unsigned_t<T>;
        const auto bits = U(integer);
        T result; std::memcpy(&result,&bits,sizeof(T)); return result;
    }
}
template<class T> T morphology_round(T v) {
    if constexpr (std::is_integral_v<T> && sizeof(T) == 8) return morphology_cast<T>(double(v));
    else return v;
}
template<class T> T extrema(T a, T b, bool erode) { return erode ? (b < a ? b : a) : (b > a ? b : a); }

// van Herk/Gil-Werman prefix and suffix scans. Each sample can be a
// scalar or a packed row. The running extremum is always the first operand.
template<class T, class Copy, class Combine>
inline void vhgw_blocks(const T* values, T* prefix, T* suffix, std::size_t length,
                        std::size_t window, std::size_t stride, Copy copy, Combine combine) {
    for (std::size_t block=0;block<length;block+=window) {
        const auto stop=std::min(length,block+window);
        copy(values+block*stride,prefix+block*stride);
        for (auto j=block+1;j<stop;++j)
            combine(prefix+(j-1)*stride,values+j*stride,prefix+j*stride);
        copy(values+(stop-1)*stride,suffix+(stop-1)*stride);
        for (auto j=stop-1;j>block;--j)
            combine(suffix+j*stride,values+(j-1)*stride,suffix+(j-1)*stride);
    }
}

template<class T>
inline void vhgw_blocks(const T* values, T* prefix, T* suffix, std::size_t length,
                        std::size_t window, bool erode) {
    vhgw_blocks(values,prefix,suffix,length,window,1,
        [](const T* input,T* output) { *output=*input; },
        [erode](const T* a,const T* b,T* output) { *output=extrema(*a,*b,erode); });
}
} // namespace slimcv::detail
