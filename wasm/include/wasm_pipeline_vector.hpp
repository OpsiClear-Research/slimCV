#pragma once

#include "slimcv/pipeline_vector.hpp"
#include <wasm_simd128.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace slimcv::pipeline::backend::vector_detail::wasm128 {
using std::size_t;
using Byte = std::uint8_t;

// One packet writes either native values or 16 canonical boolean bytes. Only
// the last partial packet needs staging; repeat a live lane, not a dummy zero.
template<class T, class Packet>
void packets(const T* src, void* output, size_t n, size_t stride, Packet run) {
    auto* dst = static_cast<Byte*>(output);
    size_t i = 0;
    for (; i+16 <= n; i += 16) run(src+i, dst+i*stride);
    if (i == n) return;
    T tail[16];
    std::memcpy(tail, src+i, (n-i)*sizeof(T));
    std::fill(tail+(n-i), tail+16, tail[0]);
    run(tail, tail);
    std::memcpy(dst+i*stride, tail, (n-i)*stride);
}

inline v128_t compare4(v128_t lo, v128_t hi, double threshold) {
    const auto t = wasm_f64x2_splat(threshold);
    const auto a = wasm_f64x2_gt(lo, t), b = wasm_f64x2_gt(hi, t);
    return wasm_i32x4_shuffle(a, b, 0, 2, 4, 6);
}

struct F64 {
    using T = double;
    using Vec = v128_t;
    static Vec scale(Vec x, double p) { return wasm_f64x2_mul(x, wasm_f64x2_splat(p)); }
    static Vec add(Vec x, double p) { return wasm_f64x2_add(x, wasm_f64x2_splat(p)); }
    static Vec invert(Vec x) { return wasm_f64x2_sub(wasm_f64x2_splat(1), x); }
    static Vec clamp(Vec x) {
        // Pseudo-min/max retain the first operand on ties and unordered
        // comparisons, including negative zero and signaling NaN payloads.
        return wasm_f64x2_pmin(wasm_f64x2_pmax(x, wasm_f64x2_splat(0)), wasm_f64x2_splat(1));
    }
    static Vec compare(const Vec* x, double p) { return compare4(x[0], x[1], p); }
};

// Two binary32 factors have an exact binary64 product. A sum near a
// binary32 rounding boundary also fits in binary64. Otherwise keep the
// original binary64 literal and round back after each arithmetic operation.
inline bool native_f32(const Chain& chain) {
    const auto exact = [](double p) {
        return std::abs(p) <= std::numeric_limits<float>::max() && double(float(p)) == p;
    };
    if (chain.compare && !exact(chain.threshold)) return false;
    for (const auto& op : chain.numeric)
        if ((op.op == Op::scale || op.op == Op::add) && !exact(op.parameter)) return false;
    return true;
}

template<bool Native>
struct F32 {
    using T = float;
    using Vec = v128_t;
    static Vec low(Vec x) { return wasm_f64x2_promote_low_f32x4(x); }
    static Vec high(Vec x) { return low(wasm_i32x4_shuffle(x, x, 2, 3, 0, 1)); }
    static Vec narrow(Vec a, Vec b) {
        const auto lo = wasm_f32x4_demote_f64x2_zero(a), hi = wasm_f32x4_demote_f64x2_zero(b);
        return wasm_i32x4_shuffle(lo, hi, 0, 1, 4, 5);
    }
    static Vec scale(Vec x, double p) {
        if constexpr (Native) return wasm_f32x4_mul(x, wasm_f32x4_splat(float(p)));
        else return narrow(F64::scale(low(x), p), F64::scale(high(x), p));
    }
    static Vec add(Vec x, double p) {
        if constexpr (Native) return wasm_f32x4_add(x, wasm_f32x4_splat(float(p)));
        else return narrow(F64::add(low(x), p), F64::add(high(x), p));
    }
    static Vec invert(Vec x) { return wasm_f32x4_sub(wasm_f32x4_splat(1), x); }
    static Vec clamp(Vec x) {
        return wasm_f32x4_pmin(wasm_f32x4_pmax(x, wasm_f32x4_splat(0)), wasm_f32x4_splat(1));
    }
    static Vec compare(const Vec* x, double p) {
        if constexpr (Native) return wasm_f32x4_gt(*x, wasm_f32x4_splat(float(p)));
        else return compare4(low(*x), high(*x), p);
    }
};

template<class Ops>
void floating(const void* input, void* output, size_t n, const Chain& chain) {
    using T = typename Ops::T;
    constexpr size_t lanes = 16 / sizeof(T);
    const auto yes = wasm_i8x16_splat(chain.on_true), no = wasm_i8x16_splat(chain.on_false);
    packets(static_cast<const T*>(input), output, n, chain.compare ? 1 : sizeof(T), [&](const T* src, void* dst) {
        v128_t values[16 / lanes];
        for (size_t j = 0; j < 16 / lanes; ++j) values[j] = wasm_v128_load(src + j*lanes);
        apply<Ops>(chain.numeric, values);
        if (chain.compare) {
            const auto mask = [&](size_t i) { return Ops::compare(values + i / lanes, chain.threshold); };
            const auto lo = wasm_i16x8_narrow_i32x4(mask(0), mask(4));
            const auto hi = wasm_i16x8_narrow_i32x4(mask(8), mask(12));
            wasm_v128_store(dst, wasm_v128_bitselect(yes, no, wasm_i8x16_narrow_i16x8(lo, hi)));
        } else {
            for (size_t j = 0; j < 16 / lanes; ++j) wasm_v128_store(static_cast<T*>(dst) + j*lanes, values[j]);
        }
    });
}

inline void execute(View input, const Chain& chain, void* output) {
    const auto n = input.height*input.width;
    if (input.dtype == DType::f32) {
        if (native_f32(chain)) return floating<F32<true>>(input.data, output, n, chain);
        return floating<F32<false>>(input.data, output, n, chain);
    }
    if (input.dtype == DType::f64) return floating<F64>(input.data, output, n, chain);
    // Constant byte comparisons were already handled by the dispatcher.
    // A boolean input compares its raw bytes to zero before the suffix.
    const auto limit = wasm_u8x16_splat(static_cast<Byte>(chain.threshold));
    const auto yes = wasm_i8x16_splat(chain.on_true), no = wasm_i8x16_splat(chain.on_false);
    const bool invert = chain.numeric.size() % 2 != 0;
    packets(static_cast<const Byte*>(input.data), output, n, 1, [&](const Byte* src, void* dst) {
        auto x = wasm_v128_load(src);
        if (invert) x = wasm_v128_not(x);
        if (chain.compare) x = wasm_v128_bitselect(yes, no, wasm_u8x16_gt(x, limit));
        wasm_v128_store(dst, x);
    });
}
} // namespace slimcv::pipeline::backend::vector_detail::wasm128
