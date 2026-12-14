#include "pipeline_dense.hpp"

#if defined(SLIMCV_PIPELINE_NEON)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace slimcv::pipeline::backend::vector_detail {
namespace {
using std::size_t;
using Byte = std::uint8_t;

// AArch64 NEON has no predicated memory accesses. Stage only the last partial
// vector, repeating a live value so padding cannot introduce FP exceptions.
template<size_t Width, class T, class Kernel>
void blocks(const T* src, void* output, size_t n, size_t stride, Kernel run) {
    auto* dst = static_cast<Byte*>(output);
    size_t i = 0;
    for (; i + Width <= n; i += Width) run(src + i, dst + i*stride);
    if (i != n) {
        T tail[Width];
        const auto count = n - i;
        std::memcpy(tail, src + i, count * sizeof(T));
        std::fill(tail + count, tail + Width, tail[0]);
        run(tail, tail); // Each kernel consumes its entire block before storing.
        std::memcpy(dst + i*stride, tail, count * stride);
    }
}

inline uint32x4_t compare4(float64x2_t lo, float64x2_t hi, float64x2_t threshold) {
    return vcombine_u32(vmovn_u64(vcgtq_f64(lo, threshold)), vmovn_u64(vcgtq_f64(hi, threshold)));
}

struct F32 {
    using T = float;
    using Vec = float32x4_t;
    static Vec load(const T* p) { return vld1q_f32(p); }
    static Vec load_pairs(const T* p) {
        return vuzp1q_f32(load(p), vrev64q_f32(load(p+3)));
    }
    static void store(T* p, Vec x) { vst1q_f32(p, x); }
    static float64x2_t low(Vec x) { return vcvt_f64_f32(vget_low_f32(x)); }
    static float64x2_t high(Vec x) { return vcvt_f64_f32(vget_high_f32(x)); }
    static Vec narrow(float64x2_t lo, float64x2_t hi) { return vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)); }
    static Vec scale(Vec x, double p) {
        const auto k = vdupq_n_f64(p);
        return narrow(vmulq_f64(low(x), k), vmulq_f64(high(x), k));
    }
    static Vec add(Vec x, double p) {
        const auto k = vdupq_n_f64(p);
        return narrow(vaddq_f64(low(x), k), vaddq_f64(high(x), k));
    }
    static Vec invert(Vec x) { return vsubq_f32(vdupq_n_f32(1), x); }
    static Vec clamp(Vec x) {
        const auto zero = vdupq_n_f32(0), one = vdupq_n_f32(1);
        return vbslq_f32(vcltq_f32(x, zero), zero, vbslq_f32(vcgtq_f32(x, one), one, x));
    }
    static uint32x4_t compare(const Vec* x, float64x2_t threshold) {
        return compare4(low(*x), high(*x), threshold);
    }
};

struct F64 {
    using T = double;
    using Vec = float64x2_t;
    static Vec load(const T* p) { return vld1q_f64(p); }
    static Vec load_pairs(const T* p) {
        return vcombine_f64(vld1_f64(p), vld1_f64(p+2));
    }
    static void store(T* p, Vec x) { vst1q_f64(p, x); }
    static Vec scale(Vec x, double p) { return vmulq_f64(x, vdupq_n_f64(p)); }
    static Vec add(Vec x, double p) { return vaddq_f64(x, vdupq_n_f64(p)); }
    static Vec invert(Vec x) { return vsubq_f64(vdupq_n_f64(1), x); }
    static Vec clamp(Vec x) {
        const auto zero = vdupq_n_f64(0), one = vdupq_n_f64(1);
        return vbslq_f64(vcltq_f64(x, zero), zero, vbslq_f64(vcgtq_f64(x, one), one, x));
    }
    static uint32x4_t compare(const Vec* x, float64x2_t threshold) {
        return compare4(x[0], x[1], threshold);
    }
};

template<class Ops>
void floating(const void* input, void* output, size_t n, const Chain& chain) {
    using T = typename Ops::T;
    blocks<8>(static_cast<const T*>(input), output, n, chain.compare ? 1 : sizeof(T),
              [&](const T* src, void* dst) {
        constexpr size_t lanes = 16 / sizeof(T);
        typename Ops::Vec values[8 / lanes];
        for (size_t j = 0; j < 8 / lanes; ++j) values[j] = Ops::load(src + lanes*j);
        apply<Ops>(chain.numeric, values);
        if (chain.compare) {
            const auto threshold = vdupq_n_f64(chain.threshold);
            const auto lo = Ops::compare(values, threshold);
            const auto hi = Ops::compare(values + 4 / lanes, threshold);
            const auto mask = vmovn_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
            const auto bits = vbsl_u8(mask, vdup_n_u8(chain.on_true), vdup_n_u8(chain.on_false));
            vst1_u8(static_cast<Byte*>(dst), bits);
        } else {
            for (size_t j = 0; j < 8 / lanes; ++j) Ops::store(static_cast<T*>(dst) + lanes*j, values[j]);
        }
    });
}

void bytes(const Byte* src, void* output, size_t n, const Chain& chain) {
    const bool invert = chain.numeric.size() % 2 != 0;
    const ByteMask mask(chain);
    const auto limit = vdupq_n_u8(mask.limit);
    blocks<16>(src, output, n, 1, [&](const Byte* p, void* dst) {
        auto x = vld1q_u8(p);
        if (chain.compare) {
            const auto bits = mask.less ? vcltq_u8(x, limit) : vcgtq_u8(x, limit);
            x = vshrq_n_u8(bits, 7);
        } else if (invert) x = vmvnq_u8(x);
        vst1q_u8(static_cast<Byte*>(dst), x);
    });
}
} // namespace

StridedRow select_row(DType type, std::span<const Transform>) {
    if (type == DType::f32) return strided_row<F32>;
    return strided_row<F64>;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void execute(View input, const Chain& chain, void* output) {
    const auto n = input.height * input.width;
    if (input.dtype == DType::f32) floating<F32>(input.data, output, n, chain);
    else if (input.dtype == DType::f64) floating<F64>(input.data, output, n, chain);
    else bytes(static_cast<const Byte*>(input.data), output, n, chain);
}
} // namespace slimcv::pipeline::backend::vector_detail
#endif
