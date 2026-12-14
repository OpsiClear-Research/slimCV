#include "slimcv/pipeline_vector.hpp"
#include "slimcv/runtime.hpp"
#include "pipeline_dense.hpp"
#include "simd_environment.hpp"
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__wasm_simd128__)
#include "wasm_pipeline_vector.hpp"
#elif defined(SLIMCV_PIPELINE_AVX512) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(SLIMCV_PIPELINE_NEON)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace slimcv::pipeline::backend {
constexpr PointwiseBackend scalar{"scalar"};
#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON) || defined(SLIMCV_AVX2) || defined(__wasm_simd128__)
namespace {
using std::size_t;

#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON)
bool cpu_supports_vector() {
#if defined(SLIMCV_PIPELINE_AVX512)
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    // Check XSAVE, OSXSAVE, AVX and FMA before querying the OS-enabled
    // XMM, YMM, opmask, ZMM_Hi256 and Hi16_ZMM state components.
    constexpr unsigned avx = (1u<<26) | (1u<<27) | (1u<<28) | (1u<<12);
    if ((static_cast<unsigned>(regs[2]) & avx) != avx || (_xgetbv(0) & 0xe6) != 0xe6) return false;
    __cpuidex(regs, 7, 0);
    // /arch:AVX512 includes AVX2 and AVX-512 F, DQ, CD, BW and VL.
    constexpr unsigned features = (1u<<5) | (1u<<16) | (1u<<17) | (1u<<28) | (1u<<30) | (1u<<31);
    return (static_cast<unsigned>(regs[1]) & features) == features;
#elif defined(__GNUC__) || defined(__clang__)
    // The x86 builtins check OSXSAVE and the enabled XCR0 state as well.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl");
#else
    return false;
#endif
#elif defined(_WIN32)
    return IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != 0;
#elif defined(__linux__)
    constexpr unsigned long required = HWCAP_ASIMD | HWCAP_FP;
    return (getauxval(AT_HWCAP) & required) == required;
#elif defined(__APPLE__)
    int neon = 0;
    size_t bytes = sizeof(neon);
    return sysctlbyname("hw.optional.neon", &neon, &bytes, nullptr, 0) == 0 && neon;
#else
    return false;
#endif
}

#endif

} // namespace

const PointwiseBackend& select_pointwise() {
    static const PointwiseBackend supported = []() -> PointwiseBackend {
#if defined(__wasm_simd128__)
        return {"wasm128", vector_detail::wasm128::execute};
#elif defined(SLIMCV_PIPELINE_AVX512)
        if (cpu_supports_vector()) return {"avx512", vector_detail::execute, vector_detail::select_row};
#elif defined(SLIMCV_PIPELINE_NEON)
        if (cpu_supports_vector()) return {"neon", vector_detail::execute, vector_detail::select_row};
#endif
#if defined(SLIMCV_AVX2)
        if (slimcv::has_avx2()) return {"avx2", vector_detail::execute_avx2, vector_detail::select_row_avx2};
#endif
        return scalar;
    }();
    return supported.run && slimcv::detail::simd_enabled_by_environment() ? supported : scalar;
}

namespace {
bool valid_buffers(const View& input, void* output, bool compare) {
    constexpr auto limit = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    if (!input.data || !output || input.channels != 1 || !input.valid_shape() ||
        input.height > limit / input.width) return false;
    const auto size = input.dtype == DType::f32 ? sizeof(float) : input.dtype == DType::f64 ? sizeof(double) : 1;
    const auto n = input.height * input.width, src_bytes = n * size, dst_bytes = compare ? n : src_bytes;
    const auto src = reinterpret_cast<std::uintptr_t>(input.data), dst = reinterpret_cast<std::uintptr_t>(output);
    constexpr auto last = std::numeric_limits<std::uintptr_t>::max();
    if (src % size || (!compare && dst % size) || src_bytes - 1 > last - src || dst_bytes - 1 > last - dst)
        return false;
    if (src == dst) return !compare || input.dtype == DType::boolean;
    return src < dst ? dst - src >= src_bytes : src - dst >= dst_bytes;
}

bool pointwise(const PointwiseBackend& backend, const View& input, std::span<const Transform> ops, void* output, bool checked) {
    if (!backend.run || ops.empty()) return false;
    const bool floating = input.dtype == DType::f32 || input.dtype == DType::f64;
    if (!floating && input.dtype != DType::u8 && input.dtype != DType::boolean) return false;

    vector_detail::Chain chain{ops};
    if (input.dtype == DType::boolean) {
        // A boolean source may contain any nonzero byte for true.
        chain.numeric = {};
        chain.compare = true;
    }
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& t = ops[i];
        if (!t.valid_precision()) return false;
        if (chain.compare) {
            if (t.op == Op::invert) {
                chain.on_false = !chain.on_false;
                chain.on_true = !chain.on_true;
            } else if (t.op == Op::greater) {
                chain.on_false = chain.on_false > t.parameter;
                chain.on_true = chain.on_true > t.parameter;
            } else return false;
        } else if (t.op == Op::greater) {
            chain.numeric = ops.first(i);
            chain.compare = true;
            chain.threshold = t.parameter;
            if (!floating) {
                // Fold out-of-range and unordered comparisons before converting
                // the threshold to a byte. Otherwise floor(t) is exact here.
                chain.on_false = 0 > t.parameter;
                chain.on_true = 255 > t.parameter;
            }
        } else if (t.op != Op::invert &&
                   !(floating && (t.op == Op::scale || t.op == Op::add || t.op == Op::clamp))) {
            return false;
        }
    }
    if (!checked && !valid_buffers(input, output, chain.compare)) return false;
    // Only a byte prefix is exception-free. For floating-point data even a
    // constant mask must execute every operation, including the comparison.
    if (!floating && chain.on_false == chain.on_true) {
        std::memset(output, chain.on_false, input.height * input.width);
    } else {
        backend.run(input, chain, output);
    }
    return true;
}
} // namespace

bool vector_pointwise(View input, std::span<const Transform> ops, void* output) {
    return pointwise(select_pointwise(), input, ops, output, false);
}

bool PointwiseBackend::dense(const View& input, const Transform& op, void* output) const {
    return pointwise(*this, input, {&op, 1}, output, true);
}
#else
const PointwiseBackend& select_pointwise() { return scalar; }
bool vector_pointwise(View, std::span<const Transform>, void*) { return false; }
bool PointwiseBackend::dense(const View&, const Transform&, void*) const { return false; }
#endif

const char* vector_backend() { return select_pointwise().name.data(); }
} // namespace slimcv::pipeline::backend
