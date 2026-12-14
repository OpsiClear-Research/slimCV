#pragma once

#include "pipeline_image.hpp"

namespace slimcv::pipeline::backend {

// "avx512", "avx2", "neon", "wasm128", or "scalar" (including SLIMCV_DISABLE_SIMD).
const char* vector_backend();

// One contiguous spatial span. Returns false without writing if SIMD is unavailable,
// the chain is unsupported, or the buffers overlap other than an exact,
// dtype-preserving alias. The caller supplies storage for the result layout.
bool vector_pointwise(View input, std::span<const Transform> ops, void* output);

#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON) || defined(SLIMCV_AVX2) || defined(__wasm_simd128__)
namespace vector_detail {
// Private contract between the baseline dispatcher and the ISA-specific TU.
// A comparison ends numeric arithmetic. The two outputs of its boolean
// suffix are data, not a license to elide a possibly exceptional FP prefix.
struct Chain {
    std::span<const Transform> numeric;
    double threshold = 0;
    bool compare = false;
    bool on_false = false, on_true = true;
};

// Interpret each opcode once per register block, not per lane. Each update
// produces a vector in the input dtype, including between scale and add.
template<class Ops, std::size_t N>
inline void apply(std::span<const Transform> numeric, typename Ops::Vec (&block)[N]) {
    for (const auto& op : numeric) {
        if (op.op == Op::scale) {
            for (auto& x : block) x = Ops::scale(x, op.parameter);
        } else if (op.op == Op::add) {
            for (auto& x : block) x = Ops::add(x, op.parameter);
        } else if (op.op == Op::clamp) {
            for (auto& x : block) x = Ops::clamp(x);
        } else { // Only invert remains after validation.
            for (auto& x : block) x = Ops::invert(x);
        }
    }
}

#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON)
void execute(View input, const Chain& chain, void* output);
#endif
#if defined(SLIMCV_AVX2)
void execute_avx2(View input, const Chain& chain, void* output);
#endif
} // namespace vector_detail
#endif

} // namespace slimcv::pipeline::backend
