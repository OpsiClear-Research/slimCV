#pragma once

#include "slimcv/pipeline_vector.hpp"
#include <cstdint>
#include <cstring>
#include <string_view>

namespace slimcv::pipeline {

// The adapter has verified aligned, disjoint native buffers of the exact
// result layout. Device and arithmetic controls are per-invocation decisions.
struct DenseUnary {
    // A legal unary transform, rank 1 or 2, 1..4095 pixels.
    static void run(ImageEngine&, const View& input, const Transform&, void* output);

    // Numeric 2D invert or rgb2gray; the op determines the input channels.
    static void run_plane(ImageEngine&, const Transform&, DType, std::size_t h, std::size_t w,
                          const void* src, void* dst);

    // A validated layout-preserving CPU chain with a dense destination.
    // The adapter bounds every signed byte offset, not a forward dense span.
    static void run_strided(ImageEngine&, const View&, std::span<const Transform>,
                            const std::ptrdiff_t* strides, void* output);
};

namespace backend {
inline constexpr std::size_t pointwise_line = 64, pointwise_page = 4096;

using StridedRow = void (*)(const void*, void*, std::size_t, std::ptrdiff_t, std::span<const Transform>);
namespace vector_detail {
struct Chain;

#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON)
StridedRow select_row(DType, std::span<const Transform>);
#endif
#if defined(SLIMCV_AVX2)
StridedRow select_row_avx2(DType, std::span<const Transform>);
// The rows are contiguous in the source (in either direction); the logical
// height is a multiple of one YMM vector. Columns may have any signed pitch.
void transpose_avx2(View, void*, std::ptrdiff_t row_step, std::ptrdiff_t column_step, std::span<const Transform>);
#endif

#if defined(SLIMCV_PIPELINE_AVX512) || defined(SLIMCV_PIPELINE_NEON) || defined(SLIMCV_AVX2)
// A nonconstant byte comparison is a single strict unsigned inequality.
// Fold both the numeric inversions and the entire boolean suffix into its
// orientation and boundary. The dispatcher has already excluded NaNs and
// out-of-range thresholds; boolean inputs compare their raw bytes with zero.
struct ByteMask {
    bool less;
    std::uint8_t limit;

    explicit ByteMask(const Chain& chain) {
        const auto t = static_cast<int>(chain.threshold);
        const bool invert = chain.numeric.size() % 2 != 0;
        less = invert != chain.on_false;
        limit = static_cast<std::uint8_t>((invert ? 254 - t : t) + less);
    }

    bool operator()(std::uint8_t x) const { return less ? x < limit : x > limit; }
};

#if defined(SLIMCV_AVX2) || defined(SLIMCV_PIPELINE_AVX512)
// Dispatch the store mode outside the vector loop. Both paths consume
// whole cache lines; the ISA-specific tail handles the last partial line.
template<class MapByte, class StoreLine, class Fence>
std::size_t mask_lines(const std::uint8_t* src, std::uint8_t* dst, std::size_t n, MapByte map,
                       StoreLine store, Fence fence) {
    std::size_t i = 0;
    const auto lines = [&]<bool Stream>(std::size_t stop) {
        const auto put = [&](std::size_t j) { store.template operator()<Stream>(src+j, dst+j); };
        if constexpr (Stream) {
            // Two independent read streams can cross page boundaries at
            // different times. Stagger the offsets by half a page; issue
            // adjacent line pairs in each stream and keep both stores aligned.
            const auto half = ((stop-i)/2 & ~(pointwise_page-1)) - pointwise_page/2;
            const auto middle = i + half;
            for (; i < middle; i += 2*pointwise_line) {
                put(i);
                put(i + pointwise_line);
                put(i + half);
                put(i + half + pointwise_line);
            }
            i += half;
        }
        for (; i + 4*pointwise_line <= stop; i += 4*pointwise_line) {
            put(i);
            put(i + pointwise_line);
            put(i + 2*pointwise_line);
            put(i + 3*pointwise_line);
        }
        for (; i + pointwise_line <= stop; i += pointwise_line) put(i);
    };
    const auto gap = 0 - reinterpret_cast<std::uintptr_t>(dst);
    if (n >= pointwise_page) {
        const auto head = gap & (pointwise_line-1);
        for (; i < head; ++i) dst[i] = map(src[i]);
    }
    // At a full tile cache budget of output per worker the two streams
    // already exceed it. Never bypass cache for an aliased destination.
    if (src != dst && n >= 2*1024*1024) {
        lines.template operator()<true>(n);
        fence();
    } else {
        lines.template operator()<false>(n);
    }
    return i;
}
#endif

// The pointer names the first logical pixel. Only use the extra element
// of a full-width pair load when another vector follows in the same block.
template<class Ops, int Step, bool Interior = false>
inline typename Ops::Vec linear_load(const typename Ops::T* src) {
    if constexpr (Step == 1) {
        return Ops::load(src);
    } else if constexpr (Step == 2) {
        if constexpr (Interior && requires { Ops::template load_pairs<true>(src); })
            return Ops::template load_pairs<true>(src);
        else return Ops::load_pairs(src);
    } else {
        static_assert(Step == -1 || Step == -2);
        constexpr auto lanes = std::ptrdiff_t(sizeof(typename Ops::Vec) / sizeof(typename Ops::T));
        return Ops::load_reverse(src + (lanes-1)*Step, Step == -2);
    }
}

// Float expressions preserving their dtype throughout.
template<class Ops>
void strided_row(const void* input, void* output, std::size_t n, std::ptrdiff_t step,
                 std::span<const Transform> numeric) {
    using T = typename Ops::T;
    using Vec = typename Ops::Vec;
    constexpr std::size_t lanes = sizeof(Vec) / sizeof(T);
    constexpr auto bytes = static_cast<std::ptrdiff_t>(sizeof(T));
    const auto* src = static_cast<const std::byte*>(input);
    auto* dst = static_cast<T*>(output);
    const auto gather = [&](std::size_t i, std::size_t count) {
        T values[lanes];
        for (std::size_t j = 0; j < count; ++j)
            std::memcpy(values + j, src + static_cast<std::ptrdiff_t>(i+j)*step, sizeof(T));
        // Padding must not introduce an exception (e.g. zero times infinity).
        for (auto j = count; j < lanes; ++j) values[j] = values[0];
        return Ops::load(values);
    };
    const auto block = [&]<std::size_t N>(std::size_t i) {
        Vec x[N];
        const auto load = [&]<int Step>() {
            for (std::size_t j = 0; j < N; ++j) {
                const auto offset = static_cast<std::ptrdiff_t>(i + j*lanes)*Step;
                x[j] = linear_load<Ops, Step>(static_cast<const T*>(input) + offset);
            }
        };
        const auto irregular = [&] {
            for (std::size_t j = 0; j < N; ++j) x[j] = gather(i + j*lanes, lanes);
        };
        if (step == 2*bytes) load.template operator()<2>();
        else if (step == bytes) load.template operator()<1>();
        else if constexpr (requires { Ops::load_reverse(static_cast<const T*>(input), false); }) {
            if (step == -bytes) load.template operator()<-1>();
            else if (step == -2*bytes) load.template operator()<-2>();
            else irregular();
        } else irregular();
        apply<Ops>(numeric, x);
        for (std::size_t j = 0; j < N; ++j) Ops::store(dst + i + j*lanes, x[j]);
    };
    std::size_t i = 0;
    for (; i + 4*lanes <= n; i += 4*lanes) block.template operator()<4>(i);
    for (; i + lanes <= n; i += lanes) block.template operator()<1>(i);
    if (i == n) return;
    Vec tail[]{gather(i, n-i)};
    apply<Ops>(numeric, tail);
    T values[lanes];
    Ops::store(values, tail[0]);
    std::memcpy(dst + i, values, (n-i)*sizeof(T));
}
#endif
} // namespace vector_detail

// Select once per submission, before deciding whether to take a timing
// sample. The implementation records are immutable; the selection is not.
struct PointwiseBackend {
    std::string_view name;
    void (*run)(View, const vector_detail::Chain&, void*) = nullptr;
    StridedRow (*select_row)(DType, std::span<const Transform>) = nullptr;

    // The engine has already proved the buffer bounds and layout.
    bool dense(const View&, const Transform&, void* output) const;
};
const PointwiseBackend& select_pointwise();
} // namespace backend

} // namespace slimcv::pipeline
