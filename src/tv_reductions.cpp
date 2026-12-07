#include "slimcv/tv_reductions.hpp"

#include <array>
#include <cfenv>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#endif

#ifdef _MSC_VER
#pragma fenv_access(on)
#elif defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

#include "numpy_pairwise.hpp"

namespace slimcv {
namespace {
std::size_t itemsize(TvReductionType type) {
    switch (type) {
    case TvReductionType::float32: return sizeof(float);
    case TvReductionType::float64: return sizeof(double);
    }
    throw std::invalid_argument("unknown TV reduction type");
}
std::size_t validate(TvReductionInput input) {
    const auto size = itemsize(input.type);
    if (input.count > std::numeric_limits<std::size_t>::max() / size)
        throw std::overflow_error("TV reduction byte size overflow");
    const auto bytes = input.count * size;
    const auto address = reinterpret_cast<std::uintptr_t>(input.data);
    if (bytes && (!input.data || address % size))
        throw std::invalid_argument("TV reduction requires aligned nonnull input");
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::overflow_error("TV reduction address overflow");
    if (std::fegetround() != FE_TONEAREST)
        throw std::invalid_argument("TV reduction requires nearest rounding");
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    if (_mm_getcsr() & ((1u << 15) | (1u << 6)))
        throw std::invalid_argument("TV reduction requires gradual underflow");
#endif
    return bytes;
}
class Capture {
    std::fenv_t original_;
public:
    Capture() {
        if (std::feholdexcept(&original_))
            throw std::runtime_error("cannot capture TV floating environment");
    }
    ~Capture() { std::fesetenv(&original_); }
    unsigned flags() const {
        const int flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
        return ((flags & FE_INVALID) ? tv_fp_invalid : 0u) |
               ((flags & FE_DIVBYZERO) ? tv_fp_divide : 0u) |
               ((flags & FE_OVERFLOW) ? tv_fp_overflow : 0u) |
               ((flags & FE_UNDERFLOW) ? tv_fp_underflow : 0u);
    }
};

// Only the certified finite loop uses this guard, and it discards reduction
// status. These x86-64 targets perform the typed sums and products in SSE
// registers. Mask their traps locally and restore the exact caller status,
// including flags raised by preceding non-reduction stages.
class DiscardReductionStatus {
#if defined(_M_X64) || (defined(__x86_64__) && defined(__SSE2_MATH__))
    unsigned original_ = _mm_getcsr();
public:
    DiscardReductionStatus() { _mm_setcsr(original_ | 0x1f80u); }
    ~DiscardReductionStatus() { _mm_setcsr(original_); }
#else
    Capture capture_;
#endif
};

template<class T> void square_values(const T* source, T* target, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) target[i] = T(source[i] * source[i]);
}
constexpr std::size_t square_tile_size = 1024;

template<bool Materialize, class T>
T square_pairwise(const T* source, T* target, std::size_t count) {
    // Follow the same reduction tree as pairwise_sum. Materialize and consume
    // each small subtree together, keeping its squared values in cache.
    if (count <= square_tile_size) {
        square_values(source, target, count);
        return detail::pairwise_sum<T>(count, [target](std::size_t i) { return target[i]; });
    }
    std::size_t half = count / 2;
    half -= half % 8;
    const T left = square_pairwise<Materialize>(source, target, half);
    const T right = square_pairwise<Materialize>(source + half,
        Materialize ? target + half : target, count - half);
    return T(left + right);
}
template<class T, class SumBlock> std::uint64_t sum_bits(
    TvReductionInput input, TvReductionPlan plan, SumBlock sum_block) {
    T value = T(0); // NumPy's ADD reduction identity, distinct from leaf -0.
    const auto* data = static_cast<const T*>(input.data);
    const std::size_t block = plan.profile == TvReductionProfile::numpy_1244_buffered
        ? plan.buffer_elements : input.count;
    for (std::size_t i = 0; i < input.count;) {
        const auto count = input.count-i < block ? input.count-i : block;
        const T sum = sum_block(data, i, count);
        value = T(value + sum);
        i += count;
    }
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    return bits;
}
template<class T> std::uint64_t sum_bits(TvReductionInput input, TvReductionPlan plan) {
    return sum_bits<T>(input, plan, [](const T* data, std::size_t i, std::size_t count) {
        return detail::pairwise_sum<T>(count, [data, i](std::size_t j) { return data[i + j]; });
    });
}
template<class T> std::uint64_t square_sum_bits(TvReductionInput input, TvReductionPlan plan,
                                               T* output) {
    if (output)
        return sum_bits<T>(input, plan, [output](const T* data, std::size_t i, std::size_t count) {
            return square_pairwise<true>(data + i, output + i, count);
        });
    std::array<T, square_tile_size> tile;
    return sum_bits<T>(input, plan, [&](const T* data, std::size_t i, std::size_t count) {
        return square_pairwise<false>(data + i, tile.data(), count);
    });
}
template<class T> void square_values(TvReductionInput input, void* output) {
    square_values(static_cast<const T*>(input.data), static_cast<T*>(output), input.count);
}
std::uint64_t sum_bits(TvReductionInput input, TvReductionPlan plan) {
    return input.type == TvReductionType::float32 ? sum_bits<float>(input, plan) : sum_bits<double>(input, plan);
}
void square_values(TvReductionInput input, void* output) {
    if (input.type == TvReductionType::float32) square_values<float>(input, output);
    else square_values<double>(input, output);
}
} // namespace

namespace detail {
// The finite-loop guard has already validated all descriptors and the FP
// profile. Only callers with an observable squared workspace materialize it.
std::uint64_t tv_finite_square_sum(TvReductionInput input, void* output, TvReductionPlan plan) {
    DiscardReductionStatus guard;
    return input.type == TvReductionType::float32
        ? square_sum_bits<float>(input, plan, static_cast<float*>(output))
        : square_sum_bits<double>(input, plan, static_cast<double*>(output));
}
std::uint64_t tv_finite_sum(TvReductionInput input, TvReductionPlan plan) {
    DiscardReductionStatus guard;
    return sum_bits(input, plan);
}
} // namespace detail

TvReductionResult tv_sum_contiguous(TvReductionInput input, TvReductionPlan plan) {
    validate(input);
    if (plan.profile != TvReductionProfile::numpy_1244_buffered &&
        plan.profile != TvReductionProfile::numpy_254_aligned_contiguous)
        throw std::invalid_argument("unknown audited TV reduction profile");
    if (!plan.buffer_elements)
        throw std::invalid_argument("TV reduction buffer must be positive");
    Capture capture;
    const auto bits = sum_bits(input, plan);
    return {bits, capture.flags()};
}
unsigned tv_square_contiguous_into(TvReductionInput input, void* output) {
    const auto bytes = validate(input);
    validate({output, input.count, input.type});
    const auto a = reinterpret_cast<std::uintptr_t>(input.data);
    const auto b = reinterpret_cast<std::uintptr_t>(output);
    if (bytes && a < b+bytes && b < a+bytes)
        throw std::invalid_argument("TV square requires disjoint output");
    Capture capture;
    square_values(input, output);
    return capture.flags();
}
} // namespace slimcv
