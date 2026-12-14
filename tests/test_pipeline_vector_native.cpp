#include "slimcv/pipeline_resources.hpp"
#include "slimcv/pipeline_vector.hpp"
#include "slimcv/runtime.hpp"
#include "../src/image_fused.hpp"
#include "../src/pipeline_dense.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>

namespace {
using namespace slimcv::pipeline;
using backend::vector_pointwise;
using std::size_t;
using Byte = std::uint8_t;
constexpr size_t capacity = 257;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

// Independent per-pixel interpreter. Materialize each result, even if the
// compiler permits contraction in code outside the SDK.
template<class T>
T scalar(T x, DType type, std::span<const Transform> ops) {
    if (type == DType::boolean) x = T(x != 0);
    for (const auto& op : ops) {
        switch (op.op) {
        case Op::scale: {
            const volatile T result = T(double(x) * op.parameter);
            x = result;
            break;
        }
        case Op::add: {
            const volatile T result = T(double(x) + op.parameter);
            x = result;
            break;
        }
        case Op::clamp: x = x < T(0) ? T(0) : x > T(1) ? T(1) : x; break;
        case Op::invert: x = type == DType::u8 ? T(255 - x) : T(T(1) - x); break;
        case Op::greater:
            x = T(double(x) > op.parameter);
            type = DType::boolean;
            break;
        default: require(false, "unexpected scalar op");
        }
    }
    return x;
}

template<class T, class Out>
void check(DType type, const T* src, size_t n, std::span<const Transform> ops, bool alias) {
    if (n > capacity) std::abort();
    // Naturally aligned, deliberately misaligned relative to a SIMD register.
    alignas(64) Out actual[capacity + 65];
    Out expected[capacity + 2];
    constexpr Out guard = Out(37);
    std::fill_n(actual, n + 2, guard);
    expected[0] = expected[n + 1] = guard;
    for (size_t i = 0; i < n; ++i) expected[i + 1] = Out(scalar(src[i], type, ops));
    const size_t rows = n % 3 == 0 ? 3 : 1;
    const auto run = [&](const void* input) {
        if (!vector_pointwise({input, rows, n / rows, 1, type}, ops, actual + 1) ||
            std::memcmp(actual, expected, (n + 2) * sizeof(Out)) != 0) {
            std::fprintf(stderr, "vector mismatch: dtype=%d n=%zu first_op=%d steps=%zu alias=%d\n",
                         int(type), n, int(ops.front().op), ops.size(), int(input == actual + 1));
            std::exit(1);
        }
    };
    run(src);
    if constexpr (std::is_same_v<T, Out>) {
        if (alias) {
            std::memcpy(actual + 1, src, n * sizeof(T));
            run(actual + 1);
        }
    }
}

template<class T>
void exercise(DType type) {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    alignas(64) T input[capacity + 1];
    T* src = input + 1;
    const auto run = [&](size_t n, std::initializer_list<Transform> list) {
        const std::span<const Transform> ops(list.begin(), list.size());
        if (std::any_of(ops.begin(), ops.end(), [](const auto& t) { return t.op == Op::greater; }))
            check<T, Byte>(type, src, n, ops, type == DType::boolean);
        else check<T, T>(type, src, n, ops, true);
    };
    if constexpr (std::is_same_v<T, Byte>) {
        // Every possible byte, including noncanonical true values for boolean.
        for (size_t i = 0; i < capacity; ++i) src[i] = Byte(i * 73);
        for (size_t n = 1; n <= 65; ++n) {
            run(n, {{Op::invert}});
            run(n, {{Op::invert}, {Op::greater, type == DType::u8 ? 127.75 : 0.5}, {Op::invert}});
        }
        for (double t : {-inf, -0.1, -0.0, 0.999, 1.0, 127.5, 128.0, 254.99, 255.0, inf, nan}) {
            run(capacity, {{Op::greater, t}, {Op::invert}, {Op::greater, 0}});
            run(capacity, {{Op::invert}, {Op::greater, t}});
            run(capacity, {{Op::invert}, {Op::greater, t}, {Op::invert}});
        }
        run(capacity, {{Op::invert}, {Op::invert}});
        run(capacity, {{Op::greater, 0.5}, {Op::greater, -1}, {Op::invert}});
    } else {
        using L = std::numeric_limits<T>;
        const T payload = sizeof(T) == 4 ? T(std::bit_cast<float>(UINT32_C(0xffc12345)))
                                         : T(std::bit_cast<double>(UINT64_C(0xfff8123456789abc)));
        const T special[] = {T(-0.0), 0, 1, -1, 3, T(1) + L::epsilon(), T(1) - L::epsilon()/2,
                             L::denorm_min(), -L::denorm_min(), L::min(), -L::min(), L::max(),
                             -L::max(), L::infinity(), -L::infinity(), payload, L::quiet_NaN()};
        for (size_t i = 0; i < capacity; ++i)
            src[i] = i % 3 ? special[i % std::size(special)] : T(double(i % 83) / 37 - 0.75);
        for (auto n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 58, 63, 64, 65, 257}) {
            run(n, {{Op::scale, 1.5}, {Op::add, -0.25}, {Op::clamp}, {Op::invert}});
            run(n, {{Op::scale, 1 + 0x1p-24}, {Op::add, -0.125}, {Op::clamp}, {Op::invert}});
            run(n, {{Op::invert}, {Op::scale, 1.125}, {Op::add, -0.75}, {Op::greater, 0.375},
                    {Op::invert}, {Op::greater, 0.75}});
        }
        run(capacity, {{Op::clamp}});
        run(capacity, {{Op::invert}, {Op::invert}});
        run(capacity, {{Op::scale, 1 + 0x1p-24}}); // Literal must not be narrowed first.
        run(capacity, {{Op::add, -(1 + 0x1p-30)}, {Op::scale, 0x1p30}});
        run(capacity, {{Op::scale, 0x1p-130}, {Op::add, 0x1p-145}});
        run(capacity, {{Op::scale, 1.5}, {Op::add, -0.25}, {Op::greater, 0.5}, {Op::invert}});
        run(capacity, {{Op::scale, 1.0 - L::epsilon()}, {Op::add, -1}}); // Not FMA.
        run(capacity, {{Op::scale, 0.5}, {Op::add, -0.0}, {Op::scale, 2}});
        run(capacity, {{Op::add, 0x1p24}, {Op::add, -0x1p24}});
        run(capacity, {{Op::scale, inf}});
        run(8, {{Op::add, nan}});
        for (double t : {-inf, -0.0, std::nextafter(1.0, 0.0), 1.0, inf, nan})
            run(capacity, {{Op::greater, t}});
    }
}

void large_byte_mask() {
    constexpr size_t n = 8*1024*1024 + 13;
    auto input = std::make_unique_for_overwrite<Byte[]>(n);
    auto output = std::make_unique_for_overwrite<Byte[]>(n+2);
    // Keep page-separated streams distinguishable, not just individual lanes.
    for (size_t i = 0; i < n; ++i) input[i] = Byte(i*73 + (i >> 8) + (i >> 17));
    output[0] = output[n+1] = 91;
    const View source{input.get(), 1, n, 1, DType::u8};
    auto* dst = output.get()+1;
    const Transform ops[]{{Op::invert}, {Op::greater, 126.75}};
    require(vector_pointwise(source, ops, dst), "large disjoint byte mask rejected");
    require(output[0] == 91 && output[n+1] == 91, "byte mask overran a partial cache line");
    for (size_t i = 0; i < n; ++i)
        require(dst[i] == (255-input[i] > 126), "wrong byte mask across a cache-line boundary");

    // The raw invert shares the disjoint streaming stores. Exercise the
    // transition to streaming, both sides of its split, and sub-line tails.
    const Transform invert[]{{Op::invert}};
    for (size_t count : {size_t(2*1024*1024-1), size_t(2*1024*1024), size_t(2*1024*1024+33)}) {
        output[count+1] = 91;
        const View part{input.get()+3, 1, count, 1, DType::u8};
        require(vector_pointwise(part, invert, dst), "large byte invert rejected");
        for (size_t i = 0; i < count; ++i)
            require(dst[i] == Byte(~input[i+3]), "wrong byte at an unaligned stream split");
        require(output[0] == 91 && output[count+1] == 91, "byte stream overran a partial cache line");
    }

    // Reuse the unaligned output for the complement, then invert it in place.
    // A gap leaves the old result; processing a boundary twice undoes the flip.
    ImageEngine engine;
    const Transform complement[]{{Op::greater, 128.5}};
    engine.run_into(source, complement, dst);
    for (size_t i = 0; i < n; ++i)
        require(dst[i] == (input[i] > 128), "missed byte in a partitioned mask");
    const Transform flip[]{{Op::invert}};
    engine.run_inplace({dst, 1, n, 1, DType::boolean}, flip, dst);
    for (size_t i = 0; i < n; ++i)
        require(dst[i] == (input[i] <= 128), "wrong in-place mask at a worker boundary");
    require(output[0] == 91 && output[n+1] == 91, "partitioned mask wrote outside its destination");
}

void skipped_lanes() {
    if (ImageEngine::cuda_requested()) return;
    constexpr size_t n = 129;
    std::array<float, 2*n-1> src;
    std::array<float, n+2> dst;
    const auto signaling = UINT32_C(0x7f800123);
    for (size_t i = 0; i < src.size(); ++i) {
        if (i%2) std::memcpy(&src[i], &signaling, sizeof(float));
        else src[i] = float(i)/256;
    }
    const Transform ops[]{{Op::scale, 1.5}, {Op::add, -0.25}, {Op::clamp}, {Op::invert}};
    ImageEngine engine;
    for (auto sign : {-1, 1}) {
        dst.fill(91);
        const std::ptrdiff_t pitch[]{sign*2*std::ptrdiff_t(sizeof(float))};
        const View view{sign > 0 ? src.data() : &src.back(), 1, n, 1, DType::f32, 1};
        std::feclearexcept(FE_ALL_EXCEPT);
        DenseUnary::run_strided(engine, view, ops, pitch, dst.data()+1);
        require(!std::fetestexcept(FE_INVALID), "strided arithmetic touched a skipped signaling NaN");
        require(dst.front() == 91 && dst.back() == 91, "strided arithmetic overran output");
        for (size_t i = 0; i < n; ++i)
            require(dst[i+1] == scalar(src[2*(sign > 0 ? i : n-1-i)], DType::f32, ops), "wrong strided lane");
    }
}

void mask_bands() {
    // Odd crops exercise a real top and bottom halo as well as the
    // reflected frame edges. Derive thresholds from separately rounded
    // axis results, not the grouped magnitude implementation.
    constexpr size_t h = 19;
    for (size_t w : {9u, 16u, 25u, 47u, 96u}) {
        const size_t n = h*w;
        auto src = std::make_unique_for_overwrite<float[]>(n);
        auto dx = std::make_unique_for_overwrite<float[]>(n);
        auto dy = std::make_unique_for_overwrite<float[]>(n);
        auto a = std::make_unique_for_overwrite<Byte[]>(n+2);
        auto b = std::make_unique_for_overwrite<Byte[]>(n+2);
        for (size_t i = 0; i < n; ++i) src[i] = float((i*83+i/7)%521)/521;
        src[3*w+2] = std::numeric_limits<float>::quiet_NaN();
        src[16*w-1] = std::numeric_limits<float>::infinity();
        using slimcv::EdgeFilter;
        const auto reference = [&](EdgeFilter filter) {
            slimcv::gradient_into(src.get(), dx.get(), h, w, filter, 1);
            slimcv::gradient_into(src.get(), dy.get(), h, w, filter, 0);
            auto values = std::make_unique_for_overwrite<float[]>(n);
            for (size_t i = 0; i < n; ++i)
                values[i] = std::sqrt(dx[i]*dx[i] + dy[i]*dy[i])/float(std::sqrt(2.0));
            return values;
        };
        const auto x = reference(EdgeFilter::sobel), y = reference(EdgeFilter::prewitt);
        const double t = x[8*w+3], u = std::nextafter(double(y[9*w+5]), -1.);
        for (size_t first : {0u, 1u}) {
            const auto last = first ? h-3 : h;
            const auto count = (last-first)*w;
            const auto check = [&](const Byte* out, const float* expected, double threshold) {
                require(out[0] == 91 && out[count+1] == 91, "gradient mask wrote outside its crop");
                for (size_t i = 0; i < count; ++i)
                    require(out[i+1] == (expected[first*w+i] > threshold), "wrong row, halo or strict threshold in mask");
            };
            std::fill_n(a.get(), n+2, 91);
            std::fill_n(b.get(), n+2, 91);
            slimcv::detail::gradient_greater_into(src.get(), a.get()+1, h, w, first, last, EdgeFilter::sobel, t);
            check(a.get(), x.get(), t);
            std::fill_n(a.get(), n+2, 91);
            // Force a scalar/row prologue before the paired crop. Both
            // output origins must advance when the grouped loop takes over.
            if (first) std::feclearexcept(FE_ALL_EXCEPT);
            slimcv::detail::gradient_masks_into(src.get(), h, w, first, last, 0, w,
                {a.get()+1, EdgeFilter::sobel, t}, {b.get()+1, EdgeFilter::prewitt, u});
            check(a.get(), x.get(), t);
            check(b.get(), y.get(), u);

            std::fill_n(a.get(), n+2, 91);
            std::fill_n(b.get(), n+2, 91);
            slimcv::detail::gradient_masks_into(src.get(), h, w, first, last, 1, w-1,
                {a.get()+1, EdgeFilter::sobel, t}, {b.get()+1, EdgeFilter::prewitt, u});
            for (size_t i = 0; i < count; ++i) {
                const bool border = i%w == 0 || i%w == w-1;
                require(a[i+1] == (border ? 91 : int(x[first*w+i] > t)) &&
                        b[i+1] == (border ? 91 : int(y[first*w+i] > u)), "paired mask escaped its column crop");
            }
        }
    }
}

void native_clamp_exceptions() {
    std::array<float, 65> input;
    input.fill(-0.0f);
    input.front() = -1;
    input.back() = 2;
    // Keep a signaling payload in the last full vector, not the masked tail.
    const std::uint32_t signaling = UINT32_C(0x7f800123);
    std::memcpy(&input[63], &signaling, sizeof(signaling));
    const Transform ops[] = {{Op::clamp}};
    std::feclearexcept(FE_ALL_EXCEPT);
    require(vector_pointwise({input.data(), 1, input.size(), 1, DType::f32}, ops, input.data()),
            "in-place float clamp rejected");
    require(std::fetestexcept(FE_INVALID) != 0, "clamp missed signaling NaN");
    require(std::bit_cast<std::uint32_t>(input[63]) == signaling, "clamp quieted signaling NaN");
    require(input.front() == 0 && input.back() == 1 && std::signbit(input[62]), "wrong clamp boundary or zero sign");
    std::feclearexcept(FE_ALL_EXCEPT);
}

template<class T>
void constant_mask_exceptions(DType type) {
    std::array<T, 33> input;
    input.fill(T(1));
    const View view{input.data(), 1, input.size(), 1, type};
    const auto run = [&](double scale, double threshold, int flags, Byte expected) {
        const Transform ops[] = {{Op::scale, scale}, {Op::greater, 0}, {Op::greater, threshold}};
        std::array<Byte, 33> output;
        output.fill(99);
        require(std::feclearexcept(FE_ALL_EXCEPT) == 0, "could not clear FP flags");
        require(vector_pointwise(view, ops, output.data()), "constant mask rejected");
        require(std::fetestexcept(FE_INVALID | FE_OVERFLOW) == flags, "wrong constant-mask FP effects");
        require(std::all_of(output.begin(), output.end(), [=](Byte b) { return b == expected; }),
                "wrong constant mask");
    };
    constexpr auto inf = std::numeric_limits<double>::infinity();
    run(inf, 1, 0, 0); // Padding must not evaluate 0 * infinity.
    input.front() = 0;
    run(inf, 1, FE_INVALID, 0);
    input.front() = 1;
    input.back() = std::numeric_limits<T>::max();
    run(2, -1, FE_OVERFLOW, 1); // The only exceptional lane is in the tail.
    input.fill(T(0));
    run(std::numeric_limits<double>::max(), 1, 0, 0); // Probing the parameter must not overflow.
    // MSVC can quiet numeric_limits<float>::signaling_NaN() during constant folding.
    // Set the low payload bit on infinity without materializing an FP constant.
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    const Bits signaling = std::bit_cast<Bits>(std::numeric_limits<T>::infinity()) | Bits{1};
    std::memcpy(&input.back(), &signaling, sizeof(T));
    const Transform compare[] = {{Op::greater, 0}, {Op::greater, -1}};
    std::array<Byte, 33> output{};
    std::feclearexcept(FE_ALL_EXCEPT);
    require(vector_pointwise(view, compare, output.data()), "constant comparison rejected");
    require(std::fetestexcept(FE_INVALID) != 0, "constant suffix skipped a signaling comparison");
    require(std::all_of(output.begin(), output.end(), [](Byte b) { return b == 1; }), "wrong comparison mask");
    std::feclearexcept(FE_ALL_EXCEPT);
}

void dense_invert(bool scalar_only) {
    if (ImageEngine::cuda_requested() || !resource::standard_fp()) return;
    ImageEngine engine;
    std::array<Byte, 33> src{}, dst{};
    for (size_t i = 0; i < src.size(); ++i) src[i] = Byte(i * 73);
    const Transform invert{Op::invert};
    const auto run = [&](DType type) {
        src.back() = src.back() ? 0 : 255;
        DenseUnary::run(engine, {src.data(), 1, src.size(), 1, type}, invert, dst.data());
        for (size_t i = 0; i < src.size(); ++i)
            require(dst[i] == (type == DType::boolean ? !src[i] : 255 - src[i]), "wrong dense invert");
    };
    for (auto type : {DType::u8, DType::boolean}) {
        for (int i = 0; i < 5; ++i) run(type);
        require(engine.explain().find(" samples=4 ") != std::string::npos, "dense invert timings crossed dtypes");
    }
    if (!scalar_only) {
        // A warm Boolean operation must still follow the pointwise setting.
#ifdef _MSC_VER
        require(_putenv_s("SLIMCV_DISABLE_SIMD", "1") == 0, "cannot disable SIMD");
#else
        require(setenv("SLIMCV_DISABLE_SIMD", "1", 1) == 0, "cannot disable SIMD");
#endif
        run(DType::boolean);
        const auto scalar = engine.explain();
#ifdef _MSC_VER
        require(_putenv_s("SLIMCV_DISABLE_SIMD", "") == 0, "cannot restore SIMD");
#else
        require(unsetenv("SLIMCV_DISABLE_SIMD") == 0, "cannot restore SIMD");
#endif
        require(scalar.find(" simd=scalar ") != std::string::npos && scalar.find(" samples=1 ") != std::string::npos,
                "dense repeat ignored SIMD change");
        run(DType::boolean);
        require(engine.explain().find(" samples=5 ") != std::string::npos, "lost warm SIMD timing");
    }
    run(DType::u8);
    require(engine.explain().find(" samples=5 ") != std::string::npos, "lost numeric invert timing");

    std::array<float, 17> data{}, result{};
    data.fill(0x1p-26f);
    const auto submit = [&] {
        DenseUnary::run(engine, {data.data(), 1, data.size(), 1, DType::f32}, invert, result.data());
    };
    for (int i = 0; i < 5; ++i) submit();
    require(result.back() == 1, "wrong nearest invert");
    require(std::fesetround(FE_DOWNWARD) == 0, "cannot switch rounding");
    submit();
    require(std::fesetround(FE_TONEAREST) == 0, "cannot restore rounding");
    require(result.front() == 0x1.fffffep-1f && result.back() == result.front() &&
            engine.explain().find(" samples=1 ") != std::string::npos, "dense repeat ignored FP controls");
    submit();
    require(result.back() == 1 && engine.explain().find(" samples=5 ") != std::string::npos,
            "dense repeat missed restoration of FP controls");
}

void rejections(bool scalar_only) {
    alignas(64) std::array<double, 128> storage;
    storage.fill(42.25);
    const auto initial = storage;
    auto* src = storage.data() + 8;
    auto* dst = storage.data() + 64;
    const View image{src, 3, 13, 1, DType::f64};
    const auto reject = [&](View input, std::initializer_list<Transform> ops, void* target) {
        require(!vector_pointwise(input, {ops.begin(), ops.size()}, target), "invalid SIMD request accepted");
        require(storage == initial, "SIMD rejection modified a buffer");
    };
    reject(image, {}, dst);
    reject(image, {{Op::scale, 2}, {Op::sobel}}, dst);
    reject(image, {{Op::invert}, {Op::cast_f32}}, dst);
    reject(image, {{Op::greater, 0}, {Op::greater, -1}, {Op::add, 1}}, dst);
    reject(image, {{Op::invert}, {static_cast<Op>(999)}}, src);
    reject(image, {{Op::invert}, {Op::scale, 2, slimcv::Border::nearest, 4, GaussianPrecision::fast}}, dst);
    reject(image, {{Op::invert, 0, slimcv::Border::nearest, 4, static_cast<GaussianPrecision>(999)}}, src);
    reject(image, {{Op::greater, 0}}, src);
    reject(image, {{Op::greater, 0}}, reinterpret_cast<Byte*>(src) - 1);
    reject(image, {{Op::greater, 0}}, src + 1);
    reject(image, {{Op::invert}}, src + 1);
    reject(image, {{Op::invert}}, src - 1);
    reject(image, {{Op::invert}}, reinterpret_cast<Byte*>(dst) + 1);
    reject(image, {{Op::invert}}, nullptr);
    reject({nullptr, 1, 4, 1, DType::f64}, {{Op::invert}}, dst);
    reject({reinterpret_cast<Byte*>(src) + 1, 1, 4, 1, DType::f64}, {{Op::invert}}, dst);
    reject({src, 1, 4, 1, static_cast<DType>(999)}, {{Op::invert}}, dst);
    reject({src, 1, 17, 1, DType::u8}, {{Op::greater, 300}}, src);
    reject({src, 1, 17, 1, DType::u8}, {{Op::scale, 1}}, dst);
    reject({src, 1, 17, 1, DType::boolean}, {{Op::invert}, {Op::clamp}}, dst);
    reject({src, 1, 4, 3, DType::f64}, {{Op::invert}}, dst);
    reject({src, 0, 3, 1, DType::f64}, {{Op::invert}}, dst);
    reject({src, std::numeric_limits<size_t>::max(), 2, 1, DType::f64}, {{Op::invert}}, dst);
    if (scalar_only) {
        reject(image, {{Op::scale, 2}, {Op::add, 0.5}}, dst);
        reject(image, {{Op::invert}}, src);
        reject({src, 1, 17, 1, DType::u8}, {{Op::greater, -1}}, dst);
    }
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view backend = slimcv::pipeline::backend::vector_backend();
    std::printf("vector_backend=%s\n", backend.data());
    require(argc == 1 || (argc == 2 && backend == argv[1]), "required SIMD backend not selected");
    require(backend == "avx512" || backend == "avx2" || backend == "neon" || backend == "scalar",
            "unknown SIMD backend");
#if defined(SLIMCV_AVX2)
    if (slimcv::has_avx2())
        require(backend == "avx2" || backend == "avx512", "available x86 SIMD backend not selected");
#endif
    rejections(backend == "scalar");
    dense_invert(backend == "scalar");
    skipped_lanes();
    mask_bands();
    if (backend != "scalar") {
        exercise<float>(DType::f32);
        exercise<double>(DType::f64);
        native_clamp_exceptions();
        constant_mask_exceptions<float>(DType::f32);
        constant_mask_exceptions<double>(DType::f64);
        exercise<Byte>(DType::u8);
        large_byte_mask();
        exercise<Byte>(DType::boolean);
    }
}
