#include "slimcv/pipeline_image.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/integral.hpp"
#include "slimcv/pipeline_cost.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/pipeline_vector.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/worker_scope.hpp"
#include "checked_math.hpp"
#include "execution.hpp"
#include "gaussian_volume.hpp"
#include "gradient_nd_detail.hpp"
#include "image_fused.hpp"
#include "image_gaussian.hpp"
#include "image_validation.hpp"
#include "pipeline_cost_detail.hpp"
#include "pipeline_dense.hpp"
#include "pipeline_fast_gaussian.hpp"
#include "pipeline_fp.hpp"
#include "pipeline_gaussian.hpp"
#include "pipeline_gpu_detail.hpp"
#include "pipeline_rgb_rows.hpp"
#include "simd_environment.hpp"
#ifdef SLIMCV_AVX2
#include "simd.hpp"
#include "simd_small_edge_avx2.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace slimcv::pipeline {
namespace {
using std::size_t;
using std::byte;
using U8 = std::uint8_t;
using Ops = std::span<const Transform>;
using Branches = std::span<const Ops>;
using Outputs = std::span<void* const>;
using Shape = std::array<size_t, 4>;
using backend::vector_detail::FastGaussian;
constexpr auto byte_limit = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr size_t retained_bytes = 8 * 1024 * 1024;
constexpr size_t shared_budget = 4 * retained_bytes;
constexpr size_t min_tuned_pixels = 16384;
constexpr size_t small_cache = 256*1024, recent_limit = 12;
using Clock = std::chrono::steady_clock;

size_t team_budget(size_t cache, int limit) {
    return std::clamp(cache * std::min(size_t(limit), size_t{64}) * 2, retained_bytes, shared_budget);
}

size_t item_size(DType type) {
    switch (type) {
    case DType::boolean:
    case DType::u8: return 1;
    case DType::f32: return sizeof(float);
    case DType::f64: return sizeof(double);
    }
    throw std::invalid_argument("invalid image dtype");
}

size_t pixel_size(const View& v) { return v.channels * item_size(v.dtype); }
size_t bytes(const View& v) { return v.height * v.width * pixel_size(v); }

bool overlaps(const View& a, const View& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
    return x <= y ? y-x < bytes(a) : x-y < bytes(b);
}

template<class T> bool overlaps(const View& target, std::span<T> descriptors) {
    return !descriptors.empty() && overlaps(target, View{descriptors.data(), 1, descriptors.size_bytes(), 1, DType::u8});
}

void check_layout(const View& v) {
    if (!v.valid_shape()) throw std::invalid_argument("invalid or empty image shape");
    slimcv::detail::image_pixels(std::array{v.height, v.width}, v.channels);
    item_size(v.dtype);
}

void check_buffer(const View& v) {
    slimcv::detail::check_image_buffer(v.data, bytes(v), item_size(v.dtype));
}

void check_aux_buffers(const View& input, Branches branches, bool inplace = false) {
    const auto pixels = input.height * input.width;
    for (const auto ops : branches) {
        for (const auto& t : ops) {
            if (t.op == Op::remap) {
                if (!t.aux_a || !t.aux_b)
                    throw std::invalid_argument("remap requires nonnull map_y and map_x");
                const auto elem = item_size(t.aux_dtype);
                slimcv::detail::check_image_buffer(t.aux_a, pixels * elem, elem);
                slimcv::detail::check_image_buffer(t.aux_b, pixels * elem, elem);
            } else if (t.op == Op::binary_pointwise) {
                if (!t.aux_a)
                    throw std::invalid_argument("binary_pointwise requires a nonnull secondary operand");
                const auto elem = item_size(t.aux_dtype);
                if (!inplace || t.aux_a != input.data)
                    slimcv::detail::check_image_buffer(t.aux_a, pixels * elem, elem);
            }
        }
    }
}

void check_target(const View& input, const View& target, Branches branches, Outputs outputs) {
    check_buffer(target);
    if (overlaps(input, target)) throw std::invalid_argument("image output must not overlap the input");
    if (overlaps(target, outputs) || overlaps(target, branches) ||
        std::any_of(branches.begin(), branches.end(), [&](Ops ops) { return overlaps(target, ops); }))
        throw std::invalid_argument("image output must not overwrite execution descriptors");
    for (const auto ops : branches) {
        for (const auto& t : ops) {
            if (t.op == Op::remap) {
                const View my{t.aux_a, input.height, input.width, 1, t.aux_dtype};
                const View mx{t.aux_b, input.height, input.width, 1, t.aux_dtype};
                if (overlaps(my, target) || overlaps(mx, target))
                    throw std::invalid_argument("image output must not overlap remap coordinates");
            } else if (t.op == Op::binary_pointwise) {
                const View aux{t.aux_a, input.height, input.width, 1, t.aux_dtype};
                if (overlaps(aux, target))
                    throw std::invalid_argument("image output must not overlap secondary operand");
            }
        }
    }
}

bool gradient(Op op) {
    return op == Op::sobel || op == Op::prewitt || op == Op::scharr;
}

bool is_whole_op(Op op) {
    return op == Op::iir_gaussian || op == Op::remap || op == Op::parabolic_envelope || op == Op::integral;
}

EdgeFilter edge_filter(Op op) {
    return op == Op::sobel ? EdgeFilter::sobel : op == Op::prewitt ? EdgeFilter::prewitt : EdgeFilter::scharr;
}

PixelType pixel_type(DType type) {
    switch (type) {
    case DType::u8: return PixelType::uint8;
    case DType::f32: return PixelType::float32;
    case DType::f64: return PixelType::float64;
    case DType::boolean: return PixelType::boolean;
    }
    throw std::invalid_argument("invalid image dtype");
}

OperatorInfo describe_op(const Transform& op) noexcept {
    if (!op.valid_precision()) return {};
    using P = Precision;
    auto native = [](Family family, double ops, double bytes, size_t halo = 0,
                     P precision = P::preserve, bool inplace = false,
                     Layout layout = Layout::preserve, bool tileable = true) {
        return OperatorInfo{family, ops, bytes, tileable, inplace, halo, Effect::pure, layout,
                            precision, ir::policy(family).schedule};
    };
    switch (op.op) {
    case Op::box_filter: {
        ir::Environment env;
        if (!env.held) return {};
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            !std::isfinite(op.parameter) || op.parameter < 0.0 || op.parameter > 100000.0)
            return {};
        const auto r = static_cast<size_t>(std::floor(op.parameter));
        return native(Family::separable, 8.0, 16.0, r, P::normalized, false, Layout::preserve, true);
    }
    case Op::iir_gaussian: {
        ir::Environment env;
        if (!env.held) return {};
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            !std::isfinite(op.parameter) || op.parameter < 0.0)
            return {};
        return native(Family::separable, 28.0, 16.0, 0, P::normalized, false, Layout::preserve, false);
    }
    case Op::remap:
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            (op.aux_dtype != DType::f32 && op.aux_dtype != DType::f64) ||
            op.aux_order < 0 || op.aux_order > 6)
            return {};
        return native(Family::geometric, 22.0, 20.0, 0, P::preserve, false, Layout::resampled, false);
    case Op::parabolic_envelope: {
        ir::Environment env;
        if (!env.held) return {};
        if (!std::isfinite(op.parameter) || op.parameter < 0.0)
            return {};
        return native(Family::separable, 20.0, 16.0, 0, P::preserve, false, Layout::preserve, false);
    }
    case Op::integral:
        return native(Family::separable, 4.0, 16.0, 0, P::f64, false, Layout::preserve, false);
    case Op::binary_pointwise:
        return native(Family::pointwise, 2.0, 12.0, 0,
                      op.aux_dtype == DType::f64 ? P::f64 : P::preserve, true, Layout::preserve, true);
    default:
        return describe(op);
    }
}

size_t unary_radius(const Transform& t) {
    if (t.op == Op::gaussian) return slimcv::detail::image_gaussian_radius(t.parameter, t.border, t.truncate);
    if (t.op == Op::box_filter) return static_cast<size_t>(std::floor(t.parameter));
    return size_t(gradient(t.op));
}

// Both layout-only propagation and executable lowering walk this same type system.
size_t advance_layout(View& v, const Transform& t, bool inplace) {
    if (!t.valid_precision()) throw std::invalid_argument("invalid Gaussian precision for image transform");
    if (t.precision == GaussianPrecision::fast && (v.rank() != 2 || v.dtype != DType::f32))
        throw std::invalid_argument("fast Gaussian requires a 2D float32 image");
    if (v.channels != (t.op == Op::rgb2gray ? 3u : 1u))
        throw std::invalid_argument("rgb2gray requires three channels; other transforms require one");
    const auto in = v.dtype;
    if (in == DType::boolean && t.op != Op::greater && t.op != Op::invert &&
        t.op != Op::integral && t.op != Op::remap)
        throw std::invalid_argument("boolean images support only greater, invert, integral and remap");
    size_t radius = 0;
    switch (t.op) {
    case Op::rgb2gray:
    case Op::gaussian:
    case Op::sobel:
    case Op::prewitt:
    case Op::scharr:
        if (in == DType::u8) v.dtype = DType::f64;
        radius = unary_radius(t);
        break;
    case Op::box_filter:
        if (t.border != Border::nearest && t.border != Border::reflect)
            throw std::invalid_argument("box_filter border must be nearest or reflect");
        if (!std::isfinite(t.parameter) || t.parameter < 0.0 || t.parameter > 100000.0)
            throw std::invalid_argument("box_filter radius must be finite and in [0, 100000]");
        if (in == DType::u8) v.dtype = DType::f64;
        radius = static_cast<size_t>(std::floor(t.parameter));
        break;
    case Op::iir_gaussian:
        if (t.border != Border::nearest && t.border != Border::reflect)
            throw std::invalid_argument("iir_gaussian border must be nearest or reflect");
        if (!std::isfinite(t.parameter) || t.parameter < 0.0)
            throw std::invalid_argument("iir_gaussian sigma must be finite and non-negative");
        if (in == DType::u8) v.dtype = DType::f64;
        break;
    case Op::remap:
        if (v.rank() != 2)
            throw std::invalid_argument("remap requires a 2D image");
        if (t.border != Border::nearest && t.border != Border::reflect)
            throw std::invalid_argument("remap border must be nearest or reflect");
        if (t.aux_dtype != DType::f32 && t.aux_dtype != DType::f64)
            throw std::invalid_argument("remap coordinates require float32 or float64 dtype");
        if (t.aux_order < 0 || t.aux_order > 6)
            throw std::invalid_argument("remap order must be in [0, 6]");
        break;
    case Op::parabolic_envelope:
        if (!std::isfinite(t.parameter) || t.parameter < 0.0)
            throw std::invalid_argument("parabolic_envelope scale must be finite and non-negative");
        if (in == DType::u8) v.dtype = DType::f64;
        break;
    case Op::integral:
        v.dtype = DType::f64;
        break;
    case Op::binary_pointwise:
        if (static_cast<int>(t.binary_op) < 0 || static_cast<int>(t.binary_op) > 4)
            throw std::invalid_argument("invalid binary_pointwise operator");
        item_size(t.aux_dtype);
        if (in == DType::u8 || (in == DType::f32 && t.aux_dtype == DType::f64))
            v.dtype = DType::f64;
        break;
    case Op::cast_f32: v.dtype = DType::f32; break;
    case Op::cast_f64: v.dtype = DType::f64; break;
    case Op::scale:
    case Op::add:
    case Op::clamp:
        if (in != DType::f32 && in != DType::f64)
            throw std::invalid_argument("scale, add and clamp require floating-point images");
        break;
    case Op::greater: v.dtype = DType::boolean; break;
    case Op::invert: break;
    default: throw std::invalid_argument("invalid image transform");
    }
    if (inplace && (v.dtype != in || v.channels != 1 || radius ||
                    t.op == Op::gaussian || t.op == Op::box_filter || is_whole_op(t.op)))
        throw std::invalid_argument("in-place execution requires layout-preserving pointwise transforms");
    v.channels = 1;
    return radius;
}

std::uint64_t bits(double x) { return std::bit_cast<std::uint64_t>(x); }

bool same_op(const Transform& a, const Transform& b) {
    return a.op == b.op && a.border == b.border && bits(a.parameter) == bits(b.parameter)
        && bits(a.truncate) == bits(b.truncate) && a.precision == b.precision
        && a.binary_op == b.binary_op && a.aux_a == b.aux_a && a.aux_b == b.aux_b
        && a.aux_dtype == b.aux_dtype && a.aux_order == b.aux_order
        && bits(a.aux_cval) == bits(b.aux_cval);
}

enum GaussianMode : unsigned { precise_mode = 1, fast_mode = 2 };
unsigned gaussian_mode(const Transform& t) {
    if (t.op != Op::gaussian) return 0;
    return t.precision == GaussianPrecision::fast ? fast_mode : precise_mode;
}

bool same_layout(const View& a, const View& b) {
    // On validated layouts only ranks above two need a prefix comparison.
    return a.rank() == b.rank() && a.height == b.height && a.width == b.width &&
           (a.rank() <= 2 || a.leading == b.leading) && a.channels == b.channels && a.dtype == b.dtype;
}

bool identity(const Transform& t, DType in, size_t rank, size_t radius) {
    // Fast and ND zero-radius passes copy floating input verbatim. The
    // precise 2D SDK still multiplies by one, which can quiet signaling NaNs.
    return (t.op == Op::cast_f32 && in == DType::f32) || (t.op == Op::cast_f64 && in == DType::f64) ||
           (t.op == Op::box_filter && !radius && in != DType::u8) ||
           (t.op == Op::gaussian && !radius && in != DType::u8 && (rank != 2 || t.precision == GaussianPrecision::fast));
}

bool sdk_pointwise(Op op, DType input) {
    return op == Op::rgb2gray || (op == Op::invert && input != DType::boolean);
}

// A standalone, disjoint numeric invert uses the same SDK dispatch as RGB.
// Boolean invert must instead normalize every nonzero byte to true.
bool sdk_only(Op op, DType input) {
    return gradient(op) || op == Op::gaussian || sdk_pointwise(op, input);
}

std::string_view sdk_backend([[maybe_unused]] bool avx) {
#ifdef __wasm_simd128__
    return "wasm128";
#else
    return avx ? "avx2" : "scalar";
#endif
}

// One stage is either a native neighborhood kernel or an entire pointwise
// expression. Retain the typed expression boundaries, not intermediate arrays.
struct Action {
    Op op;
    DType input;
    double parameter;
    DType output = DType::f64;
    BinaryOp binary_op = BinaryOp::sub;
    const void* aux_a = nullptr;
    DType aux_dtype = DType::f64;
};
struct Stage {
    size_t first, end, pc, stop;
    DType input, output;
    size_t pixel_in, pixel_out, radius, halo;
    bool cropped; // SDK can write just the rows needed by its consumer
    bool uniform = false, factored = false; // eligible ND lowerings, not data-dependent decisions
    bool whole = false, has_binary = false;

    bool direct(bool whole_frame, bool full_width) const {
        return whole_frame || (!radius && !whole) || (cropped && full_width);
    }
    bool use_rows(bool cached) const { return cropped && (cached || output == DType::boolean); }
};
struct Chain {
    std::vector<Transform> ops;
    std::vector<Action> code;
    std::vector<Stage> stages;
    View output;
    size_t halo = 0;
    bool whole_frame = false, has_binary = false;

    size_t downstream(size_t i) const { return i+1 < stages.size() ? stages[i+1].halo : 0; }

    Chain(View v, Ops transforms, bool inplace, bool mask) : ops(transforms.begin(), transforms.end()), output(v) {
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto& t = ops[i];
            const auto in = output.dtype;
            const auto pixel_in = pixel_size(output);
            const auto radius = advance_layout(output, t, inplace);
            if (identity(t, in, output.rank(), radius)) continue;
            const bool whole = is_whole_op(t.op);
            whole_frame |= whole;
            has_binary |= (t.op == Op::binary_pointwise);
            // Compare the rounded gradient at the SDK store, without writing
            // and rereading a floating plane. Byte gradients have distinct scaling.
            const bool compare = mask && i+1 == ops.size() && t.op == Op::greater && !stages.empty() &&
                                 stages.back().input != DType::u8 && gradient(ops[stages.back().first].op);
            const bool separate = radius || whole;
            if (separate || stages.empty() || ((stages.back().radius || stages.back().whole) && !compare)) {
                stages.push_back({i, i+1, code.size(), code.size(), in, output.dtype,
                                  pixel_in, pixel_size(output), radius, 0,
                                  v.rank() == 2 && radius && t.op == Op::gaussian,
                                  false, false, whole, false});
            }
            if (!separate) {
                // The interleaved RGB read is lowered into the load itself.
                if (t.op != Op::rgb2gray && !compare)
                    code.push_back({t.op, in, t.parameter, output.dtype, t.binary_op, t.aux_a, t.aux_dtype});
                auto& s = stages.back();
                if (compare) s.cropped = true;
                s.has_binary |= (t.op == Op::binary_pointwise);
                s.end = i+1;
                s.stop = code.size();
                s.output = output.dtype;
                s.pixel_out = pixel_size(output);
            }
        }
        const auto shape = v.shape();
        const auto longest = *std::max_element(shape.begin(), shape.end());
        for (auto it = stages.rbegin(); it != stages.rend(); ++it) {
            halo = std::min(longest, halo + it->radius);
            it->halo = halo;
        }
    }
};

double read_aux_scalar(const void* data, DType dtype, size_t index) {
    switch (dtype) {
    case DType::u8: return static_cast<double>(static_cast<const U8*>(data)[index]);
    case DType::f32: return static_cast<double>(static_cast<const float*>(data)[index]);
    case DType::f64: return static_cast<const double*>(data)[index];
    case DType::boolean: return static_cast<double>(static_cast<const U8*>(data)[index] != 0);
    }
    return 0.0;
}

double apply_binary_scalar(BinaryOp op, double a, double b) {
    switch (op) {
    case BinaryOp::sub: return a - b;
    case BinaryOp::mul: return a * b;
    case BinaryOp::div: return a / b;
    case BinaryOp::min:
        return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : (a < b ? a : b);
    case BinaryOp::max:
        return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : (a > b ? a : b);
    }
    return a;
}

// The accumulator is wide enough to represent every scalar input exactly.
// A float operation rounds *before* its consumer, including a subsequent cast.
template<size_t N> void evaluate(std::array<double, N>& values, std::span<const Action> code, size_t pixel_offset = 0) {
    for (const auto& a : code) {
        switch (a.op) {
        case Op::cast_f32:
            for (auto& x : values) x = static_cast<float>(x);
            break;
        case Op::cast_f64: break;
        case Op::scale:
        case Op::add:
            if (a.op == Op::scale) {
                for (auto& x : values) x *= a.parameter;
            } else {
                for (auto& x : values) x += a.parameter;
            }
            if (a.input == DType::f32)
                for (auto& x : values) x = static_cast<float>(x);
            break;
        case Op::clamp:
            for (auto& x : values) x = x < 0 ? 0 : x > 1 ? 1 : x;
            break;
        case Op::invert:
            if (a.input == DType::f32) {
                for (auto& x : values) x = 1.0f - static_cast<float>(x);
            } else {
                const double maximum = a.input == DType::u8 ? 255.0 : 1.0;
                for (auto& x : values) x = maximum - x;
            }
            break;
        case Op::greater:
            for (auto& x : values) x = x > a.parameter;
            break;
        case Op::gaussian: // radius zero still normalizes uint8
            if (a.input == DType::u8)
                for (auto& x : values) x *= 1.0 / 255.0;
            break;
        case Op::binary_pointwise:
            for (size_t j = 0; j < N; ++j) {
                double res = apply_binary_scalar(a.binary_op, values[j], read_aux_scalar(a.aux_a, a.aux_dtype, pixel_offset + j));
                if (a.output == DType::f32) res = static_cast<float>(res);
                values[j] = res;
            }
            break;
        default: throw std::logic_error("non-pointwise instruction in image expression");
        }
    }
}

template<class Value, size_t N, class Emit>
void expression(std::array<Value, N>& values, std::span<const Action> code, const Emit& emit, size_t pixel_offset = 0) {
    if constexpr (std::is_same_v<Value, float>) {
        // A clamp selects the original operand for unordered comparisons.
        // Even an exact float-to-double conversion quiets a signaling NaN.
        while (!code.empty() && code.front().op == Op::clamp) {
            for (auto& x : values) {
                if (x < 0.0f) x = 0.0f;
                else if (x > 1.0f) x = 1.0f;
            }
            code = code.subspan(1);
        }
        if (code.empty()) {
            emit(values);
            return;
        }
        std::array<double, N> wide;
        std::copy(values.begin(), values.end(), wide.begin());
        evaluate(wide, code, pixel_offset);
        emit(wide);
    } else {
        evaluate(values, code, pixel_offset);
        emit(values);
    }
}

// Portable lowering dispatches once per register block, including on hosts
// without a dedicated vector backend. Read the entire block before alias stores.
template<class Load, class Emit>
void scan_blocks(size_t n, Load load, const Emit& emit) {
    using Value = std::invoke_result_t<Load, size_t>;
    size_t i = 0;
    for (; i+8 <= n; i += 8) {
        std::array<Value, 8> values;
        for (size_t j = 0; j < values.size(); ++j) values[j] = load(i+j);
        emit(i, values);
    }
    for (; i < n; ++i) {
        std::array<Value, 1> value{load(i)};
        emit(i, value);
    }
}

template<class T, class Emit>
void scan(const T* src, size_t n, bool rgb, const Emit& emit) {
    using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
    if (!rgb) {
        scan_blocks(n, [&](size_t i) { return Out(src[i]); }, emit);
        return;
    }
    constexpr double scale = std::is_same_v<T, U8> ? 1.0/255.0 : 1.0;
    constexpr Out r = Out(0.2125*scale), g = Out(0.7154*scale), b = Out(0.0721*scale);
    scan_blocks(n, [&](size_t i) {
        return Out(src[3*i])*r + Out(src[3*i+1])*g + Out(src[3*i+2])*b;
    }, emit);
}

template<class Emit> void scan(const View& input, const Emit& emit) {
    const size_t n = input.height * input.width;
    const bool rgb = input.channels == 3;
    switch (input.dtype) {
    case DType::u8: scan(static_cast<const U8*>(input.data), n, rgb, emit); break;
    case DType::f32: scan(static_cast<const float*>(input.data), n, rgb, emit); break;
    case DType::f64: scan(static_cast<const double*>(input.data), n, rgb, emit); break;
    case DType::boolean: {
        const auto* src = static_cast<const U8*>(input.data);
        scan_blocks(n, [&](size_t i) { return double(src[i] != 0); }, emit);
        break;
    }
    }
}

template<class Value, size_t N>
void store(byte* dst, size_t i, DType type, const std::array<Value, N>& values) {
    const auto write = [&](auto* target) {
        using T = std::remove_pointer_t<decltype(target)>;
        for (size_t j = 0; j < N; ++j) target[i+j] = static_cast<T>(values[j]);
    };
    switch (type) {
    case DType::u8:
    case DType::boolean: write(reinterpret_cast<U8*>(dst)); break;
    case DType::f32: write(reinterpret_cast<float*>(dst)); break;
    case DType::f64: write(reinterpret_cast<double*>(dst)); break;
    }
}

template<class T> using NativeOutput = std::conditional_t<std::is_same_v<T, U8>, double, T>;

template<class In, class Out>
void box_filter_axis_into(const In* src, Out* dst, std::span<const size_t> shape, size_t axis,
                          size_t radius, Border border) {
    size_t total = 1;
    for (size_t d : shape) total *= d;
    const size_t len = shape[axis];
    size_t stride = 1;
    for (size_t d = axis + 1; d < shape.size(); ++d) stride *= shape[d];
    if (radius == 0 || len == 0) {
        for (size_t i = 0; i < total; ++i) dst[i] = static_cast<Out>(src[i]);
        return;
    }
    const size_t win = 2 * radius + 1;
    const double inv_win = 1.0 / static_cast<double>(win);
    const size_t outer = total / (len * stride);
    if (stride == 1) {
        std::vector<double> line(len + 2 * radius);
        for (size_t row = 0; row < outer; ++row) {
            const In* in_row = src + row * len;
            Out* out_row = dst + row * len;
            bool finite = true;
            for (size_t i = 0; i < len + 2 * radius; ++i) {
                const auto pos = std::ptrdiff_t(i) - std::ptrdiff_t(radius);
                const auto idx = size_t(pos) < len ? size_t(pos) : slimcv::detail::gaussian_boundary(pos, len, border);
                const double val = static_cast<double>(in_row[idx]);
                line[i] = val;
                if (!std::isfinite(val)) finite = false;
            }
            if (finite) {
                double sum = 0.0;
                for (size_t k = 0; k < win; ++k) sum += line[k];
                out_row[0] = static_cast<Out>(sum * inv_win);
                for (size_t x = 1; x < len; ++x) {
                    sum += line[x + win - 1] - line[x - 1];
                    out_row[x] = static_cast<Out>(sum * inv_win);
                }
            } else {
                for (size_t x = 0; x < len; ++x) {
                    double sum = 0.0;
                    for (size_t k = 0; k < win; ++k) sum += line[x + k];
                    out_row[x] = static_cast<Out>(sum * inv_win);
                }
            }
        }
        return;
    }
    constexpr size_t strip_cap = 256;
    const size_t strip_w = std::min(stride, strip_cap);
    std::vector<double> acc(strip_w);
    std::vector<size_t> map(len + 2 * radius);
    for (size_t i = 0; i < len + 2 * radius; ++i) {
        const auto pos = std::ptrdiff_t(i) - std::ptrdiff_t(radius);
        map[i] = size_t(pos) < len ? size_t(pos) : slimcv::detail::gaussian_boundary(pos, len, border);
    }
    for (size_t s = 0; s < outer; ++s) {
        const size_t base = s * len * stride;
        for (size_t x0 = 0; x0 < stride; x0 += strip_w) {
            const size_t cw = std::min(strip_w, stride - x0);
            bool finite = true;
            std::fill_n(acc.data(), cw, 0.0);
            for (size_t y = 0; y < len; ++y) {
                const In* row = src + base + y * stride + x0;
                for (size_t c = 0; c < cw; ++c) {
                    if (!std::isfinite(static_cast<double>(row[c]))) { finite = false; break; }
                }
                if (!finite) break;
            }
            if (finite) {
                for (size_t k = 0; k < win; ++k) {
                    const In* row = src + base + map[k] * stride + x0;
                    for (size_t c = 0; c < cw; ++c) acc[c] += static_cast<double>(row[c]);
                }
                Out* out0 = dst + base + x0;
                for (size_t c = 0; c < cw; ++c) out0[c] = static_cast<Out>(acc[c] * inv_win);
                for (size_t y = 1; y < len; ++y) {
                    const In* add_row = src + base + map[y + win - 1] * stride + x0;
                    const In* sub_row = src + base + map[y - 1] * stride + x0;
                    Out* out_row = dst + base + y * stride + x0;
                    for (size_t c = 0; c < cw; ++c) {
                        acc[c] += static_cast<double>(add_row[c]) - static_cast<double>(sub_row[c]);
                        out_row[c] = static_cast<Out>(acc[c] * inv_win);
                    }
                }
            } else {
                for (size_t y = 0; y < len; ++y) {
                    std::fill_n(acc.data(), cw, 0.0);
                    for (size_t k = 0; k < win; ++k) {
                        const In* row = src + base + map[y + k] * stride + x0;
                        for (size_t c = 0; c < cw; ++c) acc[c] += static_cast<double>(row[c]);
                    }
                    Out* out_row = dst + base + y * stride + x0;
                    for (size_t c = 0; c < cw; ++c) out_row[c] = static_cast<Out>(acc[c] * inv_win);
                }
            }
        }
    }
}

template<class T>
void box_filter_into(const Transform& t, const T* src, byte* dst, size_t h, size_t w,
                     std::span<const size_t> spatial) {
    using Out = NativeOutput<T>;
    auto* result = reinterpret_cast<Out*>(dst);
    const std::array<size_t, 2> shape2{h, w};
    const std::span<const size_t> dims = spatial.empty() ? std::span<const size_t>(shape2) : spatial;
    const size_t rank = dims.size();
    const size_t r = static_cast<size_t>(std::floor(t.parameter));
    size_t total = 1;
    for (size_t d : dims) total *= d;
    if (rank == 1 || r == 0) {
        box_filter_axis_into(src, result, dims, rank - 1, r, t.border);
        return;
    }
    std::vector<Out> scratch(total);
    Out* a = result;
    Out* b = scratch.data();
    if (rank % 2 == 0) std::swap(a, b);
    box_filter_axis_into(src, a, dims, 0, r, t.border);
    for (size_t axis = 1; axis < rank; ++axis) {
        Out* next = (axis == rank - 1) ? result : (a == result ? scratch.data() : result);
        box_filter_axis_into(a, next, dims, axis, r, t.border);
        a = next;
    }
}

void whole_kernel(const Transform& t, DType in_dtype, const void* src, byte* dst, size_t h, size_t w,
                  std::span<const size_t> spatial) {
    const std::array<size_t, 2> shape2{h, w};
    const std::span<const size_t> dims = spatial.empty() ? std::span<const size_t>(shape2) : spatial;
    const PixelType src_pt = pixel_type(in_dtype);
    switch (t.op) {
    case Op::iir_gaussian: {
        std::vector<double> sigmas(dims.size(), t.parameter);
        const PixelType dst_pt = in_dtype == DType::u8 ? PixelType::float64 : src_pt;
        if (!slimcv::gaussian_iir_into(src, dst, src_pt, dst_pt, dims, sigmas, 0, IirMethod::young_van_vliet))
            throw std::invalid_argument("iir_gaussian failed for given input or parameters");
        return;
    }
    case Op::remap: {
        RemapOptions opts;
        opts.order = static_cast<RemapOrder>(t.aux_order);
        opts.border = t.border == Border::reflect ? GaussianBorder::reflect : GaussianBorder::nearest;
        opts.cval = t.aux_cval;
        opts.prefilter = true;
        if (!slimcv::remap_2d_into(src, t.aux_a, t.aux_b, dst, src_pt, pixel_type(t.aux_dtype), src_pt,
                                   h, w, 1, h, w, opts))
            throw std::invalid_argument("remap failed for given input or coordinates");
        return;
    }
    case Op::parabolic_envelope: {
        const bool lower = t.aux_order != 0;
        if (in_dtype == DType::u8) {
            size_t total = 1;
            for (size_t d : dims) total *= d;
            const auto* s = static_cast<const U8*>(src);
            auto* out = reinterpret_cast<double*>(dst);
            for (size_t i = 0; i < total; ++i) out[i] = static_cast<double>(s[i]);
            slimcv::parabolic_envelope_nd_into<double>(out, out, dims, {}, lower, t.parameter);
        } else if (in_dtype == DType::f32) {
            slimcv::parabolic_envelope_nd_into<float>(static_cast<const float*>(src),
                                                      reinterpret_cast<float*>(dst), dims, {}, lower, t.parameter);
        } else {
            slimcv::parabolic_envelope_nd_into<double>(static_cast<const double*>(src),
                                                       reinterpret_cast<double*>(dst), dims, {}, lower, t.parameter);
        }
        return;
    }
    case Op::integral: {
        std::vector<size_t> shape_vec(dims.begin(), dims.end());
        slimcv::integral_image_into(src, dst, src_pt, PixelType::float64, shape_vec);
        return;
    }
    default:
        throw std::logic_error("invalid whole-frame pipeline transform");
    }
}

template<class T, class... Dims>
void native(const Transform& t, const T* src, byte* dst, Dims... dims) {
    auto* result = reinterpret_cast<NativeOutput<T>*>(dst);
    switch (t.op) {
    case Op::rgb2gray: rgb2gray_into(src, result, dims...); break;
    case Op::gaussian: gaussian_into(src, result, dims..., t.parameter, t.border, t.truncate); break;
    case Op::sobel: sobel_into(src, result, dims...); break;
    case Op::prewitt: gradient_into(src, result, dims..., EdgeFilter::prewitt); break;
    case Op::scharr: gradient_into(src, result, dims..., EdgeFilter::scharr); break;
    case Op::invert: invert_into(src, reinterpret_cast<T*>(dst), dims...); break;
    default: throw std::logic_error("invalid native image kernel");
    }
}

// A team can use both paths in one invocation (different tiles or branches).
struct CpuPath {
    enum Flag : unsigned {
        vectorized = 1, volume = 2, uniform = 4, ordered = 8, factored = 16, strided = 32,
        rgb_rows = 64,
        shared_derivatives = 128,
        gaussian_rows = 256,
    };
    unsigned bits = 0;
    bool has(Flag flag) const { return (bits & flag) != 0; }
};

template<class F>
void dispatch_numeric(DType dtype, const void* data, const F& dispatch) {
    switch (dtype) {
    case DType::u8: dispatch(static_cast<const U8*>(data)); break;
    case DType::f32: dispatch(static_cast<const float*>(data)); break;
    case DType::f64: dispatch(static_cast<const double*>(data)); break;
    case DType::boolean: throw std::logic_error("invalid boolean neighborhood");
    }
}

void scalar_expression(const View& v, std::span<const Action> code, DType output, byte* dst, size_t pixel_offset = 0) {
    scan(v, [&](size_t i, auto& values) {
        expression(values, code, [&](const auto& result) { store(dst, i, output, result); }, pixel_offset + i);
    });
}

void apply(Ops ops, std::span<const Action> code, const View& v, DType output, size_t radius,
           byte* dst, CpuPath& path, std::span<const size_t> spatial, size_t pixel_offset = 0) {
    const auto& first = ops.front();
    const auto* src = static_cast<const byte*>(v.data);
    if (is_whole_op(first.op)) {
        whole_kernel(first, v.dtype, v.data, dst, v.height, v.width, spatial);
        return;
    }
    if (first.op == Op::box_filter) {
        dispatch_numeric(v.dtype, v.data, [&](const auto* pixels) {
            box_filter_into(first, pixels, dst, v.height, v.width, spatial);
        });
        return;
    }
    if (!radius) {
        if (v.channels == 1 && first.op != Op::gaussian && backend::vector_pointwise(v, ops, dst)) {
            path.bits |= CpuPath::vectorized;
            return;
        }
        const bool sdk = ops.size() == 1 && (first.op == Op::gaussian ||
                         (sdk_pointwise(first.op, v.dtype) && src != dst));
        if (!sdk) return scalar_expression(v, code, output, dst, pixel_offset);
    }
    dispatch_numeric(v.dtype, v.data, [&](const auto* pixels) {
        if (radius && !spatial.empty()) native(first, pixels, dst, spatial);
        else native(first, pixels, dst, v.height, v.width);
    });
}

void apply(const Chain& chain, const Stage& s, const byte* src, byte* dst, size_t h, size_t w,
           CpuPath& path, std::span<const size_t> spatial = {}, size_t pixel_offset = 0) {
    const auto ops = Ops(chain.ops).subspan(s.first, s.end - s.first);
    const auto code = std::span<const Action>(chain.code).subspan(s.pc, s.stop - s.pc);
    const View v{src, h, w, ops.front().op == Op::rgb2gray ? 3u : 1u, s.input};
    apply(ops, code, v, s.output, s.radius, dst, path, spatial, pixel_offset);
}

size_t ceil_div(size_t n, size_t d) { return 1 + (n-1)/d; }
size_t before(size_t pos, size_t halo) { return pos > halo ? pos - halo : 0; }

enum class Device { automatic, cpu, cuda, vulkan };
inline bool explicit_gpu(Device d) { return d == Device::cuda || d == Device::vulkan; }
Device requested_device() {
#ifdef _MSC_VER
    char value[16];
    size_t length = 0;
    if (getenv_s(&length, value, sizeof(value), "SLIMCV_PIPELINE_BACKEND") != 0)
        throw std::invalid_argument("invalid SLIMCV_PIPELINE_BACKEND");
    if (length <= 1) return Device::automatic;
#else
    const char* value = std::getenv("SLIMCV_PIPELINE_BACKEND");
    if (!value || !*value) return Device::automatic;
#endif
    if (value[0] == 'c' && value[1] == 'p' && value[2] == 'u' && !value[3]) return Device::cpu;
    if (std::strcmp(value, "auto") == 0) return Device::automatic;
    if (std::strcmp(value, "cuda") == 0) return Device::cuda;
    if (std::strcmp(value, "vulkan") == 0) return Device::vulkan;
    throw std::invalid_argument("SLIMCV_PIPELINE_BACKEND must be auto, cpu, cuda or vulkan");
}

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
constexpr bool cuda_build = true;
#else
constexpr bool cuda_build = false;
#endif

struct Controls {
    int limit;
    Device device;
    bool inplace, avx, standard_fp;
    bool operator==(const Controls&) const = default;
};

Controls current_controls(bool inplace = false) {
    return {slimcv::detail::worker_limit(), requested_device(), inplace, has_avx2(), resource::standard_fp()};
}

struct Context : Controls {
    size_t alignment;
    std::string_view simd;
    bool cuda = false;
    bool operator==(const Context&) const = default;
};

Context checked_context(const View& v, bool inplace = false) {
    check_layout(v);
    check_buffer(v);
    return {current_controls(inplace), 0, {}};
}

bool mask_backend(const View& v, const Controls& ctx, std::string_view simd) {
    // Match both the SDK's and the comparison backend's unordered comparisons.
    // The SIMD128 pointwise backend uses the SDK's scalar comparison semantics.
    return v.rank() == 2 && ctx.standard_fp && ctx.avx == (simd != "scalar" && simd != "wasm128");
}

// Share the eligibility check with batch prefix forwarding. A small frame
// needs room for the live rows, not enough work for a second worker.
constexpr size_t min_mask_rows = 16;
size_t gaussian_mask_stride(const View& v, Branches branches, int limit) {
    const bool rgb = v.channels == 3;
    if (branches.empty() || (rgb ? v.dtype != DType::u8 || branches.size() == 1 :
                             v.channels != 1 || (v.dtype != DType::f32 && v.dtype != DType::f64))) return 0;
    const size_t g = size_t(rgb);
    for (const auto ops : branches) {
        if (ops.size() != g+3 || (rgb && ops.front().op != Op::rgb2gray) ||
            ops[g].op != Op::gaussian || !gradient(ops[g+1].op) || ops[g+2].op != Op::greater ||
            !same_op(ops[g], branches.front()[g])) return 0;
    }
    // Upper bound on the floating strip teams admitted by add_cpu, before
    // any further reduction for team workspace pressure.
    const auto strips = std::min(v.height/min_mask_rows, v.height*v.width/8192);
    const auto owners = std::clamp(strips, size_t{1}, size_t(limit));
    if (branches.front()[g].precision == GaussianPrecision::fast) {
        if (rgb || v.dtype != DType::f32) return 0;
        const auto radius = unary_radius(branches.front()[g]);
        if (!radius) return 0;
        // Reserve one vertical row and a slab of rounded Gaussian rows.
        // Keep all owners together below half of a materialized image.
        const auto row = v.width*sizeof(float);
        const auto capacity = std::min(small_cache, (v.height*row-1)/(2*owners)) & ~size_t{63};
        const auto base = FastGaussian::workspace(v.width,radius);
        if (capacity <= base) return 0;
        const auto rows = std::min(size_t{66}, (capacity-base)/row);
        return rows < 6 ? 0 : (base+rows*row+63) & ~size_t{63};
    }
    return slimcv::detail::GaussianMaskStrip::stride(v.height, v.width, unary_radius(branches.front()[g]),
                                                     rgb ? sizeof(double) : item_size(v.dtype), rgb, small_cache, owners);
}

bool direct_cpu(const View& v, Ops ops, const Controls& ctx) {
    if (ops.size() != 1 || ctx.inplace || explicit_gpu(ctx.device) || !ctx.standard_fp) return false;
    // Fast Gaussian always takes the planned row path, even on tiny planes,
    // so its row workspace can be reused by owning and preallocated runs.
    if (ops.front().precision != GaussianPrecision::precise) return false;
    const auto n = v.height*v.width;
    const auto op = ops.front().op;
    if (op >= Op::box_filter) return false;
    // ND stencils can have a volume or factored implementation even below
    // the pixel cutoff. Flat transforms never need those decisions.
    if (n < min_tuned_pixels) return v.rank() <= 2 || (!gradient(op) && op != Op::gaussian);
    // A single signed difference is a streaming pass, not a gradient
    // magnitude. Neither it nor a CPU-only 2D derivative needs a compiled
    // schedule when the SDK cannot use a team.
    return gradient(op) && (n < slimcv::detail::parallel_min || ctx.limit == 1) &&
           (v.rank() == 1 || (v.rank() == 2 && (!cuda_build || ctx.device == Device::cpu)));
}

// Validated, disjoint buffers below the SDK's worker cutoff.
inline void serial_plane(const Transform& op, DType dtype, size_t h, size_t w,
                         const void* data, void* dst, [[maybe_unused]] bool avx) {
    dispatch_numeric(dtype, data, [&]<class T>(const T* src) {
#ifdef SLIMCV_AVX2
        if (avx) {
            const auto n = h*w;
            if (op.op == Op::invert) return simd::invert(src, static_cast<T*>(dst), n, false);
            auto* result = static_cast<NativeOutput<T>*>(dst);
            if constexpr (std::is_same_v<T, float>)
                if (n >= 8) return simd::dense_gray(src, result, n);
            return simd::gray(src, result, n);
        }
#endif
        native(op, src, static_cast<byte*>(dst), h, w);
    });
}

void serial_native(const View& v, const Transform& op, size_t radius, bool copy, byte* dst, bool avx) {
    if (copy) {
        std::memcpy(dst, v.data, bytes(v));
        return;
    }
    if (sdk_pointwise(op.op, v.dtype))
        return serial_plane(op, v.dtype, v.height, v.width, v.data, dst, avx);
    dispatch_numeric(v.dtype, v.data, [&]<class T>(const T* src) {
        auto* result = reinterpret_cast<NativeOutput<T>*>(dst);
        if (radius) {
            if (v.rank() == 1) {
                // A signal has a signed derivative, unlike a 1 x N image.
                if (gradient(op.op)) slimcv::detail::dense_gradient_line(src, result, v.width);
                else gaussian_into(src, result, std::span<const size_t>(&v.width, 1), op.parameter, op.border, op.truncate);
                return;
            }
            if (v.rank() == 2 && op.op == Op::gaussian &&
                dense_gaussian(src, result, v.height, v.width, op, radius)) return;
        }
#ifdef SLIMCV_AVX2
        if constexpr (std::is_same_v<T, float>) {
            if (avx && v.rank() == 2 && v.height*v.width < min_tuned_pixels && gradient(op.op) &&
                slimcv::detail::dense_gradient_2d(src, result, v.height, v.width, edge_filter(op.op))) return;
        }
#endif
        if (v.height*v.width >= slimcv::detail::parallel_min) {
            slimcv::detail::WorkerScope serial(1);
            return native(op, src, dst, v.height, v.width);
        }
        native(op, src, dst, v.height, v.width);
    });
}

CpuPath serial_pointwise(const View& v, const Transform& op, byte* dst, const backend::PointwiseBackend& vector) {
    if (op.op == Op::cast_f32 || op.op == Op::cast_f64) {
        dispatch_numeric(v.dtype, v.data, [&]<class T>(const T* src) {
            if (op.op == Op::cast_f32)
                std::transform(src, src + v.height*v.width, reinterpret_cast<float*>(dst),
                               [](T value) { return static_cast<float>(value); });
            else std::copy_n(src, v.height*v.width, reinterpret_cast<double*>(dst));
        });
    } else {
        if (vector.dense(v, op, dst)) return {CpuPath::vectorized};
        const Action action{op.op, v.dtype, op.parameter};
        scalar_expression(v, {&action, 1}, op.op == Op::greater ? DType::boolean : v.dtype, dst);
    }
    return {};
}

struct TilePlan {
    size_t rows, cols, across, tiles;
    size_t second, stride; // alternating cache-line-separated buffers per worker
    int workers;
    bool cuda = false, volume = false;
    Shape block{}; // nonzero only for tiled ND neighborhoods
    size_t third = 0; // ND Gaussian pass buffer or fast 2D row workspace

    size_t workspace_bytes() const {
        size_t result;
        if (!slimcv::detail::try_multiply(stride, tiles == 1 ? 1 : size_t(workers), byte_limit, result))
            throw std::overflow_error("image team workspace overflows");
        return result;
    }
};
struct Timing {
    double micros = 0;
    size_t samples = 0;

    static double smooth(double previous, double elapsed) { return 0.75*previous + 0.25*elapsed; }
};
struct Candidate : Timing {
    TilePlan schedule;

    // Keep the reported mean independent of the worker ranking.
    scheduler::WarmWindow window;
    double score = 0;

    double rank(double elapsed, bool require_gain) {
        const auto reading = window.observe(samples, elapsed, require_gain);
        if (samples < window.group) score = micros;
        // A periodic challenger also pays for its first fork. Finish the
        // window before letting it displace the incumbent with stale samples.
        else if (samples % window.group == 0)
            score = samples == window.group ? reading.score : smooth(score, reading.score);
        return reading.median;
    }
};

// AVX2 Gaussian decides whether to fold symmetric taps from the *whole*
// double input. Propagate a conservative finite bound backwards through all
// preceding stages; use intact SDK passes when a tiled proof is unavailable.
double folding_bound(View input, const Chain& chain) {
    if (input.width < 8) return 0;
    double bound = 0;
    for (auto it = chain.stages.rbegin(); it != chain.stages.rend(); ++it) {
        const auto& s = *it;
        const auto op = chain.ops[s.first].op;
        if (bound) {
            if (s.radius && op != Op::gaussian) {
                bound = std::min(bound/4, s.input == DType::f32 ? 0x1p61 : 0x1p509);
            } else if (s.radius) {
                bound /= 2;
            } else {
                for (size_t i = s.stop; i-- > s.pc;) {
                    const auto& a = chain.code[i];
                    if (a.input == DType::f32 || a.op == Op::cast_f32)
                        bound = std::min(bound, double(std::numeric_limits<float>::max())/2);
                    if (a.op == Op::add || a.op == Op::scale) {
                        if (!std::isfinite(a.parameter)) return -1;
                        if (a.op == Op::scale) bound /= std::max(1.0, std::abs(a.parameter));
                        else bound -= std::abs(a.parameter);
                        bound /= 2;
                    } else if (a.op == Op::invert) {
                        bound /= 2;
                    }
                    if (bound < 1) return -1;
                }
                if (op == Op::rgb2gray) bound /= 2;
            }
            if (bound < 1) return -1;
        } else if (s.radius && op == Op::gaussian && s.input == DType::f64) {
            bound = std::numeric_limits<double>::max()/4;
        }
    }
    return bound;
}

struct Gaussian {
    double sigma = 0;
    size_t radius = 0;
    GaussianPrecision precision = GaussianPrecision::precise;
    size_t count() const { return precision == GaussianPrecision::fast ? radius+1 : 2*radius+1; }
    bool operator==(const Gaussian&) const = default;
};

// Keep only the normalized byte layout, never an ndarray or address.
// Dense timings (including true in-place work) have no such key.
struct Strides {
    std::array<std::ptrdiff_t, 4> bytes{};
    size_t axis = 0;
    bool operator==(const Strides&) const = default;
};

struct Trials {
    size_t tickets = 0, generation = 0;
    std::string key;
    std::optional<size_t> learned;

    void publish(size_t best, size_t count) {
        if (!key.empty()) {
            const auto current = tuning_generation();
            if (learned != best || generation != current) {
                save_choice(key, best, count);
                generation = current;
            }
        }
        learned = best;
    }
};

enum class DeviceProbe { cpu, requested, ready };
cost::DeviceHistory device_history;

struct Program {
    View input;
    Context context;
    std::optional<Strides> strided;
    backend::StridedRow row = nullptr;
    std::vector<Chain> chains;
    size_t height, width, halo = 0, operations = 0, passes = 0, common = 0;
    size_t cache = 0, budget = 0, band_stride = 0;
    bool shared_read = false, single_stage = false, warm_trials = false, short_job = false;
    bool shared_derivatives = false, tensor = false, band_trials = false;
    bool fast_direct = false, whole_frame = false;
    unsigned gaussian_modes = 0;
    std::string_view sdk_simd = "scalar";
    double fold_limit = 0;
    Gaussian cached_kernel;
    int dense_workers = 1;
    // Primary worker counts, alternate tile budgets, whole frame, CUDA.
    std::array<Candidate, 4 + 2 + 1 + 1> candidates{};
    size_t count = 0, trained = 0;
    Trials host, device;
    cost::DeviceCost device_cost;
    std::vector<Ops> device_branches; // references the immutable chains, not caller descriptors
    double device_setup_us = 0;
    size_t retry_device = 0;
    std::atomic<DeviceProbe> probe_cuda{DeviceProbe::cpu};
    std::once_flag device_profile;

    // Allocations can alternate between ordinary, packet and cache-line
    // alignment. Train a single pass or a device comparison across them,
    // retaining weaker guarantees for genuinely misaligned buffers.
    size_t profile_alignment(size_t alignment) const {
        return (!context.cuda && (band_stride || (passes == 1 && chains.size() == 1))) || device_cost
            ? std::min(alignment, alignof(std::max_align_t)) : alignment;
    }

    bool matches(const View& v, Branches branches, Context ctx, const std::optional<Strides>& strides) const {
        ctx.alignment = context.alignment ? profile_alignment(ctx.alignment) : 0;
        if (!same_layout(input, v) || context != ctx || strided != strides || chains.size() != branches.size()) return false;
        for (size_t i = 0; i < chains.size(); ++i) {
            const auto& ops = chains[i].ops;
            if (!std::equal(ops.begin(), ops.end(), branches[i].begin(), branches[i].end(), same_op)) return false;
        }
        return true;
    }

    bool uses_workspace(const Chain& chain, const Stage& s) const {
        return s.uniform && cached_kernel == Gaussian{chain.ops[s.first].parameter, s.radius};
    }

    slimcv::detail::GradientMask mask(Outputs outputs, size_t i, size_t first = 0) const {
        const auto& chain = chains[i];
        const auto& stage = chain.stages.back();
        return {static_cast<U8*>(outputs[i]) + first*width, edge_filter(chain.ops[stage.first].op),
                chain.ops[stage.end-1].parameter};
    }

    TilePlan layout(size_t rows, size_t cols, Shape block = {}) const {
        const auto across = ceil_div(width, cols);
        auto tiles = across * ceil_div(height, rows);
        if (shared_derivatives || band_stride) return {rows, cols, across, tiles, 0, band_stride, 1};
        const auto shape = input.shape();
        if (block[0])
            for (size_t d = 0; d < input.rank(); ++d) tiles *= ceil_div(shape[d], block[d]);
        size_t capacities[3]{};
        for (const auto& chain : chains) {
            if (chain.stages.empty()) continue;
            size_t span = 1;
            bool pack = false;
            if (block[0]) {
                if (!chain.halo) continue;
                // Every stage sees the same packed box. Packing is unnecessary
                // if all axes after the first nonsingleton are intact.
                for (size_t d = 0; d < input.rank(); ++d) {
                    if (span > 1 && block[d] != shape[d]) pack = true;
                    span *= std::min(shape[d], block[d] + 2*chain.halo);
                }
            } else {
                // Start on the SDK's eight-pixel grid. Avoid vector tails in the
                // support of a retained pixel except at the true right boundary.
                pack = cols != width;
                span = std::min(width, cols + 2*chain.halo + (context.avx && pack ? 14 : 0));
            }
            const auto pixels = [&](size_t radius) {
                return block[0] ? span : span * std::min(height, rows + 2*radius);
            };
            const auto& first = chain.stages.front();
            if (pack && first.radius)
                capacities[1] = std::max(capacities[1], pixels(chain.halo) * first.pixel_in);
            for (size_t i = 0; i < chain.stages.size(); ++i) {
                const auto& s = chain.stages[i];
                if (s.radius && chain.ops[s.first].precision == GaussianPrecision::fast)
                    capacities[2] = std::max(capacities[2], FastGaussian::workspace(span,s.radius));
                if (i+1 == chain.stages.size() && s.direct(tiles == 1, !pack)) break;
                const auto support = s.cropped ? chain.downstream(i) : s.halo;
                capacities[i%2] = std::max(capacities[i%2], pixels(support) * s.pixel_out);
                if (block[0] && uses_workspace(chain, s)) {
                    // A contiguous first stage can borrow the next result slot.
                    // Otherwise that slot holds the packed input or prior result.
                    auto& spare = capacities[i || pack ? 2 : 1];
                    spare = std::max(spare, span * s.pixel_out);
                }
            }
        }
        const auto aligned = [](size_t n) { return (n+63) & ~size_t{63}; };
        const size_t second = aligned(capacities[0]);
        size_t third, stride;
        if (!slimcv::detail::try_add(second, aligned(capacities[1]), byte_limit, third) ||
            !slimcv::detail::try_add(third, aligned(capacities[2]), byte_limit, stride))
            throw std::overflow_error("image workspace overflows");
        return {rows, cols, across, tiles, second, stride, 1, false, false, block, third};
    }

    TilePlan tiled(size_t target) const {
        if (whole_frame) return layout(height, width);
        if (!halo) return layout(std::min(height, target), 1);
        if (height*width <= target) return layout(height, width);
        if (input.rank() != 2) {
            // Split the longest remaining axis first, limiting the replicated
            // support on every face. Leading-axis ties favor contiguous boxes.
            auto block = input.shape();
            auto volume = height*width;
            while (volume > target) {
                auto& side = *std::max_element(block.begin(), block.end());
                if (side <= 6*halo) break;
                volume /= side;
                side = std::max(4*halo, ceil_div(side, 2));
                volume *= side;
            }
            return volume == height*width ? layout(height, width) : layout(height, width, block);
        }
        // Prefer strips, then split wide rows. Keep the halo a fraction of
        // the useful extent to bound the computation repeated at each seam.
        size_t rows = std::max(4*halo, target/width);
        if (rows + 2*halo < height && rows <= 4*target/width) return layout(rows, width);
        rows = std::min(height, std::max(size_t{64}, 4*halo));
        if (rows + 2*halo >= height) rows = height;
        size_t cols = std::min(width, std::max(4*halo, target/rows));
        if (cols + 2*halo + (context.avx ? 14 : 0) >= width) cols = width;
        return layout(rows, cols);
    }

    // Keep the final wave of full-width strips balanced. Round to a whole
    // number of strips per worker only when the revised scratch still fits.
    TilePlan balance(TilePlan plan, size_t workers) const {
        if (band_stride || fast_direct || (!halo && single_stage)) {
            // A flat pass coalesces each worker's range. Strips likewise
            // need just one range per worker: scratch is independent of height.
            plan.rows = ceil_div(height, workers);
            plan.tiles = workers;
            return plan;
        }
        if (workers == 1 || !halo || input.rank() != 2 || plan.tiles == 1 || plan.across != 1) return plan;
        const auto waves = std::max(size_t{1}, (height/workers + plan.rows/2)/plan.rows);
        const auto strips = workers * waves;
        const auto rows = ceil_div(height, strips);
        if (plan.tiles == strips && plan.rows == rows) return plan;
        auto balanced = layout(rows, width);
        if (balanced.stride > budget/workers) return plan;
        balanced.tiles = strips;
        return balanced;
    }

    void append(const TilePlan& plan) {
        candidates.at(count++).schedule = plan;
    }

    void add_cpu(TilePlan plan, int preferred, bool explore) {
        size_t cap = std::min(size_t(context.limit), std::max(size_t{1}, height*width/8192));
        if (band_stride) {
            const auto strips = height/(input.dtype == DType::u8 ? 4*halo : min_mask_rows);
            cap = std::min({cap, std::max(size_t{1}, strips), budget/plan.stride});
        } else if (plan.tiles == 1 && (halo || whole_frame || !single_stage)) {
            const bool single = chains.size() == 1 && operations == 1;
            if (halo && single_stage && input.rank() == 2) cap = std::min(cap, height);
            if (fast_direct) cap = std::min(cap, std::max(size_t{1}, budget/plan.stride));
            // A standalone ND gradient has a work cap even above the usual
            // pixel cutoff. Other stages in a chain can still use a larger team.
            if (height*width < slimcv::detail::parallel_min || !halo ||
                (single && input.rank() >= 3 && gradient(chains.front().ops.front().op)))
                cap = std::min(cap, size_t(dense_workers));
            // A standalone floating Gaussian can stream its spatial passes
            // directly into the destination. Train only feasible team sizes.
            if (context.standard_fp && input.rank() == 3 && halo && single &&
                chains.front().ops.front().op == Op::gaussian && (input.dtype == DType::f32 || input.dtype == DType::f64)) {
                const auto radius = chains.front().stages.front().radius;
                const int workers = slimcv::detail::gaussian_volume_workers(
                    input.shape().data(), radius, pixel_size(input), static_cast<int>(cap));
                if (workers) {
                    plan.volume = true;
                    cap = size_t(workers);
                }
            }
        } else if (plan.tiles > 1) {
            cap = std::min(cap, plan.tiles);
            if (plan.stride) cap = std::min(cap, std::max(size_t{1}, budget/plan.stride));
        }
        const auto add = [&](size_t workers) {
            auto trial = balance(plan, workers);
            trial.workers = static_cast<int>(workers);
            const auto duplicate = [&](const Candidate& c) {
                return c.schedule.rows == trial.rows && c.schedule.cols == trial.cols &&
                       c.schedule.tiles == trial.tiles && c.schedule.workers == trial.workers &&
                       c.schedule.block == trial.block;
            };
            if (std::none_of(candidates.begin(), candidates.begin()+count, duplicate))
                append(trial);
        };
        const auto first = std::min(cap, size_t(preferred));
        add(first);
        if (!explore || cap == 1) return;
        if (first != cap) add(cap);
        const auto half = (cap+1)/2;
        if (half > 1 && half != first) add(half);
        if (first != 1) add(1);
    }

    void profile_key(Trials& trials, size_t choices) const {
        if (choices == 1 || operations > 128 || chains.size() > 128 || explicit_gpu(context.device)) return;
        auto& key = trials.key;
        key.reserve(std::min(size_t{4096}, 128 + 24*operations + 64*choices));
        key = band_stride ? (input.dtype == DType::u8 ? "rgbrows:" : "maskrows:") :
              strided ? "strided:" : candidates.front().schedule.volume ? "volume:" : tensor ? "tensor:" :
              shared_derivatives ? "derivatives:" : input.rank() == 2 ? "tiles:" : "ndtiles:";
        const auto add = [&](const auto& value) { key.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
        if (!strided && input.rank() == 2) { add(input.height); add(input.width); }
        else { add(input.rank()); add(input.shape()); }
        if (strided) add(strided->bytes);
        add(input.channels); add(input.dtype);
        add(context.limit); add(context.alignment); add(context.device); add(context.inplace); add(context.avx);
        key.append(context.simd); key.push_back('\0');
        add(chains.size());
        for (const auto& chain : chains) {
            add(chain.ops.size());
            for (const auto& op : chain.ops) {
                add(op.op); add(bits(op.parameter)); add(op.border); add(bits(op.truncate)); add(op.precision);
                add(op.binary_op); add(op.aux_dtype); add(op.aux_order); add(bits(op.aux_cval));
            }
        }
        for (size_t i = 0; i < choices; ++i) {
            const auto& s = candidates[i].schedule;
            add(s.rows); add(s.cols); add(s.workers); add(s.cuda);
            if (input.rank() != 2) add(s.block);
            else if (halo) add(s.tiles);
            if (s.cuda) key += backend::gpu_name();
        }
        if (key.size() > 4096) key.clear();
        else {
            trials.generation = tuning_generation();
            trials.learned = load_choice(key, choices);
        }
    }

    Program(View v, Branches branches, Context ctx, const std::optional<Strides>& strides,
            const backend::PointwiseBackend* vector)
        : input(v), context(ctx), strided(strides), height(v.height), width(v.width) {
        input.data = nullptr;
        chains.reserve(branches.size());
        OperatorInfo cost{};
        double total_ops = 0;
        size_t streams = pixel_size(v), scratch_pixel[2]{}, max_radius = 0;
        const bool mask = mask_backend(v, ctx, ctx.simd);
        for (const auto ops : branches) {
            auto& chain = chains.emplace_back(input, ops, ctx.inplace || strided.has_value(), mask);
            halo = std::max(halo, chain.halo);
            whole_frame |= chain.whole_frame || (v.rank() >= 3 && chain.halo && chain.has_binary);
            operations += ops.size();
            passes += chain.stages.size();
            streams += pixel_size(chain.output);
            for (size_t i = 0; i < chain.stages.size(); ++i) {
                auto& s = chain.stages[i];
                if (i+1 < chain.stages.size() || !s.direct(false, true))
                    scratch_pixel[i%2] = std::max(scratch_pixel[i%2], s.pixel_out);
                max_radius = std::max(max_radius, s.radius);
                if (!ctx.standard_fp || !s.radius) continue;
                const auto& op = chain.ops[s.first];
                if (v.rank() >= 3) {
                    s.factored = s.input == DType::f32 && (op.op == Op::sobel || op.op == Op::scharr);
                    tensor |= s.factored;
                    // Before the final stage the branch destination is dead and
                    // disjoint. Only borrow it for exactly its declared type.
                    s.uniform = op.op == Op::gaussian && i+1 < chain.stages.size() &&
                                s.input == s.output && s.output == chain.output.dtype;
                }
                // Share the costliest kernel across layouts, including matching
                // siblings, without pinning a table for an arbitrary long chain.
                if (op.op == Op::gaussian && (s.cropped || s.uniform) && s.radius > cached_kernel.radius)
                    cached_kernel = {op.parameter, s.radius, op.precision};
            }
            for (const auto& op : ops) {
                gaussian_modes |= gaussian_mode(op);
                auto info = describe_op(op);
                if (v.rank() == 1 && gradient(op.op)) {
                    info.ops_per_pixel = v.dtype == DType::u8 ? 3 : 1;
                } else if (op.op == Op::gaussian) {
                    info.ops_per_pixel *= 0.5 * v.rank();
                } else if (op.op == Op::box_filter) {
                    info.ops_per_pixel = 4.0 * v.rank();
                } else if (op.op == Op::iir_gaussian || op.op == Op::parabolic_envelope) {
                    info.ops_per_pixel *= 0.5 * v.rank();
                } else if (op.op == Op::integral) {
                    info.ops_per_pixel = 2.0 * v.rank();
                } else if (v.rank() >= 3 && gradient(op.op)) {
                    info.ops_per_pixel = 2.0 * v.rank() * slimcv::detail::gradient_nd_taps(v.rank());
                    dense_workers = slimcv::detail::gradient_nd_workers(height*width, v.rank(), v.rank(), ctx.limit);
                }
                if (info.ops_per_pixel >= cost.ops_per_pixel) cost = info;
                total_ops += info.ops_per_pixel;
            }
            if (ctx.avx && v.rank() == 2) {
                const auto bound = folding_bound(v, chain);
                if (bound && (!fold_limit || bound < fold_limit)) fold_limit = bound;
            }
        }
        // Only the existing 2D floating gradient + greater lowering produces
        // a cropped boolean stage. Its FP and backend checks apply to both.
        const auto mask_stride = mask && !explicit_gpu(ctx.device) ? gaussian_mask_stride(v, branches, ctx.limit) : 0;
        shared_derivatives = (mask_stride && chains.size() > 1) ||
            (chains.size() == 2 && std::all_of(chains.begin(), chains.end(), [](const Chain& c) {
                return c.stages.size() == 1 && c.stages.front().cropped && c.output.dtype == DType::boolean;
            }));
        if (shared_derivatives && mask_stride && gaussian_modes == fast_mode) {
            operations -= chains.size()-1;
            total_ops -= (chains.size()-1)*describe(branches.front().front()).ops_per_pixel;
            passes = 1 + (chains.size()+1)/2;
            total_ops -= (chains.size()/2)*6; // shared differences per mask pair
        } else if (shared_derivatives && mask_stride) {
            const size_t prefix = v.channels == 3 ? 2 : 1;
            operations -= (chains.size()-1)*prefix;
            for (const auto& op : branches.front().first(prefix))
                total_ops -= (chains.size()-1)*describe(op).ops_per_pixel;
            passes = prefix;
            size_t singles = 0;
            for (auto filter : {Op::sobel, Op::prewitt, Op::scharr}) {
                const auto uses = size_t(std::count_if(branches.begin(), branches.end(),
                    [=](Ops ops) { return ops[prefix].op == filter; }));
                if (!uses) continue;
                if (uses == 1) ++singles;
                else {
                    operations -= uses-1;
                    total_ops -= (uses-1)*describe(Transform{filter}).ops_per_pixel;
                    passes += 1+uses; // one rounded magnitude row, then its predicates
                }
            }
            passes += (singles+1)/2;
            if (singles >= 2) total_ops -= 6;
        } else if (shared_derivatives) {
            passes = 1;
            total_ops -= 6; // three horizontal and three vertical differences
        }
        const auto n = height*width;
        const bool has_cycle4 = std::any_of(branches.begin(), branches.end(), [](Ops ops) {
            return std::any_of(ops.begin(), ops.end(), [](const Transform& t) { return t.op >= Op::box_filter; });
        });
        constexpr size_t cycle4_auto_min_pixels = 262144;
        const bool auto_eligible = has_cycle4 ? (n >= cycle4_auto_min_pixels)
                                              : (n >= min_tuned_pixels && ((halo && v.rank() >= 2) || total_ops > streams));
        // DMA cannot remove the host traffic of a simple streaming pass.
        // Keep cold and tiny calls entirely independent of the CUDA runtime.
        if (cuda_build && ctx.device == Device::automatic && ctx.standard_fp && !ctx.inplace && !strided &&
            passes && auto_eligible &&
            std::none_of(branches.begin(), branches.end(), [](Ops ops) { return ops.empty(); }))
            device_cost = backend::gpu_cost(v, branches);
        if ((ctx.cuda || device_cost) && chains.size() > 1) {
            device_branches.reserve(chains.size());
            for (const auto& chain : chains) device_branches.emplace_back(chain.ops);
        }
        single_stage = chains.size() == 1 && passes == 1 && ((!halo && !whole_frame) || v.rank() <= 2);
        fast_direct = single_stage && halo &&
            chains.front().ops[chains.front().stages.front().first].precision == GaussianPrecision::fast;
        if (!halo && !whole_frame) {
            height = n; width = 1; // pointwise chains are flat spans
            shared_read = chains.size() > 1 && std::all_of(chains.begin(), chains.end(),
                [](const Chain& c) { return !c.stages.empty(); });
            if (shared_read) {
                const auto& first = chains.front().code;
                common = first.size();
                for (size_t i = 1; i < chains.size() && common; ++i) {
                    const auto& code = chains[i].code;
                    common = std::min(common, code.size());
                    size_t j = 0;
                    while (j < common && first[j].op == code[j].op && first[j].input == code[j].input &&
                           bits(first[j].parameter) == bits(code[j].parameter) &&
                           first[j].output == code[j].output && first[j].binary_op == code[j].binary_op &&
                           first[j].aux_a == code[j].aux_a && first[j].aux_dtype == code[j].aux_dtype) ++j;
                    common = j;
                }
            }
        }
        const auto uses_sdk = [](const Chain& chain) {
            if (chain.stages.empty()) return false;
            const auto& s = chain.stages.front();
            return s.end == s.first+1 && sdk_pointwise(chain.ops[s.first].op, s.input);
        };
        if (!strided) sdk_simd = sdk_backend(ctx.avx && (halo || (!shared_read && !ctx.inplace &&
            std::any_of(chains.begin(), chains.end(), uses_sdk))));
#ifdef __wasm_simd128__
        if (fast_direct) sdk_simd = width >= 4 && slimcv::detail::simd_enabled_by_environment() ? "wasm128" : "scalar";
#else
        if (fast_direct) sdk_simd = ctx.avx && width >= 8 ? "avx2" : "scalar";
#endif
        // Count simultaneous input/output streams and both live temporaries;
        // branch scratch is recycled, not multiplied by the number of outputs.
        const size_t working_pixel = streams + scratch_pixel[0] + scratch_pixel[1];
        cost.ops_per_pixel = total_ops;
        cost.bytes_per_pixel = double(working_pixel);
        if (strided) {
            // A wide inner stride can consume a full cache line per sample.
            constexpr auto line = std::ptrdiff_t(backend::pointwise_line);
            const auto step = std::clamp(strided->bytes[strided->axis], -line, line);
            streams = streams - pixel_size(v) + size_t(std::abs(step));
            cost.bytes_per_pixel = double(streams);
        }
        cost.halo = halo;
        // A short tensor already has derivative parallelism below the usual
        // SDK cutoff. Avoid packing and repeating its halo when it fits in one
        // lease. Larger tensors still compete on bounded tile layouts.
        const bool below_cutoff = n < slimcv::detail::parallel_min;
        const bool direct = halo && chains.size() == 1 &&
            (passes == 1 || (tensor && below_cutoff && n <= retained_bytes / working_pixel));
        const bool sdk_stencil = direct && v.rank() <= 2;
        if (below_cutoff && sdk_stencil && v.rank() == 2 && v.dtype == DType::f32 && ctx.limit > 1 &&
            !explicit_gpu(ctx.device) && ctx.avx && slimcv::detail::gaussian_band_shape(height, width, cached_kernel.radius)) {
            // Bound each band by useful pixels, both passes' tap visits and
            // enough output rows to amortize filling the vertical tap ring.
            const auto radius = cached_kernel.radius;
            const auto cap = std::min({size_t(ctx.limit), size_t{4}, n/min_tuned_pixels,
                                       2*n*(2*radius+1)/slimcv::detail::parallel_min, height/(4*radius)});
            if (cap >= 2) {
                dense_workers = static_cast<int>(cap);
                band_trials = true;
            }
        }
        // A single streaming pass has no intermediate to keep in cache.
        // With one worker, splitting it only repeats dispatch and SIMD tails.
        const bool serial_span = !halo && passes == 1 && chains.size() == 1 && ctx.limit == 1;
        const bool small = n < min_tuned_pixels || !passes || serial_span || !ctx.standard_fp ||
                           (direct && (ctx.limit == 1 || (below_cutoff && dense_workers == 1)));
        const bool stream = !halo && !whole_frame && single_stage;
        // Both dense and strided numeric spans have a validated, unchanged
        // floating layout. Resolve packet precision once, not per worker or
        // row. The backend itself remains a per-submission context guard.
        if (vector && vector->select_row && (stream || strided) && (v.dtype == DType::f32 || v.dtype == DType::f64) &&
            std::all_of(branches.front().begin(), branches.front().end(), [](const Transform& t) {
                return t.op == Op::scale || t.op == Op::add || t.op == Op::clamp || t.op == Op::invert;
            }))
            row = vector->select_row(v.dtype, branches.front());
        band_stride = mask_stride;
        if (mask && v.dtype == DType::u8 && chains.size() == 1 && operations == 4) {
            const auto& ops = chains.front().ops;
            if (ops[0].op == Op::rgb2gray && ops[1].op == Op::gaussian && gradient(ops[2].op) &&
                ops[3].op == Op::greater)
                band_stride = slimcv::detail::GaussianMaskStrip::stride(height, width, cached_kernel.radius,
                                                                        sizeof(double), true, retained_bytes);
        }
        // Whole-frame kernels, flat spans and fixed-size strips that already
        // fit the default budget need no cache discovery. Larger RGB rings
        // still have to fit the machine's tile target before they are admitted.
        cache = small || direct || stream || (band_stride && band_stride <= small_cache)
            ? small_cache : std::clamp(cache_target_bytes(), size_t{32768}, retained_bytes);
        if (band_stride > std::max(cache, small_cache)) band_stride = 0;
        budget = team_budget(cache, ctx.limit);
        context.alignment = small && !ctx.cuda ? 0 : profile_alignment(ctx.alignment);
        if (band_stride) {
            // A single team consumes every band. The strip kernel makes the
            // SDK's whole-input folding decision before launching that team.
            cost.family = Family::stencil;
            fold_limit = 0;
        }
        const int limit = direct && below_cutoff ? dense_workers : ctx.limit;
        // Do not price a short, potentially factored derivative as a dense
        // 3^rank stencil before the first input has even been classified.
        const bool short_tensor = tensor && direct && below_cutoff && n <= cost::short_stream_bytes / working_pixel;
        int preferred = 1;
        // Sub-cutoff bands only challenge the SDK's serial opener on reuse.
        if (!small && !short_tensor && !band_trials) {
            if (sdk_stencil) {
                const auto jobs = v.rank() == 2 ? height : n;
                const int cap = static_cast<int>(std::min({size_t(limit), n/8192, jobs}));
                // A two-axis Gaussian also writes and reads a rounded
                // intermediate row. A line has just one pass.
                cost.bytes_per_pixel = double(streams + (v.rank() == 2 && cost.family == Family::separable
                    ? 2*pixel_size(chains.front().output) : 0));
                cost.tileable = false;
                preferred = cost::sdk_stencil_workers(cost, n, cap, context.alignment);
            } else {
                cost::Stream traffic;
                if (direct || band_stride) cost.tileable = false;
                if (stream && (!strided || row) && v.channels == 1 && ctx.simd != "scalar" && cost.family == Family::pointwise)
                    traffic = {item_size(v.dtype), ctx.inplace ? 0 : pixel_size(chains.front().output)};
                preferred = cost::initial_workers(cost, n, limit, context.alignment, traffic);
            }
        }
        const size_t kernel = max_radius ? (2*max_radius+1)*(2*sizeof(double)+2*sizeof(void*)) : 0;
        const size_t available = cache - std::min(cache/2, kernel);
        size_t target = small ? n : std::max(size_t{1}, available/working_pixel);
        if ((!halo || v.rank() == 2) && preferred > 1) target = std::min(target, ceil_div(n, size_t(preferred)));
        const auto primary = direct || band_stride || stream || whole_frame ? layout(height, width) : tiled(target);
        const bool explore = !small && !explicit_gpu(ctx.device);
        add_cpu(primary, preferred, explore);
        short_job = band_trials || (single_stage && n <= cost::short_stream_bytes / streams &&
                    (cost.family == Family::stencil || cost.ops_per_pixel <= streams));
        if (explore && primary.tiles > 1) {
            add_cpu(tiled(2*target), preferred, false);
            add_cpu(tiled(std::max(size_t{1}, target/2)), preferred, false);
            // Compare materialization against halo recomputation only if the
            // full intermediate set fits the shared team memory budget.
            if (halo && n <= budget / working_pixel) {
                // A whole-frame challenger gets just one trial team. Below
                // the pixel cutoff only dense derivatives can use a team.
                const int workers = n < slimcv::detail::parallel_min ? dense_workers : preferred;
                add_cpu(layout(height, width), workers, false);
            }
        }
        // Automatic mode reserves the last slot without advertising it or
        // touching CUDA. Schedules stay immutable across concurrent callers.
        if (ctx.cuda || device_cost) {
            candidates.at(count).schedule = {height, width, 1, 1, 0, 0, 1, true};
            if (ctx.cuda) ++count;
        }
        profile_key(host, count);
        // At most four team-only choices fit full windows in 16 submissions.
        // A lone CPU contender also needs a warm median before probing CUDA.
        warm_trials = (count == 1 && device_cost) ||
                      ((direct || band_stride || stream) && count > 1 && !explicit_gpu(ctx.device));
    }

    Trials* device_trials(const View& source) {
        if (!cuda_build) return nullptr;
        auto mode = probe_cuda.load(std::memory_order_acquire);
        if (mode == DeviceProbe::cpu) return nullptr;
        // gpu_run rechecks capture and device eligibility on every attempt.
        // Once activated, a CPU winner need not enter a context at all.
        if (mode == DeviceProbe::ready) return &device;
        const auto start = Clock::now();
        if (!backend::gpu_supports(source, chains.front().ops)) {
            // Capture can be transient. Reconsider on a later CPU window
            // without undoing another thread's successful activation.
            probe_cuda.compare_exchange_strong(mode, DeviceProbe::cpu);
            return nullptr;
        }
        std::call_once(device_profile, [&] {
            profile_key(device, count+1);
            device_setup_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            probe_cuda.store(DeviceProbe::ready, std::memory_order_release);
        });
        return &device;
    }

    bool requires_whole(const View& source) const {
        if (!fold_limit) return false;
        if (fold_limit < 1) return true;
        if (source.dtype == DType::u8) return fold_limit < 255;
        const auto n = source.height * source.width * source.channels;
        if (source.dtype == DType::f32) {
            const auto* data = static_cast<const float*>(source.data);
            for (size_t i = 0; i < n; ++i) if (!(std::abs(double(data[i])) <= fold_limit)) return true;
        } else {
            const auto* data = static_cast<const double*>(source.data);
            const auto bound = bits(fold_limit);
            for (size_t i = 0; i < n; ++i)
                if ((bits(data[i]) & UINT64_C(0x7fffffffffffffff)) > bound) return true;
        }
        return false;
    }

    size_t trial_size() const { return warm_trials ? scheduler::WarmWindow::group : 2; }

    double score(const Candidate& c) const { return warm_trials ? c.score : c.micros; }

    size_t best() const {
        size_t result = 0;
        for (size_t i = 1; i < count; ++i) {
            const auto& trial = candidates[i];
            const auto& best = candidates[result];
            if (trial.samples && (!best.samples || score(trial) < score(best) ||
                (short_job && trial.schedule.workers == 1 && score(trial) == score(best))))
                result = i;
        }
        return result;
    }

    // One observation per invocation, never replay submitted work. A warm
    // hint wins the first calls but is still challenged on this process.
    size_t choose(std::mutex& mutex, Trials* accelerated) {
        if (count == 1 && !accelerated) return 0;
        if (explicit_gpu(context.device)) return candidates[count-1].schedule.cuda ? count-1 : 0;
        std::lock_guard guard(mutex);
        if (accelerated) {
            const auto ticket = accelerated->tickets++;
            if (ticket < retry_device) return *host.learned;
            if (!ticket && (accelerated->learned || count > 1)) return accelerated->learned.value_or(*host.learned);
            // Time one cold and three warm device calls, never a replay.
            // Revisit the rival in groups too: an idle GPU or CPU team may
            // need a wakeup, and the load on either can change over time.
            constexpr auto group = scheduler::WarmWindow::group;
            if (candidates[count].samples < group) return count;
            const bool on_gpu = accelerated->learned == count;
            if (ticket >= 64 && ticket % 64 < group) return on_gpu ? *host.learned : count;
            if (on_gpu) return count;
        }
        const auto ticket = host.tickets++;
        const auto span = trial_size();
        if (ticket < span*count) {
            // Measure each team consecutively. A saved choice gets the first
            // window, not an extra round of trials before the challengers.
            const auto first = host.learned.value_or(0);
            // Even with a saved team, do not start a pool for a one-off blur.
            // Swap the opener with the first serial sample, keeping the
            // learned team together for the next full window.
            if (band_trials && first) {
                if (!ticket) return 0;
                if (ticket == span) return first;
            }
            auto slot = ticket / span;
            // A cheap serial opener can be cold for more than one call.
            // Finish its window after the other teams have touched the data.
            if (ticket && warm_trials && short_job && candidates[first].schedule.workers == 1)
                slot = (1 + (ticket-1)/span) % count;
            // Open the serial challenger on the first switch, then finish
            // it last. Only the parallel teams need consecutive warmups.
            else if (warm_trials && !halo && ticket >= span && first != count-1 &&
                     candidates[count-1].schedule.workers == 1)
                slot = ticket == span ? count-1 : (ticket-1)/span;
            if (!slot) return first;
            return slot <= first ? slot-1 : slot;
        }
        // Keep the probe frequency, but never judge a team solely on the
        // first fork after it has been idle.
        const auto probe = warm_trials ? ticket / span : ticket;
        if (probe % 64 == 0) return (probe / 64) % count;
        return host.learned ? *host.learned : best();
    }
};

void copy_rows(const byte* src, size_t in_stride, byte* dst, size_t out_stride, size_t h, size_t row) {
    if (src == dst) return;
    if (row == in_stride && row == out_stride) {
        std::memcpy(dst, src, h*row);
    } else {
        for (size_t y = 0; y < h; ++y) std::memcpy(dst + y*out_stride, src + y*in_stride, row);
    }
}

// Share SDK coefficients across layouts and worker trials, replaying the
// builder's own FP flags on hits. No image data is retained.
struct Kernel {
    Gaussian spec;
    std::unique_ptr<double[]> weights;
};

std::shared_ptr<const Kernel> prepare_kernel(Gaussian spec, resource::Store& store) {
    resource::Scope scope(store);
    return resource::get_fp<Kernel>(
        [&](const Kernel& k) { return k.spec == spec; },
        [&] {
            auto weights = std::make_unique_for_overwrite<double[]>(spec.count());
            if (spec.precision == GaussianPrecision::fast)
                slimcv::detail::gaussian_half_kernel(weights.get(), spec.radius, spec.sigma);
            else slimcv::detail::gaussian_kernel(weights.get(), spec.radius, spec.sigma);
            return Kernel{spec, std::move(weights)};
        },
        [](const Kernel& k) { return sizeof(k) + k.spec.count()*sizeof(double); });
}

void apply_rows(const Chain& chain, const Stage& s, const byte* src, byte* dst, size_t h, size_t w,
                size_t first, size_t last, const Kernel* kernel, bool fold_proven, byte* workspace, int* team = nullptr) {
    const auto& op = chain.ops[s.first];
    const auto* weights = op.op == Op::gaussian && kernel && kernel->spec == Gaussian{op.parameter, s.radius, op.precision}
                        ? kernel->weights.get() : nullptr;
    if (op.precision == GaussianPrecision::fast) {
        FastGaussian blur(w,s.radius,op.border,op.parameter,weights,workspace);
        return blur.run(reinterpret_cast<const float*>(src),reinterpret_cast<float*>(dst),h,first,last);
    }
    const auto run = [&]<class T>(const T* input) {
        if constexpr (!std::is_same_v<T, U8>) {
            if (s.output == DType::boolean) {
                return slimcv::detail::gradient_greater_into(input, reinterpret_cast<U8*>(dst), h, w,
                    first, last, edge_filter(op.op), chain.ops[s.end-1].parameter);
            }
        }
        // Only tiles have a whole-image proof. Direct calls keep the SDK's
        // double-input folding guard even when reusing coefficients.
        using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
        slimcv::detail::gaussian_rows_into(input, reinterpret_cast<Out*>(dst), h, w, first, last,
            op.parameter, op.border, op.truncate, fold_proven, weights, team);
    };
    if (s.input == DType::f32) run(reinterpret_cast<const float*>(src));
    else if (s.input == DType::f64) run(reinterpret_cast<const double*>(src));
    else run(reinterpret_cast<const U8*>(src));
}

void execute_chain(const Program& p, const Chain& chain, const TilePlan& plan, size_t y, size_t x,
                   size_t bottom, size_t right, const byte* src, byte* dst, byte* scratch, CpuPath& path,
                   const Kernel* kernel) {
    if (chain.stages.empty()) {
        const auto pixel = pixel_size(p.input), offset = (y*p.width + x)*pixel;
        copy_rows(src+offset, p.width*pixel, dst+offset, p.width*pixel, bottom-y, (right-x)*pixel);
        return;
    }
    byte* slots[] = {scratch, scratch ? scratch + plan.second : nullptr};
    const auto pad = p.context.avx && plan.cols != p.width ? size_t{7} : 0;
    const auto left = before(x, chain.halo) & ~pad;
    const auto cols = std::min(p.width, right + chain.halo + pad) - left;
    const auto pixel = chain.stages.front().pixel_in;
    size_t top = before(y, chain.halo), end = std::min(p.height, bottom + chain.halo);
    src += (top*p.width + left) * pixel;
    if (cols != p.width && chain.stages.front().radius) {
        copy_rows(src, p.width*pixel, slots[1], cols*pixel, end-top, cols*pixel);
        src = slots[1];
    }
    for (size_t i = 0; i < chain.stages.size(); ++i) {
        const auto& s = chain.stages[i];
        const bool final = i+1 == chain.stages.size();
        const auto remaining = chain.downstream(i);
        const auto next = before(y, remaining), stop = std::min(p.height, bottom + remaining);
        const bool direct = final && s.direct(plan.tiles == 1, plan.cols == p.width);
        byte* buffer = direct ? dst + (y*p.width + x)*s.pixel_out : slots[i%2];
        if (s.use_rows(kernel != nullptr || chain.ops[s.first].precision == GaussianPrecision::fast)) {
            apply_rows(chain, s, src, buffer, end-top, cols, next-top, stop-top, kernel, plan.tiles > 1,
                       scratch ? scratch+plan.third : nullptr);
        } else if (direct && plan.cols != p.width) {
            const size_t source_stride = i ? cols : p.width;
            for (size_t r = 0; r < bottom-y; ++r)
                apply(chain, s, src + (r*source_stride+x-left)*s.pixel_in,
                      buffer + r*p.width*s.pixel_out, 1, right-x, path, {}, (y+r)*p.width + x);
        } else if (!i && cols != p.width && !s.radius) {
            for (size_t r = 0; r < end-top; ++r)
                apply(chain, s, src + r*p.width*s.pixel_in, buffer + r*cols*s.pixel_out, 1, cols, path, {}, (top+r)*p.width + left);
        } else if (cols != p.width && s.has_binary) {
            for (size_t r = 0; r < end-top; ++r)
                apply(chain, s, src + r*cols*s.pixel_in, buffer + r*cols*s.pixel_out, 1, cols, path, {}, (top+r)*p.width + left);
        } else {
            apply(chain, s, src, buffer, end-top, cols, path, {}, top*p.width + left);
        }
        if (direct) return;
        // Non-cropping kernels also produced their own halo. Skip it here.
        src = s.cropped ? buffer : buffer + (next-top)*cols*s.pixel_out;
        top = next;
        end = stop;
        if (final) {
            copy_rows(src + (x-left)*s.pixel_out, cols*s.pixel_out, dst + (y*p.width+x)*s.pixel_out,
                      p.width*s.pixel_out, bottom-y, (right-x)*s.pixel_out);
        }
    }
}

// Visit maximal contiguous spans of a rectangular copy between two layouts.
// The caller supplies pointers at the two box origins. Fold all intact trailing
// axes into each run, including the entire box for leading-axis splits.
template<class F>
void box_runs(const Shape& source, const Shape& target, const Shape& extent, size_t rank, F body) {
    size_t from = 1, to = 1, length = 1;
    do {
        --rank;
        from *= source[rank];
        to *= target[rank];
        length *= extent[rank];
    } while (rank && from == length && to == length);
    const auto visit = [&](const auto& self, size_t axis, size_t i, size_t j) -> void {
        if (axis == rank) {
            body(i*from, j*to, length);
            return;
        }
        for (size_t k = 0; k < extent[axis]; ++k)
            self(self, axis+1, i*source[axis]+k, j*target[axis]+k);
    };
    visit(visit, 0, 0, 0);
}

GaussianBorder nd_border(Border border) {
    return border == Border::reflect ? GaussianBorder::reflect : GaussianBorder::nearest;
}

void apply_uniform(const Stage& s, Border border, const byte* src, byte* dst, byte* workspace,
                   std::span<const size_t> shape, const Kernel& kernel, int workers) {
    const auto run = [&](auto* result) {
        using T = std::remove_pointer_t<decltype(result)>;
        slimcv::detail::gaussian_uniform_workspace(reinterpret_cast<const T*>(src), result,
            reinterpret_cast<T*>(workspace), shape, kernel.weights.get(), 2*s.radius+1, nd_border(border), workers);
    };
    if (s.input == DType::f32) run(reinterpret_cast<float*>(dst));
    else run(reinterpret_cast<double*>(dst));
}

void execute_nd_tile(const Program& p, const TilePlan& plan, size_t index, const byte* input,
                     Outputs outputs, byte* scratch, CpuPath& path, const Kernel* kernel) {
    const auto rank = p.input.rank();
    const auto shape = p.input.shape();
    Shape start{}, extent = shape;
    size_t output_offset = 0;
    if (plan.tiles > 1) {
        for (size_t d = rank; d-- > 0;) {
            const auto count = ceil_div(shape[d], plan.block[d]);
            start[d] = (index % count)*plan.block[d];
            index /= count;
            extent[d] = std::min(plan.block[d], shape[d]-start[d]);
        }
        for (size_t d = 0; d < rank; ++d) output_offset = output_offset*shape[d] + start[d];
    }

    byte* slots[] = {scratch, scratch ? scratch + plan.second : nullptr};
    for (size_t b = 0; b < p.chains.size(); ++b) {
        const auto& chain = p.chains[b];
        const auto in = pixel_size(p.input), out = pixel_size(chain.output);
        auto* dst = static_cast<byte*>(outputs[b]) + output_offset*out;
        if (!chain.halo && !chain.whole_frame) {
            // A pointwise or identity sibling needs neither padding nor scratch.
            const auto* src = input + output_offset*in;
            box_runs(shape, shape, extent, rank, [&](size_t i, size_t j, size_t n) {
                if (chain.stages.empty()) std::memcpy(dst+j*out, src+i*in, n*in);
                else apply(chain, chain.stages.front(), src+i*in, dst+j*out, 1, n, path, {}, output_offset + i);
            });
            continue;
        }

        // Clip each face independently to the true frame. Every retained sample
        // has the sum of all downstream radii available along *every* axis.
        Shape box = shape;
        size_t origin = 0, crop = 0, volume = p.height*p.width;
        bool contiguous = true;
        if (plan.tiles > 1) {
            volume = 1;
            for (size_t d = 0; d < rank; ++d) {
                const auto lo = before(start[d], chain.halo);
                box[d] = std::min(shape[d], start[d]+extent[d]+chain.halo) - lo;
                origin = origin*shape[d] + lo;
                crop = crop*box[d] + start[d]-lo;
                if (volume > 1 && box[d] != shape[d]) contiguous = false;
                volume *= box[d];
            }
        }
        const auto* src = input + origin*in;
        size_t stage = 0;
        if (!contiguous) {
            const auto& first = chain.stages.front();
            auto* packed = slots[first.radius ? 1 : 0];
            box_runs(shape, box, box, rank, [&](size_t i, size_t j, size_t n) {
                if (first.radius) std::memcpy(packed+j*in, src+i*in, n*in);
                else apply(chain, first, src+i*in, packed+j*first.pixel_out, 1, n, path);
            });
            src = packed;
            if (!first.radius) ++stage; // fused the first expression into packing
        }
        const auto& last = chain.stages.back();
        const bool scatter = plan.tiles > 1 && !last.radius;
        const auto stop = chain.stages.size() - size_t(scatter);
        const std::span<const size_t> spatial{box.data(), rank};
        const int workers = plan.tiles == 1 ? plan.workers : 1;
        for (; stage < stop; ++stage) {
            const auto& s = chain.stages[stage];
            const auto& op = chain.ops[s.first];
            auto* result = plan.tiles == 1 && stage+1 == stop ? dst : slots[stage%2];
            if (p.uses_workspace(chain, s)) {
                // A tiled destination excludes the halo and may not even be
                // contiguous. Never write past its core into a sibling tile.
                auto* spare = plan.tiles == 1 ? dst : !stage && contiguous ? slots[1] : scratch + plan.third;
                apply_uniform(s, op.border, src, result, spare, spatial, *kernel, workers);
                path.bits |= CpuPath::uniform;
            } else if (s.factored && slimcv::detail::try_factored_gradient(
                           reinterpret_cast<const float*>(src), reinterpret_cast<float*>(result), spatial,
                           edge_filter(op.op), workers)) {
                path.bits |= CpuPath::factored;
            } else {
                // Rejection leaves the destination untouched. Consume the
                // already rounded producer result once, without replaying it.
                if (rank >= 3 && gradient(op.op)) path.bits |= CpuPath::ordered;
                apply(chain, s, src, result, 1, volume, path, spatial);
            }
            src = result;
        }
        if (plan.tiles == 1) continue;
        const auto step = scatter ? last.pixel_in : out;
        src += crop*step;
        box_runs(box, shape, extent, rank, [&](size_t i, size_t j, size_t n) {
            if (scatter) apply(chain, last, src+i*step, dst+j*out, 1, n, path);
            else std::memcpy(dst+j*out, src+i*step, n*out);
        });
    }
}

void execute_tile(const Program& p, const TilePlan& plan, size_t index, const byte* src, Outputs outputs,
                  byte* scratch, CpuPath& path, const Kernel* kernel) {
    if ((p.halo || p.whole_frame) && p.input.rank() != 2) {
        execute_nd_tile(p, plan, index, src, outputs, scratch, path, kernel);
        return;
    }
    size_t x = 0, right = p.width, y = 0, bottom = p.height;
    if (plan.tiles > 1 && p.halo && plan.across == 1) {
        const auto rows = p.height / plan.tiles, extra = p.height % plan.tiles;
        y = index*rows + std::min(index, extra);
        bottom = y + rows + (index < extra);
    } else if (plan.tiles > 1) {
        x = index % plan.across * plan.cols;
        right = std::min(x + plan.cols, p.width);
        y = index / plan.across * plan.rows;
        bottom = std::min(y + plan.rows, p.height);
    }
    if (p.shared_read) {
        const View v{src + y*pixel_size(p.input), 1, bottom-y, p.input.channels, p.input.dtype};
        const auto common = std::span<const Action>(p.chains.front().code).first(p.common);
        scan(v, [&](size_t i, auto& loaded) {
            expression(loaded, common, [&](const auto& shared) {
                for (size_t b = 0; b < p.chains.size(); ++b) {
                    const auto& branch = p.chains[b];
                    const auto suffix = std::span<const Action>(branch.code).subspan(p.common);
                    auto values = shared;
                    expression(values, suffix, [&](const auto& result) {
                        store(static_cast<byte*>(outputs[b]), y+i, branch.output.dtype, result);
                    }, y + i);
                }
            }, y + i);
        });
        return;
    }
    if (p.shared_derivatives) {
        const auto run = [&](const auto* pixels) {
            slimcv::detail::gradient_masks_into(pixels, p.height, p.width, y, bottom, x, right,
                                               p.mask(outputs, 0, y), p.mask(outputs, 1, y));
        };
        if (p.input.dtype == DType::f32) run(reinterpret_cast<const float*>(src));
        else run(reinterpret_cast<const double*>(src));
        path.bits |= CpuPath::shared_derivatives;
        return;
    }
    // A mixed fan-out consumes the tile while the source is still resident,
    // recycling its two scratch slots across every outgoing dependency.
    for (size_t b = 0; b < p.chains.size(); ++b)
        execute_chain(p, p.chains[b], plan, y, x, bottom, right, src, static_cast<byte*>(outputs[b]),
                      scratch, path, kernel);
}

bool execute_volume(const Chain& chain, const View& input, void* output, int workers, resource::Store& store) {
    const auto& op = chain.ops.front();
    const auto radius = chain.stages.front().radius;
    const auto taps = 2*radius+1;
    const auto kernel = prepare_kernel({op.parameter, radius}, store);
    const auto border = nd_border(op.border);
    const auto shape = input.shape();
    const auto run = [&](auto* dst) {
        using T = std::remove_pointer_t<decltype(dst)>;
        return slimcv::detail::gaussian_volume_into(static_cast<const T*>(input.data), dst, shape.data(),
            kernel->weights.get(), taps, border, 0.0, workers);
    };
    return input.dtype == DType::f32 ? run(static_cast<float*>(output)) : run(static_cast<double*>(output));
}

template<class T>
void scalar_strided(const byte* src, byte* dst, size_t n, std::ptrdiff_t step, DType type,
                    std::span<const Action> code) {
    scan_blocks(n, [&](size_t i) {
        T value;
        std::memcpy(&value, src + static_cast<std::ptrdiff_t>(i)*step, sizeof(T));
        if constexpr (std::is_same_v<T, U8>) return type == DType::boolean ? double(value != 0) : double(value);
        else return value;
    }, [&](size_t i, auto& values) {
        expression(values, code, [&](const auto& result) { store(dst, i, type, result); });
    });
}

// Partition the live destination, not the requested team's tile count:
// a constrained runtime can start fewer workers. Split wide, shallow planes
// by pixels but keep whole rows when there are enough to balance the team.
CpuPath execute_strided(const Program& p, const TilePlan& plan, const View& input, void* output) {
    const auto& strides = *p.strided;
    const auto& chain = p.chains.front();
    const auto shape = input.shape();
    auto axis = strides.axis;
    auto width = shape[axis];
    const auto step = strides.bytes[axis];
    const auto item = item_size(input.dtype);
    // Join axes only when the next logical element really is one step
    // away. Division avoids overflowing a signed pitch on sparse views.
    while (axis) {
        if (shape[axis-1] != 1) {
            const auto pitch = strides.bytes[axis-1], length = static_cast<std::ptrdiff_t>(width);
            if (pitch / length != step || pitch % length != 0) break;
            width *= shape[axis-1];
        }
        --axis;
    }
    const auto pitch = axis ? strides.bytes[axis-1] : 0;
    const auto plane = axis ? shape[axis-1] : 1;
    const auto emit = [&](const byte* src, byte* dst, size_t n) {
        if (p.row) p.row(src, dst, n, step, chain.ops);
        else if (input.dtype == DType::f32) scalar_strided<float>(src, dst, n, step, input.dtype, chain.code);
        else if (input.dtype == DType::f64) scalar_strided<double>(src, dst, n, step, input.dtype, chain.code);
        else scalar_strided<U8>(src, dst, n, step, input.dtype, chain.code);
    };
#ifdef SLIMCV_AVX2
    const auto lanes = 32 / item;
    const bool transpose = p.row && p.context.simd == "avx2" && width >= lanes &&
                           (pitch == std::ptrdiff_t(item) || pitch == -std::ptrdiff_t(item)) &&
                           (step >= 32 || step <= -32);
#endif
    slimcv::detail::partition_gradient_rows(p.height, width, plan.workers, [&](size_t first, size_t stop, size_t) {
        while (first < stop) {
            const auto first_row = first / width;
            auto row = first_row;
            const auto x = first % width;
            auto* src = static_cast<const byte*>(input.data) + static_cast<std::ptrdiff_t>(x)*step;
            for (auto d = axis; d > 0; --d) {
                const auto index = d == 1 ? row : row % shape[d-1];
                src += static_cast<std::ptrdiff_t>(index)*strides.bytes[d-1];
                if (d > 1) row /= shape[d-1];
            }
            auto* dst = static_cast<byte*>(output) + first*item;
            if (x || stop-first < width) {
                const auto n = std::min(width-x, stop-first);
                emit(src, dst, n);
                first += n;
                continue;
            }
            // Decode outer coordinates once per plane. Neither a signed
            // pitch nor a transpose block may cross the next plane or cut.
            const auto rows = std::min(plane - first_row%plane, (stop-first)/width);
            size_t y = 0;
#ifdef SLIMCV_AVX2
            if (transpose && rows >= lanes) {
                y = rows - rows%lanes;
                backend::vector_detail::transpose_avx2({src, y, width, 1, input.dtype}, dst, pitch, step, chain.ops);
            }
#endif
            for (; y < rows; ++y)
                emit(src + static_cast<std::ptrdiff_t>(y)*pitch, dst + y*width*item, width);
            first += rows*width;
        }
    });
    return {CpuPath::strided | (p.row ? unsigned(CpuPath::vectorized) : 0u)};
}

// Distinct filters can share the six differences. Repeated filters instead
// share the entire rounded magnitude, projecting their thresholds before
// the next Gaussian row reuses the storage. No per-run descriptor allocation.
struct MaskOutputs {
    const Program& program;
    Outputs outputs;

    static void project(const void* context, EdgeFilter filter, size_t y, const void* row) {
        const auto& sinks = *static_cast<const MaskOutputs*>(context);
        const auto& p = sinks.program;
        const View values{row, 1, p.width, 1, p.input.dtype == DType::f32 ? DType::f32 : DType::f64};
        const auto& vector = backend::select_pointwise();
        for (size_t i = 0; i < sinks.outputs.size(); ++i) {
            const auto mask = p.mask(sinks.outputs, i, y);
            if (mask.filter == filter)
                serial_pointwise(values, {Op::greater, mask.threshold}, reinterpret_cast<byte*>(mask.dst), vector);
        }
    }

    CpuPath fast(const TilePlan& plan, const float* src, const Kernel& kernel, byte* scratch) const {
        const auto& p = program;
        const auto w = p.width, r = kernel.spec.radius;
        const auto base = FastGaussian::workspace(w,r);
        const auto block = (plan.stride-base)/(w*sizeof(float))-2;
        slimcv::detail::partition(p.height,plan.workers,[&](size_t first, size_t last, size_t id) {
            slimcv::detail::WorkerScope serial(1);
            auto* workspace = scratch+id*plan.stride;
            FastGaussian blur(w,r,p.chains.front().ops.front().border,kernel.spec.sigma,kernel.weights.get(),workspace);
            auto* slab = reinterpret_cast<float*>(workspace+base);
            size_t kept = 0;
            while (first < last) {
                const auto rows = std::min(block,last-first);
                const size_t above = first != 0, length = above+rows+(first+rows < p.height);
                if (length > kept) blur.run(src,slab+kept*w,p.height,first-above+kept,first-above+length);
                size_t i = 0;
                for (; i+1 < outputs.size(); i += 2)
                    slimcv::detail::gradient_masks_into(slab,length,w,above,above+rows,0,w,
                        p.mask(outputs,i,first),p.mask(outputs,i+1,first));
                if (i < outputs.size()) {
                    const auto target = p.mask(outputs,i,first);
                    slimcv::detail::gradient_greater_into(slab,target.dst,length,w,above,above+rows,
                                                         target.filter,target.threshold);
                }
                first += rows;
                if (first == last) break;
                std::copy_n(slab+(above+rows-1)*w,2*w,slab);
                kept = 2;
            }
        });
        CpuPath path{CpuPath::gaussian_rows};
        if (p.shared_derivatives) path.bits |= CpuPath::shared_derivatives;
        return path;
    }

    CpuPath run(const TilePlan& plan, const void* input, const Kernel& kernel, byte* scratch) const {
        if (kernel.spec.precision == GaussianPrecision::fast)
            return fast(plan,static_cast<const float*>(input),kernel,scratch);
        const auto& p = program;
        const bool rgb = p.input.dtype == DType::u8;
        std::array<slimcv::detail::GradientMask, 3> filters;
        size_t count = 0;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto mask = p.mask(outputs, i);
            size_t j = 0;
            while (j < count && filters[j].filter != mask.filter) ++j;
            if (j == count) filters[count++] = mask;
            else filters[j].dst = nullptr;
        }
        if (count < outputs.size())
            std::partition(filters.begin(), filters.begin()+count, [](const auto& f) { return f.dst != nullptr; });
        const slimcv::detail::GaussianMaskStrip strip{p.height, p.width, kernel.spec.radius, kernel.weights.get(),
            p.chains.front().ops[size_t(rgb)].border, {filters.data(), count}, this, project};
        dispatch_numeric(p.input.dtype, input, [&](const auto* pixels) {
            strip.run(pixels, scratch, plan.stride, plan.workers);
        });
        CpuPath path{rgb ? CpuPath::rgb_rows : CpuPath::gaussian_rows};
        if (p.shared_derivatives) path.bits |= CpuPath::shared_derivatives;
        return path;
    }
};

// A flat team has at least 8192 sites per requested worker. Round only
// interior cuts to output cache lines, or pages for long spans.
template<class F>
void partition_span(size_t n, int workers, const void* output, size_t pixel, const F& run) {
    if (workers == 1) return run(0, n, 0);
    const auto alignment = n*pixel / size_t(workers) >= small_cache ? backend::pointwise_page : backend::pointwise_line;
    const auto grain = alignment / pixel;
    const auto prefix = (reinterpret_cast<std::uintptr_t>(output) & (alignment-1)) / pixel;
    const auto cut = [&](size_t i) { return ((i + prefix + grain/2) & ~(grain-1)) - prefix; };
    slimcv::detail::partition(n, workers, [&](size_t begin, size_t end, size_t id) {
        run(begin ? cut(begin) : 0, end == n ? n : cut(end), id);
    });
}

CpuPath execute(const Program& p, TilePlan& plan, const View& input, Outputs outputs, byte* scratch,
                resource::Store& store) {
    if (p.strided) return execute_strided(p, plan, input, outputs.front());
    const auto* src = static_cast<const byte*>(input.data);
    if (p.row) {
        const auto pixel = item_size(input.dtype);
        auto* dst = static_cast<byte*>(outputs.front());
        partition_span(p.height, plan.workers, dst, pixel, [&](size_t first, size_t stop, size_t) {
            p.row(src + first*pixel, dst + first*pixel, stop-first, std::ptrdiff_t(pixel), p.chains.front().ops);
        });
        return {CpuPath::vectorized};
    }
    // The whole-frame SDK builds short kernels once on its stack. Retain
    // coefficients for repeated tiles, siblings and larger heap tables.
    const bool local = p.single_stage && (!p.fast_direct || plan.tiles == 1) &&
                       p.cached_kernel.radius <= slimcv::detail::gaussian_local_radius;
    const auto kernel = p.cached_kernel.radius && !local ? prepare_kernel(p.cached_kernel, store) : nullptr;
    if (p.band_stride) return MaskOutputs{p, outputs}.run(plan, input.data, *kernel, scratch);
    if (plan.tiles == 1) {
        slimcv::detail::WorkerScope scope(plan.workers);
        if (plan.volume && execute_volume(p.chains.front(), input, outputs.front(), plan.workers, store))
            return {CpuPath::volume};
        CpuPath path;
        if (p.single_stage) {
            // The whole destination is the stage's output: no tile bounds,
            // halo, packing, scratch slots or branch traversal are needed.
            const auto& chain = p.chains.front();
            const auto& s = chain.stages.front();
            auto* dst = static_cast<byte*>(outputs.front());
            if (s.cropped) {
                // The SDK's optional sub-cutoff band request is in/out.
                // Keep the schedule key separate from the actual team.
                int team = plan.workers;
                apply_rows(chain, s, src, dst, p.height, p.width, 0, p.height, kernel.get(), false, scratch,
                           p.band_trials && team > 1 ? &team : nullptr);
            } else if (p.context.simd.empty() ||
                       (plan.workers == 1 && input.rank() == 1 && gradient(chain.ops[s.first].op)))
                serial_native(input, chain.ops[s.first], s.radius, false, dst, p.context.avx);
            else {
                // Preserve signed line derivatives; a 1 x N image is 2D.
                const auto full_shape = input.shape();
                const std::span<const size_t> spatial_span(
                    full_shape.data(),
                    (s.radius || s.whole) && input.rank() != 2 ? input.rank() : size_t(input.rank() == 1 ? 1 : 0));
                apply(chain, s, src, dst, p.height, p.width, path, spatial_span);
            }
        } else {
            execute_tile(p, plan, 0, src, outputs, scratch, path, kernel.get());
        }
        return path;
    }
    const bool flat = !p.halo && !p.whole_frame && p.single_stage;
    std::exception_ptr failure;
    std::mutex lock;
    std::atomic<unsigned> used{0};
    const auto run = [&](size_t begin, size_t end, size_t id) {
        slimcv::detail::WorkerScope scope(1);
        auto* workspace = scratch ? scratch + id*plan.stride : nullptr;
        try {
            CpuPath path;
            if (flat) {
                const auto& chain = p.chains.front();
                const auto& s = chain.stages.front();
                apply(chain, s, src + begin*s.pixel_in, static_cast<byte*>(outputs.front()) + begin*s.pixel_out,
                      end - begin, 1, path, {}, begin);
            } else {
                for (size_t i = begin; i < end; ++i)
                    execute_tile(p, plan, i, src, outputs, workspace, path, kernel.get());
            }
            if (path.bits) used.fetch_or(path.bits, std::memory_order_relaxed);
        } catch (...) {
            std::lock_guard guard(lock);
            if (!failure) failure = std::current_exception();
        }
    };
    if (flat) partition_span(p.height, plan.workers, outputs.front(), p.chains.front().stages.front().pixel_out, run);
    else slimcv::detail::partition(plan.tiles, plan.workers, run);
    if (failure) std::rethrow_exception(failure);
    return {used.load(std::memory_order_relaxed)};
}

// Include both idle and checked-out storage across engines. This is a
// scheduling hint, not an allocation limit: exactness guards take priority.
std::atomic<size_t> live_workspace{0};
struct Release {
    size_t bytes = 0;
    void operator()(byte* ptr) const noexcept {
        delete[] ptr;
        live_workspace.fetch_sub(bytes, std::memory_order_relaxed);
    }
};
using Workspace = std::unique_ptr<byte[], Release>;
size_t capacity(const Workspace& w) { return w ? w.get_deleter().bytes : 0; }

bool reduce_pressure(const Program& p, TilePlan& plan, size_t available) {
    const auto original = plan.workspace_bytes();
    if (original <= available) return false;
    auto compact = plan;
    for (size_t i = 0; i < p.count; ++i) {
        const auto& trial = p.candidates[i].schedule;
        if (trial.tiles > 1 && trial.stride < compact.stride) compact = trial;
    }
    if (compact.tiles > 1 && compact.stride)
        compact.workers = int(std::min(size_t(compact.workers), std::max(size_t{1}, available/compact.stride)));
    if (compact.workspace_bytes() >= original) return false;
    plan = p.band_stride || p.fast_direct ? p.balance(compact, size_t(compact.workers)) : compact;
    return true;
}

struct Report {
    View input{};
    TilePlan schedule{};
    size_t operations = 0, passes = 0, branches = 0, halo = 0, samples = 0, choices = 0;
    size_t cache = 0, budget = 0;
    bool shared_read = false, guarded = false, inplace = false, fallback = false, pressure = false;
    CpuPath path;
    std::string_view simd;
    double micros = 0;
    bool direct_timing = false;
    int workers = 1;
    size_t cuda_payload = 0, cuda_transfer = 0, cuda_prefix = 0;
    double cuda_estimate = 0, cuda_setup = 0;
    unsigned gaussian_modes = 0;
    bool vulkan = false;
};
} // namespace

bool can_stream_gaussian_masks(const View& input, Branches branches) {
    if (input.rank() != 2 || branches.size() < 2) return false;
    const auto ctx = checked_context(input);
    return !explicit_gpu(ctx.device) && mask_backend(input, ctx, backend::vector_backend()) &&
           gaussian_mask_stride(input, branches, ctx.limit);
}

struct ImageEngine::State {
    std::mutex mutex;
    std::vector<std::shared_ptr<Program>> recent;
    resource::Store gaussian_resources;
    Workspace idle;
    Report last;

    // A ticket identifies one published report across engines and threads.
    // Only the publishing thread reads its local key; last stays mutex-protected.
    std::atomic<std::uint64_t> dense_ticket{0};

    // Keep observations across alternating layouts and owning/caller-owned
    // runs. These records contain neither execution plans nor user pointers.
    struct DirectTiming : Timing {
        Shape shape;
        DType dtype;
        Transform op;
        Context context;
    };
    std::array<DirectTiming, recent_limit> direct;
    size_t observed = 0;

    void observe(Timing& t, bool competing = false) {
        // The first trial can fault in output pages or start a worker team.
        // Report it, but seed competing schedules' warm estimates on the second.
        const bool seed = !t.samples || (competing && t.samples == 1);
        t.micros = seed ? last.micros : Timing::smooth(t.micros, last.micros);
        last.samples = ++t.samples;
        last.micros = t.micros;
    }

    void observe_direct(const Transform& op, const Context& ctx) {
        const auto shape = last.input.shape();
        const auto end = direct.begin()+observed;
        auto it = std::find_if(direct.begin(), end, [&](const DirectTiming& t) {
            return t.dtype == last.input.dtype && t.shape == shape && same_op(t.op, op) && t.context == ctx;
        });
        if (it == end) {
            if (observed < direct.size()) ++observed;
            it = direct.begin()+observed-1;
            *it = {{}, shape, last.input.dtype, op, ctx};
        }
        if (it != direct.begin()) std::rotate(direct.begin(), it, it+1);
        last.direct_timing = true;
        observe(direct.front());
    }

    // Dense submissions have no leading axes; channels follow from the op.
    struct Repeat {
        std::uint64_t ticket;
        unsigned remaining;
        Controls controls;
        const backend::PointwiseBackend* vector;
        size_t height, width, rank;
        DType dtype;
        Transform op;
    };

    static Repeat& local_repeat() {
        static constinit thread_local Repeat repeat{};
        return repeat;
    }

    bool repeated(const Repeat& r, const Controls& controls, const Transform& op, DType dtype,
                  size_t h, size_t w, size_t rank, const backend::PointwiseBackend* vector = nullptr) const {
        return r.remaining && dense_ticket.load(std::memory_order_relaxed) == r.ticket &&
               r.controls == controls && r.vector == vector && r.dtype == dtype &&
               r.height == h && r.width == w && r.rank == rank && same_op(r.op, op);
    }

    void run_dense(const View& input, const Transform& op, void* output, Controls controls, Repeat& repeat) {
        if (!direct_cpu(input, {&op, 1}, controls)) {
            check_layout(input);
            check_buffer(input);
            return run_planned_into(input, {&op, 1}, output, controls);
        }
        run_direct(input, op, unary_radius(op), output, controls, &repeat);
    }

    void run_direct(const View& input, const Transform& op, size_t radius, void* output, Controls controls,
                    Repeat* repeat = nullptr) {
        const auto* vector = sdk_only(op.op, input.dtype) ? nullptr : &backend::select_pointwise();
        const bool copy = identity(op, input.dtype, input.rank(), radius);
        auto* dst = static_cast<byte*>(output);
        const auto execute = [&]() -> CpuPath {
            if (!copy && vector) return serial_pointwise(input, op, dst, *vector);
            serial_native(input, op, radius, copy, dst, controls.avx);
            return {};
        };
        // The validated layout, transform and current backend completely
        // determine the dispatch. Unsampled calls need neither clock nor plan.
        if (repeat && repeated(*repeat, controls, op, input.dtype, input.height, input.width, input.rank(), vector)) {
            execute();
            --repeat->remaining;
            return;
        }
        const auto start = Clock::now();
        const auto path = execute();
        const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        report_direct(input, op, radius, copy, controls, vector, path, elapsed, repeat);
    }

    void report_direct(const View& input, const Transform& op, size_t radius, bool copy, Controls controls,
                       const backend::PointwiseBackend* vector, CpuPath path, double elapsed, Repeat* repeat) {
        const Context ctx{controls, 0, vector ? vector->name : std::string_view{}};
        std::lock_guard guard(mutex);
        // The last direct report and the first timing record share a key.
        // Repeated submissions only change its measured time and sample count.
        if (last.direct_timing && same_layout(last.input, input) && same_op(direct.front().op, op) &&
            direct.front().context == ctx && last.path.bits == path.bits) {
            last.micros = elapsed;
            observe(direct.front());
        } else {
            const auto halo = std::min(radius, std::max(input.height, input.width));
            const TilePlan plan{halo ? input.height : input.height*input.width, halo ? input.width : 1, 1, 1, 0, 0, 1};
            const auto simd = path.has(CpuPath::vectorized) ? ctx.simd :
                              sdk_backend(ctx.avx && (halo || sdk_pointwise(op.op, input.dtype)));
            last = {input, plan, 1, size_t(!copy), 1, halo, 1, 1, small_cache, team_budget(small_cache, ctx.limit),
                    false, false, false, false, false, path, simd, elapsed};
            last.input.data = nullptr;
            last.gaussian_modes = gaussian_mode(op);
            observe_direct(op, ctx);
        }
        std::uint64_t ticket = 0;
        if (repeat && last.samples >= 4) {
            static std::atomic<std::uint64_t> next{1};
            ticket = next.fetch_add(1, std::memory_order_relaxed);
            *repeat = {ticket, 31, controls, vector, input.height, input.width, input.rank(), input.dtype, op};
        }
        dense_ticket.store(ticket, std::memory_order_relaxed);
    }

    std::shared_ptr<Program> get(const View& v, Branches branches,
                                 std::uintptr_t output_alignment = alignof(std::max_align_t), bool inplace = false) {
        return prepare(v, branches, checked_context(v, inplace), output_alignment);
    }

    std::shared_ptr<Program> prepare(const View& v, Branches branches, Context ctx, std::uintptr_t output_alignment,
                                     const std::optional<Strides>& strides = std::nullopt) {
        check_aux_buffers(v, branches, ctx.inplace);
        if (ctx.limit > 1 && v.height*v.width >= min_tuned_pixels) ctx.limit = cost::team_limit(ctx.limit);
        // Use the same SDK dispatch and timing key for owning and direct
        // destinations. Chains and in-place operations still use the vector VM.
        const backend::PointwiseBackend* vector = nullptr;
        if (strides || branches.size() != 1 || !direct_cpu(v, branches.front(), ctx) ||
            !sdk_only(branches.front().front().op, v.dtype)) {
            vector = &backend::select_pointwise();
            ctx.simd = vector->name;
        }
        const auto addresses = reinterpret_cast<std::uintptr_t>(v.data) | output_alignment;
        ctx.alignment = size_t{1} << std::min(6, std::countr_zero(addresses));
        // The rounded Gaussian radius is itself part of the compiled layout.
        if (!ctx.standard_fp) return std::make_shared<Program>(v, branches, ctx, strides, vector);
        if (explicit_gpu(ctx.device) && !strides && !ctx.inplace &&
            std::none_of(branches.begin(), branches.end(), [](Ops ops) { return ops.empty(); }))
            ctx.cuda = std::all_of(branches.begin(), branches.end(), [&](Ops ops) {
                return backend::gpu_supports(v, ops);
            });
        const auto lookup = [&]() -> std::shared_ptr<Program> {
            const auto found = std::find_if(recent.begin(), recent.end(),
                [&](const auto& p) { return p->matches(v, branches, ctx, strides); });
            if (found == recent.end()) return {};
            std::rotate(recent.begin(), found, found+1);
            return recent.front();
        };
        {
            std::lock_guard guard(mutex);
            if (auto hit = lookup()) return hit;
        }
        // Hardware discovery, tuning I/O and device setup must not block
        // unrelated cached work. Concurrent first callers share the winner.
        auto p = std::make_shared<Program>(v, branches, ctx, strides, vector);
        if (p->operations <= 4096 && branches.size() <= 256) {
            std::lock_guard guard(mutex);
            if (auto hit = lookup()) return hit;
            if (recent.size() == recent_limit) recent.pop_back();
            recent.insert(recent.begin(), p);
        }
        return p;
    }

    void run_planned_into(const View& input, Ops ops, void* output, Controls controls) {
        const Branches branches{&ops, 1};
        const Outputs outputs{&output, 1};
        auto p = prepare(input, branches, {controls, 0, {}}, reinterpret_cast<std::uintptr_t>(output));
        auto target = p->chains.front().output;
        target.data = output;
        check_target(input, target, branches, outputs);
        run(*p, input, outputs);
    }

    void run(Program& p, const View& input, Outputs outputs) {
        Workspace workspace;
        auto* accelerated = p.device_trials(input);
        const auto choice = p.choose(mutex, accelerated);
        auto plan = p.candidates[choice].schedule;
        const auto start = Clock::now();
        backend::GpuGroupStats group;
        if (plan.cuda) plan.workers = p.context.limit;
        const bool gpu = plan.cuda && (p.device_branches.empty()
            ? backend::gpu_run(input, p.chains.front().ops, outputs.front(), &plan.workers)
            : backend::gpu_run_group(input, p.device_branches, outputs, plan.workers, group));
        const bool fallback = !gpu && (plan.cuda || explicit_gpu(p.context.device));
        if (plan.cuda && !gpu) {
            if (accelerated) {
                std::lock_guard guard(mutex);
                // A declined result published no pixels. Use the trained
                // CPU winner, and let it serve a full window before retrying.
                p.retry_device = accelerated->tickets + scheduler::WarmWindow::group;
                plan = p.candidates[*p.host.learned].schedule;
            } else plan = p.candidates[0].schedule;
        }
        bool pressure = false;
        if (plan.stride) {
            const auto used = live_workspace.load(std::memory_order_relaxed);
            const auto free = shared_budget - std::min(shared_budget, used);
            if (free < plan.workspace_bytes()) {
                std::lock_guard guard(mutex);
                pressure = reduce_pressure(p, plan, std::max(free, capacity(idle)));
            }
        }
        const bool guarded = plan.tiles > 1 && p.requires_whole(input);
        if (guarded) {
            plan = p.layout(p.height, p.width);
            if (p.height*p.width >= slimcv::detail::parallel_min) plan.workers = p.context.limit;
        }
        CpuPath path;
        int workers = plan.workers;
        if (!gpu) {
            if (plan.stride) {
                const auto required = plan.workspace_bytes();
                {
                    std::lock_guard guard(mutex);
                    if (capacity(idle) >= required) workspace = std::move(idle);
                }
                if (!workspace) {
                    workspace = Workspace(new byte[required], Release{required});
                    live_workspace.fetch_add(required, std::memory_order_relaxed);
                }
            }
            const fp::Controls controls(plan.workers > 1);
            path = execute(p, plan, input, outputs, workspace.get(), gaussian_resources);
            workers = controls.workers(plan.workers);
        }
        const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        const std::string_view simd = gpu ? "none" : path.has(CpuPath::vectorized) ? p.context.simd : p.sdk_simd;
        std::lock_guard guard(mutex);
        if (capacity(workspace) <= retained_bytes && capacity(workspace) > capacity(idle) &&
            live_workspace.load(std::memory_order_relaxed) <= shared_budget) idle = std::move(workspace);
        dense_ticket.store(0, std::memory_order_relaxed);
        last = {p.input, plan, p.operations, p.shared_read || p.strided ? 1 : p.passes, p.chains.size(), p.halo,
                1, guarded ? 1 : p.count + (accelerated != nullptr), p.cache, p.budget, p.shared_read, guarded, p.context.inplace,
                fallback, pressure, path, simd, elapsed};
        last.workers = workers;
        last.gaussian_modes = p.gaussian_modes;
        last.vulkan = gpu && p.context.device == Device::vulkan;
        if (p.device_cost) {
            last.cuda_payload = p.device_cost.payload;
            last.cuda_transfer = p.device_cost.transfer;
            last.cuda_estimate = device_history.estimate(p.device_cost);
            if (accelerated) last.cuda_setup = p.device_setup_us;
        }
        if (gpu && !p.device_branches.empty()) {
            last.shared_read = false; // not the CPU's single-pass expression loop
            last.passes = group.launches;
            last.cuda_payload = group.payload;
            last.cuda_transfer = group.transfer;
            last.cuda_prefix = group.prefix;
        }
        if (path.has(CpuPath::rgb_rows) || path.has(CpuPath::gaussian_rows)) last.passes = 1;
        if (!guarded && !fallback && !pressure && (!plan.volume || path.has(CpuPath::volume))) {
            if (!p.strided && p.chains.size() == 1 && direct_cpu(input, p.chains.front().ops, p.context))
                return observe_direct(p.chains.front().ops.front(), p.context);
            auto& selected = p.candidates[choice];
            observe(selected, p.count > 1 || p.device_cost);
            if (p.count == 1 && !p.device_cost) return;
            constexpr auto group = scheduler::WarmWindow::group;
            if (!gpu) {
                if (p.warm_trials) selected.rank(elapsed, p.short_job && workers > 1);
                const bool completed = selected.samples == p.trial_size();
                if (completed) ++p.trained;
                if (p.trained != p.count) return;
                const auto best = p.best();
                p.host.publish(best, p.count);
                if (p.device_cost && !accelerated &&
                    (completed || selected.samples == group || selected.samples % 16 == 0)) {
                    const auto& winner = p.candidates[best];
                    if (device_history.probe(p.device_cost, p.score(winner), winner.samples)) {
                        auto idle = DeviceProbe::cpu;
                        p.probe_cuda.compare_exchange_strong(idle, DeviceProbe::requested);
                    }
                }
            } else if (accelerated) {
                // The tuning store can change during a device window.
                p.host.publish(*p.host.learned, p.count);
                const auto median = selected.rank(elapsed, true);
                if (selected.samples % group == 0) device_history.observe(p.device_cost, median);
            }
            if (accelerated && p.candidates[p.count].samples >= group) {
                const auto cpu = *p.host.learned;
                const auto best = p.candidates[p.count].score < p.score(p.candidates[cpu]) ? p.count : cpu;
                accelerated->publish(best, p.count+1);
            }
        }
    }
};

View View::from_shape(const void* data, std::span<const size_t> spatial, DType dtype, size_t channels) {
    const auto pixels = slimcv::detail::image_pixels(spatial, channels);
    item_size(dtype);
    View result{data, pixels/spatial.back(), spatial.back(), channels, dtype};
    result.spatial_rank = spatial.size();
    if (spatial.size() > 2) std::copy_n(spatial.begin(), spatial.size()-1, result.leading.begin());
    return result;
}

Image::Image(View layout, Uninitialized) : shape_(layout), data_(new byte[bytes(layout)]) {}
Image::Image(View v) : Image(ImageEngine::output_spec(v, {}), Uninitialized{}) {
    std::memcpy(data(), v.data, bytes(v));
}
Image::Image(View v, std::shared_ptr<void> owner)
    : shape_(v), data_(std::move(owner), static_cast<byte*>(const_cast<void*>(v.data))), borrowed_(true) {}

Image Image::borrow(View v, std::shared_ptr<void> owner) {
    check_layout(v);
    check_buffer(v);
    if (!owner.use_count()) throw std::invalid_argument("borrowed image requires a lifetime owner");
    return Image(v, std::move(owner));
}

ImageEngine::ImageEngine() : state_(std::make_shared<State>()) {}

bool ImageEngine::cuda_requested() { return requested_device() == Device::cuda; }

View ImageEngine::infer_layout(View v, Ops ops) {
    check_layout(v);
    v.data = nullptr;
    for (const auto& op : ops) advance_layout(v, op, false);
    return v;
}

size_t ImageEngine::byte_size(View v) {
    check_layout(v);
    return bytes(v);
}

bool ImageEngine::can_run_inplace(View v, Ops ops) {
    try {
        check_layout(v);
        for (const auto& op : ops) advance_layout(v, op, true);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::overflow_error&) {
        return false;
    }
}

View ImageEngine::output_spec(View input, Ops ops) {
    const auto spec = infer_layout(input, ops);
    check_buffer(input);
    check_aux_buffers(input, {&ops, 1});
    return spec;
}

Image ImageEngine::run(View input, Ops ops) {
    const auto ctx = checked_context(input);
    if (direct_cpu(input, ops, ctx)) {
        auto target = input;
        const auto radius = advance_layout(target, ops.front(), false);
        target.data = nullptr;
        Image result(target, Image::Uninitialized{});
        state_->run_direct(input, ops.front(), radius, result.data(), ctx);
        return result;
    }
    auto p = state_->prepare(input, {&ops, 1}, ctx, alignof(std::max_align_t));
    Image result(p->chains.front().output, Image::Uninitialized{});
    auto* dst = result.data();
    state_->run(*p, input, {&dst, 1});
    return result;
}

std::vector<Image> ImageEngine::run_horizontal(View input, Branches branches) {
    if (branches.empty()) throw std::invalid_argument("horizontal execution requires at least one branch");
    auto p = state_->get(input, branches);
    std::vector<Image> results;
    std::vector<void*> outputs;
    results.reserve(branches.size());
    outputs.reserve(branches.size());
    for (const auto& chain : p->chains) {
        results.push_back(Image(chain.output, Image::Uninitialized{}));
        outputs.push_back(results.back().data());
    }
    state_->run(*p, input, outputs);
    return results;
}

void ImageEngine::run_horizontal_into(View input, Branches branches, Outputs outputs) {
    if (branches.empty() || outputs.size() != branches.size())
        throw std::invalid_argument("expected one output per image branch");
    std::uintptr_t addresses = 0;
    for (auto* dst : outputs) addresses |= reinterpret_cast<std::uintptr_t>(dst);
    auto p = state_->get(input, branches, addresses);
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto target = p->chains[i].output;
        target.data = outputs[i];
        check_target(input, target, branches, outputs);
        for (size_t j = 0; j < i; ++j) {
            auto prior = p->chains[j].output;
            prior.data = outputs[j];
            if (overlaps(prior, target)) throw std::invalid_argument("image outputs must not overlap");
        }
    }
    state_->run(*p, input, outputs);
}

void DenseUnary::run(ImageEngine& engine, const View& input, const Transform& op, void* output) {
    auto& state = *engine.state_;
    state.run_dense(input, op, output, current_controls(), state.local_repeat());
}

void DenseUnary::run_plane(ImageEngine& engine, const Transform& op, DType dtype, size_t h, size_t w,
                           const void* src, void* dst) {
    auto& state = *engine.state_;
    auto& repeat = state.local_repeat();
    // A published plane has standard FP and the process-wide SDK ISA.
    // Only the worker limit, device and arithmetic controls can change.
    const auto device = requested_device();
    const auto limit = slimcv::detail::worker_limit();
    const auto standard = resource::standard_fp();
    if (repeat.remaining && state.dense_ticket.load(std::memory_order_relaxed) == repeat.ticket &&
        repeat.controls.device == device && repeat.controls.limit == limit && standard &&
        repeat.dtype == dtype && repeat.height == h && repeat.width == w && repeat.rank == 2 &&
        repeat.op.op == op.op) [[likely]] {
        --repeat.remaining;
        return serial_plane(op, dtype, h, w, src, dst, repeat.controls.avx);
    }
    const Controls controls{limit, device, false, has_avx2(), standard};
    state.run_dense({src, h, w, op.op == Op::rgb2gray ? 3u : 1u, dtype}, op, dst, controls, repeat);
}

void DenseUnary::run_strided(ImageEngine& engine, const View& input, Ops ops,
                             const std::ptrdiff_t* byte_strides, void* output) {
    // The source has already been bounded on both sides of its origin.
    // In particular, checking a forward dense span here would be incorrect.
    auto target = input;
    target.data = output;
    check_buffer(target);
    if (overlaps(target, ops)) throw std::invalid_argument("image output must not overwrite execution descriptors");

    Strides strides;
    const auto shape = input.shape();
    for (size_t d = 0; d < input.rank(); ++d) {
        if (shape[d] == 1) continue; // even PTRDIFF_MIN is legal on a singleton
        strides.bytes[d] = byte_strides[d];
        strides.axis = d;
    }
    const Context ctx{current_controls(), 0, {}};
    auto p = engine.state_->prepare(input, {&ops, 1}, ctx, reinterpret_cast<std::uintptr_t>(output), strides);
    engine.state_->run(*p, input, {&output, 1});
}

void ImageEngine::run_into(View input, Ops ops, void* output) {
    const auto ctx = checked_context(input);
    if (!direct_cpu(input, ops, ctx)) return state_->run_planned_into(input, ops, output, ctx);
    const auto& op = ops.front();
    auto target = input;
    const auto radius = advance_layout(target, op, false);
    target.data = output;
    check_target(input, target, {&ops, 1}, {&output, 1});
    state_->run_direct(input, op, radius, output, ctx);
}

void ImageEngine::run_inplace(View input, Ops ops, void* output) {
    if (input.data != output) throw std::invalid_argument("in-place output must exactly alias the input");
    auto p = state_->get(input, {&ops, 1}, reinterpret_cast<std::uintptr_t>(output), true);
    state_->run(*p, input, {&output, 1});
}

std::string ImageEngine::explain() const {
    Report r;
    {
        std::lock_guard guard(state_->mutex);
        r = state_->last;
    }
    if (!r.input.height) return "adaptive image executor: awaiting input";
    const auto& plan = r.schedule;
    const char* type = r.input.dtype == DType::u8 ? "u8" : r.input.dtype == DType::f32 ? "f32"
                     : r.input.dtype == DType::f64 ? "f64" : "bool";
    std::ostringstream out;
    const auto dimensions = [&](const Shape& shape) {
        for (size_t d = 0; d < r.input.rank(); ++d) {
            if (d) out << 'x';
            out << shape[d];
        }
    };
    out << type << ' ';
    dimensions(r.input.shape());
    out << 'x' << r.input.channels << ' '
        << (plan.tiles > 1 ? (r.operations > 1 ? "fused tiled" : "tiled") : r.passes > 1 ? "staged" : "direct")
        << " stages=" << r.operations << " passes=" << r.passes << " tile=";
    if (r.halo && r.input.rank() != 2) dimensions(plan.block[0] ? plan.block : r.input.shape());
    else out << plan.rows << 'x' << plan.cols;
    out << " tiles=" << plan.tiles << " halo=" << r.halo << " workers=" << r.workers << " simd=" << r.simd
        << " backend=" << (plan.cuda ? (r.vulkan ? "vulkan" : "cuda") : "cpu") << " scratch_bytes=" << plan.workspace_bytes()
        << " cache_target_bytes=" << r.cache << " team_budget_bytes=" << r.budget << " candidates=" << r.choices
        << " samples=" << r.samples << " mean_us=" << r.micros;
    if (r.workers != plan.workers) out << " requested_team=" << plan.workers;
    if (r.cuda_payload) {
        out << " cuda_payload_bytes=" << r.cuda_payload << " cuda_transfer_bytes=" << r.cuda_transfer;
        if (r.cuda_estimate) out << " cuda_estimate_us=" << r.cuda_estimate;
        if (r.cuda_setup) out << " cuda_probe_setup_us=" << r.cuda_setup;
        if (r.cuda_prefix) out << " cuda_prefix_stages=" << r.cuda_prefix;
    }
    if (r.input.rank() != 2) out << " rank=" << r.input.rank();
    if (r.branches > 1) out << " horizontal=" << r.branches;
    if (r.shared_read) out << " shared-read";
    if (r.path.has(CpuPath::shared_derivatives)) out << " shared-derivatives";
    if (r.path.has(CpuPath::strided)) out << " strided";
    if (!r.halo && r.operations > 1 && (r.shared_read || r.branches == 1)) out << " pointwise single-pass";
    if (r.inplace) out << " in-place";
    if (r.halo && plan.tiles > 1 && (!r.path.has(CpuPath::shared_derivatives) || r.path.has(CpuPath::gaussian_rows)))
        out << " recompute=halo";
    if (r.gaussian_modes) out << " precision=" << (r.gaussian_modes == fast_mode ? "fast" :
                                                    r.gaussian_modes == precise_mode ? "precise" : "mixed");
    if (r.path.has(CpuPath::gaussian_rows)) out << " gaussian=streamed";
    if (plan.volume) out << (r.path.has(CpuPath::volume) ? " gaussian=streamed" : " gaussian=whole");
    if (r.path.has(CpuPath::uniform)) out << " gaussian=workspace";
    if (r.path.has(CpuPath::rgb_rows)) out << " rgb=streamed";
    if (r.path.has(CpuPath::factored))
        out << (r.path.has(CpuPath::ordered) ? " gradient=mixed" : " gradient=factored");
    else if (r.path.has(CpuPath::ordered)) out << " gradient=ordered";
    if (r.guarded) out << " whole-frame Gaussian range guard";
    if (r.pressure) out << " shared workspace pressure";
    if (r.fallback) out << " cuda fallback";
    return out.str();
}
} // namespace slimcv::pipeline
