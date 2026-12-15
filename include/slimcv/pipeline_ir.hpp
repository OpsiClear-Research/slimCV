#pragma once

#include "pipeline_catalog.hpp"
#include "pipeline_image.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

namespace slimcv::pipeline {

// The unit of independent work. A pass, iteration, wave or transform axis
// must complete before its successor. Partials retain the kernel's merge order.
enum class Schedule { serial, rows, tiles, partials, passes, blocks, levels, iterations, waves, axes };
struct OperatorInfo {
    Family family = Family::opaque;
    double ops_per_pixel = 0, bytes_per_pixel = 0;
    bool tileable = false, inplace = false;
    std::size_t halo = 0;
    Effect effect = Effect::ordered;
    Layout layout = Layout::unknown;
    Precision precision = Precision::unknown;
    Schedule schedule = Schedule::serial;

    constexpr bool adaptive() const noexcept { return schedule != Schedule::serial; }
};

namespace ir {
// Planning must neither trap on a parameter nor leave new FP flags visible to
// an eager kernel or callback. Keep the caller's rounding mode for the estimate.
// WebAssembly has no dynamic FP environment.
class Environment {
#ifndef __EMSCRIPTEN__
    std::fenv_t saved_;
    bool restore_;
public:
    explicit Environment(bool needed = true) noexcept
        : restore_(needed && std::feholdexcept(&saved_) == 0), held(!needed || restore_) {}
    ~Environment() { if (restore_) std::fesetenv(&saved_); }
#else
public:
    explicit Environment(bool = true) noexcept : held(true) {}
#endif
    const bool held;
    Environment(const Environment&) = delete;
    Environment& operator=(const Environment&) = delete;
};

struct Policy {
    std::string_view name;
    Schedule schedule;
    double ops, bytes;
};

// Cold estimates, not benchmark results. Count a read and a write per dense
// float pass, additional planes for solvers, and indices as well as sparse data.
constexpr Policy policy(Family family) noexcept {
    switch (family) {
    case Family::pointwise: return {"pointwise", Schedule::rows, 3, 8};
    case Family::stencil:   return {"stencil", Schedule::tiles, 18, 12};
    case Family::reduction: return {"reduction", Schedule::partials, 4, 4};
    case Family::separable: return {"separable", Schedule::passes, 36, 16};
    case Family::geometric: return {"geometric", Schedule::blocks, 22, 20};
    case Family::sparse:    return {"sparse", Schedule::levels, 24, 72};
    case Family::iterative: return {"iterative", Schedule::iterations, 240, 192};
    case Family::frontier:  return {"frontier", Schedule::waves, 28, 32};
    case Family::spectral:  return {"spectral", Schedule::axes, 160, 64};
    case Family::opaque:    break;
    }
    return {"opaque", Schedule::serial, 0, 0};
}
} // namespace ir

constexpr std::string_view family_name(Family family) noexcept { return ir::policy(family).name; }

constexpr OperatorInfo describe(const CatalogEntry& entry) noexcept {
    // Plans hold value copies. Do not recognize a forged or modified record,
    // or derive any execution privilege from the spelling of its name.
    if (entry.index >= catalog_entries.size() || entry != catalog_entries[entry.index]) return {};
    const auto p = ir::policy(entry.family);
    OperatorInfo info{entry.family, p.ops, p.bytes, false, false, entry.halo, entry.behavior,
                      entry.layout, entry.precision};
    if (entry.behavior != Effect::guarded) return info;
    info.schedule = p.schedule;
    // The adapter invokes its original function once on the caller's thread.
    // Never tile, reuse its buffer or move that call across another effect.
    switch (entry.rule) {
    case InputRule::bytes:
        // The guarded mean reads and sums each byte once. Other byte
        // reductions can build histograms or write an entire output plane.
        if (entry.name == "filters.threshold_mean") info.ops_per_pixel = info.bytes_per_pixel = 1;
        break;
    case InputRule::rgb: case InputRule::rgba: case InputRule::color:
        info.ops_per_pixel = entry.layout == Layout::gray ? 5 : 18;
        info.bytes_per_pixel = entry.layout == Layout::gray ? 11 : 27;
        break;
    case InputRule::rank: case InputRule::rank_median:
    case InputRule::rank_histogram: info.ops_per_pixel = 64; break;
    case InputRule::ssim: info.ops_per_pixel = 80; info.bytes_per_pixel = 48; break;
    case InputRule::ridge: case InputRule::ridge_nd: info.ops_per_pixel = 600; info.bytes_per_pixel = 240; break;
    case InputRule::dog: info.ops_per_pixel *= 2; info.bytes_per_pixel *= 2; break;
    case InputRule::flow: case InputRule::flow_ilk:
        info.ops_per_pixel *= 4; info.bytes_per_pixel *= 4; break;
    default: break;
    }
    return info;
}

inline OperatorInfo describe(Transform op) noexcept {
    if (!op.valid_precision()) return {};
    using P = Precision;
    auto native = [](Family family, double ops, double bytes, std::size_t halo = 0,
                     P precision = P::preserve, bool inplace = false, Layout layout = Layout::preserve) {
        return OperatorInfo{family, ops, bytes, true, inplace, halo, Effect::pure, layout,
                            precision, ir::policy(family).schedule};
    };
    switch (op.op) {
    case Op::gaussian: {
        ir::Environment env;
        if (!env.held) return {};
        // Keep invalid transforms out of rewrites; ImageEngine reports the
        // actual validation error at the transform's original program point.
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            !std::isfinite(op.parameter) || op.parameter < 0 || !std::isfinite(op.truncate) || op.truncate < 0)
            return {};
        const double radius = op.parameter <= 1e-15 ? 0 : std::floor(op.parameter * op.truncate + .5);
        if (!std::isfinite(radius) || radius > 100000) return {};
        // Two passes, each a multiply and add for each tap.
        return native(Family::separable, 4 * (2 * radius + 1), 16, static_cast<std::size_t>(radius),
                      op.precision == GaussianPrecision::fast ? P::f32 : P::normalized);
    }
    case Op::sobel: case Op::prewitt: case Op::scharr:
        return native(Family::stencil, 22, 12, 1, P::normalized);
    case Op::rgb2gray: return native(Family::pointwise, 5, 16, 0, P::normalized, false, Layout::gray);
    case Op::greater:  return native(Family::pointwise, 1, 5, 0, P::boolean);
    case Op::cast_f32: return native(Family::pointwise, 1, 12, 0, P::f32);
    case Op::cast_f64: return native(Family::pointwise, 1, 12, 0, P::f64);
    case Op::clamp:    return native(Family::pointwise, 2, 8, 0, P::preserve, true);
    case Op::scale: case Op::add: case Op::invert:
        return native(Family::pointwise, 1, 8, 0, P::preserve, true);
    case Op::box_filter:
        return native(Family::separable, 8, 12, 0, P::normalized);
    case Op::iir_gaussian:
        return native(Family::separable, 24, 16, 0, P::normalized);
    case Op::remap:
        return native(Family::geometric, 16, 20, 0, P::preserve);
    case Op::parabolic_envelope:
        return native(Family::separable, 16, 16, 0, P::f64);
    case Op::integral:
        return native(Family::reduction, 4, 12, 0, P::f64);
    case Op::binary_pointwise:
        return native(Family::pointwise, 1, 16, 0, P::f64);
    }
    return {};
}

// The adapter verifies identity, strides, alignment, storage and byte order.
// Keep the original HW/HWC aggregate spelling. array() records the actual
// raw rank, including singleton axes. Only a color rule peels off the last
// extent; a volume ending in 3 is still a volume for a spatial filter.
struct ArrayInfo {
    DType dtype = DType::u8;
    std::size_t height = 0, width = 0, channels = 0;
    enum class Kind { array, number, integer, shape, values } kind = Kind::array;
    double value = 0;
    bool writable = false;
    std::size_t ndim = channels == 1 ? 2u : channels ? 3u : 0u;
    std::array<std::size_t, 2> trailing{1, 1};
    std::array<double, 3> more_values{};

    static constexpr ArrayInfo array(DType type, std::span<const std::size_t> dims,
                                     bool writable = false) noexcept {
        if (dims.empty() || dims.size() > 5) return {};
        ArrayInfo a{type, dims[0], dims.size() > 1 ? dims[1] : 1, dims.size() > 2 ? dims[2] : 1};
        a.writable = writable;
        a.ndim = dims.size();
        for (std::size_t i = 3; i < dims.size(); ++i) a.trailing[i - 3] = dims[i];
        return a;
    }
    static constexpr ArrayInfo number(double value, bool integer = false) noexcept {
        return {DType::f64, 0, 0, 0, integer ? Kind::integer : Kind::number, value};
    }
    static constexpr ArrayInfo shape(std::size_t height, std::size_t width) noexcept {
        return {DType::u8, height, width, 1, Kind::shape};
    }
    static constexpr ArrayInfo shape(std::span<const std::size_t> dims) noexcept {
        auto a = array(DType::u8, dims);
        a.kind = Kind::shape;
        return a;
    }
    // Keep real per-axis parameters distinct from integer extents. In
    // particular, a sigma of zero skips an axis; a zero output size is invalid.
    static constexpr ArrayInfo values(std::span<const double> parameters) noexcept {
        if (parameters.empty() || parameters.size() > 4) return {};
        auto a = number(parameters[0]);
        a.kind = Kind::values;
        a.ndim = parameters.size();
        for (std::size_t i = 1; i < a.ndim; ++i) a.more_values[i - 1] = parameters[i];
        return a;
    }

    constexpr std::size_t rank() const noexcept { return ndim; }
    constexpr std::size_t extent(std::size_t axis) const noexcept {
        return axis == 0 ? height : axis == 1 ? width : axis == 2 ? channels : trailing[axis - 3];
    }
    constexpr bool same_shape(const ArrayInfo& other) const noexcept {
        return ndim == other.ndim && height == other.height && width == other.width &&
               channels == other.channels && trailing == other.trailing;
    }
    // For validated shapes and array metadata. Unused extents are one.
    constexpr std::size_t elements() const noexcept {
        return height * width * channels * trailing[0] * trailing[1];
    }
    constexpr double parameter(std::size_t axis) const noexcept {
        if (kind == Kind::shape) return static_cast<double>(extent(axis));
        return kind == Kind::values && axis ? more_values[axis - 1] : value;
    }
};

inline constexpr std::size_t max_catalog_arity = 3;

namespace ir {
enum class Arg {
    none, gray, rgb, rgba, color, mask, intensity, intensity_nd, bytes, labels, resizable, floating, floating_nd,
    footprint, matrix, xy, number, positive, nonnegative, integer, natural, odd, shape, block,
    odd_block, scales, sigma
};
struct Parameter {
    Arg type = Arg::none;
    std::string_view name = {};
    bool keyword_only = false;
};
struct Form {
    Arg source;
    Parameter second = {}, third = {};
    std::size_t minimum = 1;

    constexpr bool accepts(std::size_t count) const noexcept {
        return source != Arg::none && count >= minimum &&
               count <= (third.type != Arg::none ? 3u : second.type != Arg::none ? 2u : 1u);
    }
    constexpr Parameter at(std::size_t i) const noexcept {
        return i == 0 ? Parameter{source} : i == 1 ? second : i == 2 ? third : Parameter{};
    }
};

// Slots are in canonical order. A keyword-only slot can never be filled by
// a positional value (e.g. the deprecated min_size or a rank out buffer).
constexpr Form form(InputRule rule) noexcept {
    using R = InputRule;
    using A = Arg;
    switch (rule) {
    case R::ordered: break;
    case R::gray: case R::descriptor: return {A::gray};
    case R::rgb: return {A::rgb};
    case R::rgba: return {A::rgba};
    case R::color: case R::scalar_color: return {A::color};
    case R::pair: return {A::bytes, {A::bytes, "image1"}, {}, 2};
    case R::hist_pair: return {A::bytes, {A::bytes, "reference"}, {}, 2};
    case R::mask: return {A::mask};
    case R::intensity: return {A::intensity};
    case R::bytes: case R::ridge: case R::ridge_nd: case R::swirl: return {A::bytes};
    case R::labels: case R::volume_mask: case R::frt: case R::ifrt: case R::euler: return {A::labels};
    case R::intensity_nd: return {A::intensity_nd};
    case R::color_pair: case R::scalar_color_pair: return {A::color, {A::color, "lab2"}, {}, 2};
    case R::stains: case R::inverse_stains: return {A::rgb, {A::matrix, "conv_matrix"}, {}, 2};
    case R::gamma: return {A::bytes, {A::nonnegative, "gamma"}, {A::nonnegative, "gain"}};
    case R::log_gain: return {A::bytes, {A::nonnegative, "gain"}};
    case R::sigmoid: return {A::bytes, {A::number, "cutoff"}, {A::number, "gain"}};
    case R::contrast: return {A::bytes, {A::nonnegative, "fraction_threshold"}};
    case R::equalize: return {A::bytes, {A::natural, "nbins"}};
    case R::clahe: return {A::bytes, {A::block, "kernel_size"}, {A::nonnegative, "clip_limit"}};
    case R::blocks: return {A::bytes, {A::block, "block_size"}};
    case R::ssim: return {A::bytes, {A::bytes, "im2"}, {A::odd, "win_size", true}, 2};
    case R::moments: return {A::bytes, {A::integer, "order"}};
    case R::coordinates: return {A::gray, {A::integer, "order"}};
    case R::minimum: return {A::bytes, {A::natural, "nbins"}, {A::natural, "max_num_iter"}};
    case R::multiotsu: return {A::bytes, {A::natural, "classes"}, {A::natural, "nbins"}};
    case R::perimeter: return {A::mask, {A::natural, "neighborhood"}};
    case R::crofton: return {A::labels, {A::natural, "directions"}};
    case R::rank: case R::rank_median:
        return {A::bytes, {A::footprint, "footprint"}, {A::labels, "mask", true},
                rule == R::rank_median ? 1u : 2u};
    case R::median: return {A::bytes, {A::footprint, "footprint"}};
    case R::rank_histogram: return {A::bytes, {A::footprint, "footprint"}, {A::natural, "n_bins", true}, 3};
    case R::morphology: return {A::labels, {A::footprint, "footprint"}};
    case R::isotropic: return {A::labels, {A::positive, "radius"}, {A::scales, "spacing", true}, 2};
    case R::gradient: return {A::intensity_nd, {A::integer, "axis", true}};
    case R::laplace: return {A::intensity_nd, {A::natural, "ksize"}};
    case R::inverse_gradient: return {A::floating_nd, {A::nonnegative, "alpha"}, {A::positive, "sigma"}};
    case R::sparse_kernel: return {A::bytes, {A::footprint, "kernel"}, {}, 2};
    case R::gaussian: return {A::intensity_nd, {A::sigma, "sigma"}, {A::nonnegative, "truncate", true}};
    case R::dog: return {A::bytes, {A::sigma, "low_sigma"}, {A::sigma, "high_sigma"}, 2};
    case R::unsharp: return {A::bytes, {A::sigma, "radius"}, {A::number, "amount"}};
    case R::local: return {A::bytes, {A::odd_block, "block_size"}};
    case R::local_stats: return {A::bytes, {A::odd_block, "window_size"}, {A::number, "k"}};
    case R::gabor: return {A::gray, {A::positive, "frequency"}, {A::number, "theta"}, 2};
    case R::hysteresis: return {A::intensity_nd, {A::number, "low"}, {A::number, "high"}, 3};
    case R::canny: case R::differentiation: return {A::gray, {A::nonnegative, "sigma"}};
    case R::tensor: case R::hessian_det: return {A::bytes, {A::sigma, "sigma"}};
    case R::hog: return {A::gray, {A::natural, "orientations"}};
    case R::daisy: return {A::gray, {A::natural, "step"}, {A::natural, "radius"}};
    case R::lbp: return {A::gray, {A::natural, "P"}, {A::nonnegative, "R"}, 3};
    case R::match_template: return {A::bytes, {A::bytes, "template"}, {}, 2};
    case R::remove_small: return {A::mask, {A::integer, "max_size", true}, {A::natural, "connectivity", true}};
    case R::clear_border: return {A::labels, {A::integer, "buffer_size"}};
    case R::expand_labels: return {A::bytes, {A::nonnegative, "distance"}, {A::scales, "spacing"}};
    case R::boundaries: return {A::labels, {A::natural, "connectivity"}};
    case R::mark_boundaries: return {A::bytes, {A::bytes, "label_img"}, {}, 2};
    case R::reconstruction: return {A::bytes, {A::bytes, "mask"}, {}, 2};
    case R::tree: return {A::bytes, {A::natural, "connectivity"}};
    case R::area: return {A::bytes, {A::nonnegative, "area_threshold"}, {A::natural, "connectivity"}};
    case R::diameter: return {A::bytes, {A::nonnegative, "diameter_threshold"}, {A::natural, "connectivity"}};
    case R::shortest_path: return {A::bytes, {A::natural, "reach"}};
    case R::rolling: return {A::bytes, {A::positive, "radius", true}};
    case R::chambolle: return {A::bytes, {A::positive, "weight"}, {A::nonnegative, "eps"}};
    case R::bregman: return {A::intensity, {A::positive, "weight"}, {A::natural, "max_num_iter"}};
    case R::flow: return {A::gray, {A::gray, "moving_image"}, {A::positive, "attachment", true}, 2};
    case R::flow_ilk: return {A::gray, {A::gray, "moving_image"}, {A::integer, "radius", true}, 2};
    case R::chan_vese: return {A::gray, {A::nonnegative, "mu"}};
    case R::wavelet: return {A::floating_nd, {A::nonnegative, "sigma"}};
    case R::butterworth: return {A::intensity_nd, {A::positive, "cutoff_frequency_ratio"}, {A::positive, "order", true}};
    case R::rotate: return {A::bytes, {A::number, "angle"}, {A::integer, "order", true}, 2};
    case R::warp: return {A::bytes, {A::matrix, "inverse_map"}, {A::shape, "output_shape", true}, 2};
    case R::warp_coordinates: return {A::matrix, {A::shape, "shape"}, {}, 2};
    case R::resize: return {A::resizable, {A::shape, "output_shape"}, {A::integer, "order"}, 2};
    case R::rescale: return {A::bytes, {A::scales, "scale"}, {A::integer, "order"}, 2};
    case R::downscale: return {A::bytes, {A::shape, "factors"}, {A::number, "cval"}, 2};
    case R::pyramid_up: return {A::bytes, {A::positive, "upscale"}, {A::nonnegative, "sigma"}};
    case R::pyramid_down: return {A::bytes, {A::positive, "downscale"}, {A::nonnegative, "sigma"}};
    case R::matrix: return {A::floating, {A::floating, "matrix"}, {}, 2};
    case R::polygon: return {A::xy, {A::xy, "verts"}, {}, 2};
    case R::grid: return {A::shape, {A::xy, "verts"}, {}, 2};
    case R::subdivision: return {A::xy, {A::natural, "degree"}};
    case R::integrate: return {A::bytes, {A::gray, "start"}, {A::gray, "end"}, 3};
    case R::disk: case R::ball: return {A::nonnegative};
    case R::octahedron: return {A::integer};
    case R::checkerboard: return {A::shape, {A::natural, "square_size"}};
    case R::level_set: return {A::shape};
    case R::seeds: return {A::shape, {A::natural, "n_points"}, {}, 2};
    case R::ball_kernel: return {A::positive, {A::natural, "ndim"}, {}, 2};
    case R::ellipsoid_kernel: return {A::shape, {A::number, "intensity"}, {}, 2};
    case R::gabor_kernel: return {A::positive, {A::number, "theta"}, {A::positive, "bandwidth"}};
    case R::label_points: return {A::gray, {A::shape, "output_shape"}, {}, 2};
    case R::montage: return {A::bytes};
    }
    return {A::none};
}

constexpr bool shape_arg(Arg arg) noexcept {
    return arg == Arg::shape || arg == Arg::block || arg == Arg::odd_block || arg == Arg::scales || arg == Arg::sigma;
}

// Array-only forms inspect integer extents and dtype tags. Avoid a change
// of FP environment on the common single-image and matched-image fast paths.
inline bool has_parameters(std::span<const ArrayInfo> args) noexcept {
    for (const auto& arg : args)
        if (arg.kind != ArrayInfo::Kind::array) return true;
    return false;
}

inline bool matches(Arg arg, const ArrayInfo& a) noexcept {
    using K = ArrayInfo::Kind;
    if (a.kind == K::number || a.kind == K::integer) {
        const auto x = a.value;
        if (!std::isfinite(x)) return false;
        if (arg == Arg::number) return true;
        if (arg == Arg::nonnegative || arg == Arg::sigma) return x >= 0;
        if (arg == Arg::positive || arg == Arg::scales) return x > 0;
        if (a.kind != K::integer || x < 0 || x > (std::numeric_limits<int>::max)() || x != std::trunc(x)) return false;
        return arg == Arg::integer || ((arg == Arg::natural || arg == Arg::block) && x > 0) ||
               ((arg == Arg::odd || arg == Arg::odd_block) && (static_cast<int>(x) & 1));
    }
    const auto rank = a.rank();
    if (!rank || rank > (a.kind == K::array ? 5u : 4u)) return false;
    if (a.kind == K::values) {
        if (arg != Arg::sigma && arg != Arg::scales) return false;
        for (std::size_t i = 0; i < rank; ++i) {
            const double x = a.parameter(i);
            if (!std::isfinite(x) || (arg == Arg::sigma ? x < 0 : x <= 0)) return false;
        }
        return true;
    }
    if (a.kind != K::array && (a.kind != K::shape || !shape_arg(arg))) return false;
    if ((rank < 2 && a.width != 1) || (rank < 3 && a.channels != 1) ||
        (rank < 4 && a.trailing[0] != 1) || (rank < 5 && a.trailing[1] != 1)) return false;
    const auto bytes = a.dtype == DType::f64 ? sizeof(double) : a.dtype == DType::f32 ? sizeof(float) : 1u;
    auto remaining = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)()) / bytes;
    // Integral sigmas and scale factors travel in shape slots, but they
    // describe independent axes, not the dimensions of a dense allocation.
    const bool dense = arg != Arg::sigma && arg != Arg::scales;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto size = a.extent(i);
        if (!size || size > remaining || (arg == Arg::odd_block && !(size & 1))) return false;
        if (dense && i + 1 < rank) remaining /= size;
    }
    if (a.kind == K::shape) return true;

    const bool fp = a.dtype == DType::f32 || a.dtype == DType::f64;
    const bool byte = a.dtype == DType::u8;
    const bool numeric = fp || byte;
    const bool plane = rank == 2;
    const auto last = a.extent(rank - 1);
    if (arg == Arg::rgb) return byte && rank >= 2 && last == 3;
    if (arg == Arg::rgba) return byte && rank >= 2 && last == 4;
    if (arg == Arg::color) return numeric && rank >= 2 && last == 3;
    if (rank > 4 && !(arg == Arg::resizable && (last == 3 || last == 4))) return false;
    switch (arg) {
    case Arg::gray: return byte && plane;
    case Arg::mask: return a.dtype == DType::boolean;
    case Arg::intensity: return numeric && plane;
    case Arg::intensity_nd: return numeric;
    case Arg::bytes: return byte;
    case Arg::labels: case Arg::resizable: case Arg::footprint: return byte || a.dtype == DType::boolean;
    case Arg::floating: return fp && plane;
    case Arg::floating_nd: return fp;
    case Arg::matrix: return fp && plane && a.width == 3 && a.height == 3;
    case Arg::xy: return numeric && plane && a.width == 2;
    default: return false;
    }
}
} // namespace ir

constexpr bool valid_arity(InputRule rule, std::size_t count) noexcept { return ir::form(rule).accepts(count); }
constexpr std::string_view option_name(InputRule rule, std::size_t index) noexcept { return ir::form(rule).at(index).name; }
constexpr bool option_only(InputRule rule, std::size_t index) noexcept { return ir::form(rule).at(index).keyword_only; }
constexpr bool accepts_shape(InputRule rule, std::size_t index) noexcept { return ir::shape_arg(ir::form(rule).at(index).type); }

inline bool eligible(InputRule rule, std::span<const ArrayInfo> args) noexcept {
    using R = InputRule;
    const auto form = ir::form(rule);
    const auto n = args.size();
    if (!form.accepts(n)) return false;
    ir::Environment env(ir::has_parameters(args));
    if (!env.held) return false;
    for (std::size_t i = 0; i < n; ++i)
        if (!ir::matches(form.at(i).type, args[i])) return false;
    const auto& a = args.front();
    const auto h = a.height, w = a.width, rank = a.rank();
    const auto same = [&] { return a.same_shape(args[1]) && a.dtype == args[1].dtype; };
    const auto smallest = [&] {
        auto size = h;
        for (std::size_t i = 1; i < rank; ++i) size = (std::min)(size, a.extent(i));
        return size;
    };
    const auto integer = [](const ArrayInfo& value) { return value.kind == ArrayInfo::Kind::integer; };
    // A scalar broadcasts, a sequence supplies one value per spatial axis.
    const auto axes = [](const ArrayInfo& value, std::size_t count) {
        return !value.rank() || value.rank() == count;
    };
    switch (rule) {
    case R::pair: case R::hist_pair: case R::color_pair: case R::reconstruction: return same();
    case R::scalar_color: case R::inverse_stains: return !has_avx2();
    case R::scalar_color_pair: return same() && !has_avx2();
    case R::ssim: {
        const auto window = n == 3 ? static_cast<std::size_t>(args[2].value) : 7u;
        return window >= 3 && window <= 255 && smallest() >= window && same();
    }
    case R::flow: case R::flow_ilk:
        return smallest() >= 2 && same() && (rule != R::flow_ilk || n == 2 || args[2].value <= 64);
    // These eager histogram forms warn on apparent color input. Do not run
    // a warning hook under a trial worker budget.
    case R::equalize: return rank != 3 || a.channels >= 4;
    case R::multiotsu:
        return (rank <= 2 || (a.extent(rank - 1) != 3 && a.extent(rank - 1) != 4)) &&
               (n == 1 || (args[1].value >= 2 && args[1].value <= 256));
    case R::clahe: case R::blocks: case R::local: case R::local_stats: {
        const bool clahe = rule == R::clahe;
        const auto spatial = clahe && rank == 3 && (a.channels == 3 || a.channels == 4) ? 2u : rank;
        if (n > 1 && !axes(args[1], spatial)) return false;
        if (clahe && n == 3 && args[2].value > 1) return false;
        if (!clahe && (n == 1 || !integer(args[1]))) return true; // vector product already checked
        std::size_t limit = clahe ? (1u << 31) : std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());
        for (std::size_t i = 0; i < spatial; ++i) {
            const auto size = n == 1 ? (std::max)(a.extent(i) / 8, std::size_t(1)) :
                              integer(args[1]) ? static_cast<std::size_t>(args[1].value) : args[1].extent(i);
            if (size > limit) return false;
            limit /= size;
        }
        return true;
    }
    case R::coordinates: return w <= 4 && (n == 1 || args[1].value <= 3);
    case R::moments: return n == 1 || args[1].value <= 3;
    case R::perimeter: return rank == 2 && (n == 1 || args[1].value == 4 || args[1].value == 8);
    case R::crofton: return rank == 2 && (n == 1 || args[1].value == 2 || args[1].value == 4);
    case R::euler: case R::ridge: return rank == 2 || rank == 3;
    case R::gradient: return n == 1 || args[1].value < static_cast<double>(rank);
    case R::remove_small: return n < 3 || args[2].value <= static_cast<double>(rank);
    case R::laplace: return n == 1 || args[1].value >= 3;
    case R::isotropic: case R::expand_labels:
        if (a.elements() > (64u << 20) || (n == 3 && !axes(args[2], rank))) return false;
        for (std::size_t i = 0; i < rank; ++i) {
            if (a.extent(i) > 65536) return false;
            if (n == 3 && (args[2].parameter(i) < 1. / 65536 || args[2].parameter(i) > 65536)) return false;
        }
        return true;
    case R::inverse_gradient:
        return (rank == 2 || rank == 3) && a.writable && a.elements() <= (8u << 20) &&
               (n < 3 || (args[2].value >= .5 && args[2].value <= 16));
    case R::rank: case R::rank_median: case R::morphology: case R::median:
        return (n == 1 || rank == args[1].rank()) && (n < 3 || a.same_shape(args[2]));
    case R::rank_histogram:
        return rank == args[1].rank() && args[2].value <= 256 &&
               a.elements() <= std::size_t((std::numeric_limits<std::ptrdiff_t>::max)()) /
                               sizeof(double) / static_cast<std::size_t>(args[2].value);
    case R::sparse_kernel:
        if (rank != args[1].rank()) return false;
        for (std::size_t i = 0; i < rank; ++i)
            if (!(args[1].extent(i) & 1)) return false;
        return true;
    case R::gaussian: case R::unsharp: case R::dog: {
        if (n == 1) return true;
        const bool dog = rule == R::dog;
        if (!axes(args[1], rank) || (dog && n == 3 && !axes(args[2], rank))) return false;
        const double truncate = rule == R::gaussian && n == 3 ? args[2].value : 4;
        // gaussian_weights uses a signed-int radius and 2*r+1 taps.
        constexpr double limit = ((std::numeric_limits<int>::max)() - 1) / 2;
        for (std::size_t i = 0; i < rank; ++i) {
            const double low = args[1].parameter(i);
            double high = low;
            if (dog) {
                if (n == 2 && low > limit / 1.6) return false;
                high = n == 2 ? low * 1.6 : args[2].parameter(i);
            }
            if (high < low || (high > 1e-15 && truncate > limit / high)) return false;
        }
        return true;
    }
    case R::canny: return n == 1 || args[1].value <= 100000;
    case R::hysteresis:
        if (a.dtype == DType::u8)
            return integer(args[1]) && integer(args[2]) && args[1].value >= 0 && args[1].value <= 255 &&
                   args[2].value >= 0 && args[2].value <= 255;
        for (std::size_t i = 1; i < 3; ++i) {
            if (integer(args[i]) && (args[i].value < (std::numeric_limits<int>::min)() ||
                                     args[i].value > (std::numeric_limits<int>::max)())) return false;
            if (a.dtype == DType::f32) {
                const double magnitude = std::abs(args[i].value);
                if ((magnitude && magnitude < (std::numeric_limits<float>::min)()) ||
                    magnitude > (std::numeric_limits<float>::max)() ||
                    (integer(args[i]) && magnitude > 0x1p24)) return false;
            }
        }
        return true;
    case R::differentiation: case R::tensor: case R::hessian_det:
        if (rank < 2 || smallest() < 2) return false;
        if (n == 1) return true;
        // The approximate planar Hessian overload accepts only a scalar.
        if (!axes(args[1], rank) || (rule == R::hessian_det && rank == 2 && args[1].rank())) return false;
        for (std::size_t i = 0; i < rank; ++i)
            if (args[1].parameter(i) <= 0 || args[1].parameter(i) > 100000) return false;
        return true;
    case R::descriptor: return smallest() >= 2;
    case R::hog: return smallest() >= 24 && (n == 1 || args[1].value <= 64);
    case R::daisy: return smallest() > 2 * (n == 3 ? static_cast<std::size_t>(args[2].value) : 15u);
    case R::lbp: return args[1].value <= 31 && args[2].value <= 1000000;
    case R::match_template:
        if (rank != args[1].rank()) return false;
        for (std::size_t i = 0; i < rank; ++i)
            if (args[1].extent(i) > a.extent(i)) return false;
        return true;
    case R::clear_border: return n == 1 || args[1].value < static_cast<double>(smallest());
    case R::boundaries: return a.elements() <= (1u << 24) && (n == 1 || args[1].value <= static_cast<double>(rank));
    case R::mark_boundaries:
        if (rank == 2) return a.same_shape(args[1]);
        if (rank < 3 || a.extent(rank - 1) != 3 || args[1].rank() + 1 != rank) return false;
        for (std::size_t i = 0; i + 1 < rank; ++i)
            if (a.extent(i) != args[1].extent(i)) return false;
        return true;
    case R::tree: case R::area: case R::diameter: {
        const auto slot = rule == R::tree ? 1u : 2u;
        auto connectivity = n > slot ? static_cast<std::size_t>(args[slot].value) : 1u;
        constexpr auto words = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(std::int64_t);
        if (connectivity > rank || a.elements() > words / (rule == R::diameter ? rank : 1u)) return false;
        constexpr auto limit = std::size_t((std::numeric_limits<std::int32_t>::max)());
        if (a.elements() <= limit) return true;
        // Ravel the farthest allowed radius-one neighbor: the largest
        // strides are the first non-singleton axes in C order.
        std::size_t offset = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            const auto length = a.extent(i);
            if (length > limit) return false;
            offset *= length;
            if (length > 1 && connectivity) {
                ++offset;
                --connectivity;
            }
        }
        return offset <= limit;
    }
    case R::volume_mask: return rank == 3;
    case R::shortest_path: return rank >= 2;
    case R::rolling: return n == 1 || args[1].value <= 100000;
    case R::bregman: return smallest() >= 2;
    case R::chan_vese: return h * w <= (1u << 20) && (n == 1 || args[1].value <= 16);
    case R::wavelet: return rank <= 2 && smallest() >= 2 && h <= 1000000 && w <= 1000000 && a.elements() <= 16000000;
    case R::butterworth: return n == 1 || args[1].value <= .5;
    case R::frt: return rank == 2 && h == w;
    case R::ifrt: return rank == 2 && h - 1 == w;
    case R::swirl: return rank == 2 || rank == 3;
    case R::rotate: return (rank == 2 || rank == 3) &&
                           (n == 2 || (args[2].value <= 5 && args[2].value != 2)); // order=2 warns
    case R::warp:
        return (rank == 2 || rank == 3) && (n == 2 || args[2].rank() == 2 ||
               (rank == 3 && args[2].rank() == 3 && args[2].channels == a.channels));
    case R::warp_coordinates: return args[1].rank() == 2 || args[1].rank() == 3;
    case R::resize: case R::rescale:
        // resize may retain the final axis or append singleton axes before
        // zooming. rescale with no channel_axis scales every raw extent.
        if (rule == R::resize ? args[1].rank() + 1 < rank : !axes(args[1], rank)) return false;
        return n == 2 || args[2].value == 0 || (a.dtype != DType::boolean && args[2].value <= 5);
    case R::downscale: return args[1].rank() == rank;
    case R::pyramid_up: case R::pyramid_down: return n == 1 || args[1].value > 1;
    case R::matrix: return a.dtype == DType::f64 && args[1].dtype == a.dtype && w >= 2 && w <= 4 &&
                           args[1].height == w + 1 && args[1].width == w + 1;
    case R::polygon: case R::grid: return rank == 2 && args[1].height >= 3;
    case R::subdivision: return h >= 3 && (n == 1 || args[1].value <= 7);
    case R::integrate: return args[1].width == rank && args[1].same_shape(args[2]);
    case R::disk: case R::ball: case R::octahedron: return a.value <= 0x1p30;
    case R::ball_kernel: return a.value <= 0x1p30 && args[1].value <= 4;
    case R::gabor: return args[1].value >= 0x1p-28 && args[1].value <= 0x1p28;
    case R::gabor_kernel: return a.value >= 0x1p-28 && a.value <= 0x1p28 &&
                                 (n < 3 || (args[2].value >= 1 && args[2].value <= 32));
    case R::label_points: return w == args[1].rank();
    case R::montage: return rank == 3;
    default: return true; // All independent slot constraints were checked above.
    }
}

// Called on eligible metadata only. Use the larger dense extent for resizes,
// count color pixels once and volume samples individually. Saturate estimates
// rather than overflowing on a large requested output before eager validation.
inline std::size_t work_pixels(InputRule rule, std::span<const ArrayInfo> args) noexcept {
    using R = InputRule;
    if (!valid_arity(rule, args.size())) return 0;
    ir::Environment env(rule == R::pyramid_up || ir::has_parameters(args));
    if (!env.held) return 0;
    const auto& a = args.front();
    const auto count = a.elements();
    const auto bounded = [](double work) {
        constexpr auto max = (std::numeric_limits<std::size_t>::max)();
        return work >= static_cast<double>(max) ? max : static_cast<std::size_t>(work);
    };
    switch (rule) {
    case R::rgb: case R::rgba: case R::color: case R::scalar_color: case R::color_pair:
    case R::scalar_color_pair: case R::stains: case R::inverse_stains: return count / a.extent(a.rank() - 1);
    case R::mark_boundaries: return args[1].elements();
    case R::contrast: case R::clahe:
        return a.rank() == 3 && (a.channels == 3 || a.channels == 4) ? a.height * a.width : count;
    case R::disk: case R::ball: case R::octahedron: case R::ball_kernel: {
        const double diameter = rule == R::ball_kernel ? 2 * std::ceil(a.value) + 1 :
                                rule == R::ball ? std::trunc(2 * a.value + 1) : std::ceil(2 * a.value + 1);
        const auto rank = rule == R::ball_kernel ? static_cast<unsigned>(args[1].value) : rule == R::disk ? 2u : 3u;
        double size = diameter;
        for (unsigned i = 1; i < rank; ++i) size *= diameter;
        return bounded(size);
    }
    case R::gabor_kernel: {
        // Orientation-independent bounding square, n_stds=3.
        const double p = args.size() == 3 ? std::exp2(args[2].value) : 2;
        const double side = 2 * std::ceil(.5621718753878327 * (p + 1) / ((p - 1) * a.value)) + 1;
        return bounded(side * side);
    }
    case R::warp_coordinates: case R::label_points: return args[1].elements();
    case R::ellipsoid_kernel: {
        double size = 1;
        for (std::size_t i = 0; i < a.rank(); ++i)
            size *= static_cast<double>(2 * (std::max)(a.extent(i) / 2, std::size_t(1)) + 1);
        return bounded(size);
    }
    case R::warp: case R::resize: {
        if (rule == R::warp && args.size() < 3) return count;
        const auto& output = args[rule == R::warp ? 2 : 1];
        const auto retained = output.rank() + 1 == a.rank() ? a.extent(a.rank() - 1) : 1u;
        constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
        if (output.elements() > limit / retained) return limit;
        return (std::max)(count, output.elements() * retained);
    }
    case R::rescale: case R::pyramid_up: {
        double size = 1;
        for (std::size_t i = 0; i < a.rank(); ++i) {
            const double scale = args.size() > 1 ? args[1].parameter(i) : 2;
            const double extent = static_cast<double>(a.extent(i)) * scale;
            size *= rule == R::pyramid_up ? std::ceil(extent) : (std::max)(1., std::nearbyint(extent));
        }
        return (std::max)(count, bounded(size));
    }
    case R::matrix: case R::polygon: case R::subdivision: return a.height;
    case R::integrate: return args[1].height;
    default: return count;
    }
}

} // namespace slimcv::pipeline
