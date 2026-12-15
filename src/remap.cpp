#include "slimcv/remap.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/spline_filter.hpp"
#include "border_index.hpp"
#include "checked_math.hpp"
#include "execution.hpp"
#include "resize_cast.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
using RemapFallbackFn = void (*)(const void* ctx, std::size_t pixel_index);

std::size_t remap_2d_bilinear_f32(
    const float* input, const void* map_y, const void* map_x, float* output,
    bool map_is_f64, std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t begin, std::size_t end,
    RemapFallbackFn fallback, const void* fallback_ctx);

std::size_t remap_2d_bilinear_f64(
    const double* input, const void* map_y, const void* map_x, double* output,
    bool map_is_f64, std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t begin, std::size_t end,
    RemapFallbackFn fallback, const void* fallback_ctx);
} // namespace slimcv::simd
#endif

namespace slimcv {
namespace {

constexpr std::size_t kIndexLimit =
    static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

bool valid_order(RemapOrder order) noexcept {
    const int v = static_cast<int>(order);
    return v >= 0 && v <= 6;
}

bool valid_border(GaussianBorder border) noexcept {
    switch (border) {
        case GaussianBorder::reflect:
        case GaussianBorder::constant:
        case GaussianBorder::nearest:
        case GaussianBorder::mirror:
        case GaussianBorder::wrap:
            return true;
    }
    return false;
}

bool valid_pixel_type(PixelType pt) noexcept {
    switch (pt) {
        case PixelType::boolean:
        case PixelType::uint8:
        case PixelType::int8:
        case PixelType::uint16:
        case PixelType::int16:
        case PixelType::uint32:
        case PixelType::int32:
        case PixelType::uint64:
        case PixelType::int64:
        case PixelType::float32:
        case PixelType::float64:
            return true;
    }
    return false;
}

bool checked_shape_count(std::span<const std::size_t> shape, std::size_t elem_bytes, std::size_t& out_count) noexcept {
    std::size_t count = 1;
    for (std::size_t d : shape) {
        if (d == 0) {
            out_count = 0;
            return true;
        }
        if (!detail::try_multiply(count, d, kIndexLimit, count)) {
            return false;
        }
    }
    std::size_t bytes = 0;
    if (!detail::try_multiply(count, elem_bytes, kIndexLimit, bytes)) {
        return false;
    }
    out_count = count;
    return true;
}

double read_as_double(const void* data, PixelType pt, std::size_t index) noexcept {
    switch (pt) {
        case PixelType::boolean:
            return static_cast<double>(static_cast<const std::uint8_t*>(data)[index] != 0);
        case PixelType::uint8:
            return static_cast<double>(static_cast<const std::uint8_t*>(data)[index]);
        case PixelType::int8:
            return static_cast<double>(static_cast<const std::int8_t*>(data)[index]);
        case PixelType::uint16:
            return static_cast<double>(static_cast<const std::uint16_t*>(data)[index]);
        case PixelType::int16:
            return static_cast<double>(static_cast<const std::int16_t*>(data)[index]);
        case PixelType::uint32:
            return static_cast<double>(static_cast<const std::uint32_t*>(data)[index]);
        case PixelType::int32:
            return static_cast<double>(static_cast<const std::int32_t*>(data)[index]);
        case PixelType::uint64:
            return static_cast<double>(static_cast<const std::uint64_t*>(data)[index]);
        case PixelType::int64:
            return static_cast<double>(static_cast<const std::int64_t*>(data)[index]);
        case PixelType::float32:
            return static_cast<double>(static_cast<const float*>(data)[index]);
        case PixelType::float64:
            return static_cast<const double*>(data)[index];
    }
    return 0.0;
}

void write_from_double(void* data, PixelType pt, std::size_t index, double value) noexcept {
    switch (pt) {
        case PixelType::boolean:
            static_cast<std::uint8_t*>(data)[index] =
                static_cast<std::uint8_t>(detail::resize_sample_cast<std::uint8_t, true>(value) != 0);
            break;
        case PixelType::uint8:
            static_cast<std::uint8_t*>(data)[index] = detail::resize_sample_cast<std::uint8_t>(value);
            break;
        case PixelType::int8:
            static_cast<std::int8_t*>(data)[index] = detail::resize_sample_cast<std::int8_t>(value);
            break;
        case PixelType::uint16:
            static_cast<std::uint16_t*>(data)[index] = detail::resize_sample_cast<std::uint16_t>(value);
            break;
        case PixelType::int16:
            static_cast<std::int16_t*>(data)[index] = detail::resize_sample_cast<std::int16_t>(value);
            break;
        case PixelType::uint32:
            static_cast<std::uint32_t*>(data)[index] = detail::resize_sample_cast<std::uint32_t>(value);
            break;
        case PixelType::int32:
            static_cast<std::int32_t*>(data)[index] = detail::resize_sample_cast<std::int32_t>(value);
            break;
        case PixelType::uint64:
            static_cast<std::uint64_t*>(data)[index] = detail::resize_sample_cast<std::uint64_t>(value);
            break;
        case PixelType::int64:
            static_cast<std::int64_t*>(data)[index] = detail::resize_sample_cast<std::int64_t>(value);
            break;
        case PixelType::float32:
            static_cast<float*>(data)[index] = static_cast<float>(value);
            break;
        case PixelType::float64:
            static_cast<double*>(data)[index] = value;
            break;
    }
}

void copy_same_type(const void* src, std::size_t src_idx, void* dst, std::size_t dst_idx, std::size_t elem_size) noexcept {
    std::memcpy(static_cast<unsigned char*>(dst) + dst_idx * elem_size,
                static_cast<const unsigned char*>(src) + src_idx * elem_size,
                elem_size);
}

inline double sinc_norm(double x) noexcept {
    if (x == 0.0) return 1.0;
    if (x == std::floor(x)) return 0.0;
    constexpr double kPi = 3.14159265358979323846;
    const double px = kPi * x;
    return std::sin(px) / px;
}

inline std::array<double, 6> lanczos3_weights(double coord, std::ptrdiff_t& first) noexcept {
    const double f = std::floor(coord);
    first = static_cast<std::ptrdiff_t>(f) - 2;
    const double frac = coord - f;
    std::array<double, 6> w{};
    double sum = 0.0;
    for (int t = 0; t < 6; ++t) {
        const double d = static_cast<double>(t - 2) - frac;
        const double val = (std::abs(d) < 3.0) ? (sinc_norm(d) * sinc_norm(d / 3.0)) : 0.0;
        w[t] = val;
        sum += val;
    }
    if (sum != 0.0) {
        const double inv = 1.0 / sum;
        for (int t = 0; t < 6; ++t) w[t] *= inv;
    }
    return w;
}

inline std::array<double, 4> catmull_rom_weights(double frac) noexcept {
    const double t = frac;
    const double t2 = t * t;
    const double t3 = t2 * t;
    return {
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    };
}

// Coordinate extension matching scipy.ndimage.map_coordinates.
// Returns false if the coordinate should evaluate immediately to cval.
inline bool extend_nd_coord(double& coord, std::size_t orig_len, std::size_t pad,
                            GaussianBorder border, int order, bool& is_nan) noexcept {
    if (border == GaussianBorder::constant) {
        if (!(coord >= 0.0 && coord <= static_cast<double>(orig_len - 1))) {
            return false;
        }
        return true;
    }
    if (border == GaussianBorder::nearest) {
        if (!std::isfinite(coord)) {
            if (order == 0) {
                if (std::isnan(coord) || coord < 0.0) {
                    coord = 0.0;
                } else {
                    coord = static_cast<double>(orig_len + 2 * pad - 1);
                }
            } else {
                is_nan = true;
            }
            return true;
        }
        const double eff_max = static_cast<double>(orig_len + 2 * pad - 1);
        const double margin = static_cast<double>(order) + 2.0;
        coord = std::clamp(coord + static_cast<double>(pad), -margin, eff_max + margin);
        return true;
    }
    if (!std::isfinite(coord)) {
        return false;
    }
    if (orig_len <= 1) {
        coord = 0.0;
        return true;
    }
    const double len_d = static_cast<double>(orig_len);
    if (border == GaussianBorder::mirror) {
        if (coord < 0.0 || coord > len_d - 1.0) {
            const double period = 2.0 * (len_d - 1.0);
            const double rem = std::abs(std::fmod(coord, period));
            coord = (rem < len_d) ? rem : (period - rem);
        }
        return true;
    }
    if (border == GaussianBorder::reflect) {
        if (coord < 0.0 || coord > len_d - 1.0) {
            const double period = 2.0 * len_d;
            if (coord < 0.0) {
                if (coord < -period) {
                    coord = std::fmod(coord, period);
                    if (coord == 0.0) {
                        coord = 0.0;
                        return true;
                    }
                }
                if (coord < -len_d) coord += period;
                else coord = (coord > -1e-15 ? 1e-15 : -coord) - 1.0;
            } else {
                coord = std::fmod(coord, period);
                if (coord >= len_d) coord = period - coord - 1.0;
            }
        }
        return true;
    }
    // GaussianBorder::wrap: scipy.ndimage.map_coordinates wraps modulo (len - 1).
    const double span = len_d - 1.0;
    if (coord < 0.0) {
        const double rem = std::fmod(-coord, span);
        coord = (rem == 0.0) ? span : (span - rem);
    } else if (coord > span) {
        coord = std::fmod(coord, span);
    }
    return true;
}

inline GaussianBorder nd_tap_border(GaussianBorder border) noexcept {
    switch (border) {
        case GaussianBorder::constant:
        case GaussianBorder::mirror:
        case GaussianBorder::wrap:
            return GaussianBorder::mirror;
        case GaussianBorder::reflect:
            return GaussianBorder::reflect;
        case GaussianBorder::nearest:
            return GaussianBorder::nearest;
    }
    return GaussianBorder::mirror;
}

template <class LoadFn>
double eval_nd_recursive(std::size_t axis, std::size_t rank, int taps,
                         const std::ptrdiff_t* axis_offsets,
                         const double* axis_weights,
                         std::size_t base_offset,
                         double cval,
                         const LoadFn& load) noexcept {
    const std::ptrdiff_t* offs = axis_offsets + axis * 6;
    const double* w = axis_weights + axis * 6;
    if (axis + 1 == rank) {
        double sum = 0.0;
        for (int t = 0; t < taps; ++t) {
            const double sample = (offs[t] < 0)
                ? cval
                : load(base_offset + static_cast<std::size_t>(offs[t]));
            sum += w[t] * sample;
        }
        return sum;
    }
    double sum = 0.0;
    for (int t = 0; t < taps; ++t) {
        double branch = 0.0;
        if (offs[t] < 0) {
            branch = cval;
        } else {
            branch = eval_nd_recursive(
                axis + 1, rank, taps, axis_offsets, axis_weights,
                base_offset + static_cast<std::size_t>(offs[t]), cval, load);
        }
        sum += w[t] * branch;
    }
    return sum;
}

template <class LoadFn>
void eval_nd_range(std::size_t rank, std::size_t out_elems, int order,
                   GaussianBorder border, double cval, std::size_t pad,
                   const std::size_t* in_shape, const std::size_t* eff_shape,
                   const std::size_t* eff_strides, const double* coords,
                   void* output, PixelType output_type,
                   const void* raw_input_if_same_nearest, std::size_t same_elem_size,
                   std::size_t begin, std::size_t end,
                   const LoadFn& load) {
    const GaussianBorder tap_mode = nd_tap_border(border);
    const int taps = (order == 6) ? 6 : (order + 1);

    std::array<std::ptrdiff_t, 64 * 6> local_offsets{};
    std::array<double, 64 * 6> local_weights{};
    std::vector<std::ptrdiff_t> heap_offsets;
    std::vector<double> heap_weights;
    std::ptrdiff_t* axis_offsets = local_offsets.data();
    double* axis_weights = local_weights.data();
    if (rank > 64) {
        heap_offsets.resize(rank * 6);
        heap_weights.resize(rank * 6);
        axis_offsets = heap_offsets.data();
        axis_weights = heap_weights.data();
    }

    for (std::size_t i = begin; i < end; ++i) {
        bool use_cval = false;
        bool has_nan = false;

        if (order == 0) {
            std::size_t linear = 0;
            for (std::size_t d = 0; d < rank; ++d) {
                double c = coords[d * out_elems + i];
                if (!extend_nd_coord(c, in_shape[d], pad, border, 0, has_nan)) {
                    use_cval = true;
                    break;
                }
                const auto idx = static_cast<std::ptrdiff_t>(std::floor(c + 0.5));
                const auto mapped = detail::map_border_index(idx, eff_shape[d], tap_mode);
                if (mapped < 0) {
                    use_cval = true;
                    break;
                }
                linear += static_cast<std::size_t>(mapped) * eff_strides[d];
            }
            if (use_cval) {
                write_from_double(output, output_type, i, cval);
            } else if (raw_input_if_same_nearest) {
                copy_same_type(raw_input_if_same_nearest, linear, output, i, same_elem_size);
            } else {
                write_from_double(output, output_type, i, load(linear));
            }
            continue;
        }

        for (std::size_t d = 0; d < rank; ++d) {
            double c = coords[d * out_elems + i];
            if (!extend_nd_coord(c, in_shape[d], pad, border, order, has_nan)) {
                use_cval = true;
                break;
            }
            if (has_nan) {
                break;
            }

            std::ptrdiff_t* offs = axis_offsets + d * 6;
            double* w = axis_weights + d * 6;
            std::ptrdiff_t first = 0;
            if (order == 1) {
                const double f = std::floor(c);
                first = static_cast<std::ptrdiff_t>(f);
                const double w1 = c - f;
                w[0] = 1.0 - w1;
                w[1] = w1;
            } else if (order == 6) {
                const auto lw = lanczos3_weights(c, first);
                std::copy_n(lw.data(), 6, w);
            } else {
                const auto origin = static_cast<std::ptrdiff_t>(
                    std::floor(c + ((order & 1) ? 0.0 : 0.5)));
                first = origin - order / 2;
                const auto sw = spline_weights(c, order);
                std::copy_n(sw.data(), taps, w);
            }

            for (int t = 0; t < taps; ++t) {
                const auto mapped = detail::map_border_index(first + t, eff_shape[d], tap_mode);
                offs[t] = (mapped < 0)
                    ? -1
                    : mapped * static_cast<std::ptrdiff_t>(eff_strides[d]);
            }
        }

        if (use_cval) {
            write_from_double(output, output_type, i, cval);
            continue;
        }
        if (has_nan) {
            write_from_double(output, output_type, i, std::numeric_limits<double>::quiet_NaN());
            continue;
        }

        double val = 0.0;
        if (rank == 1) {
            for (int t = 0; t < taps; ++t) {
                const double s = (axis_offsets[t] < 0)
                    ? cval
                    : load(static_cast<std::size_t>(axis_offsets[t]));
                val += axis_weights[t] * s;
            }
        } else if (rank == 2) {
            const std::ptrdiff_t* o0 = axis_offsets;
            const std::ptrdiff_t* o1 = axis_offsets + 6;
            const double* w0 = axis_weights;
            const double* w1 = axis_weights + 6;
            for (int i0 = 0; i0 < taps; ++i0) {
                double row_sum = 0.0;
                if (o0[i0] < 0) {
                    row_sum = cval;
                } else {
                    const std::size_t base0 = static_cast<std::size_t>(o0[i0]);
                    for (int i1 = 0; i1 < taps; ++i1) {
                        const double s = (o1[i1] < 0)
                            ? cval
                            : load(base0 + static_cast<std::size_t>(o1[i1]));
                        row_sum += w1[i1] * s;
                    }
                }
                val += w0[i0] * row_sum;
            }
        } else if (rank == 3) {
            const std::ptrdiff_t* o0 = axis_offsets;
            const std::ptrdiff_t* o1 = axis_offsets + 6;
            const std::ptrdiff_t* o2 = axis_offsets + 12;
            const double* w0 = axis_weights;
            const double* w1 = axis_weights + 6;
            const double* w2 = axis_weights + 12;
            for (int i0 = 0; i0 < taps; ++i0) {
                double s0 = 0.0;
                if (o0[i0] < 0) {
                    s0 = cval;
                } else {
                    const std::size_t base0 = static_cast<std::size_t>(o0[i0]);
                    for (int i1 = 0; i1 < taps; ++i1) {
                        double s1 = 0.0;
                        if (o1[i1] < 0) {
                            s1 = cval;
                        } else {
                            const std::size_t base1 = base0 + static_cast<std::size_t>(o1[i1]);
                            for (int i2 = 0; i2 < taps; ++i2) {
                                const double s = (o2[i2] < 0)
                                    ? cval
                                    : load(base1 + static_cast<std::size_t>(o2[i2]));
                                s1 += w2[i2] * s;
                            }
                        }
                        s0 += w1[i1] * s1;
                    }
                }
                val += w0[i0] * s0;
            }
        } else {
            val = eval_nd_recursive(0, rank, taps, axis_offsets, axis_weights, 0, cval, load);
        }

        write_from_double(output, output_type, i, val);
    }
}

void build_nearest_padded_f64(const void* input, PixelType source_type,
                              std::span<const std::size_t> in_shape,
                              const std::vector<std::size_t>& eff_shape,
                              std::size_t pad, double* dst) {
    const std::size_t rank = in_shape.size();
    std::vector<std::size_t> in_strides(rank, 1);
    std::vector<std::size_t> eff_strides(rank, 1);
    for (std::size_t d = rank; d-- > 1;) {
        in_strides[d - 1] = in_strides[d] * in_shape[d];
        eff_strides[d - 1] = eff_strides[d] * eff_shape[d];
    }
    std::size_t eff_count = 1;
    for (std::size_t d : eff_shape) eff_count *= d;

    detail::partition(eff_count, detail::active_workers(eff_count),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t i = begin; i < end; ++i) {
                std::size_t src_idx = 0;
                for (std::size_t d = 0; d < rank; ++d) {
                    const auto c = static_cast<std::ptrdiff_t>((i / eff_strides[d]) % eff_shape[d]) -
                                   static_cast<std::ptrdiff_t>(pad);
                    const auto clamped = static_cast<std::size_t>(
                        std::clamp(c, std::ptrdiff_t{0}, static_cast<std::ptrdiff_t>(in_shape[d] - 1)));
                    src_idx += clamped * in_strides[d];
                }
                dst[i] = read_as_double(input, source_type, src_idx);
            }
        });
}

// 2D coordinate extension for OpenCV-style remap_2d_into.
inline double extend_2d_coord(double c, std::size_t length, GaussianBorder border) noexcept {
    if (border == GaussianBorder::constant) return c;
    if (length <= 1) return 0.0;
    const double n = static_cast<double>(length);
    if (c >= 0.0 && c <= n - 1.0) return c;
    switch (border) {
        case GaussianBorder::nearest:
            return std::clamp(c, 0.0, n - 1.0);
        case GaussianBorder::mirror: {
            const double period = 2.0 * (n - 1.0);
            const double rem = std::abs(std::fmod(c, period));
            return (rem < n) ? rem : (period - rem);
        }
        case GaussianBorder::reflect: {
            const double period = 2.0 * n;
            if (c < 0.0) {
                if (c < -period) c = std::fmod(c, period);
                if (c < -n) return c + period;
                return (c > -1e-15 ? 1e-15 : -c) - 1.0;
            }
            c = std::fmod(c, period);
            return (c >= n) ? (period - c - 1.0) : c;
        }
        case GaussianBorder::wrap: {
            c = std::fmod(c, n);
            return (c < 0.0) ? (c + n) : c;
        }
        case GaussianBorder::constant:
            return c;
    }
    return c;
}

template <class MapT>
inline double load_map(const void* map_ptr, std::size_t idx) noexcept {
    return static_cast<double>(static_cast<const MapT*>(map_ptr)[idx]);
}

struct Remap2DBilinearScalarCtx {
    const void* input;
    const void* map_y;
    const void* map_x;
    void* output;
    PixelType source_type;
    PixelType map_type;
    PixelType output_type;
    std::size_t src_h;
    std::size_t src_w;
    std::size_t channels;
    GaussianBorder border;
    double cval;
};

template <class SrcT, class DstT>
inline void write_2d_cval(DstT* out, std::size_t channels, double cval) noexcept {
    const DstT fill = [] (double v) {
        if constexpr (std::is_floating_point_v<DstT>) return static_cast<DstT>(v);
        else return detail::resize_sample_cast<DstT>(v);
    }(cval);
    (void)sizeof(SrcT);
    for (std::size_t k = 0; k < channels; ++k) out[k] = fill;
}

template <class SrcT, class DstT, bool MapIsF64>
void bilinear_2d_pixel(const Remap2DBilinearScalarCtx& ctx, std::size_t idx) noexcept {
    const auto* src = static_cast<const SrcT*>(ctx.input);
    auto* dst = static_cast<DstT*>(ctx.output) + idx * ctx.channels;
    const std::size_t ch = ctx.channels;
    const std::size_t row_elems = ctx.src_w * ch;

    const double raw_y = MapIsF64
        ? static_cast<double>(static_cast<const double*>(ctx.map_y)[idx])
        : static_cast<double>(static_cast<const float*>(ctx.map_y)[idx]);
    const double raw_x = MapIsF64
        ? static_cast<double>(static_cast<const double*>(ctx.map_x)[idx])
        : static_cast<double>(static_cast<const float*>(ctx.map_x)[idx]);

    if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) {
        write_2d_cval<SrcT, DstT>(dst, ch, ctx.cval);
        return;
    }

    const double cy = extend_2d_coord(raw_y, ctx.src_h, ctx.border);
    const double cx = extend_2d_coord(raw_x, ctx.src_w, ctx.border);

    if (ctx.border == GaussianBorder::constant &&
        (cy < -1.0 || cy > static_cast<double>(ctx.src_h) ||
         cx < -1.0 || cx > static_cast<double>(ctx.src_w))) {
        write_2d_cval<SrcT, DstT>(dst, ch, ctx.cval);
        return;
    }

    // Match float32 AVX2 arithmetic exactly when both image and maps are float32
    // and coordinates lie strictly inside [0, src_h - 1) x [0, src_w - 1).
    if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, float> && !MapIsF64) {
        const float xf = static_cast<const float*>(ctx.map_x)[idx];
        const float yf = static_cast<const float*>(ctx.map_y)[idx];
        if (xf >= 0.0f && xf < static_cast<float>(ctx.src_w - 1) &&
            yf >= 0.0f && yf < static_cast<float>(ctx.src_h - 1)) {
            const float fx = std::floor(xf);
            const float fy = std::floor(yf);
            const float dx = xf - fx;
            const float dy = yf - fy;
            const float omx = 1.0f - dx;
            const float omy = 1.0f - dy;
            const std::size_t ix = static_cast<std::size_t>(static_cast<int>(fx));
            const std::size_t iy = static_cast<std::size_t>(static_cast<int>(fy));
            const float* p00 = src + iy * row_elems + ix * ch;
            const float* p01 = p00 + ch;
            const float* p10 = p00 + row_elems;
            const float* p11 = p10 + ch;
            for (std::size_t k = 0; k < ch; ++k) {
                const float top = omx * p00[k] + dx * p01[k];
                const float bot = omx * p10[k] + dx * p11[k];
                dst[k] = omy * top + dy * bot;
            }
            return;
        }
    }

    const double fy = std::floor(cy);
    const double fx = std::floor(cx);
    const double dy = cy - fy;
    const double dx = cx - fx;
    const double omy = 1.0 - dy;
    const double omx = 1.0 - dx;
    const auto iy = static_cast<std::ptrdiff_t>(fy);
    const auto ix = static_cast<std::ptrdiff_t>(fx);

    if (iy >= 0 && iy + 1 < static_cast<std::ptrdiff_t>(ctx.src_h) &&
        ix >= 0 && ix + 1 < static_cast<std::ptrdiff_t>(ctx.src_w)) {
        const SrcT* p00 = src + static_cast<std::size_t>(iy) * row_elems + static_cast<std::size_t>(ix) * ch;
        const SrcT* p01 = p00 + ch;
        const SrcT* p10 = p00 + row_elems;
        const SrcT* p11 = p10 + ch;
        for (std::size_t k = 0; k < ch; ++k) {
            const double top = omx * static_cast<double>(p00[k]) + dx * static_cast<double>(p01[k]);
            const double bot = omx * static_cast<double>(p10[k]) + dx * static_cast<double>(p11[k]);
            const double val = omy * top + dy * bot;
            if constexpr (std::is_floating_point_v<DstT>) dst[k] = static_cast<DstT>(val);
            else dst[k] = detail::resize_sample_cast<DstT>(val);
        }
        return;
    }

    const auto my0 = detail::map_border_index(iy, ctx.src_h, ctx.border);
    const auto my1 = detail::map_border_index(iy + 1, ctx.src_h, ctx.border);
    const auto mx0 = detail::map_border_index(ix, ctx.src_w, ctx.border);
    const auto mx1 = detail::map_border_index(ix + 1, ctx.src_w, ctx.border);

    for (std::size_t k = 0; k < ch; ++k) {
        const double v00 = (my0 < 0 || mx0 < 0) ? ctx.cval : static_cast<double>(src[static_cast<std::size_t>(my0) * row_elems + static_cast<std::size_t>(mx0) * ch + k]);
        const double v01 = (my0 < 0 || mx1 < 0) ? ctx.cval : static_cast<double>(src[static_cast<std::size_t>(my0) * row_elems + static_cast<std::size_t>(mx1) * ch + k]);
        const double v10 = (my1 < 0 || mx0 < 0) ? ctx.cval : static_cast<double>(src[static_cast<std::size_t>(my1) * row_elems + static_cast<std::size_t>(mx0) * ch + k]);
        const double v11 = (my1 < 0 || mx1 < 0) ? ctx.cval : static_cast<double>(src[static_cast<std::size_t>(my1) * row_elems + static_cast<std::size_t>(mx1) * ch + k]);
        const double top = omx * v00 + dx * v01;
        const double bot = omx * v10 + dx * v11;
        const double val = omy * top + dy * bot;
        if constexpr (std::is_floating_point_v<DstT>) dst[k] = static_cast<DstT>(val);
        else dst[k] = detail::resize_sample_cast<DstT>(val);
    }
}

template <class SrcT, class DstT, bool MapIsF64>
void bilinear_2d_fallback_trampoline(const void* raw_ctx, std::size_t idx) {
    bilinear_2d_pixel<SrcT, DstT, MapIsF64>(
        *static_cast<const Remap2DBilinearScalarCtx*>(raw_ctx), idx);
}

template <class SrcT, class DstT, bool MapIsF64>
void run_bilinear_2d_typed(const Remap2DBilinearScalarCtx& ctx, std::size_t total_dst) {
    const std::size_t work = total_dst * ctx.channels * 4;
    const int threads = detail::active_workers(work);
#ifdef SLIMCV_AVX2
    const bool use_avx2 = slimcv::has_avx2() && ctx.src_h >= 2 && ctx.src_w >= 2 &&
        std::is_same_v<SrcT, DstT> &&
        (std::is_same_v<SrcT, float> || std::is_same_v<SrcT, double>);
    constexpr std::size_t i32_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const bool f32_fit = (ctx.src_h * ctx.src_w * ctx.channels <= i32_limit);
#endif
    detail::partition(total_dst, threads, [&](std::size_t begin, std::size_t end, std::size_t) {
        std::size_t pos = begin;
#ifdef SLIMCV_AVX2
        if (use_avx2) {
            if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, float>) {
                if (f32_fit) {
                    pos = simd::remap_2d_bilinear_f32(
                        static_cast<const float*>(ctx.input), ctx.map_y, ctx.map_x,
                        static_cast<float*>(ctx.output), MapIsF64,
                        ctx.src_h, ctx.src_w, ctx.channels, begin, end,
                        &bilinear_2d_fallback_trampoline<float, float, MapIsF64>, &ctx);
                }
            } else if constexpr (std::is_same_v<SrcT, double> && std::is_same_v<DstT, double>) {
                pos = simd::remap_2d_bilinear_f64(
                    static_cast<const double*>(ctx.input), ctx.map_y, ctx.map_x,
                    static_cast<double*>(ctx.output), MapIsF64,
                    ctx.src_h, ctx.src_w, ctx.channels, begin, end,
                    &bilinear_2d_fallback_trampoline<double, double, MapIsF64>, &ctx);
            }
        }
#endif
        for (std::size_t i = pos; i < end; ++i) {
            bilinear_2d_pixel<SrcT, DstT, MapIsF64>(ctx, i);
        }
    });
}

void run_bilinear_2d_generic(const Remap2DBilinearScalarCtx& ctx, std::size_t total_dst) {
    const std::size_t ch = ctx.channels;
    const std::size_t row_elems = ctx.src_w * ch;
    const bool map_f64 = (ctx.map_type == PixelType::float64);
    const std::size_t work = total_dst * ch * 4;

    detail::partition(total_dst, detail::active_workers(work),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t idx = begin; idx < end; ++idx) {
                const double raw_y = map_f64 ? load_map<double>(ctx.map_y, idx) : load_map<float>(ctx.map_y, idx);
                const double raw_x = map_f64 ? load_map<double>(ctx.map_x, idx) : load_map<float>(ctx.map_x, idx);
                if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) {
                    for (std::size_t k = 0; k < ch; ++k) write_from_double(ctx.output, ctx.output_type, idx * ch + k, ctx.cval);
                    continue;
                }
                const double cy = extend_2d_coord(raw_y, ctx.src_h, ctx.border);
                const double cx = extend_2d_coord(raw_x, ctx.src_w, ctx.border);
                if (ctx.border == GaussianBorder::constant &&
                    (cy < -1.0 || cy > static_cast<double>(ctx.src_h) ||
                     cx < -1.0 || cx > static_cast<double>(ctx.src_w))) {
                    for (std::size_t k = 0; k < ch; ++k) write_from_double(ctx.output, ctx.output_type, idx * ch + k, ctx.cval);
                    continue;
                }
                const double fy = std::floor(cy);
                const double fx = std::floor(cx);
                const double dy = cy - fy;
                const double dx = cx - fx;
                const double omy = 1.0 - dy;
                const double omx = 1.0 - dx;
                const auto iy = static_cast<std::ptrdiff_t>(fy);
                const auto ix = static_cast<std::ptrdiff_t>(fx);
                const auto my0 = detail::map_border_index(iy, ctx.src_h, ctx.border);
                const auto my1 = detail::map_border_index(iy + 1, ctx.src_h, ctx.border);
                const auto mx0 = detail::map_border_index(ix, ctx.src_w, ctx.border);
                const auto mx1 = detail::map_border_index(ix + 1, ctx.src_w, ctx.border);

                for (std::size_t k = 0; k < ch; ++k) {
                    const double v00 = (my0 < 0 || mx0 < 0) ? ctx.cval : read_as_double(ctx.input, ctx.source_type, static_cast<std::size_t>(my0) * row_elems + static_cast<std::size_t>(mx0) * ch + k);
                    const double v01 = (my0 < 0 || mx1 < 0) ? ctx.cval : read_as_double(ctx.input, ctx.source_type, static_cast<std::size_t>(my0) * row_elems + static_cast<std::size_t>(mx1) * ch + k);
                    const double v10 = (my1 < 0 || mx0 < 0) ? ctx.cval : read_as_double(ctx.input, ctx.source_type, static_cast<std::size_t>(my1) * row_elems + static_cast<std::size_t>(mx0) * ch + k);
                    const double v11 = (my1 < 0 || mx1 < 0) ? ctx.cval : read_as_double(ctx.input, ctx.source_type, static_cast<std::size_t>(my1) * row_elems + static_cast<std::size_t>(mx1) * ch + k);
                    const double val = omy * (omx * v00 + dx * v01) + dy * (omx * v10 + dx * v11);
                    write_from_double(ctx.output, ctx.output_type, idx * ch + k, val);
                }
            }
        });
}

} // namespace

bool remap_into(const void* input, const double* coords, void* output,
                PixelType source_type, PixelType output_type,
                std::span<const std::size_t> in_shape,
                std::span<const std::size_t> out_shape,
                const RemapOptions& options) {
    if (!valid_pixel_type(source_type) || !valid_pixel_type(output_type) ||
        !valid_order(options.order) || !valid_border(options.border)) {
        return false;
    }
    if (in_shape.empty()) {
        return false;
    }

    std::size_t in_elems = 0;
    std::size_t out_elems = 0;
    if (!checked_shape_count(in_shape, pixel_size(source_type), in_elems) ||
        !checked_shape_count(out_shape, pixel_size(output_type), out_elems)) {
        return false;
    }
    if (out_elems == 0) {
        return true;
    }
    if (in_elems == 0) {
        return false;
    }
    if (!input || !coords || !output) {
        return false;
    }
    std::size_t coord_elems = 0;
    if (!detail::try_multiply(in_shape.size(), out_elems, kIndexLimit / sizeof(double), coord_elems)) {
        return false;
    }

    const int ord = static_cast<int>(options.order);
    const std::size_t rank = in_shape.size();
    const bool use_prefilter = options.prefilter && ord >= 2 && ord <= 5;
    const std::size_t pad = (use_prefilter && options.border == GaussianBorder::nearest) ? 12 : 0;

    std::vector<std::size_t> eff_shape(in_shape.begin(), in_shape.end());
    for (std::size_t d = 0; d < rank; ++d) {
        if (pad > 0 && eff_shape[d] > kIndexLimit - 2 * pad) {
            return false;
        }
        eff_shape[d] += 2 * pad;
    }
    std::size_t eff_elems = 0;
    if (!checked_shape_count(eff_shape, sizeof(double), eff_elems)) {
        return false;
    }

    std::vector<std::size_t> eff_strides(rank, 1);
    for (std::size_t d = rank; d-- > 1;) {
        eff_strides[d - 1] = eff_strides[d] * eff_shape[d];
    }

    std::vector<double> coeffs;
    if (use_prefilter) {
        coeffs.resize(eff_elems);
        if (pad > 0) {
            build_nearest_padded_f64(input, source_type, in_shape, eff_shape, pad, coeffs.data());
        } else {
            detail::partition(in_elems, detail::active_workers(in_elems),
                [&](std::size_t begin, std::size_t end, std::size_t) {
                    for (std::size_t i = begin; i < end; ++i) {
                        coeffs[i] = read_as_double(input, source_type, i);
                    }
                });
        }
        GaussianBorder prefilter_mode = options.border;
        if (prefilter_mode == GaussianBorder::constant || prefilter_mode == GaussianBorder::wrap) {
            prefilter_mode = GaussianBorder::mirror;
        }
        detail::spline_filter_into(coeffs.data(), coeffs.data(), eff_shape, ord, prefilter_mode, false, true);
    }

    const std::size_t taps = static_cast<std::size_t>((ord == 6) ? 6 : (ord + 1));
    std::size_t work_per_point = rank;
    for (std::size_t d = 0; d < rank; ++d) {
        if (!detail::try_multiply(work_per_point, taps, kIndexLimit, work_per_point)) {
            work_per_point = kIndexLimit;
            break;
        }
    }
    const std::size_t total_work = (out_elems > kIndexLimit / work_per_point)
        ? kIndexLimit
        : out_elems * work_per_point;
    const int threads = detail::active_workers(total_work);

    const void* raw_same = (ord == 0 && !use_prefilter && source_type == output_type) ? input : nullptr;
    const std::size_t same_sz = raw_same ? pixel_size(source_type) : 0;

    detail::partition(out_elems, threads, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (use_prefilter) {
            const double* src = coeffs.data();
            eval_nd_range(rank, out_elems, ord, options.border, options.cval, pad,
                          in_shape.data(), eff_shape.data(), eff_strides.data(), coords,
                          output, output_type, nullptr, 0, begin, end,
                          [src](std::size_t idx) noexcept { return src[idx]; });
        } else if (source_type == PixelType::float64) {
            const auto* src = static_cast<const double*>(input);
            eval_nd_range(rank, out_elems, ord, options.border, options.cval, 0,
                          in_shape.data(), eff_shape.data(), eff_strides.data(), coords,
                          output, output_type, raw_same, same_sz, begin, end,
                          [src](std::size_t idx) noexcept { return src[idx]; });
        } else if (source_type == PixelType::float32) {
            const auto* src = static_cast<const float*>(input);
            eval_nd_range(rank, out_elems, ord, options.border, options.cval, 0,
                          in_shape.data(), eff_shape.data(), eff_strides.data(), coords,
                          output, output_type, raw_same, same_sz, begin, end,
                          [src](std::size_t idx) noexcept { return static_cast<double>(src[idx]); });
        } else if (source_type == PixelType::uint8) {
            const auto* src = static_cast<const std::uint8_t*>(input);
            eval_nd_range(rank, out_elems, ord, options.border, options.cval, 0,
                          in_shape.data(), eff_shape.data(), eff_strides.data(), coords,
                          output, output_type, raw_same, same_sz, begin, end,
                          [src](std::size_t idx) noexcept { return static_cast<double>(src[idx]); });
        } else {
            eval_nd_range(rank, out_elems, ord, options.border, options.cval, 0,
                          in_shape.data(), eff_shape.data(), eff_strides.data(), coords,
                          output, output_type, raw_same, same_sz, begin, end,
                          [input, source_type](std::size_t idx) noexcept {
                              return read_as_double(input, source_type, idx);
                          });
        }
    });

    return true;
}

bool remap_2d_into(const void* input, const void* map_y, const void* map_x, void* output,
                   PixelType source_type, PixelType map_type, PixelType output_type,
                   std::size_t src_h, std::size_t src_w, std::size_t channels,
                   std::size_t dst_h, std::size_t dst_w,
                   const RemapOptions& options) {
    if (!valid_pixel_type(source_type) || !valid_pixel_type(output_type) ||
        (map_type != PixelType::float32 && map_type != PixelType::float64) ||
        !valid_order(options.order) || !valid_border(options.border)) {
        return false;
    }
    if (src_h == 0 || src_w == 0 || channels == 0) {
        return false;
    }

    std::size_t src_pixels = 0;
    std::size_t src_elems = 0;
    std::size_t dst_pixels = 0;
    std::size_t dst_elems = 0;
    std::size_t dummy_bytes = 0;
    if (!detail::try_multiply(src_h, src_w, kIndexLimit, src_pixels) ||
        !detail::try_multiply(src_pixels, channels, kIndexLimit, src_elems) ||
        !detail::try_multiply(src_elems, pixel_size(source_type), kIndexLimit, dummy_bytes) ||
        !detail::try_multiply(dst_h, dst_w, kIndexLimit, dst_pixels) ||
        !detail::try_multiply(dst_pixels, channels, kIndexLimit, dst_elems) ||
        !detail::try_multiply(dst_elems, pixel_size(output_type), kIndexLimit, dummy_bytes) ||
        !detail::try_multiply(dst_pixels, pixel_size(map_type), kIndexLimit, dummy_bytes)) {
        return false;
    }
    if (dst_pixels == 0) {
        return true;
    }
    if (!input || !map_y || !map_x || !output) {
        return false;
    }

    auto to_cuda_dtype = [](PixelType pt, pipeline::DType& out) noexcept -> bool {
        switch (pt) {
            case PixelType::uint8: out = pipeline::DType::u8; return true;
            case PixelType::float32: out = pipeline::DType::f32; return true;
            case PixelType::float64: out = pipeline::DType::f64; return true;
            default: return false;
        }
    };
    const auto gpu_backend = slimcv::gpu::select_gpu_backend(dst_pixels, 262144);
    if (gpu_backend != slimcv::gpu::GpuBackend::cpu &&
        (options.order == RemapOrder::nearest || options.order == RemapOrder::linear) &&
        (options.border == GaussianBorder::constant ||
         options.border == GaussianBorder::reflect ||
         options.border == GaussianBorder::nearest)) {
        pipeline::DType src_dt{};
        pipeline::DType map_dt{};
        pipeline::DType dst_dt{};
        if (to_cuda_dtype(source_type, src_dt) &&
            to_cuda_dtype(map_type, map_dt) &&
            to_cuda_dtype(output_type, dst_dt)) {
            const auto interp = (options.order == RemapOrder::nearest)
                ? pipeline::backend::RemapInterp::nearest
                : pipeline::backend::RemapInterp::bilinear;
            const auto border = (options.border == GaussianBorder::constant)
                ? pipeline::backend::RemapBorder::constant
                : (options.border == GaussianBorder::reflect
                    ? pipeline::backend::RemapBorder::reflect
                    : pipeline::backend::RemapBorder::nearest);
            const bool gpu_ok = (gpu_backend == slimcv::gpu::GpuBackend::cuda)
                ? pipeline::backend::cuda_remap_2d(
                      input, map_y, map_x, output,
                      src_dt, map_dt, dst_dt,
                      src_h, src_w, channels,
                      dst_h, dst_w, interp, border, options.cval)
                : pipeline::backend::vulkan_remap_2d(
                      input, map_y, map_x, output,
                      src_dt, map_dt, dst_dt,
                      src_h, src_w, channels,
                      dst_h, dst_w, interp, border, options.cval);
            if (gpu_ok) {
                return true;
            }
        }
    }

    const bool map_f64 = (map_type == PixelType::float64);
    const int ord = static_cast<int>(options.order);

    // Fast nearest-neighbor path
    if (ord == 0) {
        const std::size_t row_elems = src_w * channels;
        const bool same_type = (source_type == output_type);
        const std::size_t elem_sz = pixel_size(source_type);
        detail::partition(dst_pixels, detail::active_workers(dst_pixels * channels),
            [&](std::size_t begin, std::size_t end, std::size_t) {
                for (std::size_t idx = begin; idx < end; ++idx) {
                    const double raw_y = map_f64 ? load_map<double>(map_y, idx) : load_map<float>(map_y, idx);
                    const double raw_x = map_f64 ? load_map<double>(map_x, idx) : load_map<float>(map_x, idx);
                    if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) {
                        for (std::size_t k = 0; k < channels; ++k) {
                            write_from_double(output, output_type, idx * channels + k, options.cval);
                        }
                        continue;
                    }
                    const double cy = extend_2d_coord(raw_y, src_h, options.border);
                    const double cx = extend_2d_coord(raw_x, src_w, options.border);
                    if (options.border == GaussianBorder::constant &&
                        (cy < -1.0 || cy > static_cast<double>(src_h) ||
                         cx < -1.0 || cx > static_cast<double>(src_w))) {
                        for (std::size_t k = 0; k < channels; ++k) {
                            write_from_double(output, output_type, idx * channels + k, options.cval);
                        }
                        continue;
                    }
                    const auto iy = static_cast<std::ptrdiff_t>(std::floor(cy + 0.5));
                    const auto ix = static_cast<std::ptrdiff_t>(std::floor(cx + 0.5));
                    const auto my = detail::map_border_index(iy, src_h, options.border);
                    const auto mx = detail::map_border_index(ix, src_w, options.border);
                    if (my < 0 || mx < 0) {
                        for (std::size_t k = 0; k < channels; ++k) {
                            write_from_double(output, output_type, idx * channels + k, options.cval);
                        }
                        continue;
                    }
                    const std::size_t src_base = static_cast<std::size_t>(my) * row_elems +
                                               static_cast<std::size_t>(mx) * channels;
                    const std::size_t dst_base = idx * channels;
                    if (same_type) {
                        std::memcpy(static_cast<unsigned char*>(output) + dst_base * elem_sz,
                                    static_cast<const unsigned char*>(input) + src_base * elem_sz,
                                    channels * elem_sz);
                    } else {
                        for (std::size_t k = 0; k < channels; ++k) {
                            write_from_double(output, output_type, dst_base + k,
                                              read_as_double(input, source_type, src_base + k));
                        }
                    }
                }
            });
        return true;
    }

    // Bilinear fast path (with AVX2 interior acceleration for float32 and float64)
    if (ord == 1) {
        const Remap2DBilinearScalarCtx ctx{
            input, map_y, map_x, output,
            source_type, map_type, output_type,
            src_h, src_w, channels, options.border, options.cval
        };
        if (source_type == PixelType::float32 && output_type == PixelType::float32) {
            if (map_f64) run_bilinear_2d_typed<float, float, true>(ctx, dst_pixels);
            else run_bilinear_2d_typed<float, float, false>(ctx, dst_pixels);
        } else if (source_type == PixelType::float64 && output_type == PixelType::float64) {
            if (map_f64) run_bilinear_2d_typed<double, double, true>(ctx, dst_pixels);
            else run_bilinear_2d_typed<double, double, false>(ctx, dst_pixels);
        } else if (source_type == PixelType::uint8 && output_type == PixelType::uint8) {
            if (map_f64) run_bilinear_2d_typed<std::uint8_t, std::uint8_t, true>(ctx, dst_pixels);
            else run_bilinear_2d_typed<std::uint8_t, std::uint8_t, false>(ctx, dst_pixels);
        } else {
            run_bilinear_2d_generic(ctx, dst_pixels);
        }
        return true;
    }

    // Higher-order 2D interpolation:
    // - order == cubic && !prefilter -> Catmull-Rom cubic (4x4, unprefiltered)
    // - order == lanczos             -> Lanczos-3 (6x6, unprefiltered)
    // - order in {2..5} && prefilter -> B-spline prefilter per channel + B-spline weights
    // - order in {2,4,5} && !prefilter -> B-spline weights directly on unprefiltered image
    const bool use_catmull_rom = (ord == 3 && !options.prefilter);
    const bool use_lanczos = (ord == 6);
    const bool use_prefilter = (ord >= 2 && ord <= 5 && options.prefilter);

    const std::size_t pad = (use_prefilter &&
        (options.border == GaussianBorder::constant || options.border == GaussianBorder::nearest))
        ? std::size_t(12) : std::size_t(0);
    if (src_h > kIndexLimit - 2 * pad || src_w > kIndexLimit - 2 * pad) {
        return false;
    }
    const std::size_t eff_h = src_h + 2 * pad;
    const std::size_t eff_w = src_w + 2 * pad;
    std::size_t plane_elems = 0;
    std::size_t total_coeff_elems = 0;
    if (!detail::try_multiply(eff_h, eff_w, kIndexLimit, plane_elems) ||
        !detail::try_multiply(plane_elems, channels, kIndexLimit / sizeof(double), total_coeff_elems)) {
        return false;
    }

    std::vector<double> coeffs;
    if (use_prefilter) {
        coeffs.resize(total_coeff_elems);
        const std::size_t src_row_elems = src_w * channels;
        for (std::size_t k = 0; k < channels; ++k) {
            double* plane = coeffs.data() + k * plane_elems;
            detail::partition(eff_h, detail::active_workers(plane_elems),
                [&](std::size_t begin, std::size_t end, std::size_t) {
                    for (std::size_t r = begin; r < end; ++r) {
                        const auto mr = detail::map_border_index(
                            static_cast<std::ptrdiff_t>(r) - static_cast<std::ptrdiff_t>(pad),
                            src_h, options.border);
                        for (std::size_t c = 0; c < eff_w; ++c) {
                            const auto mc = detail::map_border_index(
                                static_cast<std::ptrdiff_t>(c) - static_cast<std::ptrdiff_t>(pad),
                                src_w, options.border);
                            plane[r * eff_w + c] = (mr < 0 || mc < 0)
                                ? options.cval
                                : read_as_double(input, source_type,
                                                 static_cast<std::size_t>(mr) * src_row_elems +
                                                 static_cast<std::size_t>(mc) * channels + k);
                        }
                    }
                });
            detail::spline_filter_into(plane, plane, {eff_h, eff_w}, ord, options.border, false, true);
        }
    }

    const int taps = use_catmull_rom ? 4 : (use_lanczos ? 6 : (ord + 1));
    const double oob_margin = static_cast<double>(taps) + 2.0;
    const std::size_t src_row_elems = src_w * channels;
    const std::size_t work = dst_pixels * channels * static_cast<std::size_t>(taps * taps);

    detail::partition(dst_pixels, detail::active_workers(work),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            std::array<std::ptrdiff_t, 6> y_idx{};
            std::array<std::ptrdiff_t, 6> x_idx{};
            std::array<double, 6> wy{};
            std::array<double, 6> wx{};

            for (std::size_t idx = begin; idx < end; ++idx) {
                const double raw_y = map_f64 ? load_map<double>(map_y, idx) : load_map<float>(map_y, idx);
                const double raw_x = map_f64 ? load_map<double>(map_x, idx) : load_map<float>(map_x, idx);
                if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) {
                    for (std::size_t k = 0; k < channels; ++k) {
                        write_from_double(output, output_type, idx * channels + k, options.cval);
                    }
                    continue;
                }

                double cy = 0.0;
                double cx = 0.0;
                if (options.border == GaussianBorder::nearest) {
                    const double margin = static_cast<double>(taps) + 2.0;
                    cy = std::clamp(raw_y + static_cast<double>(pad), -margin, static_cast<double>(eff_h - 1) + margin);
                    cx = std::clamp(raw_x + static_cast<double>(pad), -margin, static_cast<double>(eff_w - 1) + margin);
                } else {
                    cy = extend_2d_coord(raw_y, src_h, options.border);
                    cx = extend_2d_coord(raw_x, src_w, options.border);
                    if (options.border == GaussianBorder::constant &&
                        (cy < -oob_margin || cy > static_cast<double>(src_h) + oob_margin ||
                         cx < -oob_margin || cx > static_cast<double>(src_w) + oob_margin)) {
                        for (std::size_t k = 0; k < channels; ++k) {
                            write_from_double(output, output_type, idx * channels + k, options.cval);
                        }
                        continue;
                    }

                    cy += static_cast<double>(pad);
                    cx += static_cast<double>(pad);
                }

                std::ptrdiff_t first_y = 0;
                std::ptrdiff_t first_x = 0;
                if (use_catmull_rom) {
                    const double fy = std::floor(cy);
                    const double fx = std::floor(cx);
                    first_y = static_cast<std::ptrdiff_t>(fy) - 1;
                    first_x = static_cast<std::ptrdiff_t>(fx) - 1;
                    const auto cw_y = catmull_rom_weights(cy - fy);
                    const auto cw_x = catmull_rom_weights(cx - fx);
                    std::copy_n(cw_y.data(), 4, wy.data());
                    std::copy_n(cw_x.data(), 4, wx.data());
                } else if (use_lanczos) {
                    wy = lanczos3_weights(cy, first_y);
                    wx = lanczos3_weights(cx, first_x);
                } else {
                    const auto oy = static_cast<std::ptrdiff_t>(std::floor(cy + ((ord & 1) ? 0.0 : 0.5)));
                    const auto ox = static_cast<std::ptrdiff_t>(std::floor(cx + ((ord & 1) ? 0.0 : 0.5)));
                    first_y = oy - ord / 2;
                    first_x = ox - ord / 2;
                    wy = spline_weights(cy, ord);
                    wx = spline_weights(cx, ord);
                }

                for (int t = 0; t < taps; ++t) {
                    y_idx[t] = detail::map_border_index(first_y + t, eff_h, options.border);
                    x_idx[t] = detail::map_border_index(first_x + t, eff_w, options.border);
                }

                for (std::size_t k = 0; k < channels; ++k) {
                    double sum = 0.0;
                    if (use_prefilter) {
                        const double* plane = coeffs.data() + k * plane_elems;
                        for (int ty = 0; ty < taps; ++ty) {
                            double row_sum = 0.0;
                            if (y_idx[ty] < 0) {
                                row_sum = options.cval;
                            } else {
                                const double* row_ptr = plane + static_cast<std::size_t>(y_idx[ty]) * eff_w;
                                for (int tx = 0; tx < taps; ++tx) {
                                    const double v = (x_idx[tx] < 0) ? options.cval : row_ptr[x_idx[tx]];
                                    row_sum += wx[tx] * v;
                                }
                            }
                            sum += wy[ty] * row_sum;
                        }
                    } else {
                        for (int ty = 0; ty < taps; ++ty) {
                            double row_sum = 0.0;
                            if (y_idx[ty] < 0) {
                                row_sum = options.cval;
                            } else {
                                const std::size_t row_base = static_cast<std::size_t>(y_idx[ty]) * src_row_elems + k;
                                for (int tx = 0; tx < taps; ++tx) {
                                    const double v = (x_idx[tx] < 0)
                                        ? options.cval
                                        : read_as_double(input, source_type,
                                                         row_base + static_cast<std::size_t>(x_idx[tx]) * channels);
                                    row_sum += wx[tx] * v;
                                }
                            }
                            sum += wy[ty] * row_sum;
                        }
                    }
                    write_from_double(output, output_type, idx * channels + k, sum);
                }
            }
        });

    return true;
}

} // namespace slimcv

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
