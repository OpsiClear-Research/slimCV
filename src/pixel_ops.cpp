#include "slimcv/pixel_ops.hpp"
#include "slimcv/runtime.hpp"
#include "checked_math.hpp"
#include "execution.hpp"
#include "pixel_ops_detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b) {
    constexpr auto limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());
    std::size_t result;
    if (!detail::try_multiply(a, b, limit, result)) {
        throw std::overflow_error("pixel operation buffer size overflow");
    }
    return result;
}

void check_overlap(const void* in, std::size_t in_bytes, const void* out,
                   std::size_t out_bytes, bool allow_exact_alias) {
    if (allow_exact_alias && in == out && in_bytes == out_bytes) return;
    const auto first = reinterpret_cast<std::uintptr_t>(in);
    const auto second = reinterpret_cast<std::uintptr_t>(out);
    // Compare distances without forming potentially overflowing end addresses.
    if (first <= second ? second - first < in_bytes : first - second < out_bytes) {
        throw std::invalid_argument("pixel operation buffers overlap");
    }
}

template<class... Pointers>
bool has_pixels(std::size_t count, Pointers... pointers) {
    if (!count) return false;
    if (!(... && (pointers != nullptr))) {
        throw std::invalid_argument("nonnull pixel buffers required");
    }
    return true;
}

template<bool AllowU16 = false, class F>
void visit_type(PixelType type, F run) {
    switch (type) {
        case PixelType::uint8: run(std::uint8_t{}); return;
        case PixelType::uint16:
            if constexpr (AllowU16) {
                run(std::uint16_t{});
                return;
            }
            break;
        case PixelType::float32: run(float{}); return;
        case PixelType::float64: run(double{}); return;
        default: break;
    }
    throw std::invalid_argument("unsupported pixel type");
}

template<class F>
void for_ranges(std::size_t count, F run) {
    detail::partition(count, detail::active_workers(count),
                      [&](auto begin, auto end, auto) { run(begin, end); });
}

template<class T>
constexpr double integer_max = (std::numeric_limits<T>::max)();

template<class T>
double normalized(T value) {
    if constexpr (std::is_integral_v<T>) return double(value) / integer_max<T>;
    return value;
}

template<class T>
T rounded_clamped(double value) {
    const double clamped = (std::min)((std::max)(0.0, value), integer_max<T>);
    return static_cast<T>(std::llround(clamped));
}

template<class T>
void apply_lut_1d(const T* src, T* dst, std::size_t pixels, std::size_t channels,
                  const T* lut, bool per_channel) {
    constexpr auto entries = std::size_t(integer_max<T>) + 1;
    if (!channels || !lut) throw std::invalid_argument("channels and LUT required");
    const auto lut_bytes = checked_product(per_channel ? channels : 1, entries * sizeof(T));
    const auto count = checked_product(pixels, channels);
    const auto bytes = checked_product(count, sizeof(T));
    if (!has_pixels(count, src, dst)) return;
    check_overlap(src, bytes, dst, bytes, true);
    check_overlap(lut, lut_bytes, dst, bytes, false);

    if (per_channel) {
        for_ranges(pixels, [&](auto begin, auto end) {
            for (auto i = begin; i < end; ++i) {
                for (std::size_t c = 0; c < channels; ++c) {
                    const auto index = i * channels + c;
                    dst[index] = lut[c * entries + src[index]];
                }
            }
        });
    } else {
        for_ranges(count, [&](auto begin, auto end) {
            for (auto i = begin; i < end; ++i) dst[i] = lut[src[i]];
        });
    }
}

struct Coordinate {
    std::size_t index;
    double fraction;
};

Coordinate lut_coordinate(double value, std::size_t size) {
    // Saturate to the nearest endpoint and map NaN to the lower endpoint.
    const double position = (std::min)((std::max)(0.0, value), 1.0) * double(size - 1);
    const auto index = (std::min)(size - 2, static_cast<std::size_t>(position));
    return {index, (std::min)(1.0, position - double(index))};
}

struct LutAxis {
    double fraction;
    std::size_t stride;
};

template<class T>
void lut_3d(const T* rgb, T* dst, std::size_t pixels, std::size_t channels,
            std::size_t size_r, std::size_t size_g, std::size_t size_b,
            std::size_t stride_g, std::size_t stride_b, const float* table) {
    for_ranges(pixels, [&](auto begin, auto end) {
        for (auto i = begin; i < end; ++i) {
            const auto r = lut_coordinate(normalized(rgb[3 * i]), size_r);
            const auto g = lut_coordinate(normalized(rgb[3 * i + 1]), size_g);
            const auto b = lut_coordinate(normalized(rgb[3 * i + 2]), size_b);
            // The descending fraction order selects one of the six tetrahedra.
            // Walk its three edges, from the low corner to the high corner.
            LutAxis first{r.fraction, channels};
            LutAxis second{g.fraction, stride_g};
            LutAxis third{b.fraction, stride_b};
            if (first.fraction < second.fraction) std::swap(first, second);
            if (second.fraction < third.fraction) std::swap(second, third);
            if (first.fraction < second.fraction) std::swap(first, second);

            const auto* v0 = table + r.index * channels + g.index * stride_g + b.index * stride_b;
            const auto* v1 = v0 + first.stride;
            const auto* v2 = v1 + second.stride;
            const auto* v3 = v2 + third.stride;
            for (std::size_t c = 0; c < channels; ++c) {
                const double value = v0[c] + first.fraction * (double(v1[c]) - v0[c])
                    + second.fraction * (double(v2[c]) - v1[c])
                    + third.fraction * (double(v3[c]) - v2[c]);
                if constexpr (std::is_integral_v<T>) {
                    dst[i * channels + c] = rounded_clamped<T>(value * integer_max<T>);
                } else {
                    dst[i * channels + c] = static_cast<T>(value);
                }
            }
        }
    });
}

template<class T>
void alpha_composite(const T* dst, const T* src, T* out, std::size_t pixels) {
    for_ranges(pixels, [&](auto begin, auto end) {
        for (auto i = begin; i < end; ++i) {
            const auto* d = dst + 4 * i;
            const auto* s = src + 4 * i;
            auto* o = out + 4 * i;
            constexpr T opaque = std::is_integral_v<T> ? T{255} : T{1};
            const T as = s[3], ad = d[3];
            if (as == T{0} && ad == T{0}) {
                std::fill_n(o, 4, T{0});
                continue;
            }
            if (as == T{0} || as == opaque || ad == T{0}) {
                const auto* pixel = as == T{0} ? d : s;
                if (o != pixel) std::memcpy(o, pixel, 4 * sizeof(T));
                continue;
            }
            if constexpr (std::is_integral_v<T>) {
                const auto remaining = 255u - as;
                if (ad == opaque) {
                    for (int c = 0; c < 3; ++c) {
                        const auto numerator = std::uint32_t{s[c]} * as + std::uint32_t{d[c]} * remaining;
                        o[c] = static_cast<T>((numerator + 127u) / 255u);
                    }
                    o[3] = opaque;
                    continue;
                }
                const std::uint32_t ab = ad * remaining;
                const std::uint32_t ao255 = as * 255u + ab;
                for (int c = 0; c < 3; ++c) {
                    const auto numerator = s[c] * as * 255u + d[c] * ab;
                    o[c] = static_cast<T>((numerator + ao255 / 2u) / ao255);
                }
                o[3] = static_cast<T>((ao255 + 127u) / 255u);
            } else {
                const T remaining = T{1} - as;
                const T ao = as + ad * remaining;
                for (int c = 0; c < 3; ++c) {
                    o[c] = ao > 0 ? (s[c] * as + d[c] * ad * remaining) / ao : T{0};
                }
                o[3] = ao;
            }
        }
    });
}

template<class T>
void blend(const T* a, const T* b, T* out, std::size_t count, double alpha) {
    if (alpha == 0.0 || alpha == 1.0) {
        const auto* endpoint = alpha == 0.0 ? a : b;
        if (count && endpoint != out) std::copy_n(endpoint, count, out);
        return;
    }
    using Weight = std::conditional_t<std::is_integral_v<T>, double, T>;
    if constexpr (!std::is_same_v<T, double>) {
        // Avoid overflowing weights or products for extreme finite alpha.
        const double max_weight = std::is_integral_v<T>
            ? (std::numeric_limits<double>::max)() / integer_max<T>
            : (std::numeric_limits<float>::max)();
        if (std::abs(alpha) > max_weight) {
            for_ranges(count, [&](auto begin, auto end) {
                for (auto i = begin; i < end; ++i) {
                    if (a[i] == b[i]) {
                        out[i] = a[i];
                        continue;
                    }
                    const double value = double(a[i]) + (double(b[i]) - double(a[i])) * alpha;
                    if constexpr (std::is_integral_v<T>) out[i] = rounded_clamped<T>(value);
                    else out[i] = static_cast<T>(value);
                }
            });
            return;
        }
    }
    const auto wa = static_cast<Weight>(1.0 - alpha);
    const auto wb = static_cast<Weight>(alpha);
    const bool interpolate = alpha > 0.0 && alpha < 1.0;
#ifdef SLIMCV_AVX2
    const bool use_simd = std::is_floating_point_v<T> && has_avx2();
#endif
    for_ranges(count, [&](auto begin, auto end) {
#ifdef SLIMCV_AVX2
        if (use_simd) {
            if constexpr (std::is_same_v<T, float>) {
                begin += detail::blend_f32_avx2(a + begin, b + begin, out + begin, end - begin, wa, wb,
                                                interpolate);
            } else if constexpr (std::is_same_v<T, double>) {
                begin += detail::blend_f64_avx2(a + begin, b + begin, out + begin, end - begin, wa, wb,
                                                interpolate);
            }
        }
#endif
        for (auto i = begin; i < end; ++i) {
            if constexpr (std::is_integral_v<T>) {
                // For extrapolation equal inputs retain their value even when
                // the difference between alpha and 1 - alpha loses precision.
                out[i] = a[i] == b[i] ? a[i] : rounded_clamped<T>(a[i] * wa + b[i] * wb);
            } else {
                const T x = a[i], y = b[i];
                if (x == y) out[i] = x;
                else if (std::signbit(x) != std::signbit(y) &&
                         (interpolate || (std::isfinite(x) && std::isfinite(y) &&
                          std::abs(x) > (std::numeric_limits<T>::max)() - std::abs(y)))) {
                    // The weighted products keep an opposite-sign difference from overflowing.
                    out[i] = x * wa + y * wb;
                } else {
                    out[i] = x + (y - x) * wb;
                }
            }
        }
    });
}

template<class T, class Mask>
void composite_mask(const T* a, const T* b, const Mask* mask, T* out,
                    std::size_t pixels, std::size_t channels) {
    for_ranges(pixels, [&](auto begin, auto end) {
        for (auto i = begin; i < end; ++i) {
            const double wa = normalized(mask[i]);
            const double wb = 1.0 - wa;
            for (auto j = i * channels; j < (i + 1) * channels; ++j) {
                const double value = double(a[j]) * wa + double(b[j]) * wb;
                if constexpr (std::is_integral_v<T>) out[j] = rounded_clamped<T>(value);
                else out[j] = static_cast<T>(value);
            }
        }
    });
}

template<ChannelOp Op>
double blend_mode(double a, double b) {
    if constexpr (Op == ChannelOp::multiply) return a * b;
    else if constexpr (Op == ChannelOp::screen) {
        if ((a == 1.0 && std::isfinite(b)) || (b == 1.0 && std::isfinite(a))) return 1.0;
        return a + b - a * b;
    } else if constexpr (Op == ChannelOp::overlay) {
        return a < 0.5 ? 2.0 * a * b : (2.0 * a - 1.0) + 2.0 * (1.0 - a) * b;
    } else if constexpr (Op == ChannelOp::soft_light) {
        return a * a + 2.0 * b * a * (1.0 - a);
    } else {
        return b < 0.5 ? 2.0 * a * b : (2.0 * b - 1.0) + 2.0 * (1.0 - b) * a;
    }
}

template<ChannelOp Op, class T>
T channel_value(T a, T b, double scale, double offset) {
    (void)scale;
    (void)offset;
    if constexpr (Op == ChannelOp::add_sat || Op == ChannelOp::sub_sat) {
        constexpr double max_value = std::is_integral_v<T> ? integer_max<T> : 1.0;
        const double sum = Op == ChannelOp::add_sat ? double(a) + b : double(a) - b;
        return static_cast<T>((std::min)((std::max)(sum / scale + offset, 0.0), max_value));
    } else if constexpr (Op == ChannelOp::add_mod) {
        return static_cast<T>(a + b);
    } else if constexpr (Op == ChannelOp::sub_mod) {
        return static_cast<T>(a - b);
    } else if constexpr (Op == ChannelOp::absdiff) {
        if constexpr (std::is_floating_point_v<T>) return std::fabs(a - b);
        return a < b ? static_cast<T>(b - a) : static_cast<T>(a - b);
    } else if constexpr (Op == ChannelOp::darker || Op == ChannelOp::lighter) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(a) || std::isnan(b)) return T(a + b);
        }
        if constexpr (Op == ChannelOp::darker) return (std::min)(a, b);
        else return (std::max)(a, b);
    } else if constexpr (Op == ChannelOp::bit_and) {
        return static_cast<T>(a & b);
    } else if constexpr (Op == ChannelOp::bit_or) {
        return static_cast<T>(a | b);
    } else if constexpr (Op == ChannelOp::bit_xor) {
        return static_cast<T>(a ^ b);
    } else {
        const double value = blend_mode<Op>(normalized(a), normalized(b));
        if constexpr (std::is_integral_v<T>) return rounded_clamped<T>(value * integer_max<T>);
        else return static_cast<T>(value);
    }
}

template<ChannelOp Op, class T>
void channel_op(const T* a, const T* b, T* out, std::size_t count,
                double scale, double offset) {
#ifdef SLIMCV_AVX2
    constexpr bool saturating = Op == ChannelOp::add_sat || Op == ChannelOp::sub_sat;
    constexpr bool simd_op = saturating || Op == ChannelOp::add_mod || Op == ChannelOp::sub_mod
        || Op == ChannelOp::absdiff || Op >= ChannelOp::darker;
    const bool use_simd = std::is_same_v<T, std::uint8_t> && simd_op
        && (!saturating || (scale == 1.0 && offset == 0.0)) && has_avx2();
#endif
    for_ranges(count, [&](auto begin, auto end) {
#ifdef SLIMCV_AVX2
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            if (use_simd) {
                begin += detail::channel_op_u8_avx2(a + begin, b + begin, out + begin, end - begin, Op);
            }
        }
#endif
        for (auto i = begin; i < end; ++i) out[i] = channel_value<Op>(a[i], b[i], scale, offset);
    });
}

template<class T>
void dispatch_channel_op(const T* a, const T* b, T* out, std::size_t count,
                         ChannelOp op, double scale, double offset) {
    switch (op) {
#define PIXEL_OP_CASE(name) case ChannelOp::name: return channel_op<ChannelOp::name>(a, b, out, count, scale, offset)
        PIXEL_OP_CASE(add_sat);
        PIXEL_OP_CASE(sub_sat);
        PIXEL_OP_CASE(add_mod);
        PIXEL_OP_CASE(sub_mod);
        PIXEL_OP_CASE(absdiff);
        PIXEL_OP_CASE(multiply);
        PIXEL_OP_CASE(screen);
        PIXEL_OP_CASE(overlay);
        PIXEL_OP_CASE(soft_light);
        PIXEL_OP_CASE(hard_light);
        PIXEL_OP_CASE(darker);
        PIXEL_OP_CASE(lighter);
#undef PIXEL_OP_CASE
        default: break;
    }
    if constexpr (std::is_integral_v<T>) {
        switch (op) {
            case ChannelOp::bit_and: return channel_op<ChannelOp::bit_and>(a, b, out, count, scale, offset);
            case ChannelOp::bit_or: return channel_op<ChannelOp::bit_or>(a, b, out, count, scale, offset);
            case ChannelOp::bit_xor: return channel_op<ChannelOp::bit_xor>(a, b, out, count, scale, offset);
            default: break;
        }
    }
}

}  // namespace

void apply_lut_u8_into(const std::uint8_t* src, std::uint8_t* dst,
                       std::size_t pixels, std::size_t channels,
                       const std::uint8_t* lut, bool per_channel_lut) {
    apply_lut_1d(src, dst, pixels, channels, lut, per_channel_lut);
}

void apply_lut_u16_into(const std::uint16_t* src, std::uint16_t* dst,
                        std::size_t pixels, std::size_t channels,
                        const std::uint16_t* lut, bool per_channel_lut) {
    apply_lut_1d(src, dst, pixels, channels, lut, per_channel_lut);
}

void apply_lut_3d_into(const void* src_rgb, void* dst, PixelType type,
                       std::size_t pixels, std::size_t out_channels,
                       std::size_t size_r, std::size_t size_g, std::size_t size_b,
                       const float* lut_table) {
    if ((out_channels != 3 && out_channels != 4) || size_r < 2 || size_g < 2
        || size_b < 2 || !lut_table) {
        throw std::invalid_argument("invalid 3-D LUT shape or table");
    }
    const auto stride_g = checked_product(size_r, out_channels);
    const auto stride_b = checked_product(size_g, stride_g);
    const auto table_bytes = checked_product(checked_product(size_b, stride_b), sizeof(float));
    visit_type(type, [&](auto pixel) {
        using T = decltype(pixel);
        const auto src_bytes = checked_product(pixels, 3 * sizeof(T));
        const auto dst_bytes = checked_product(pixels, out_channels * sizeof(T));
        if (!has_pixels(pixels, src_rgb, dst)) return;
        check_overlap(src_rgb, src_bytes, dst, dst_bytes, out_channels == 3);
        check_overlap(lut_table, table_bytes, dst, dst_bytes, false);
        lut_3d(static_cast<const T*>(src_rgb), static_cast<T*>(dst), pixels, out_channels,
               size_r, size_g, size_b, stride_g, stride_b, lut_table);
    });
}

void alpha_composite_into(const void* dst_rgba, const void* src_rgba, void* out_rgba,
                          PixelType type, std::size_t pixels) {
    visit_type(type, [&](auto pixel) {
        using T = decltype(pixel);
        const auto bytes = checked_product(pixels, 4 * sizeof(T));
        if (!has_pixels(pixels, dst_rgba, src_rgba, out_rgba)) return;
        check_overlap(dst_rgba, bytes, out_rgba, bytes, true);
        check_overlap(src_rgba, bytes, out_rgba, bytes, true);
        alpha_composite(static_cast<const T*>(dst_rgba), static_cast<const T*>(src_rgba),
                        static_cast<T*>(out_rgba), pixels);
    });
}

void blend_into(const void* a, const void* b, void* out,
                PixelType type, std::size_t count, double alpha) {
    if (!std::isfinite(alpha)) throw std::invalid_argument("blend alpha must be finite");
    visit_type<true>(type, [&](auto pixel) {
        using T = decltype(pixel);
        const auto bytes = checked_product(count, sizeof(T));
        if (!has_pixels(count, a, b, out)) return;
        check_overlap(a, bytes, out, bytes, true);
        check_overlap(b, bytes, out, bytes, true);
        blend(static_cast<const T*>(a), static_cast<const T*>(b), static_cast<T*>(out), count, alpha);
    });
}

void composite_mask_into(const void* a, const void* b, const void* mask, void* out,
                         PixelType image_type, PixelType mask_type,
                         std::size_t pixels, std::size_t channels) {
    if (channels < 1 || channels > 4) throw std::invalid_argument("one to four channels required");
    visit_type(image_type, [&](auto pixel) {
        using T = decltype(pixel);
        const auto bytes = checked_product(pixels, channels * sizeof(T));
        visit_type(mask_type, [&](auto mask_value) {
            using Mask = decltype(mask_value);
            const auto mask_bytes = checked_product(pixels, sizeof(Mask));
            if (!has_pixels(pixels, a, b, mask, out)) return;
            check_overlap(a, bytes, out, bytes, true);
            check_overlap(b, bytes, out, bytes, true);
            check_overlap(mask, mask_bytes, out, bytes, false);
            composite_mask(static_cast<const T*>(a), static_cast<const T*>(b),
                           static_cast<const Mask*>(mask), static_cast<T*>(out), pixels, channels);
        });
    });
}

void channel_op_into(const void* a, const void* b, void* out,
                     PixelType type, std::size_t count, ChannelOp op,
                     double scale, double offset) {
    if ((op == ChannelOp::add_sat || op == ChannelOp::sub_sat) &&
        (!std::isfinite(scale) || scale == 0.0 || !std::isfinite(offset))) {
        throw std::invalid_argument("channel op requires finite, nonzero scale and finite offset");
    }
    if (op < ChannelOp::add_sat || op > ChannelOp::bit_xor) {
        throw std::invalid_argument("unknown channel op");
    }
    visit_type<true>(type, [&](auto pixel) {
        using T = decltype(pixel);
        if (std::is_floating_point_v<T> && op >= ChannelOp::bit_and) {
            throw std::invalid_argument("bitwise channel ops require integral pixels");
        }
        const auto bytes = checked_product(count, sizeof(T));
        if (!has_pixels(count, a, b, out)) return;
        check_overlap(a, bytes, out, bytes, true);
        check_overlap(b, bytes, out, bytes, true);
        dispatch_channel_op(static_cast<const T*>(a), static_cast<const T*>(b),
                            static_cast<T*>(out), count, op, scale, offset);
    });
}

}  // namespace slimcv
