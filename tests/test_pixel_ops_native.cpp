#include "slimcv/pixel_ops.hpp"
#include "slimcv/runtime.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace {
using namespace slimcv;
using U8 = std::uint8_t;
using U16 = std::uint16_t;

template<class T> constexpr PixelType pixel_type =
    std::is_same_v<T, U8> ? PixelType::uint8 :
    std::is_same_v<T, U16> ? PixelType::uint16 :
    std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;

constexpr std::size_t parallel_size = 256 * 1024 + 9;
constexpr std::size_t sizes[] = {0, 1, 7, 15, 31, 32, 33, 4097, parallel_size};

void require(bool condition, const char* expression, int line) {
    if (!condition) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

template<class Exception, class F>
bool throws(F call) {
    try {
        call();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

template<class T, class F>
std::vector<T> check_workers(std::size_t size, F call) {
    set_num_threads(1);
    std::vector<T> serial(size, T{17});
    call(serial.data());
#ifdef _OPENMP
    std::vector<T> parallel(size, T{23});
    set_num_threads(4);
    call(parallel.data());
    set_num_threads(1);
    CHECK(!size || std::memcmp(serial.data(), parallel.data(), size * sizeof(T)) == 0);
#endif
    return serial;
}

template<class T>
void check_expected(T actual, double expected) {
    if constexpr (std::is_integral_v<T>) {
        CHECK(actual == expected);
    } else {
        constexpr double tolerance = 8 * std::numeric_limits<T>::epsilon();
        CHECK(std::abs(actual - expected) <= tolerance * (std::max)(1.0, std::abs(expected)));
    }
}

template<class T>
void test_lut_1d() {
    constexpr std::size_t entries = std::size_t((std::numeric_limits<T>::max)()) + 1;
    auto apply = [](const T* in, T* out, std::size_t pixels, std::size_t channels,
                    const T* table, bool per_channel) {
        if constexpr (std::is_same_v<T, U8>) {
            apply_lut_u8_into(in, out, pixels, channels, table, per_channel);
        } else {
            apply_lut_u16_into(in, out, pixels, channels, table, per_channel);
        }
    };
    for (std::size_t channels : {1u, 2u, 3u, 4u, 5u}) {
        std::vector<T> table(channels * entries);
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t x = 0; x < entries; ++x) {
                table[c * entries + x] = static_cast<T>(entries - 1 - x + 17 * c);
            }
        }
        const std::size_t lengths[] = {0, entries, parallel_size};
        for (auto pixels : lengths) {
            std::vector<T> src(pixels * channels);
            for (std::size_t i = 0; i < pixels; ++i) {
                for (std::size_t c = 0; c < channels; ++c) {
                    src[i * channels + c] = static_cast<T>(i + c * 13);
                }
            }
            for (bool per_channel : {false, true}) {
                const auto result = check_workers<T>(src.size(), [&](auto* out) {
                    apply(src.data(), out, pixels, channels, table.data(), per_channel);
                });
                for (std::size_t i = 0; i < src.size(); ++i) {
                    const auto c = per_channel ? i % channels : 0;
                    CHECK(result[i] == static_cast<T>(entries - 1 - src[i] + 17 * c));
                }
            }
        }
    }
}

template<class T>
void test_lut_3d() {
    constexpr std::size_t nr = 3, ng = 2, nb = 4;
    const T max_value = std::is_integral_v<T> ? T{255} : T{1};
    const std::array<T, 12> rgb{T{0}, T{0}, T{0}, max_value, max_value, max_value,
                                T(max_value * 0.2), T(max_value * 0.7), T(max_value * 0.4),
                                max_value, T{0}, T(max_value * 0.3)};
    for (std::size_t channels : {3u, 4u}) {
        for (bool swapped : {false, true}) {
            std::vector<float> table(nr * ng * nb * channels);
            for (std::size_t b = 0; b < nb; ++b) {
                for (std::size_t g = 0; g < ng; ++g) {
                    for (std::size_t r = 0; r < nr; ++r) {
                        const float red = float(r) / (nr - 1);
                        const float green = float(g) / (ng - 1);
                        const float blue = float(b) / (nb - 1);
                        auto* entry = table.data() + ((b * ng + g) * nr + r) * channels;
                        entry[0] = swapped ? blue : red;
                        entry[1] = green;
                        entry[2] = swapped ? red : blue;
                        if (channels == 4) entry[3] = 1;
                    }
                }
            }
            const auto result = check_workers<T>(4 * channels, [&](auto* out) {
                apply_lut_3d_into(rgb.data(), out, pixel_type<T>, 4, channels, nr, ng, nb, table.data());
            });
            for (std::size_t i = 0; i < 4; ++i) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const double expected = rgb[i * 3 + (swapped ? 2 - c : c)];
                    CHECK(std::abs(double(result[i * channels + c]) - expected) <=
                          (std::is_integral_v<T> ? 0.0 : 1e-7));
                }
                if (channels == 4) CHECK(result[i * channels + 3] == max_value);
            }
        }
    }

    // Non-affine cube. Each vertex has a distinct value, so the expected
    // path through each tetrahedron contributes different weights.
    constexpr int paths[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                  {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    std::array<float, 8 * 3> table{};
    for (int i = 0; i < 8; ++i) {
        table[3 * i] = float(i * i) / 64.0f;
        table[3 * i + 1] = float((7 - i) * (7 - i)) / 64.0f;
        table[3 * i + 2] = 0.5f;
    }

    constexpr auto pixels = parallel_size;
    std::vector<T> src(pixels * 3);
    const T high = T(max_value * 0.75), mid = T(max_value * 0.5), low = T(max_value * 0.25);
    for (std::size_t i = 0; i < pixels; ++i) {
        const auto& path = paths[i % 6];
        src[3 * i + path[0]] = high;
        src[3 * i + path[1]] = mid;
        src[3 * i + path[2]] = low;
    }
    const auto result = check_workers<T>(src.size(), [&](auto* out) {
        apply_lut_3d_into(src.data(), out, pixel_type<T>, pixels, 3, 2, 2, 2, table.data());
    });
    const double h = double(high) / max_value, m = double(mid) / max_value, l = double(low) / max_value;
    for (std::size_t i = 0; i < pixels; ++i) {
        const auto& path = paths[i % 6];
        const int first = 1 << path[0], second = first | (1 << path[1]);
        for (int c = 0; c < 3; ++c) {
            const auto expected = (1 - h) * table[c] + (h - m) * table[3 * first + c]
                + (m - l) * table[3 * second + c] + l * table[21 + c];
            check_expected(result[3 * i + c],
                           std::is_integral_v<T> ? std::round(expected * max_value) : expected);
        }
    }

    if constexpr (std::is_floating_point_v<T>) {
        const T inf = std::numeric_limits<T>::infinity();
        const T outside[]{T(-3), T(4), inf, -inf, T(0), T(0)};
        T out[6];
        apply_lut_3d_into(outside, out, pixel_type<T>, 2, 3, 2, 2, 2, table.data());
        CHECK(out[0] == table[18] && out[3] == table[0]);
    }
}

template<class T>
void test_alpha() {
    // Includes the exhaustive u8 alpha pairs, as well as fully transparent pixels.
    constexpr auto pixels = parallel_size;
    const std::array<T, 3> d{T{0}, std::is_integral_v<T> ? T{101} : T(0.375),
                              std::is_integral_v<T> ? T{255} : T{1}};
    const std::array<T, 3> s{std::is_integral_v<T> ? T{201} : T(0.75), T{0},
                              std::is_integral_v<T> ? T{255} : T{1}};
    std::vector<T> a(4 * pixels), b(4 * pixels);
    for (std::size_t i = 0; i < pixels; ++i) {
        std::copy(d.begin(), d.end(), a.data() + 4 * i);
        std::copy(s.begin(), s.end(), b.data() + 4 * i);
        if constexpr (std::is_integral_v<T>) {
            a[4 * i + 3] = static_cast<T>(i / 256);
            b[4 * i + 3] = static_cast<T>(i);
        } else {
            a[4 * i + 3] = T(i % 17) / 16;
            b[4 * i + 3] = T(i % 9) / 8;
        }
    }
    const auto result = check_workers<T>(a.size(), [&](auto* out) {
        alpha_composite_into(a.data(), b.data(), out, pixel_type<T>, pixels);
    });
    for (std::size_t i = 0; i < pixels; ++i) {
        const double units = std::is_integral_v<T> ? 255.0 : 1.0;
        const double front = b[4 * i + 3] / units;
        const double back = a[4 * i + 3] / units * (1 - front);
        const double total = front + back;
        check_expected(result[4 * i + 3], std::is_integral_v<T> ? std::round(total * units) : total);
        for (int c = 0; c < 3; ++c) {
            if constexpr (std::is_integral_v<T>) {
                // Cross-multiply to compare with the exact half-up interval.
                const int fa = b[4 * i + 3] * 255;
                const int ba = a[4 * i + 3] * (255 - b[4 * i + 3]);
                const int denom = fa + ba;
                const int error = 2 * (s[c] * fa + d[c] * ba - result[4 * i + c] * denom);
                CHECK(denom ? (error >= -denom && error < denom) : result[4 * i + c] == 0);
                if (a[4 * i + 3] == 255) {
                    CHECK(result[4 * i + c] == (s[c] * fa + d[c] * ba + denom / 2) / denom);
                }
            } else {
                check_expected(result[4 * i + c], total ? (s[c] * front + d[c] * back) / total : 0);
            }
        }
    }
}

template<class T>
T sample(std::size_t value) {
    if constexpr (std::is_integral_v<T>) return static_cast<T>(value);
    return T(value % 259) / T(257);
}

template<class T>
double rounded_integer(double value) {
    return std::round((std::max)(0., (std::min)(value, double((std::numeric_limits<T>::max)()))));
}

template<class T>
void test_blend() {
    for (auto count : sizes) {
        std::vector<T> a(count), b(count);
        for (std::size_t i = 0; i < count; ++i) {
            a[i] = sample<T>(i * 197 + 5);
            b[i] = sample<T>(i * 31 + 751);
        }
        for (double alpha : {-0.75, 0.0, 0.13, 0.5, 1.0, 1.75}) {
            const auto result = check_workers<T>(count, [&](auto* out) {
                blend_into(a.data(), b.data(), out, pixel_type<T>, count, alpha);
            });
            for (std::size_t i = 0; i < count; ++i) {
                if constexpr (std::is_integral_v<T>) {
                    check_expected(result[i], rounded_integer<T>((1.0 - alpha) * a[i] + alpha * b[i]));
                } else {
                    check_expected(result[i], (1.0 - alpha) * double(a[i]) + alpha * double(b[i]));
                    if (count == 33) {
                        T scalar;
                        blend_into(&a[i], &b[i], &scalar, pixel_type<T>, 1, alpha);
                        CHECK(std::memcmp(&result[i], &scalar, sizeof(T)) == 0);
                    }
                }
            }
        }
    }
}

template<class T>
void test_float_regressions() {
    const auto nan = std::numeric_limits<T>::quiet_NaN();
    const std::array<T, 4> visible{T(3) / T(255), T(11) / T(255), -T{0}, T(11) / T(255)};
    const std::array<T, 4> clear{nan, nan, nan, T{0}};
    std::array<T, 4> out;
    alpha_composite_into(visible.data(), clear.data(), out.data(), pixel_type<T>, 1);
    CHECK(std::memcmp(visible.data(), out.data(), sizeof(T) * out.size()) == 0);
    alpha_composite_into(clear.data(), visible.data(), out.data(), pixel_type<T>, 1);
    CHECK(std::memcmp(visible.data(), out.data(), sizeof(T) * out.size()) == 0);
    alpha_composite_into(clear.data(), clear.data(), out.data(), pixel_type<T>, 1);
    CHECK(std::all_of(out.begin(), out.end(), [](T value) { return value == T{0}; }));
    auto opaque = visible;
    opaque[3] = T{1};
    alpha_composite_into(visible.data(), opaque.data(), out.data(), pixel_type<T>, 1);
    CHECK(std::memcmp(opaque.data(), out.data(), sizeof(T) * out.size()) == 0);

    std::array<T, 9> ones, blended;
    ones.fill(T{1});
    blend_into(ones.data(), ones.data(), blended.data(), pixel_type<T>, ones.size(), std::ldexp(1.0, 60));
    CHECK(blended == ones);

    constexpr std::size_t lanes = 32 / sizeof(T);
    std::array<T, lanes> a, b, result;
    const T max = (std::numeric_limits<T>::max)();
    a.fill(max);
    b.fill(-max);
    blend_into(a.data(), b.data(), result.data(), pixel_type<T>, lanes, 0.5);
    for (const T value : result) CHECK(value == T{0});

    a.fill(-max / T{2});
    b.fill(max);
    std::feclearexcept(FE_ALL_EXCEPT);
    blend_into(a.data(), b.data(), result.data(), pixel_type<T>, lanes, -0.125);
    T scalar;
    blend_into(a.data(), b.data(), &scalar, pixel_type<T>, 1, -0.125);
    CHECK(std::fetestexcept(FE_OVERFLOW | FE_INVALID) == 0);
    CHECK(std::abs(scalar / max + T{0.6875}) <= std::numeric_limits<T>::epsilon());
    for (const T value : result) CHECK(value == scalar);

    const T tiny = std::ldexp(T{1}, -30);
    a.fill(T{1});
    b.fill(tiny);
    blend_into(a.data(), b.data(), result.data(), pixel_type<T>, lanes, 1.0);
    CHECK(result == b);

    a.fill(std::numeric_limits<T>::infinity());
    b = a;
    for (const double alpha : {0.5, -0.75}) {
        std::feclearexcept(FE_ALL_EXCEPT);
        blend_into(a.data(), b.data(), result.data(), pixel_type<T>, lanes, alpha);
        CHECK(std::fetestexcept(FE_INVALID) == 0);
        CHECK(result == a);
    }

    const auto channel = [&](T a, T b, ChannelOp op) {
        T value;
        channel_op_into(&a, &b, &value, pixel_type<T>, 1, op, 0, nan);
        return value;
    };
    const auto x = static_cast<T>(std::ldexp(1.0, -60));
    CHECK(channel(x, T{0}, ChannelOp::screen) == x);
    const T half_ulp = std::ldexp(T{1}, -53);
    CHECK(channel(T{1}, half_ulp, ChannelOp::screen) == T{1});
    CHECK(channel(half_ulp, T{1}, ChannelOp::screen) == T{1});
    const T small = T(1e-16);
    CHECK(channel(small, small, ChannelOp::screen) == T{2} * small);
    CHECK(channel(x, T{0}, ChannelOp::soft_light) == x * x);
    CHECK(channel(T(0.5), x, ChannelOp::overlay) == x);
    CHECK(channel(x, T(0.5), ChannelOp::hard_light) == x);
    CHECK(!std::signbit(channel(-T{0}, T{0}, ChannelOp::absdiff)));
    for (const auto op : {ChannelOp::darker, ChannelOp::lighter}) {
        CHECK(std::isnan(channel(nan, T{1}, op)));
        CHECK(std::isnan(channel(T{1}, nan, op)));
    }
}

void test_overlap() {
    U8 bytes[16]{1, 2, 3, 4, 5};
    U8 other[16]{};
    U8 lut[256]{};
    lut[1] = 7;
    U16 shorts[8]{};
    std::vector<U16> lut16(65536);
    float table[32]{};
    const auto u8 = PixelType::uint8;
    const auto rejects = [](auto call) { CHECK(throws<std::invalid_argument>(call)); };

    rejects([&] { apply_lut_u8_into(bytes, bytes + 1, 4, 1, lut); });
    rejects([&] { apply_lut_u8_into(bytes, lut + 1, 4, 1, lut); });
    rejects([&] { apply_lut_u16_into(shorts + 1, shorts, 4, 1, lut16.data()); });
    rejects([&] { apply_lut_u16_into(shorts, lut16.data(), 4, 1, lut16.data()); });
    rejects([&] { apply_lut_3d_into(bytes, bytes, u8, 2, 4, 2, 2, 2, table); });
    rejects([&] { apply_lut_3d_into(bytes, bytes + 1, u8, 2, 3, 2, 2, 2, table); });
    rejects([&] { apply_lut_3d_into(bytes, table + 1, u8, 2, 3, 2, 2, 2, table); });
    rejects([&] { alpha_composite_into(bytes, other, bytes + 1, u8, 2); });
    rejects([&] { blend_into(other, bytes + 1, bytes, u8, 4, 0.5); });
    rejects([&] { composite_mask_into(bytes, other, lut, bytes + 1, u8, u8, 2, 3); });
    rejects([&] { composite_mask_into(bytes, other, lut, lut, u8, u8, 2, 3); });
    rejects([&] { channel_op_into(bytes, other, bytes + 1, u8, 4, ChannelOp::multiply); });

    apply_lut_u8_into(bytes, bytes, 4, 1, lut);
    CHECK(bytes[0] == 7 && bytes[1] == 0);
    lut16[0] = 9;
    apply_lut_u16_into(shorts, shorts, 1, 1, lut16.data());
    CHECK(shorts[0] == 9);
    alpha_composite_into(other, bytes + 4, bytes + 4, u8, 1);
    CHECK(bytes[4] == 0 && bytes[7] == 0);
    blend_into(bytes, other, other, u8, 4, 0.5);
    CHECK(other[0] == 4);
    lut[0] = 255;
    composite_mask_into(bytes, other, lut, other, u8, u8, 1, 3);
    CHECK(other[0] == 7);
    channel_op_into(bytes, other, bytes, u8, 4, ChannelOp::add_mod);
    CHECK(bytes[0] == 14);
    apply_lut_3d_into(bytes, bytes, u8, 2, 3, 2, 2, 2, table);
    CHECK(std::all_of(bytes, bytes + 6, [](U8 x) { return x == 0; }));
}

template<class T, class Mask>
void test_mask() {
    constexpr auto pixels = parallel_size;
    std::vector<Mask> mask(pixels);
    for (std::size_t i = 0; i < pixels; ++i) {
        if constexpr (std::is_integral_v<Mask>) mask[i] = static_cast<Mask>(i);
        else mask[i] = Mask(i % 257) / 256;
    }
    for (std::size_t channels : {1u, 2u, 3u, 4u}) {
        std::vector<T> a(pixels * channels), b(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = sample<T>(i * 17 + 5);
            b[i] = sample<T>(i * 75 + 1);
        }
        const auto result = check_workers<T>(a.size(), [&](auto* out) {
            composite_mask_into(a.data(), b.data(), mask.data(), out,
                                pixel_type<T>, pixel_type<Mask>, pixels, channels);
        });
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double w = double(mask[i / channels]) / (std::is_integral_v<Mask> ? 255 : 1);
            const double expected = a[i] * w + b[i] * (1 - w);
            check_expected(result[i], std::is_integral_v<T> ? rounded_integer<T>(expected) : expected);
        }
    }
}

constexpr ChannelOp ops[] = {
    ChannelOp::add_sat, ChannelOp::sub_sat, ChannelOp::add_mod, ChannelOp::sub_mod,
    ChannelOp::absdiff, ChannelOp::multiply, ChannelOp::screen, ChannelOp::overlay,
    ChannelOp::soft_light, ChannelOp::hard_light, ChannelOp::darker, ChannelOp::lighter,
    ChannelOp::bit_and, ChannelOp::bit_or, ChannelOp::bit_xor
};

template<class T>
double expected_op(T a, T b, ChannelOp op, double scale, double offset) {
    constexpr bool integer = std::is_integral_v<T>;
    const double high = integer ? double((std::numeric_limits<T>::max)()) : 1;
    const double sum = double(a) + b, difference = double(a) - b;
    switch (op) {
        case ChannelOp::add_sat:
        case ChannelOp::sub_sat: {
            const auto value = (op == ChannelOp::add_sat ? sum : difference) / scale + offset;
            const auto clipped = std::clamp(value, 0.0, high);
            return integer ? std::trunc(clipped) : clipped;
        }
        case ChannelOp::add_mod: return integer && sum > high ? sum - (high + 1) : sum;
        case ChannelOp::sub_mod: return integer && difference < 0 ? difference + high + 1 : difference;
        case ChannelOp::absdiff: return std::abs(difference);
        case ChannelOp::darker: return a < b ? a : b;
        case ChannelOp::lighter: return a > b ? a : b;
        case ChannelOp::bit_and:
            if constexpr (integer) return a & b;
            break;
        case ChannelOp::bit_or:
            if constexpr (integer) return a | b;
            break;
        case ChannelOp::bit_xor:
            if constexpr (integer) return a ^ b;
            break;
        default: {
            const double x = a / high, y = b / high;
            double value;
            switch (op) {
                case ChannelOp::multiply: value = x * y; break;
                case ChannelOp::screen: value = x + y - x * y; break;
                case ChannelOp::overlay:
                    value = x <= 0.5 ? 2 * x * y : 2 * (x + y - x * y) - 1;
                    break;
                case ChannelOp::hard_light:
                    value = y <= 0.5 ? 2 * x * y : 2 * (x + y - x * y) - 1;
                    break;
                case ChannelOp::soft_light:
                    value = (1 - y) * x * x + y * (1 - (1 - x) * (1 - x));
                    break;
                default: throw std::logic_error("unexpected blend mode");
            }
            return integer ? rounded_integer<T>(value * high) : value;
        }
    }
    throw std::logic_error("unexpected channel operation");
}

template<class T>
void test_channel_ops() {
    for (auto count : sizes) {
        std::vector<T> a(count), b(count);
        for (std::size_t i = 0; i < count; ++i) {
            a[i] = sample<T>(i * 521 + 9);
            b[i] = sample<T>((i / 256) * 277 + i * 37 + 131);
        }
        for (auto op : ops) {
            if (std::is_floating_point_v<T> && op >= ChannelOp::bit_and) {
                CHECK(throws<std::invalid_argument>([&] {
                    channel_op_into(a.data(), b.data(), a.data(), pixel_type<T>, count, op);
                }));
                continue;
            }
            const bool scaled = op == ChannelOp::add_sat || op == ChannelOp::sub_sat;
            for (double scale : {1.0, 2.5, -1.5}) {
                if (!scaled && scale != 1.0) continue;
                const auto offset = scale == 1.0 ? 0.0 : 0.375;
                const auto result = check_workers<T>(count, [&](auto* out) {
                    channel_op_into(a.data(), b.data(), out, pixel_type<T>, count, op, scale, offset);
                });
                for (std::size_t i = 0; i < count; ++i) {
                    check_expected(result[i], expected_op(a[i], b[i], op, scale, offset));
                }
            }
        }
    }
}

void test_validation() {
    U8 bytes[256]{};
    U16 shorts[1]{};
    float table[32]{};
    const auto invalid = static_cast<PixelType>(-1);
    const auto limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());
    const auto inf = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();

    apply_lut_u8_into(nullptr, nullptr, 0, 1, bytes);
    apply_lut_u16_into(nullptr, nullptr, 0, 1, shorts);
    apply_lut_3d_into(nullptr, nullptr, PixelType::uint8, 0, 3, 2, 2, 2, table);
    alpha_composite_into(nullptr, nullptr, nullptr, PixelType::uint8, 0);
    blend_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, 1);
    composite_mask_into(nullptr, nullptr, nullptr, nullptr, PixelType::uint8, PixelType::float64, 0, 1);
    channel_op_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, ChannelOp::bit_xor);

    CHECK(throws<std::invalid_argument>([&] { apply_lut_u8_into(nullptr, bytes, 1, 1, bytes); }));
    CHECK(throws<std::invalid_argument>([&] { apply_lut_u16_into(shorts, nullptr, 1, 1, shorts); }));
    CHECK(throws<std::invalid_argument>([&] { apply_lut_u8_into(nullptr, nullptr, 0, 0, bytes); }));
    CHECK(throws<std::invalid_argument>([] { apply_lut_u16_into(nullptr, nullptr, 0, 1, nullptr); }));
    CHECK(throws<std::overflow_error>([&] { apply_lut_u8_into(bytes, bytes, limit, 2, bytes); }));
    CHECK(throws<std::overflow_error>([&] { apply_lut_u16_into(shorts, shorts, limit, 1, shorts); }));
    CHECK(throws<std::overflow_error>([&] { apply_lut_u8_into(nullptr, nullptr, 0, limit, bytes, true); }));

    for (auto type : {invalid, PixelType::uint16}) {
        CHECK(throws<std::invalid_argument>([&] { apply_lut_3d_into(nullptr, nullptr, type, 0, 3, 2, 2, 2, table); }));
        CHECK(throws<std::invalid_argument>([&] { alpha_composite_into(nullptr, nullptr, nullptr, type, 0); }));
        CHECK(throws<std::invalid_argument>([&] { composite_mask_into(nullptr, nullptr, nullptr, nullptr, type, PixelType::uint8, 0, 3); }));
        CHECK(throws<std::invalid_argument>([&] { composite_mask_into(nullptr, nullptr, nullptr, nullptr, PixelType::uint8, type, 0, 3); }));
    }
    for (int axis = 0; axis < 3; ++axis) {
        std::size_t shape[]{2, 2, 2};
        shape[axis] = 1;
        CHECK(throws<std::invalid_argument>([&] {
            apply_lut_3d_into(nullptr, nullptr, PixelType::uint8, 0, 4, shape[0], shape[1], shape[2], table);
        }));
    }
    CHECK(throws<std::invalid_argument>([&] { apply_lut_3d_into(nullptr, nullptr, PixelType::uint8, 0, 2, 2, 2, 2, table); }));
    CHECK(throws<std::invalid_argument>([] { apply_lut_3d_into(nullptr, nullptr, PixelType::uint8, 0, 3, 2, 2, 2, nullptr); }));
    CHECK(throws<std::invalid_argument>([&] { apply_lut_3d_into(bytes, nullptr, PixelType::uint8, 1, 3, 2, 2, 2, table); }));
    CHECK(throws<std::overflow_error>([&] { apply_lut_3d_into(nullptr, nullptr, PixelType::uint8, 0, 3, limit / 24 + 1, 2, 2, table); }));
    CHECK(throws<std::overflow_error>([&] { apply_lut_3d_into(bytes, bytes, PixelType::uint8, limit / 4 + 1, 4, 2, 2, 2, table); }));
    CHECK(throws<std::invalid_argument>([&] { alpha_composite_into(bytes, nullptr, bytes, PixelType::uint8, 1); }));
    CHECK(throws<std::overflow_error>([&] { alpha_composite_into(table, table, table, PixelType::float32, limit / 16 + 1); }));

    for (double alpha : {inf, -inf, nan}) {
        CHECK(throws<std::invalid_argument>([&] { blend_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, alpha); }));
    }
    CHECK(throws<std::invalid_argument>([&] { blend_into(nullptr, nullptr, nullptr, invalid, 0, 0); }));
    CHECK(throws<std::invalid_argument>([&] { blend_into(bytes, bytes, nullptr, PixelType::uint8, 1, 0); }));
    CHECK(throws<std::overflow_error>([&] { blend_into(shorts, shorts, shorts, PixelType::uint16, limit / 2 + 1, 0); }));

    for (std::size_t channels : {0u, 5u}) {
        CHECK(throws<std::invalid_argument>([&] {
            composite_mask_into(nullptr, nullptr, nullptr, nullptr, PixelType::uint8, PixelType::uint8, 0, channels);
        }));
    }
    CHECK(throws<std::invalid_argument>([&] { composite_mask_into(bytes, bytes, nullptr, bytes, PixelType::uint8, PixelType::uint8, 1, 1); }));
    CHECK(throws<std::overflow_error>([&] { composite_mask_into(bytes, bytes, bytes, bytes, PixelType::uint8, PixelType::uint8, limit, 2); }));
    CHECK(throws<std::overflow_error>([&] { composite_mask_into(bytes, bytes, table, bytes, PixelType::uint8, PixelType::float32, limit, 1); }));

    for (double scale : {0.0, -0.0, inf, nan}) {
        CHECK(throws<std::invalid_argument>([&] {
            channel_op_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, ChannelOp::sub_sat, scale);
        }));
    }
    for (double offset : {inf, -inf, nan}) {
        CHECK(throws<std::invalid_argument>([&] {
            channel_op_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, ChannelOp::add_sat, 1, offset);
        }));
    }
    CHECK(throws<std::invalid_argument>([&] { channel_op_into(nullptr, nullptr, nullptr, invalid, 0, ChannelOp::add_sat); }));
    CHECK(throws<std::invalid_argument>([] { channel_op_into(nullptr, nullptr, nullptr, PixelType::uint8, 0, static_cast<ChannelOp>(99)); }));
    CHECK(throws<std::invalid_argument>([&] { channel_op_into(nullptr, bytes, bytes, PixelType::uint8, 1, ChannelOp::add_sat); }));
    CHECK(throws<std::overflow_error>([&] { channel_op_into(shorts, shorts, shorts, PixelType::uint16, limit, ChannelOp::add_sat); }));
}

template<class T>
void test_images() {
    test_lut_3d<T>();
    test_alpha<T>();
    test_mask<T, U8>();
    test_mask<T, float>();
    test_mask<T, double>();
}

}  // namespace

int main() {
    CHECK(get_num_threads() == 1);
    test_validation();
    test_overlap();
    test_float_regressions<float>();
    test_float_regressions<double>();
    test_lut_1d<U8>();
    test_lut_1d<U16>();
    test_images<U8>();
    test_images<float>();
    test_images<double>();
    test_blend<U8>();
    test_blend<U16>();
    test_blend<float>();
    test_blend<double>();
    test_channel_ops<U8>();
    test_channel_ops<U16>();
    test_channel_ops<float>();
    test_channel_ops<double>();
    std::cout << "PASS native pixel operations (AVX2 runtime: " << has_avx2() << ")\n";
}
