#include "wasm_capi_detail.hpp"
#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/alpha.hpp"
#include "slimcv/color.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/image.hpp"
#include "slimcv/label_color.hpp"
#include "slimcv/perceptual.hpp"
#include "slimcv/stain.hpp"
#include "slimcv/distance.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::color {

namespace {

const std::array<double, 256>& srgb_u8_decode_table() {
    static const auto table = [] {
        std::array<double, 256> t{};
        for (std::size_t i = 0; i < 256; ++i) {
            const double v = static_cast<double>(i) * (1.0 / 255.0);
            t[i] = (v > 0.04045) ? std::pow((v + 0.055) / 1.055, 2.4) : (v / 12.92);
        }
        return t;
    }();
    return table;
}

inline double decode_srgb_scalar(double v) {
    return (v > 0.04045) ? std::pow((v + 0.055) / 1.055, 2.4) : (v / 12.92);
}

#ifdef __wasm_simd128__
struct ColorF64x2 {
    using Scalar = double;

    static v128_t splat(double x) { return wasm_f64x2_splat(x); }
    static v128_t add(v128_t x, v128_t y) { return wasm_f64x2_add(x, y); }
    static v128_t sub(v128_t x, v128_t y) { return wasm_f64x2_sub(x, y); }
    static v128_t mul(v128_t x, v128_t y) { return wasm_f64x2_mul(x, y); }
    static v128_t div(v128_t x, v128_t y) { return wasm_f64x2_div(x, y); }
    static v128_t min(v128_t x, v128_t y) { return wasm_f64x2_min(x, y); }
    static v128_t max(v128_t x, v128_t y) { return wasm_f64x2_max(x, y); }
    static v128_t abs(v128_t x) { return wasm_f64x2_abs(x); }
    static v128_t sqrt(v128_t x) { return wasm_f64x2_sqrt(x); }
    static v128_t nearest(v128_t x) { return wasm_f64x2_nearest(x); }
    static v128_t eq(v128_t x, v128_t y) { return wasm_f64x2_eq(x, y); }
    static v128_t lt(v128_t x, v128_t y) { return wasm_f64x2_lt(x, y); }
    static bool all(v128_t x) { return wasm_i64x2_all_true(x); }

    static v128_t copy_sign(v128_t x, v128_t y) {
        return wasm_v128_bitselect(y, x, wasm_i64x2_splat(-9223372036854775807LL - 1));
    }

    static v128_t power_of_two(v128_t k) {
        const v128_t exponent = wasm_i32x4_shl(
            wasm_i32x4_add(wasm_i32x4_trunc_sat_f64x2_zero(k),
                           wasm_i32x4_splat(1023)),
            20);
        const v128_t zero = wasm_i32x4_splat(0);
        return wasm_i32x4_shuffle(zero, exponent, 0, 4, 1, 5);
    }
};

struct ColorF32x4 {
    using Scalar = float;

    static v128_t splat(float x) { return wasm_f32x4_splat(x); }
    static v128_t add(v128_t x, v128_t y) { return wasm_f32x4_add(x, y); }
    static v128_t sub(v128_t x, v128_t y) { return wasm_f32x4_sub(x, y); }
    static v128_t mul(v128_t x, v128_t y) { return wasm_f32x4_mul(x, y); }
    static v128_t div(v128_t x, v128_t y) { return wasm_f32x4_div(x, y); }
    static v128_t min(v128_t x, v128_t y) { return wasm_f32x4_min(x, y); }
    static v128_t max(v128_t x, v128_t y) { return wasm_f32x4_max(x, y); }
    static v128_t abs(v128_t x) { return wasm_f32x4_abs(x); }
    static v128_t sqrt(v128_t x) { return wasm_f32x4_sqrt(x); }
    static v128_t nearest(v128_t x) { return wasm_f32x4_nearest(x); }
    static v128_t eq(v128_t x, v128_t y) { return wasm_f32x4_eq(x, y); }
    static v128_t lt(v128_t x, v128_t y) { return wasm_f32x4_lt(x, y); }
    static bool all(v128_t x) { return wasm_i32x4_all_true(x); }

    static v128_t copy_sign(v128_t x, v128_t y) {
        return wasm_v128_bitselect(y, x, wasm_i32x4_splat(-2147483647 - 1));
    }

    static v128_t power_of_two(v128_t k) {
        return wasm_i32x4_shl(
            wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(k), wasm_i32x4_splat(127)),
            23);
    }
};

inline v128_t color_u32x4_divide_by_three(v128_t x) {
    const v128_t multiplier = wasm_i32x4_splat(0x55555556);
    const v128_t lo = wasm_u64x2_extmul_low_u32x4(x, multiplier);
    const v128_t hi = wasm_u64x2_extmul_high_u32x4(x, multiplier);
    return wasm_i32x4_shuffle(lo, hi, 1, 3, 5, 7);
}

template <class V, int iterations>
inline v128_t color_refine_cbrt(v128_t x, v128_t y) {
    const v128_t one = V::splat(1.0);
    const v128_t third = V::splat(1.0 / 3.0);
    const v128_t two_ninths = V::splat(2.0 / 9.0);
    for (int i = 0; i < iterations; ++i) {
        const v128_t xy3 = V::mul(V::mul(V::mul(x, y), y), y);
        const v128_t e = V::sub(one, xy3);
        y = V::mul(y, V::add(one, V::mul(e, V::add(third, V::mul(two_ninths, e)))));
    }
    return V::mul(V::mul(x, y), y);
}

inline v128_t cbrt_f64x2(v128_t x) {
    using V = ColorF64x2;
    if (!V::all(wasm_v128_and(V::lt(V::splat(0x1p-126), x),
                              V::lt(x, V::splat(0x1p127))))) {
        return wasm_f64x2_make(std::cbrt(wasm_f64x2_extract_lane(x, 0)),
                               std::cbrt(wasm_f64x2_extract_lane(x, 1)));
    }

    const v128_t bits = wasm_f32x4_demote_f64x2_zero(x);
    const v128_t product = wasm_u64x2_extmul_low_u32x4(
        bits, wasm_i32x4_splat(0x55555556));
    const v128_t quotient = wasm_i32x4_shuffle(product, product, 1, 3, 1, 3);
    const v128_t seed = wasm_i32x4_sub(wasm_i32x4_splat(0x54a21d2a), quotient);
    return color_refine_cbrt<V, 3>(x, wasm_f64x2_promote_low_f32x4(seed));
}

inline v128_t cbrt_f32x4(v128_t x) {
    using V = ColorF32x4;
    if (!V::all(wasm_v128_and(V::lt(V::splat(0x1p-126f), x),
                              V::lt(x, V::splat(0x1p127f))))) {
        return wasm_f32x4_make(std::cbrt(wasm_f32x4_extract_lane(x, 0)),
                               std::cbrt(wasm_f32x4_extract_lane(x, 1)),
                               std::cbrt(wasm_f32x4_extract_lane(x, 2)),
                               std::cbrt(wasm_f32x4_extract_lane(x, 3)));
    }

    const v128_t seed = wasm_i32x4_sub(wasm_i32x4_splat(0x54a21d2a),
                                      color_u32x4_divide_by_three(x));
    return color_refine_cbrt<V, 2>(x, seed);
}

constexpr double color_pow_12_over_5(double x) {
    double root = 1.0;
    for (int i = 0; i < 18; ++i) {
        const double root_squared = root * root;
        root = (4.0 * root + x / (root_squared * root_squared)) / 5.0;
    }
    return (x * x) * (root * root);
}

constexpr double color_srgb_center = 0.85355339059327376220;
constexpr double color_srgb_radius = 1.0 - color_srgb_center;

// Expand (center + radius*u)^4.8 in Chebyshev polynomials on [-1, 1].
// Truncating the Chebyshev series gives a near-minimax approximation.
constexpr std::array<double, 25> color_srgb_chebyshev() {
    std::array<double, 25> coefficients{};
    std::array<double, 25> power{};
    power[0] = 1.0;
    double factor = color_pow_12_over_5(color_srgb_center * color_srgb_center);
    for (int n = 0; n < 25; ++n) {
        for (int k = 0; k <= n; ++k) {
            coefficients[k] += factor * power[k];
        }
        if (n < 24) {
            std::array<double, 25> next{};
            next[1] = power[0];
            for (int k = 1; k <= n; ++k) {
                next[k - 1] += 0.5 * power[k];
                next[k + 1] += 0.5 * power[k];
            }
            power = next;
            factor *= (4.8 - n) / (n + 1) * (color_srgb_radius / color_srgb_center);
        }
    }
    return coefficients;
}

template <class V, int degree>
inline v128_t color_decode_srgb(v128_t v) {
    constexpr auto coefficients = color_srgb_chebyshev();
    const v128_t nonlinear = V::lt(V::splat(0.04045), v);
    const v128_t linear = V::mul(v, V::splat(1.0 / 12.92));
    const v128_t safe_v = wasm_v128_bitselect(v, V::splat(1.0), nonlinear);
    const v128_t t = V::mul(V::add(safe_v, V::splat(0.055)), V::splat(1.0 / 1.055));

    const v128_t below_half = V::lt(t, V::splat(0.5));
    const v128_t below_quarter = V::lt(t, V::splat(0.25));
    const v128_t below_eighth = V::lt(t, V::splat(0.125));
    v128_t scale = wasm_v128_bitselect(V::splat(2.0), V::splat(1.0), below_half);
    scale = wasm_v128_bitselect(V::splat(4.0), scale, below_quarter);
    scale = wasm_v128_bitselect(V::splat(8.0), scale, below_eighth);
    v128_t weight = wasm_v128_bitselect(
        V::splat(color_pow_12_over_5(0.5)), V::splat(1.0), below_half);
    weight = wasm_v128_bitselect(V::splat(color_pow_12_over_5(0.25)),
                                 weight, below_quarter);
    weight = wasm_v128_bitselect(V::splat(color_pow_12_over_5(0.125)),
                                 weight, below_eighth);

    const v128_t u = V::mul(V::sub(V::sqrt(V::mul(t, scale)),
                                  V::splat(color_srgb_center)),
                            V::splat(1.0 / color_srgb_radius));
    const v128_t twice_u = V::add(u, u);
    v128_t b1 = V::splat(coefficients[degree]);
    v128_t b2 = V::splat(0.0);
    for (int k = degree - 1; k >= 1; --k) {
        const v128_t b0 = V::add(V::sub(V::mul(twice_u, b1), b2),
                                 V::splat(coefficients[k]));
        b2 = b1;
        b1 = b0;
    }
    const v128_t p = V::add(V::sub(V::mul(u, b1), b2), V::splat(coefficients[0]));
    return wasm_v128_bitselect(V::mul(p, weight), linear, nonlinear);
}

inline v128_t decode_srgb_f64x2(v128_t v) {
    return color_decode_srgb<ColorF64x2, 12>(v);
}

inline v128_t decode_srgb_f32x4(v128_t v) {
    return color_decode_srgb<ColorF32x4, 6>(v);
}

template <class V>
inline v128_t color_exp_polynomial(v128_t z) {
    const v128_t z2 = V::mul(z, z);
    const v128_t z4 = V::mul(z2, z2);
    const v128_t p01 = V::add(V::splat(1.0), z);
    const v128_t p23 = V::add(V::splat(0.5), V::mul(z, V::splat(1.0 / 6.0)));
    const v128_t p45 = V::add(V::splat(1.0 / 24.0), V::mul(z, V::splat(1.0 / 120.0)));
    const v128_t p67 = V::add(V::splat(1.0 / 720.0), V::mul(z, V::splat(1.0 / 5040.0)));
    const v128_t p03 = V::add(p01, V::mul(z2, p23));
    const v128_t p47 = V::add(p45, V::mul(z2, p67));
    const v128_t p07 = V::add(p03, V::mul(z4, p47));
    if constexpr (sizeof(typename V::Scalar) == sizeof(double)) {
        const v128_t p89 = V::add(V::splat(1.0 / 40320.0),
                                  V::mul(z, V::splat(1.0 / 362880.0)));
        const v128_t p1011 = V::add(V::splat(1.0 / 3628800.0),
                                    V::mul(z, V::splat(1.0 / 39916800.0)));
        const v128_t p811 = V::add(p89, V::mul(z2, p1011));
        const v128_t p812 = V::add(p811, V::mul(z4, V::splat(1.0 / 479001600.0)));
        return V::add(p07, V::mul(V::mul(z4, z4), p812));
    }
    return p07;
}

inline v128_t exp_f64x2(v128_t x) {
    using V = ColorF64x2;
    // Assumes x in [-700, 700]
    const v128_t k = V::nearest(V::mul(x, V::splat(1.44269504088896340736)));
    const v128_t z = V::sub(V::sub(x, V::mul(k, V::splat(0.69314718055966295651))),
                            V::mul(k, V::splat(2.82352905630315771226e-13)));
    return V::mul(color_exp_polynomial<V>(z), V::power_of_two(k));
}

inline v128_t exp_f32x4(v128_t x) {
    using V = ColorF32x4;
    const v128_t bounded = V::min(V::max(x, V::splat(-104.0f)), V::splat(89.0f));
    const v128_t k = V::nearest(V::mul(bounded, V::splat(1.44269504088896340736f)));
    const v128_t z = V::sub(V::sub(bounded, V::mul(k, V::splat(0.693145751953125f))),
                            V::mul(k, V::splat(1.428606765330187e-6f)));
    const v128_t k1 = V::min(V::max(k, V::splat(-126.0f)), V::splat(127.0f));
    const v128_t scaled = V::mul(color_exp_polynomial<V>(z),
                                 V::power_of_two(V::sub(k, k1)));
    return V::mul(scaled, V::power_of_two(k1));
}

template <class V, std::size_t N>
inline v128_t color_horner(v128_t x, const double (&coefficients)[N]) {
    v128_t result = V::splat(coefficients[N - 1]);
    for (std::size_t k = N - 1; k != 0; --k) {
        result = V::add(V::splat(coefficients[k - 1]), V::mul(x, result));
    }
    return result;
}

template <class V>
inline v128_t color_atan2(v128_t y, v128_t x) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double coefficients64[] = {
        3.33333333333329318027e-01, -1.99999999998764832476e-01,
        1.42857142725034663711e-01, -1.11111104054623557880e-01,
        9.09088713343650656196e-02, -7.69187620504482999495e-02,
        6.66107313738753120669e-02, -5.83357013379057348645e-02,
        4.97687799461593236017e-02, -3.65315727442169155270e-02,
        1.62858201153657823623e-02
    };
    constexpr double coefficients32[] = {
        3.3333328366e-01, -1.9999158382e-01, 1.4253635705e-01,
        -1.0648017377e-01, 6.1687607318e-02
    };
    const v128_t zero = V::splat(0.0);
    const v128_t one = V::splat(1.0);
    const v128_t ax = V::abs(x);
    const v128_t ay = V::abs(y);
    const v128_t hi = V::max(ax, ay);
    const v128_t lo = V::min(ax, ay);
    const v128_t both_zero = V::eq(hi, zero);
    const v128_t equal = V::eq(ax, ay);
    const v128_t denominator = wasm_v128_bitselect(one, hi, equal);
    const v128_t numerator = wasm_v128_bitselect(one, lo, equal);
    const v128_t r = wasm_v128_bitselect(zero, V::div(numerator, denominator),
                                        both_zero);
    const v128_t rotate = V::lt(V::splat(0.41421356237309504880), r);
    const v128_t u = wasm_v128_bitselect(V::div(V::sub(r, one), V::add(r, one)),
                                        r, rotate);
    const v128_t z = V::mul(u, u);
    v128_t p;
    if constexpr (sizeof(typename V::Scalar) == sizeof(double)) {
        p = color_horner<V>(z, coefficients64);
    } else {
        p = color_horner<V>(z, coefficients32);
    }
    const v128_t atan_u = V::sub(u, V::mul(V::mul(u, z), p));
    v128_t angle = wasm_v128_bitselect(V::add(V::splat(pi / 4.0), atan_u),
                                       atan_u, rotate);
    angle = wasm_v128_bitselect(V::sub(V::splat(pi / 2.0), angle),
                                angle, V::lt(ax, ay));
    angle = wasm_v128_bitselect(V::sub(V::splat(pi), angle), angle, V::lt(x, zero));
    return wasm_v128_bitselect(zero, V::copy_sign(angle, y), both_zero);
}

inline v128_t atan2_f64x2(v128_t y, v128_t x) {
    return color_atan2<ColorF64x2>(y, x);
}

inline v128_t atan2_f32x4(v128_t y, v128_t x) {
    return color_atan2<ColorF32x4>(y, x);
}

template <class V>
inline v128_t color_positive_angle(v128_t angle) {
    const v128_t zero = V::splat(0.0);
    const v128_t turn = V::splat(6.28318530717958647693);
    const v128_t wrapped = wasm_v128_bitselect(V::add(angle, turn), angle,
                                               V::lt(angle, zero));
    return wasm_v128_bitselect(zero, wrapped, V::eq(wrapped, turn));
}

inline v128_t angle_pos_f64x2(v128_t a, v128_t b) {
    return color_positive_angle<ColorF64x2>(atan2_f64x2(b, a));
}

inline v128_t angle_pos_f32x4(v128_t a, v128_t b) {
    return color_positive_angle<ColorF32x4>(atan2_f32x4(b, a));
}

template <class V>
inline void color_sincos(v128_t x, v128_t& out_s, v128_t& out_c) {
    constexpr double sin64[] = {
        -1.66666666666666324348e-01, 8.33333333332248946124e-03,
        -1.98412698298579493134e-04, 2.75573137070700676789e-06,
        -2.50507602534068634195e-08, 1.58969099521155010221e-10
    };
    constexpr double cos64[] = {
        4.16666666666666019037e-02, -1.38888888888741095749e-03,
        2.48015872894767294178e-05, -2.75573143513906633035e-07,
        2.08757232129817482790e-09, -1.13596475577881948265e-11
    };
    constexpr double sin32[] = {
        -1.6666654611e-01, 8.3321608736e-03, -1.9515295891e-04
    };
    constexpr double cos32[] = {
        4.166664568298827e-02, -1.388731625493765e-03, 2.443315711809948e-05
    };
    const v128_t k = V::nearest(V::mul(x, V::splat(0.63661977236758134308)));
    constexpr bool wide = sizeof(typename V::Scalar) == sizeof(double);
    constexpr double pio2_hi = wide ? 1.57079632673412561417 : 1.57079625129699707031;
    constexpr double pio2_lo = wide ? 6.07710050650619224932e-11 : 7.549789415861596e-08;
    const v128_t r = V::sub(V::sub(x, V::mul(k, V::splat(pio2_hi))),
                            V::mul(k, V::splat(pio2_lo)));
    const v128_t z = V::mul(r, r);
    v128_t sp;
    v128_t cp;
    if constexpr (wide) {
        sp = color_horner<V>(z, sin64);
        cp = color_horner<V>(z, cos64);
    } else {
        sp = color_horner<V>(z, sin32);
        cp = color_horner<V>(z, cos32);
    }
    const v128_t s = V::add(r, V::mul(V::mul(r, z), sp));
    const v128_t c = V::add(V::sub(V::splat(1.0), V::mul(V::splat(0.5), z)),
                            V::mul(V::mul(z, z), cp));

    const v128_t zero = V::splat(0.0);
    const v128_t q = V::sub(k, V::mul(V::splat(4.0), V::nearest(V::mul(k, V::splat(0.25)))));
    const v128_t q1 = V::eq(q, V::splat(1.0));
    const v128_t q2 = V::eq(V::abs(q), V::splat(2.0));
    const v128_t q3 = V::eq(q, V::splat(-1.0));
    const v128_t odd = wasm_v128_or(q1, q3);
    const v128_t ss = wasm_v128_bitselect(c, s, odd);
    const v128_t cc = wasm_v128_bitselect(s, c, odd);
    out_s = wasm_v128_bitselect(V::sub(zero, ss), ss, wasm_v128_or(q2, q3));
    out_c = wasm_v128_bitselect(V::sub(zero, cc), cc, wasm_v128_or(q1, q2));
}

inline void sincos_f64x2(v128_t x, v128_t& out_s, v128_t& out_c) {
    color_sincos<ColorF64x2>(x, out_s, out_c);
}

inline v128_t sin_f64x2(v128_t x) {
    v128_t s;
    v128_t c;
    sincos_f64x2(x, s, c);
    return s;
}

inline void sincos_f32x4(v128_t x, v128_t& out_s, v128_t& out_c) {
    color_sincos<ColorF32x4>(x, out_s, out_c);
}

inline v128_t sin_f32x4(v128_t x) {
    v128_t s;
    v128_t c;
    sincos_f32x4(x, s, c);
    return s;
}
#endif

void rgb2gray_u8_fast(const std::uint8_t* src, double* dst, std::size_t pixels) {
    constexpr double wr = 0.2125 * (1.0 / 255.0);
    constexpr double wg = 0.7154 * (1.0 / 255.0);
    constexpr double wb = 0.0721 * (1.0 / 255.0);
    const int threads = (pixels >= 65536) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t quads = pixels / 4;
    const std::size_t simd_end = quads * 4;
    slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
        const v128_t v_wr = wasm_f64x2_splat(wr);
        const v128_t v_wg = wasm_f64x2_splat(wg);
        const v128_t v_wb = wasm_f64x2_splat(wb);
        const v128_t zero = wasm_i8x16_splat(0);
        std::size_t i = q_beg * 4;
        const std::size_t end = q_end * 4;
        // Guard 16-byte load so we never read past src + 3 * pixels
        const std::size_t safe_end = (end + 2 <= pixels) ? end : (end >= 4 ? end - 4 : 0);
        for (; i < safe_end; i += 4) {
            const v128_t bytes = wasm_v128_load(src + 3 * i);
            const v128_t r_u32 = wasm_i8x16_shuffle(bytes, zero, 0,16,16,16, 3,16,16,16, 6,16,16,16, 9,16,16,16);
            const v128_t g_u32 = wasm_i8x16_shuffle(bytes, zero, 1,16,16,16, 4,16,16,16, 7,16,16,16, 10,16,16,16);
            const v128_t b_u32 = wasm_i8x16_shuffle(bytes, zero, 2,16,16,16, 5,16,16,16, 8,16,16,16, 11,16,16,16);

            const v128_t r01 = wasm_f64x2_convert_low_i32x4(r_u32);
            const v128_t g01 = wasm_f64x2_convert_low_i32x4(g_u32);
            const v128_t b01 = wasm_f64x2_convert_low_i32x4(b_u32);
            const v128_t out01 = wasm_f64x2_add(
                wasm_f64x2_add(wasm_f64x2_mul(r01, v_wr), wasm_f64x2_mul(g01, v_wg)),
                wasm_f64x2_mul(b01, v_wb));
            wasm_v128_store(dst + i, out01);

            const v128_t r23 = wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(r_u32, r_u32, 2, 3, 0, 1));
            const v128_t g23 = wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(g_u32, g_u32, 2, 3, 0, 1));
            const v128_t b23 = wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(b_u32, b_u32, 2, 3, 0, 1));
            const v128_t out23 = wasm_f64x2_add(
                wasm_f64x2_add(wasm_f64x2_mul(r23, v_wr), wasm_f64x2_mul(g23, v_wg)),
                wasm_f64x2_mul(b23, v_wb));
            wasm_v128_store(dst + i + 2, out23);
        }
        for (; i < end; ++i) {
            dst[i] = static_cast<double>(src[3 * i]) * wr +
                     static_cast<double>(src[3 * i + 1]) * wg +
                     static_cast<double>(src[3 * i + 2]) * wb;
        }
    });
    for (std::size_t i = simd_end; i < pixels; ++i) {
        dst[i] = static_cast<double>(src[3 * i]) * wr +
                 static_cast<double>(src[3 * i + 1]) * wg +
                 static_cast<double>(src[3 * i + 2]) * wb;
    }
#else
    slimcv::detail::partition(pixels, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            dst[i] = static_cast<double>(src[3 * i]) * wr +
                     static_cast<double>(src[3 * i + 1]) * wg +
                     static_cast<double>(src[3 * i + 2]) * wb;
        }
    });
#endif
}

void rgb2gray_f64_fast(const double* src, double* dst, std::size_t pixels) {
    constexpr double wr = 0.2125, wg = 0.7154, wb = 0.0721;
    const int threads = (pixels >= 65536) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t pairs = pixels / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        const v128_t v_wr = wasm_f64x2_splat(wr);
        const v128_t v_wg = wasm_f64x2_splat(wg);
        const v128_t v_wb = wasm_f64x2_splat(wb);
        for (std::size_t p = p_beg; p < p_end; ++p) {
            const std::size_t i = p * 2;
            const double* s = src + 3 * i;
            const v128_t v0 = wasm_v128_load(s);
            const v128_t v1 = wasm_v128_load(s + 2);
            const v128_t v2 = wasm_v128_load(s + 4);
            const v128_t r = wasm_i64x2_shuffle(v0, v1, 0, 3);
            const v128_t g = wasm_i64x2_shuffle(v0, v2, 1, 2);
            const v128_t b = wasm_i64x2_shuffle(v1, v2, 0, 3);
            const v128_t out = wasm_f64x2_add(
                wasm_f64x2_add(wasm_f64x2_mul(r, v_wr), wasm_f64x2_mul(g, v_wg)),
                wasm_f64x2_mul(b, v_wb));
            wasm_v128_store(dst + i, out);
        }
    });
    if (pixels & 1) {
        const std::size_t i = pixels - 1;
        dst[i] = src[3 * i] * wr + src[3 * i + 1] * wg + src[3 * i + 2] * wb;
    }
#else
    slimcv::detail::partition(pixels, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            dst[i] = src[3 * i] * wr + src[3 * i + 1] * wg + src[3 * i + 2] * wb;
        }
    });
#endif
}

void rgb2gray_f32_fast(const float* src, float* dst, std::size_t pixels) {
    constexpr float wr = 0.2125f, wg = 0.7154f, wb = 0.0721f;
    const int threads = (pixels >= 65536) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t quads = pixels / 4;
    slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
        const v128_t v_wr = wasm_f32x4_splat(wr);
        const v128_t v_wg = wasm_f32x4_splat(wg);
        const v128_t v_wb = wasm_f32x4_splat(wb);
        for (std::size_t q = q_beg; q < q_end; ++q) {
            const std::size_t i = q * 4;
            const float* s = src + 3 * i;
            // v0=[R0,G0,B0,R1], v1=[G1,B1,R2,G2], v2=[B2,R3,G3,B3]
            const v128_t v0 = wasm_v128_load(s);
            const v128_t v1 = wasm_v128_load(s + 4);
            const v128_t v2 = wasm_v128_load(s + 8);
            const v128_t r012 = wasm_i32x4_shuffle(v0, v1, 0, 3, 6, 0);
            const v128_t r = wasm_i32x4_shuffle(r012, v2, 0, 1, 2, 5);
            const v128_t g012 = wasm_i32x4_shuffle(v0, v1, 1, 4, 7, 0);
            const v128_t g = wasm_i32x4_shuffle(g012, v2, 0, 1, 2, 6);
            const v128_t b01 = wasm_i32x4_shuffle(v0, v1, 2, 5, 0, 0);
            const v128_t b = wasm_i32x4_shuffle(b01, v2, 0, 1, 4, 7);
            const v128_t out = wasm_f32x4_add(
                wasm_f32x4_add(wasm_f32x4_mul(r, v_wr), wasm_f32x4_mul(g, v_wg)),
                wasm_f32x4_mul(b, v_wb));
            wasm_v128_store(dst + i, out);
        }
    });
    for (std::size_t i = quads * 4; i < pixels; ++i) {
        dst[i] = src[3 * i] * wr + src[3 * i + 1] * wg + src[3 * i + 2] * wb;
    }
#else
    slimcv::detail::partition(pixels, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            dst[i] = src[3 * i] * wr + src[3 * i + 1] * wg + src[3 * i + 2] * wb;
        }
    });
#endif
}

void rgb2lab_f64_fast(const double* src, double* dst, std::size_t count, const std::array<double, 3>& white) {
    const int threads = (count >= 4096) ? slimcv::get_num_threads() : 1;
    const double inv_w0 = 1.0 / white[0];
    const double inv_w1 = 1.0 / white[1];
    const double inv_w2 = 1.0 / white[2];
    const auto scalar_pixel = [&](std::size_t i) {
        const double r = decode_srgb_scalar(src[3 * i]);
        const double g = decode_srgb_scalar(src[3 * i + 1]);
        const double b = decode_srgb_scalar(src[3 * i + 2]);
        const double x = (r * 0.412453 + g * 0.35758 + b * 0.180423) / white[0];
        const double y = (r * 0.212671 + g * 0.71516 + b * 0.072169) / white[1];
        const double z = (r * 0.019334 + g * 0.119193 + b * 0.950227) / white[2];
        const double fx = (x > 0.008856) ? std::cbrt(x) : (7.787 * x + 16.0 / 116.0);
        const double fy = (y > 0.008856) ? std::cbrt(y) : (7.787 * y + 16.0 / 116.0);
        const double fz = (z > 0.008856) ? std::cbrt(z) : (7.787 * z + 16.0 / 116.0);
        dst[3 * i] = 116.0 * fy - 16.0;
        dst[3 * i + 1] = 500.0 * (fx - fy);
        dst[3 * i + 2] = 200.0 * (fy - fz);
    };

#ifdef __wasm_simd128__
    const std::size_t pairs = count / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        const v128_t lim = wasm_f64x2_splat(1e100);
        const v128_t m00 = wasm_f64x2_splat(0.412453), m01 = wasm_f64x2_splat(0.35758), m02 = wasm_f64x2_splat(0.180423);
        const v128_t m10 = wasm_f64x2_splat(0.212671), m11 = wasm_f64x2_splat(0.71516), m12 = wasm_f64x2_splat(0.072169);
        const v128_t m20 = wasm_f64x2_splat(0.019334), m21 = wasm_f64x2_splat(0.119193), m22 = wasm_f64x2_splat(0.950227);
        const v128_t iw0 = wasm_f64x2_splat(inv_w0), iw1 = wasm_f64x2_splat(inv_w1), iw2 = wasm_f64x2_splat(inv_w2);
        const v128_t lab_thresh = wasm_f64x2_splat(0.008856);
        const v128_t lab_min = wasm_f64x2_splat(0.008);
        const v128_t c7787 = wasm_f64x2_splat(7.787);
        const v128_t c16_116 = wasm_f64x2_splat(16.0 / 116.0);
        const v128_t c116 = wasm_f64x2_splat(116.0), c16 = wasm_f64x2_splat(16.0);
        const v128_t c500 = wasm_f64x2_splat(500.0), c200 = wasm_f64x2_splat(200.0);

        for (std::size_t p = p_beg; p < p_end; ++p) {
            const std::size_t i = p * 2;
            const double* s = src + 3 * i;
            const v128_t v0 = wasm_v128_load(s);
            const v128_t v1 = wasm_v128_load(s + 2);
            const v128_t v2 = wasm_v128_load(s + 4);
            const v128_t vr = wasm_i64x2_shuffle(v0, v1, 0, 3);
            const v128_t vg = wasm_i64x2_shuffle(v0, v2, 1, 2);
            const v128_t vb = wasm_i64x2_shuffle(v1, v2, 0, 3);

            const v128_t low = wasm_f64x2_sub(wasm_f64x2_splat(0.0), lim);
            const v128_t high = wasm_f64x2_splat(1.0);
            const v128_t ok_r = wasm_v128_and(wasm_f64x2_lt(low, vr), wasm_f64x2_le(vr, high));
            const v128_t ok_g = wasm_v128_and(wasm_f64x2_lt(low, vg), wasm_f64x2_le(vg, high));
            const v128_t ok_b = wasm_v128_and(wasm_f64x2_lt(low, vb), wasm_f64x2_le(vb, high));
            if (!wasm_i64x2_all_true(wasm_v128_and(ok_r, wasm_v128_and(ok_g, ok_b)))) {
                scalar_pixel(i);
                scalar_pixel(i + 1);
                continue;
            }

            const v128_t r = decode_srgb_f64x2(vr);
            const v128_t g = decode_srgb_f64x2(vg);
            const v128_t b = decode_srgb_f64x2(vb);

            const v128_t sx = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m00), wasm_f64x2_mul(g, m01)), wasm_f64x2_mul(b, m02)),
                iw0);
            const v128_t sy = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m10), wasm_f64x2_mul(g, m11)), wasm_f64x2_mul(b, m12)),
                iw1);
            const v128_t sz = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m20), wasm_f64x2_mul(g, m21)), wasm_f64x2_mul(b, m22)),
                iw2);

            auto f_lab = [&](v128_t sv) -> v128_t {
                v128_t mask = wasm_f64x2_gt(sv, lab_thresh);
                v128_t lin = wasm_f64x2_add(wasm_f64x2_mul(c7787, sv), c16_116);
                v128_t cb = cbrt_f64x2(wasm_f64x2_max(sv, lab_min));
                return wasm_v128_bitselect(cb, lin, mask);
            };

            const v128_t fx = f_lab(sx);
            const v128_t fy = f_lab(sy);
            const v128_t fz = f_lab(sz);

            const v128_t L = wasm_f64x2_sub(wasm_f64x2_mul(c116, fy), c16);
            const v128_t A = wasm_f64x2_mul(c500, wasm_f64x2_sub(fx, fy));
            const v128_t B = wasm_f64x2_mul(c200, wasm_f64x2_sub(fy, fz));

            double* d = dst + 3 * i;
            wasm_v128_store(d, wasm_i64x2_shuffle(L, A, 0, 2));
            wasm_v128_store(d + 2, wasm_i64x2_shuffle(B, L, 0, 3));
            wasm_v128_store(d + 4, wasm_i64x2_shuffle(A, B, 1, 3));
        }
    });
    if (count & 1) {
        scalar_pixel(count - 1);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            scalar_pixel(i);
        }
    });
#endif
}

void rgb2lab_u8_fast(const std::uint8_t* src, double* dst, std::size_t count, const std::array<double, 3>& white) {
    const auto& lut = srgb_u8_decode_table();
    const int threads = (count >= 4096) ? slimcv::get_num_threads() : 1;
    const double inv_w0 = 1.0 / white[0];
    const double inv_w1 = 1.0 / white[1];
    const double inv_w2 = 1.0 / white[2];
    const auto scalar_pixel = [&](std::size_t i) {
        const double r = lut[src[3 * i]];
        const double g = lut[src[3 * i + 1]];
        const double b = lut[src[3 * i + 2]];
        const double x = (r * 0.412453 + g * 0.35758 + b * 0.180423) / white[0];
        const double y = (r * 0.212671 + g * 0.71516 + b * 0.072169) / white[1];
        const double z = (r * 0.019334 + g * 0.119193 + b * 0.950227) / white[2];
        const double fx = (x > 0.008856) ? std::cbrt(x) : (7.787 * x + 16.0 / 116.0);
        const double fy = (y > 0.008856) ? std::cbrt(y) : (7.787 * y + 16.0 / 116.0);
        const double fz = (z > 0.008856) ? std::cbrt(z) : (7.787 * z + 16.0 / 116.0);
        dst[3 * i] = 116.0 * fy - 16.0;
        dst[3 * i + 1] = 500.0 * (fx - fy);
        dst[3 * i + 2] = 200.0 * (fy - fz);
    };

#ifdef __wasm_simd128__
    const std::size_t pairs = count / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        const v128_t m00 = wasm_f64x2_splat(0.412453), m01 = wasm_f64x2_splat(0.35758), m02 = wasm_f64x2_splat(0.180423);
        const v128_t m10 = wasm_f64x2_splat(0.212671), m11 = wasm_f64x2_splat(0.71516), m12 = wasm_f64x2_splat(0.072169);
        const v128_t m20 = wasm_f64x2_splat(0.019334), m21 = wasm_f64x2_splat(0.119193), m22 = wasm_f64x2_splat(0.950227);
        const v128_t iw0 = wasm_f64x2_splat(inv_w0), iw1 = wasm_f64x2_splat(inv_w1), iw2 = wasm_f64x2_splat(inv_w2);
        const v128_t lab_thresh = wasm_f64x2_splat(0.008856);
        const v128_t lab_min = wasm_f64x2_splat(0.008);
        const v128_t c7787 = wasm_f64x2_splat(7.787);
        const v128_t c16_116 = wasm_f64x2_splat(16.0 / 116.0);
        const v128_t c116 = wasm_f64x2_splat(116.0), c16 = wasm_f64x2_splat(16.0);
        const v128_t c500 = wasm_f64x2_splat(500.0), c200 = wasm_f64x2_splat(200.0);
        const v128_t lim = wasm_f64x2_splat(1e100);

        for (std::size_t p = p_beg; p < p_end; ++p) {
            const std::size_t i = p * 2;
            const std::uint8_t* s = src + 3 * i;
            const v128_t r = wasm_f64x2_make(lut[s[0]], lut[s[3]]);
            const v128_t g = wasm_f64x2_make(lut[s[1]], lut[s[4]]);
            const v128_t b = wasm_f64x2_make(lut[s[2]], lut[s[5]]);

            const v128_t sx = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m00), wasm_f64x2_mul(g, m01)), wasm_f64x2_mul(b, m02)),
                iw0);
            const v128_t sy = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m10), wasm_f64x2_mul(g, m11)), wasm_f64x2_mul(b, m12)),
                iw1);
            const v128_t sz = wasm_f64x2_mul(
                wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(r, m20), wasm_f64x2_mul(g, m21)), wasm_f64x2_mul(b, m22)),
                iw2);

            if (!wasm_i64x2_all_true(wasm_v128_and(wasm_f64x2_lt(sx, lim), wasm_v128_and(wasm_f64x2_lt(sy, lim), wasm_f64x2_lt(sz, lim))))) {
                scalar_pixel(i);
                scalar_pixel(i + 1);
                continue;
            }

            auto f_lab = [&](v128_t sv) -> v128_t {
                v128_t mask = wasm_f64x2_gt(sv, lab_thresh);
                v128_t lin = wasm_f64x2_add(wasm_f64x2_mul(c7787, sv), c16_116);
                v128_t cb = cbrt_f64x2(wasm_f64x2_max(sv, lab_min));
                return wasm_v128_bitselect(cb, lin, mask);
            };

            const v128_t fx = f_lab(sx);
            const v128_t fy = f_lab(sy);
            const v128_t fz = f_lab(sz);

            const v128_t L = wasm_f64x2_sub(wasm_f64x2_mul(c116, fy), c16);
            const v128_t A = wasm_f64x2_mul(c500, wasm_f64x2_sub(fx, fy));
            const v128_t B = wasm_f64x2_mul(c200, wasm_f64x2_sub(fy, fz));

            double* d = dst + 3 * i;
            wasm_v128_store(d, wasm_i64x2_shuffle(L, A, 0, 2));
            wasm_v128_store(d + 2, wasm_i64x2_shuffle(B, L, 0, 3));
            wasm_v128_store(d + 4, wasm_i64x2_shuffle(A, B, 1, 3));
        }
    });
    if (count & 1) {
        scalar_pixel(count - 1);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            scalar_pixel(i);
        }
    });
#endif
}

void rgb2lab_f32_fast(const float* src, float* dst, std::size_t count, const std::array<double, 3>& white) {
    const int threads = (count >= 4096) ? slimcv::get_num_threads() : 1;
    const float w0 = static_cast<float>(white[0]);
    const float w1 = static_cast<float>(white[1]);
    const float w2 = static_cast<float>(white[2]);
    const float inv_w0 = 1.0f / w0;
    const float inv_w1 = 1.0f / w1;
    const float inv_w2 = 1.0f / w2;
    constexpr float threshold = 0.008856f;
    constexpr float offset = static_cast<float>(16.0 / 116.0);

    const auto scalar_pixel = [&](std::size_t i) {
        const auto decode = [](float v) {
            return v > 0.04045f ? std::pow((v + 0.055f) / 1.055f, 2.4f)
                                : v / 12.92f;
        };
        const auto lab = [](float v) {
            return v > threshold ? std::cbrt(v) : 7.787f * v + offset;
        };
        const float r = decode(src[3 * i]);
        const float g = decode(src[3 * i + 1]);
        const float b = decode(src[3 * i + 2]);
        const float fx = lab((r * 0.412453f + g * 0.35758f + b * 0.180423f) / w0);
        const float fy = lab((r * 0.212671f + g * 0.71516f + b * 0.072169f) / w1);
        const float fz = lab((r * 0.019334f + g * 0.119193f + b * 0.950227f) / w2);
        dst[3 * i] = 116.0f * fy - 16.0f;
        dst[3 * i + 1] = 500.0f * (fx - fy);
        dst[3 * i + 2] = 200.0f * (fy - fz);
    };

#ifdef __wasm_simd128__
    using V = ColorF32x4;
    const std::size_t groups = count / 4;
    slimcv::detail::partition(groups, threads, [&](std::size_t begin, std::size_t end, std::size_t) {
        const v128_t low = V::splat(-1e30f);
        const v128_t high = V::splat(1.0f);
        const v128_t knee = V::splat(threshold);
        const v128_t iw0 = V::splat(inv_w0);
        const v128_t iw1 = V::splat(inv_w1);
        const v128_t iw2 = V::splat(inv_w2);
        const auto supported = [&](v128_t x) {
            return wasm_v128_and(V::lt(low, x), wasm_f32x4_le(x, high));
        };
        const auto lab = [&](v128_t x) {
            const v128_t nonlinear = V::lt(knee, x);
            const v128_t root = cbrt_f32x4(wasm_v128_bitselect(x, knee, nonlinear));
            const v128_t linear = V::add(V::mul(V::splat(7.787f), x), V::splat(offset));
            return wasm_v128_bitselect(root, linear, nonlinear);
        };
        for (std::size_t group = begin; group < end; ++group) {
            const std::size_t i = 4 * group;
            const float* in = src + 3 * i;
            const v128_t v0 = wasm_v128_load(in);
            const v128_t v1 = wasm_v128_load(in + 4);
            const v128_t v2 = wasm_v128_load(in + 8);
            const v128_t vr012 = wasm_i32x4_shuffle(v0, v1, 0, 3, 6, 0);
            const v128_t vr = wasm_i32x4_shuffle(vr012, v2, 0, 1, 2, 5);
            const v128_t vg012 = wasm_i32x4_shuffle(v0, v1, 1, 4, 7, 0);
            const v128_t vg = wasm_i32x4_shuffle(vg012, v2, 0, 1, 2, 6);
            const v128_t vb01 = wasm_i32x4_shuffle(v0, v1, 2, 5, 0, 0);
            const v128_t vb = wasm_i32x4_shuffle(vb01, v2, 0, 1, 4, 7);
            if (!V::all(wasm_v128_and(supported(vr), wasm_v128_and(supported(vg), supported(vb))))) {
                for (std::size_t lane = 0; lane < 4; ++lane) {
                    scalar_pixel(i + lane);
                }
                continue;
            }

            const v128_t r = decode_srgb_f32x4(vr);
            const v128_t g = decode_srgb_f32x4(vg);
            const v128_t b = decode_srgb_f32x4(vb);
            const auto component = [&](float cr, float cg, float cb, v128_t iw) {
                const v128_t rg = V::add(V::mul(r, V::splat(cr)), V::mul(g, V::splat(cg)));
                return lab(V::mul(V::add(rg, V::mul(b, V::splat(cb))), iw));
            };
            const v128_t fx = component(0.412453f, 0.35758f, 0.180423f, iw0);
            const v128_t fy = component(0.212671f, 0.71516f, 0.072169f, iw1);
            const v128_t fz = component(0.019334f, 0.119193f, 0.950227f, iw2);
            const v128_t l = V::sub(V::mul(V::splat(116.0f), fy), V::splat(16.0f));
            const v128_t a = V::mul(V::splat(500.0f), V::sub(fx, fy));
            const v128_t bb = V::mul(V::splat(200.0f), V::sub(fy, fz));
            const v128_t la01 = wasm_i32x4_shuffle(l, a, 0, 4, 1, 5);
            const v128_t la23 = wasm_i32x4_shuffle(l, a, 2, 6, 3, 7);
            const v128_t out0 = wasm_i32x4_shuffle(la01, bb, 0, 1, 4, 2);
            const v128_t out1_pre = wasm_i32x4_shuffle(la01, bb, 3, 5, 0, 0);
            const v128_t out1 = wasm_i32x4_shuffle(out1_pre, la23, 0, 1, 4, 5);
            const v128_t out2 = wasm_i32x4_shuffle(la23, bb, 6, 2, 3, 7);
            float* out = dst + 3 * i;
            wasm_v128_store(out, out0);
            wasm_v128_store(out + 4, out1);
            wasm_v128_store(out + 8, out2);
        }
    });
    for (std::size_t i = 4 * groups; i < count; ++i) {
        scalar_pixel(i);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            scalar_pixel(i);
        }
    });
#endif
}

void delta_e76_f64_fast(const double* a, const double* b, double* out, std::size_t count) {
    const int threads = (count >= 16384) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t pairs = count / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        for (std::size_t p = p_beg; p < p_end; ++p) {
            const std::size_t i = p * 2;
            const double* pa = a + 3 * i;
            const double* pb = b + 3 * i;
            const v128_t a0 = wasm_v128_load(pa);
            const v128_t a1 = wasm_v128_load(pa + 2);
            const v128_t a2 = wasm_v128_load(pa + 4);
            const v128_t b0 = wasm_v128_load(pb);
            const v128_t b1 = wasm_v128_load(pb + 2);
            const v128_t b2 = wasm_v128_load(pb + 4);

            const v128_t dx = wasm_f64x2_sub(wasm_i64x2_shuffle(b0, b1, 0, 3), wasm_i64x2_shuffle(a0, a1, 0, 3));
            const v128_t dy = wasm_f64x2_sub(wasm_i64x2_shuffle(b0, b2, 1, 2), wasm_i64x2_shuffle(a0, a2, 1, 2));
            const v128_t dz = wasm_f64x2_sub(wasm_i64x2_shuffle(b1, b2, 0, 3), wasm_i64x2_shuffle(a1, a2, 0, 3));

            const v128_t d2 = wasm_f64x2_add(
                wasm_f64x2_add(wasm_f64x2_mul(dx, dx), wasm_f64x2_mul(dy, dy)),
                wasm_f64x2_mul(dz, dz));
            wasm_v128_store(out + i, wasm_f64x2_sqrt(d2));
        }
    });
    if (count & 1) {
        const std::size_t i = count - 1;
        const double dx = b[3 * i] - a[3 * i];
        const double dy = b[3 * i + 1] - a[3 * i + 1];
        const double dz = b[3 * i + 2] - a[3 * i + 2];
        out[i] = std::sqrt((dx * dx + dy * dy) + dz * dz);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            const double dx = b[3 * i] - a[3 * i];
            const double dy = b[3 * i + 1] - a[3 * i + 1];
            const double dz = b[3 * i + 2] - a[3 * i + 2];
            out[i] = std::sqrt((dx * dx + dy * dy) + dz * dz);
        }
    });
#endif
}

void delta_e76_f32_fast(const float* a, const float* b, float* out, std::size_t count) {
    const int threads = (count >= 16384) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t quads = count / 4;
    slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
        for (std::size_t q = q_beg; q < q_end; ++q) {
            const std::size_t i = q * 4;
            const float* pa = a + 3 * i;
            const float* pb = b + 3 * i;
            const v128_t a0 = wasm_v128_load(pa), a1 = wasm_v128_load(pa + 4), a2 = wasm_v128_load(pa + 8);
            const v128_t b0 = wasm_v128_load(pb), b1 = wasm_v128_load(pb + 4), b2 = wasm_v128_load(pb + 8);

            const v128_t d0 = wasm_f32x4_sub(b0, a0);
            const v128_t d1 = wasm_f32x4_sub(b1, a1);
            const v128_t d2 = wasm_f32x4_sub(b2, a2);

            const v128_t dx012 = wasm_i32x4_shuffle(d0, d1, 0, 3, 6, 0);
            const v128_t dx = wasm_i32x4_shuffle(dx012, d2, 0, 1, 2, 5);
            const v128_t dy012 = wasm_i32x4_shuffle(d0, d1, 1, 4, 7, 0);
            const v128_t dy = wasm_i32x4_shuffle(dy012, d2, 0, 1, 2, 6);
            const v128_t dz01 = wasm_i32x4_shuffle(d0, d1, 2, 5, 0, 0);
            const v128_t dz = wasm_i32x4_shuffle(dz01, d2, 0, 1, 4, 7);

            const v128_t sum = wasm_f32x4_add(
                wasm_f32x4_add(wasm_f32x4_mul(dx, dx), wasm_f32x4_mul(dy, dy)),
                wasm_f32x4_mul(dz, dz));
            wasm_v128_store(out + i, wasm_f32x4_sqrt(sum));
        }
    });
    for (std::size_t i = quads * 4; i < count; ++i) {
        const float dx = b[3 * i] - a[3 * i];
        const float dy = b[3 * i + 1] - a[3 * i + 1];
        const float dz = b[3 * i + 2] - a[3 * i + 2];
        out[i] = std::sqrt((dx * dx + dy * dy) + dz * dz);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t i = beg; i < end; ++i) {
            const float dx = b[3 * i] - a[3 * i];
            const float dy = b[3 * i + 1] - a[3 * i + 1];
            const float dz = b[3 * i + 2] - a[3 * i + 2];
            out[i] = std::sqrt((dx * dx + dy * dy) + dz * dz);
        }
    });
#endif
}

#ifdef __wasm_simd128__
template <class V>
inline v128_t color_ciede2000(v128_t l1, v128_t a1, v128_t b1,
                              v128_t l2, v128_t a2, v128_t b2,
                              const DistanceParameters& p) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double turn = 2.0 * pi;
    constexpr bool wide = sizeof(typename V::Scalar) == sizeof(double);
    const v128_t zero = V::splat(0.0);
    const v128_t one = V::splat(1.0);
    const v128_t two = V::splat(2.0);
    const v128_t half = V::splat(0.5);
    const v128_t vpi = V::splat(pi);
    const v128_t vturn = V::splat(turn);
    const auto square = [](v128_t x) { return V::mul(x, x); };
    const auto chroma = [&](v128_t a, v128_t b) {
        return V::sqrt(V::add(square(a), square(b)));
    };
    const auto chroma_ratio_root = [&](v128_t c) {
        const v128_t c2 = square(c);
        const v128_t c4 = square(c2);
        const v128_t c7 = V::mul(V::mul(c4, c2), c);
        return V::sqrt(V::div(c7, V::add(c7, V::splat(6103515625.0))));
    };
    const auto hue = [](v128_t a, v128_t b) {
        if constexpr (wide) {
            return angle_pos_f64x2(a, b);
        } else {
            return angle_pos_f32x4(a, b);
        }
    };
    const auto sin = [](v128_t x) {
        if constexpr (wide) {
            return sin_f64x2(x);
        } else {
            return sin_f32x4(x);
        }
    };
    const auto exp = [](v128_t x) {
        if constexpr (wide) {
            return exp_f64x2(x);
        } else {
            return exp_f32x4(x);
        }
    };

    const v128_t cbar = V::mul(half, V::add(chroma(a1, b1), chroma(a2, b2)));
    const v128_t gscale = V::add(one, V::mul(half, V::sub(one, chroma_ratio_root(cbar))));
    const v128_t ap1 = V::mul(gscale, a1);
    const v128_t ap2 = V::mul(gscale, a2);
    const v128_t cp1 = chroma(ap1, b1);
    const v128_t cp2 = chroma(ap2, b2);
    const v128_t hp1 = hue(ap1, b1);
    const v128_t hp2 = hue(ap2, b2);
    const v128_t neutral = wasm_v128_or(V::eq(cp1, zero), V::eq(cp2, zero));

    const v128_t raw_dh = V::sub(hp2, hp1);
    v128_t dh = wasm_v128_bitselect(V::sub(raw_dh, vturn), raw_dh,
                                    V::lt(vpi, raw_dh));
    dh = wasm_v128_bitselect(V::add(raw_dh, vturn), dh,
                              V::lt(raw_dh, V::splat(-pi)));
    dh = wasm_v128_bitselect(zero, dh, neutral);
    const v128_t d_h = V::mul(V::mul(two, V::sqrt(V::mul(cp1, cp2))),
                              sin(V::mul(half, dh)));

    const v128_t hsum = V::add(hp1, hp2);
    const v128_t wrapped_sum = wasm_v128_bitselect(V::add(hsum, vturn),
                                                   V::sub(hsum, vturn),
                                                   V::lt(hsum, vturn));
    const v128_t hmean = V::mul(half, wasm_v128_bitselect(
        wrapped_sum, hsum, V::lt(vpi, V::abs(raw_dh))));
    const v128_t hbar = wasm_v128_bitselect(hsum, hmean, neutral);
    const v128_t cpbar = V::mul(half, V::add(cp1, cp2));
    const v128_t lbar50 = V::sub(V::mul(half, V::add(l1, l2)), V::splat(50.0));

    v128_t s1;
    v128_t c1;
    if constexpr (wide) {
        sincos_f64x2(hbar, s1, c1);
    } else {
        sincos_f32x4(hbar, s1, c1);
    }
    const v128_t c2h = V::sub(V::mul(two, square(c1)), one);
    const v128_t s2h = V::mul(two, V::mul(s1, c1));
    const v128_t c3h = V::sub(V::mul(c1, c2h), V::mul(s1, s2h));
    const v128_t s3h = V::add(V::mul(s1, c2h), V::mul(c1, s2h));
    const v128_t c4h = V::sub(V::mul(two, square(c2h)), one);
    const v128_t s4h = V::mul(two, V::mul(s2h, c2h));
    const v128_t cos_h30 = V::add(V::mul(c1, V::splat(0.86602540378443864676)),
                                  V::mul(s1, half));
    const v128_t cos_3h6 = V::sub(V::mul(c3h, V::splat(0.99452189536827333692)),
                                  V::mul(s3h, V::splat(0.10452846326765347140)));
    const v128_t cos_4h63 = V::add(V::mul(c4h, V::splat(0.45399049973954679156)),
                                   V::mul(s4h, V::splat(0.89100652418836786236)));
    v128_t t = V::sub(one, V::mul(V::splat(0.17), cos_h30));
    t = V::add(t, V::mul(V::splat(0.24), c2h));
    t = V::add(t, V::mul(V::splat(0.32), cos_3h6));
    t = V::sub(t, V::mul(V::splat(0.20), cos_4h63));

    const v128_t lbar_sq = square(lbar50);
    const v128_t sl = V::add(one, V::div(V::mul(V::splat(0.015), lbar_sq),
                                          V::sqrt(V::add(V::splat(20.0), lbar_sq))));
    const v128_t sc = V::add(one, V::mul(V::splat(0.045), cpbar));
    const v128_t sh = V::add(one, V::mul(V::mul(V::splat(0.015), cpbar), t));
    const v128_t theta_arg = V::mul(V::sub(hbar, V::splat(275.0 * pi / 180.0)),
                                    V::splat(180.0 / (25.0 * pi)));
    const v128_t theta2 = V::mul(V::splat(pi / 3.0),
                                 exp(V::max(V::sub(zero, square(theta_arg)), V::splat(-700.0))));
    const v128_t rt = V::mul(V::splat(-2.0), V::mul(chroma_ratio_root(cpbar),
                                                     sin(theta2)));
    const v128_t dl = V::div(V::sub(l2, l1), V::mul(V::splat(p.kL), sl));
    const v128_t dc = V::div(V::sub(cp2, cp1), V::mul(V::splat(p.kC), sc));
    const v128_t d_h_scaled = V::div(d_h, V::mul(V::splat(p.kH), sh));
    const v128_t sum = V::add(V::add(square(dl), square(dc)), square(d_h_scaled));
    return V::sqrt(V::max(zero, V::add(sum, V::mul(V::mul(rt, dc), d_h_scaled))));
}
#endif

template <class T>
void ciede2000_fast_impl(const T* first, const T* second, T* dst,
                         std::size_t count, const DistanceParameters& p) {
    const int threads = count >= 4096 ? slimcv::get_num_threads() : 1;
    constexpr PixelType pt = std::is_same_v<T, double> ? PixelType::float64 : PixelType::float32;
    const auto scalar_pixel = [&](std::size_t i) {
        slimcv::delta_e_into(
            first + 3 * i, second + 3 * i, dst + i, 1,
            pt, pt, DistanceMetric::ciede2000, p, true, false, 3, 1, 3, 1, false);
    };
#ifdef __wasm_simd128__
    constexpr bool wide = sizeof(T) == sizeof(double);
    constexpr std::size_t lanes = wide ? 2 : 4;
    using V = std::conditional_t<wide, ColorF64x2, ColorF32x4>;
    const std::size_t groups = count / lanes;
    slimcv::detail::partition(groups, threads,
        [&](std::size_t begin, std::size_t end, std::size_t) {
            const v128_t upper = V::splat(wide ? 1e12 : 1e4);
            const v128_t lower = V::splat(wide ? 1e-100 : 1e-12);
            const v128_t zero = V::splat(0.0);
            const auto chroma_supported = [&](v128_t x) {
                const v128_t magnitude = V::abs(x);
                return wasm_v128_and(V::lt(magnitude, upper),
                    wasm_v128_or(V::eq(magnitude, zero), V::lt(lower, magnitude)));
            };
            const auto supported = [&](v128_t l, v128_t a, v128_t b) {
                return wasm_v128_and(V::lt(V::abs(l), upper),
                    wasm_v128_and(chroma_supported(a), chroma_supported(b)));
            };
            const auto load_soa = [](const T* ptr, v128_t& c0, v128_t& c1, v128_t& c2) {
                if constexpr (wide) {
                    const v128_t v0 = wasm_v128_load(ptr);
                    const v128_t v1 = wasm_v128_load(ptr + 2);
                    const v128_t v2 = wasm_v128_load(ptr + 4);
                    c0 = wasm_i64x2_shuffle(v0, v1, 0, 3);
                    c1 = wasm_i64x2_shuffle(v0, v2, 1, 2);
                    c2 = wasm_i64x2_shuffle(v1, v2, 0, 3);
                } else {
                    const v128_t v0 = wasm_v128_load(ptr);
                    const v128_t v1 = wasm_v128_load(ptr + 4);
                    const v128_t v2 = wasm_v128_load(ptr + 8);
                    const v128_t c0_012 = wasm_i32x4_shuffle(v0, v1, 0, 3, 6, 0);
                    c0 = wasm_i32x4_shuffle(c0_012, v2, 0, 1, 2, 5);
                    const v128_t c1_012 = wasm_i32x4_shuffle(v0, v1, 1, 4, 7, 0);
                    c1 = wasm_i32x4_shuffle(c1_012, v2, 0, 1, 2, 6);
                    const v128_t c2_01 = wasm_i32x4_shuffle(v0, v1, 2, 5, 0, 0);
                    c2 = wasm_i32x4_shuffle(c2_01, v2, 0, 1, 4, 7);
                }
            };

            for (std::size_t group = begin; group < end; ++group) {
                const std::size_t i = lanes * group;
                v128_t l1, a1, b1, l2, a2, b2;
                load_soa(first + 3 * i, l1, a1, b1);
                load_soa(second + 3 * i, l2, a2, b2);
                if (V::all(wasm_v128_and(supported(l1, a1, b1), supported(l2, a2, b2)))) {
                    wasm_v128_store(dst + i, color_ciede2000<V>(l1, a1, b1, l2, a2, b2, p));
                } else {
                    for (std::size_t lane = 0; lane < lanes; ++lane) {
                        scalar_pixel(i + lane);
                    }
                }
            }
        });
    for (std::size_t i = lanes * groups; i < count; ++i) {
        scalar_pixel(i);
    }
#else
    slimcv::detail::partition(count, threads,
        [&](std::size_t begin, std::size_t end, std::size_t) {
            slimcv::delta_e_into(
                first + 3 * begin, second + 3 * begin, dst + begin, end - begin,
                pt, pt, DistanceMetric::ciede2000, p, true, false, 3, 1, 3, 1, false);
        });
#endif
}

void ciede2000_f64_fast(const double* a, const double* b, double* out, std::size_t count, const DistanceParameters& p) {
    ciede2000_fast_impl(a, b, out, count, p);
}

void ciede2000_f32_fast(const float* a, const float* b, float* out, std::size_t count, const DistanceParameters& p) {
    ciede2000_fast_impl(a, b, out, count, p);
}

void cie94_f64_fast(const double* a, const double* b, double* out, std::size_t count, const DistanceParameters& p) {
    const int threads = (count >= 8192) ? slimcv::get_num_threads() : 1;
#ifdef __wasm_simd128__
    const std::size_t pairs = count / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        const v128_t lim = wasm_f64x2_splat(1e100);
        const v128_t v_one = wasm_f64x2_splat(1.0);
        const v128_t v_two = wasm_f64x2_splat(2.0);
        const v128_t v_zero = wasm_f64x2_splat(0.0);
        const v128_t v_kL = wasm_f64x2_splat(p.kL);
        const v128_t v_kC = wasm_f64x2_splat(p.kC);
        const v128_t v_kH = wasm_f64x2_splat(p.kH);
        const v128_t v_k1 = wasm_f64x2_splat(p.k1);
        const v128_t v_k2 = wasm_f64x2_splat(p.k2);
        for (std::size_t pr = p_beg; pr < p_end; ++pr) {
            const std::size_t i = pr * 2;
            const double* pa = a + 3 * i;
            const double* pb = b + 3 * i;
            const v128_t a0 = wasm_v128_load(pa), a1v = wasm_v128_load(pa + 2), a2v = wasm_v128_load(pa + 4);
            const v128_t b0 = wasm_v128_load(pb), b1v = wasm_v128_load(pb + 2), b2v = wasm_v128_load(pb + 4);

            const v128_t L1 = wasm_i64x2_shuffle(a0, a1v, 0, 3);
            const v128_t A1 = wasm_i64x2_shuffle(a0, a2v, 1, 2);
            const v128_t B1 = wasm_i64x2_shuffle(a1v, a2v, 0, 3);
            const v128_t L2 = wasm_i64x2_shuffle(b0, b1v, 0, 3);
            const v128_t A2 = wasm_i64x2_shuffle(b0, b2v, 1, 2);
            const v128_t B2 = wasm_i64x2_shuffle(b1v, b2v, 0, 3);

            const v128_t ok = wasm_v128_and(
                wasm_v128_and(wasm_f64x2_lt(wasm_f64x2_abs(A1), lim), wasm_f64x2_lt(wasm_f64x2_abs(B1), lim)),
                wasm_v128_and(wasm_f64x2_lt(wasm_f64x2_abs(A2), lim), wasm_f64x2_lt(wasm_f64x2_abs(B2), lim)));
            if (!wasm_i64x2_all_true(ok)) {
                slimcv::delta_e_into(
                    pa, pb, out + i, 2,
                    PixelType::float64, PixelType::float64,
                    DistanceMetric::cie94, p, true, false, 3, 1, 3, 1, false);
                continue;
            }
            const v128_t C1 = wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(A1, A1), wasm_f64x2_mul(B1, B1)));
            const v128_t C2 = wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(A2, A2), wasm_f64x2_mul(B2, B2)));
            const v128_t dL = wasm_f64x2_sub(L1, L2);
            const v128_t dC = wasm_f64x2_sub(C1, C2);
            const v128_t dot = wasm_f64x2_add(wasm_f64x2_mul(A1, A2), wasm_f64x2_mul(B1, B2));
            const v128_t dH2 = wasm_f64x2_mul(v_two, wasm_f64x2_sub(wasm_f64x2_mul(C1, C2), dot));
            const v128_t SC = wasm_f64x2_add(v_one, wasm_f64x2_mul(v_k1, C1));
            const v128_t SH = wasm_f64x2_add(v_one, wasm_f64x2_mul(v_k2, C1));
            const v128_t tL = wasm_f64x2_div(dL, v_kL);
            const v128_t tC = wasm_f64x2_div(dC, wasm_f64x2_mul(v_kC, SC));
            const v128_t dH_den = wasm_f64x2_mul(v_kH, SH);
            v128_t dE2 = wasm_f64x2_add(wasm_f64x2_mul(tL, tL), wasm_f64x2_mul(tC, tC));
            dE2 = wasm_f64x2_add(dE2, wasm_f64x2_div(dH2, wasm_f64x2_mul(dH_den, dH_den)));
            dE2 = wasm_f64x2_max(dE2, v_zero);
            wasm_v128_store(out + i, wasm_f64x2_sqrt(dE2));
        }
    });
    if (count & 1) {
        const std::size_t i = count - 1;
        slimcv::delta_e_into(
            a + 3 * i, b + 3 * i, out + i, 1,
            PixelType::float64, PixelType::float64,
            DistanceMetric::cie94, p, true, false, 3, 1, 3, 1, false);
    }
#else
    slimcv::detail::partition(count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        slimcv::delta_e_into(
            a + 3 * beg, b + 3 * beg, out + beg, end - beg,
            PixelType::float64, PixelType::float64,
            DistanceMetric::cie94, p, true, false, 3, 1, 3, 1, false);
    });
#endif
}

WasmArray convert_real_array(const WasmInputView& view, PixelType target_type) {
    const WasmDType target_dt = from_pixel_type(target_type);
    WasmArray out(target_dt, view.shape);
    if (view.n > 0) {
        slimcv::convert_into(view.ptr, out.bytes.data(), view.n, to_pixel_type(view.dtype), target_type);
    }
    return out;
}

template <typename T>
bool fallback_label_ranks(const void* data, std::size_t count, double bg_val,
                          std::vector<std::uint64_t>& ranks, LabelSummary& summary) {
    const auto* src = static_cast<const T*>(data);
    std::vector<double> vals(count);
    for (std::size_t i = 0; i < count; ++i) {
        vals[i] = static_cast<double>(src[i]);
        if (!std::isfinite(vals[i])) return false;
    }
    std::vector<double> uniq = vals;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    auto it = std::lower_bound(uniq.begin(), uniq.end(), bg_val);
    const bool present = (it != uniq.end() && *it == bg_val);
    const std::size_t bg_idx = static_cast<std::size_t>(it - uniq.begin());
    summary.regions = uniq.size() + (present ? 0 : 1);
    summary.background = 0;
    summary.has_background = present;
    ranks.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t pos = static_cast<std::size_t>(
            std::lower_bound(uniq.begin(), uniq.end(), vals[i]) - uniq.begin());
        if (present && pos == bg_idx) {
            ranks[i] = 0;
        } else {
            ranks[i] = static_cast<std::uint64_t>(pos + (!present || pos < bg_idx ? 1 : 0));
        }
    }
    return true;
}

} // namespace

WasmArray rgb2gray(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty() || view.shape.back() != 3) {
        throw std::invalid_argument("the input array must have size 3 along `channel_axis`");
    }
    std::vector<std::size_t> out_shape(view.shape.begin(), view.shape.end() - 1);
    const std::size_t pixels = view.n / 3;
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, out_shape);
    if (pixels == 0) return out;
    if (view.dtype == WasmDType::UInt8) {
        rgb2gray_u8_fast(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), pixels);
    } else if (view.dtype == WasmDType::Float32) {
        rgb2gray_f32_fast(view.as_typed<float>(), out.mut_ptr<float>(), pixels);
    } else if (view.dtype == WasmDType::Float64) {
        rgb2gray_f64_fast(view.as_typed<double>(), out.mut_ptr<double>(), pixels);
    } else {
        WasmArray norm = convert_real_array(view, PixelType::float64);
        rgb2gray_f64_fast(norm.ptr<double>(), out.mut_ptr<double>(), pixels);
    }
    return out;
}

WasmArray gray2rgb(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    std::vector<std::size_t> out_shape = view.shape;
    out_shape.push_back(3);
    WasmArray out(view.dtype, out_shape);
    if (view.n == 0) return out;
    const std::size_t item_bytes = dtype_size(view.dtype);
    const std::ptrdiff_t offset = 0;
    slimcv::gray_expand_rows_into(
        view.ptr, nullptr, out.bytes.data(),
        1, view.n, item_bytes, 3,
        &offset, nullptr,
        static_cast<std::ptrdiff_t>(item_bytes), 0);
    return out;
}

WasmArray gray2rgba(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                    std::uintptr_t alpha_ptr, int alpha_dtype_code, const std::vector<double>& alpha_shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    auto aview = WasmInputView::from_wasm_heap(alpha_ptr, alpha_dtype_code, alpha_shape_js);
    if (aview.dtype != view.dtype) {
        throw std::invalid_argument("alpha dtype must match image dtype");
    }
    if (aview.n != 1 && aview.shape != view.shape) {
        throw std::invalid_argument("alpha.shape must match image.shape");
    }
    std::vector<std::size_t> out_shape = view.shape;
    out_shape.push_back(4);
    WasmArray out(view.dtype, out_shape);
    if (view.n == 0) return out;
    const std::size_t item_bytes = dtype_size(view.dtype);
    const std::ptrdiff_t img_offset = 0;
    const std::ptrdiff_t alpha_offset = 0;
    const std::ptrdiff_t alpha_step = (aview.n == 1 && view.n > 1) ? 0 : static_cast<std::ptrdiff_t>(item_bytes);
    slimcv::gray_expand_rows_into(
        view.ptr, aview.ptr, out.bytes.data(),
        1, view.n, item_bytes, 4,
        &img_offset, &alpha_offset,
        static_cast<std::ptrdiff_t>(item_bytes), alpha_step);
    return out;
}

WasmArray rgba2rgb(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                   double bg_r, double bg_g, double bg_b) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty() || view.shape.back() != 4) {
        throw std::invalid_argument("the input array must have size 4 along `channel_axis`");
    }
    const double bg[3] = {bg_r, bg_g, bg_b};
    for (double v : bg) {
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
            throw std::invalid_argument("background RGB values must be floats between 0 and 1.");
        }
    }
    std::vector<std::size_t> out_shape = view.shape;
    out_shape.back() = 3;
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, out_shape);
    const std::size_t pixels = view.n / 4;
    if (pixels == 0) return out;
    const std::size_t item_bytes = dtype_size(view.dtype);
    const std::ptrdiff_t offset = 0;
    slimcv::rgba2rgb_rows_into(
        view.ptr, out.bytes.data(),
        1, pixels, to_pixel_type(view.dtype),
        bg, &offset,
        static_cast<std::ptrdiff_t>(4 * item_bytes),
        static_cast<std::ptrdiff_t>(item_bytes));
    return out;
}

WasmArray transform(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js, int transform_id) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty() || view.shape.back() != 3) {
        throw std::invalid_argument("the input array must have size 3 along `channel_axis`");
    }
    if (transform_id < 0 || transform_id > 13) {
        throw std::invalid_argument("unknown color transform");
    }
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, view.shape);
    const std::size_t count = view.n / 3;
    slimcv::color_transform_into(
        view.ptr, out.bytes.data(), count,
        to_pixel_type(view.dtype),
        static_cast<slimcv::ColorTransform>(transform_id));
    return out;
}

WasmArray perceptual(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                     int op_id, double w0, double w1, double w2) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("expected a color array");
    }
    const std::size_t nch = view.shape.back();
    if (nch < 3 || ((op_id != 6 && op_id != 7) && nch != 3)) {
        throw std::invalid_argument("the input array must have size 3 along `channel_axis`");
    }
    const PixelType pt = to_pixel_type(view.dtype);
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, view.shape);
    const std::size_t count = view.n / nch;
    const auto op = static_cast<slimcv::PerceptualTransform>(op_id);
    const std::array<double, 3> white{w0, w1, w2};
    if (op == PerceptualTransform::rgb2lab && nch == 3 &&
        (view.dtype == WasmDType::Float64 || view.dtype == WasmDType::UInt8 || view.dtype == WasmDType::Float32)) {
        for (double value : white) {
            if (!(value > 0.0) || !std::isfinite(value)) {
                throw std::invalid_argument("white point must be finite and positive");
            }
        }
        if (count > 0) {
            if (view.dtype == WasmDType::Float64) {
                rgb2lab_f64_fast(view.as_typed<double>(), out.mut_ptr<double>(), count, white);
            } else if (view.dtype == WasmDType::Float32) {
                rgb2lab_f32_fast(view.as_typed<float>(), out.mut_ptr<float>(), count, white);
            } else {
                rgb2lab_u8_fast(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), count, white);
            }
        }
        return out;
    }
    const PerceptualInfo info = slimcv::perceptual_into(
        view.ptr, out.bytes.data(), count, pt, op,
        white, nch, static_cast<std::ptrdiff_t>(nch), 1, std::nullopt);
    if (view.shape.size() == 1 && view.dtype == WasmDType::Float32 && info.negative_z > 0 &&
        (op == PerceptualTransform::lab2xyz || op == PerceptualTransform::lab2rgb)) {
        WasmArray promoted(WasmDType::Float64, view.shape);
        slimcv::lab_scalar_negative_z_into(
            view.as_typed<float>(), promoted.mut_ptr<double>(), op, white, 1);
        return promoted;
    }
    return out;
}

WasmArray stain_transform(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                          const std::vector<double>& weights, int out_channels, bool combine) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty() || view.shape.back() != 3) {
        throw std::invalid_argument("the input array must have size 3 along `channel_axis`");
    }
    if (out_channels <= 0 || weights.size() != static_cast<std::size_t>(out_channels) * 3) {
        throw std::invalid_argument("expected an output-major stain matrix with 3 columns");
    }
    std::vector<std::size_t> out_shape = view.shape;
    out_shape.back() = static_cast<std::size_t>(out_channels);
    WasmArray out(WasmDType::Float64, out_shape);
    const std::size_t count = view.n / 3;
    slimcv::stain_transform_into(
        view.ptr, out.bytes.data(), count, to_pixel_type(view.dtype),
        combine ? StainTransform::combine : StainTransform::separate,
        weights.data(), static_cast<std::size_t>(out_channels),
        PixelType::float64, PixelType::float64, 3, 1);
    return out;
}

WasmArray delta_e76(std::uintptr_t ptr1, int dt1, const std::vector<double>& sh1,
                    std::uintptr_t ptr2, int dt2, const std::vector<double>& sh2) {
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, sh1);
    auto v2 = WasmInputView::from_wasm_heap(ptr2, dt2, sh2);
    if (v1.shape != v2.shape || v1.shape.empty() || v1.shape.back() != 3) {
        throw std::invalid_argument("deltaE inputs must have matching shapes with 3 channels");
    }
    std::vector<std::size_t> out_shape(v1.shape.begin(), v1.shape.end() - 1);
    const bool single = (v1.dtype == WasmDType::Float32 && v2.dtype == WasmDType::Float32);
    WasmArray out(single ? WasmDType::Float32 : WasmDType::Float64, out_shape);
    const std::size_t count = v1.n / 3;
    if (count == 0) {
        return out;
    }
    if (single) {
        delta_e76_f32_fast(v1.as_typed<float>(), v2.as_typed<float>(), out.mut_ptr<float>(), count);
    } else if (v1.dtype == WasmDType::Float64 && v2.dtype == WasmDType::Float64) {
        delta_e76_f64_fast(v1.as_typed<double>(), v2.as_typed<double>(), out.mut_ptr<double>(), count);
    } else {
        const auto a64 = view_as_const<double>(v1);
        const auto b64 = view_as_const<double>(v2);
        delta_e76_f64_fast(a64.data(), b64.data(), out.mut_ptr<double>(), count);
    }
    return out;
}

WasmArray delta_e(std::uintptr_t ptr1, int dt1, const std::vector<double>& sh1,
                  std::uintptr_t ptr2, int dt2, const std::vector<double>& sh2,
                  int metric_id, double kL, double kC, double kH, double k1, double k2) {
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, sh1);
    auto v2 = WasmInputView::from_wasm_heap(ptr2, dt2, sh2);
    if (v1.shape != v2.shape || v1.shape.empty() || v1.shape.back() != 3) {
        throw std::invalid_argument("deltaE inputs must have matching shapes with 3 channels");
    }
    if (metric_id < 0 || metric_id > 2) {
        throw std::invalid_argument("unknown deltaE metric");
    }
    std::vector<std::size_t> out_shape(v1.shape.begin(), v1.shape.end() - 1);
    const bool single = (v1.dtype == WasmDType::Float32 && v2.dtype == WasmDType::Float32);
    WasmArray out(single ? WasmDType::Float32 : WasmDType::Float64, out_shape);
    const std::size_t count = v1.n / 3;
    const DistanceParameters params{kL, kC, kH, k1, k2};
    for (double v : {kL, kC, kH, k1, k2}) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("distance parameters must be finite");
        }
    }
    if (count == 0) {
        return out;
    }
    const auto metric = static_cast<DistanceMetric>(metric_id);
    if (!single && (metric == DistanceMetric::ciede2000 || metric == DistanceMetric::cie94)) {
        const auto a64 = view_as_const<double>(v1);
        const auto b64 = view_as_const<double>(v2);
        if (metric == DistanceMetric::ciede2000) {
            ciede2000_f64_fast(a64.data(), b64.data(), out.mut_ptr<double>(), count, params);
        } else {
            cie94_f64_fast(a64.data(), b64.data(), out.mut_ptr<double>(), count, params);
        }
        return out;
    }
    if (single && metric == DistanceMetric::ciede2000) {
        ciede2000_f32_fast(v1.as_typed<float>(), v2.as_typed<float>(), out.mut_ptr<float>(), count, params);
        return out;
    }
    if (count >= 4096 && count < 262144 && slimcv::get_num_threads() > 1) {
        const PixelType pt1 = to_pixel_type(v1.dtype);
        const PixelType pt2 = to_pixel_type(v2.dtype);
        const std::size_t s1 = dtype_size(v1.dtype);
        const std::size_t s2 = dtype_size(v2.dtype);
        const std::size_t sout = single ? sizeof(float) : sizeof(double);
        slimcv::detail::partition(count, slimcv::get_num_threads(), [&](std::size_t beg, std::size_t end, std::size_t) {
            slimcv::delta_e_into(
                static_cast<const std::uint8_t*>(v1.ptr) + beg * 3 * s1,
                static_cast<const std::uint8_t*>(v2.ptr) + beg * 3 * s2,
                out.bytes.data() + beg * sout,
                end - beg, pt1, pt2, metric, params,
                true, false, 3, 1, 3, 1, false);
        });
        return out;
    }
    slimcv::delta_e_into(
        v1.ptr, v2.ptr, out.bytes.data(), count,
        to_pixel_type(v1.dtype), to_pixel_type(v2.dtype),
        metric, params,
        true, false, 3, 1, 3, 1, false);
    return out;
}

WasmArray label2rgb(std::uintptr_t label_ptr, int label_dt, const std::vector<double>& label_sh,
                    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
                    const std::vector<double>& palette_rgb, double alpha,
                    double bg_label_d, double bg_r, double bg_g, double bg_b, bool has_bg_color,
                    double image_alpha, bool overlay_mode, double saturation) {
    auto lview = WasmInputView::from_wasm_heap(label_ptr, label_dt, label_sh);
    const bool has_image = (img_dt >= 0);
    std::optional<WasmInputView> iview_opt;
    if (has_image) {
        iview_opt = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    }

    if (!overlay_mode && !has_image) {
        throw std::invalid_argument("`image` must be provided when `kind` is 'avg'");
    }

    bool img_is_rgb = false;
    WasmArray converted_img;
    const void* active_img_ptr = nullptr;
    PixelType active_img_type = PixelType::float64;

    if (has_image) {
        const auto& iv = *iview_opt;
        if (iv.shape == lview.shape) {
            img_is_rgb = false;
        } else if (iv.shape.size() == lview.shape.size() + 1 &&
                   std::equal(lview.shape.begin(), lview.shape.end(), iv.shape.begin()) &&
                   iv.shape.back() == 3) {
            img_is_rgb = true;
        } else {
            throw std::invalid_argument("`image` and `label` must be the same shape");
        }
        if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::Float32 || iv.dtype == WasmDType::Float64) {
            active_img_ptr = iv.ptr;
            active_img_type = to_pixel_type(iv.dtype);
        } else {
            converted_img = convert_real_array(iv, PixelType::float64);
            active_img_ptr = converted_img.bytes.data();
            active_img_type = PixelType::float64;
        }
        if (!slimcv::label_image_valid(active_img_ptr, iv.n, active_img_type, overlay_mode)) {
            if (overlay_mode) {
                throw std::invalid_argument("`image` floating values must be finite and in [0, 1] for overlay");
            }
            throw std::invalid_argument("`image` values must be finite and bounded for avg");
        }
    }

    std::vector<std::uint64_t> ranks(lview.n);
    LabelSummary summary{};
    const bool nonneg_bg = (bg_label_d >= 0.0 && bg_label_d <= 18446744073709551615.0);
    const std::uint64_t bg_u64 = nonneg_bg ? static_cast<std::uint64_t>(bg_label_d) : 0;
    bool ranked = nonneg_bg && slimcv::label_ranks(
        lview.ptr, lview.n, to_pixel_type(lview.dtype), false,
        bg_u64, overlay_mode, ranks.data(), summary);

    if (!ranked) {
        bool ok = false;
        switch (lview.dtype) {
            case WasmDType::Bool:
            case WasmDType::UInt8: ok = fallback_label_ranks<std::uint8_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Int8: ok = fallback_label_ranks<std::int8_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::UInt16: ok = fallback_label_ranks<std::uint16_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Int16: ok = fallback_label_ranks<std::int16_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::UInt32: ok = fallback_label_ranks<std::uint32_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Int32: ok = fallback_label_ranks<std::int32_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::UInt64: ok = fallback_label_ranks<std::uint64_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Int64: ok = fallback_label_ranks<std::int64_t>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Float32: ok = fallback_label_ranks<float>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            case WasmDType::Float64: ok = fallback_label_ranks<double>(lview.ptr, lview.n, bg_label_d, ranks, summary); break;
            default: break;
        }
        if (!ok) {
            throw std::invalid_argument("Unsupported or nonfinite label values in label2rgb");
        }
    }

    std::vector<std::size_t> out_shape = lview.shape;
    out_shape.push_back(3);

    if (!overlay_mode) {
        const WasmDType out_dt = from_pixel_type(active_img_type);
        WasmArray out(out_dt, out_shape);
        std::array<double, 3> bg_f64{bg_r, bg_g, bg_b};
        std::array<float, 3> bg_f32{static_cast<float>(bg_r), static_cast<float>(bg_g), static_cast<float>(bg_b)};
        std::array<std::uint8_t, 3> bg_u8{
            static_cast<std::uint8_t>(std::clamp(std::llround(bg_r), 0LL, 255LL)),
            static_cast<std::uint8_t>(std::clamp(std::llround(bg_g), 0LL, 255LL)),
            static_cast<std::uint8_t>(std::clamp(std::llround(bg_b), 0LL, 255LL))
        };
        const void* bg_ptr = (active_img_type == PixelType::float32) ? static_cast<const void*>(bg_f32.data()) :
                             (active_img_type == PixelType::uint8) ? static_cast<const void*>(bg_u8.data()) :
                             static_cast<const void*>(bg_f64.data());
        slimcv::label_average(
            ranks.data(), lview.n, summary.regions,
            active_img_ptr, active_img_type, img_is_rgb,
            bg_ptr, summary.has_background, out.bytes.data(), 0);
        return out;
    }

    // Overlay mode: if RGB underlay is provided, adjust saturation via HSV round-trip.
    WasmArray sat_buf;
    if (has_image && img_is_rgb && lview.n > 0) {
        const bool single_hsv = (active_img_type == PixelType::float32);
        const WasmDType hsv_dt = single_hsv ? WasmDType::Float32 : WasmDType::Float64;
        WasmArray hsv(hsv_dt, iview_opt->shape);
        slimcv::perceptual_into(
            active_img_ptr, hsv.bytes.data(), lview.n, active_img_type,
            PerceptualTransform::rgb2hsv, {1.0, 1.0, 1.0}, 3, 3, 1, std::nullopt);
        slimcv::label_saturation(hsv.bytes.data(), lview.n, to_pixel_type(hsv_dt), saturation);
        sat_buf = WasmArray(hsv_dt, iview_opt->shape);
        slimcv::perceptual_into(
            hsv.bytes.data(), sat_buf.bytes.data(), lview.n, to_pixel_type(hsv_dt),
            PerceptualTransform::hsv2rgb, {1.0, 1.0, 1.0}, 3, 3, 1, std::nullopt);
        active_img_ptr = sat_buf.bytes.data();
        active_img_type = to_pixel_type(hsv_dt);
    }

    if (palette_rgb.size() < 3 || palette_rgb.size() % 3 != 0) {
        throw std::invalid_argument("Invalid color palette for label2rgb");
    }
    const std::size_t n_colors = (palette_rgb.size() / 3) - 1;
    const std::size_t needed = summary.regions > 1 ? summary.regions - 1 : 0;
    const std::size_t used_colors = std::min(needed, n_colors);
    const std::size_t pal_rows = std::max<std::size_t>(2, 1 + used_colors);
    const double eff_alpha = has_image ? alpha : 1.0;
    std::vector<double> pal(pal_rows * 3);
    for (std::size_t c = 0; c < 3; ++c) {
        pal[c] = palette_rgb[c] * eff_alpha;
    }
    if (used_colors == 0) {
        for (std::size_t c = 0; c < 3; ++c) {
            pal[3 + c] = pal[c];
        }
    } else {
        for (std::size_t r = 0; r < used_colors; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                pal[(1 + r) * 3 + c] = palette_rgb[(1 + r) * 3 + c] * eff_alpha;
            }
        }
    }

    const bool out_single = has_image && (active_img_type == PixelType::float32);
    WasmArray out(out_single ? WasmDType::Float32 : WasmDType::Float64, out_shape);
    slimcv::label_overlay(
        ranks.data(), lview.n, active_img_ptr, active_img_type, img_is_rgb,
        pal.data(), pal_rows,
        has_image ? image_alpha : 1.0,
        has_image ? (1.0 - image_alpha) : 0.0,
        has_image ? (1.0 - alpha) : 0.0,
        !has_bg_color && summary.has_background,
        summary.background,
        out.bytes.data(), out_single);
    return out;
}

} // namespace slimcv::wasm::color

namespace slimcv::wasm::capi_detail {

int rgb2gray_raw(const void* src, WasmDType dt, std::size_t pixels, void* dst) {
    if (dt == WasmDType::UInt8) {
        slimcv::wasm::color::rgb2gray_u8_fast(
            static_cast<const std::uint8_t*>(src), static_cast<double*>(dst), pixels);
        return 0;
    }
    if (dt == WasmDType::Float32) {
        slimcv::wasm::color::rgb2gray_f32_fast(
            static_cast<const float*>(src), static_cast<float*>(dst), pixels);
        return 0;
    }
    if (dt == WasmDType::Float64) {
        slimcv::wasm::color::rgb2gray_f64_fast(
            static_cast<const double*>(src), static_cast<double*>(dst), pixels);
        return 0;
    }
    return -1;
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_color) {
    using namespace emscripten;
    using namespace slimcv::wasm::color;

    function("color_rgb2gray", &rgb2gray);
    function("color_gray2rgb", &gray2rgb);
    function("color_gray2rgba", &gray2rgba);
    function("color_rgba2rgb", &rgba2rgb);
    function("color_transform", &transform);
    function("color_perceptual", &perceptual);
    function("color_stain_transform", &stain_transform);
    function("color_delta_e76", &delta_e76);
    function("color_delta_e", &delta_e);
    function("color_label2rgb", &label2rgb);
}
