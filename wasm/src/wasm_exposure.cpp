#include "wasm_capi_detail.hpp"
#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/alpha.hpp"
#include "slimcv/clahe.hpp"
#include "slimcv/contrast.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/image.hpp"
#include "slimcv/histogram_matching.hpp"
#include "slimcv/threshold.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::exposure {

namespace {

bool is_unsigned_dtype(WasmDType dt) {
    return dt == WasmDType::Bool || dt == WasmDType::UInt8 || dt == WasmDType::UInt16 ||
           dt == WasmDType::UInt32 || dt == WasmDType::UInt64;
}

template <typename T>
std::pair<double, double> raw_minmax(const T* p, std::size_t n) {
    double lo = static_cast<double>(p[0]);
    double hi = lo;
    for (std::size_t i = 1; i < n; ++i) {
        const double v = static_cast<double>(p[i]);
        if (std::isnan(v)) return {v, v};
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    return {lo, hi};
}

template <typename T>
void write_clamped_from_double(const double* src, T* dst, std::size_t n) {
    if constexpr (std::is_same_v<T, bool>) {
        for (std::size_t i = 0; i < n; ++i) dst[i] = (src[i] != 0.0);
    } else if constexpr (std::is_floating_point_v<T>) {
        for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<T>(src[i]);
    } else {
        const double lo = static_cast<double>(std::numeric_limits<T>::min());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        for (std::size_t i = 0; i < n; ++i) {
            const double v = std::clamp(std::nearbyint(src[i]), lo, hi);
            dst[i] = static_cast<T>(v);
        }
    }
}

WasmArray convert_to_dtype(const double* src, std::size_t n, const std::vector<std::size_t>& shape, WasmDType dt) {
    WasmArray out(dt, shape);
    if (n == 0) return out;
    switch (dt) {
        case WasmDType::Bool: write_clamped_from_double(src, out.mut_ptr<std::uint8_t>(), n); break;
        case WasmDType::UInt8: write_clamped_from_double(src, out.mut_ptr<std::uint8_t>(), n); break;
        case WasmDType::Int8: write_clamped_from_double(src, out.mut_ptr<std::int8_t>(), n); break;
        case WasmDType::UInt16: write_clamped_from_double(src, out.mut_ptr<std::uint16_t>(), n); break;
        case WasmDType::Int16: write_clamped_from_double(src, out.mut_ptr<std::int16_t>(), n); break;
        case WasmDType::UInt32: write_clamped_from_double(src, out.mut_ptr<std::uint32_t>(), n); break;
        case WasmDType::Int32: write_clamped_from_double(src, out.mut_ptr<std::int32_t>(), n); break;
        case WasmDType::UInt64: write_clamped_from_double(src, out.mut_ptr<std::uint64_t>(), n); break;
        case WasmDType::Int64: write_clamped_from_double(src, out.mut_ptr<std::int64_t>(), n); break;
        case WasmDType::Float32: write_clamped_from_double(src, out.mut_ptr<float>(), n); break;
        case WasmDType::Float64: std::memcpy(out.bytes.data(), src, n * sizeof(double)); break;
        default: throw std::invalid_argument("Unsupported output dtype");
    }
    return out;
}

ContrastView make_contrast_view(const void* ptr, WasmDType dt, const std::vector<std::size_t>& shape) {
    ContrastView cv;
    cv.data = ptr;
    cv.type = to_pixel_type(dt);
    cv.half = false;
    cv.swap = false;
    cv.shape = shape;
    cv.strides.resize(shape.size());
    std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(dtype_size(dt));
    for (std::size_t i = shape.size(); i-- > 0;) {
        cv.strides[i] = stride;
        stride *= static_cast<std::ptrdiff_t>(shape[i]);
    }
    return cv;
}

double interp_scalar(double x, const double* xp, const double* fp, std::size_t len) {
    if (len == 0) return 0.0;
    if (len == 1 || x <= xp[0]) return fp[0];
    if (x >= xp[len - 1]) return fp[len - 1];
    const auto it = std::upper_bound(xp, xp + len, x);
    const std::size_t idx = static_cast<std::size_t>(it - xp);
    if (idx == 0) return fp[0];
    const std::size_t lo = idx - 1;
    const double t = (x - xp[lo]) / (xp[idx] - xp[lo]);
    return fp[lo] + t * (fp[idx] - fp[lo]);
}

#ifdef __wasm_simd128__
inline v128_t log2_f64x2(v128_t x) {
    v128_t k_u64 = wasm_u64x2_shr(x, 52);
    v128_t k_i32 = wasm_i32x4_sub(wasm_i32x4_shuffle(k_u64, k_u64, 0, 2, 0, 2),
                                  wasm_i32x4_splat(1023));
    v128_t kf = wasm_f64x2_convert_low_i32x4(k_i32);
    v128_t m = wasm_v128_or(
        wasm_v128_and(x, wasm_i64x2_splat(0x000fffffffffffffLL)),
        wasm_i64x2_splat(0x3ff0000000000000LL));
    v128_t ge_sq2 = wasm_f64x2_ge(m, wasm_f64x2_splat(1.4142135623730951));
    m = wasm_v128_bitselect(wasm_f64x2_mul(m, wasm_f64x2_splat(0.5)), m, ge_sq2);
    kf = wasm_f64x2_add(kf, wasm_v128_and(ge_sq2, wasm_f64x2_splat(1.0)));

    const v128_t one = wasm_f64x2_splat(1.0);
    v128_t u = wasm_f64x2_div(wasm_f64x2_sub(m, one), wasm_f64x2_add(m, one));
    v128_t u2 = wasm_f64x2_mul(u, u);
    v128_t p = wasm_f64x2_splat(2.0 / 15.0);
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 13.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 11.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 9.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 7.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 5.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0 / 3.0), wasm_f64x2_mul(u2, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(2.0), wasm_f64x2_mul(u2, p));
    v128_t lnm = wasm_f64x2_mul(u, p);
    return wasm_f64x2_add(kf, wasm_f64x2_mul(lnm, wasm_f64x2_splat(1.44269504088896340736)));
}

inline v128_t exp_poly_f64x2(v128_t z) {
    v128_t p = wasm_f64x2_splat(1.0 / 39916800.0);
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 3628800.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 362880.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 40320.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 5040.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 720.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 120.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 24.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0 / 6.0), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(0.5), wasm_f64x2_mul(z, p));
    p = wasm_f64x2_add(wasm_f64x2_splat(1.0), wasm_f64x2_mul(z, p));
    return wasm_f64x2_add(wasm_f64x2_splat(1.0), wasm_f64x2_mul(z, p));
}

inline v128_t exp2_f64x2(v128_t y) {
    v128_t kf = wasm_f64x2_nearest(y);
    v128_t f = wasm_f64x2_sub(y, kf);
    v128_t z = wasm_f64x2_mul(f, wasm_f64x2_splat(0.69314718055994530942));
    v128_t ez = exp_poly_f64x2(z);
    v128_t ki = wasm_i32x4_trunc_sat_f64x2_zero(kf);
    v128_t k_hi = wasm_i32x4_shl(ki, 20);
    v128_t zero = wasm_i32x4_splat(0);
    v128_t shift_bits = wasm_i32x4_shuffle(zero, k_hi, 0, 4, 1, 5);
    v128_t scale = wasm_i64x2_add(shift_bits, wasm_i64x2_splat(0x3ff0000000000000LL));
    return wasm_f64x2_mul(ez, scale);
}

inline v128_t exp_f64x2(v128_t x) {
    v128_t kf = wasm_f64x2_nearest(wasm_f64x2_mul(x, wasm_f64x2_splat(1.44269504088896340736)));
    const v128_t ln2_hi = wasm_f64x2_splat(0.69314718055966295651);
    const v128_t ln2_lo = wasm_f64x2_splat(2.82352905630315771226e-13);
    v128_t z = wasm_f64x2_sub(wasm_f64x2_sub(x, wasm_f64x2_mul(kf, ln2_hi)),
                              wasm_f64x2_mul(kf, ln2_lo));
    v128_t ez = exp_poly_f64x2(z);
    v128_t ki = wasm_i32x4_trunc_sat_f64x2_zero(kf);
    v128_t k_hi = wasm_i32x4_shl(ki, 20);
    v128_t zero = wasm_i32x4_splat(0);
    v128_t shift_bits = wasm_i32x4_shuffle(zero, k_hi, 0, 4, 1, 5);
    v128_t scale = wasm_i64x2_add(shift_bits, wasm_i64x2_splat(0x3ff0000000000000LL));
    return wasm_f64x2_mul(ez, scale);
}
#endif

template <typename T>
T adjust_scalar_pixel(T value, ExposureTransform transform, double parameter, double gain, bool inverse) {
    if (transform == ExposureTransform::gamma) {
        const T power = (parameter == 1.0) ? value
                      : (parameter == 2.0) ? static_cast<T>(value * value)
                      : (parameter == 3.0) ? static_cast<T>(value * value * value)
                      : (parameter == 0.5) ? std::sqrt(value)
                      : (parameter == 1.5) ? static_cast<T>(value * std::sqrt(value))
                      : (parameter == 0.25) ? std::sqrt(std::sqrt(value))
                      : std::pow(value, static_cast<T>(parameter));
        return static_cast<T>(power * static_cast<T>(gain));
    }
    if (transform == ExposureTransform::log) {
        const T corrected = inverse ? static_cast<T>(std::pow(static_cast<T>(2), value) - static_cast<T>(1))
                                    : std::log2(static_cast<T>(1) + value);
        return static_cast<T>(corrected * static_cast<T>(gain));
    }
    const T exponent = static_cast<T>(gain) * static_cast<T>(static_cast<T>(parameter) - value);
    const T corrected = static_cast<T>(1) / static_cast<T>(static_cast<T>(1) + std::exp(exponent));
    return inverse ? static_cast<T>(1) - corrected : corrected;
}

void validate_adjustment_input(const std::atomic<bool>& negative) {
    if (negative.load()) {
        throw std::invalid_argument(
            "Image Correction methods work correctly only on images with non-negative values. Use skimage.exposure.rescale_intensity.");
    }
}

#ifdef __wasm_simd128__
bool is_fast_gamma_parameter(double param) {
    return param == 0.0 || param == 1.0 || param == 2.0 || param == 3.0 ||
           param == 0.5 || param == 1.5 || param == 0.25;
}
#endif

void adjust_f64_fast(const double* src, double* dst, std::size_t n,
                     ExposureTransform transform, double param, double gain, bool inv) {
    const int threads = (n >= 4096) ? slimcv::get_num_threads() : 1;
    std::atomic<bool> negative{false};
#ifdef __wasm_simd128__
    const std::size_t pairs = n / 2;
    if (transform == ExposureTransform::gamma && is_fast_gamma_parameter(param)) {
        slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
            const v128_t zero = wasm_f64x2_splat(0.0);
            const v128_t v_gain = wasm_f64x2_splat(gain);
            bool local_neg = false;
            for (std::size_t p = p_beg; p < p_end; ++p) {
                const std::size_t i = p * 2;
                const v128_t v = wasm_v128_load(src + i);
                if (wasm_v128_any_true(wasm_f64x2_lt(v, zero))) local_neg = true;
                v128_t res;
                if (param == 0.0) {
                    res = v_gain;
                } else if (param == 1.0) {
                    res = wasm_f64x2_mul(v, v_gain);
                } else if (param == 2.0) {
                    res = wasm_f64x2_mul(wasm_f64x2_mul(v, v), v_gain);
                } else if (param == 3.0) {
                    res = wasm_f64x2_mul(wasm_f64x2_mul(wasm_f64x2_mul(v, v), v), v_gain);
                } else if (param == 0.5) {
                    res = wasm_f64x2_mul(wasm_f64x2_sqrt(v), v_gain);
                } else if (param == 1.5) {
                    res = wasm_f64x2_mul(wasm_f64x2_mul(v, wasm_f64x2_sqrt(v)), v_gain);
                } else {
                    res = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_sqrt(v)), v_gain);
                }
                wasm_v128_store(dst + i, res);
            }
            if (local_neg) negative.store(true, std::memory_order_relaxed);
        });
    } else {
        slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
            const v128_t zero = wasm_f64x2_splat(0.0);
            const v128_t one = wasm_f64x2_splat(1.0);
            const v128_t v_gain = wasm_f64x2_splat(gain);
            const v128_t v_param = wasm_f64x2_splat(param);
            const v128_t hi_lim = wasm_f64x2_splat(1e100);
            const v128_t lo_lim = wasm_f64x2_splat(1e-100);
            const v128_t y_lim = wasm_f64x2_splat(1000.0);
            bool local_neg = false;

            for (std::size_t p = p_beg; p < p_end; ++p) {
                const std::size_t i = p * 2;
                const v128_t v = wasm_v128_load(src + i);
                if (wasm_v128_any_true(wasm_f64x2_lt(v, zero))) local_neg = true;
                if (transform == ExposureTransform::gamma) {
                    const v128_t is_zero = wasm_f64x2_eq(v, zero);
                    const v128_t in_range = wasm_v128_and(
                        wasm_f64x2_gt(v, lo_lim), wasm_f64x2_lt(v, hi_lim));
                    if (wasm_i64x2_all_true(wasm_v128_or(is_zero, in_range))) {
                        const v128_t v_safe = wasm_v128_bitselect(one, v, is_zero);
                        const v128_t y = wasm_f64x2_mul(v_param, log2_f64x2(v_safe));
                        if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(y), y_lim))) {
                            const v128_t pw = wasm_v128_bitselect(zero, exp2_f64x2(y), is_zero);
                            wasm_v128_store(dst + i, wasm_f64x2_mul(pw, v_gain));
                            continue;
                        }
                    }
                } else if (transform == ExposureTransform::log) {
                    if (!inv) {
                        const v128_t vp1 = wasm_f64x2_add(one, v);
                        const v128_t in_range = wasm_v128_and(
                            wasm_f64x2_gt(vp1, lo_lim), wasm_f64x2_lt(vp1, hi_lim));
                        if (wasm_i64x2_all_true(in_range)) {
                            wasm_v128_store(dst + i, wasm_f64x2_mul(log2_f64x2(vp1), v_gain));
                            continue;
                        }
                    } else if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(v), y_lim))) {
                        const v128_t corr = wasm_f64x2_sub(exp2_f64x2(v), one);
                        wasm_v128_store(dst + i, wasm_f64x2_mul(corr, v_gain));
                        continue;
                    }
                } else {
                    const v128_t exponent = wasm_f64x2_mul(v_gain, wasm_f64x2_sub(v_param, v));
                    if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(exponent), wasm_f64x2_splat(700.0)))) {
                        const v128_t corr = wasm_f64x2_div(one, wasm_f64x2_add(one, exp_f64x2(exponent)));
                        wasm_v128_store(dst + i, inv ? wasm_f64x2_sub(one, corr) : corr);
                        continue;
                    }
                }
                dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
                dst[i + 1] = adjust_scalar_pixel(src[i + 1], transform, param, gain, inv);
            }
            if (local_neg) negative.store(true, std::memory_order_relaxed);
        });
    }
    if (n & 1) {
        const std::size_t i = n - 1;
        if (src[i] < 0.0) negative.store(true, std::memory_order_relaxed);
        dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
    }
#else
    slimcv::detail::partition(n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        bool local_neg = false;
        for (std::size_t i = beg; i < end; ++i) {
            local_neg = local_neg || (src[i] < 0.0);
            dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
        }
        if (local_neg) negative.store(true, std::memory_order_relaxed);
    });
#endif
    validate_adjustment_input(negative);
}

void adjust_f32_fast(const float* src, float* dst, std::size_t n,
                     ExposureTransform transform, double param, double gain, bool inv) {
    const int threads = (n >= 4096) ? slimcv::get_num_threads() : 1;
    std::atomic<bool> negative{false};
#ifdef __wasm_simd128__
    if (transform == ExposureTransform::gamma && is_fast_gamma_parameter(param)) {
        const std::size_t quads = n / 4;
        slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
            const v128_t zero = wasm_f32x4_splat(0.0f);
            const v128_t v_gain = wasm_f32x4_splat(static_cast<float>(gain));
            bool local_neg = false;
            for (std::size_t q = q_beg; q < q_end; ++q) {
                const std::size_t i = q * 4;
                const v128_t v = wasm_v128_load(src + i);
                if (wasm_v128_any_true(wasm_f32x4_lt(v, zero))) local_neg = true;
                v128_t res;
                if (param == 0.0) {
                    res = v_gain;
                } else if (param == 1.0) {
                    res = wasm_f32x4_mul(v, v_gain);
                } else if (param == 2.0) {
                    res = wasm_f32x4_mul(wasm_f32x4_mul(v, v), v_gain);
                } else if (param == 3.0) {
                    res = wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_mul(v, v), v), v_gain);
                } else if (param == 0.5) {
                    res = wasm_f32x4_mul(wasm_f32x4_sqrt(v), v_gain);
                } else if (param == 1.5) {
                    res = wasm_f32x4_mul(wasm_f32x4_mul(v, wasm_f32x4_sqrt(v)), v_gain);
                } else {
                    res = wasm_f32x4_mul(wasm_f32x4_sqrt(wasm_f32x4_sqrt(v)), v_gain);
                }
                wasm_v128_store(dst + i, res);
            }
            if (local_neg) negative.store(true, std::memory_order_relaxed);
        });
        for (std::size_t i = quads * 4; i < n; ++i) {
            if (src[i] < 0.0f) negative.store(true, std::memory_order_relaxed);
            dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
        }
        validate_adjustment_input(negative);
        return;
    }
    const std::size_t pairs = n / 2;
    slimcv::detail::partition(pairs, threads, [&](std::size_t p_beg, std::size_t p_end, std::size_t) {
        const v128_t zero = wasm_f64x2_splat(0.0);
        const v128_t one = wasm_f64x2_splat(1.0);
        const v128_t v_gain = wasm_f64x2_splat(gain);
        const v128_t v_param = wasm_f64x2_splat(param);
        const v128_t hi_lim = wasm_f64x2_splat(1e100);
        const v128_t lo_lim = wasm_f64x2_splat(1e-100);
        const v128_t y_lim = wasm_f64x2_splat(1000.0);
        bool local_neg = false;
        for (std::size_t p = p_beg; p < p_end; ++p) {
            const std::size_t i = p * 2;
            const v128_t vf = wasm_v128_load64_zero(src + i);
            const v128_t v = wasm_f64x2_promote_low_f32x4(vf);
            if (wasm_v128_any_true(wasm_f64x2_lt(v, zero))) local_neg = true;
            if (transform == ExposureTransform::gamma) {
                const v128_t is_zero = wasm_f64x2_eq(v, zero);
                const v128_t in_range = wasm_v128_and(wasm_f64x2_gt(v, lo_lim), wasm_f64x2_lt(v, hi_lim));
                if (wasm_i64x2_all_true(wasm_v128_or(is_zero, in_range))) {
                    const v128_t v_safe = wasm_v128_bitselect(one, v, is_zero);
                    const v128_t y = wasm_f64x2_mul(v_param, log2_f64x2(v_safe));
                    if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(y), y_lim))) {
                        const v128_t pw = wasm_v128_bitselect(zero, exp2_f64x2(y), is_zero);
                        const v128_t res_f = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(pw, v_gain));
                        dst[i] = wasm_f32x4_extract_lane(res_f, 0);
                        dst[i + 1] = wasm_f32x4_extract_lane(res_f, 1);
                        continue;
                    }
                }
            } else if (transform == ExposureTransform::log) {
                if (!inv) {
                    const v128_t vp1 = wasm_f64x2_add(one, v);
                    if (wasm_i64x2_all_true(wasm_v128_and(wasm_f64x2_gt(vp1, lo_lim), wasm_f64x2_lt(vp1, hi_lim)))) {
                        const v128_t res_f = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(log2_f64x2(vp1), v_gain));
                        dst[i] = wasm_f32x4_extract_lane(res_f, 0);
                        dst[i + 1] = wasm_f32x4_extract_lane(res_f, 1);
                        continue;
                    }
                } else {
                    if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(v), y_lim))) {
                        const v128_t res_f = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(wasm_f64x2_sub(exp2_f64x2(v), one), v_gain));
                        dst[i] = wasm_f32x4_extract_lane(res_f, 0);
                        dst[i + 1] = wasm_f32x4_extract_lane(res_f, 1);
                        continue;
                    }
                }
            } else {
                const v128_t exponent = wasm_f64x2_mul(v_gain, wasm_f64x2_sub(v_param, v));
                if (wasm_i64x2_all_true(wasm_f64x2_lt(wasm_f64x2_abs(exponent), wasm_f64x2_splat(700.0)))) {
                    const v128_t corr = wasm_f64x2_div(one, wasm_f64x2_add(one, exp_f64x2(exponent)));
                    const v128_t res_f = wasm_f32x4_demote_f64x2_zero(inv ? wasm_f64x2_sub(one, corr) : corr);
                    dst[i] = wasm_f32x4_extract_lane(res_f, 0);
                    dst[i + 1] = wasm_f32x4_extract_lane(res_f, 1);
                    continue;
                }
            }
            dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
            dst[i + 1] = adjust_scalar_pixel(src[i + 1], transform, param, gain, inv);
        }
        if (local_neg) negative.store(true, std::memory_order_relaxed);
    });
    if (n & 1) {
        const std::size_t i = n - 1;
        if (src[i] < 0.0f) negative.store(true, std::memory_order_relaxed);
        dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
    }
#else
    slimcv::detail::partition(n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
        bool local_neg = false;
        for (std::size_t i = beg; i < end; ++i) {
            local_neg = local_neg || (src[i] < 0.0f);
            dst[i] = adjust_scalar_pixel(src[i], transform, param, gain, inv);
        }
        if (local_neg) negative.store(true, std::memory_order_relaxed);
    });
#endif
    validate_adjustment_input(negative);
}

struct F64IndexedItem {
    double val;
    std::uint32_t pos;
};

inline std::uint64_t double_sort_key(double d) {
    if (d == 0.0) d = 0.0;
    std::uint64_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    constexpr std::uint64_t sign64 = UINT64_C(1) << 63;
    return (bits & sign64) ? ~bits : (bits ^ sign64);
}

inline double value_from_double_key(std::uint64_t key) {
    constexpr std::uint64_t sign64 = UINT64_C(1) << 63;
    const std::uint64_t bits = (key & sign64) ? (key ^ sign64) : ~key;
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline double interp_segment(double q, double lower_q, double upper_q,
                             double lower_value, double upper_value, double slope) {
    double value = slope * (q - lower_q) + lower_value;
    if (std::isnan(value)) {
        value = slope * (q - upper_q) + upper_value;
        if (std::isnan(value) && lower_value == upper_value) {
            value = lower_value;
        }
    }
    return value;
}

template <typename Item, typename ValueFn>
void radix_sort_histogram_slice(Item* items, std::size_t count, ValueFn value_of,
                                std::vector<Item>& scratch) {
    if (count < 2) return;
    const std::uint64_t first_key = double_sort_key(value_of(items[0]));
    std::uint64_t previous_key = first_key;
    std::uint64_t diff_mask = 0;
    bool sorted = true;
    for (std::size_t i = 1; i < count; ++i) {
        const std::uint64_t key = double_sort_key(value_of(items[i]));
        diff_mask |= first_key ^ key;
        if (key < previous_key) sorted = false;
        previous_key = key;
    }
    if (sorted) return;

    scratch.resize(count);
    Item* input = items;
    Item* output = scratch.data();
    for (unsigned shift = 0; shift < 64; shift += 8) {
        if (((diff_mask >> shift) & 0xff) == 0) continue;
        const auto digit = [&](const Item& item) {
            return (double_sort_key(value_of(item)) >> shift) & 0xff;
        };
        std::array<std::size_t, 256> offsets{};
        for (std::size_t i = 0; i < count; ++i) {
            ++offsets[digit(input[i])];
        }
        std::size_t offset = 0;
        for (auto& bucket : offsets) {
            const std::size_t size = bucket;
            bucket = offset;
            offset += size;
        }
        for (std::size_t i = 0; i < count; ++i) {
            output[offsets[digit(input[i])]++] = input[i];
        }
        std::swap(input, output);
    }
    if (input != items) std::copy(input, input + count, items);
}

template <typename Item, typename ValueFn>
void bucket_sort_items(std::vector<Item>& items, ValueFn value_of) {
    if (items.size() < 2) return;
    constexpr std::size_t kBuckets = 1024;
    const auto less = [&](const Item& a, const Item& b) { return value_of(a) < value_of(b); };
    const auto bounds = std::minmax_element(items.begin(), items.end(), less);
    const double vmin = value_of(*bounds.first);
    const double vmax = value_of(*bounds.second);
    if (vmin == vmax) return;

    const double range = vmax - vmin;
    std::vector<Item> scratch;
    if (!std::isfinite(range)) {
        radix_sort_histogram_slice(items.data(), items.size(), value_of, scratch);
        return;
    }
    if (items.size() < 256) {
        if (!std::is_sorted(items.begin(), items.end(), less)) {
            std::sort(items.begin(), items.end(), less);
        }
        return;
    }

    const double scale = static_cast<double>(kBuckets) / range;
    const bool finite_scale = std::isfinite(scale);
    const auto bucket_index = [&](const Item& item) {
        const double delta = value_of(item) - vmin;
        const double scaled = finite_scale ? delta * scale
                                           : (delta / range) * static_cast<double>(kBuckets);
        return static_cast<std::size_t>(
            std::max(0.0, std::min(scaled, static_cast<double>(kBuckets - 1))));
    };
    std::array<std::size_t, kBuckets> counts{};
    for (const auto& item : items) {
        ++counts[bucket_index(item)];
    }
    std::array<std::size_t, kBuckets> write_pos{};
    for (std::size_t b = 1; b < kBuckets; ++b) {
        write_pos[b] = write_pos[b - 1] + counts[b - 1];
    }
    std::vector<Item> sorted(items.size());
    for (const auto& item : items) {
        sorted[write_pos[bucket_index(item)]++] = item;
    }
    for (std::size_t b = 0; b < kBuckets; ++b) {
        const std::size_t count = counts[b];
        if (count < 2) continue;
        Item* begin = sorted.data() + (write_pos[b] - count);
        if (count > 1024) {
            radix_sort_histogram_slice(begin, count, value_of, scratch);
        } else if (!std::is_sorted(begin, begin + count, less)) {
            std::sort(begin, begin + count, less);
        }
    }
    items.swap(sorted);
}

void bucket_sort_doubles(std::vector<double>& vals) {
    bucket_sort_items(vals, [](double value) { return value; });
}

constexpr std::size_t kF64HistogramSlots = 8192;
constexpr std::size_t kF64HistogramUniqueLimit = 4096;

struct F64HistogramSlot {
    std::uint64_t key = 0;
    std::uint32_t count = 0;
};

struct F64HistogramEntry {
    std::uint64_t key;
    std::uint32_t count;
    std::uint16_t slot;
};

enum class F64HashResult { complete, use_sort, nonfinite };

inline std::size_t f64_histogram_hash_slot(std::uint64_t key, std::size_t mask) {
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    return static_cast<std::size_t>(key ^ (key >> 31)) & mask;
}

std::size_t find_f64_histogram_slot(const F64HistogramSlot* table, std::size_t mask,
                                    std::uint64_t key) {
    std::size_t slot = f64_histogram_hash_slot(key, mask);
    while (table[slot].count != 0 && table[slot].key != key) {
        slot = (slot + 1) & mask;
    }
    return slot;
}

F64HashResult count_f64_histogram(const double* data, std::size_t count, std::size_t stride,
                                  std::vector<F64HistogramEntry>& entries,
                                  std::vector<std::uint16_t>* slots) {
    if (count < kF64HistogramUniqueLimit) return F64HashResult::use_sort;

    constexpr std::size_t kSampleCount = 256;
    std::array<F64HistogramSlot, 512> sample{};
    std::size_t unique = 0;
    for (std::size_t i = 0; i < kSampleCount; ++i) {
        const std::size_t index = i * (count / kSampleCount) + i * (count % kSampleCount) / kSampleCount;
        const double value = data[index * stride];
        if (!std::isfinite(value)) return F64HashResult::nonfinite;
        const std::uint64_t key = double_sort_key(value);
        auto& entry = sample[find_f64_histogram_slot(sample.data(), sample.size() - 1, key)];
        if (entry.count == 0) {
            entry = {key, 1};
            if (++unique > 200) return F64HashResult::use_sort;
        }
    }

    std::vector<F64HistogramSlot> table(kF64HistogramSlots);
    std::vector<std::uint16_t> candidate_slots;
    if (slots) candidate_slots.resize(count);
    unique = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double value = data[i * stride];
        if (!std::isfinite(value)) return F64HashResult::nonfinite;
        const std::uint64_t key = double_sort_key(value);
        const std::size_t slot = find_f64_histogram_slot(table.data(), table.size() - 1, key);
        auto& entry = table[slot];
        if (entry.count == 0) {
            if (++unique == kF64HistogramUniqueLimit) return F64HashResult::use_sort;
            entry.key = key;
        }
        ++entry.count;
        if (slots) candidate_slots[i] = static_cast<std::uint16_t>(slot);
    }

    entries.reserve(unique);
    for (std::size_t slot = 0; slot < table.size(); ++slot) {
        const auto& entry = table[slot];
        if (entry.count != 0) {
            entries.push_back({entry.key, entry.count, static_cast<std::uint16_t>(slot)});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const F64HistogramEntry& a, const F64HistogramEntry& b) {
        return a.key < b.key;
    });
    if (slots) slots->swap(candidate_slots);
    return F64HashResult::complete;
}

bool match_histograms_f64_fast(const double* src, const double* ref, double* out,
                               std::size_t src_count, std::size_t ref_count, std::size_t channels) {
    if (src_count > 0xffffffffULL || ref_count > 0xffffffffULL) return false;
    if (channels == 0) return true;
    if (ref_count == 0) return false;
    const bool same_input = src == ref && src_count == ref_count;
    const int threads = slimcv::get_num_threads();

    for (std::size_t ch = 0; ch < channels; ++ch) {
        std::vector<F64IndexedItem> src_items;
        std::vector<double> ref_vals;
        std::vector<F64HistogramEntry> src_histogram;
        std::vector<F64HistogramEntry> ref_histogram;
        std::vector<std::uint16_t> src_slots;

        const auto prepare_source = [&]() {
            const auto result = count_f64_histogram(
                src_count == 0 ? src : src + ch, src_count, channels, src_histogram, &src_slots);
            if (result != F64HashResult::use_sort) return result == F64HashResult::complete;

            src_items.resize(src_count);
            for (std::size_t i = 0; i < src_count; ++i) {
                const double value = src[i * channels + ch];
                if (!std::isfinite(value)) return false;
                src_items[i] = {value, static_cast<std::uint32_t>(i)};
            }
            bucket_sort_items(src_items, [](const F64IndexedItem& item) { return item.val; });
            return true;
        };
        const auto prepare_reference = [&]() {
            const auto result = count_f64_histogram(
                ref + ch, ref_count, channels, ref_histogram, nullptr);
            if (result != F64HashResult::use_sort) return result == F64HashResult::complete;

            ref_vals.resize(ref_count);
            for (std::size_t i = 0; i < ref_count; ++i) {
                const double value = ref[i * channels + ch];
                if (!std::isfinite(value)) return false;
                ref_vals[i] = value;
            }
            bucket_sort_doubles(ref_vals);
            return true;
        };

        if (!same_input && threads >= 2 && std::min(src_count, ref_count) >= 4096) {
            bool source_valid = false;
            bool reference_valid = false;
            slimcv::detail::partition(std::size_t{2}, 2, [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t task = beg; task < end; ++task) {
                    if (task == 0) {
                        source_valid = prepare_source();
                    } else {
                        reference_valid = prepare_reference();
                    }
                }
            });
            if (!source_valid || !reference_valid) return false;
        } else {
            if (!prepare_source() || (!same_input && !prepare_reference())) return false;
        }

        const auto& reference_histogram = same_input ? src_histogram : ref_histogram;
        std::size_t r_end = 0;
        std::size_t r_group = 0;
        const auto next_ref_group = [&]() -> std::pair<std::size_t, double> {
            if (!reference_histogram.empty()) {
                const auto& entry = reference_histogram[r_group++];
                r_end += entry.count;
                return {r_end, value_from_double_key(entry.key)};
            }

            // With shared input, both quantile cursors use the same sorted source runs.
            if (same_input) {
                const double value = src_items[r_end++].val;
                while (r_end < ref_count && src_items[r_end].val == value) ++r_end;
                return {r_end, value};
            }
            const double value = ref_vals[r_end++];
            while (r_end < ref_count && ref_vals[r_end] == value) ++r_end;
            return {r_end, value};
        };

        const auto first_group = next_ref_group();
        std::size_t end_idx = first_group.first;
        const double first_value = first_group.second;
        const double first_q = static_cast<double>(end_idx) / static_cast<double>(ref_count);
        double lower_q = first_q, upper_q = first_q;
        double lower_value = first_value, upper_value = first_value, slope = 0.0;
        bool has_upper = (end_idx < ref_count);
        bool slope_ready = false;
        const auto advance_upper = [&]() {
            const auto group = next_ref_group();
            end_idx = group.first;
            upper_value = group.second;
            upper_q = static_cast<double>(end_idx) / static_cast<double>(ref_count);
        };
        if (has_upper) advance_upper();

        const auto map_quantile = [&](std::size_t cumulative_count) {
            const double q = static_cast<double>(cumulative_count) / static_cast<double>(src_count);
            while (has_upper && q >= upper_q) {
                lower_q = upper_q;
                lower_value = upper_value;
                has_upper = (end_idx < ref_count);
                if (has_upper) advance_upper();
                slope_ready = false;
            }
            if (q <= first_q) return first_value;
            if (!has_upper || q == lower_q) return lower_value;
            if (!slope_ready) {
                slope = (upper_value - lower_value) / (upper_q - lower_q);
                slope_ready = true;
            }
            return interp_segment(q, lower_q, upper_q, lower_value, upper_value, slope);
        };

        if (!src_histogram.empty()) {
            std::vector<double> slot_mapped(kF64HistogramSlots);
            std::size_t cumulative_count = 0;
            for (const auto& entry : src_histogram) {
                cumulative_count += entry.count;
                slot_mapped[entry.slot] = map_quantile(cumulative_count);
            }
            for (std::size_t i = 0; i < src_count; ++i) {
                out[i * channels + ch] = slot_mapped[src_slots[i]];
            }
        } else {
            for (std::size_t beg = 0; beg < src_count;) {
                std::size_t end = beg + 1;
                const double value = src_items[beg].val;
                while (end < src_count && src_items[end].val == value) ++end;
                const double mapped_value = map_quantile(end);
                if (channels == 1) {
                    for (std::size_t k = beg; k < end; ++k) {
                        out[src_items[k].pos] = mapped_value;
                    }
                } else {
                    for (std::size_t k = beg; k < end; ++k) {
                        out[static_cast<std::size_t>(src_items[k].pos) * channels + ch] = mapped_value;
                    }
                }
                beg = end;
            }
        }
    }
    return true;
}

template <typename OutT>
void match_histograms_u8_fast(const std::uint8_t* src, const std::uint8_t* ref, OutT* out,
                              std::size_t src_count, std::size_t ref_count, std::size_t channels) {
    const int threads = (std::max(src_count, ref_count) >= 65536) ? slimcv::get_num_threads() : 1;
    for (std::size_t ch = 0; ch < channels; ++ch) {
        std::array<std::size_t, 256> shist{};
        std::array<std::size_t, 256> rhist{};
        if (channels == 1) {
            std::array<std::uint32_t, 256> l0{}, l1{}, l2{}, l3{};
            std::size_t i = 0;
            for (; i + 4 <= src_count; i += 4) {
                ++l0[src[i]];
                ++l1[src[i + 1]];
                ++l2[src[i + 2]];
                ++l3[src[i + 3]];
            }
            for (; i < src_count; ++i) ++l0[src[i]];
            for (std::size_t b = 0; b < 256; ++b) {
                shist[b] = static_cast<std::size_t>(l0[b]) + l1[b] + l2[b] + l3[b];
            }
            for (std::size_t j = 0; j < ref_count; ++j) ++rhist[ref[j]];
        } else {
            for (std::size_t i = 0; i < src_count; ++i) ++shist[src[i * channels + ch]];
            for (std::size_t j = 0; j < ref_count; ++j) ++rhist[ref[j * channels + ch]];
        }

        std::size_t r_bin = 0;
        std::size_t r_end = 0;
        auto next_r = [&]() -> std::pair<std::size_t, double> {
            while (r_bin < 256 && rhist[r_bin] == 0) ++r_bin;
            r_end += rhist[r_bin];
            const double val = static_cast<double>(r_bin);
            ++r_bin;
            return {r_end, val};
        };

        auto [end_idx, first_value] = next_r();
        const double first_q = static_cast<double>(end_idx) / static_cast<double>(ref_count);
        double lower_q = first_q, upper_q = first_q;
        double lower_value = first_value, upper_value = first_value, slope = 0.0;
        bool has_upper = (end_idx < ref_count);
        bool slope_ready = false;
        if (has_upper) {
            const auto g = next_r();
            end_idx = g.first;
            upper_value = g.second;
            upper_q = static_cast<double>(end_idx) / static_cast<double>(ref_count);
        }

        std::array<OutT, 256> lut{};
        std::size_t s_running = 0;
        for (std::size_t b = 0; b < 256; ++b) {
            if (shist[b] == 0) continue;
            s_running += shist[b];
            const double q = static_cast<double>(s_running) / static_cast<double>(src_count);
            while (has_upper && q >= upper_q) {
                lower_q = upper_q;
                lower_value = upper_value;
                has_upper = (end_idx < ref_count);
                if (has_upper) {
                    const auto g = next_r();
                    end_idx = g.first;
                    upper_value = g.second;
                    upper_q = static_cast<double>(end_idx) / static_cast<double>(ref_count);
                }
                slope_ready = false;
            }
            double mv;
            if (q <= first_q) mv = first_value;
            else if (!has_upper || q == lower_q) mv = lower_value;
            else {
                if (!slope_ready) {
                    slope = (upper_value - lower_value) / (upper_q - lower_q);
                    slope_ready = true;
                }
                mv = interp_segment(q, lower_q, upper_q, lower_value, upper_value, slope);
            }
            if constexpr (std::is_same_v<OutT, std::uint8_t>) {
                lut[b] = static_cast<std::uint8_t>(static_cast<std::int32_t>(mv));
            } else {
                lut[b] = static_cast<OutT>(mv);
            }
        }

        slimcv::detail::partition(src_count, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
            if (channels == 1) {
                std::size_t i = beg;
                for (; i + 4 <= end; i += 4) {
                    out[i] = lut[src[i]];
                    out[i + 1] = lut[src[i + 1]];
                    out[i + 2] = lut[src[i + 2]];
                    out[i + 3] = lut[src[i + 3]];
                }
                for (; i < end; ++i) out[i] = lut[src[i]];
            } else {
                for (std::size_t i = beg; i < end; ++i) {
                    out[i * channels + ch] = lut[src[i * channels + ch]];
                }
            }
        });
    }
}

} // namespace

WasmArray adjust(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                 int op_id, double param, double gain, bool inv) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (op_id < 0 || op_id > 2) {
        throw std::invalid_argument("unknown exposure transform");
    }
    const auto transform = static_cast<ExposureTransform>(op_id);
    if (!std::isfinite(param) || !std::isfinite(gain) || gain < 0.0 ||
        (transform == ExposureTransform::gamma && param < 0.0)) {
        throw std::invalid_argument("transform parameters must be finite, with nonnegative gamma and gain");
    }
    if (view.n == 0) {
        return WasmArray(view.dtype, view.shape);
    }
    if (view.dtype == WasmDType::UInt8 && !(transform == ExposureTransform::log && gain > 1.0)) {
        WasmArray out(WasmDType::UInt8, view.shape);
        if (view.n >= 65536 && slimcv::get_num_threads() > 1) {
            std::array<std::uint8_t, 256> lut{};
            std::array<std::uint8_t, 256> ramp{};
            for (std::size_t i = 0; i < 256; ++i) ramp[i] = static_cast<std::uint8_t>(i);
            slimcv::exposure_into(ramp.data(), lut.data(), 256, 1, transform, param, gain, inv);
            const auto* src = view.as_typed<std::uint8_t>();
            auto* dst = out.mut_ptr<std::uint8_t>();
            slimcv::detail::partition(view.n, slimcv::get_num_threads(), [&](std::size_t beg, std::size_t end, std::size_t) {
                std::size_t i = beg;
                for (; i + 4 <= end; i += 4) {
                    dst[i] = lut[src[i]];
                    dst[i + 1] = lut[src[i + 1]];
                    dst[i + 2] = lut[src[i + 2]];
                    dst[i + 3] = lut[src[i + 3]];
                }
                for (; i < end; ++i) dst[i] = lut[src[i]];
            });
        } else {
            slimcv::exposure_into(view.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(),
                                     view.n, 1, transform, param, gain, inv);
        }
        return out;
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Float32, view.shape);
        adjust_f32_fast(view.as_typed<float>(), out.mut_ptr<float>(), view.n, transform, param, gain, inv);
        return out;
    }
    if (view.dtype == WasmDType::Float64) {
        WasmArray out(WasmDType::Float64, view.shape);
        adjust_f64_fast(view.as_typed<double>(), out.mut_ptr<double>(), view.n, transform, param, gain, inv);
        return out;
    }

    // Other integer/bool types or uint8 log with gain > 1: normalize to [0, 1] float64,
    // apply exposure in-place, then convert back to input dtype.
    WasmArray f64(WasmDType::Float64, view.shape);
    slimcv::convert_into(view.ptr, f64.bytes.data(), view.n, to_pixel_type(view.dtype), PixelType::float64);
    adjust_f64_fast(f64.ptr<double>(), f64.mut_ptr<double>(), view.n, transform, param, gain, inv);
    if (view.dtype == WasmDType::UInt8) {
        WasmArray out_u8(WasmDType::UInt8, view.shape);
        const double* src = f64.ptr<double>();
        auto* dst = out_u8.mut_ptr<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            dst[i] = static_cast<std::uint8_t>(std::clamp(std::nearbyint(src[i] * 255.0), 0.0, 255.0));
        }
        return out_u8;
    }
    WasmArray out(view.dtype, view.shape);
    slimcv::convert_into(f64.bytes.data(), out.bytes.data(), view.n,
                            PixelType::float64, to_pixel_type(view.dtype));
    return out;
}

std::vector<double> intensity_bounds_js(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.n == 0) {
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    }
    std::pair<double, double> r;
    switch (view.dtype) {
        case WasmDType::UInt8: r = slimcv::intensity_bounds(view.as_typed<std::uint8_t>(), view.n, 1); break;
        case WasmDType::Float32: r = slimcv::intensity_bounds(view.as_typed<float>(), view.n, 1); break;
        case WasmDType::Float64: r = slimcv::intensity_bounds(view.as_typed<double>(), view.n, 1); break;
        case WasmDType::Bool: r = raw_minmax(view.as_typed<std::uint8_t>(), view.n); break;
        case WasmDType::Int8: r = raw_minmax(view.as_typed<std::int8_t>(), view.n); break;
        case WasmDType::UInt16: r = raw_minmax(view.as_typed<std::uint16_t>(), view.n); break;
        case WasmDType::Int16: r = raw_minmax(view.as_typed<std::int16_t>(), view.n); break;
        case WasmDType::UInt32: r = raw_minmax(view.as_typed<std::uint32_t>(), view.n); break;
        case WasmDType::Int32: r = raw_minmax(view.as_typed<std::int32_t>(), view.n); break;
        case WasmDType::UInt64: r = raw_minmax(view.as_typed<std::uint64_t>(), view.n); break;
        case WasmDType::Int64: r = raw_minmax(view.as_typed<std::int64_t>(), view.n); break;
        default: throw std::invalid_argument("Unsupported dtype for intensity_bounds");
    }
    return {r.first, r.second};
}

WasmArray rescale_intensity(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                            double imin, double imax, double omin, double omax, bool float_output) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    const WasmDType target_dt = (float_output && view.dtype != WasmDType::Float32 && view.dtype != WasmDType::Float64)
        ? WasmDType::Float64 : view.dtype;
    if (view.n == 0) {
        return WasmArray(target_dt, view.shape);
    }
    if (view.dtype == WasmDType::UInt8) {
        if (float_output) {
            WasmArray out(WasmDType::Float64, view.shape);
            slimcv::rescale_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(),
                                    view.n, 1, imin, imax, omin, omax);
            return out;
        }
        WasmArray out(WasmDType::UInt8, view.shape);
        slimcv::rescale_into(view.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(),
                                view.n, 1, imin, imax, omin, omax);
        return out;
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Float32, view.shape);
        slimcv::rescale_into(view.as_typed<float>(), out.mut_ptr<float>(),
                                view.n, 1, imin, imax, omin, omax);
        return out;
    }
    if (view.dtype == WasmDType::Float64) {
        WasmArray out(WasmDType::Float64, view.shape);
        slimcv::rescale_into(view.as_typed<double>(), out.mut_ptr<double>(),
                                view.n, 1, imin, imax, omin, omax);
        return out;
    }
    const auto f64 = view_as_const<double>(view);
    WasmArray out_f64(WasmDType::Float64, view.shape);
    slimcv::rescale_into(f64.data(), out_f64.mut_ptr<double>(), view.n, 1, imin, imax, omin, omax);
    if (target_dt == WasmDType::Float64) {
        return out_f64;
    }
    return convert_to_dtype(out_f64.ptr<double>(), view.n, view.shape, target_dt);
}

std::vector<WasmArray> histogram(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                                 int nbins, bool full_range, bool normalize, bool cumulative,
                                 bool has_explicit_range, double range_min, double range_max) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.n == 0) {
        throw std::invalid_argument("image must be nonempty");
    }
    if (nbins <= 0) {
        throw std::invalid_argument("nbins must be positive");
    }
    if (view.dtype == WasmDType::UInt8 && !has_explicit_range) {
        const auto counts = slimcv::histogram_u8(view.as_typed<std::uint8_t>(), view.n, 1);
        std::size_t first = 0, last = 255;
        if (!full_range) {
            while (first < 255 && counts[first] == 0) ++first;
            while (last > first && counts[last] == 0) --last;
        }
        const std::size_t bins = last - first + 1;
        WasmArray centers = WasmArray::create<std::int32_t>({bins});
        for (std::size_t i = first; i <= last; ++i) {
            centers.mut_ptr<std::int32_t>()[i - first] = static_cast<std::int32_t>(i);
        }
        if (normalize || cumulative) {
            WasmArray values = WasmArray::create<double>({bins});
            std::uint64_t total = 0;
            for (std::size_t i = first; i <= last; ++i) {
                total += counts[i];
                values.mut_ptr<double>()[i - first] =
                    static_cast<double>(cumulative ? total : counts[i]) / static_cast<double>(view.n);
            }
            return {std::move(values), std::move(centers)};
        }
        WasmArray values = WasmArray::create<std::int32_t>({bins});
        for (std::size_t i = first; i <= last; ++i) {
            values.mut_ptr<std::int32_t>()[i - first] = static_cast<std::int32_t>(counts[i]);
        }
        return {std::move(values), std::move(centers)};
    }

    // General numeric path via slimcv::histogram_edges
    const std::size_t bins = static_cast<std::size_t>(nbins);
    double lo = range_min, hi = range_max;
    if (!has_explicit_range) {
        if (full_range) {
            const auto b = slimcv::wasm::real_dtype_bounds(view.dtype);
            lo = b.first;
            hi = b.second;
        } else {
            const auto mm = intensity_bounds_js(ptr, dtype_code, shape_js);
            lo = mm[0];
            hi = mm[1];
        }
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        throw std::invalid_argument("histogram range must be finite");
    }
    if (lo == hi) {
        lo -= 0.5;
        hi += 0.5;
    }

    std::vector<std::uint64_t> counts;
    WasmArray centers = WasmArray::create<double>({bins});
    if (view.dtype == WasmDType::Float32) {
        std::vector<float> edges(bins + 1);
        for (std::size_t i = 0; i <= bins; ++i) {
            edges[i] = static_cast<float>(lo + (hi - lo) * (static_cast<double>(i) / static_cast<double>(bins)));
        }
        counts = slimcv::histogram_edges(view.as_typed<float>(), view.n, edges.data(), bins);
        for (std::size_t i = 0; i < bins; ++i) {
            centers.mut_ptr<double>()[i] = 0.5 * (static_cast<double>(edges[i]) + static_cast<double>(edges[i + 1]));
        }
    } else {
        std::vector<double> edges(bins + 1);
        for (std::size_t i = 0; i <= bins; ++i) {
            edges[i] = lo + (hi - lo) * (static_cast<double>(i) / static_cast<double>(bins));
        }
        const auto f64 = view_as_const<double>(view);
        counts = slimcv::histogram_edges(f64.data(), view.n, edges.data(), bins);
        for (std::size_t i = 0; i < bins; ++i) {
            centers.mut_ptr<double>()[i] = 0.5 * (edges[i] + edges[i + 1]);
        }
    }

    if (normalize || cumulative) {
        WasmArray values = WasmArray::create<double>({bins});
        std::uint64_t total_all = 0;
        for (auto c : counts) total_all += c;
        const double denom = total_all > 0 ? static_cast<double>(total_all) : 1.0;
        std::uint64_t running = 0;
        for (std::size_t i = 0; i < bins; ++i) {
            running += counts[i];
            values.mut_ptr<double>()[i] = static_cast<double>(cumulative ? running : counts[i]) / denom;
        }
        return {std::move(values), std::move(centers)};
    }

    WasmArray values = WasmArray::create<std::int32_t>({bins});
    for (std::size_t i = 0; i < bins; ++i) {
        values.mut_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(counts[i]);
    }
    return {std::move(values), std::move(centers)};
}

WasmArray equalize_hist(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                        int nbins,
                        std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.n == 0) {
        return WasmArray(WasmDType::Float64, view.shape);
    }
    const bool has_mask = (mask_dt >= 0);
    if (!has_mask && view.dtype == WasmDType::UInt8) {
        WasmArray out(WasmDType::Float64, view.shape);
        slimcv::equalize_hist_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), view.n, 1);
        return out;
    }

    const auto f64 = view_as_const<double>(view);
    std::vector<double> masked;
    const double* hist_src = f64.data();
    std::size_t hist_n = view.n;
    if (has_mask) {
        auto mview = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mview.shape != view.shape) {
            throw std::invalid_argument("mask shape must match image shape");
        }
        masked.reserve(view.n);
        if (mview.dtype == WasmDType::Bool || mview.dtype == WasmDType::UInt8) {
            const auto* mbytes = mview.as_typed<std::uint8_t>();
            for (std::size_t i = 0; i < view.n; ++i) {
                if (mbytes[i] != 0) masked.push_back(f64[i]);
            }
        } else {
            const auto mbool = view_as_const<std::uint8_t>(mview);
            for (std::size_t i = 0; i < view.n; ++i) {
                if (mbool[i] != 0) masked.push_back(f64[i]);
            }
        }
        if (masked.empty()) {
            throw std::invalid_argument("equalize_hist mask selects zero pixels");
        }
        hist_src = masked.data();
        hist_n = masked.size();
    }

    const std::size_t bins = static_cast<std::size_t>(std::max(1, nbins));
    auto mm = std::minmax_element(hist_src, hist_src + hist_n);
    double lo = *mm.first;
    double hi = *mm.second;
    if (lo == hi) {
        lo -= 0.5;
        hi += 0.5;
    }
    std::vector<double> edges(bins + 1), centers(bins);
    for (std::size_t i = 0; i <= bins; ++i) {
        edges[i] = lo + (hi - lo) * (static_cast<double>(i) / static_cast<double>(bins));
    }
    for (std::size_t i = 0; i < bins; ++i) {
        centers[i] = 0.5 * (edges[i] + edges[i + 1]);
    }
    const auto counts = slimcv::histogram_edges(hist_src, hist_n, edges.data(), bins);
    std::vector<double> cdf(bins);
    std::uint64_t running = 0;
    for (std::size_t i = 0; i < bins; ++i) {
        running += counts[i];
        cdf[i] = static_cast<double>(running) / static_cast<double>(hist_n);
    }

    WasmArray out(WasmDType::Float64, view.shape);
    double* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < view.n; ++i) {
        dst[i] = interp_scalar(f64[i], centers.data(), cdf.data(), bins);
    }
    return out;
}

WasmArray clahe(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                const std::vector<double>& kernel_js, double clip_limit, int nbins) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty() || view.shape.size() > 8) {
        throw std::invalid_argument("equalize_adapthist supports 1..8 dimensions");
    }
    if (view.n == 0) {
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    }
    if (nbins < 1 || nbins > 65536) {
        throw std::invalid_argument("nbins must be in [1, 65536]");
    }
    std::vector<std::size_t> kernel;
    kernel.reserve(kernel_js.size());
    std::size_t elements = 1;
    for (double kv : kernel_js) {
        if (kv <= 0) {
            throw std::invalid_argument("kernel_size entries must be positive");
        }
        const std::size_t k = static_cast<std::size_t>(kv);
        kernel.push_back(k);
        elements *= k;
    }
    if (kernel.size() != view.shape.size()) {
        throw std::invalid_argument("kernel_size length must match image dimensions");
    }

    WasmArray u16(WasmDType::UInt16, view.shape);
    if (view.dtype == WasmDType::UInt16) {
        std::memcpy(u16.bytes.data(), view.ptr, view.n * sizeof(std::uint16_t));
    } else {
        slimcv::convert_into(view.ptr, u16.bytes.data(), view.n,
                                to_pixel_type(view.dtype), PixelType::uint16);
    }

    const std::size_t limit = (clip_limit > 0.0)
        ? std::min(std::max<std::size_t>(static_cast<std::size_t>(clip_limit * static_cast<double>(elements)), 1), elements)
        : elements;
    const bool single = (view.dtype == WasmDType::Float32);
    WasmArray out(single ? WasmDType::Float32 : WasmDType::Float64, view.shape);
    slimcv::clahe_into(u16.ptr<std::uint16_t>(), out.bytes.data(), single,
                          view.shape, kernel, limit, static_cast<std::size_t>(nbins));
    return out;
}

bool is_low_contrast(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                     double fraction_threshold, double lower_percentile, double upper_percentile) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (lower_percentile < 0.0 || lower_percentile > 100.0 ||
        upper_percentile < 0.0 || upper_percentile > 100.0) {
        throw std::invalid_argument("Percentiles must be in the range [0, 100]");
    }
    if (view.n == 0) {
        if (view.dtype == WasmDType::Bool) return true;
        throw std::invalid_argument("cannot compute percentiles of empty array");
    }
    if (view.dtype == WasmDType::Bool) {
        const auto cv = make_contrast_view(view.ptr, view.dtype, view.shape);
        return slimcv::contrast_boolean_constant(cv);
    }

    // If 3D RGB/RGBA image, convert to grayscale just like skimage.exposure.is_low_contrast.
    WasmArray gray_buf;
    const void* active_ptr = view.ptr;
    WasmDType active_dt = view.dtype;
    std::vector<std::size_t> active_shape = view.shape;
    std::size_t active_n = view.n;

    if (view.shape.size() == 3 && (view.shape[2] == 3 || view.shape[2] == 4)) {
        const std::size_t pixels = view.shape[0] * view.shape[1];
        if (view.shape[2] == 4) {
            const WasmDType rgb_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
            WasmArray rgb(rgb_dt, {view.shape[0], view.shape[1], 3});
            const double bg[3] = {1.0, 1.0, 1.0};
            const std::ptrdiff_t off = 0;
            const std::size_t ib = dtype_size(view.dtype);
            slimcv::rgba2rgb_rows_into(view.ptr, rgb.bytes.data(), 1, pixels, to_pixel_type(view.dtype),
                                          bg, &off, static_cast<std::ptrdiff_t>(4 * ib), static_cast<std::ptrdiff_t>(ib));
            gray_buf = WasmArray(rgb_dt, {view.shape[0], view.shape[1]});
            if (rgb_dt == WasmDType::Float32) {
                slimcv::rgb2gray_into(rgb.ptr<float>(), gray_buf.mut_ptr<float>(), pixels, 1);
            } else {
                slimcv::rgb2gray_into(rgb.ptr<double>(), gray_buf.mut_ptr<double>(), pixels, 1);
            }
            active_dt = rgb_dt;
        } else {
            const WasmDType gray_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
            gray_buf = WasmArray(gray_dt, {view.shape[0], view.shape[1]});
            if (view.dtype == WasmDType::UInt8) {
                slimcv::rgb2gray_into(view.as_typed<std::uint8_t>(), gray_buf.mut_ptr<double>(), pixels, 1);
            } else if (view.dtype == WasmDType::Float32) {
                slimcv::rgb2gray_into(view.as_typed<float>(), gray_buf.mut_ptr<float>(), pixels, 1);
            } else if (view.dtype == WasmDType::Float64) {
                slimcv::rgb2gray_into(view.as_typed<double>(), gray_buf.mut_ptr<double>(), pixels, 1);
            } else {
                WasmArray rgb_f64(WasmDType::Float64, view.shape);
                slimcv::convert_into(view.ptr, rgb_f64.bytes.data(), view.n, to_pixel_type(view.dtype), PixelType::float64);
                slimcv::rgb2gray_into(rgb_f64.ptr<double>(), gray_buf.mut_ptr<double>(), pixels, 1);
            }
            active_dt = gray_dt;
        }
        active_ptr = gray_buf.bytes.data();
        active_shape = {view.shape[0], view.shape[1]};
        active_n = pixels;
    }

    const auto limits = slimcv::wasm::real_dtype_bounds(active_dt);
    const std::array<double, 2> ranks{
        std::min(static_cast<double>(active_n - 1) * (lower_percentile / 100.0), static_cast<double>(active_n - 1)),
        std::min(static_cast<double>(active_n - 1) * (upper_percentile / 100.0), static_cast<double>(active_n - 1))
    };
    std::array<double, 2> vals{};
    const auto cv = make_contrast_view(active_ptr, active_dt, active_shape);
    if (!slimcv::contrast_percentiles(cv, ranks, vals)) {
        return false;
    }
    const double span = vals[1] - vals[0];
    const double ratio = span / (limits.second - limits.first);
    return ratio < fraction_threshold;
}

WasmArray match_histograms(std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
                           std::uintptr_t ref_ptr, int ref_dt, const std::vector<double>& ref_sh,
                           bool multichannel) {
    auto sview = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    auto rview = WasmInputView::from_wasm_heap(ref_ptr, ref_dt, ref_sh);
    if (sview.shape.size() != rview.shape.size()) {
        throw std::invalid_argument("Image and reference must have the same number of channels.");
    }
    if (multichannel && (sview.shape.empty() || sview.shape.back() != rview.shape.back())) {
        throw std::invalid_argument("Number of channels in the input image and reference image must match!");
    }
    const std::size_t channels = multichannel ? sview.shape.back() : 1;
    const WasmDType out_dt = (sview.dtype == WasmDType::Float32) ? WasmDType::Float32
                           : (sview.dtype == WasmDType::Float64) ? WasmDType::Float64
                           : (multichannel ? sview.dtype : WasmDType::Float64);
    WasmArray out(out_dt, sview.shape);
    if (sview.n == 0 || channels == 0) {
        return out;
    }
    const std::size_t src_count = sview.n / channels;
    const std::size_t ref_count = rview.n / channels;
    if (ref_count > 0 && sview.dtype == WasmDType::Float64 && rview.dtype == WasmDType::Float64) {
        if (match_histograms_f64_fast(sview.as_typed<double>(), rview.as_typed<double>(),
                                      out.mut_ptr<double>(), src_count, ref_count, channels)) {
            return out;
        }
    } else if (ref_count > 0 && sview.dtype == WasmDType::UInt8 && rview.dtype == WasmDType::UInt8) {
        if (out_dt == WasmDType::Float64) {
            match_histograms_u8_fast(sview.as_typed<std::uint8_t>(), rview.as_typed<std::uint8_t>(),
                                     out.mut_ptr<double>(), src_count, ref_count, channels);
            return out;
        }
        if (out_dt == WasmDType::UInt8) {
            match_histograms_u8_fast(sview.as_typed<std::uint8_t>(), rview.as_typed<std::uint8_t>(),
                                     out.mut_ptr<std::uint8_t>(), src_count, ref_count, channels);
            return out;
        }
    }
    std::vector<unsigned> flags(channels, 0);
    slimcv::match_histograms_into(
        sview.ptr, rview.ptr, out.bytes.data(),
        src_count, ref_count, channels,
        to_pixel_type(sview.dtype), to_pixel_type(rview.dtype), to_pixel_type(out_dt),
        is_unsigned_dtype(sview.dtype), false, false, flags.data());
    return out;
}

} // namespace slimcv::wasm::exposure

namespace slimcv::wasm::capi_detail {

int adjust_gamma_f64_raw(const double* src, std::size_t n, double gamma, double gain, double* dst) {
    if (!std::isfinite(gamma) || !std::isfinite(gain) || gamma < 0.0 || gain < 0.0) {
        return -2;
    }
    try {
        slimcv::wasm::exposure::adjust_f64_fast(
            src, dst, n, slimcv::ExposureTransform::gamma, gamma, gain, false);
        return 0;
    } catch (...) {
        return -2;
    }
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_exposure) {
    using namespace emscripten;
    using namespace slimcv::wasm::exposure;

    function("exposure_adjust", &adjust);
    function("exposure_intensity_bounds", &intensity_bounds_js);
    function("exposure_rescale_intensity", &rescale_intensity);
    function("exposure_histogram", &histogram);
    function("exposure_equalize_hist", &equalize_hist);
    function("exposure_clahe", &clahe);
    function("exposure_is_low_contrast", &is_low_contrast);
    function("exposure_match_histograms", &match_histograms);
}
