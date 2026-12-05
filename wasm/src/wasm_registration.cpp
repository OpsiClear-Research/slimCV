#include "wasm_ndarray.hpp"
#include "execution.hpp"
#include "resample_detail.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/phase_cross_correlation.hpp"
#include "slimcv/registration_flows.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::registration {

struct RegistrationPhaseResult {
    WasmArray shift;
    double error = 0.0;
    double phasediff = 0.0;
};

namespace {

template <class T>
constexpr auto flow_pixel_type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;

struct FlowShape {
    std::size_t height, width;
    std::size_t count() const { return height * width; }
    std::vector<std::size_t> axes() const { return {height, width}; }
};

struct FlowLinearPoint {
    std::size_t lo, hi;
    double low_weight, high_weight;
};

inline FlowLinearPoint flow_edge_point(double coordinate, std::size_t last) {
    if (coordinate >= 0.0 && coordinate < static_cast<double>(last)) {
        const auto base = static_cast<std::size_t>(coordinate);
        const double low = 1.0 - (coordinate - static_cast<double>(base));
        return {base, base + 1, low, 1.0 - low};
    }
    double integral = 0.0;
    const auto fraction = std::modf(coordinate, &integral);
    const double low_weight = 1.0 - (fraction < 0.0 ? fraction + 1.0 : fraction);
    const double high_weight = 1.0 - low_weight;
    if (coordinate < 0.0) return {0, 0, low_weight, high_weight};
    return {last, last, low_weight, high_weight};
}

template <class T>
inline bool solve_local_system_ilk(T a, T b, T d, T rhs_y, T rhs_x, T& y, T& x) {
    const bool swap = std::abs(b) > std::abs(a);
    const double pivot = swap ? static_cast<double>(b) : static_cast<double>(a);
    if (pivot == 0.0) {
        y = T(0);
        x = T(0);
        return true;
    }
    const double upper = swap ? static_cast<double>(d) : static_cast<double>(b);
    const double lower = swap ? static_cast<double>(a) : static_cast<double>(b);
    const double factor = lower / pivot;
    const double diagonal = (swap ? static_cast<double>(b) : static_cast<double>(d)) - factor * upper;
    const double determinant = std::abs(pivot * diagonal);
    if (static_cast<T>(determinant) < static_cast<T>(1e-14)) {
        y = T(0);
        x = T(0);
        return true;
    }
    const double scale = std::max(std::abs(static_cast<double>(a)), std::abs(static_cast<double>(d)));
    if (!std::isfinite(determinant) || determinant < (1e-4 * scale) * scale) {
        return false;
    }
    const double first = swap ? static_cast<double>(rhs_x) : static_cast<double>(rhs_y);
    const double second = swap ? static_cast<double>(rhs_y) : static_cast<double>(rhs_x);
    const double solved_x = (second - factor * first) / diagonal;
    x = static_cast<T>(solved_x);
    y = static_cast<T>((first - upper * solved_x) / pivot);
    return std::isfinite(y) && std::isfinite(x);
}

inline void ilk_mirror_indices(std::vector<std::size_t>& indices, std::size_t length, int radius) {
    indices.resize(length + 2 * static_cast<std::size_t>(radius));
    const auto period = 2 * (length - 1);
    const auto shift = static_cast<std::size_t>(radius) % period;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto x = (i + period - shift) % period;
        indices[i] = x < length ? x : period - x;
    }
}

template <class T>
void ilk_warp_simd(const T* image, const T* flow, T* output, FlowShape shape,
                   const std::pair<T, T>& range, int workers) {
    const std::size_t H = shape.height;
    const std::size_t W = shape.width;
    const std::size_t count = shape.count();
    const T rmin = range.first;
    const T rmax = range.second;

#ifdef __wasm_simd128__
    const bool narrow_indices = H <= 65536 && W <= 65536;
    const v128_t zero = wasm_f64x2_splat(0.0);
    const v128_t one = wasm_f64x2_splat(1.0);
    const v128_t max_y = wasm_f64x2_splat(static_cast<double>(H - 1));
    const v128_t max_x = wasm_f64x2_splat(static_cast<double>(W - 1));
    const v128_t lo = wasm_f64x2_splat(static_cast<double>(rmin));
    const v128_t hi = wasm_f64x2_splat(static_cast<double>(rmax));

    auto interpolate_pair = [&](v128_t dy, v128_t dx, v128_t& value) {
        const v128_t ok_y = wasm_v128_and(wasm_f64x2_ge(dy, zero), wasm_f64x2_lt(dy, max_y));
        const v128_t ok_x = wasm_v128_and(wasm_f64x2_ge(dx, zero), wasm_f64x2_lt(dx, max_x));
        const v128_t ok = wasm_v128_and(ok_y, ok_x);
        if (wasm_i64x2_bitmask(ok) != 3) {
            return false;
        }

        const v128_t fy = wasm_f64x2_floor(dy);
        const v128_t fx = wasm_f64x2_floor(dx);
        const v128_t ly = wasm_f64x2_sub(one, wasm_f64x2_sub(dy, fy));
        const v128_t hy = wasm_f64x2_sub(one, ly);
        const v128_t lx = wasm_f64x2_sub(one, wasm_f64x2_sub(dx, fx));
        const v128_t hx = wasm_f64x2_sub(one, lx);
        std::size_t r0, r1, c0, c1;
        if (narrow_indices) {
            const v128_t iy = wasm_i32x4_trunc_sat_f64x2_zero(fy);
            const v128_t ix = wasm_i32x4_trunc_sat_f64x2_zero(fx);
            r0 = static_cast<std::size_t>(wasm_i32x4_extract_lane(iy, 0));
            r1 = static_cast<std::size_t>(wasm_i32x4_extract_lane(iy, 1));
            c0 = static_cast<std::size_t>(wasm_i32x4_extract_lane(ix, 0));
            c1 = static_cast<std::size_t>(wasm_i32x4_extract_lane(ix, 1));
        } else {
            r0 = static_cast<std::size_t>(wasm_f64x2_extract_lane(fy, 0));
            r1 = static_cast<std::size_t>(wasm_f64x2_extract_lane(fy, 1));
            c0 = static_cast<std::size_t>(wasm_f64x2_extract_lane(fx, 0));
            c1 = static_cast<std::size_t>(wasm_f64x2_extract_lane(fx, 1));
        }
        const T* p0 = image + r0 * W + c0;
        const T* p1 = image + r1 * W + c1;
        v128_t top_lo, top_hi, bot_lo, bot_hi;
        if constexpr (std::is_same_v<T, float>) {
            const v128_t t0_f = wasm_v128_load64_zero(p0);
            const v128_t t1_f = wasm_v128_load64_zero(p1);
            const v128_t b0_f = wasm_v128_load64_zero(p0 + W);
            const v128_t b1_f = wasm_v128_load64_zero(p1 + W);
            const v128_t t_pair = wasm_i32x4_shuffle(t0_f, t1_f, 0, 4, 1, 5);
            const v128_t b_pair = wasm_i32x4_shuffle(b0_f, b1_f, 0, 4, 1, 5);
            top_lo = wasm_f64x2_promote_low_f32x4(t_pair);
            top_hi = wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(t_pair, t_pair, 1, 1));
            bot_lo = wasm_f64x2_promote_low_f32x4(b_pair);
            bot_hi = wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(b_pair, b_pair, 1, 1));
        } else {
            const v128_t t0 = wasm_v128_load(p0);
            const v128_t t1 = wasm_v128_load(p1);
            const v128_t b0 = wasm_v128_load(p0 + W);
            const v128_t b1 = wasm_v128_load(p1 + W);
            top_lo = wasm_i64x2_shuffle(t0, t1, 0, 2);
            top_hi = wasm_i64x2_shuffle(t0, t1, 1, 3);
            bot_lo = wasm_i64x2_shuffle(b0, b1, 0, 2);
            bot_hi = wasm_i64x2_shuffle(b0, b1, 1, 3);
        }

        const v128_t top = wasm_f64x2_add(wasm_f64x2_mul(top_lo, lx), wasm_f64x2_mul(top_hi, hx));
        const v128_t bottom = wasm_f64x2_add(wasm_f64x2_mul(bot_lo, lx), wasm_f64x2_mul(bot_hi, hx));
        const v128_t sum = wasm_f64x2_add(wasm_f64x2_mul(top, ly), wasm_f64x2_mul(bottom, hy));
        value = wasm_f64x2_min(wasm_f64x2_max(sum, lo), hi);
        return true;
    };
#endif

    detail::partition(H, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t y = begin; y < end; ++y) {
            const T* vertical = flow + y * W;
            const T* horizontal = vertical + count;
            T* row = output + y * W;
            const T row_coord = static_cast<T>(y);

            auto scalar_pixel = [&](std::size_t x) -> T {
                const double dy = static_cast<double>(row_coord + vertical[x]);
                const double dx = static_cast<double>(static_cast<T>(x) + horizontal[x]);
                if (!std::isfinite(dy) || !std::isfinite(dx)) {
                    return std::numeric_limits<T>::quiet_NaN();
                }
                const auto v = flow_edge_point(dy, H - 1);
                const auto u = flow_edge_point(dx, W - 1);
                const T* top = image + v.lo * W;
                const T* bottom = image + v.hi * W;
                double value = 0.0;
                value += static_cast<double>(top[u.lo]) * v.low_weight * u.low_weight;
                value += static_cast<double>(top[u.hi]) * v.low_weight * u.high_weight;
                value += static_cast<double>(bottom[u.lo]) * v.high_weight * u.low_weight;
                value += static_cast<double>(bottom[u.hi]) * v.high_weight * u.high_weight;
                return std::clamp(static_cast<T>(value), rmin, rmax);
            };

            std::size_t x = 0;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, float>) {
                const v128_t row_f = wasm_f32x4_splat(static_cast<float>(row_coord));
                const v128_t four_f = wasm_f32x4_splat(4.0f);
                v128_t col_f = wasm_f32x4_make(0.0f, 1.0f, 2.0f, 3.0f);
                auto warp_pair = [&](v128_t dy_f, v128_t dx_f, std::size_t col) {
                    const v128_t dy = wasm_f64x2_promote_low_f32x4(dy_f);
                    const v128_t dx = wasm_f64x2_promote_low_f32x4(dx_f);
                    v128_t value;
                    if (interpolate_pair(dy, dx, value)) {
                        return wasm_f32x4_demote_f64x2_zero(value);
                    }
                    return wasm_f32x4_make(scalar_pixel(col), scalar_pixel(col + 1), 0.0f, 0.0f);
                };
                for (; x + 4 <= W; x += 4) {
                    const v128_t dy_f = wasm_f32x4_add(row_f, wasm_v128_load(vertical + x));
                    const v128_t dx_f = wasm_f32x4_add(col_f, wasm_v128_load(horizontal + x));
                    const v128_t d0 = warp_pair(dy_f, dx_f, x);
                    const v128_t d1 = warp_pair(
                        wasm_i64x2_shuffle(dy_f, dy_f, 1, 1),
                        wasm_i64x2_shuffle(dx_f, dx_f, 1, 1),
                        x + 2);
                    wasm_v128_store(row + x, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
                    col_f = wasm_f32x4_add(col_f, four_f);
                }
            } else {
                const v128_t row_coords = wasm_f64x2_splat(static_cast<double>(row_coord));
                const v128_t two = wasm_f64x2_splat(2.0);
                v128_t col_coords = wasm_f64x2_make(0.0, 1.0);
                for (; x + 2 <= W; x += 2) {
                    const v128_t dy = wasm_f64x2_add(row_coords, wasm_v128_load(vertical + x));
                    const v128_t dx = wasm_f64x2_add(col_coords, wasm_v128_load(horizontal + x));
                    v128_t value;
                    if (interpolate_pair(dy, dx, value)) {
                        wasm_v128_store(row + x, value);
                    } else {
                        row[x] = scalar_pixel(x);
                        row[x + 1] = scalar_pixel(x + 1);
                    }
                    col_coords = wasm_f64x2_add(col_coords, two);
                }
            }
            if (x + 2 <= W) {
                row[x] = scalar_pixel(x);
                row[x + 1] = scalar_pixel(x + 1);
                x += 2;
            }
#endif
            for (; x < W; ++x) {
                row[x] = scalar_pixel(x);
            }
        }
    });
}

template <class T>
void ilk_gradients_planar_simd(
    const T* reference, const T* warped, const T* current,
    T* unfiltered, FlowShape shape, int workers
) {
    const std::size_t H = shape.height;
    const std::size_t W = shape.width;
    const std::size_t count = shape.count();
    T* p0 = unfiltered;
    T* p1 = unfiltered + count;
    T* p2 = unfiltered + 2 * count;
    T* p3 = unfiltered + 3 * count;
    T* p4 = unfiltered + 4 * count;

    detail::partition(H, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t y = begin; y < end; ++y) {
            const T* upper = warped + (y ? y - 1 : y) * W;
            const T* lower = warped + (y + 1 < H ? y + 1 : y) * W;
            const T* row = warped + y * W;
            const T* ref_row = reference + y * W;
            const T* cur_y = current + y * W;
            const T* cur_x = current + count + y * W;
            const T factor = (y && y + 1 < H) ? T(0.5) : T(1);
            const std::size_t base = y * W;
            const std::size_t last = W - 1;

            auto emit = [&](std::size_t idx, T gy, T gx) {
                const T res = ((gy * cur_y[idx - base] + gx * cur_x[idx - base]) + ref_row[idx - base]) - row[idx - base];
                p0[idx] = gy * gy;
                p1[idx] = gy * gx;
                p2[idx] = gx * gx;
                p3[idx] = gy * res;
                p4[idx] = gx * res;
            };

            emit(base, (lower[0] - upper[0]) * factor, row[1] - row[0]);
            std::size_t x = 1;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, float>) {
                const v128_t v_fac = wasm_f32x4_splat(factor);
                const v128_t v_half = wasm_f32x4_splat(0.5f);
                for (; x + 4 <= last; x += 4) {
                    const v128_t v_w = wasm_v128_load(row + x);
                    const v128_t gy = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(lower + x), wasm_v128_load(upper + x)), v_fac);
                    const v128_t gx = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(row + x + 1), wasm_v128_load(row + x - 1)), v_half);
                    const v128_t cy = wasm_v128_load(cur_y + x);
                    const v128_t cx = wasm_v128_load(cur_x + x);
                    const v128_t rf = wasm_v128_load(ref_row + x);
                    const v128_t dot = wasm_f32x4_add(wasm_f32x4_mul(gy, cy), wasm_f32x4_mul(gx, cx));
                    const v128_t res = wasm_f32x4_sub(wasm_f32x4_add(dot, rf), v_w);
                    const std::size_t idx = base + x;
                    wasm_v128_store(p0 + idx, wasm_f32x4_mul(gy, gy));
                    wasm_v128_store(p1 + idx, wasm_f32x4_mul(gy, gx));
                    wasm_v128_store(p2 + idx, wasm_f32x4_mul(gx, gx));
                    wasm_v128_store(p3 + idx, wasm_f32x4_mul(gy, res));
                    wasm_v128_store(p4 + idx, wasm_f32x4_mul(gx, res));
                }
            } else {
                const v128_t v_fac = wasm_f64x2_splat(factor);
                const v128_t v_half = wasm_f64x2_splat(0.5);
                for (; x + 2 <= last; x += 2) {
                    const v128_t v_w = wasm_v128_load(row + x);
                    const v128_t gy = wasm_f64x2_mul(wasm_f64x2_sub(wasm_v128_load(lower + x), wasm_v128_load(upper + x)), v_fac);
                    const v128_t gx = wasm_f64x2_mul(wasm_f64x2_sub(wasm_v128_load(row + x + 1), wasm_v128_load(row + x - 1)), v_half);
                    const v128_t cy = wasm_v128_load(cur_y + x);
                    const v128_t cx = wasm_v128_load(cur_x + x);
                    const v128_t rf = wasm_v128_load(ref_row + x);
                    const v128_t dot = wasm_f64x2_add(wasm_f64x2_mul(gy, cy), wasm_f64x2_mul(gx, cx));
                    const v128_t res = wasm_f64x2_sub(wasm_f64x2_add(dot, rf), v_w);
                    const std::size_t idx = base + x;
                    wasm_v128_store(p0 + idx, wasm_f64x2_mul(gy, gy));
                    wasm_v128_store(p1 + idx, wasm_f64x2_mul(gy, gx));
                    wasm_v128_store(p2 + idx, wasm_f64x2_mul(gx, gx));
                    wasm_v128_store(p3 + idx, wasm_f64x2_mul(gy, res));
                    wasm_v128_store(p4 + idx, wasm_f64x2_mul(gx, res));
                }
            }
#endif
            for (; x < last; ++x) {
                emit(base + x, (lower[x] - upper[x]) * factor, (row[x + 1] - row[x - 1]) * T(0.5));
            }
            emit(base + last, (lower[last] - upper[last]) * factor, row[last] - row[last - 1]);
        }
    });
}

#ifdef __wasm_simd128__
template <class T>
bool solve_local_system_ilk_f64x2(
    v128_t a, v128_t b, v128_t d, v128_t rhs_y, v128_t rhs_x,
    T* flow_y, T* flow_x, std::size_t stride
) {
    if constexpr (std::is_same_v<T, float>) {
        a = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(a));
        b = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(b));
        d = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(d));
        rhs_y = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(rhs_y));
        rhs_x = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(rhs_x));
    }

    const v128_t zero = wasm_f64x2_splat(0.0);
    const v128_t one = wasm_f64x2_splat(1.0);
    const v128_t inf = wasm_f64x2_splat(std::numeric_limits<double>::infinity());
    const v128_t abs_a = wasm_f64x2_abs(a);
    const v128_t swap = wasm_f64x2_gt(wasm_f64x2_abs(b), abs_a);
    const v128_t pivot = wasm_v128_bitselect(b, a, swap);
    const v128_t upper = wasm_v128_bitselect(d, b, swap);
    const v128_t lower = wasm_v128_bitselect(a, b, swap);
    const v128_t diag_base = wasm_v128_bitselect(b, d, swap);
    const v128_t first = wasm_v128_bitselect(rhs_x, rhs_y, swap);
    const v128_t second = wasm_v128_bitselect(rhs_y, rhs_x, swap);
    const v128_t pivot_nz = wasm_f64x2_ne(pivot, zero);
    const v128_t safe_pivot = wasm_v128_bitselect(pivot, one, pivot_nz);
    const v128_t factor = wasm_f64x2_div(lower, safe_pivot);
    const v128_t diagonal = wasm_f64x2_sub(diag_base, wasm_f64x2_mul(factor, upper));
    const v128_t det = wasm_f64x2_abs(wasm_f64x2_mul(pivot, diagonal));

    v128_t det_zero;
    if constexpr (std::is_same_v<T, float>) {
        const v128_t rounded_det = wasm_f64x2_promote_low_f32x4(wasm_f32x4_demote_f64x2_zero(det));
        det_zero = wasm_f64x2_lt(rounded_det, wasm_f64x2_splat(static_cast<double>(1e-14f)));
    } else {
        det_zero = wasm_f64x2_lt(det, wasm_f64x2_splat(1e-14));
    }
    const v128_t zero_cond = wasm_v128_or(wasm_v128_not(pivot_nz), det_zero);
    const v128_t scale = wasm_f64x2_max(abs_a, wasm_f64x2_abs(d));
    const v128_t thresh = wasm_f64x2_mul(wasm_f64x2_mul(wasm_f64x2_splat(1e-4), scale), scale);
    const v128_t ok_solve = wasm_v128_and(wasm_f64x2_lt(det, inf), wasm_f64x2_ge(det, thresh));
    const v128_t valid = wasm_v128_or(zero_cond, ok_solve);
    if (wasm_i64x2_bitmask(valid) != 3) {
        return false;
    }

    const v128_t safe_diag = wasm_v128_bitselect(one, diagonal, zero_cond);
    const v128_t solved_x = wasm_f64x2_div(wasm_f64x2_sub(second, wasm_f64x2_mul(factor, first)), safe_diag);
    const v128_t out_x = wasm_v128_bitselect(zero, solved_x, zero_cond);
    const v128_t solved_y = wasm_f64x2_div(wasm_f64x2_sub(first, wasm_f64x2_mul(upper, out_x)), safe_pivot);
    const v128_t out_y = wasm_v128_bitselect(zero, solved_y, zero_cond);

    if constexpr (std::is_same_v<T, float>) {
        const v128_t x = wasm_f32x4_demote_f64x2_zero(out_x);
        const v128_t y = wasm_f32x4_demote_f64x2_zero(out_y);
        const v128_t inf_f = wasm_f32x4_splat(std::numeric_limits<float>::infinity());
        const v128_t finite = wasm_v128_and(wasm_f32x4_lt(wasm_f32x4_abs(x), inf_f),
                                            wasm_f32x4_lt(wasm_f32x4_abs(y), inf_f));
        if ((wasm_i32x4_bitmask(finite) & 3) != 3) {
            return false;
        }
        wasm_v128_store32_lane(flow_y, y, 0);
        wasm_v128_store32_lane(flow_x, x, 0);
        wasm_v128_store32_lane(flow_y + stride, y, 1);
        wasm_v128_store32_lane(flow_x + stride, x, 1);
    } else {
        const v128_t finite = wasm_v128_and(wasm_f64x2_lt(wasm_f64x2_abs(out_x), inf),
                                            wasm_f64x2_lt(wasm_f64x2_abs(out_y), inf));
        if (wasm_i64x2_bitmask(finite) != 3) {
            return false;
        }
        wasm_v128_store64_lane(flow_y, out_y, 0);
        wasm_v128_store64_lane(flow_x, out_x, 0);
        wasm_v128_store64_lane(flow_y + stride, out_y, 1);
        wasm_v128_store64_lane(flow_x + stride, out_x, 1);
    }
    return true;
}
#endif

template <class T>
bool ilk_mean_tensor_solve_planar_simd(
    const T* input, T* vertical, T* flow, FlowShape shape, int radius,
    const std::vector<std::size_t>& rows, const std::vector<std::size_t>& columns, int workers
) {
    const std::size_t H = shape.height;
    const std::size_t W = shape.width;
    const std::size_t count = shape.count();
    const std::size_t r = static_cast<std::size_t>(radius);
    const std::size_t window = 2 * r + 1;
    const double divisor = static_cast<double>(window);
#ifdef __wasm_simd128__
    const double inv_div = 1.0 / divisor;
    const v128_t v_inv_div = wasm_f64x2_splat(inv_div);
    const v128_t zero = wasm_f64x2_splat(0.0);
#endif

    detail::partition(5, std::min(workers, 5), [&](std::size_t c_begin, std::size_t c_end, std::size_t) {
        for (std::size_t c = c_begin; c < c_end; ++c) {
            const T* in_plane = input + c * count;
            T* out_plane = vertical + c * count;
            std::size_t x = 0;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, float>) {
                for (; x + 4 <= W; x += 4) {
                    v128_t s01 = zero;
                    v128_t s23 = zero;
                    for (std::size_t k = 0; k < window; ++k) {
                        const v128_t v = wasm_v128_load(in_plane + rows[k] * W + x);
                        s01 = wasm_f64x2_add(s01, wasm_f64x2_promote_low_f32x4(v));
                        s23 = wasm_f64x2_add(s23, wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(v, v, 1, 1)));
                    }
                    auto store_row = [&](T* dst) {
                        const v128_t d0 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(s01, v_inv_div));
                        const v128_t d1 = wasm_f32x4_demote_f64x2_zero(wasm_f64x2_mul(s23, v_inv_div));
                        wasm_v128_store(dst, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
                    };
                    store_row(out_plane + x);
                    for (std::size_t y = 1; y < H; ++y) {
                        const v128_t vh = wasm_v128_load(in_plane + rows[y + window - 1] * W + x);
                        const v128_t vt = wasm_v128_load(in_plane + rows[y - 1] * W + x);
                        const v128_t h0 = wasm_f64x2_promote_low_f32x4(vh);
                        const v128_t h1 = wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(vh, vh, 1, 1));
                        const v128_t t0 = wasm_f64x2_promote_low_f32x4(vt);
                        const v128_t t1 = wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(vt, vt, 1, 1));
                        s01 = wasm_f64x2_add(s01, wasm_f64x2_sub(h0, t0));
                        s23 = wasm_f64x2_add(s23, wasm_f64x2_sub(h1, t1));
                        store_row(out_plane + y * W + x);
                    }
                }
            } else {
                for (; x + 2 <= W; x += 2) {
                    v128_t sum = zero;
                    for (std::size_t k = 0; k < window; ++k) {
                        sum = wasm_f64x2_add(sum, wasm_v128_load(in_plane + rows[k] * W + x));
                    }
                    wasm_v128_store(out_plane + x, wasm_f64x2_mul(sum, v_inv_div));
                    for (std::size_t y = 1; y < H; ++y) {
                        const v128_t head = wasm_v128_load(in_plane + rows[y + window - 1] * W + x);
                        const v128_t tail = wasm_v128_load(in_plane + rows[y - 1] * W + x);
                        sum = wasm_f64x2_add(sum, wasm_f64x2_sub(head, tail));
                        wasm_v128_store(out_plane + y * W + x, wasm_f64x2_mul(sum, v_inv_div));
                    }
                }
            }
#endif
            for (; x < W; ++x) {
                double sum = 0.0;
                for (std::size_t k = 0; k < window; ++k) {
                    sum += static_cast<double>(in_plane[rows[k] * W + x]);
                }
                out_plane[x] = static_cast<T>(sum / divisor);
                for (std::size_t y = 1; y < H; ++y) {
                    sum += static_cast<double>(in_plane[rows[y + window - 1] * W + x]) -
                           static_cast<double>(in_plane[rows[y - 1] * W + x]);
                    out_plane[y * W + x] = static_cast<T>(sum / divisor);
                }
            }
        }
    });

    auto solve_row = [&](std::size_t y) {
        const std::size_t base = y * W;
        const T* planes[5] = {
            vertical + base, vertical + count + base, vertical + 2 * count + base,
            vertical + 3 * count + base, vertical + 4 * count + base
        };
        double sums[5] = {};
        for (std::size_t k = 0; k < window; ++k) {
            const std::size_t col = columns[k];
            for (std::size_t c = 0; c < 5; ++c) {
                sums[c] += static_cast<double>(planes[c][col]);
            }
        }
        for (std::size_t x = 0; x < W; ++x) {
            if (x > 0) {
                const std::size_t ch = columns[x + window - 1];
                const std::size_t ct = columns[x - 1];
                for (std::size_t c = 0; c < 5; ++c) {
                    sums[c] += static_cast<double>(planes[c][ch]) - static_cast<double>(planes[c][ct]);
                }
            }
            if (!solve_local_system_ilk(
                    static_cast<T>(sums[0] / divisor), static_cast<T>(sums[1] / divisor),
                    static_cast<T>(sums[2] / divisor), static_cast<T>(sums[3] / divisor),
                    static_cast<T>(sums[4] / divisor), flow[base + x], flow[count + base + x])) {
                return false;
            }
        }
        return true;
    };

    std::atomic<bool> stable{true};
#ifdef __wasm_simd128__
    const std::size_t pairs = H / 2;
    const std::size_t row_groups = pairs + H % 2;
    const std::size_t interior_end = window < W ? W - r : 0;
    detail::partition(row_groups, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t pair = begin; pair < end; ++pair) {
            const std::size_t y = 2 * pair;
            if (pair == pairs) {
                if (!solve_row(y)) {
                    stable.store(false, std::memory_order_relaxed);
                }
                return;
            }

            const std::size_t base = y * W;
            const T* planes[5] = {
                vertical + base, vertical + count + base, vertical + 2 * count + base,
                vertical + 3 * count + base, vertical + 4 * count + base
            };
            v128_t sums[5] = {zero, zero, zero, zero, zero};
            auto load_pair = [&](const T* p) {
                return wasm_f64x2_make(static_cast<double>(p[0]), static_cast<double>(p[W]));
            };
            for (std::size_t k = 0; k < window; ++k) {
                const std::size_t col = columns[k];
                for (std::size_t c = 0; c < 5; ++c) {
                    sums[c] = wasm_f64x2_add(sums[c], load_pair(planes[c] + col));
                }
            }

            auto solve = [&](std::size_t x) {
                if (!solve_local_system_ilk_f64x2(
                        wasm_f64x2_mul(sums[0], v_inv_div), wasm_f64x2_mul(sums[1], v_inv_div),
                        wasm_f64x2_mul(sums[2], v_inv_div), wasm_f64x2_mul(sums[3], v_inv_div),
                        wasm_f64x2_mul(sums[4], v_inv_div), flow + base + x,
                        flow + count + base + x, W)) {
                    stable.store(false, std::memory_order_relaxed);
                    return false;
                }
                return true;
            };
            auto advance = [&](std::size_t ch, std::size_t ct) {
                for (std::size_t c = 0; c < 5; ++c) {
                    const v128_t head = load_pair(planes[c] + ch);
                    const v128_t tail = load_pair(planes[c] + ct);
                    sums[c] = wasm_f64x2_add(sums[c], wasm_f64x2_sub(head, tail));
                }
            };
            auto solve_edge = [&](std::size_t x) {
                advance(columns[x + window - 1], columns[x - 1]);
                return solve(x);
            };

            if (!solve(0)) {
                return;
            }
            std::size_t x = 1;
            if (interior_end != 0) {
                for (; x <= r; ++x) {
                    if (!solve_edge(x)) {
                        return;
                    }
                }
                if constexpr (std::is_same_v<T, float>) {
                    for (; x + 4 <= interior_end; x += 4) {
                        const std::size_t ch = x + r;
                        const std::size_t ct = x - r - 1;
                        v128_t delta[4][5];
                        for (std::size_t c = 0; c < 5; ++c) {
                            const T* p = planes[c];
                            const v128_t h0 = wasm_v128_load(p + ch);
                            const v128_t h1 = wasm_v128_load(p + W + ch);
                            const v128_t t0 = wasm_v128_load(p + ct);
                            const v128_t t1 = wasm_v128_load(p + W + ct);
                            const v128_t h01 = wasm_i32x4_shuffle(h0, h1, 0, 4, 1, 5);
                            const v128_t h23 = wasm_i32x4_shuffle(h0, h1, 2, 6, 3, 7);
                            const v128_t t01 = wasm_i32x4_shuffle(t0, t1, 0, 4, 1, 5);
                            const v128_t t23 = wasm_i32x4_shuffle(t0, t1, 2, 6, 3, 7);
                            delta[0][c] = wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(h01),
                                                         wasm_f64x2_promote_low_f32x4(t01));
                            delta[1][c] = wasm_f64x2_sub(
                                wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(h01, h01, 1, 1)),
                                wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(t01, t01, 1, 1)));
                            delta[2][c] = wasm_f64x2_sub(wasm_f64x2_promote_low_f32x4(h23),
                                                         wasm_f64x2_promote_low_f32x4(t23));
                            delta[3][c] = wasm_f64x2_sub(
                                wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(h23, h23, 1, 1)),
                                wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(t23, t23, 1, 1)));
                        }
                        for (std::size_t k = 0; k < 4; ++k) {
                            for (std::size_t c = 0; c < 5; ++c) {
                                sums[c] = wasm_f64x2_add(sums[c], delta[k][c]);
                            }
                            if (!solve(x + k)) {
                                return;
                            }
                        }
                    }
                }
                for (; x < interior_end; ++x) {
                    advance(x + r, x - r - 1);
                    if (!solve(x)) {
                        return;
                    }
                }
            }
            for (; x < W; ++x) {
                if (!solve_edge(x)) {
                    return;
                }
            }
        }
    });
#else
    detail::partition(H, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t y = begin; y < end; ++y) {
            if (!solve_row(y)) {
                stable.store(false, std::memory_order_relaxed);
                return;
            }
        }
    });
#endif
    return stable.load(std::memory_order_relaxed);
}

template <class T>
void ilk_expand_flow(const T* source, T* target, FlowShape from, FlowShape to, int workers,
                     std::vector<std::size_t>& columns) {
    const double y_ratio = static_cast<double>(from.height - 1) / static_cast<double>(to.height - 1);
    const double x_ratio = static_cast<double>(from.width - 1) / static_cast<double>(to.width - 1);
    const T y_scale = static_cast<T>(static_cast<double>(to.height) / static_cast<double>(from.height));
    const T x_scale = static_cast<T>(static_cast<double>(to.width) / static_cast<double>(from.width));
    columns.resize(to.width);
    for (std::size_t x = 0; x < to.width; ++x) {
        columns[x] = static_cast<std::size_t>(static_cast<double>(x) * x_ratio + 0.5);
    }
    const T* src_x = source + from.count();
    T* dst_x = target + to.count();
    detail::partition(to.height, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row = static_cast<std::size_t>(static_cast<double>(y) * y_ratio + 0.5);
            const T* iy = source + row * from.width;
            const T* ix = src_x + row * from.width;
            T* oy = target + y * to.width;
            T* ox = dst_x + y * to.width;
            for (std::size_t x = 0; x < to.width; ++x) {
                const std::size_t col = columns[x];
                oy[x] = iy[col] * y_scale;
                ox[x] = ix[col] * x_scale;
            }
        }
    });
}

template <class T>
std::vector<T> ilk_reduce_image(const T* image, FlowShape input, FlowShape output,
                                const double (&weights)[7], std::vector<T>& scratch,
                                std::vector<T>& smoothed) {
    const std::size_t H = input.height;
    const std::size_t W = input.width;
    const std::size_t oh = output.height;
    const std::size_t ow = output.width;

    // The pyramid reduces only axes longer than 32, so every tap needs at most one reflection.
    auto reflect = [](std::ptrdiff_t i, std::size_t n) {
        if (i < 0) {
            return static_cast<std::size_t>(-i - 1);
        }
        const auto index = static_cast<std::size_t>(i);
        return index < n ? index : n - 1 - (index - n);
    };

#ifdef __wasm_simd128__
    v128_t kernel[7];
    for (std::size_t k = 0; k < 7; ++k) {
        kernel[k] = wasm_f64x2_splat(weights[k]);
    }
#endif
    auto convolve = [&](const T* const (&taps)[7], T* dst, std::size_t length) {
        std::size_t x = 0;
#ifdef __wasm_simd128__
        if constexpr (std::is_same_v<T, float>) {
            for (; x + 4 <= length; x += 4) {
                v128_t lo_sum = wasm_f64x2_splat(0.0);
                v128_t hi_sum = wasm_f64x2_splat(0.0);
                for (std::size_t k = 0; k < 7; ++k) {
                    const v128_t v = wasm_v128_load(taps[k] + x);
                    const v128_t lo = wasm_f64x2_promote_low_f32x4(v);
                    const v128_t hi = wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(v, v, 1, 1));
                    lo_sum = wasm_f64x2_add(lo_sum, wasm_f64x2_mul(lo, kernel[k]));
                    hi_sum = wasm_f64x2_add(hi_sum, wasm_f64x2_mul(hi, kernel[k]));
                }
                const v128_t d0 = wasm_f32x4_demote_f64x2_zero(lo_sum);
                const v128_t d1 = wasm_f32x4_demote_f64x2_zero(hi_sum);
                wasm_v128_store(dst + x, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
            }
        } else {
            for (; x + 2 <= length; x += 2) {
                v128_t sum = wasm_f64x2_splat(0.0);
                for (std::size_t k = 0; k < 7; ++k) {
                    const v128_t v = wasm_v128_load(taps[k] + x);
                    sum = wasm_f64x2_add(sum, wasm_f64x2_mul(v, kernel[k]));
                }
                wasm_v128_store(dst + x, sum);
            }
        }
#endif
        for (; x < length; ++x) {
            double sum = 0.0;
            for (std::size_t k = 0; k < 7; ++k) {
                sum += static_cast<double>(taps[k][x]) * weights[k];
            }
            dst[x] = static_cast<T>(sum);
        }
    };

    for (std::size_t y = 0; y < H; ++y) {
        const T* taps[7];
        for (std::ptrdiff_t k = -3; k <= 3; ++k) {
            taps[k + 3] = image + reflect(static_cast<std::ptrdiff_t>(y) + k, H) * W;
        }
        convolve(taps, scratch.data() + y * W, W);
    }
    for (std::size_t y = 0; y < H; ++y) {
        const T* src = scratch.data() + y * W;
        T* dst = smoothed.data() + y * W;
        const T* taps[7] = {src, src + 1, src + 2, src + 3, src + 4, src + 5, src + 6};
        convolve(taps, dst + 3, W - 6);

        auto convolve_edge = [&](std::size_t x) {
            double sum = 0.0;
            for (std::ptrdiff_t k = -3; k <= 3; ++k) {
                sum += static_cast<double>(src[reflect(static_cast<std::ptrdiff_t>(x) + k, W)]) *
                       weights[k + 3];
            }
            dst[x] = static_cast<T>(sum);
        };
        for (std::size_t x = 0; x < 3; ++x) {
            convolve_edge(x);
            convolve_edge(W - 3 + x);
        }
    }

    const auto extrema = std::minmax_element(smoothed.data(), smoothed.data() + input.count());
    const T lo = *extrema.first;
    const T hi = *extrema.second;
    std::vector<T> reduced(output.count());

    if (H >= 2 && W >= 2 && H - oh == oh && W - ow == ow) {
#ifdef __wasm_simd128__
        constexpr bool is_float = std::is_same_v<T, float>;
        const v128_t v_lo = is_float ? wasm_f32x4_splat(static_cast<float>(lo))
                                     : wasm_f64x2_splat(static_cast<double>(lo));
        const v128_t v_hi = is_float ? wasm_f32x4_splat(static_cast<float>(hi))
                                     : wasm_f64x2_splat(static_cast<double>(hi));
        const v128_t quarter = is_float ? wasm_f32x4_splat(0.25f) : wasm_f64x2_splat(0.25);
#endif
        for (std::size_t y = 0; y < oh; ++y) {
            const T* top = smoothed.data() + (2 * y) * W;
            const T* bottom = top + W;
            T* dst = reduced.data() + y * ow;
            std::size_t x = 0;
#ifdef __wasm_simd128__
            if constexpr (is_float) {
                for (; x + 4 <= ow; x += 4) {
                    const v128_t t0 = wasm_v128_load(top + 2 * x);
                    const v128_t t1 = wasm_v128_load(top + 2 * x + 4);
                    const v128_t b0 = wasm_v128_load(bottom + 2 * x);
                    const v128_t b1 = wasm_v128_load(bottom + 2 * x + 4);
                    v128_t sum = wasm_f32x4_add(wasm_i32x4_shuffle(t0, t1, 0, 2, 4, 6),
                                                wasm_i32x4_shuffle(t0, t1, 1, 3, 5, 7));
                    sum = wasm_f32x4_add(sum, wasm_i32x4_shuffle(b0, b1, 0, 2, 4, 6));
                    sum = wasm_f32x4_add(sum, wasm_i32x4_shuffle(b0, b1, 1, 3, 5, 7));
                    const v128_t value = wasm_f32x4_mul(sum, quarter);
                    wasm_v128_store(dst + x, wasm_f32x4_min(wasm_f32x4_max(value, v_lo), v_hi));
                }
            } else {
                for (; x + 2 <= ow; x += 2) {
                    const v128_t t0 = wasm_v128_load(top + 2 * x);
                    const v128_t t1 = wasm_v128_load(top + 2 * x + 2);
                    const v128_t b0 = wasm_v128_load(bottom + 2 * x);
                    const v128_t b1 = wasm_v128_load(bottom + 2 * x + 2);
                    v128_t sum = wasm_f64x2_add(wasm_i64x2_shuffle(t0, t1, 0, 2),
                                                wasm_i64x2_shuffle(t0, t1, 1, 3));
                    sum = wasm_f64x2_add(sum, wasm_i64x2_shuffle(b0, b1, 0, 2));
                    sum = wasm_f64x2_add(sum, wasm_i64x2_shuffle(b0, b1, 1, 3));
                    const v128_t value = wasm_f64x2_mul(sum, quarter);
                    wasm_v128_store(dst + x, wasm_f64x2_min(wasm_f64x2_max(value, v_lo), v_hi));
                }
            }
#endif
            for (; x < ow; ++x) {
                const double sum = static_cast<double>(top[2 * x]) + static_cast<double>(top[2 * x + 1]) +
                                   static_cast<double>(bottom[2 * x]) + static_cast<double>(bottom[2 * x + 1]);
                dst[x] = std::clamp(static_cast<T>(0.25 * sum), lo, hi);
            }
        }
        return reduced;
    }

    struct ZoomPoint {
        std::size_t lo, hi;
        double low_weight, high_weight;
    };
    auto zoom_points = [](std::size_t in_len, std::size_t out_len) {
        const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
        auto mirror = [in_len](std::ptrdiff_t i) {
            if (in_len == 1) {
                return std::size_t{0};
            }
            const auto last = static_cast<std::ptrdiff_t>(in_len - 1);
            const auto period = 2 * last;
            i %= period;
            if (i < 0) {
                i += period;
            }
            return static_cast<std::size_t>(i <= last ? i : period - i);
        };
        std::vector<ZoomPoint> points(out_len);
        for (std::size_t i = 0; i < out_len; ++i) {
            const double coord = (static_cast<double>(i) + 0.5) * scale - 0.5;
            const double lower = std::floor(coord);
            const auto index = static_cast<std::ptrdiff_t>(lower);
            const double low_weight = 1.0 - (coord - lower);
            points[i] = {mirror(index), mirror(index + 1), low_weight, 1.0 - low_weight};
        }
        return points;
    };

    const auto ys = zoom_points(H, oh);
    const auto xs = zoom_points(W, ow);
    for (std::size_t y = 0; y < oh; ++y) {
        const ZoomPoint& v = ys[y];
        const T* top = smoothed.data() + v.lo * W;
        const T* bottom = smoothed.data() + v.hi * W;
        T* dst = reduced.data() + y * ow;
        for (std::size_t x = 0; x < ow; ++x) {
            const ZoomPoint& u = xs[x];
            double value = 0.0;
            value += static_cast<double>(top[u.lo]) * v.low_weight * u.low_weight;
            value += static_cast<double>(top[u.hi]) * v.low_weight * u.high_weight;
            value += static_cast<double>(bottom[u.lo]) * v.high_weight * u.low_weight;
            value += static_cast<double>(bottom[u.hi]) * v.high_weight * u.high_weight;
            dst[x] = std::clamp(static_cast<T>(value), lo, hi);
        }
    }
    return reduced;
}

template <class T>
bool optical_flow_ilk_simd(
    const T* reference, const T* moving, T* flow, std::size_t height, std::size_t width,
    int radius, int num_warp
) {
    const FlowShape shape{height, width};
    const std::size_t count = shape.count();
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(reference[i]) || !std::isfinite(moving[i])) {
            return false;
        }
    }

    struct Layer {
        FlowShape shape;
        std::vector<T> reference, moving;
    };
    std::vector<Layer> pyramid;
    const int workers = slimcv::get_num_threads();
    FlowShape current = shape;
    if (std::min(current.height, current.width) > 32) {
        const bool identical_inputs = (reference == moving);
        const T* prev_ref = reference;
        const T* prev_mov = moving;
        const double sigma = 2.0 / 3.0;
        const double coeff = -0.5 / (sigma * sigma);
        double weights[7];
        for (int k = -3; k <= 3; ++k) {
            weights[k + 3] = std::exp(coeff * (k * k));
        }
        const double sum = std::accumulate(weights, weights + 7, 0.0);
        for (double& weight : weights) {
            weight /= sum;
        }
        std::vector<T> scratch(current.count());
        std::vector<T> smoothed(current.count());
        for (int level = 1; level < 10 && std::min(current.height, current.width) > 32; ++level) {
            const FlowShape next{(current.height + 1) / 2, (current.width + 1) / 2};
            auto ref_red = ilk_reduce_image(prev_ref, current, next, weights, scratch, smoothed);
            auto mov_red = identical_inputs
                ? ref_red
                : ilk_reduce_image(prev_mov, current, next, weights, scratch, smoothed);
            pyramid.push_back({next, std::move(ref_red), std::move(mov_red)});
            prev_ref = pyramid.back().reference.data();
            prev_mov = pyramid.back().moving.data();
            current = next;
        }
    }

    std::vector<T> warped(count);
    std::vector<T> unfiltered(5 * count);
    std::vector<T> filtered(5 * count);
    std::vector<std::size_t> rows, columns_idx;

    auto solve_level = [&](const T* ref, const T* mov, T* level_flow, FlowShape dims, int level_workers) -> bool {
        const auto extrema = std::minmax_element(mov, mov + dims.count());
        const auto range = std::make_pair(*extrema.first, *extrema.second);
        ilk_mirror_indices(rows, dims.height, radius);
        ilk_mirror_indices(columns_idx, dims.width, radius);
        for (int step = 0; step < num_warp; ++step) {
            ilk_warp_simd(mov, level_flow, warped.data(), dims, range, level_workers);
            ilk_gradients_planar_simd(ref, warped.data(), level_flow, unfiltered.data(), dims, level_workers);
            if (!ilk_mean_tensor_solve_planar_simd(unfiltered.data(), filtered.data(), level_flow,
                                                   dims, radius, rows, columns_idx, level_workers)) {
                return false;
            }
        }
        return true;
    };

    const auto layer_workers = [&](FlowShape layer) {
        return layer.count() >= slimcv::detail::parallel_min ? workers : 1;
    };

    if (pyramid.empty()) {
        std::fill_n(flow, 2 * count, T(0));
        return solve_level(reference, moving, flow, shape, layer_workers(shape));
    }

    std::vector<T> level_flow(2 * current.count(), T(0)), next_flow;
    std::vector<std::size_t> exp_cols;
    exp_cols.reserve(shape.width);
    level_flow.reserve(2 * pyramid.front().shape.count());
    next_flow.reserve(2 * pyramid.front().shape.count());
    for (auto it = pyramid.rbegin(); it != pyramid.rend(); ++it) {
        const int th = layer_workers(it->shape);
        if (it->shape.height != current.height || it->shape.width != current.width) {
            next_flow.resize(2 * it->shape.count());
            ilk_expand_flow(level_flow.data(), next_flow.data(), current, it->shape, th, exp_cols);
            level_flow.swap(next_flow);
        }
        if (!solve_level(it->reference.data(), it->moving.data(), level_flow.data(), it->shape, th)) {
            return false;
        }
        current = it->shape;
    }
    ilk_expand_flow(level_flow.data(), flow, current, shape, layer_workers(shape), exp_cols);
    return solve_level(reference, moving, flow, shape, layer_workers(shape));
}

#ifdef __wasm_simd128__
template <typename T>
struct PhaseSimd;

template <>
struct PhaseSimd<float> {
    static constexpr std::size_t lanes = 4;

    static v128_t splat(float x) { return wasm_f32x4_splat(x); }
    static v128_t add(v128_t a, v128_t b) { return wasm_f32x4_add(a, b); }
    static v128_t sub(v128_t a, v128_t b) { return wasm_f32x4_sub(a, b); }
    static v128_t mul(v128_t a, v128_t b) { return wasm_f32x4_mul(a, b); }
    static v128_t div(v128_t a, v128_t b) { return wasm_f32x4_div(a, b); }
    static v128_t abs(v128_t x) { return wasm_f32x4_abs(x); }
    static v128_t sqrt(v128_t x) { return wasm_f32x4_sqrt(x); }
    static v128_t gt(v128_t a, v128_t b) { return wasm_f32x4_gt(a, b); }
    static v128_t le(v128_t a, v128_t b) { return wasm_f32x4_le(a, b); }
    static v128_t ne(v128_t a, v128_t b) { return wasm_f32x4_ne(a, b); }
    static unsigned mask(v128_t x) { return wasm_i32x4_bitmask(x); }
};

template <>
struct PhaseSimd<double> {
    static constexpr std::size_t lanes = 2;

    static v128_t splat(double x) { return wasm_f64x2_splat(x); }
    static v128_t add(v128_t a, v128_t b) { return wasm_f64x2_add(a, b); }
    static v128_t sub(v128_t a, v128_t b) { return wasm_f64x2_sub(a, b); }
    static v128_t mul(v128_t a, v128_t b) { return wasm_f64x2_mul(a, b); }
    static v128_t div(v128_t a, v128_t b) { return wasm_f64x2_div(a, b); }
    static v128_t abs(v128_t x) { return wasm_f64x2_abs(x); }
    static v128_t sqrt(v128_t x) { return wasm_f64x2_sqrt(x); }
    static v128_t gt(v128_t a, v128_t b) { return wasm_f64x2_gt(a, b); }
    static v128_t le(v128_t a, v128_t b) { return wasm_f64x2_le(a, b); }
    static v128_t ne(v128_t a, v128_t b) { return wasm_f64x2_ne(a, b); }
    static unsigned mask(v128_t x) { return wasm_i64x2_bitmask(x); }
};

struct PhaseSimdComplex {
    v128_t real;
    v128_t imag;
};

template <typename T>
struct PhaseSimdFftPlan {
    std::size_t size;
    std::vector<std::size_t> reversed;
    std::vector<std::complex<T>> roots;

    explicit PhaseSimdFftPlan(std::size_t n)
        : size(n), reversed(n), roots(n / 2) {
        for (std::size_t i = 1; i < n; ++i) {
            reversed[i] = (reversed[i >> 1] >> 1) | ((i & 1) * (n >> 1));
        }
        const double step = -2.0 * std::acos(-1.0) / static_cast<double>(n);
        roots[0] = {T(1), T(0)};
        roots[n / 4] = {T(0), T(-1)};
        for (std::size_t i = 1; i < n / 4; ++i) {
            const double angle = step * static_cast<double>(i);
            const T real = static_cast<T>(std::cos(angle));
            const T imag = static_cast<T>(std::sin(angle));
            roots[i] = {real, imag};
            roots[n / 2 - i] = {-real, imag};
        }
    }
};

template <typename T>
struct PhasePackedSpectrum {
    static constexpr std::size_t lanes = PhaseSimd<T>::lanes;

    std::size_t stride;
    std::vector<T> real;
    std::vector<T> imag;

    PhasePackedSpectrum(std::size_t h, std::size_t bins)
        : stride(((bins + lanes - 1) / lanes) * lanes),
          real(h * stride),
          imag(h * stride) {}
};

template <typename T, bool inverse>
void phase_fft_butterflies(
    PhaseSimdComplex* values, std::size_t n, const PhaseSimdFftPlan<T>& plan
) {
    using S = PhaseSimd<T>;
    for (std::size_t base = 0; base < n; base += 2) {
        const auto a = values[base];
        const auto b = values[base + 1];
        values[base] = {S::add(a.real, b.real), S::add(a.imag, b.imag)};
        values[base + 1] = {S::sub(a.real, b.real), S::sub(a.imag, b.imag)};
    }

    for (std::size_t len = 4; len <= n; len *= 2) {
        const std::size_t half = len / 2;
        const std::size_t step = plan.size / len;
        for (std::size_t base = 0; base < n; base += len) {
            const auto a = values[base];
            const auto b = values[base + half];
            values[base] = {S::add(a.real, b.real), S::add(a.imag, b.imag)};
            values[base + half] = {S::sub(a.real, b.real), S::sub(a.imag, b.imag)};
            for (std::size_t k = 1; k < half; ++k) {
                const auto root = plan.roots[k * step];
                const auto wr = S::splat(root.real());
                const auto wi = S::splat(inverse ? -root.imag() : root.imag());
                const auto even = values[base + k];
                const auto odd = values[base + half + k];
                const auto tr = S::sub(S::mul(odd.real, wr), S::mul(odd.imag, wi));
                const auto ti = S::add(S::mul(odd.real, wi), S::mul(odd.imag, wr));
                values[base + k] = {S::add(even.real, tr), S::add(even.imag, ti)};
                values[base + half + k] = {S::sub(even.real, tr), S::sub(even.imag, ti)};
            }
        }
    }
}

template <typename T, bool inverse>
void phase_fft_columns(
    PhasePackedSpectrum<T>& spectrum, const PhaseSimdFftPlan<T>& plan,
    PhaseSimdComplex* scratch
) {
    const std::size_t stride = spectrum.stride;
    for (std::size_t col = 0; col < stride; col += PhaseSimd<T>::lanes) {
        for (std::size_t row = 0; row < plan.size; ++row) {
            const std::size_t offset = row * stride + col;
            scratch[plan.reversed[row]] = {
                wasm_v128_load(spectrum.real.data() + offset),
                wasm_v128_load(spectrum.imag.data() + offset)
            };
        }
        phase_fft_butterflies<T, inverse>(scratch, plan.size, plan);
        for (std::size_t row = 0; row < plan.size; ++row) {
            const std::size_t offset = row * stride + col;
            wasm_v128_store(spectrum.real.data() + offset, scratch[row].real);
            wasm_v128_store(spectrum.imag.data() + offset, scratch[row].imag);
        }
    }
}

template <typename T>
bool fft2d_r2c_simd(
    const T* input, const PhaseSimdFftPlan<T>& rows, const PhaseSimdFftPlan<T>& cols,
    PhasePackedSpectrum<T>& output, PhaseSimdComplex* scratch
) {
    using S = PhaseSimd<T>;
    constexpr std::size_t lanes = S::lanes;
    constexpr unsigned all_lanes = (1u << lanes) - 1;
    const std::size_t h = rows.size;
    const std::size_t w = cols.size;
    const std::size_t half = w / 2;
    const auto finite_limit = S::splat(std::numeric_limits<T>::max());
    for (std::size_t i = 0; i < h * w; i += lanes) {
        const auto x = wasm_v128_load(input + i);
        if (S::mask(S::le(S::abs(x), finite_limit)) != all_lanes) {
            return false;
        }
    }

    const auto one_half = S::splat(T(0.5));
    const auto zero = S::splat(T(0));
    for (std::size_t row = 0; row < h; row += lanes) {
        for (std::size_t i = 0; i < half; ++i) {
            T even[lanes];
            T odd[lanes];
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const T* pair = input + (row + lane) * w + 2 * i;
                even[lane] = pair[0];
                odd[lane] = pair[1];
            }
            scratch[cols.reversed[i] >> 1] = {
                wasm_v128_load(even), wasm_v128_load(odd)
            };
        }
        phase_fft_butterflies<T, false>(scratch, half, cols);

        for (std::size_t k = 0; k <= half; ++k) {
            auto real = zero;
            auto imag = zero;
            if (k == 0) {
                real = S::add(scratch[0].real, scratch[0].imag);
            } else if (k == half) {
                real = S::sub(scratch[0].real, scratch[0].imag);
            } else {
                // Unpack the transforms of the even and odd real samples.
                const auto a = scratch[k];
                const auto b = scratch[half - k];
                const auto er = S::mul(S::add(a.real, b.real), one_half);
                const auto ei = S::mul(S::sub(a.imag, b.imag), one_half);
                const auto odd_r = S::mul(S::add(a.imag, b.imag), one_half);
                const auto odd_i = S::mul(S::sub(b.real, a.real), one_half);
                const auto root = cols.roots[k];
                const auto wr = S::splat(root.real());
                const auto wi = S::splat(root.imag());
                real = S::add(er, S::sub(S::mul(wr, odd_r), S::mul(wi, odd_i)));
                imag = S::add(ei, S::add(S::mul(wr, odd_i), S::mul(wi, odd_r)));
            }
            T real_lanes[lanes];
            T imag_lanes[lanes];
            wasm_v128_store(real_lanes, real);
            wasm_v128_store(imag_lanes, imag);
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const std::size_t offset = (row + lane) * output.stride + k;
                output.real[offset] = real_lanes[lane];
                output.imag[offset] = imag_lanes[lane];
            }
        }
    }

    phase_fft_columns<T, false>(output, rows, scratch);
    return true;
}

template <typename T>
void fft2d_c2r_simd(
    PhasePackedSpectrum<T>& spectrum, const PhaseSimdFftPlan<T>& rows,
    const PhaseSimdFftPlan<T>& cols, T* output, PhaseSimdComplex* scratch
) {
    using S = PhaseSimd<T>;
    constexpr std::size_t lanes = S::lanes;
    const std::size_t h = rows.size;
    const std::size_t w = cols.size;
    const std::size_t half = w / 2;
    const auto one_half = S::splat(T(0.5));
    const auto scale = S::splat(T(1) / static_cast<T>(h * half));
    phase_fft_columns<T, true>(spectrum, rows, scratch);

    for (std::size_t row = 0; row < h; row += lanes) {
        for (std::size_t k = 0; k < half; ++k) {
            T ar[lanes];
            T ai[lanes];
            T br[lanes];
            T bi[lanes];
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                const std::size_t offset = (row + lane) * spectrum.stride;
                ar[lane] = spectrum.real[offset + k];
                ai[lane] = spectrum.imag[offset + k];
                br[lane] = spectrum.real[offset + half - k];
                bi[lane] = spectrum.imag[offset + half - k];
            }

            const auto a_real = wasm_v128_load(ar);
            const auto b_real = wasm_v128_load(br);
            const auto er = S::mul(S::add(a_real, b_real), one_half);
            const auto dr = S::mul(S::sub(a_real, b_real), one_half);
            if (k == 0) {
                scratch[0] = {er, dr};
                continue;
            }

            // After the column inverse, bin half - k supplies the conjugate
            // of the omitted horizontal bin half + k for each spatial row.
            const auto a_imag = wasm_v128_load(ai);
            const auto b_imag = wasm_v128_load(bi);
            const auto ei = S::mul(S::sub(a_imag, b_imag), one_half);
            const auto di = S::mul(S::add(a_imag, b_imag), one_half);
            const auto root = cols.roots[k];
            const auto wr = S::splat(root.real());
            const auto wi = S::splat(root.imag());
            const auto odd_r = S::add(S::mul(wr, dr), S::mul(wi, di));
            const auto odd_i = S::sub(S::mul(wr, di), S::mul(wi, dr));
            scratch[cols.reversed[k] >> 1] = {
                S::sub(er, odd_i), S::add(ei, odd_r)
            };
        }
        phase_fft_butterflies<T, true>(scratch, half, cols);

        for (std::size_t i = 0; i < half; ++i) {
            T even[lanes];
            T odd[lanes];
            wasm_v128_store(even, S::mul(scratch[i].real, scale));
            wasm_v128_store(odd, S::mul(scratch[i].imag, scale));
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                T* pair = output + (row + lane) * w + 2 * i;
                pair[0] = even[lane];
                pair[1] = odd[lane];
            }
        }
    }
}

template <typename T>
T phase_signed_shift(std::size_t index, std::size_t size) {
    return index > size / 2
        ? static_cast<T>(index) - static_cast<T>(size)
        : static_cast<T>(index);
}

template <typename T, typename Shift>
bool cyclic_translation_simd(
    const T* ref, const T* mov, std::size_t h, std::size_t w, Shift& shift
) {
    using S = PhaseSimd<T>;
    const std::size_t count = h * w;
    if (ref == mov) {
        shift = {T(0), T(0)};
        for (std::size_t i = 0; i < count; i += S::lanes) {
            const auto x = wasm_v128_load(ref + i);
            if (S::mask(S::ne(x, x)) != 0) {
                return false;
            }
        }
        return true;
    }

    const T* ref_max = std::max_element(ref, ref + count);
    const T* mov_max = std::max_element(mov, mov + count);
    if (*ref_max != *mov_max) {
        return false;
    }

    const std::size_t a = static_cast<std::size_t>(ref_max - ref);
    const std::size_t b = static_cast<std::size_t>(mov_max - mov);
    const std::size_t row_offset = (b / w + h - a / w) % h;
    const std::size_t col_offset = (b % w + w - a % w) % w;
    const std::size_t first = w - col_offset;
    for (std::size_t row = 0; row < h; ++row) {
        const T* a_row = ref + row * w;
        const T* b_row = mov + ((row + row_offset) % h) * w;
        if (!std::equal(a_row, a_row + first, b_row + col_offset) ||
            !std::equal(a_row + first, a_row + w, b_row)) {
            return false;
        }
    }
    shift = {
        phase_signed_shift<T>((h - row_offset) % h, h),
        phase_signed_shift<T>((w - col_offset) % w, w)
    };
    return true;
}

template <typename T>
double phase_packed_power(
    const PhasePackedSpectrum<T>& spectrum, std::size_t h, std::size_t w,
    T floor, bool* all_above_floor = nullptr
) {
    using S = PhaseSimd<T>;
    constexpr std::size_t lanes = S::lanes;
    const std::size_t half = w / 2;
    const auto threshold = S::splat(floor);
    double energy = 0.0;
    for (std::size_t row = 0; row < h; ++row) {
        for (std::size_t col = 0; col <= half; col += lanes) {
            const std::size_t offset = row * spectrum.stride + col;
            const auto real = wasm_v128_load(spectrum.real.data() + offset);
            const auto imag = wasm_v128_load(spectrum.imag.data() + offset);
            const auto power = S::add(S::mul(real, real), S::mul(imag, imag));
            const std::size_t valid = std::min(lanes, half + 1 - col);
            if (all_above_floor && *all_above_floor) {
                const unsigned valid_mask = (1u << valid) - 1;
                *all_above_floor = (S::mask(S::gt(power, threshold)) & valid_mask) ==
                    valid_mask;
            }
            T lane_power[lanes];
            wasm_v128_store(lane_power, power);
            for (std::size_t lane = 0; lane < valid; ++lane) {
                const std::size_t k = col + lane;
                const double weight = (k == 0 || k == half) ? 1.0 : 2.0;
                energy += weight * static_cast<double>(lane_power[lane]);
            }
        }
    }
    return energy;
}

template <typename T, bool normalize>
void phase_cross_power_simd(
    PhasePackedSpectrum<T>& reference, const PhasePackedSpectrum<T>& moving, T floor
) {
    using S = PhaseSimd<T>;
    const auto threshold = S::splat(floor);
    for (std::size_t i = 0; i < reference.real.size(); i += S::lanes) {
        const auto ar = wasm_v128_load(reference.real.data() + i);
        const auto ai = wasm_v128_load(reference.imag.data() + i);
        const auto br = wasm_v128_load(moving.real.data() + i);
        const auto bi = wasm_v128_load(moving.imag.data() + i);
        auto pr = S::add(S::mul(ar, br), S::mul(ai, bi));
        auto pi = S::sub(S::mul(ai, br), S::mul(ar, bi));
        if constexpr (normalize) {
            const auto magnitude = S::sqrt(S::add(S::mul(pr, pr), S::mul(pi, pi)));
            const auto divisor = wasm_v128_bitselect(
                threshold, magnitude, S::gt(threshold, magnitude));
            pr = S::div(pr, divisor);
            pi = S::div(pi, divisor);
        }
        wasm_v128_store(reference.real.data() + i, pr);
        wasm_v128_store(reference.imag.data() + i, pi);
    }
}

template <typename T>
std::size_t real_peak_index_simd(const T* values, std::size_t count) {
    using S = PhaseSimd<T>;
    std::size_t best_index = 0;
    T best = std::abs(values[0]);
    for (std::size_t i = 0; i < count; i += S::lanes) {
        const auto magnitudes = S::abs(wasm_v128_load(values + i));
        if (S::mask(S::gt(magnitudes, S::splat(best))) == 0) {
            continue;
        }
        T candidates[S::lanes];
        wasm_v128_store(candidates, magnitudes);
        for (std::size_t lane = 0; lane < S::lanes; ++lane) {
            if (candidates[lane] > best) {
                best = candidates[lane];
                best_index = i + lane;
            }
        }
    }
    return best_index;
}

template <typename T>
bool phase_cross_correlation_real_simd(
    const T* ref, const T* mov, std::size_t h, std::size_t w,
    bool normalize_phase, PhaseCorrelationResult<T>& result
) {
    const T floor = T(100) * std::numeric_limits<T>::epsilon();
    const std::size_t count = h * w;
    const std::size_t bins = w / 2 + 1;
    const T extent = static_cast<T>(count);
    decltype(result.shift) translation{};
    const bool cyclic = normalize_phase &&
        cyclic_translation_simd(ref, mov, h, w, translation);

    const PhaseSimdFftPlan<T> rows(h);
    const PhaseSimdFftPlan<T> cols(w);
    std::vector<PhaseSimdComplex> scratch(std::max(h, w / 2));
    PhasePackedSpectrum<T> reference(h, bins);
    if (!fft2d_r2c_simd(ref, rows, cols, reference, scratch.data())) {
        return false;
    }

    bool all_above_floor = cyclic;
    const double reference_energy = phase_packed_power(
        reference, h, w, floor, cyclic ? &all_above_floor : nullptr);
    const T scaled = static_cast<T>(reference_energy / static_cast<double>(count));
    if (all_above_floor && scaled > T(0) &&
        scaled <= std::sqrt(std::numeric_limits<T>::max())) {
        const double reciprocal = static_cast<double>(count) / reference_energy;
        result = {translation, std::sqrt(std::abs(1.0 - reciprocal * reciprocal)), T(0)};
        return true;
    }

    PhasePackedSpectrum<T> moving(ref == mov ? 0 : h, bins);
    const auto& moving_spectrum = ref == mov ? reference : moving;
    double moving_energy = reference_energy;
    if (ref != mov) {
        if (!fft2d_r2c_simd(mov, rows, cols, moving, scratch.data())) {
            return false;
        }
        moving_energy = phase_packed_power(moving, h, w, floor);
    }

    const T amp = scaled * static_cast<T>(moving_energy / static_cast<double>(count));
    if (amp == T(0) ||
        !(amp <= std::numeric_limits<T>::max() / extent / extent / T(8))) {
        return false;
    }

    if (normalize_phase) {
        phase_cross_power_simd<T, true>(reference, moving_spectrum, floor);
    } else {
        phase_cross_power_simd<T, false>(reference, moving_spectrum, floor);
    }

    std::vector<T> correlation(count);
    fft2d_c2r_simd(reference, rows, cols, correlation.data(), scratch.data());
    const std::size_t index = real_peak_index_simd(correlation.data(), count);
    const T peak = correlation[index];
    if (std::signbit(peak)) {
        return false;
    }
    const T ratio = (peak * peak) / amp;
    if (!std::isfinite(ratio)) {
        return false;
    }

    result = {
        {phase_signed_shift<T>(index / w, h), phase_signed_shift<T>(index % w, w)},
        std::sqrt(std::abs(1.0 - static_cast<double>(ratio))),
        std::atan2(T(0), peak)
    };
    return true;
}
#endif

template <typename T>
RegistrationPhaseResult phase_wasm_result(const PhaseCorrelationResult<T>& result) {
    auto shift = WasmArray::create<T>({2});
    T* data = shift.template mut_ptr<T>();
    data[0] = result.shift[0];
    data[1] = result.shift[1];
    return {std::move(shift), result.error, static_cast<double>(result.phasediff)};
}

} // namespace

WasmArray optical_flow_ilk(
    std::uintptr_t ref_ptr, int ref_dt, const std::vector<double>& ref_shape_js,
    std::uintptr_t mov_ptr, int mov_dt, const std::vector<double>& mov_shape_js,
    bool use_float32, int radius, int num_warp, bool gaussian, bool prefilter
) {
    const auto ref = WasmInputView::from_wasm_heap(ref_ptr, ref_dt, ref_shape_js);
    const auto mov = WasmInputView::from_wasm_heap(mov_ptr, mov_dt, mov_shape_js);
    if (ref.shape.size() != 2 || mov.shape.size() != 2 ||
        ref.shape[0] != mov.shape[0] || ref.shape[1] != mov.shape[1]) {
        throw std::invalid_argument("optical_flow_ilk requires 2D images with identical shape");
    }
    const std::size_t h = ref.shape[0];
    const std::size_t w = ref.shape[1];
    if (h < 2 || w < 2) {
        throw std::invalid_argument("optical_flow_ilk requires height >= 2 and width >= 2");
    }
    if (radius < 0 || num_warp <= 0) {
        throw std::invalid_argument("optical_flow_ilk requires radius >= 0 and num_warp > 0");
    }

    const bool aliased = ref_ptr == mov_ptr && ref_dt == mov_dt;
    auto run = [&](auto a) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(a.data())>>;
        auto solve = [&](const T* b) {
            WasmArray out = WasmArray::create<T>({2, h, w});
            T* dst = out.mut_ptr<T>();
            const bool ok = !gaussian && !prefilter && radius > 0
                ? optical_flow_ilk_simd<T>(a.data(), b, dst, h, w, radius, num_warp)
                : slimcv::optical_flow_ilk_into(a.data(), b, dst, h, w, radius, num_warp, gaussian, prefilter);
            if (!ok) {
                throw std::runtime_error("optical_flow_ilk failed: ill-conditioned local system or nonfinite input");
            }
            return out;
        };
        if (aliased) {
            return solve(a.data());
        }
        auto b = view_as_const<T>(mov);
        return solve(b.data());
    };

    if (use_float32) {
        return run(view_as_const<float>(ref));
    }
    return run(view_as_const<double>(ref));
}

WasmArray optical_flow_tvl1(
    std::uintptr_t ref_ptr, int ref_dt, const std::vector<double>& ref_shape_js,
    std::uintptr_t mov_ptr, int mov_dt, const std::vector<double>& mov_shape_js,
    bool use_float32, double attachment, double tightness, int num_warp,
    int num_iter, double tol, bool prefilter
) {
    const auto ref = WasmInputView::from_wasm_heap(ref_ptr, ref_dt, ref_shape_js);
    const auto mov = WasmInputView::from_wasm_heap(mov_ptr, mov_dt, mov_shape_js);
    if (ref.shape.size() != 2 || mov.shape.size() != 2 ||
        ref.shape[0] != mov.shape[0] || ref.shape[1] != mov.shape[1]) {
        throw std::invalid_argument("optical_flow_tvl1 requires 2D images with identical shape");
    }
    const std::size_t h = ref.shape[0];
    const std::size_t w = ref.shape[1];
    if (h < 2 || w < 2) {
        throw std::invalid_argument("optical_flow_tvl1 requires height >= 2 and width >= 2");
    }
    if (!std::isfinite(attachment) || attachment <= 0.0 ||
        !std::isfinite(tightness) || tightness <= 0.0 ||
        !std::isfinite(tol) || tol < 0.0 ||
        num_warp <= 0 || num_iter <= 0) {
        throw std::invalid_argument("optical_flow_tvl1 received invalid solver parameters");
    }

    if (use_float32) {
        auto a = view_as_const<float>(ref);
        auto b = view_as_const<float>(mov);
        WasmArray out = WasmArray::create<float>({2, h, w});
        slimcv::optical_flow_tvl1_into(a.data(), b.data(), out.mut_ptr<float>(),
                                          h, w, attachment, tightness, num_warp, num_iter, tol, prefilter);
        return out;
    } else {
        auto a = view_as_const<double>(ref);
        auto b = view_as_const<double>(mov);
        WasmArray out = WasmArray::create<double>({2, h, w});
        slimcv::optical_flow_tvl1_into(a.data(), b.data(), out.mut_ptr<double>(),
                                          h, w, attachment, tightness, num_warp, num_iter, tol, prefilter);
        return out;
    }
}

RegistrationPhaseResult phase_cross_correlation(
    std::uintptr_t ref_ptr, int ref_dt, const std::vector<double>& ref_shape_js,
    std::uintptr_t mov_ptr, int mov_dt, const std::vector<double>& mov_shape_js,
    int upsample_factor, bool fourier, bool normalize_phase
) {
    const auto ref = WasmInputView::from_wasm_heap(ref_ptr, ref_dt, ref_shape_js);
    const auto mov = WasmInputView::from_wasm_heap(mov_ptr, mov_dt, mov_shape_js);
    if (ref.shape.size() != 2 || mov.shape.size() != 2 ||
        ref.shape[0] != mov.shape[0] || ref.shape[1] != mov.shape[1] ||
        ref.shape[0] == 0 || ref.shape[1] == 0) {
        throw std::invalid_argument("phase_cross_correlation native path requires matching nonempty 2D shapes");
    }
    const std::size_t h = ref.shape[0];
    const std::size_t w = ref.shape[1];
    const PhaseCorrelationOptions options{upsample_factor, normalize_phase};
    const bool alias = ref_ptr == mov_ptr && ref_dt == mov_dt;

    if (fourier) {
        if (ref.dtype == WasmDType::Complex64 && mov.dtype == WasmDType::Complex64) {
            PhaseCorrelationResult<float> res{};
            if (!slimcv::phase_cross_correlation_fourier(
                    ref.as_typed<std::complex<float>>(),
                    mov.as_typed<std::complex<float>>(), h, w, options, res)) {
                throw std::runtime_error("phase_cross_correlation_fourier failed");
            }
            return phase_wasm_result(res);
        }
        if (ref.dtype == WasmDType::Complex128 && mov.dtype == WasmDType::Complex128) {
            PhaseCorrelationResult<double> res{};
            if (!slimcv::phase_cross_correlation_fourier(
                    ref.as_typed<std::complex<double>>(),
                    mov.as_typed<std::complex<double>>(), h, w, options, res)) {
                throw std::runtime_error("phase_cross_correlation_fourier failed");
            }
            return phase_wasm_result(res);
        }
        // Promote mixed complex/real Fourier inputs to Complex128
        auto to_c128 = [](const WasmInputView& v) -> std::vector<std::complex<double>> {
            std::vector<std::complex<double>> out(v.n);
            if (v.dtype == WasmDType::Complex128) {
                const auto* p = v.as_typed<std::complex<double>>();
                std::copy(p, p + v.n, out.begin());
            } else if (v.dtype == WasmDType::Complex64) {
                const auto* p = v.as_typed<std::complex<float>>();
                for (std::size_t i = 0; i < v.n; ++i) out[i] = std::complex<double>(p[i]);
            } else {
                auto r = view_as_const<double>(v);
                for (std::size_t i = 0; i < v.n; ++i) out[i] = std::complex<double>(r[i], 0.0);
            }
            return out;
        };
        auto a = to_c128(ref);
        auto b = alias ? std::vector<std::complex<double>>{} : to_c128(mov);
        PhaseCorrelationResult<double> res{};
        if (!slimcv::phase_cross_correlation_fourier(
                a.data(), alias ? a.data() : b.data(), h, w, options, res)) {
            throw std::runtime_error("phase_cross_correlation_fourier failed");
        }
        return phase_wasm_result(res);
    }

#ifdef __wasm_simd128__
    const bool use_simd = upsample_factor == 1 &&
        h >= 4 && w >= 4 && h <= 65536 && w <= 65536 &&
        h <= (1ULL << 30) / w && (h & (h - 1)) == 0 && (w & (w - 1)) == 0;
#else
    const bool use_simd = false;
#endif

    auto correlate = [&](const auto* a, const auto* b, auto& res) {
#ifdef __wasm_simd128__
        if (use_simd && phase_cross_correlation_real_simd(a, b, h, w, normalize_phase, res)) {
            return phase_wasm_result(res);
        }
#endif
        if (!slimcv::phase_cross_correlation(a, b, h, w, options, res)) {
            throw std::runtime_error("phase_cross_correlation failed");
        }
        return phase_wasm_result(res);
    };

    if (ref.dtype == WasmDType::Float32 && mov.dtype == WasmDType::Float32) {
        const auto* a = ref.as_typed<float>();
        PhaseCorrelationResult<float> res{};
        return correlate(a, alias ? a : mov.as_typed<float>(), res);
    }

    auto a = view_as_const<double>(ref);
    PhaseCorrelationResult<double> res{};
    if (alias) {
        return correlate(a.data(), a.data(), res);
    }
    auto b = view_as_const<double>(mov);
    return correlate(a.data(), b.data(), res);
}

} // namespace slimcv::wasm::registration

EMSCRIPTEN_BINDINGS(slimcv_registration) {
    using namespace emscripten;
    using namespace slimcv::wasm::registration;

    class_<RegistrationPhaseResult>("registration_PhaseResult")
        .property("shift", &RegistrationPhaseResult::shift)
        .property("error", &RegistrationPhaseResult::error)
        .property("phasediff", &RegistrationPhaseResult::phasediff);

    function("registration_optical_flow_ilk", &optical_flow_ilk);
    function("registration_optical_flow_tvl1", &optical_flow_tvl1);
    function("registration_phase_cross_correlation", &phase_cross_correlation);
}
