#include "wasm_ndarray.hpp"
#include "execution.hpp"
#include "restoration_wavelet_internal.hpp"
#include "slimcv/denoise_bilateral.hpp"
#include "slimcv/image.hpp"
#include "slimcv/restoration_denoise.hpp"
#include "slimcv/restoration_extra.hpp"
#include "slimcv/rolling_ball.hpp"
#include "slimcv/rolling_ball_kernels.hpp"
#include "slimcv/tv_bregman.hpp"
#include "slimcv/tv_chambolle.hpp"
#include "slimcv/tv_denoise.hpp"
#include "slimcv/wavelets.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv {
template <class T>
std::array<double, 3> restoration_gibbs_accumulate(
    const std::complex<T>*, const std::complex<T>*, const T*, const T*, const T*,
    T, T, const double*, std::size_t, std::size_t, std::size_t, std::complex<T>*, bool);

void restoration_interpolate_phase(
    const float*, std::size_t, std::size_t, std::array<std::size_t, 2>, std::size_t, float*);
void restoration_interpolate_phase(
    const double*, std::size_t, std::size_t, std::array<std::size_t, 2>, std::size_t, double*);
} // namespace slimcv

namespace slimcv::wasm::restoration {

struct RestorationUnsupervisedResult {
    WasmArray image;
    std::vector<double> noise;
    std::vector<double> prior;
};

int reflect_index(int pos, int extent, bool symmetric) {
    if (extent <= 1) return 0;
    const int period = 2 * (extent - (symmetric ? 0 : 1));
    int wrapped = pos % period;
    if (wrapped < 0) wrapped += period;
    return wrapped < extent ? wrapped : period - wrapped - (symmetric ? 1 : 0);
}

int border_index(int pos, int extent, const std::string& mode) {
    if (pos >= 0 && pos < extent) return pos;
    if (mode == "edge" || mode == "nearest") {
        return pos < 0 ? 0 : extent - 1;
    }
    if (mode == "wrap") {
        int m = pos % extent;
        return m < 0 ? m + extent : m;
    }
    if (mode == "symmetric") {
        return reflect_index(pos, extent, true);
    }
    if (mode == "reflect" || mode == "mirror") {
        return reflect_index(pos, extent, false);
    }
    return -1; // constant
}

WasmArray ball_kernel(double radius, int ndim) {
    if (ndim < 1 || ndim > 32) {
        throw std::invalid_argument("ball_kernel ndim must be in [1, 32]");
    }
    if (!std::isfinite(radius) || radius < 0.0) {
        throw std::invalid_argument("ball_kernel radius must be finite and nonnegative");
    }
    const double bound = std::ceil(radius);
    const std::size_t axis_len = static_cast<std::size_t>(2.0 * bound + 1.0);
    std::vector<double> axis(axis_len);
    for (std::size_t i = 0; i < axis_len; ++i) {
        axis[i] = -bound + static_cast<double>(i);
    }
    std::vector<std::size_t> shape(static_cast<std::size_t>(ndim), axis_len);
    const std::size_t total = checked_numel(shape);

    std::array<slimcv::detail::RollingAxis, 32> axes{};
    for (int d = 0; d < ndim; ++d) {
        axes[static_cast<std::size_t>(d)] = {axis.data(), axis_len, 1.0};
    }
    const slimcv::detail::RollingGrid grid{axes.data(), static_cast<std::size_t>(ndim), total};
    WasmArray out = WasmArray::create<double>(shape);
    const int workers = std::max(1, slimcv::get_num_threads());
    const double r2 = radius * radius;
    if (!slimcv::detail::ball_kernel_into(grid, radius, r2, out.mut_ptr<double>(), workers)) {
        double* dst = out.mut_ptr<double>();
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::size_t rem = idx;
            double sum2 = 0.0;
            for (int d = ndim - 1; d >= 0; --d) {
                const double v = axis[rem % axis_len];
                rem /= axis_len;
                sum2 += v * v;
            }
            dst[idx] = std::sqrt(sum2) > radius
                ? std::numeric_limits<double>::infinity()
                : std::sqrt(std::max(0.0, r2 - sum2));
        }
    }
    return out;
}

WasmArray ellipsoid_kernel(const std::vector<double>& shape_js, double intensity) {
    const auto req_shape = cast_shape(shape_js);
    const std::size_t ndim = req_shape.size();
    if (ndim < 1 || ndim > 32) {
        throw std::invalid_argument("ellipsoid_kernel shape rank must be in [1, 32]");
    }
    if (!std::isfinite(intensity)) {
        throw std::invalid_argument("ellipsoid_kernel intensity must be finite");
    }
    std::vector<std::vector<double>> axes_buf(ndim);
    std::vector<std::size_t> out_shape(ndim);
    std::array<slimcv::detail::RollingAxis, 32> axes{};
    for (std::size_t d = 0; d < ndim; ++d) {
        const std::size_t semi = std::max<std::size_t>(1, req_shape[d] / 2);
        const std::size_t len = 2 * semi + 1;
        out_shape[d] = len;
        axes_buf[d].resize(len);
        for (std::size_t i = 0; i < len; ++i) {
            axes_buf[d][i] = -static_cast<double>(semi) + static_cast<double>(i);
        }
        axes[d] = {axes_buf[d].data(), len, static_cast<double>(semi)};
    }
    const std::size_t total = checked_numel(out_shape);
    const slimcv::detail::RollingGrid grid{axes.data(), ndim, total};
    WasmArray out = WasmArray::create<double>(out_shape);
    const int workers = std::max(1, slimcv::get_num_threads());
    if (!slimcv::detail::ellipsoid_kernel_into(grid, intensity, out.mut_ptr<double>(), workers)) {
        double* dst = out.mut_ptr<double>();
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::size_t rem = idx;
            double scaled = 0.0;
            for (std::size_t d = ndim; d-- > 0;) {
                const std::size_t len = out_shape[d];
                const double x = axes_buf[d][rem % len];
                rem /= len;
                const double r = axes[d].semi_axis;
                scaled += (x / r) * (x / r);
            }
            const double inside = 1.0 - scaled;
            dst[idx] = inside < 0.0
                ? std::numeric_limits<double>::infinity()
                : intensity * std::sqrt(std::max(0.0, inside));
        }
    }
    return out;
}

WasmArray rolling_ball(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    bool has_kernel, std::uintptr_t ker_ptr, int ker_dt, const std::vector<double>& ker_shape_js,
    double radius, bool nansafe, int workers
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim == 0 || ndim > 32) {
        throw std::invalid_argument("rolling_ball requires 1D..32D input");
    }

    RollingBallGeometry geom;
    geom.shape.resize(ndim);
    geom.strides.resize(ndim);
    std::size_t elem_size = dtype_size(img.dtype);
    std::ptrdiff_t stride_bytes = static_cast<std::ptrdiff_t>(elem_size);
    for (std::size_t d = ndim; d-- > 0;) {
        geom.shape[d] = static_cast<std::ptrdiff_t>(img.shape[d]);
        geom.strides[d] = stride_bytes;
        stride_bytes *= static_cast<std::ptrdiff_t>(img.shape[d]);
    }

    RollingBallStorage img_storage{img.ptr, to_pixel_type(img.dtype), false, false};
    RollingBallStorage ker_storage{};
    if (has_kernel) {
        const auto ker = WasmInputView::from_wasm_heap(ker_ptr, ker_dt, ker_shape_js);
        if (ker.shape.size() != ndim) {
            throw std::invalid_argument("rolling_ball kernel rank must match image rank");
        }
        geom.kernel_shape.resize(ndim);
        for (std::size_t d = 0; d < ndim; ++d) {
            geom.kernel_shape[d] = static_cast<std::ptrdiff_t>(ker.shape[d]);
        }
        ker_storage = {ker.ptr, to_pixel_type(ker.dtype), false, false};
    } else {
        WasmArray gen = ball_kernel(radius, static_cast<int>(ndim));
        geom.kernel_shape.resize(ndim);
        for (std::size_t d = 0; d < ndim; ++d) {
            geom.kernel_shape[d] = static_cast<std::ptrdiff_t>(gen.shape[d]);
        }
        ker_storage = {gen.bytes.data(), PixelType::float64, false, false};
        auto res = slimcv::rolling_ball(img_storage, geom, ker_storage, radius, nansafe, workers);
        WasmArray out(from_pixel_type(res.type), img.shape);
        if (out.bytes.size() != res.bytes.size()) {
            throw std::runtime_error("rolling_ball output byte size mismatch");
        }
        if (!res.bytes.empty()) {
            std::memcpy(out.bytes.data(), res.bytes.data(), res.bytes.size());
        }
        return out;
    }

    auto res = slimcv::rolling_ball(img_storage, geom, ker_storage, radius, nansafe, workers);
    WasmArray out(from_pixel_type(res.type), img.shape);
    if (out.bytes.size() != res.bytes.size()) {
        throw std::runtime_error("rolling_ball output byte size mismatch");
    }
    if (!res.bytes.empty()) {
        std::memcpy(out.bytes.data(), res.bytes.data(), res.bytes.size());
    }
    return out;
}

template <class Integer>
void store_truncated_int(Integer* dst, const double* src, std::size_t n) {
    constexpr int digits = std::numeric_limits<Integer>::digits;
    const double upper = std::ldexp(1.0, digits);
    const double lower = std::is_signed_v<Integer> ? -upper : 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double t = std::trunc(src[i]);
        if (!std::isfinite(src[i]) || t < lower || t >= upper) {
            throw std::domain_error("rolling_ball integer result outside representable range");
        }
        dst[i] = static_cast<Integer>(t);
    }
}

WasmArray pack_double_as_dtype(const std::vector<double>& vals, WasmDType dt, const std::vector<std::size_t>& shape) {
    const std::size_t n = vals.size();
    WasmArray out(dt, shape);
    switch (dt) {
        case WasmDType::Float64:
            if (n) std::memcpy(out.mut_ptr<double>(), vals.data(), n * sizeof(double));
            break;
        case WasmDType::Float32: {
            float* dst = out.mut_ptr<float>();
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(vals[i]);
            break;
        }
        case WasmDType::Bool: {
            std::uint8_t* dst = out.mut_ptr<std::uint8_t>();
            for (std::size_t i = 0; i < n; ++i) dst[i] = vals[i] != 0.0 ? 1 : 0;
            break;
        }
        case WasmDType::UInt8: store_truncated_int(out.mut_ptr<std::uint8_t>(), vals.data(), n); break;
        case WasmDType::Int8: store_truncated_int(out.mut_ptr<std::int8_t>(), vals.data(), n); break;
        case WasmDType::UInt16: store_truncated_int(out.mut_ptr<std::uint16_t>(), vals.data(), n); break;
        case WasmDType::Int16: store_truncated_int(out.mut_ptr<std::int16_t>(), vals.data(), n); break;
        case WasmDType::UInt32: store_truncated_int(out.mut_ptr<std::uint32_t>(), vals.data(), n); break;
        case WasmDType::Int32: store_truncated_int(out.mut_ptr<std::int32_t>(), vals.data(), n); break;
        case WasmDType::UInt64: store_truncated_int(out.mut_ptr<std::uint64_t>(), vals.data(), n); break;
        case WasmDType::Int64: store_truncated_int(out.mut_ptr<std::int64_t>(), vals.data(), n); break;
        default: throw std::invalid_argument("Unsupported dtype for rolling_ball");
    }
    return out;
}

WasmArray rolling_ball_parabolic(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    double radius, const std::vector<double>& sampling, bool light_background
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (img.dtype == WasmDType::Complex64 || img.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    if (img.shape.empty()) {
        throw std::invalid_argument("rolling_ball_parabolic requires rank >= 1");
    }
    if (img.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(img.shape);
        slimcv::rolling_ball_parabolic_into(
            img.as_typed<float>(), out.mut_ptr<float>(),
            img.shape, radius, sampling, light_background);
        return out;
    }
    auto src = view_as_const<double>(img);
    std::vector<double> bg(img.n);
    slimcv::rolling_ball_parabolic_into(
        src.data(), bg.data(), img.shape, radius, sampling, light_background);
    return pack_double_as_dtype(bg, img.dtype, img.shape);
}

WasmArray rolling_ball_fast(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    double radius, int shrink_factor, bool light_background, bool nansafe, int workers
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (img.dtype == WasmDType::Complex64 || img.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    if (img.shape.empty()) {
        throw std::invalid_argument("rolling_ball_fast requires rank >= 1");
    }
    if (img.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(img.shape);
        slimcv::rolling_ball_fast_into(
            img.as_typed<float>(), out.mut_ptr<float>(),
            img.shape, radius, shrink_factor, light_background, nansafe, workers);
        return out;
    }
    auto src = view_as_const<double>(img);
    std::vector<double> bg(img.n);
    slimcv::rolling_ball_fast_into(
        src.data(), bg.data(), img.shape, radius, shrink_factor, light_background, nansafe, workers);
    return pack_double_as_dtype(bg, img.dtype, img.shape);
}

template <class T>
void general_bilateral(
    const T* src, std::size_t h, std::size_t w, std::size_t ch,
    int win_size, double sigma_color, double sigma_spatial,
    const std::string& mode, double cval, T* dst
) {
    const int half = win_size / 2;
    const double inv_2sc2 = -0.5 / (sigma_color * sigma_color);
    const double inv_2ss2 = -0.5 / (sigma_spatial * sigma_spatial);
    std::vector<double> spatial(static_cast<std::size_t>(win_size) * win_size);
    for (int dy = -half; dy <= half; ++dy) {
        for (int dx = -half; dx <= half; ++dx) {
            spatial[static_cast<std::size_t>((dy + half) * win_size + (dx + half))] =
                std::exp((dy * dy + dx * dx) * inv_2ss2);
        }
    }
    const std::size_t npix = h * w;
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t center_idx = (r * w + c) * ch;
            std::vector<double> center_vals(ch);
            for (std::size_t k = 0; k < ch; ++k) {
                center_vals[k] = static_cast<double>(src[center_idx + k]);
            }
            std::vector<double> accum(ch, 0.0);
            double weight_sum = 0.0;
            for (int dy = -half; dy <= half; ++dy) {
                const int nr = border_index(static_cast<int>(r) + dy, static_cast<int>(h), mode);
                for (int dx = -half; dx <= half; ++dx) {
                    const int nc = border_index(static_cast<int>(c) + dx, static_cast<int>(w), mode);
                    const double sw = spatial[static_cast<std::size_t>((dy + half) * win_size + (dx + half))];
                    double color_dist = 0.0;
                    if (nr < 0 || nc < 0) {
                        for (std::size_t k = 0; k < ch; ++k) {
                            color_dist += std::abs(cval - center_vals[k]);
                        }
                        const double wtot = sw * std::exp((color_dist * color_dist) * inv_2sc2);
                        weight_sum += wtot;
                        for (std::size_t k = 0; k < ch; ++k) {
                            accum[k] += wtot * cval;
                        }
                    } else {
                        const std::size_t nidx = (static_cast<std::size_t>(nr) * w + static_cast<std::size_t>(nc)) * ch;
                        for (std::size_t k = 0; k < ch; ++k) {
                            color_dist += std::abs(static_cast<double>(src[nidx + k]) - center_vals[k]);
                        }
                        const double wtot = sw * std::exp((color_dist * color_dist) * inv_2sc2);
                        weight_sum += wtot;
                        for (std::size_t k = 0; k < ch; ++k) {
                            accum[k] += wtot * static_cast<double>(src[nidx + k]);
                        }
                    }
                }
            }
            for (std::size_t k = 0; k < ch; ++k) {
                dst[center_idx + k] = weight_sum > 0.0
                    ? static_cast<T>(accum[k] / weight_sum)
                    : static_cast<T>(center_vals[k]);
            }
        }
    }
    (void)npix;
}

template <class T, std::size_t Channels, bool Interior, class OutT = T>
void bilateral_eval_scalar(
    const T* image, std::size_t height, std::size_t width,
    std::size_t row, std::size_t col, std::size_t window, T cval,
    const float* color, const T* spatial, T scale, T last_bin, OutT* output
) {
    const auto reach = static_cast<std::ptrdiff_t>(window / 2);
    const auto* center = image + (row * width + col) * Channels;
    std::array<T, Channels> sums{};
    T total = 0;
    const auto color_weight = [&](const T* neighbor) {
        T squared = 0;
        for (std::size_t channel = 0; channel < Channels; ++channel) {
            const T diff = center[channel] - (neighbor ? neighbor[channel] : cval);
            squared += diff * diff;
        }
        const T distance = static_cast<T>(std::sqrt(static_cast<double>(squared)));
        const auto bin = static_cast<std::size_t>(std::min(last_bin, distance * scale));
        return static_cast<T>(color[bin]);
    };

    T border_color = 0;
    if constexpr (!Interior) {
        border_color = color_weight(nullptr);
    }
    for (std::size_t kr = 0; kr < window; ++kr) {
        const auto r = static_cast<std::ptrdiff_t>(row + kr) - reach;
        const T* line = nullptr;
        if (Interior || (r >= 0 && static_cast<std::size_t>(r) < height)) {
            line = image + static_cast<std::size_t>(r) * width * Channels;
        }
        for (std::size_t kc = 0; kc < window; ++kc) {
            const auto c = static_cast<std::ptrdiff_t>(col + kc) - reach;
            const bool inside = Interior || (line && c >= 0 && static_cast<std::size_t>(c) < width);
            const auto* neighbor = inside ? line + static_cast<std::size_t>(c) * Channels : nullptr;
            const T weight = *spatial++ * (inside ? color_weight(neighbor) : border_color);
            for (std::size_t channel = 0; channel < Channels; ++channel) {
                sums[channel] += (inside ? neighbor[channel] : cval) * weight;
            }
            total += weight;
        }
    }
    for (std::size_t channel = 0; channel < Channels; ++channel) {
        output[channel] = static_cast<OutT>(sums[channel] / total);
    }
}

#ifdef __wasm_simd128__
template <class OutT>
inline void store_f32x4_to(OutT* dst, v128_t val) {
    if constexpr (std::is_same_v<OutT, double>) {
        wasm_v128_store(dst, wasm_f64x2_promote_low_f32x4(val));
        wasm_v128_store(dst + 2, wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(val, val, 2, 3, 2, 3)));
    } else {
        wasm_v128_store(dst, val);
    }
}

template <class OutT>
inline void bilateral_gray_simd_row_f32(
    const float* center, std::size_t width, std::size_t window,
    const float* color, const float* spatial_base, float scale, float last_bin,
    std::size_t count, OutT* output
) {
    const std::size_t radius = window / 2;
    const v128_t v_scale = wasm_f32x4_splat(scale);
    const v128_t v_last = wasm_f32x4_splat(last_bin);

    std::size_t col = 0;
    for (; col + 8 <= count; col += 8) {
        const float* cp = center + col;
        const float* first = cp - radius * width - radius;
        const v128_t c0 = wasm_v128_load(cp);
        const v128_t c1 = wasm_v128_load(cp + 4);
        v128_t sum0 = wasm_f32x4_splat(0.0f);
        v128_t sum1 = wasm_f32x4_splat(0.0f);
        v128_t tot0 = wasm_f32x4_splat(0.0f);
        v128_t tot1 = wasm_f32x4_splat(0.0f);

        const auto accumulate_pair = [&](v128_t n0, v128_t n1, float spatial_w) {
            const v128_t sp = wasm_f32x4_splat(spatial_w);
            const v128_t d0 = wasm_f32x4_abs(wasm_f32x4_sub(c0, n0));
            const v128_t d1 = wasm_f32x4_abs(wasm_f32x4_sub(c1, n1));
            const v128_t b0 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_min(wasm_f32x4_mul(d0, v_scale), v_last));
            const v128_t b1 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_min(wasm_f32x4_mul(d1, v_scale), v_last));
            const v128_t w0 = wasm_f32x4_mul(sp, wasm_f32x4_make(
                color[wasm_i32x4_extract_lane(b0, 0)],
                color[wasm_i32x4_extract_lane(b0, 1)],
                color[wasm_i32x4_extract_lane(b0, 2)],
                color[wasm_i32x4_extract_lane(b0, 3)]));
            const v128_t w1 = wasm_f32x4_mul(sp, wasm_f32x4_make(
                color[wasm_i32x4_extract_lane(b1, 0)],
                color[wasm_i32x4_extract_lane(b1, 1)],
                color[wasm_i32x4_extract_lane(b1, 2)],
                color[wasm_i32x4_extract_lane(b1, 3)]));
            sum0 = wasm_f32x4_add(sum0, wasm_f32x4_mul(n0, w0));
            sum1 = wasm_f32x4_add(sum1, wasm_f32x4_mul(n1, w1));
            tot0 = wasm_f32x4_add(tot0, w0);
            tot1 = wasm_f32x4_add(tot1, w1);
        };

        for (std::size_t kr = 0; kr < window; ++kr) {
            const float* line = first + kr * width;
            const float* spatial = spatial_base + kr * window;
            v128_t v0 = wasm_v128_load(line);
            v128_t v1 = wasm_v128_load(line + 4);
            std::size_t kc = 0;
            for (; kc + 3 < window; kc += 4) {
                const v128_t v2 = wasm_v128_load(line + kc + 8);
                accumulate_pair(v0, v1, spatial[kc]);
                accumulate_pair(
                    wasm_i32x4_shuffle(v0, v1, 1, 2, 3, 4),
                    wasm_i32x4_shuffle(v1, v2, 1, 2, 3, 4),
                    spatial[kc + 1]);
                accumulate_pair(
                    wasm_i32x4_shuffle(v0, v1, 2, 3, 4, 5),
                    wasm_i32x4_shuffle(v1, v2, 2, 3, 4, 5),
                    spatial[kc + 2]);
                accumulate_pair(
                    wasm_i32x4_shuffle(v0, v1, 3, 4, 5, 6),
                    wasm_i32x4_shuffle(v1, v2, 3, 4, 5, 6),
                    spatial[kc + 3]);
                v0 = v1;
                v1 = v2;
            }
            accumulate_pair(v0, v1, spatial[kc]);
            if (kc + 2 < window) {
                const v128_t v2 = wasm_f32x4_make(line[kc + 8], line[kc + 9], 0.0f, 0.0f);
                accumulate_pair(
                    wasm_i32x4_shuffle(v0, v1, 1, 2, 3, 4),
                    wasm_i32x4_shuffle(v1, v2, 1, 2, 3, 4),
                    spatial[kc + 1]);
                accumulate_pair(
                    wasm_i32x4_shuffle(v0, v1, 2, 3, 4, 5),
                    wasm_i32x4_shuffle(v1, v2, 2, 3, 4, 5),
                    spatial[kc + 2]);
            }
        }

        store_f32x4_to(output + col, wasm_f32x4_div(sum0, tot0));
        store_f32x4_to(output + col + 4, wasm_f32x4_div(sum1, tot1));
    }

    for (; col + 4 <= count; col += 4) {
        const float* cp = center + col;
        const float* first = cp - radius * width - radius;
        const v128_t c = wasm_v128_load(cp);
        v128_t sum = wasm_f32x4_splat(0.0f);
        v128_t total = wasm_f32x4_splat(0.0f);

        const auto accumulate_tap = [&](v128_t neighbor, float spatial) {
            const v128_t distance = wasm_f32x4_abs(wasm_f32x4_sub(c, neighbor));
            const v128_t indices = wasm_i32x4_trunc_sat_f32x4(
                wasm_f32x4_min(wasm_f32x4_mul(distance, v_scale), v_last));
            const int i0 = wasm_i32x4_extract_lane(indices, 0);
            const int i1 = wasm_i32x4_extract_lane(indices, 1);
            const int i2 = wasm_i32x4_extract_lane(indices, 2);
            const int i3 = wasm_i32x4_extract_lane(indices, 3);
            const v128_t weight = wasm_f32x4_mul(
                wasm_f32x4_splat(spatial), wasm_f32x4_make(color[i0], color[i1], color[i2], color[i3]));
            sum = wasm_f32x4_add(sum, wasm_f32x4_mul(neighbor, weight));
            total = wasm_f32x4_add(total, weight);
        };

        for (std::size_t kr = 0; kr < window; ++kr) {
            const float* line = first + kr * width;
            const float* spatial = spatial_base + kr * window;
            v128_t current = wasm_v128_load(line);
            std::size_t kc = 0;
            for (; kc + 3 < window; kc += 4) {
                const v128_t next = wasm_v128_load(line + kc + 4);
                accumulate_tap(current, spatial[kc]);
                accumulate_tap(wasm_i32x4_shuffle(current, next, 1, 2, 3, 4), spatial[kc + 1]);
                accumulate_tap(wasm_i32x4_shuffle(current, next, 2, 3, 4, 5), spatial[kc + 2]);
                accumulate_tap(wasm_i32x4_shuffle(current, next, 3, 4, 5, 6), spatial[kc + 3]);
                current = next;
            }

            accumulate_tap(current, spatial[kc]);
            if (kc + 2 < window) {
                const v128_t next = wasm_f32x4_make(line[kc + 4], line[kc + 5], 0.0f, 0.0f);
                accumulate_tap(wasm_i32x4_shuffle(current, next, 1, 2, 3, 4), spatial[kc + 1]);
                accumulate_tap(wasm_i32x4_shuffle(current, next, 2, 3, 4, 5), spatial[kc + 2]);
            }
        }

        store_f32x4_to(output + col, wasm_f32x4_div(sum, total));
    }
}
#endif

template <class OutT>
void bilateral_constant_gray_f32(
    const float* image, std::size_t height, std::size_t width,
    std::size_t window, float cval, const float* color, std::size_t bins,
    std::size_t active_bins, double maximum, const float* spatial, OutT* result
) {
    const std::size_t radius = window / 2;
    const float scale = static_cast<float>(static_cast<double>(bins) / maximum);
    const float last_bin = static_cast<float>(active_bins - 1);
    const int threads = slimcv::get_num_threads();

    detail::partition(height, threads, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        for (std::size_t row = r_begin; row < r_end; ++row) {
            const std::size_t first = (row >= radius && row + radius < height && width > 2 * radius)
                ? radius : width;
            const std::size_t last = (first == width) ? width : width - radius;
            std::size_t col = 0;
            for (; col < first; ++col) {
                bilateral_eval_scalar<float, 1, false, OutT>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + row * width + col);
            }
#ifdef __wasm_simd128__
            if (col < last) {
                const std::size_t span = last - col;
                const std::size_t vec_n = span & ~std::size_t(3);
                if (vec_n > 0) {
                    bilateral_gray_simd_row_f32<OutT>(
                        image + row * width + col, width, window, color, spatial,
                        scale, last_bin, vec_n, result + row * width + col);
                    col += vec_n;
                }
            }
#endif
            for (; col < last; ++col) {
                bilateral_eval_scalar<float, 1, true, OutT>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + row * width + col);
            }
            for (; col < width; ++col) {
                bilateral_eval_scalar<float, 1, false, OutT>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + row * width + col);
            }
        }
    });
}

template <class T, std::size_t Channels>
void bilateral_constant_simd(
    const T* image, std::size_t height, std::size_t width,
    std::size_t window, T cval, const float* color, std::size_t bins,
    std::size_t active_bins, double maximum, const T* spatial, T* result
) {
    const std::size_t radius = window / 2;
    const T scale = static_cast<T>((bins / Channels) / maximum);
    const T last_bin = static_cast<T>(active_bins - 1);
    const int threads = slimcv::get_num_threads();

    detail::partition(height, threads, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        for (std::size_t row = r_begin; row < r_end; ++row) {
            const std::size_t first = (row >= radius && row + radius < height && width > 2 * radius)
                ? radius : width;
            const std::size_t last = (first == width) ? width : width - radius;
            std::size_t col = 0;
            for (; col < first; ++col) {
                bilateral_eval_scalar<T, Channels, false>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + (row * width + col) * Channels);
            }
            for (; col < last; ++col) {
                bilateral_eval_scalar<T, Channels, true>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + (row * width + col) * Channels);
            }
            for (; col < width; ++col) {
                bilateral_eval_scalar<T, Channels, false>(
                    image, height, width, row, col, window, cval,
                    color, spatial, scale, last_bin, result + (row * width + col) * Channels);
            }
        }
    });
}

WasmArray denoise_bilateral(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int win_size, bool has_sigma_color, double sigma_color, double sigma_spatial,
    int bins, const std::string& mode, double cval, bool has_channels
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if ((!has_channels && view.shape.size() != 2) || (has_channels && view.shape.size() != 3)) {
        throw std::invalid_argument("denoise_bilateral requires 2D image or 3D image with channel_axis");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    const std::size_t ch = has_channels ? view.shape[2] : 1;
    const int window = win_size <= 0
        ? std::max(5, 2 * static_cast<int>(std::ceil(3.0 * sigma_spatial)) + 1)
        : win_size;

    const bool use_f32 = (view.dtype == WasmDType::Float32);
    auto run_typed = [&](auto tag) -> WasmArray {
        using T = decltype(tag);
        auto src = view_as_const<T>(view);
        T mn = src[0], mx = src[0];
        bool all_finite = true;
        double mean = 0.0;
        for (std::size_t i = 0; i < src.size(); ++i) {
            const T v = src[i];
            if (!std::isfinite(v)) all_finite = false;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            if (!has_sigma_color) mean += static_cast<double>(v);
        }
        if (all_finite && mn == mx) {
            WasmArray out = WasmArray::create<T>(view.shape);
            std::copy_n(src.data(), src.size(), out.mut_ptr<T>());
            return out;
        }

        double sc = sigma_color;
        if (!has_sigma_color) {
            mean /= static_cast<double>(src.size());
            double var = 0.0;
            for (std::size_t i = 0; i < src.size(); ++i) {
                const double d = static_cast<double>(src[i]) - mean;
                var += d * d;
            }
            sc = std::sqrt(var / static_cast<double>(src.size()));
        }

        WasmArray out = WasmArray::create<T>(view.shape);
        const bool fast_ok =
            all_finite &&
            mode == "constant" &&
            h >= 2 && h <= 512 && w >= 2 && w <= 512 &&
            (ch == 1 || ch == 3) &&
            (window >= 5 && window <= 25 && (window % 2) == 1) &&
            sigma_spatial >= 0.25 && sigma_spatial <= 4.0 &&
            bins >= 4 && bins <= 65536 &&
            mn >= T(0) && mx <= T(1) && static_cast<double>(mx) >= 1.0 / 256.0 &&
            sc >= 1.0 / 256.0 && sc <= 1.0 &&
            cval >= 0.0 && cval <= 1.0 &&
            std::fegetround() == FE_TONEAREST;

        if (fast_ok) {
            const std::size_t bin_count = static_cast<std::size_t>(bins);
            const double color_bins = static_cast<double>(bin_count / ch);
            const double step = static_cast<double>(mx) / color_bins;
            const std::size_t active_bins = std::min<std::size_t>(
                bin_count, static_cast<std::size_t>(std::ceil(6.5 * sc / step)) + 2);
            std::vector<float> color_lut(active_bins);
            for (std::size_t i = 0; i < active_bins; ++i) {
                const double val = static_cast<double>(i) * step;
                color_lut[i] = static_cast<float>(std::exp(-0.5 * (val * val) / (sc * sc)));
            }
            if (active_bins < bin_count) {
                color_lut[active_bins - 1] = 0.0f;
            }

            const int lo = -(window / 2 + 1);
            const std::size_t spatial_stride = static_cast<std::size_t>(window + 1);
            if (ch == 1) {
                std::vector<float> spatial_lut(spatial_stride * spatial_stride);
                for (int r = 0; r < static_cast<int>(spatial_stride); ++r) {
                    const double dy = static_cast<double>(lo + r);
                    for (int c = 0; c < static_cast<int>(spatial_stride); ++c) {
                        const double dx = static_cast<double>(lo + c);
                        const double d2 = dy * dy + dx * dx;
                        spatial_lut[static_cast<std::size_t>(r) * spatial_stride + static_cast<std::size_t>(c)] =
                            static_cast<float>(std::exp(-0.5 * d2 / (sigma_spatial * sigma_spatial)));
                    }
                }
                if constexpr (std::is_same_v<T, float>) {
                    bilateral_constant_gray_f32<float>(
                        src.data(), h, w, static_cast<std::size_t>(window), static_cast<float>(cval),
                        color_lut.data(), bin_count, active_bins, static_cast<double>(mx),
                        spatial_lut.data(), out.mut_ptr<float>());
                } else {
                    const std::size_t total_px = h * w;
                    std::vector<float> src_f32(total_px);
                    const double* src_d = src.data();
                    float* dst_f = src_f32.data();
                    std::size_t i = 0;
#ifdef __wasm_simd128__
                    for (; i + 4 <= total_px; i += 4) {
                        const v128_t lo2 = wasm_f32x4_demote_f64x2_zero(wasm_v128_load(src_d + i));
                        const v128_t hi2 = wasm_f32x4_demote_f64x2_zero(wasm_v128_load(src_d + i + 2));
                        wasm_v128_store(dst_f + i, wasm_i32x4_shuffle(lo2, hi2, 0, 1, 4, 5));
                    }
#endif
                    for (; i < total_px; ++i) {
                        dst_f[i] = static_cast<float>(src_d[i]);
                    }
                    bilateral_constant_gray_f32<double>(
                        dst_f, h, w, static_cast<std::size_t>(window), static_cast<float>(cval),
                        color_lut.data(), bin_count, active_bins, static_cast<double>(mx),
                        spatial_lut.data(), out.mut_ptr<double>());
                }
            } else {
                std::vector<T> spatial_lut(spatial_stride * spatial_stride);
                for (int r = 0; r < static_cast<int>(spatial_stride); ++r) {
                    const double dy = static_cast<double>(lo + r);
                    for (int c = 0; c < static_cast<int>(spatial_stride); ++c) {
                        const double dx = static_cast<double>(lo + c);
                        const double d2 = dy * dy + dx * dx;
                        spatial_lut[static_cast<std::size_t>(r) * spatial_stride + static_cast<std::size_t>(c)] =
                            static_cast<T>(std::exp(-0.5 * d2 / (sigma_spatial * sigma_spatial)));
                    }
                }
                bilateral_constant_simd<T, 3>(
                    src.data(), h, w, static_cast<std::size_t>(window), static_cast<T>(cval),
                    color_lut.data(), bin_count, active_bins, static_cast<double>(mx),
                    spatial_lut.data(), out.mut_ptr<T>());
            }
        } else {
            general_bilateral(src.data(), h, w, ch, window, sc, sigma_spatial, mode, cval, out.mut_ptr<T>());
        }
        return out;
    };

    if (use_f32) return run_typed(float{});
    return run_typed(double{});
}

WasmArray denoise_nl_means(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int spatial_rank, int patch_size, int patch_distance, double h_val, double sigma
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (spatial_rank != 2 && spatial_rank != 3) {
        throw std::invalid_argument("denoise_nl_means requires 2D or 3D spatial dimensions");
    }
    const std::size_t depth = spatial_rank == 3 ? view.shape[0] : 1;
    const std::size_t rows = view.shape[static_cast<std::size_t>(spatial_rank - 2)];
    const std::size_t cols = view.shape[static_cast<std::size_t>(spatial_rank - 1)];
    const std::size_t channels = view.shape.size() == static_cast<std::size_t>(spatial_rank)
        ? 1 : view.shape[static_cast<std::size_t>(spatial_rank)];

    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>(view.shape);
        if (!slimcv::denoise_nl_means(src.data(), out.mut_ptr<float>(), depth, rows, cols, channels,
                                         spatial_rank == 3, patch_size, patch_distance, h_val, sigma)) {
            throw std::runtime_error("denoise_nl_means rejected input (check finite values or bounds)");
        }
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    if (!slimcv::denoise_nl_means(src.data(), out.mut_ptr<double>(), depth, rows, cols, channels,
                                     spatial_rank == 3, patch_size, patch_distance, h_val, sigma)) {
        throw std::runtime_error("denoise_nl_means rejected input (check finite values or bounds)");
    }
    return out;
}

WasmArray denoise_tv_bregman(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    double weight, int max_num_iter, double eps, bool isotropic, bool has_channels
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if ((!has_channels && view.shape.size() != 2) || (has_channels && view.shape.size() != 3)) {
        throw std::invalid_argument("denoise_tv_bregman requires 2D image or 3D image with channel_axis");
    }
    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    const std::size_t ch = has_channels ? view.shape[2] : 1;
    if (rows < 2 || cols < 2) {
        throw std::invalid_argument("denoise_tv_bregman requires rows >= 2 and cols >= 2");
    }
    const std::size_t padded = (rows + 2) * (cols + 2);

    auto run_typed = [&](auto tag) -> WasmArray {
        using T = decltype(tag);
        const auto btype = std::is_same_v<T, float> ? TvBregmanType::float32 : TvBregmanType::float64;
        auto src = view_as_const<T>(view);
        WasmArray out = WasmArray::create<T>(view.shape);
        T* dst = out.mut_ptr<T>();
        std::vector<T> plane(rows * cols);
        std::vector<T> buf_out(padded, T(0));
        std::vector<T> dx(padded, T(0));
        std::vector<T> dy(padded, T(0));
        std::vector<T> bx(padded, T(0));
        std::vector<T> by(padded, T(0));
        const TvBregmanWorkspace ws{
            {buf_out.data(), padded}, {dx.data(), padded}, {dy.data(), padded},
            {bx.data(), padded}, {by.data(), padded}
        };
        const TvBregmanParameters params{static_cast<double>(static_cast<T>(weight)), max_num_iter, eps, isotropic};
        for (std::size_t c = 0; c < ch; ++c) {
            if (ch == 1) {
                std::copy_n(src.data(), rows * cols, plane.begin());
            } else {
                for (std::size_t i = 0; i < rows * cols; ++i) {
                    plane[i] = src[i * ch + c];
                }
            }
            const TvBregmanImage in{plane.data(), btype, rows, cols, 1, rows * cols};
            slimcv::tv_bregman_into(in, ws, params);
            for (std::size_t r = 0; r < rows; ++r) {
                const T* row_ptr = buf_out.data() + (r + 1) * (cols + 2) + 1;
                if (ch == 1) {
                    std::copy_n(row_ptr, cols, dst + r * cols);
                } else {
                    for (std::size_t col = 0; col < cols; ++col) {
                        dst[(r * cols + col) * ch + c] = row_ptr[col];
                    }
                }
            }
        }
        return out;
    };

    if (view.dtype == WasmDType::Float32) return run_typed(float{});
    return run_typed(double{});
}

template <class T>
bool chambolle_2d_simd128(
    const T* src, std::size_t H, std::size_t W,
    double weight, double eps, std::size_t max_iter, T* out_dst
) {
    if (H < 2 || W < 2 || max_iter == 0 || max_iter > 20000 ||
        !(weight >= (1.0 / 1048576.0) && weight <= 1048576.0) ||
        !(eps >= 0.0 && eps <= 1048576.0) ||
        !std::isfinite(weight) || !std::isfinite(eps)) {
        return false;
    }

    const std::size_t n = H * W;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(src[i]) || std::abs(static_cast<double>(src[i])) > 1048576.0) {
            return false;
        }
    }
    if (max_iter == 1) {
        std::copy_n(src, n, out_dst);
        return true;
    }

    std::vector<T> py(n, T(0));
    std::vector<T> px(n, T(0));
    T* const py_ptr = py.data();
    T* const px_ptr = px.data();
    const T tau = static_cast<T>(0.25);
    const T scale = static_cast<T>(0.25 / weight);
    const int workers = (n >= slimcv::detail::parallel_min) ? slimcv::get_num_threads() : 1;

    struct Energy {
        double scalar = 0.0;
#ifdef __wasm_simd128__
        v128_t lanes = wasm_f64x2_splat(0.0);
#endif

        double total() const {
#ifdef __wasm_simd128__
            return scalar + (wasm_f64x2_extract_lane(lanes, 0) + wasm_f64x2_extract_lane(lanes, 1));
#else
            return scalar;
#endif
        }
    };

#ifdef __wasm_simd128__
    constexpr bool f64 = std::is_same_v<T, double>;
    constexpr std::size_t lanes = f64 ? 2 : 4;

    const auto splat = [](T value) {
        if constexpr (f64) {
            return wasm_f64x2_splat(value);
        } else {
            return wasm_f32x4_splat(value);
        }
    };
    const auto add = [](v128_t a, v128_t b) {
        if constexpr (f64) {
            return wasm_f64x2_add(a, b);
        } else {
            return wasm_f32x4_add(a, b);
        }
    };
    const auto sub = [](v128_t a, v128_t b) {
        if constexpr (f64) {
            return wasm_f64x2_sub(a, b);
        } else {
            return wasm_f32x4_sub(a, b);
        }
    };
    const auto mul = [](v128_t a, v128_t b) {
        if constexpr (f64) {
            return wasm_f64x2_mul(a, b);
        } else {
            return wasm_f32x4_mul(a, b);
        }
    };

    const v128_t v_zero = splat(T(0));
    const v128_t v_one = splat(T(1));
    const v128_t v_tau = splat(tau);
    const v128_t v_scale = splat(scale);
#endif

    const auto divergence_row = [&](std::size_t y, T* dst, Energy& energy, auto measure) {
        const std::size_t base = y * W;
        const T* py_cur = py_ptr + base;
        const T* px_cur = px_ptr + base;
        const T* py_above = y > 0 ? py_cur - W : nullptr;
        const T* source = src + base;
        std::size_t x = 0;

#ifdef __wasm_simd128__
        v128_t px_prev = v_zero;
        for (; x + lanes <= W; x += lanes) {
            const v128_t px_cur_v = wasm_v128_load(px_cur + x);
            v128_t px_left;
            if constexpr (f64) {
                px_left = wasm_i64x2_shuffle(px_prev, px_cur_v, 1, 2);
            } else {
                px_left = wasm_i32x4_shuffle(px_prev, px_cur_v, 3, 4, 5, 6);
            }
            px_prev = px_cur_v;

            v128_t d = sub(px_left, add(wasm_v128_load(py_cur + x), px_cur_v));
            if (py_above) {
                d = add(d, wasm_v128_load(py_above + x));
            }
            wasm_v128_store(dst + x, add(wasm_v128_load(source + x), d));

            if constexpr (decltype(measure)::value) {
                if constexpr (f64) {
                    energy.lanes = wasm_f64x2_add(energy.lanes, wasm_f64x2_mul(d, d));
                } else {
                    const v128_t low = wasm_f64x2_promote_low_f32x4(d);
                    const v128_t high = wasm_f64x2_promote_low_f32x4(
                        wasm_i32x4_shuffle(d, d, 2, 3, 2, 3));
                    energy.lanes = wasm_f64x2_add(
                        energy.lanes, wasm_f64x2_add(wasm_f64x2_mul(low, low), wasm_f64x2_mul(high, high)));
                }
            }
        }
#endif

        for (; x < W; ++x) {
            const T left = x > 0 ? px_cur[x - 1] : T(0);
            T d = left - (py_cur[x] + px_cur[x]);
            if (py_above) {
                d += py_above[x];
            }
            dst[x] = source[x] + d;
            if constexpr (decltype(measure)::value) {
                const double d_double = static_cast<double>(d);
                energy.scalar += d_double * d_double;
            }
        }
    };

    const auto dual_row = [&](std::size_t y, const T* row, const T* below, Energy& energy) {
        const std::size_t base = y * W;
        T* py_row = py_ptr + base;
        T* px_row = px_ptr + base;
        std::size_t x = 0;

#ifdef __wasm_simd128__
        const auto update_vector = [&](v128_t current, v128_t next) {
            v128_t right;
            if constexpr (f64) {
                right = wasm_i64x2_shuffle(current, next, 1, 2);
            } else {
                right = wasm_i32x4_shuffle(current, next, 1, 2, 3, 4);
            }
            const v128_t dy = below ? sub(wasm_v128_load(below + x), current) : v_zero;
            const v128_t dx = sub(right, current);
            const v128_t squared = add(mul(dy, dy), mul(dx, dx));
            v128_t norm;
            v128_t inv_denom;
            if constexpr (f64) {
                norm = wasm_f64x2_sqrt(squared);
                energy.lanes = wasm_f64x2_add(energy.lanes, norm);
                const v128_t denom = add(mul(norm, v_scale), v_one);
                inv_denom = wasm_f64x2_div(v_one, denom);
            } else {
                norm = wasm_f32x4_sqrt(squared);
                const v128_t low = wasm_f64x2_promote_low_f32x4(norm);
                const v128_t high = wasm_f64x2_promote_low_f32x4(
                    wasm_i32x4_shuffle(norm, norm, 2, 3, 2, 3));
                energy.lanes = wasm_f64x2_add(energy.lanes, wasm_f64x2_add(low, high));
                const v128_t denom = add(mul(norm, v_scale), v_one);
                inv_denom = wasm_f32x4_div(v_one, denom);
            }
            wasm_v128_store(py_row + x, mul(sub(wasm_v128_load(py_row + x), mul(v_tau, dy)), inv_denom));
            wasm_v128_store(px_row + x, mul(sub(wasm_v128_load(px_row + x), mul(v_tau, dx)), inv_denom));
        };

        if (W > lanes) {
            v128_t current = wasm_v128_load(row);
            for (; x + 2 * lanes <= W; x += lanes) {
                const v128_t next = wasm_v128_load(row + x + lanes);
                update_vector(current, next);
                current = next;
            }
            if (x + lanes < W) {
                // The shuffle consumes only the first lane of this final lookahead.
                update_vector(current, splat(row[x + lanes]));
                x += lanes;
            }
        }
#endif

        for (; x < W; ++x) {
            const T current = row[x];
            const T dy = below ? below[x] - current : T(0);
            const T dx = x + 1 < W ? row[x + 1] - current : T(0);
            const T norm = static_cast<T>(std::sqrt(static_cast<double>(dy * dy + dx * dx)));
            energy.scalar += static_cast<double>(norm);
            const T inv_denom = T(1) / (norm * scale + T(1));
            py_row[x] = (py_row[x] - tau * dy) * inv_denom;
            px_row[x] = (px_row[x] - tau * dx) * inv_denom;
        }
    };

    const auto write_output_rows = [&](std::size_t y0, std::size_t y1, std::size_t) {
        Energy unused;
        for (std::size_t y = y0; y < y1; ++y) {
            divergence_row(y, out_dst + y * W, unused, std::false_type{});
        }
    };

    if (workers <= 1) {
        Energy gradient;
        for (std::size_t y = 0; y < H; ++y) {
            const T* row = src + y * W;
            dual_row(y, row, y + 1 < H ? row + W : nullptr, gradient);
        }
        const double initial = (weight * gradient.total()) / static_cast<double>(n);
        double previous = initial;

        if (eps == 0.0) {
            const std::size_t W_stride = (W + 3) & ~std::size_t(3);
            std::vector<T> ring_u(max_iter > 2 ? 2 * W_stride : 0);
            for (std::size_t iter = 1; iter < max_iter - 1; ++iter) {
                Energy divergence;
                Energy gradient_iter;
                divergence_row(0, ring_u.data(), divergence, std::true_type{});
                for (std::size_t y = 0; y < H; ++y) {
                    const T* row = ring_u.data() + (y & 1) * W_stride;
                    T* below = nullptr;
                    if (y + 1 < H) {
                        // Row y + 1 still needs row y's dual values from the preceding iteration.
                        below = ring_u.data() + ((y + 1) & 1) * W_stride;
                        divergence_row(y + 1, below, divergence, std::true_type{});
                    }
                    dual_row(y, row, below, gradient_iter);
                }
                previous = (divergence.total() + weight * gradient_iter.total()) /
                           static_cast<double>(n);
            }
        } else {
            for (std::size_t iter = 1; iter < max_iter - 1; ++iter) {
                Energy divergence;
                Energy gradient_iter;
                divergence_row(0, out_dst, divergence, std::true_type{});
                for (std::size_t y = 0; y < H; ++y) {
                    const T* row = out_dst + y * W;
                    T* below = nullptr;
                    if (y + 1 < H) {
                        below = out_dst + (y + 1) * W;
                        divergence_row(y + 1, below, divergence, std::true_type{});
                    }
                    dual_row(y, row, below, gradient_iter);
                }
                const double energy = (divergence.total() + weight * gradient_iter.total()) /
                                      static_cast<double>(n);
                if (std::abs(previous - energy) < eps * initial) {
                    return true;
                }
                previous = energy;
            }
        }

        write_output_rows(0, H, 0);
        return true;
    }

    std::vector<double> worker_energy(static_cast<std::size_t>(workers), 0.0);
    const auto partition_energy = [&](const auto& process_row) {
        std::fill(worker_energy.begin(), worker_energy.end(), 0.0);
        detail::partition(H, workers, [&](std::size_t y0, std::size_t y1, std::size_t wid) {
            Energy local;
            for (std::size_t y = y0; y < y1; ++y) {
                process_row(y, local);
            }
            worker_energy[wid] = local.total();
        });
        double total = 0.0;
        for (double local : worker_energy) {
            total += local;
        }
        return total;
    };
    const auto gradient_pass = [&](const T* values) {
        return partition_energy([&](std::size_t y, Energy& local) {
            const T* row = values + y * W;
            dual_row(y, row, y + 1 < H ? row + W : nullptr, local);
        });
    };

    const double initial = (weight * gradient_pass(src)) / static_cast<double>(n);
    double previous = initial;
    for (std::size_t iter = 1; iter < max_iter - 1; ++iter) {
        const double E_d = partition_energy([&](std::size_t y, Energy& local) {
            divergence_row(y, out_dst + y * W, local, std::true_type{});
        });
        const double E_g = gradient_pass(out_dst);
        const double energy = (E_d + weight * E_g) / static_cast<double>(n);
        if (std::abs(previous - energy) < eps * initial) {
            return true;
        }
        previous = energy;
    }

    detail::partition(H, workers, write_output_rows);
    return true;
}

template <class T>
void chambolle_single_plane(
    const T* src, const std::vector<std::size_t>& shape,
    double weight, double eps, std::size_t max_iter, T* out_dst
) {
    const std::size_t ndim = shape.size();
    const std::size_t n = checked_numel(shape);
    if (n == 0) return;

    if (ndim == 2 && chambolle_2d_simd128(src, shape[0], shape[1], weight, eps, max_iter, out_dst)) {
        return;
    }

    if (ndim >= 1 && ndim <= 4) {
        const auto s_type = std::is_same_v<T, float> ? TvScalarType::float32 : TvScalarType::float64;
        std::vector<std::ptrdiff_t> strides(ndim);
        std::ptrdiff_t step = static_cast<std::ptrdiff_t>(sizeof(T));
        for (std::size_t d = ndim; d-- > 0;) {
            strides[d] = step;
            step *= static_cast<std::ptrdiff_t>(shape[d]);
        }
        std::vector<T> p(ndim * n, T(0));
        std::vector<T> g(ndim * n, T(0));
        std::vector<T> d(n, T(0));
        std::vector<T> out_buf(n, T(0));
        std::vector<T> squared(n, T(0));
        std::vector<T> norm(n, T(0));

        const TvConstView in_view{src, s_type, shape, strides};
        const TvDenoiseWorkspace ws{
            {p.data(), s_type, shape},
            {g.data(), s_type, shape},
            {d.data(), s_type, shape, strides},
            {out_buf.data(), s_type, shape, strides},
            {squared.data(), s_type, shape, strides},
            {norm.data(), s_type, shape, strides},
            {p.data(), s_type, shape},
            {g.data(), s_type, shape},
            {out_buf.data(), s_type, shape, strides},
            {norm.data(), s_type, shape, strides}
        };
        const TvDenoiseParameters params{
            weight, eps, max_iter,
            {TvReductionProfile::numpy_254_aligned_contiguous, 8192}
        };
        if (slimcv::tv_denoise_ineligibility(in_view, ws, params) == nullptr) {
            const auto res = slimcv::tv_denoise_finite_into(in_view, ws, params);
            if (res.input_alias) {
                std::copy_n(src, n, out_dst);
            } else {
                std::copy_n(out_buf.data(), n, out_dst);
            }
            return;
        }
        // Stage-wise Chambolle fallback for out-of-finite-loop parameters
        std::fill(p.begin(), p.end(), T(0));
        std::fill(d.begin(), d.end(), T(0));
        double E_prev = 0.0;
        const double tau = 1.0 / (2.0 * static_cast<double>(ndim));
        const TvConstPlanes p_read{p.data(), s_type, shape};
        const TvPlanes p_write{p.data(), s_type, shape};
        const TvConstPlanes g_read{g.data(), s_type, shape};
        const TvPlanes g_write{g.data(), s_type, shape};
        const TvView d_write{d.data(), s_type, shape, strides};
        const TvConstView out_read{out_buf.data(), s_type, shape, strides};
        const TvView norm_write{norm.data(), s_type, shape, strides};
        const TvConstView norm_read{norm.data(), s_type, shape, strides};

        for (std::size_t iter = 0; iter < max_iter; ++iter) {
            if (iter > 0) {
                slimcv::tv_chambolle_divergence_into(p_read, d_write);
                for (std::size_t k = 0; k < n; ++k) out_buf[k] = src[k] + d[k];
            } else {
                std::copy_n(src, n, out_buf.data());
            }
            double E = 0.0;
            for (std::size_t k = 0; k < n; ++k) E += static_cast<double>(d[k]) * static_cast<double>(d[k]);
            slimcv::tv_chambolle_gradient_into(out_read, g_write);
            slimcv::tv_chambolle_norm_into(g_read, norm_write);
            double E_g = 0.0;
            for (std::size_t k = 0; k < n; ++k) E_g += static_cast<double>(norm[k]);
            E += 2.0 * weight * E_g;
            if (iter > 0 && E_prev - E < eps * E_prev) break;
            E_prev = E;
            const double scale = tau / weight;
            for (std::size_t k = 0; k < n; ++k) {
                norm[k] = static_cast<T>(static_cast<double>(norm[k]) * scale + 1.0);
            }
            slimcv::tv_chambolle_dual_into(p_write, g_read, norm_read, tau);
        }
        std::copy_n(out_buf.data(), n, out_dst);
        return;
    }

    // Generic N-D Chambolle for rank > 4
    std::vector<std::size_t> strides(ndim);
    std::size_t st = 1;
    for (std::size_t ax = ndim; ax-- > 0;) {
        strides[ax] = st;
        st *= shape[ax];
    }
    std::vector<double> p(ndim * n, 0.0), g(ndim * n, 0.0), d(n, 0.0), out_buf(n, 0.0);
    double E_prev = 0.0;
    const double tau = 1.0 / (2.0 * static_cast<double>(ndim));
    for (std::size_t iter = 0; iter < max_iter; ++iter) {
        if (iter > 0) {
            std::fill(d.begin(), d.end(), 0.0);
            for (std::size_t ax = 0; ax < ndim; ++ax) {
                const std::size_t s = strides[ax];
                const std::size_t len = shape[ax];
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t coord = (i / s) % len;
                    double div_val = -p[ax * n + i];
                    if (coord > 0) div_val += p[ax * n + i - s];
                    d[i] += div_val;
                }
            }
            for (std::size_t i = 0; i < n; ++i) out_buf[i] = static_cast<double>(src[i]) + d[i];
        } else {
            for (std::size_t i = 0; i < n; ++i) out_buf[i] = static_cast<double>(src[i]);
        }
        double E = 0.0;
        for (std::size_t i = 0; i < n; ++i) E += d[i] * d[i];
        double E_g = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double norm2 = 0.0;
            for (std::size_t ax = 0; ax < ndim; ++ax) {
                const std::size_t s = strides[ax];
                const std::size_t coord = (i / s) % shape[ax];
                const double grad = (coord + 1 < shape[ax]) ? (out_buf[i + s] - out_buf[i]) : 0.0;
                g[ax * n + i] = grad;
                norm2 += grad * grad;
            }
            E_g += std::sqrt(norm2);
        }
        E += 2.0 * weight * E_g;
        if (iter > 0 && E_prev - E < eps * E_prev) break;
        E_prev = E;
        for (std::size_t i = 0; i < n; ++i) {
            double norm2 = 0.0;
            for (std::size_t ax = 0; ax < ndim; ++ax) norm2 += g[ax * n + i] * g[ax * n + i];
            const double denom = 1.0 + (tau / weight) * std::sqrt(norm2);
            for (std::size_t ax = 0; ax < ndim; ++ax) {
                p[ax * n + i] = (p[ax * n + i] - tau * g[ax * n + i]) / denom;
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) out_dst[i] = static_cast<T>(out_buf[i]);
}

WasmArray denoise_tv_chambolle(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    double weight, double eps, int max_num_iter, bool has_channels
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("denoise_tv_chambolle requires at least 1 dimension");
    }
    if (has_channels && view.shape.size() < 2) {
        throw std::invalid_argument("denoise_tv_chambolle with channel_axis requires ndim >= 2");
    }
    const std::size_t max_it = max_num_iter > 0 ? static_cast<std::size_t>(max_num_iter) : 0;

    auto run_typed = [&](auto tag) -> WasmArray {
        using T = decltype(tag);
        auto src = view_as_const<T>(view);
        WasmArray out = WasmArray::create<T>(view.shape);
        if (max_it == 0) {
            std::copy_n(src.data(), src.size(), out.mut_ptr<T>());
            return out;
        }
        if (!has_channels) {
            chambolle_single_plane(src.data(), view.shape, weight, eps, max_it, out.mut_ptr<T>());
            return out;
        }
        const std::size_t ch = view.shape.back();
        std::vector<std::size_t> spatial_shape(view.shape.begin(), view.shape.end() - 1);
        const std::size_t spatial_n = checked_numel(spatial_shape);
        std::vector<T> plane_in(spatial_n);
        std::vector<T> plane_out(spatial_n);
        T* dst = out.mut_ptr<T>();
        for (std::size_t c = 0; c < ch; ++c) {
            for (std::size_t i = 0; i < spatial_n; ++i) plane_in[i] = src[i * ch + c];
            chambolle_single_plane(plane_in.data(), spatial_shape, weight, eps, max_it, plane_out.data());
            for (std::size_t i = 0; i < spatial_n; ++i) dst[i * ch + c] = plane_out[i];
        }
        return out;
    };

    if (view.dtype == WasmDType::Float32) return run_typed(float{});
    return run_typed(double{});
}

WasmArray denoise_wavelet(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int spatial_rank, int filter_length, int levels,
    double sigma, bool automatic_sigma, bool soft, bool bayes, bool convert_ycbcr, bool rescale_sigma
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto rank = static_cast<std::size_t>(spatial_rank);
    if ((rank != 1 && rank != 2) || (view.shape.size() != rank && view.shape.size() != rank + 1)) {
        throw std::invalid_argument("denoise_wavelet supports 1D or 2D spatial axes");
    }
    if (filter_length != 2 && filter_length != 4)
        throw std::invalid_argument("unsupported wavelet filter length");
    const std::size_t channels = view.shape.size() == rank ? 1 : view.shape.back();
    const auto kind = filter_length == 4 ? WaveletKind::db2 : WaveletKind::haar;
    const auto run = [&]<class T>(const T* src, bool clip, bool negative) {
        auto out = WasmArray::create<T>(view.shape);
        auto* dst = out.template mut_ptr<T>();
        if (!slimcv::denoise_wavelet_nd(src, dst, {view.shape.data(), rank}, channels, kind, levels,
                                        sigma, automatic_sigma, soft, bayes, convert_ycbcr, rescale_sigma)) {
            throw std::runtime_error("denoise_wavelet failed");
        }
        if (clip) slimcv::detail::clip_integer_wavelet(dst, view.n, negative);
        return out;
    };
    if (view.dtype == WasmDType::Float32) return run(view.as_typed<float>(), false, false);
    if (view.dtype == WasmDType::Float64) return run(view.as_typed<double>(), false, false);

    // Keep the original range available until the explicit sigma is converted.
    const auto [dtype_min, dtype_max] = real_dtype_bounds(view.dtype);
    auto src = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    bool negative = false;
    if (rescale_sigma && !automatic_sigma && !src.empty()) {
        const auto [lo, hi] = std::minmax_element(src.begin(), src.end());
        negative = *lo < 0;
        sigma *= slimcv::detail::wavelet_sigma_scale(*lo, *hi, dtype_max);
    } else if (dtype_min < 0) {
        negative = std::any_of(src.begin(), src.end(), [](double x) { return x < 0; });
    }
    const double scale = 1.0 / dtype_max;
    for (double& x : src) x = std::clamp(x * scale, -1.0, 1.0);
    return run(src.data(), true, negative);
}

std::vector<double> estimate_sigma(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int spatial_rank, bool has_channels
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (spatial_rank != 1 && spatial_rank != 2) {
        throw std::invalid_argument("estimate_sigma supports 1D or 2D spatial axes");
    }
    const std::size_t rows = spatial_rank == 2 ? view.shape[0] : 1;
    const std::size_t cols = view.shape[static_cast<std::size_t>(spatial_rank - 1)];
    const std::size_t channels = has_channels ? view.shape[static_cast<std::size_t>(spatial_rank)] : 1;

    std::vector<double> sigmas(channels);
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        for (std::size_t c = 0; c < channels; ++c) {
            sigmas[c] = slimcv::estimate_sigma(src.data(), rows, cols, channels, c, spatial_rank == 2);
        }
    } else {
        auto src = view_as_const<double>(view);
        for (std::size_t c = 0; c < channels; ++c) {
            sigmas[c] = slimcv::estimate_sigma(src.data(), rows, cols, channels, c, spatial_rank == 2);
        }
    }
    return sigmas;
}

WasmArray inpaint_biharmonic(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_shape_js
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto mask = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_shape_js);
    if ((view.shape.size() != 2 && view.shape.size() != 3) ||
        mask.shape.size() != 2 ||
        mask.shape[0] != view.shape[0] || mask.shape[1] != view.shape[1]) {
        throw std::invalid_argument("inpaint_biharmonic requires matching 2D spatial shapes");
    }
    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    const std::size_t channels = view.shape.size() == 3 ? view.shape[2] : 1;

    std::vector<std::uint8_t> mask_bits;
    const std::uint8_t* mask_ptr_u8 = nullptr;
    if (mask.dtype == WasmDType::Bool) {
        mask_ptr_u8 = mask.as_typed<std::uint8_t>();
    } else {
        mask_bits.resize(mask.n);
        auto raw_mask = view_as_const<double>(mask);
        for (std::size_t i = 0; i < mask.n; ++i) {
            mask_bits[i] = (raw_mask[i] != 0.0) ? 1 : 0;
        }
        mask_ptr_u8 = mask_bits.data();
    }

    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>(view.shape);
        if (!slimcv::inpaint_biharmonic(src.data(), mask_ptr_u8, out.mut_ptr<float>(),
                                           rows, cols, channels)) {
            throw std::runtime_error("inpaint_biharmonic failed");
        }
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    if (!slimcv::inpaint_biharmonic(src.data(), mask_ptr_u8, out.mut_ptr<double>(),
                                       rows, cols, channels)) {
        throw std::runtime_error("inpaint_biharmonic failed");
    }
    return out;
}

WasmArray richardson_lucy(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t psf_ptr, int psf_dt, const std::vector<double>& psf_shape_js,
    int num_iter, bool clip, double filter_epsilon
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto psf = WasmInputView::from_wasm_heap(psf_ptr, psf_dt, psf_shape_js);
    if (img.shape.size() != 2 || psf.shape.size() != 2) {
        throw std::invalid_argument("richardson_lucy requires 2D image and 2D psf");
    }
    if (num_iter < 0) {
        throw std::invalid_argument("richardson_lucy requires num_iter >= 0");
    }
    const std::size_t rows = img.shape[0], cols = img.shape[1];
    const std::size_t pr = psf.shape[0], pc = psf.shape[1];

    if (img.dtype == WasmDType::Float32 && psf.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(img);
        auto kernel = view_as_const<float>(psf);
        WasmArray out = WasmArray::create<float>(img.shape);
        if (!slimcv::richardson_lucy(src.data(), kernel.data(), out.mut_ptr<float>(),
                                        rows, cols, pr, pc, num_iter, clip, filter_epsilon)) {
            throw std::runtime_error("richardson_lucy failed");
        }
        return out;
    }
    auto src = view_as_const<double>(img);
    auto kernel = view_as_const<double>(psf);
    WasmArray out = WasmArray::create<double>(img.shape);
    if (!slimcv::richardson_lucy(src.data(), kernel.data(), out.mut_ptr<double>(),
                                    rows, cols, pr, pc, num_iter, clip, filter_epsilon)) {
        throw std::runtime_error("richardson_lucy failed");
    }
    return out;
}

WasmArray unwrap_phase(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    bool deterministic
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.empty() || view.shape.size() > 3) {
        throw std::invalid_argument("unwrap_phase requires 1D, 2D, or 3D input");
    }
    const int rank = static_cast<int>(view.shape.size());
    const std::size_t depth = rank == 3 ? view.shape[0] : 1;
    const std::size_t rows = rank >= 2 ? view.shape[static_cast<std::size_t>(rank - 2)] : 1;
    const std::size_t cols = view.shape[static_cast<std::size_t>(rank - 1)];

    WasmArray out = WasmArray::create<double>(view.shape);
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        if (!slimcv::unwrap_phase(src.data(), out.mut_ptr<double>(), depth, rows, cols, rank, deterministic)) {
            throw std::runtime_error("unwrap_phase failed");
        }
        return out;
    }
    auto src = view_as_const<double>(view);
    if (!slimcv::unwrap_phase(src.data(), out.mut_ptr<double>(), depth, rows, cols, rank, deterministic)) {
        throw std::runtime_error("unwrap_phase failed");
    }
    return out;
}

WasmArray wiener(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t psf_ptr, int psf_dt, const std::vector<double>& psf_shape_js,
    double balance, bool has_reg,
    std::uintptr_t reg_ptr, int reg_dt, const std::vector<double>& reg_shape_js,
    bool clip
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto psf = WasmInputView::from_wasm_heap(psf_ptr, psf_dt, psf_shape_js);
    if (img.shape.empty() || psf.shape.size() != img.shape.size()) {
        throw std::invalid_argument("wiener requires matching image and psf dimensions");
    }
    RestorationShape spec_shape = img.shape;
    spec_shape.back() = spec_shape.back() / 2 + 1;
    const std::size_t spec_n = checked_numel(spec_shape);
    const int workers = std::max(1, slimcv::get_num_threads());

    auto run_typed = [&](auto tag) -> WasmArray {
        using T = decltype(tag);
        auto src = view_as_const<T>(img);
        auto kernel = view_as_const<T>(psf);
        std::vector<std::complex<T>> tf(spec_n);
        slimcv::restoration_transfer(kernel.data(), psf.shape, img.shape, tf.data(), workers);

        std::vector<T> reg_vec;
        const T* reg_ptr_t = nullptr;
        if (has_reg) {
            const auto reg = WasmInputView::from_wasm_heap(reg_ptr, reg_dt, reg_shape_js);
            if (reg.shape.size() != img.shape.size()) {
                throw std::invalid_argument("wiener regularizer rank mismatch");
            }
            if (reg.dtype == WasmDType::Complex64 || reg.dtype == WasmDType::Complex128) {
                reg_vec.resize(spec_n);
                if (reg.dtype == WasmDType::Complex64) {
                    const auto* p = reg.as_typed<std::complex<float>>();
                    for (std::size_t i = 0; i < spec_n; ++i) reg_vec[i] = static_cast<T>(p[i].real());
                } else {
                    const auto* p = reg.as_typed<std::complex<double>>();
                    for (std::size_t i = 0; i < spec_n; ++i) reg_vec[i] = static_cast<T>(p[i].real());
                }
            } else {
                auto r_real = view_as_const<T>(reg);
                std::vector<std::complex<T>> reg_tf(spec_n);
                slimcv::restoration_transfer(r_real.data(), reg.shape, img.shape, reg_tf.data(), workers);
                reg_vec.resize(spec_n);
                for (std::size_t i = 0; i < spec_n; ++i) reg_vec[i] = reg_tf[i].real();
            }
            reg_ptr_t = reg_vec.data();
        }

        WasmArray out = WasmArray::create<T>(img.shape);
        if (!slimcv::restoration_wiener(src.data(), img.shape, tf.data(), reg_ptr_t,
                                           static_cast<T>(balance), clip, out.mut_ptr<T>(), workers)) {
            throw std::runtime_error("wiener deconvolution failed");
        }
        return out;
    };

    if (img.dtype == WasmDType::Float32) return run_typed(float{});
    return run_typed(double{});
}

RestorationUnsupervisedResult unsupervised_wiener(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t psf_ptr, int psf_dt, const std::vector<double>& psf_shape_js,
    bool has_reg, std::uintptr_t reg_ptr, int reg_dt, const std::vector<double>& reg_shape_js,
    int max_num_iter, int min_num_iter, int burnin, double threshold, bool clip,
    bool has_seed, double seed_val
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto psf = WasmInputView::from_wasm_heap(psf_ptr, psf_dt, psf_shape_js);
    if (img.shape.size() != 2 || psf.shape.size() != 2) {
        throw std::invalid_argument("unsupervised_wiener requires 2D image and 2D psf");
    }
    if (max_num_iter <= 0 || burnin < 0 || max_num_iter <= burnin + 1) {
        throw std::invalid_argument("unsupervised_wiener invalid iteration bounds");
    }
    const std::size_t h = img.shape[0];
    const std::size_t w = img.shape[1];
    const RestorationShape spec_shape{h, w / 2 + 1};
    const std::size_t spec_n = h * (w / 2 + 1);
    const int workers = std::max(1, slimcv::get_num_threads());

    std::uint64_t seed = has_seed ? static_cast<std::uint64_t>(seed_val) : std::random_device{}();
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> std_norm(0.0, 1.0);

    auto run_typed = [&](auto tag) -> RestorationUnsupervisedResult {
        using T = decltype(tag);
        auto src = view_as_const<T>(img);
        auto kernel = view_as_const<T>(psf);
        std::vector<std::complex<T>> transfer(spec_n);
        slimcv::restoration_transfer(kernel.data(), psf.shape, img.shape, transfer.data(), workers);

        std::vector<T> regularizer(spec_n);
        if (has_reg) {
            const auto reg = WasmInputView::from_wasm_heap(reg_ptr, reg_dt, reg_shape_js);
            auto r_real = view_as_const<T>(reg);
            std::vector<std::complex<T>> reg_tf(spec_n);
            slimcv::restoration_transfer(r_real.data(), reg.shape, img.shape, reg_tf.data(), workers);
            for (std::size_t i = 0; i < spec_n; ++i) regularizer[i] = reg_tf[i].real();
        } else {
            slimcv::restoration_laplacian(img.shape, regularizer.data());
        }

        std::vector<std::complex<T>> data(spec_n);
        slimcv::restoration_gibbs_forward(src.data(), img.shape, data.data(), workers);

        std::vector<T> power(spec_n);
        std::vector<T> reg_power(spec_n);
        for (std::size_t i = 0; i < spec_n; ++i) {
            power[i] = transfer[i].real() * transfer[i].real() + transfer[i].imag() * transfer[i].imag();
            reg_power[i] = regularizer[i] * regularizer[i];
        }

        std::vector<double> normals(2 * spec_n);
        std::vector<std::complex<T>> total(spec_n, std::complex<T>(0, 0));
        const double noise_shape = static_cast<double>(img.n) / 2.0;
        const double prior_shape = static_cast<double>(img.n - 1) / 2.0;
        std::vector<double> noise_chain{1.0};
        std::vector<double> prior_chain{1.0};
        int count = 0;
        for (int iter = 0; iter < max_num_iter; ++iter) {
            for (std::size_t i = 0; i < 2 * spec_n; ++i) normals[i] = std_norm(rng);
            count = iter - burnin;
            const bool measure_delta = (iter > min_num_iter) && (threshold > 0.0);
            const auto acc = slimcv::restoration_gibbs_accumulate(
                data.data(), transfer.data(), regularizer.data(),
                power.data(), reg_power.data(),
                static_cast<T>(noise_chain.back()), static_cast<T>(prior_chain.back()),
                normals.data(), h, spec_shape[1],
                static_cast<std::size_t>(std::max(0, count)),
                total.data(), measure_delta);
            const double noise_norm = acc[0];
            const double prior_norm = acc[1];
            const double delta = acc[2];
            std::gamma_distribution<double> g_noise(noise_shape, 2.0 / static_cast<double>(static_cast<T>(noise_norm)));
            std::gamma_distribution<double> g_prior(prior_shape, 2.0 / static_cast<double>(static_cast<T>(prior_norm)));
            noise_chain.push_back(g_noise(rng));
            prior_chain.push_back(g_prior(rng));
            if (measure_delta && delta < threshold) break;
        }
        if (count > 0) {
            const T inv_c = T(1) / static_cast<T>(count);
            for (auto& v : total) v *= inv_c;
        }
        WasmArray out = WasmArray::create<T>(img.shape);
        slimcv::restoration_gibbs_inverse(total.data(), img.shape, out.mut_ptr<T>(), workers);
        if (clip) {
            T* dst = out.mut_ptr<T>();
            for (std::size_t i = 0; i < img.n; ++i) {
                dst[i] = std::clamp(dst[i], T(-1), T(1));
            }
        }
        return {std::move(out), std::move(noise_chain), std::move(prior_chain)};
    };

    if (img.dtype == WasmDType::Float32) return run_typed(float{});
    return run_typed(double{});
}

WasmArray interpolate(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::size_t spatial_rank
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>(view.shape);
        slimcv::restoration_interpolate(src.data(), view.shape, spatial_rank, out.mut_ptr<float>());
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    slimcv::restoration_interpolate(src.data(), view.shape, spatial_rank, out.mut_ptr<double>());
    return out;
}

WasmArray interpolate_phase(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::size_t phase_row, std::size_t phase_col, std::size_t stride
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2 || stride == 0) {
        throw std::invalid_argument("interpolate_phase requires 2D image and stride > 0");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    const std::size_t out_h = phase_row < h ? 1 + (h - 1 - phase_row) / stride : 0;
    const std::size_t out_w = phase_col < w ? 1 + (w - 1 - phase_col) / stride : 0;
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>({out_h, out_w});
        slimcv::restoration_interpolate_phase(src.data(), h, w, {phase_row, phase_col}, stride, out.mut_ptr<float>());
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>({out_h, out_w});
    slimcv::restoration_interpolate_phase(src.data(), h, w, {phase_row, phase_col}, stride, out.mut_ptr<double>());
    return out;
}

WasmArray roll(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& shifts_js
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (shifts_js.size() != view.shape.size()) {
        throw std::invalid_argument("roll shift rank mismatch");
    }
    RestorationShape shifts(view.shape.size());
    for (std::size_t d = 0; d < view.shape.size(); ++d) {
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(view.shape[d]);
        const std::ptrdiff_t s = static_cast<std::ptrdiff_t>(shifts_js[d]);
        std::ptrdiff_t m = n > 0 ? (s % n) : 0;
        if (m < 0) m += n;
        shifts[d] = static_cast<std::size_t>(m);
    }
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>(view.shape);
        slimcv::restoration_roll(src.data(), view.shape, shifts, out.mut_ptr<float>(), false);
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    slimcv::restoration_roll(src.data(), view.shape, shifts, out.mut_ptr<double>(), false);
    return out;
}

} // namespace slimcv::wasm::restoration

EMSCRIPTEN_BINDINGS(slimcv_restoration) {
    using namespace emscripten;
    using namespace slimcv::wasm::restoration;

    class_<RestorationUnsupervisedResult>("restoration_UnsupervisedResult")
        .property("image", &RestorationUnsupervisedResult::image)
        .property("noise", &RestorationUnsupervisedResult::noise)
        .property("prior", &RestorationUnsupervisedResult::prior);

    function("restoration_ball_kernel", &ball_kernel);
    function("restoration_ellipsoid_kernel", &ellipsoid_kernel);
    function("restoration_rolling_ball", &rolling_ball);
    function("restoration_rolling_ball_parabolic", &rolling_ball_parabolic);
    function("restoration_rolling_ball_fast", &rolling_ball_fast);
    function("restoration_denoise_bilateral", &denoise_bilateral);
    function("restoration_denoise_nl_means", &denoise_nl_means);
    function("restoration_denoise_tv_bregman", &denoise_tv_bregman);
    function("restoration_denoise_tv_chambolle", &denoise_tv_chambolle);
    function("restoration_denoise_wavelet", &denoise_wavelet);
    function("restoration_estimate_sigma", &estimate_sigma);
    function("restoration_inpaint_biharmonic", &inpaint_biharmonic);
    function("restoration_richardson_lucy", &richardson_lucy);
    function("restoration_unwrap_phase", &unwrap_phase);
    function("restoration_wiener", &wiener);
    function("restoration_unsupervised_wiener", &unsupervised_wiener);
    function("restoration_interpolate", &interpolate);
    function("restoration_interpolate_phase", &interpolate_phase);
    function("restoration_roll", &roll);
}
