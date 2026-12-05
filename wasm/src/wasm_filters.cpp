#include "wasm_capi_detail.hpp"
#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "fft_internal.hpp"
#include "window_internal.hpp"
#include "slimcv/adaptive.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/farid.hpp"
#include "slimcv/frangi.hpp"
#include "slimcv/gabor.hpp"
#include "slimcv/gabor_filter.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/hessian.hpp"
#include "slimcv/hysteresis.hpp"
#include "slimcv/image.hpp"
#include "slimcv/li.hpp"
#include "slimcv/local_threshold.hpp"
#include "slimcv/median.hpp"
#include "slimcv/meijering.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/rank_order.hpp"
#include "slimcv/sato.hpp"
#include "slimcv/small_edge.hpp"
#include "slimcv/sparse.hpp"
#include "slimcv/threshold.hpp"
#include <emscripten/bind.h>
#include <emscripten/val.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::filters {

namespace {

GaussianBorder parse_gaussian_border(const std::string& mode) {
    if (mode == "reflect" || mode == "grid-mirror") return GaussianBorder::reflect;
    if (mode == "constant" || mode == "grid-constant") return GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return GaussianBorder::nearest;
    if (mode == "mirror") return GaussianBorder::mirror;
    if (mode == "wrap" || mode == "grid-wrap") return GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported boundary mode: " + mode);
}

FaridBorder parse_farid_border(const std::string& mode) {
    if (mode == "reflect" || mode == "grid-mirror") return FaridBorder::reflect;
    if (mode == "constant" || mode == "grid-constant") return FaridBorder::constant;
    if (mode == "nearest" || mode == "edge") return FaridBorder::nearest;
    if (mode == "mirror") return FaridBorder::mirror;
    if (mode == "wrap" || mode == "grid-wrap") return FaridBorder::wrap;
    throw std::invalid_argument("Unsupported boundary mode: " + mode);
}

std::vector<double> hessian_weights(double sigma, std::size_t radius, bool derivative) {
    const std::size_t len = 2 * radius + 1;
    std::vector<double> phi(len);
    const double variance = sigma * sigma;
    double total = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        const double pos = static_cast<double>(i) - static_cast<double>(radius);
        const double val = std::exp(-0.5 / variance * (pos * pos));
        phi[i] = val;
        total += val;
    }
    for (double& v : phi) {
        v /= total;
    }
    if (!derivative) {
        std::reverse(phi.begin(), phi.end());
        return phi;
    }
    std::vector<double> out(len);
    for (std::size_t i = 0; i < len; ++i) {
        const double pos = static_cast<double>(i) - static_cast<double>(radius);
        out[i] = (-pos / variance) * phi[i];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<double> gaussian_weights(double sigma, double truncate) {
    const std::size_t radius = static_cast<std::size_t>(truncate * sigma + 0.5);
    return hessian_weights(sigma, radius, false);
}

std::vector<std::vector<HessianPass>> build_hessian_plans(
    std::size_t ndim,
    double sigma,
    const std::vector<GaussianBorder>& borders,
    double cval,
    bool gaussian_derivatives) {
    const double truncate = gaussian_derivatives ? (sigma > 1.0 ? 8.0 : 100.0) : 4.0;
    const double scaled = gaussian_derivatives ? (sigma / std::sqrt(2.0)) : sigma;
    std::vector<std::vector<HessianPass>> plans;
    const std::size_t n_derivs = gaussian_derivatives ? ndim : 1;
    for (std::size_t d_idx = 0; d_idx < n_derivs; ++d_idx) {
        std::vector<HessianPass> passes;
        for (std::size_t axis = 0; axis < ndim; ++axis) {
            if (scaled <= 1e-15) continue;
            const std::size_t radius = static_cast<std::size_t>(truncate * scaled + 0.5);
            const bool deriv = gaussian_derivatives && (axis == d_idx);
            HessianPass p;
            p.filter.axis = axis;
            p.filter.weights = hessian_weights(scaled, radius, deriv);
            p.filter.border = borders[axis];
            p.filter.cval = cval;
            p.derivative = deriv;
            passes.push_back(std::move(p));
        }
        plans.push_back(std::move(passes));
    }
    return plans;
}

std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
    const std::size_t ndim = std::max(a.size(), b.size());
    std::vector<std::size_t> out(ndim, 1);
    for (std::size_t i = 0; i < ndim; ++i) {
        const std::size_t da = (i < ndim - a.size()) ? 1 : a[i - (ndim - a.size())];
        const std::size_t db = (i < ndim - b.size()) ? 1 : b[i - (ndim - b.size())];
        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("Operands could not be broadcast together");
        }
        out[i] = (da == 0 || db == 0) ? 0 : std::max(da, db);
    }
    return out;
}

std::vector<std::ptrdiff_t> broadcast_element_strides(
    const std::vector<std::size_t>& src_shape,
    const std::vector<std::size_t>& dst_shape) {
    const std::size_t dst_ndim = dst_shape.size();
    const std::size_t src_ndim = src_shape.size();
    if (src_ndim > dst_ndim) {
        throw std::invalid_argument("Cannot broadcast higher-rank array to lower rank");
    }
    const auto dense = slimcv::wasm::c_element_strides(src_shape);
    std::vector<std::ptrdiff_t> out(dst_ndim, 0);
    const std::size_t offset = dst_ndim - src_ndim;
    for (std::size_t i = 0; i < src_ndim; ++i) {
        if (src_shape[i] == dst_shape[offset + i]) {
            out[offset + i] = static_cast<std::ptrdiff_t>(dense[i]);
        } else if (src_shape[i] == 1) {
            out[offset + i] = 0;
        } else {
            throw std::invalid_argument("Shapes are not broadcast-compatible");
        }
    }
    return out;
}

void erode_and_apply_mask(WasmArray& out, const WasmInputView& mask_view) {
    if (out.numel() == 0) return;
    if (mask_view.shape.empty()) {
        // Scalar mask: if zero, zero the entire output.
        std::uint8_t b = 0;
        if (mask_view.n > 0) {
            slimcv::convert_into(mask_view.ptr, &b, 1, to_pixel_type(mask_view.dtype), PixelType::boolean);
        }
        if (b == 0) {
            std::memset(out.bytes.data(), 0, out.bytes.size());
        }
        return;
    }
    if (mask_view.n == 0) {
        throw std::invalid_argument("Mask cannot be empty");
    }

    // Convert mask to contiguous uint8 boolean (0 or 1).
    std::vector<std::uint8_t> mask_bool(mask_view.n);
    if (mask_view.dtype == WasmDType::Bool || mask_view.dtype == WasmDType::UInt8) {
        const auto* p = mask_view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < mask_view.n; ++i) mask_bool[i] = p[i] ? 1 : 0;
    } else if (mask_view.dtype == WasmDType::Float32) {
        const auto* p = mask_view.as_typed<float>();
        for (std::size_t i = 0; i < mask_view.n; ++i) mask_bool[i] = (p[i] != 0.0f) ? 1 : 0;
    } else {
        auto reals = view_as_const<double>(mask_view);
        for (std::size_t i = 0; i < mask_view.n; ++i) mask_bool[i] = (reals[i] != 0.0) ? 1 : 0;
    }

    const std::size_t mndim = mask_view.shape.size();
    const auto mstrides = slimcv::wasm::c_element_strides(mask_view.shape);
    std::vector<MorphologyFootprint> plans;
    if (mndim <= 3) {
        MorphologyFootprint fp;
        fp.iterations = 1;
        fp.scipy_separable = true;
        std::size_t total = 1;
        for (std::size_t d = 0; d < mndim; ++d) total *= 3;
        fp.offsets.reserve(total);
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::size_t rem = idx;
            std::ptrdiff_t off = 0;
            for (std::size_t d = mndim; d-- > 0;) {
                const std::ptrdiff_t c = static_cast<std::ptrdiff_t>(rem % 3) - 1;
                rem /= 3;
                off += c * static_cast<std::ptrdiff_t>(mstrides[d]);
            }
            fp.offsets.push_back(off);
        }
        plans.push_back(std::move(fp));
    } else {
        for (std::size_t axis = 0; axis < mndim; ++axis) {
            MorphologyFootprint fp;
            fp.iterations = 1;
            fp.scipy_separable = true;
            const std::ptrdiff_t s = static_cast<std::ptrdiff_t>(mstrides[axis]);
            fp.offsets = {-s, 0, s};
            plans.push_back(std::move(fp));
        }
    }

    std::vector<std::uint8_t> eroded(mask_view.n, 0);
    slimcv::morphology_into(mask_bool.data(), eroded.data(), PixelType::boolean, PixelType::boolean,
                               mask_view.shape, plans, MorphologyOp::binary_erosion, MorphologyMode::minimum, 0.0);

    // Broadcast eroded mask to out.shape and zero masked pixels.
    const auto bstrides = broadcast_element_strides(mask_view.shape, out.shape);
    const std::size_t n = out.numel();
    const std::size_t ndim = out.shape.size();
    std::vector<std::size_t> coord(ndim, 0);

    if (out.dtype == WasmDType::Float32) {
        float* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < n; ++i) {
            std::ptrdiff_t m_off = 0;
            for (std::size_t d = 0; d < ndim; ++d) m_off += static_cast<std::ptrdiff_t>(coord[d]) * bstrides[d];
            if (eroded[static_cast<std::size_t>(m_off)] == 0) dst[i] = 0.0f;
            for (std::size_t d = ndim; d-- > 0;) {
                if (++coord[d] < out.shape[d]) break;
                coord[d] = 0;
            }
        }
    } else if (out.dtype == WasmDType::Float64) {
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < n; ++i) {
            std::ptrdiff_t m_off = 0;
            for (std::size_t d = 0; d < ndim; ++d) m_off += static_cast<std::ptrdiff_t>(coord[d]) * bstrides[d];
            if (eroded[static_cast<std::size_t>(m_off)] == 0) dst[i] = 0.0;
            for (std::size_t d = ndim; d-- > 0;) {
                if (++coord[d] < out.shape[d]) break;
                coord[d] = 0;
            }
        }
    }
}

std::ptrdiff_t map_border(std::ptrdiff_t x, std::size_t len, GaussianBorder mode) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    if (x >= 0 && x < n) return x;
    if (mode == GaussianBorder::constant) return -1;
    if (mode == GaussianBorder::nearest) return std::clamp<std::ptrdiff_t>(x, 0, n - 1);
    if (mode == GaussianBorder::wrap) {
        x %= n;
        return x < 0 ? x + n : x;
    }
    if (n == 1) return 0;
    const std::ptrdiff_t period = (mode == GaussianBorder::reflect) ? 2 * n : 2 * (n - 1);
    x %= period;
    if (x < 0) x += period;
    if (x < n) return x;
    return (mode == GaussianBorder::reflect) ? (period - 1 - x) : (period - x);
}

template <typename T>
void convolve_1d_3tap(const T* src, T* dst, const std::vector<std::size_t>& shape, std::size_t axis,
                      const std::array<double, 3>& w, GaussianBorder border, double cval) {
    const std::size_t ndim = shape.size();
    const auto strides = slimcv::wasm::c_element_strides(shape);
    const std::size_t stride = strides[axis];
    const std::size_t axis_len = shape[axis];
    std::size_t total = 1;
    for (std::size_t d : shape) total *= d;

    for (std::size_t i = 0; i < total; ++i) {
        const std::size_t coord = (i / stride) % axis_len;
        double acc = 0.0;
        for (int k = -1; k <= 1; ++k) {
            const std::ptrdiff_t mapped = map_border(static_cast<std::ptrdiff_t>(coord) + k, axis_len, border);
            const double val = (mapped < 0)
                                   ? cval
                                   : static_cast<double>(src[i + (mapped - static_cast<std::ptrdiff_t>(coord)) * static_cast<std::ptrdiff_t>(stride)]);
            acc += val * w[static_cast<std::size_t>(k + 1)];
        }
        dst[i] = static_cast<T>(acc);
    }
}

struct HistogramData {
    std::vector<double> counts;
    std::vector<double> centers;
    bool float_centers = false;
    bool constant = false;
    double constant_val = 0.0;
    double bin_width = std::numeric_limits<double>::quiet_NaN();
};

HistogramData prepare_histogram(
    bool has_img, const WasmInputView& img, std::size_t nbins,
    bool has_hist, const WasmInputView& h_counts, const WasmInputView& h_centers,
    bool trim_zeros) {
    HistogramData out;
    if (has_hist) {
        if (h_counts.shape.size() != 1 || h_counts.n == 0) {
            throw std::invalid_argument("Histogram counts must be a nonempty 1D array");
        }
        const auto raw_counts = view_as_const<double>(h_counts);
        ConstTypedView<double> raw_centers_view;
        const bool has_centers = (h_centers.n > 0);
        if (has_centers) {
            if (h_centers.shape.size() != 1 || h_centers.n != h_counts.n) {
                throw std::invalid_argument("Histogram counts and centers must have equal length");
            }
            raw_centers_view = view_as_const<double>(h_centers);
            out.float_centers = (h_centers.dtype == WasmDType::Float32);
        }
        for (double c : raw_counts) {
            if (!std::isfinite(c) || c < 0.0) throw std::invalid_argument("Histogram counts must be finite and nonnegative");
        }
        std::size_t start = 0;
        std::size_t stop = raw_counts.size();
        if (trim_zeros) {
            while (start < stop && raw_counts[start] == 0.0) ++start;
            while (stop > start && raw_counts[stop - 1] == 0.0) --stop;
            if (start >= stop) throw std::invalid_argument("Histogram has no nonzero counts");
        }
        out.counts.assign(raw_counts.begin() + static_cast<std::ptrdiff_t>(start),
                          raw_counts.begin() + static_cast<std::ptrdiff_t>(stop));
        if (has_centers) {
            out.centers.assign(raw_centers_view.begin() + static_cast<std::ptrdiff_t>(start),
                               raw_centers_view.begin() + static_cast<std::ptrdiff_t>(stop));
        } else {
            out.centers.resize(stop - start);
            for (std::size_t i = start; i < stop; ++i) out.centers[i - start] = static_cast<double>(i);
        }
        if (out.centers.size() > 1) out.bin_width = out.centers[1] - out.centers[0];
        return out;
    }

    if (!has_img) {
        throw std::invalid_argument("Either image or hist must be provided.");
    }
    if (img.n == 0) {
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    }
    if (img.dtype == WasmDType::UInt8) {
        const auto hist256 = slimcv::histogram_u8(img.as_typed<std::uint8_t>(), 1, img.n);
        std::size_t first = 0;
        std::size_t last = 255;
        while (first < 256 && hist256[first] == 0) ++first;
        while (last > first && hist256[last] == 0) --last;
        for (std::size_t i = first; i <= last; ++i) {
            out.counts.push_back(static_cast<double>(hist256[i]));
            out.centers.push_back(static_cast<double>(i));
        }
        if (out.centers.size() == 1) {
            out.constant = true;
            out.constant_val = out.centers[0];
        } else {
            out.bin_width = 1.0;
        }
        return out;
    }

    if (nbins < 1) {
        throw std::invalid_argument("`bins` must be positive, when an integer");
    }

    if (img.dtype == WasmDType::Float32) {
        const float* p = img.as_typed<float>();
        const auto bounds = slimcv::intensity_bounds(p, img.n, 1);
        double low = bounds.first, high = bounds.second;
        if (!std::isfinite(low) || !std::isfinite(high)) {
            throw std::invalid_argument("autodetected range is not finite");
        }
        if (low == high) {
            out.constant = true;
            out.constant_val = low;
            low -= 0.5;
            high += 0.5;
        }
        std::vector<float> edges(nbins + 1);
        for (std::size_t i = 0; i <= nbins; ++i) {
            edges[i] = static_cast<float>(low + (high - low) * (static_cast<double>(i) / static_cast<double>(nbins)));
        }
        edges[nbins] = static_cast<float>(high);
        const auto counts = slimcv::histogram_edges(p, img.n, edges.data(), nbins);
        out.counts.resize(nbins);
        out.centers.resize(nbins);
        out.float_centers = true;
        for (std::size_t i = 0; i < nbins; ++i) {
            out.counts[i] = static_cast<double>(counts[i]);
            out.centers[i] = static_cast<double>(static_cast<float>((edges[i] + edges[i + 1]) * 0.5f));
        }
    } else {
        const auto buf = view_as_const<double>(img);
        const auto bounds = slimcv::intensity_bounds(buf.data(), buf.size(), 1);
        double low = bounds.first, high = bounds.second;
        if (!std::isfinite(low) || !std::isfinite(high)) {
            throw std::invalid_argument("autodetected range is not finite");
        }
        if (low == high) {
            out.constant = true;
            out.constant_val = low;
            low -= 0.5;
            high += 0.5;
        }
        std::vector<double> edges(nbins + 1);
        for (std::size_t i = 0; i <= nbins; ++i) {
            edges[i] = low + (high - low) * (static_cast<double>(i) / static_cast<double>(nbins));
        }
        edges[nbins] = high;
        const auto counts = slimcv::histogram_edges(buf.data(), buf.size(), edges.data(), nbins);
        out.counts.resize(nbins);
        out.centers.resize(nbins);
        for (std::size_t i = 0; i < nbins; ++i) {
            out.counts[i] = static_cast<double>(counts[i]);
            out.centers[i] = (edges[i] + edges[i + 1]) * 0.5;
        }
    }
    if (out.centers.size() > 1) out.bin_width = out.centers[1] - out.centers[0];
    return out;
}

void compute_gabor_dims(double frequency, double theta, double bandwidth,
                        bool has_sx, double sx_in, bool has_sy, double sy_in,
                        double n_stds, double& sx, double& sy,
                        std::size_t& height, std::size_t& width,
                        double& ct, double& st) {
    if (!std::isfinite(frequency) || !std::isfinite(theta) || !std::isfinite(bandwidth) ||
        !std::isfinite(n_stds)) {
        throw std::invalid_argument("Gabor parameters must be finite");
    }
    const double factor = (1.0 / 3.14159265358979323846) * std::sqrt(std::log(2.0) / 2.0) *
                          (std::pow(2.0, bandwidth) + 1.0) / (std::pow(2.0, bandwidth) - 1.0);
    sx = has_sx ? sx_in : (factor / frequency);
    sy = has_sy ? sy_in : (factor / frequency);
    if (!std::isfinite(sx) || !std::isfinite(sy) || sx <= 0.0 || sy <= 0.0) {
        throw std::invalid_argument("Invalid Gabor sigma values");
    }
    ct = std::cos(theta);
    st = std::sin(theta);
    const double rx = std::ceil(std::max({std::abs(n_stds * sx * ct), std::abs(n_stds * sy * st), 1.0}));
    const double ry = std::ceil(std::max({std::abs(n_stds * sy * ct), std::abs(n_stds * sx * st), 1.0}));
    const std::size_t x0 = static_cast<std::size_t>(rx);
    const std::size_t y0 = static_cast<std::size_t>(ry);
    height = 2 * y0 + 1;
    width = 2 * x0 + 1;
}

template <typename InT, typename OutT>
void gaussian_vertical_row(const InT* const* rows, OutT* dst, std::size_t w,
                           const double* weights, std::size_t radius, double scale) {
    const double cw = weights[radius] * scale;
    std::size_t x = 0;
#ifdef __wasm_simd128__
    if constexpr (std::is_same_v<InT, double> && std::is_same_v<OutT, double>) {
        const v128_t cw_v = wasm_f64x2_splat(cw);
        const double* center_row = rows[radius];
        for (; x + 4 <= w; x += 4) {
            v128_t acc0 = wasm_f64x2_mul(wasm_v128_load(center_row + x), cw_v);
            v128_t acc1 = wasm_f64x2_mul(wasm_v128_load(center_row + x + 2), cw_v);
            for (std::size_t j = 0; j < radius; ++j) {
                const v128_t wv = wasm_f64x2_splat(weights[j] * scale);
                const double* lo_r = rows[j];
                const double* hi_r = rows[2 * radius - j];
                const v128_t s0 = wasm_f64x2_add(wasm_v128_load(lo_r + x), wasm_v128_load(hi_r + x));
                const v128_t s1 = wasm_f64x2_add(wasm_v128_load(lo_r + x + 2), wasm_v128_load(hi_r + x + 2));
                acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(s0, wv));
                acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(s1, wv));
            }
            wasm_v128_store(dst + x, acc0);
            wasm_v128_store(dst + x + 2, acc1);
        }
        for (; x + 2 <= w; x += 2) {
            v128_t acc = wasm_f64x2_mul(wasm_v128_load(center_row + x), cw_v);
            for (std::size_t j = 0; j < radius; ++j) {
                const v128_t wv = wasm_f64x2_splat(weights[j] * scale);
                const v128_t s = wasm_f64x2_add(wasm_v128_load(rows[j] + x),
                                                wasm_v128_load(rows[2 * radius - j] + x));
                acc = wasm_f64x2_add(acc, wasm_f64x2_mul(s, wv));
            }
            wasm_v128_store(dst + x, acc);
        }
    } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) {
        const v128_t cw_v = wasm_f64x2_splat(cw);
        const float* center_row = rows[radius];
        for (; x + 4 <= w; x += 4) {
            const v128_t c4 = wasm_v128_load(center_row + x);
            v128_t acc0 = wasm_f64x2_mul(wasm_f64x2_promote_low_f32x4(c4), cw_v);
            v128_t acc1 = wasm_f64x2_mul(
                wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(c4, c4, 2, 3, 2, 3)), cw_v);
            for (std::size_t j = 0; j < radius; ++j) {
                const v128_t wv = wasm_f64x2_splat(weights[j] * scale);
                const v128_t l4 = wasm_v128_load(rows[j] + x);
                const v128_t r4 = wasm_v128_load(rows[2 * radius - j] + x);
                const v128_t s0 = wasm_f64x2_add(wasm_f64x2_promote_low_f32x4(l4),
                                                 wasm_f64x2_promote_low_f32x4(r4));
                const v128_t s1 = wasm_f64x2_add(
                    wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(l4, l4, 2, 3, 2, 3)),
                    wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(r4, r4, 2, 3, 2, 3)));
                acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(s0, wv));
                acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(s1, wv));
            }
            const v128_t d0 = wasm_f32x4_demote_f64x2_zero(acc0);
            const v128_t d1 = wasm_f32x4_demote_f64x2_zero(acc1);
            wasm_v128_store(dst + x, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
        }
    } else if constexpr (std::is_same_v<InT, std::uint8_t> &&
                         (std::is_same_v<OutT, double> || std::is_same_v<OutT, float>)) {
        const v128_t cw_v = wasm_f64x2_splat(cw);
        const std::uint8_t* center_row = rows[radius];
        auto u8x4_lo = [](const std::uint8_t* p, v128_t& f0, v128_t& f1) {
            const v128_t i32 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(p)));
            f0 = wasm_f64x2_convert_low_i32x4(i32);
            f1 = wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(i32, i32, 2, 3, 2, 3));
        };
        for (; x + 4 <= w; x += 4) {
            v128_t c0, c1;
            u8x4_lo(center_row + x, c0, c1);
            v128_t acc0 = wasm_f64x2_mul(c0, cw_v);
            v128_t acc1 = wasm_f64x2_mul(c1, cw_v);
            for (std::size_t j = 0; j < radius; ++j) {
                const v128_t wv = wasm_f64x2_splat(weights[j] * scale);
                v128_t l0, l1, r0, r1;
                u8x4_lo(rows[j] + x, l0, l1);
                u8x4_lo(rows[2 * radius - j] + x, r0, r1);
                acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(wasm_f64x2_add(l0, r0), wv));
                acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(wasm_f64x2_add(l1, r1), wv));
            }
            if constexpr (std::is_same_v<OutT, double>) {
                wasm_v128_store(dst + x, acc0);
                wasm_v128_store(dst + x + 2, acc1);
            } else {
                const v128_t d0 = wasm_f32x4_demote_f64x2_zero(acc0);
                const v128_t d1 = wasm_f32x4_demote_f64x2_zero(acc1);
                wasm_v128_store(dst + x, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
            }
        }
    }
#endif
    for (; x < w; ++x) {
        double sum = static_cast<double>(rows[radius][x]) * cw;
        for (std::size_t j = 0; j < radius; ++j) {
            const double a = static_cast<double>(rows[j][x]);
            const double b = static_cast<double>(rows[2 * radius - j][x]);
            sum += (a + b) * (weights[j] * scale);
        }
        dst[x] = static_cast<OutT>(sum);
    }
}

template <typename InT, typename OutT>
void gaussian_horizontal_row(const InT* src, OutT* dst, std::size_t w,
                             const double* weights, std::size_t radius,
                             GaussianBorder border, double cval, double scale) {
    const double cw = weights[radius] * scale;
    const std::size_t left = std::min(radius, w);
    const std::size_t right = (w > radius) ? (w - radius) : 0;

    auto border_px = [&](std::size_t x) {
        double sum = static_cast<double>(src[x]) * cw;
        for (std::size_t j = 0; j < radius; ++j) {
            const std::ptrdiff_t d = static_cast<std::ptrdiff_t>(radius - j);
            const std::ptrdiff_t lo = map_border(static_cast<std::ptrdiff_t>(x) - d, w, border);
            const std::ptrdiff_t hi = map_border(static_cast<std::ptrdiff_t>(x) + d, w, border);
            const double a = (lo < 0) ? cval : static_cast<double>(src[static_cast<std::size_t>(lo)]) * scale;
            const double b = (hi < 0) ? cval : static_cast<double>(src[static_cast<std::size_t>(hi)]) * scale;
            sum += (a + b) * weights[j];
        }
        dst[x] = static_cast<OutT>(sum);
    };

    if (left >= right) {
        for (std::size_t x = 0; x < w; ++x) border_px(x);
        return;
    }
    for (std::size_t x = 0; x < left; ++x) border_px(x);

    std::size_t x = left;
#ifdef __wasm_simd128__
    if constexpr (std::is_same_v<InT, double> && std::is_same_v<OutT, double>) {
        const v128_t cw_v = wasm_f64x2_splat(cw);
        for (; x + 4 <= right; x += 4) {
            v128_t acc0 = wasm_f64x2_mul(wasm_v128_load(src + x), cw_v);
            v128_t acc1 = wasm_f64x2_mul(wasm_v128_load(src + x + 2), cw_v);
            v128_t l0 = wasm_v128_load(src + x - radius);
            v128_t l1 = wasm_v128_load(src + x + 2 - radius);
            v128_t r0 = wasm_v128_load(src + x + radius);
            v128_t r1 = wasm_v128_load(src + x + 2 + radius);

            // Step inward from the outermost pair to preserve the accumulation order.
            for (std::size_t d = 1; d <= radius; ++d) {
                const v128_t wv = wasm_f64x2_splat(weights[d - 1] * scale);
                acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(wasm_f64x2_add(l0, r0), wv));
                acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(wasm_f64x2_add(l1, r1), wv));
                if (d < radius) {
                    const std::size_t offset = radius - d + 1;
                    const v128_t next_l = wasm_v128_load64_zero(src + x + 4 - offset);
                    const v128_t next_r = wasm_v128_load64_zero(src + x + offset - 1);
                    l0 = wasm_i64x2_shuffle(l0, l1, 1, 2);
                    l1 = wasm_i64x2_shuffle(l1, next_l, 1, 2);
                    r1 = wasm_i64x2_shuffle(r0, r1, 1, 2);
                    r0 = wasm_i64x2_shuffle(next_r, r0, 0, 2);
                }
            }
            wasm_v128_store(dst + x, acc0);
            wasm_v128_store(dst + x + 2, acc1);
        }
        for (; x + 2 <= right; x += 2) {
            v128_t acc = wasm_f64x2_mul(wasm_v128_load(src + x), cw_v);
            v128_t l = wasm_v128_load(src + x - radius);
            v128_t r = wasm_v128_load(src + x + radius);
            for (std::size_t d = 1; d <= radius; ++d) {
                const v128_t wv = wasm_f64x2_splat(weights[d - 1] * scale);
                acc = wasm_f64x2_add(acc, wasm_f64x2_mul(wasm_f64x2_add(l, r), wv));
                if (d < radius) {
                    const std::size_t offset = radius - d + 1;
                    const v128_t next_l = wasm_v128_load64_zero(src + x + 2 - offset);
                    const v128_t next_r = wasm_v128_load64_zero(src + x + offset - 1);
                    l = wasm_i64x2_shuffle(l, next_l, 1, 2);
                    r = wasm_i64x2_shuffle(next_r, r, 0, 2);
                }
            }
            wasm_v128_store(dst + x, acc);
        }
    } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) {
        const v128_t cw_v = wasm_f64x2_splat(cw);
        for (; x + 4 <= right; x += 4) {
            const v128_t c4 = wasm_v128_load(src + x);
            v128_t acc0 = wasm_f64x2_mul(wasm_f64x2_promote_low_f32x4(c4), cw_v);
            v128_t acc1 = wasm_f64x2_mul(
                wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(c4, c4, 2, 3, 2, 3)), cw_v);
            v128_t l4 = wasm_v128_load(src + x - radius);
            v128_t r4 = wasm_v128_load(src + x + radius);
            for (std::size_t d = 1; d <= radius; ++d) {
                const v128_t wv = wasm_f64x2_splat(weights[d - 1] * scale);
                const v128_t s0 = wasm_f64x2_add(
                    wasm_f64x2_promote_low_f32x4(l4),
                    wasm_f64x2_promote_low_f32x4(r4));
                const v128_t s1 = wasm_f64x2_add(
                    wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(l4, l4, 2, 3, 2, 3)),
                    wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(r4, r4, 2, 3, 2, 3)));
                acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(s0, wv));
                acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(s1, wv));
                if (d < radius) {
                    const std::size_t offset = radius - d + 1;
                    const v128_t next_l = wasm_v128_load32_zero(src + x + 4 - offset);
                    const v128_t next_r = wasm_v128_load32_zero(src + x + offset - 1);
                    l4 = wasm_i32x4_shuffle(l4, next_l, 1, 2, 3, 4);
                    r4 = wasm_i32x4_shuffle(next_r, r4, 0, 4, 5, 6);
                }
            }
            const v128_t d0 = wasm_f32x4_demote_f64x2_zero(acc0);
            const v128_t d1 = wasm_f32x4_demote_f64x2_zero(acc1);
            wasm_v128_store(dst + x, wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5));
        }
    }
#endif
    for (; x < right; ++x) {
        double sum = static_cast<double>(src[x]) * cw;
        for (std::size_t j = 0; j < radius; ++j) {
            const std::size_t d = radius - j;
            const double a = static_cast<double>(src[x - d]);
            const double b = static_cast<double>(src[x + d]);
            sum += (a + b) * (weights[j] * scale);
        }
        dst[x] = static_cast<OutT>(sum);
    }
    for (std::size_t x2 = right; x2 < w; ++x2) border_px(x2);
}

template <typename InT, typename OutT>
void run_gaussian_2d_typed(const InT* src, OutT* dst, std::size_t h, std::size_t w,
                           const double* sigmas, const GaussianBorder* borders,
                           double cval, double truncate, double scale) {
    const bool do0 = (sigmas[0] > 1e-15);
    const bool do1 = (sigmas[1] > 1e-15);
    const std::vector<double> w0 = do0 ? gaussian_weights(sigmas[0], truncate) : std::vector<double>{1.0};
    const std::vector<double> w1 = do1 ? gaussian_weights(sigmas[1], truncate) : std::vector<double>{1.0};
    const std::size_t r0 = w0.size() / 2;
    const std::size_t r1 = w1.size() / 2;
    const std::size_t count = h * w;
    const int workers = slimcv::detail::active_workers(count);

    if (r0 == 0 && r1 == 0) {
        if constexpr (std::is_same_v<InT, OutT>) {
            if (scale == 1.0) {
                std::memcpy(dst, src, count * sizeof(OutT));
                return;
            }
        }
        slimcv::detail::partition(count, workers, [&](std::size_t b, std::size_t e, std::size_t) {
            for (std::size_t i = b; i < e; ++i) dst[i] = static_cast<OutT>(static_cast<double>(src[i]) * scale);
        });
        return;
    }

    std::vector<InT> const_row;
    if (r0 > 0 && borders[0] == GaussianBorder::constant) {
        const_row.assign(w, static_cast<InT>(cval));
    }

    if (r0 > 0 && r1 == 0) {
        slimcv::detail::partition(h, workers, [&](std::size_t y_b, std::size_t y_e, std::size_t) {
            thread_local std::vector<const InT*> row_ptrs;
            row_ptrs.resize(2 * r0 + 1);
            for (std::size_t y = y_b; y < y_e; ++y) {
                for (std::size_t k = 0; k < 2 * r0 + 1; ++k) {
                    const std::ptrdiff_t sy = map_border(static_cast<std::ptrdiff_t>(y) + static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(r0), h, borders[0]);
                    row_ptrs[k] = (sy < 0) ? const_row.data() : (src + static_cast<std::size_t>(sy) * w);
                }
                gaussian_vertical_row(row_ptrs.data(), dst + y * w, w, w0.data(), r0, scale);
            }
        });
        return;
    }

    if (r0 == 0 && r1 > 0) {
        slimcv::detail::partition(h, workers, [&](std::size_t y_b, std::size_t y_e, std::size_t) {
            for (std::size_t y = y_b; y < y_e; ++y) {
                gaussian_horizontal_row(src + y * w, dst + y * w, w, w1.data(), r1, borders[1], cval, scale);
            }
        });
        return;
    }

    // Both axes active: strip-fused Vertical (axis 0) -> L2-resident strip -> Horizontal (axis 1).
    // Uses OutT as the intermediate strip type, matching gaussian_nd_into precision.
    const std::size_t strip_rows = std::max<std::size_t>(
        1, std::min<std::size_t>(16, (65536 / sizeof(OutT)) / std::max<std::size_t>(1, w)));
    slimcv::detail::partition(h, workers, [&](std::size_t y_b, std::size_t y_e, std::size_t) {
        thread_local std::vector<const InT*> row_ptrs;
        row_ptrs.resize(2 * r0 + 1);
        thread_local AlignedByteBuffer strip_buf;
        strip_buf.clear();
        strip_buf.resize(strip_rows * w * sizeof(OutT));
        OutT* strip = reinterpret_cast<OutT*>(strip_buf.data());
        for (std::size_t y0 = y_b; y0 < y_e; y0 += strip_rows) {
            const std::size_t y1 = std::min(y_e, y0 + strip_rows);
            const std::size_t nr = y1 - y0;
            for (std::size_t r = 0; r < nr; ++r) {
                const std::size_t y = y0 + r;
                for (std::size_t k = 0; k < 2 * r0 + 1; ++k) {
                    const std::ptrdiff_t sy = map_border(static_cast<std::ptrdiff_t>(y) + static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(r0), h, borders[0]);
                    row_ptrs[k] = (sy < 0) ? const_row.data() : (src + static_cast<std::size_t>(sy) * w);
                }
                gaussian_vertical_row(row_ptrs.data(), strip + r * w, w, w0.data(), r0, scale);
            }
            for (std::size_t r = 0; r < nr; ++r) {
                gaussian_horizontal_row(strip + r * w, dst + (y0 + r) * w, w, w1.data(), r1, borders[1], cval, 1.0);
            }
        }
    });
}

bool try_gaussian_2d_fast(const void* img_ptr, WasmDType img_dt,
                          const std::vector<std::size_t>& shape,
                          const std::vector<double>& sigmas,
                          const std::vector<GaussianBorder>& borders,
                          double cval, bool preserve_range, double truncate,
                          void* out_ptr, WasmDType out_dt) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) return false;
    if (!std::isfinite(truncate) || truncate < 0.0) return false;
    if (truncate * sigmas[0] + 0.5 > 100000.0 || truncate * sigmas[1] + 0.5 > 100000.0) return false;
    if (img_dt != WasmDType::Float64 && img_dt != WasmDType::Float32 && img_dt != WasmDType::UInt8) return false;
    if (out_dt != WasmDType::Float64 && out_dt != WasmDType::Float32) return false;
    if (borders[0] == GaussianBorder::constant && cval != 0.0 && img_dt != WasmDType::Float64) return false;
    if (borders[1] == GaussianBorder::constant && cval != 0.0 && img_dt == WasmDType::UInt8 && !preserve_range) return false;

    const std::size_t h = shape[0];
    const std::size_t w = shape[1];
    const double scale = (img_dt == WasmDType::UInt8 && !preserve_range) ? (1.0 / 255.0) : 1.0;

    if (img_dt == WasmDType::Float64 && out_dt == WasmDType::Float64) {
        run_gaussian_2d_typed(static_cast<const double*>(img_ptr), static_cast<double*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, 1.0);
        return true;
    }
    if (img_dt == WasmDType::Float32 && out_dt == WasmDType::Float32) {
        run_gaussian_2d_typed(static_cast<const float*>(img_ptr), static_cast<float*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, 1.0);
        return true;
    }
    if (img_dt == WasmDType::UInt8 && out_dt == WasmDType::Float64) {
        run_gaussian_2d_typed(static_cast<const std::uint8_t*>(img_ptr), static_cast<double*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, scale);
        return true;
    }
    if (img_dt == WasmDType::UInt8 && out_dt == WasmDType::Float32) {
        run_gaussian_2d_typed(static_cast<const std::uint8_t*>(img_ptr), static_cast<float*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, scale);
        return true;
    }
    if (img_dt == WasmDType::Float32 && out_dt == WasmDType::Float64) {
        run_gaussian_2d_typed(static_cast<const float*>(img_ptr), static_cast<double*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, 1.0);
        return true;
    }
    if (img_dt == WasmDType::Float64 && out_dt == WasmDType::Float32) {
        run_gaussian_2d_typed(static_cast<const double*>(img_ptr), static_cast<float*>(out_ptr),
                              h, w, sigmas.data(), borders.data(), cval, truncate, 1.0);
        return true;
    }
    return false;
}

template <typename InT, typename OutT>
void edge_gradient_2d_simd(const InT* image, OutT* result, std::size_t h, std::size_t w,
                           double outer_in, double center_in, int axis) {
    constexpr double kInv255 = 1.0 / 255.0;
    const double scale = std::is_same_v<InT, std::uint8_t> ? kInv255 : 1.0;
    const double outer = outer_in * scale;
    const double center = center_in * scale;
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const int workers = slimcv::detail::active_workers(h * w);

    slimcv::detail::partition(h, workers, [&](std::size_t y_b, std::size_t y_e, std::size_t) {
        for (std::size_t y = y_b; y < y_e; ++y) {
            const InT* top = image + (y ? y - 1 : 0) * w;
            const InT* mid = image + y * w;
            const InT* bot = image + (y + 1 < h ? y + 1 : y) * w;
            OutT* output = result + y * w;

            auto scalar_px = [&](std::size_t x) {
                const std::size_t l = x ? x - 1 : 0;
                const std::size_t r = (x + 1 < w) ? x + 1 : x;
                const OutT tl = static_cast<OutT>(static_cast<double>(top[l]));
                const OutT tr = static_cast<OutT>(static_cast<double>(top[r]));
                const OutT bl = static_cast<OutT>(static_cast<double>(bot[l]));
                const OutT br = static_cast<OutT>(static_cast<double>(bot[r]));
                const OutT ml = static_cast<OutT>(static_cast<double>(mid[l]));
                const OutT mr = static_cast<OutT>(static_cast<double>(mid[r]));
                const OutT tc = static_cast<OutT>(static_cast<double>(top[x]));
                const OutT bc = static_cast<OutT>(static_cast<double>(bot[x]));
                const OutT dx = (tr - tl) * static_cast<OutT>(outer) +
                                (mr - ml) * static_cast<OutT>(center) +
                                (br - bl) * static_cast<OutT>(outer);
                const OutT dy = (bl - tl) * static_cast<OutT>(outer) +
                                (bc - tc) * static_cast<OutT>(center) +
                                (br - tr) * static_cast<OutT>(outer);
                if (axis == 0) output[x] = dy;
                else if (axis == 1) output[x] = dx;
                else output[x] = static_cast<OutT>(std::sqrt(dx * dx + dy * dy) * static_cast<OutT>(inv_sqrt2));
            };

            scalar_px(0);
            std::size_t x = 1;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<InT, double> && std::is_same_v<OutT, double>) {
                const v128_t vo = wasm_f64x2_splat(outer);
                const v128_t vc = wasm_f64x2_splat(center);
                const v128_t vis2 = wasm_f64x2_splat(inv_sqrt2);
                for (; x + 4 <= w - 1; x += 4) {
                    const v128_t tl0 = wasm_v128_load(top + x - 1), tl1 = wasm_v128_load(top + x + 1);
                    const v128_t tr0 = wasm_v128_load(top + x + 1), tr1 = wasm_v128_load(top + x + 3);
                    const v128_t bl0 = wasm_v128_load(bot + x - 1), bl1 = wasm_v128_load(bot + x + 1);
                    const v128_t br0 = wasm_v128_load(bot + x + 1), br1 = wasm_v128_load(bot + x + 3);
                    v128_t res0, res1;
                    if (axis == 0) {
                        const v128_t tc0 = wasm_v128_load(top + x), tc1 = wasm_v128_load(top + x + 2);
                        const v128_t bc0 = wasm_v128_load(bot + x), bc1 = wasm_v128_load(bot + x + 2);
                        res0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl0, tl0), vo),
                                                             wasm_f64x2_mul(wasm_f64x2_sub(bc0, tc0), vc)),
                                              wasm_f64x2_mul(wasm_f64x2_sub(br0, tr0), vo));
                        res1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl1, tl1), vo),
                                                             wasm_f64x2_mul(wasm_f64x2_sub(bc1, tc1), vc)),
                                              wasm_f64x2_mul(wasm_f64x2_sub(br1, tr1), vo));
                    } else if (axis == 1) {
                        const v128_t ml0 = wasm_v128_load(mid + x - 1), ml1 = wasm_v128_load(mid + x + 1);
                        const v128_t mr0 = wasm_v128_load(mid + x + 1), mr1 = wasm_v128_load(mid + x + 3);
                        res0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr0, tl0), vo),
                                                             wasm_f64x2_mul(wasm_f64x2_sub(mr0, ml0), vc)),
                                              wasm_f64x2_mul(wasm_f64x2_sub(br0, bl0), vo));
                        res1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr1, tl1), vo),
                                                             wasm_f64x2_mul(wasm_f64x2_sub(mr1, ml1), vc)),
                                              wasm_f64x2_mul(wasm_f64x2_sub(br1, bl1), vo));
                    } else {
                        const v128_t ml0 = wasm_v128_load(mid + x - 1), ml1 = wasm_v128_load(mid + x + 1);
                        const v128_t mr0 = wasm_v128_load(mid + x + 1), mr1 = wasm_v128_load(mid + x + 3);
                        const v128_t tc0 = wasm_v128_load(top + x), tc1 = wasm_v128_load(top + x + 2);
                        const v128_t bc0 = wasm_v128_load(bot + x), bc1 = wasm_v128_load(bot + x + 2);
                        const v128_t dx0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr0, tl0), vo),
                                                                         wasm_f64x2_mul(wasm_f64x2_sub(mr0, ml0), vc)),
                                                          wasm_f64x2_mul(wasm_f64x2_sub(br0, bl0), vo));
                        const v128_t dy0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl0, tl0), vo),
                                                                         wasm_f64x2_mul(wasm_f64x2_sub(bc0, tc0), vc)),
                                                          wasm_f64x2_mul(wasm_f64x2_sub(br0, tr0), vo));
                        const v128_t dx1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr1, tl1), vo),
                                                                         wasm_f64x2_mul(wasm_f64x2_sub(mr1, ml1), vc)),
                                                          wasm_f64x2_mul(wasm_f64x2_sub(br1, bl1), vo));
                        const v128_t dy1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl1, tl1), vo),
                                                                         wasm_f64x2_mul(wasm_f64x2_sub(bc1, tc1), vc)),
                                                          wasm_f64x2_mul(wasm_f64x2_sub(br1, tr1), vo));
                        res0 = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(dx0, dx0), wasm_f64x2_mul(dy0, dy0))), vis2);
                        res1 = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(dx1, dx1), wasm_f64x2_mul(dy1, dy1))), vis2);
                    }
                    wasm_v128_store(output + x, res0);
                    wasm_v128_store(output + x + 2, res1);
                }
                for (; x + 2 <= w - 1; x += 2) {
                    const v128_t tl = wasm_v128_load(top + x - 1), tr = wasm_v128_load(top + x + 1);
                    const v128_t bl = wasm_v128_load(bot + x - 1), br = wasm_v128_load(bot + x + 1);
                    v128_t res;
                    if (axis == 0) {
                        const v128_t tc = wasm_v128_load(top + x), bc = wasm_v128_load(bot + x);
                        res = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl, tl), vo),
                                                            wasm_f64x2_mul(wasm_f64x2_sub(bc, tc), vc)),
                                             wasm_f64x2_mul(wasm_f64x2_sub(br, tr), vo));
                    } else if (axis == 1) {
                        const v128_t ml = wasm_v128_load(mid + x - 1), mr = wasm_v128_load(mid + x + 1);
                        res = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr, tl), vo),
                                                            wasm_f64x2_mul(wasm_f64x2_sub(mr, ml), vc)),
                                             wasm_f64x2_mul(wasm_f64x2_sub(br, bl), vo));
                    } else {
                        const v128_t ml = wasm_v128_load(mid + x - 1), mr = wasm_v128_load(mid + x + 1);
                        const v128_t tc = wasm_v128_load(top + x), bc = wasm_v128_load(bot + x);
                        const v128_t dx = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr, tl), vo),
                                                                        wasm_f64x2_mul(wasm_f64x2_sub(mr, ml), vc)),
                                                         wasm_f64x2_mul(wasm_f64x2_sub(br, bl), vo));
                        const v128_t dy = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl, tl), vo),
                                                                        wasm_f64x2_mul(wasm_f64x2_sub(bc, tc), vc)),
                                                         wasm_f64x2_mul(wasm_f64x2_sub(br, tr), vo));
                        res = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(dx, dx), wasm_f64x2_mul(dy, dy))), vis2);
                    }
                    wasm_v128_store(output + x, res);
                }
            } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) {
                const v128_t vo = wasm_f32x4_splat(static_cast<float>(outer));
                const v128_t vc = wasm_f32x4_splat(static_cast<float>(center));
                const v128_t vis2 = wasm_f32x4_splat(static_cast<float>(inv_sqrt2));
                for (; x + 4 <= w - 1; x += 4) {
                    const v128_t tl = wasm_v128_load(top + x - 1), tr = wasm_v128_load(top + x + 1);
                    const v128_t bl = wasm_v128_load(bot + x - 1), br = wasm_v128_load(bot + x + 1);
                    const v128_t ml = wasm_v128_load(mid + x - 1), mr = wasm_v128_load(mid + x + 1);
                    const v128_t tc = wasm_v128_load(top + x), bc = wasm_v128_load(bot + x);
                    const v128_t dx = wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_sub(tr, tl), vo),
                                                                    wasm_f32x4_mul(wasm_f32x4_sub(mr, ml), vc)),
                                                     wasm_f32x4_mul(wasm_f32x4_sub(br, bl), vo));
                    const v128_t dy = wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_sub(bl, tl), vo),
                                                                    wasm_f32x4_mul(wasm_f32x4_sub(bc, tc), vc)),
                                                     wasm_f32x4_mul(wasm_f32x4_sub(br, tr), vo));
                    v128_t res;
                    if (axis == 0) res = dy;
                    else if (axis == 1) res = dx;
                    else res = wasm_f32x4_mul(wasm_f32x4_sqrt(wasm_f32x4_add(wasm_f32x4_mul(dx, dx), wasm_f32x4_mul(dy, dy))), vis2);
                    wasm_v128_store(output + x, res);
                }
            } else if constexpr (std::is_same_v<InT, std::uint8_t> && std::is_same_v<OutT, double>) {
                const v128_t vo = wasm_f64x2_splat(outer);
                const v128_t vc = wasm_f64x2_splat(center);
                const v128_t vis2 = wasm_f64x2_splat(inv_sqrt2);
                auto load_u8x4 = [](const std::uint8_t* p, v128_t& d0, v128_t& d1) {
                    const v128_t i32 = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(p)));
                    d0 = wasm_f64x2_convert_low_i32x4(i32);
                    d1 = wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(i32, i32, 2, 3, 2, 3));
                };
                for (; x + 4 <= w - 1; x += 4) {
                    v128_t tl0, tl1, tr0, tr1, bl0, bl1, br0, br1, ml0, ml1, mr0, mr1, tc0, tc1, bc0, bc1;
                    load_u8x4(top + x - 1, tl0, tl1); load_u8x4(top + x + 1, tr0, tr1);
                    load_u8x4(bot + x - 1, bl0, bl1); load_u8x4(bot + x + 1, br0, br1);
                    load_u8x4(mid + x - 1, ml0, ml1); load_u8x4(mid + x + 1, mr0, mr1);
                    load_u8x4(top + x, tc0, tc1); load_u8x4(bot + x, bc0, bc1);
                    const v128_t dx0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr0, tl0), vo),
                                                                     wasm_f64x2_mul(wasm_f64x2_sub(mr0, ml0), vc)),
                                                      wasm_f64x2_mul(wasm_f64x2_sub(br0, bl0), vo));
                    const v128_t dy0 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl0, tl0), vo),
                                                                     wasm_f64x2_mul(wasm_f64x2_sub(bc0, tc0), vc)),
                                                      wasm_f64x2_mul(wasm_f64x2_sub(br0, tr0), vo));
                    const v128_t dx1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(tr1, tl1), vo),
                                                                     wasm_f64x2_mul(wasm_f64x2_sub(mr1, ml1), vc)),
                                                      wasm_f64x2_mul(wasm_f64x2_sub(br1, bl1), vo));
                    const v128_t dy1 = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_sub(bl1, tl1), vo),
                                                                     wasm_f64x2_mul(wasm_f64x2_sub(bc1, tc1), vc)),
                                                      wasm_f64x2_mul(wasm_f64x2_sub(br1, tr1), vo));
                    v128_t r0, r1;
                    if (axis == 0) { r0 = dy0; r1 = dy1; }
                    else if (axis == 1) { r0 = dx0; r1 = dx1; }
                    else {
                        r0 = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(dx0, dx0), wasm_f64x2_mul(dy0, dy0))), vis2);
                        r1 = wasm_f64x2_mul(wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(dx1, dx1), wasm_f64x2_mul(dy1, dy1))), vis2);
                    }
                    wasm_v128_store(output + x, r0);
                    wasm_v128_store(output + x + 2, r1);
                }
            }
#endif
            for (; x < w; ++x) scalar_px(x);
        }
    });
}

template <typename T>
inline T median5_scalar(T a, T b, T d, T e, T f) {
    if (a > b) std::swap(a, b);
    if (d > e) std::swap(d, e);
    a = std::max(a, d);
    e = std::min(b, e);
    const T t1 = std::min(a, e), t2 = std::max(a, e);
    return std::min(std::max(t1, f), t2);
}

template <typename T>
inline T median9_scalar(T p0, T p1, T p2, T p3, T p4, T p5, T p6, T p7, T p8) {
    auto cas = [](T& a, T& b) {
        if (a > b) std::swap(a, b);
    };
    cas(p0, p1); cas(p3, p4); cas(p6, p7);
    cas(p1, p2); cas(p4, p5); cas(p7, p8);
    cas(p0, p1); cas(p3, p4); cas(p6, p7);
    p3 = std::max(p0, p3); p6 = std::max(p3, p6);
    p5 = std::min(p2, p5); p2 = std::min(p5, p8);
    const T t1 = std::min(p1, p4), t2 = std::max(p1, p4);
    p4 = std::min(std::max(t1, p7), t2);
    const T u1 = std::min(p6, p4), u2 = std::max(p6, p4);
    return std::min(std::max(u1, p2), u2);
}

template <typename T>
bool try_median_3x3_simd(const T* src, T* dst, std::size_t h, std::size_t w,
                         GaussianBorder border, T constant_val, bool cross_only) {
    if constexpr (std::is_floating_point_v<T>) {
        const std::size_t total = h * w;
        for (std::size_t i = 0; i < total; ++i) {
            if (std::isnan(src[i])) return false;
        }
        if (border == GaussianBorder::constant && std::isnan(constant_val)) return false;
    }
    const int workers = slimcv::detail::active_workers(h * w);
    slimcv::detail::partition(h, workers, [&](std::size_t y_b, std::size_t y_e, std::size_t) {
        for (std::size_t y = y_b; y < y_e; ++y) {
            T* out = dst + y * w;
            const std::ptrdiff_t ym1 = map_border(static_cast<std::ptrdiff_t>(y) - 1, h, border);
            const std::ptrdiff_t yp1 = map_border(static_cast<std::ptrdiff_t>(y) + 1, h, border);
            const T* top = (ym1 < 0) ? nullptr : src + static_cast<std::size_t>(ym1) * w;
            const T* mid = src + y * w;
            const T* bot = (yp1 < 0) ? nullptr : src + static_cast<std::size_t>(yp1) * w;

            auto border_px = [&](std::size_t x) {
                const std::ptrdiff_t xm1 = map_border(static_cast<std::ptrdiff_t>(x) - 1, w, border);
                const std::ptrdiff_t xp1 = map_border(static_cast<std::ptrdiff_t>(x) + 1, w, border);
                auto sample = [&](const T* row, std::ptrdiff_t cx) -> T {
                    return (!row || cx < 0) ? constant_val : row[static_cast<std::size_t>(cx)];
                };
                if (cross_only) {
                    out[x] = median5_scalar(
                        sample(top, static_cast<std::ptrdiff_t>(x)),
                        sample(mid, xm1), mid[x], sample(mid, xp1),
                        sample(bot, static_cast<std::ptrdiff_t>(x)));
                } else {
                    out[x] = median9_scalar(
                        sample(top, xm1), sample(top, static_cast<std::ptrdiff_t>(x)), sample(top, xp1),
                        sample(mid, xm1), mid[x], sample(mid, xp1),
                        sample(bot, xm1), sample(bot, static_cast<std::ptrdiff_t>(x)), sample(bot, xp1));
                }
            };

            if (!top || !bot) {
                for (std::size_t x = 0; x < w; ++x) border_px(x);
                continue;
            }
            border_px(0);
            std::size_t x = 1;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, std::uint8_t>) {
                if (cross_only) {
                    for (; x + 16 <= w - 1; x += 16) {
                        const v128_t a = wasm_v128_load(top + x);
                        const v128_t b = wasm_v128_load(mid + x - 1);
                        const v128_t d = wasm_v128_load(mid + x);
                        const v128_t e = wasm_v128_load(mid + x + 1);
                        const v128_t f = wasm_v128_load(bot + x);
                        const v128_t lo1 = wasm_u8x16_min(a, b), hi1 = wasm_u8x16_max(a, b);
                        const v128_t lo2 = wasm_u8x16_min(d, e), hi2 = wasm_u8x16_max(d, e);
                        const v128_t m1 = wasm_u8x16_max(lo1, lo2), m2 = wasm_u8x16_min(hi1, hi2);
                        const v128_t t1 = wasm_u8x16_min(m1, m2), t2 = wasm_u8x16_max(m1, m2);
                        wasm_v128_store(out + x, wasm_u8x16_min(wasm_u8x16_max(t1, f), t2));
                    }
                } else {
                    auto cas = [](v128_t& a, v128_t& b) {
                        const v128_t lo = wasm_u8x16_min(a, b);
                        const v128_t hi = wasm_u8x16_max(a, b);
                        a = lo; b = hi;
                    };
                    for (; x + 16 <= w - 1; x += 16) {
                        v128_t p0 = wasm_v128_load(top + x - 1), p1 = wasm_v128_load(top + x), p2 = wasm_v128_load(top + x + 1);
                        v128_t p3 = wasm_v128_load(mid + x - 1), p4 = wasm_v128_load(mid + x), p5 = wasm_v128_load(mid + x + 1);
                        v128_t p6 = wasm_v128_load(bot + x - 1), p7 = wasm_v128_load(bot + x), p8 = wasm_v128_load(bot + x + 1);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        cas(p1, p2); cas(p4, p5); cas(p7, p8);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        p3 = wasm_u8x16_max(p0, p3); p6 = wasm_u8x16_max(p3, p6);
                        p5 = wasm_u8x16_min(p2, p5); p2 = wasm_u8x16_min(p5, p8);
                        const v128_t t1 = wasm_u8x16_min(p1, p4), t2 = wasm_u8x16_max(p1, p4);
                        p4 = wasm_u8x16_min(wasm_u8x16_max(t1, p7), t2);
                        const v128_t u1 = wasm_u8x16_min(p6, p4), u2 = wasm_u8x16_max(p6, p4);
                        wasm_v128_store(out + x, wasm_u8x16_min(wasm_u8x16_max(u1, p2), u2));
                    }
                }
            } else if constexpr (std::is_same_v<T, float>) {
                if (cross_only) {
                    for (; x + 4 <= w - 1; x += 4) {
                        const v128_t a = wasm_v128_load(top + x);
                        const v128_t b = wasm_v128_load(mid + x - 1);
                        const v128_t d = wasm_v128_load(mid + x);
                        const v128_t e = wasm_v128_load(mid + x + 1);
                        const v128_t f = wasm_v128_load(bot + x);
                        const v128_t lo1 = wasm_f32x4_pmin(a, b), hi1 = wasm_f32x4_pmax(a, b);
                        const v128_t lo2 = wasm_f32x4_pmin(d, e), hi2 = wasm_f32x4_pmax(d, e);
                        const v128_t m1 = wasm_f32x4_pmax(lo1, lo2), m2 = wasm_f32x4_pmin(hi1, hi2);
                        const v128_t t1 = wasm_f32x4_pmin(m1, m2), t2 = wasm_f32x4_pmax(m1, m2);
                        wasm_v128_store(out + x, wasm_f32x4_pmin(wasm_f32x4_pmax(t1, f), t2));
                    }
                } else {
                    auto cas = [](v128_t& a, v128_t& b) {
                        const v128_t lo = wasm_f32x4_pmin(a, b);
                        const v128_t hi = wasm_f32x4_pmax(a, b);
                        a = lo; b = hi;
                    };
                    for (; x + 4 <= w - 1; x += 4) {
                        v128_t p0 = wasm_v128_load(top + x - 1), p1 = wasm_v128_load(top + x), p2 = wasm_v128_load(top + x + 1);
                        v128_t p3 = wasm_v128_load(mid + x - 1), p4 = wasm_v128_load(mid + x), p5 = wasm_v128_load(mid + x + 1);
                        v128_t p6 = wasm_v128_load(bot + x - 1), p7 = wasm_v128_load(bot + x), p8 = wasm_v128_load(bot + x + 1);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        cas(p1, p2); cas(p4, p5); cas(p7, p8);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        p3 = wasm_f32x4_pmax(p0, p3); p6 = wasm_f32x4_pmax(p3, p6);
                        p5 = wasm_f32x4_pmin(p2, p5); p2 = wasm_f32x4_pmin(p5, p8);
                        const v128_t t1 = wasm_f32x4_pmin(p1, p4), t2 = wasm_f32x4_pmax(p1, p4);
                        p4 = wasm_f32x4_pmin(wasm_f32x4_pmax(t1, p7), t2);
                        const v128_t u1 = wasm_f32x4_pmin(p6, p4), u2 = wasm_f32x4_pmax(p6, p4);
                        wasm_v128_store(out + x, wasm_f32x4_pmin(wasm_f32x4_pmax(u1, p2), u2));
                    }
                }
            } else if constexpr (std::is_same_v<T, double>) {
                if (cross_only) {
                    for (; x + 2 <= w - 1; x += 2) {
                        const v128_t a = wasm_v128_load(top + x);
                        const v128_t b = wasm_v128_load(mid + x - 1);
                        const v128_t d = wasm_v128_load(mid + x);
                        const v128_t e = wasm_v128_load(mid + x + 1);
                        const v128_t f = wasm_v128_load(bot + x);
                        const v128_t lo1 = wasm_f64x2_pmin(a, b), hi1 = wasm_f64x2_pmax(a, b);
                        const v128_t lo2 = wasm_f64x2_pmin(d, e), hi2 = wasm_f64x2_pmax(d, e);
                        const v128_t m1 = wasm_f64x2_pmax(lo1, lo2), m2 = wasm_f64x2_pmin(hi1, hi2);
                        const v128_t t1 = wasm_f64x2_pmin(m1, m2), t2 = wasm_f64x2_pmax(m1, m2);
                        wasm_v128_store(out + x, wasm_f64x2_pmin(wasm_f64x2_pmax(t1, f), t2));
                    }
                } else {
                    auto cas = [](v128_t& a, v128_t& b) {
                        const v128_t lo = wasm_f64x2_pmin(a, b);
                        const v128_t hi = wasm_f64x2_pmax(a, b);
                        a = lo; b = hi;
                    };
                    for (; x + 2 <= w - 1; x += 2) {
                        v128_t p0 = wasm_v128_load(top + x - 1), p1 = wasm_v128_load(top + x), p2 = wasm_v128_load(top + x + 1);
                        v128_t p3 = wasm_v128_load(mid + x - 1), p4 = wasm_v128_load(mid + x), p5 = wasm_v128_load(mid + x + 1);
                        v128_t p6 = wasm_v128_load(bot + x - 1), p7 = wasm_v128_load(bot + x), p8 = wasm_v128_load(bot + x + 1);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        cas(p1, p2); cas(p4, p5); cas(p7, p8);
                        cas(p0, p1); cas(p3, p4); cas(p6, p7);
                        p3 = wasm_f64x2_pmax(p0, p3); p6 = wasm_f64x2_pmax(p3, p6);
                        p5 = wasm_f64x2_pmin(p2, p5); p2 = wasm_f64x2_pmin(p5, p8);
                        const v128_t t1 = wasm_f64x2_pmin(p1, p4), t2 = wasm_f64x2_pmax(p1, p4);
                        p4 = wasm_f64x2_pmin(wasm_f64x2_pmax(t1, p7), t2);
                        const v128_t u1 = wasm_f64x2_pmin(p6, p4), u2 = wasm_f64x2_pmax(p6, p4);
                        wasm_v128_store(out + x, wasm_f64x2_pmin(wasm_f64x2_pmax(u1, p2), u2));
                    }
                }
            }
#endif
            for (; x + 1 < w; ++x) {
                if (cross_only) {
                    out[x] = median5_scalar(top[x], mid[x - 1], mid[x], mid[x + 1], bot[x]);
                } else {
                    out[x] = median9_scalar(top[x - 1], top[x], top[x + 1],
                                            mid[x - 1], mid[x], mid[x + 1],
                                            bot[x - 1], bot[x], bot[x + 1]);
                }
            }
            border_px(w - 1);
        }
    });
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Gaussian / DoG / Unsharp
// ---------------------------------------------------------------------------

WasmArray filters_gaussian(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                           const std::vector<double>& sigmas, const std::vector<std::string>& modes,
                           double cval, bool preserve_range, double truncate, int out_dtype_code) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (sigmas.size() != ndim || modes.size() != ndim) {
        throw std::invalid_argument("sigmas and modes length must match image ndim");
    }
    for (double s : sigmas) {
        if (s < 0.0 || !std::isfinite(s)) {
            throw std::invalid_argument("Sigma values less than zero or nonfinite are not valid");
        }
    }

    WasmDType target_dt = (out_dtype_code >= 0)
                              ? static_cast<WasmDType>(out_dtype_code)
                              : (img.dtype == WasmDType::Float32 ? WasmDType::Float32 : WasmDType::Float64);
    if (target_dt != WasmDType::Float32 && target_dt != WasmDType::Float64) {
        throw std::invalid_argument("dtype of `out` must be float32 or float64");
    }

    std::vector<GaussianBorder> borders;
    borders.reserve(ndim);
    for (std::size_t axis = 0; axis < ndim; ++axis) {
        borders.push_back(parse_gaussian_border(modes[axis]));
    }

    WasmArray out(target_dt, img.shape);
    if (try_gaussian_2d_fast(img.ptr, img.dtype, img.shape, sigmas, borders,
                             cval, preserve_range, truncate, out.bytes.data(), target_dt)) {
        return out;
    }

    std::vector<GaussianPass> passes;
    for (std::size_t axis = 0; axis < ndim; ++axis) {
        if (sigmas[axis] <= 1e-15) continue;
        GaussianPass pass;
        pass.axis = axis;
        pass.weights = gaussian_weights(sigmas[axis], truncate);
        pass.border = borders[axis];
        pass.cval = cval;
        passes.push_back(std::move(pass));
    }

    slimcv::gaussian_nd_into(img.ptr, out.bytes.data(), to_pixel_type(img.dtype), to_pixel_type(target_dt),
                                img.shape, passes, preserve_range);
    return out;
}

WasmArray filters_difference_of_gaussians(std::uintptr_t img_ptr, int img_dtype_code,
                                          const std::vector<double>& img_shape_js,
                                          const std::vector<double>& low_sigmas,
                                          const std::vector<double>& high_sigmas,
                                          const std::vector<std::string>& modes,
                                          double cval, double truncate) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (low_sigmas.size() != ndim || high_sigmas.size() != ndim || modes.size() != ndim) {
        throw std::invalid_argument("Sigma/mode length mismatch");
    }
    for (std::size_t i = 0; i < ndim; ++i) {
        if (low_sigmas[i] < 0.0 || high_sigmas[i] < low_sigmas[i]) {
            throw std::invalid_argument("high_sigma must be equal to or larger than low_sigma for all axes");
        }
    }

    const WasmDType target_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const PixelType target_pt = to_pixel_type(target_dt);

    WasmArray native_storage;
    const void* src_ptr = img.ptr;
    WasmDType src_dt = img.dtype;
    if (img.dtype != target_dt) {
        native_storage = WasmArray(target_dt, img.shape);
        slimcv::gaussian_nd_into(img.ptr, native_storage.bytes.data(), to_pixel_type(img.dtype), target_pt, img.shape, {}, false);
        src_ptr = native_storage.bytes.data();
        src_dt = target_dt;
    }

    std::vector<GaussianBorder> borders;
    borders.reserve(ndim);
    for (std::size_t axis = 0; axis < ndim; ++axis) {
        borders.push_back(parse_gaussian_border(modes[axis]));
    }

    auto make_passes = [&](const std::vector<double>& svec) {
        std::vector<GaussianPass> p;
        for (std::size_t axis = 0; axis < ndim; ++axis) {
            if (svec[axis] <= 1e-15) continue;
            GaussianPass pass;
            pass.axis = axis;
            pass.weights = gaussian_weights(svec[axis], truncate);
            pass.border = borders[axis];
            pass.cval = cval;
            p.push_back(std::move(pass));
        }
        return p;
    };

    WasmArray first(target_dt, img.shape);
    WasmArray second(target_dt, img.shape);
    if (!try_gaussian_2d_fast(src_ptr, src_dt, img.shape, low_sigmas, borders,
                              cval, false, truncate, first.bytes.data(), target_dt)) {
        slimcv::gaussian_nd_into(src_ptr, first.bytes.data(), target_pt, target_pt, img.shape,
                                    make_passes(low_sigmas), false);
    }
    if (!try_gaussian_2d_fast(src_ptr, src_dt, img.shape, high_sigmas, borders,
                              cval, false, truncate, second.bytes.data(), target_dt)) {
        slimcv::gaussian_nd_into(src_ptr, second.bytes.data(), target_pt, target_pt, img.shape,
                                    make_passes(high_sigmas), false);
    }
    slimcv::gaussian_difference_into(first.bytes.data(), second.bytes.data(), first.bytes.data(), first.numel(), target_pt);
    return first;
}

WasmArray filters_unsharp_mask(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                               const std::vector<double>& sigmas, double amount, bool preserve_range) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (sigmas.size() != ndim) {
        throw std::invalid_argument("radius length must match spatial dimensions");
    }
    for (double s : sigmas) {
        if (s < 0.0 || !std::isfinite(s)) {
            throw std::invalid_argument("Sigma values less than zero are not valid");
        }
    }

    const WasmDType work_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const PixelType work_pt = to_pixel_type(work_dt);

    WasmArray native_storage;
    const void* native_ptr = img.ptr;
    if (img.dtype != work_dt) {
        native_storage = WasmArray(work_dt, img.shape);
        slimcv::gaussian_nd_into(img.ptr, native_storage.bytes.data(), to_pixel_type(img.dtype), work_pt,
                                    img.shape, {}, preserve_range);
        native_ptr = native_storage.bytes.data();
    }

    double minimum = 0.0;
    if (img.n > 0) {
        const auto bounds = (work_dt == WasmDType::Float32)
                                ? slimcv::intensity_bounds(static_cast<const float*>(native_ptr), img.n, 1)
                                : slimcv::intensity_bounds(static_cast<const double*>(native_ptr), img.n, 1);
        minimum = bounds.first;
    }

    WasmArray blurred(work_dt, img.shape);
    std::vector<GaussianBorder> borders(ndim, GaussianBorder::reflect);
    if (!try_gaussian_2d_fast(native_ptr, work_dt, img.shape, sigmas, borders,
                              0.0, true, 4.0, blurred.bytes.data(), work_dt)) {
        std::vector<GaussianPass> passes;
        for (std::size_t axis = 0; axis < ndim; ++axis) {
            if (sigmas[axis] <= 1e-15) continue;
            GaussianPass pass;
            pass.axis = axis;
            pass.weights = gaussian_weights(sigmas[axis], 4.0);
            pass.border = GaussianBorder::reflect;
            pass.cval = 0.0;
            passes.push_back(std::move(pass));
        }
        slimcv::gaussian_nd_into(native_ptr, blurred.bytes.data(), work_pt, work_pt, img.shape, passes, true);
    }

    WasmArray out(work_dt, img.shape);
    const double lower = (minimum < 0.0) ? -1.0 : 0.0;
    slimcv::gaussian_unsharp_into(native_ptr, blurred.bytes.data(), out.bytes.data(),
                                     img.n, work_pt, work_pt, amount,
                                     work_dt == WasmDType::Float64, !preserve_range, lower);
    return out;
}

// ---------------------------------------------------------------------------
// Edge filters (sobel, prewitt, scharr, farid, laplace, roberts)
// ---------------------------------------------------------------------------

WasmArray filters_edge_gradient(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                                const std::string& filter_name, int axis, const std::string& mode_str, double cval,
                                bool has_mask, std::uintptr_t mask_ptr, int mask_dtype_code,
                                const std::vector<double>& mask_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim == 0) {
        throw std::invalid_argument("Expected at least 1D image");
    }
    if (axis < -1 || axis >= static_cast<int>(ndim)) {
        throw std::invalid_argument("axis out of bounds for image");
    }

    EdgeFilter filter;
    std::array<double, 3> smooth_w;
    if (filter_name == "sobel") {
        filter = EdgeFilter::sobel;
        smooth_w = {0.25, 0.5, 0.25};
    } else if (filter_name == "prewitt") {
        filter = EdgeFilter::prewitt;
        smooth_w = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    } else if (filter_name == "scharr") {
        filter = EdgeFilter::scharr;
        smooth_w = {3.0 / 16.0, 10.0 / 16.0, 3.0 / 16.0};
    } else {
        throw std::invalid_argument("Unknown edge filter: " + filter_name);
    }

    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, img.shape);

    if (ndim == 2 && mode_str == "reflect" && img.shape[0] > 0 && img.shape[1] > 0) {
        const std::size_t h = img.shape[0];
        const std::size_t w = img.shape[1];
        const double outer = smooth_w[0];
        const double center = smooth_w[1];
        if (img.dtype == WasmDType::UInt8) {
            edge_gradient_2d_simd(img.as_typed<std::uint8_t>(), out.mut_ptr<double>(), h, w, outer, center, axis);
        } else if (img.dtype == WasmDType::Float32) {
            edge_gradient_2d_simd(img.as_typed<float>(), out.mut_ptr<float>(), h, w, outer, center, axis);
        } else if (img.dtype == WasmDType::Float64) {
            edge_gradient_2d_simd(img.as_typed<double>(), out.mut_ptr<double>(), h, w, outer, center, axis);
        } else {
            WasmArray converted(WasmDType::Float64, img.shape);
            slimcv::convert_into(img.ptr, converted.bytes.data(), img.n, to_pixel_type(img.dtype), PixelType::float64);
            edge_gradient_2d_simd(converted.ptr<double>(), out.mut_ptr<double>(), h, w, outer, center, axis);
        }
    } else {
        const GaussianBorder border = parse_gaussian_border(mode_str);
        WasmArray work(out_dt, img.shape);
        slimcv::convert_into(img.ptr, work.bytes.data(), img.n, to_pixel_type(img.dtype), to_pixel_type(out_dt));
        const std::array<double, 3> deriv_w = {0.5, 0.0, -0.5}; // cross-correlation with [-0.5, 0, 0.5] -> reversed [0.5, 0, -0.5]? Wait: derivative is (f(x+1) - f(x-1)) / 2!
        // With k = -1..+1: src[i + k] * w[k+1] = src[i-1]*(-0.5) + src[i+1]*(0.5).
        const std::array<double, 3> deriv_corr = {-0.5, 0.0, 0.5};
        (void)deriv_w;

        auto run_axis = [&](std::size_t d_axis, WasmArray& dst) {
            WasmArray tmp_a(out_dt, img.shape);
            WasmArray tmp_b(out_dt, img.shape);
            if (out_dt == WasmDType::Float32) {
                std::memcpy(tmp_a.bytes.data(), work.bytes.data(), work.bytes.size());
                for (std::size_t ax = 0; ax < ndim; ++ax) {
                    const auto& w = (ax == d_axis) ? deriv_corr : smooth_w;
                    convolve_1d_3tap(tmp_a.ptr<float>(), tmp_b.mut_ptr<float>(), img.shape, ax, w, border, cval);
                    std::swap(tmp_a.bytes, tmp_b.bytes);
                }
                std::memcpy(dst.bytes.data(), tmp_a.bytes.data(), dst.bytes.size());
            } else {
                std::memcpy(tmp_a.bytes.data(), work.bytes.data(), work.bytes.size());
                for (std::size_t ax = 0; ax < ndim; ++ax) {
                    const auto& w = (ax == d_axis) ? deriv_corr : smooth_w;
                    convolve_1d_3tap(tmp_a.ptr<double>(), tmp_b.mut_ptr<double>(), img.shape, ax, w, border, cval);
                    std::swap(tmp_a.bytes, tmp_b.bytes);
                }
                std::memcpy(dst.bytes.data(), tmp_a.bytes.data(), dst.bytes.size());
            }
        };

        if (axis >= 0) {
            run_axis(static_cast<std::size_t>(axis), out);
        } else {
            std::memset(out.bytes.data(), 0, out.bytes.size());
            WasmArray grad(out_dt, img.shape);
            const double norm = std::sqrt(static_cast<double>(ndim));
            for (std::size_t d_axis = 0; d_axis < ndim; ++d_axis) {
                run_axis(d_axis, grad);
                if (out_dt == WasmDType::Float32) {
                    float* dst = out.mut_ptr<float>();
                    const float* g = grad.ptr<float>();
                    for (std::size_t i = 0; i < img.n; ++i) dst[i] += g[i] * g[i];
                } else {
                    double* dst = out.mut_ptr<double>();
                    const double* g = grad.ptr<double>();
                    for (std::size_t i = 0; i < img.n; ++i) dst[i] += g[i] * g[i];
                }
            }
            if (out_dt == WasmDType::Float32) {
                float* dst = out.mut_ptr<float>();
                for (std::size_t i = 0; i < img.n; ++i) dst[i] = static_cast<float>(std::sqrt(dst[i]) / norm);
            } else {
                double* dst = out.mut_ptr<double>();
                for (std::size_t i = 0; i < img.n; ++i) dst[i] = std::sqrt(dst[i]) / norm;
            }
        }
    }

    if (has_mask) {
        const auto mask = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype_code, mask_shape_js);
        erode_and_apply_mask(out, mask);
    }
    return out;
}

WasmArray filters_farid(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                        const std::vector<int>& axes_in, const std::string& mode_str, double cval, bool directional,
                        bool has_mask, std::uintptr_t mask_ptr, int mask_dtype_code,
                        const std::vector<double>& mask_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::vector<std::ptrdiff_t> axes(axes_in.begin(), axes_in.end());
    const FaridBorder border = parse_farid_border(mode_str);
    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, img.shape);
    slimcv::farid_into(img.ptr, out.bytes.data(), to_pixel_type(img.dtype), img.shape, axes, border, cval, directional);
    if (has_mask) {
        const auto mask = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype_code, mask_shape_js);
        erode_and_apply_mask(out, mask);
    }
    return out;
}

WasmArray filters_small_edge(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                             int op_code, bool has_mask, std::uintptr_t mask_ptr, int mask_dtype_code,
                             const std::vector<double>& mask_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (op_code < 0 || op_code > 3) {
        throw std::invalid_argument("Unsupported small edge operation");
    }
    const auto op = static_cast<SmallEdge>(op_code);
    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, img.shape);

    if (op == SmallEdge::laplace && (img.shape.size() != 2 || img.n == 0)) {
        if (img.dtype == WasmDType::Float32) {
            slimcv::laplace_nd_into(img.as_typed<float>(), out.mut_ptr<float>(), img.shape);
        } else if (img.dtype == WasmDType::Float64) {
            slimcv::laplace_nd_into(img.as_typed<double>(), out.mut_ptr<double>(), img.shape);
        } else if (img.dtype == WasmDType::UInt8) {
            slimcv::laplace_nd_into(img.as_typed<std::uint8_t>(), out.mut_ptr<double>(), img.shape);
        } else {
            WasmArray converted(WasmDType::Float64, img.shape);
            slimcv::convert_into(img.ptr, converted.bytes.data(), img.n, to_pixel_type(img.dtype), PixelType::float64);
            slimcv::laplace_nd_into(converted.ptr<double>(), out.mut_ptr<double>(), img.shape);
        }
    } else {
        slimcv::small_edge_numeric_into(img.ptr, out.bytes.data(), img.shape, to_pixel_type(img.dtype), op);
    }

    if (has_mask) {
        const auto mask = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype_code, mask_shape_js);
        erode_and_apply_mask(out, mask);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Ridge filters (sato, meijering, frangi, hessian)
// ---------------------------------------------------------------------------

template <typename Accumulate>
static WasmArray accumulate_ridge_scales(const WasmInputView& img, WasmDType out_dt,
                                         const std::vector<double>& sigmas, bool black_ridges,
                                         const std::string& mode_str, double cval, Accumulate accumulate) {
    const std::size_t ndim = img.shape.size();
    const bool single = (out_dt == WasmDType::Float32);
    const GaussianBorder border = parse_gaussian_border(mode_str);
    const std::vector<GaussianBorder> borders(ndim, border);

    WasmArray prepared(out_dt, img.shape);
    slimcv::ridge_prepare_into(img.ptr, to_pixel_type(img.dtype), prepared.bytes.data(), img.n, single, !black_ridges);

    const std::size_t n_fields = ndim * (ndim + 1) / 2;
    std::vector<WasmArray> fields;
    std::vector<void*> field_ptrs(n_fields);
    std::vector<const void*> field_cptrs(n_fields);
    for (std::size_t f = 0; f < n_fields; ++f) {
        fields.emplace_back(out_dt, img.shape);
        field_ptrs[f] = fields.back().bytes.data();
        field_cptrs[f] = fields.back().bytes.data();
    }

    WasmArray prev(out_dt, img.shape);
    WasmArray curr(out_dt, img.shape);
    bool has_prev = false;

    for (double sigma : sigmas) {
        if (sigma < 0.0 || !std::isfinite(sigma)) {
            throw std::invalid_argument("sigmas must be finite and nonnegative");
        }
        const auto plans = build_hessian_plans(ndim, sigma, borders, cval, true);
        if (!slimcv::hessian_matrix_into(prepared.bytes.data(), to_pixel_type(out_dt), field_ptrs.data(),
                                            img.shape, plans, true, false)) {
            throw std::runtime_error("hessian_matrix_into rejected input");
        }
        accumulate(field_cptrs.data(), has_prev ? prev.bytes.data() : nullptr, curr.bytes.data(), sigma);
        std::swap(prev.bytes, curr.bytes);
        has_prev = true;
    }
    return prev;
}

WasmArray filters_sato(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                       const std::vector<double>& sigmas, bool black_ridges,
                       const std::string& mode_str, double cval) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("The parameter `image` must be a 2-or-3-dimensional array");
    }
    if (img.n == 0) {
        throw std::invalid_argument("The parameter `image` cannot be an empty array");
    }
    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const bool single = (out_dt == WasmDType::Float32);
    if (sigmas.empty()) {
        WasmArray out(out_dt, img.shape);
        if (!out.bytes.empty()) std::memset(out.bytes.data(), 0, out.bytes.size());
        return out;
    }
    return accumulate_ridge_scales(img, out_dt, sigmas, black_ridges, mode_str, cval,
        [&](const void* const* fields, const void* previous, void* current, double sigma) {
            const double factor = sigma * sigma;
            if (!slimcv::sato_accumulate_into(fields, previous, current,
                                                 img.n, ndim, single, single, single, single, factor)) {
                throw std::runtime_error("sato_accumulate_into rejected input");
            }
        });
}

WasmArray filters_meijering(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                            const std::vector<double>& sigmas, bool has_alpha, double alpha_in, bool black_ridges,
                            const std::string& mode_str, double cval) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim < 1 || ndim > 5) {
        throw std::invalid_argument("meijering requires 1D to 5D image");
    }
    if (img.n == 0) {
        throw std::invalid_argument("The parameter `image` cannot be an empty array");
    }
    const double alpha = has_alpha ? alpha_in : (1.0 / static_cast<double>(ndim + 1));
    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const bool single = (out_dt == WasmDType::Float32);
    if (sigmas.empty()) {
        WasmArray out(out_dt, img.shape);
        if (!out.bytes.empty()) std::memset(out.bytes.data(), 0, out.bytes.size());
        return out;
    }
    return accumulate_ridge_scales(img, out_dt, sigmas, black_ridges, mode_str, cval,
        [&](const void* const* fields, const void* previous, void* current, double) {
            if (!slimcv::meijering_accumulate_into(fields, previous, current,
                                                      img.n, ndim, single, alpha)) {
                throw std::runtime_error("meijering_accumulate_into rejected input");
            }
        });
}

WasmArray filters_frangi(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                         const std::vector<double>& sigmas, double alpha, double beta,
                         bool has_gamma, double gamma, bool black_ridges,
                         const std::string& mode_str, double cval, bool finish_hessian) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("The parameter `image` must be a 2-or-3-dimensional array");
    }
    if (img.n == 0) {
        throw std::invalid_argument("The parameter `image` cannot be an empty array");
    }
    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const bool single = (out_dt == WasmDType::Float32);
    if (sigmas.empty()) {
        WasmArray out(out_dt, img.shape);
        if (!out.bytes.empty()) std::memset(out.bytes.data(), 0, out.bytes.size());
        if (finish_hessian) slimcv::ridge_hessian_finish_into(out.bytes.data(), out.numel(), single);
        return out;
    }
    FrangiParameters params;
    params.alpha_den = 2.0 * alpha * alpha;
    params.beta_den = 2.0 * beta * beta;
    params.gamma_den = has_gamma ? (2.0 * gamma * gamma) : 0.0;
    params.alpha_single = single;
    params.beta_single = single;
    params.gamma_single = single;
    params.automatic_gamma = !has_gamma;
    params.gamma_compute_single = single;

    auto prev = accumulate_ridge_scales(img, out_dt, sigmas, black_ridges, mode_str, cval,
        [&](const void* const* fields, const void* previous, void* current, double) {
            if (!slimcv::frangi_accumulate_into(fields, previous, current,
                                                   img.n, ndim, single, params)) {
                throw std::runtime_error("frangi_accumulate_into rejected input");
            }
        });
    if (finish_hessian) {
        slimcv::ridge_hessian_finish_into(prev.bytes.data(), prev.numel(), single);
    }
    return prev;
}

// ---------------------------------------------------------------------------
// Gabor
// ---------------------------------------------------------------------------

WasmArray filters_gabor_kernel(double frequency, double theta, double bandwidth,
                               bool has_sx, double sx_in, bool has_sy, double sy_in,
                               double n_stds, double offset, bool single, bool accurate) {
    double sx = 0.0, sy = 0.0, ct = 0.0, st = 0.0;
    std::size_t height = 0, width = 0;
    compute_gabor_dims(frequency, theta, bandwidth, has_sx, sx_in, has_sy, sy_in, n_stds, sx, sy, height, width, ct, st);

    const GaborParameters params{
        ct,
        st,
        sx * sx,
        sy * sy,
        2.0 * 3.14159265358979323846 * frequency,
        offset,
        1.0 / (2.0 * 3.14159265358979323846 * sx * sy),
    };
    WasmArray out(single ? WasmDType::Complex64 : WasmDType::Complex128, {height, width});
    if (accurate) {
        slimcv::gabor_kernel_accurate_into(out.bytes.data(), single, height, width, params);
    } else {
        slimcv::gabor_kernel_into(out.bytes.data(), single, height, width, params);
    }
    return out;
}

std::vector<WasmArray> filters_gabor(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                                     double frequency, double theta, double bandwidth,
                                     bool has_sx, double sx_in, bool has_sy, double sy_in,
                                     double n_stds, double offset, const std::string& mode_str, double cval) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (img.shape.size() != 2) {
        throw std::invalid_argument("The parameter `image` must be a 2-dimensional array");
    }
    if (img.n == 0) {
        throw std::invalid_argument("The parameter `image` cannot be an empty array");
    }
    const GaussianBorder border = parse_gaussian_border(mode_str);
    const bool single = (img.dtype == WasmDType::Float32);
    const bool accurate = (img.dtype != WasmDType::Float32 && img.dtype != WasmDType::Float64);

    double sx = 0.0, sy = 0.0, ct = 0.0, st = 0.0;
    std::size_t kh = 0, kw = 0;
    compute_gabor_dims(frequency, theta, bandwidth, has_sx, sx_in, has_sy, sy_in, n_stds, sx, sy, kh, kw, ct, st);
    const GaborParameters params{
        ct,
        st,
        sx * sx,
        sy * sy,
        2.0 * 3.14159265358979323846 * frequency,
        offset,
        1.0 / (2.0 * 3.14159265358979323846 * sx * sy),
    };
    WasmArray kernel(single ? WasmDType::Complex64 : WasmDType::Complex128, {kh, kw});
    if (accurate) {
        slimcv::gabor_kernel_accurate_into(kernel.bytes.data(), single, kh, kw, params);
    } else {
        slimcv::gabor_kernel_into(kernel.bytes.data(), single, kh, kw, params);
    }

    WasmArray real_out(img.dtype, img.shape);
    WasmArray imag_out(img.dtype, img.shape);
    slimcv::gabor_filter_into(img.ptr, to_pixel_type(img.dtype), real_out.bytes.data(), imag_out.bytes.data(),
                                 img.shape[0], img.shape[1], kernel.bytes.data(), single, kh, kw, border, cval, false);
    return {std::move(real_out), std::move(imag_out)};
}

// ---------------------------------------------------------------------------
// Median / Correlate Sparse / Rank Order / Hysteresis
// ---------------------------------------------------------------------------

WasmArray filters_median(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                         std::uintptr_t fp_ptr, int fp_dtype_code, const std::vector<double>& fp_shape_js,
                         const std::string& mode_str, double cval, int out_dtype_code) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const auto fp = WasmInputView::from_wasm_heap(fp_ptr, fp_dtype_code, fp_shape_js);
    if (fp.shape.size() != img.shape.size()) {
        throw std::invalid_argument("footprint.ndim must match image.ndim");
    }
    const GaussianBorder border = parse_gaussian_border(mode_str);
    const WasmDType out_dt = (out_dtype_code >= 0) ? static_cast<WasmDType>(out_dtype_code) : img.dtype;
    const std::size_t ndim = fp.shape.size();
    const bool all_ones_shape = std::all_of(
        fp.shape.begin(), fp.shape.end(), [](std::size_t d) { return d == 1; });

    const auto filter = [&](const auto& fp_vals) -> WasmArray {
        if (all_ones_shape) {
            if (fp.n == 0 || fp_vals[0] == 0) {
                throw std::invalid_argument("rank not within filter footprint size");
            }
            WasmArray out(out_dt, img.shape);
            slimcv::convert_into(
                img.ptr, out.bytes.data(), img.n, to_pixel_type(img.dtype), to_pixel_type(out_dt));
            return out;
        }

        if (ndim == 2 && fp.shape[0] == 3 && fp.shape[1] == 3 &&
            img.shape[0] >= 3 && img.shape[1] >= 3 && out_dt == img.dtype &&
            (out_dt == WasmDType::UInt8 || out_dt == WasmDType::Float32 ||
             out_dt == WasmDType::Float64)) {
            constexpr unsigned full_mask = 0b111111111;
            constexpr unsigned cross_mask = 0b010111010;
            unsigned mask = 0;
            for (std::size_t i = 0; i < fp.n; ++i) {
                if (fp_vals[i] != 0) {
                    mask |= 1u << i;
                }
            }
            if (mask == full_mask || mask == cross_mask) {
                WasmArray out(out_dt, img.shape);
                const bool cross_only = mask == cross_mask;
                const std::size_t h = img.shape[0];
                const std::size_t w = img.shape[1];
                bool handled = false;
                if (out_dt == WasmDType::UInt8) {
                    const auto cv = static_cast<std::uint8_t>(static_cast<std::int64_t>(cval));
                    handled = try_median_3x3_simd(
                        img.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(),
                        h, w, border, cv, cross_only);
                } else if (out_dt == WasmDType::Float32) {
                    handled = try_median_3x3_simd(
                        img.as_typed<float>(), out.mut_ptr<float>(),
                        h, w, border, static_cast<float>(cval), cross_only);
                } else {
                    handled = try_median_3x3_simd(
                        img.as_typed<double>(), out.mut_ptr<double>(),
                        h, w, border, cval, cross_only);
                }
                if (handled) {
                    return out;
                }
            }
        }

        std::vector<std::vector<std::size_t>> coords;
        std::vector<std::size_t> pos(ndim, 0);
        for (std::size_t i = 0; i < fp.n; ++i) {
            if (fp_vals[i] != 0) {
                coords.push_back(pos);
            }
            for (std::size_t d = ndim; d-- > 0;) {
                if (++pos[d] < fp.shape[d]) {
                    break;
                }
                pos[d] = 0;
            }
        }
        if (coords.empty()) {
            throw std::invalid_argument("rank not within filter footprint size");
        }
        if (img.n == 0) {
            return WasmArray(out_dt, img.shape);
        }

        WasmArray out(out_dt, img.shape);
        const std::size_t rank = coords.size() / 2;
        const std::int64_t integer_cval = static_cast<std::int64_t>(cval);
        const auto info = slimcv::median_filter_into(
            img.ptr, out.bytes.data(), to_pixel_type(img.dtype), to_pixel_type(out_dt),
            img.shape, fp.shape, coords, rank, border, cval, integer_cval,
            coords.size() > 2, false, false, !(coords.size() <= 2 && coords.size() == fp.n));
        (void)info;
        return out;
    };

    if (fp.dtype == WasmDType::Bool || fp.dtype == WasmDType::UInt8) {
        return filter(fp.as_typed<std::uint8_t>());
    }
    return filter(view_as_const<double>(fp));
}

WasmArray filters_correlate_sparse(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                                   std::uintptr_t ker_ptr, int ker_dtype_code, const std::vector<double>& ker_shape_js,
                                   const std::string& mode_str) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const auto ker = WasmInputView::from_wasm_heap(ker_ptr, ker_dtype_code, ker_shape_js);
    if (img.shape.size() < 1 || img.shape.size() > 16 || ker.shape.size() != img.shape.size()) {
        throw std::invalid_argument("Image and kernel must have matching rank in [1, 16]");
    }
    const bool valid = (mode_str == "valid");
    const GaussianBorder border = valid ? GaussianBorder::reflect : parse_gaussian_border(mode_str);
    const std::size_t ndim = img.shape.size();

    if (!valid) {
        for (std::size_t d : ker.shape) {
            if (d == 0 || d % 2 == 0) {
                throw std::invalid_argument("Kernel dimensions must be positive and odd");
            }
        }
    } else {
        for (std::size_t d = 0; d < ndim; ++d) {
            if (ker.shape[d] == 0 || ker.shape[d] > img.shape[d] + 1) {
                throw std::invalid_argument("Invalid kernel shape for mode='valid'");
            }
        }
    }

    const WasmDType work_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const PixelType work_pt = to_pixel_type(work_dt);
    std::vector<std::size_t> out_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        out_shape[d] = valid ? (img.shape[d] + 1 - ker.shape[d]) : img.shape[d];
    }

    ConstTypedView<double> img_f64;
    const void* img_work_ptr = nullptr;
    if (img.dtype == work_dt) {
        img_work_ptr = img.ptr;
    } else {
        img_f64 = view_as_const<double>(img);
        img_work_ptr = img_f64.data();
    }

    const auto k_vals = view_as_const<double>(ker);
    std::vector<std::vector<std::size_t>> coords;
    std::vector<double> w64;
    std::vector<std::size_t> pos(ndim, 0);
    for (std::size_t i = 0; i < ker.n; ++i) {
        if (k_vals[i] != 0.0) {
            coords.push_back(pos);
            w64.push_back(k_vals[i]);
        }
        for (std::size_t d = ndim; d-- > 0;) {
            if (++pos[d] < ker.shape[d]) break;
            pos[d] = 0;
        }
    }
    const std::vector<std::size_t> corner(ndim, 0);
    if (coords.empty() || coords[0] != corner) {
        coords.insert(coords.begin(), corner);
        w64.insert(w64.begin(), 0.0);
    }

    WasmArray out(work_dt, out_shape);
    if (work_dt == WasmDType::Float32) {
        std::vector<float> w32(w64.size());
        for (std::size_t i = 0; i < w64.size(); ++i) w32[i] = static_cast<float>(w64[i]);
        slimcv::correlate_sparse_into(img_work_ptr, out.bytes.data(), work_pt,
                                         img.shape, ker.shape, coords, w32.data(), border, valid);
    } else {
        slimcv::correlate_sparse_into(img_work_ptr, out.bytes.data(), work_pt,
                                         img.shape, ker.shape, coords, w64.data(), border, valid);
    }
    return out;
}

std::vector<WasmArray> filters_rank_order(std::uintptr_t img_ptr, int img_dtype_code,
                                          const std::vector<double>& img_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (img.n == 0) {
        throw std::invalid_argument("index -1 is out of bounds for axis 0 with size 0");
    }
    const WasmDType rank_dt = (img.n <= 255) ? WasmDType::UInt8
                              : (img.n <= 65535) ? WasmDType::UInt16
                                                 : WasmDType::UInt32;
    WasmArray labels(rank_dt, img.shape);
    std::vector<std::size_t> representatives;
    const bool ok = slimcv::rank_order_into(
        img.ptr, img.n, to_pixel_type(img.dtype), labels.bytes.data(), to_pixel_type(rank_dt), representatives);

    if (!ok) {
        // Fallback deterministic sort for NaNs / mixed signed zeros.
        const auto vals = view_as_const<double>(img);
        std::vector<std::size_t> order(img.n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const double va = vals[a], vb = vals[b];
            if (std::isnan(va) && std::isnan(vb)) return false;
            if (std::isnan(va)) return false;
            if (std::isnan(vb)) return true;
            return va < vb;
        });
        representatives.clear();
        std::size_t rank_idx = 0;
        for (std::size_t i = 0; i < img.n; ++i) {
            const std::size_t cur = order[i];
            if (i == 0 || (vals[cur] != vals[order[i - 1]] && !(std::isnan(vals[cur]) && std::isnan(vals[order[i - 1]])))) {
                if (i > 0) ++rank_idx;
                representatives.push_back(cur);
            }
            if (rank_dt == WasmDType::UInt8) labels.mut_ptr<std::uint8_t>()[cur] = static_cast<std::uint8_t>(rank_idx);
            else if (rank_dt == WasmDType::UInt16) labels.mut_ptr<std::uint16_t>()[cur] = static_cast<std::uint16_t>(rank_idx);
            else labels.mut_ptr<std::uint32_t>()[cur] = static_cast<std::uint32_t>(rank_idx);
        }
    }

    WasmArray orig_values(img.dtype, {representatives.size()});
    const std::size_t item = dtype_size(img.dtype);
    const auto* src_bytes = static_cast<const std::uint8_t*>(img.ptr);
    for (std::size_t i = 0; i < representatives.size(); ++i) {
        std::memcpy(orig_values.bytes.data() + i * item, src_bytes + representatives[i] * item, item);
    }
    return {std::move(labels), std::move(orig_values)};
}

WasmArray filters_apply_hysteresis_threshold(
    std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
    std::uintptr_t low_ptr, int low_dtype_code, const std::vector<double>& low_shape_js,
    std::uintptr_t high_ptr, int high_dtype_code, const std::vector<double>& high_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const auto low = WasmInputView::from_wasm_heap(low_ptr, low_dtype_code, low_shape_js);
    const auto high = WasmInputView::from_wasm_heap(high_ptr, high_dtype_code, high_shape_js);

    const auto clip_shape = broadcast_shapes(low.shape, high.shape);
    const auto out_shape = broadcast_shapes(img.shape, clip_shape);
    std::size_t total = 1;
    for (std::size_t d : out_shape) total *= d;
    if (total == 0) {
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    }

    // Compare in float64 (or float32 if all float32, or exact same integral type).
    const bool all_f32 = (img.dtype == WasmDType::Float32 && low.dtype == WasmDType::Float32 && high.dtype == WasmDType::Float32);
    const bool all_same_int = (img.dtype == low.dtype && img.dtype == high.dtype &&
                               img.dtype != WasmDType::Float32 && img.dtype != WasmDType::Float64);

    std::vector<std::uint8_t> weak(total, 0);
    std::vector<std::uint8_t> strong(total, 0);

    if (all_f32 || all_same_int) {
        const PixelType pt = to_pixel_type(img.dtype);
        const std::size_t clip_n = checked_numel(clip_shape);
        WasmArray clipped(img.dtype, clip_shape);
        HysteresisView low_v{low.ptr, pt, broadcast_element_strides(low.shape, clip_shape)};
        HysteresisView high_clip_v{high.ptr, pt, broadcast_element_strides(high.shape, clip_shape)};
        slimcv::hysteresis_minimum_into(low_v, high_clip_v, clipped.bytes.data(), clip_shape);

        HysteresisView img_v{img.ptr, pt, broadcast_element_strides(img.shape, out_shape)};
        HysteresisView weak_v{clipped.bytes.data(), pt, broadcast_element_strides(clip_shape, out_shape)};
        HysteresisView strong_v{high.ptr, pt, broadcast_element_strides(high.shape, out_shape)};
        slimcv::hysteresis_greater_into(img_v, weak_v, weak.data(), out_shape);
        slimcv::hysteresis_greater_into(img_v, strong_v, strong.data(), out_shape);
    } else {
        const auto img_d = view_as_const<double>(img);
        const auto low_d = view_as_const<double>(low);
        const auto high_d = view_as_const<double>(high);
        const std::size_t clip_n = checked_numel(clip_shape);
        std::vector<double> clipped(clip_n);
        HysteresisView low_v{low_d.data(), PixelType::float64, broadcast_element_strides(low.shape, clip_shape)};
        HysteresisView high_clip_v{high_d.data(), PixelType::float64, broadcast_element_strides(high.shape, clip_shape)};
        slimcv::hysteresis_minimum_into(low_v, high_clip_v, clipped.data(), clip_shape);

        HysteresisView img_v{img_d.data(), PixelType::float64, broadcast_element_strides(img.shape, out_shape)};
        HysteresisView weak_v{clipped.data(), PixelType::float64, broadcast_element_strides(clip_shape, out_shape)};
        HysteresisView strong_v{high_d.data(), PixelType::float64, broadcast_element_strides(high.shape, out_shape)};
        slimcv::hysteresis_greater_into(img_v, weak_v, weak.data(), out_shape);
        slimcv::hysteresis_greater_into(img_v, strong_v, strong.data(), out_shape);
    }

    WasmArray out(WasmDType::Bool, out_shape);
    slimcv::hysteresis_connect_into(weak.data(), strong.data(), out.mut_ptr<std::uint8_t>(), out_shape);
    return out;
}

// ---------------------------------------------------------------------------
// Thresholds
// ---------------------------------------------------------------------------

double filters_threshold_otsu(
    bool has_img, std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
    int nbins, bool has_hist,
    std::uintptr_t counts_ptr, int counts_dtype_code, const std::vector<double>& counts_shape_js,
    std::uintptr_t centers_ptr, int centers_dtype_code, const std::vector<double>& centers_shape_js) {
    WasmInputView img{};
    if (has_img) img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (!has_hist && has_img && img.dtype == WasmDType::UInt8 && img.n > 0) {
        return static_cast<double>(slimcv::threshold_otsu(img.as_typed<std::uint8_t>(), 1, img.n));
    }
    WasmInputView hc{}, hcen{};
    if (has_hist) {
        hc = WasmInputView::from_wasm_heap(counts_ptr, counts_dtype_code, counts_shape_js);
        if (centers_ptr != 0) hcen = WasmInputView::from_wasm_heap(centers_ptr, centers_dtype_code, centers_shape_js);
    }
    const auto h = prepare_histogram(has_img, img, static_cast<std::size_t>(nbins), has_hist, hc, hcen, true);
    if (h.constant) return h.constant_val;
    if (h.counts.size() == 1) return h.centers[0];

    const std::size_t n = h.counts.size();
    std::vector<double> w1(n), w2(n), m1(n), m2(n);
    double cw = 0.0, cm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cw += h.counts[i];
        cm += h.counts[i] * h.centers[i];
        w1[i] = cw;
        m1[i] = cw > 0.0 ? cm / cw : 0.0;
    }
    cw = 0.0;
    cm = 0.0;
    for (std::size_t i = n; i-- > 0;) {
        cw += h.counts[i];
        cm += h.counts[i] * h.centers[i];
        w2[i] = cw;
        m2[i] = cw > 0.0 ? cm / cw : 0.0;
    }
    double best = -1.0;
    std::size_t best_idx = 0;
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const double diff = m1[i] - m2[i + 1];
        const double var12 = w1[i] * w2[i + 1] * diff * diff;
        if (var12 > best) {
            best = var12;
            best_idx = i;
        }
    }
    return h.centers[best_idx];
}

double filters_threshold_mean(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (img.n == 0) {
        throw std::invalid_argument("Input image cannot be empty");
    }
    if (img.dtype == WasmDType::UInt8) {
        return slimcv::threshold_mean(img.as_typed<std::uint8_t>(), 1, img.n);
    }
    if (img.dtype == WasmDType::Float32) {
        return slimcv::threshold_mean(img.as_typed<float>(), 1, img.n);
    }
    if (img.dtype == WasmDType::Float64) {
        return slimcv::threshold_mean(img.as_typed<double>(), 1, img.n);
    }
    const auto f64 = view_as_const<double>(img);
    return slimcv::threshold_mean(f64.data(), 1, img.n);
}

double filters_threshold_li(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                            bool has_tol, double tol_in, bool has_guess, double guess_in,
                            emscripten::val iter_callback) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (img.n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    ConstTypedView<double> f64_fallback;
    const void* data_ptr = img.ptr;
    PixelType pt = to_pixel_type(img.dtype);
    if (pt != PixelType::boolean && pt != PixelType::uint8 && pt != PixelType::uint16 &&
        pt != PixelType::float32 && pt != PixelType::float64) {
        f64_fallback = view_as_const<double>(img);
        data_ptr = f64_fallback.data();
        pt = PixelType::float64;
    }

    auto li = std::make_unique<slimcv::LiImage>(data_ptr, img.n, pt);
    if (li->kind() == LiKind::unsupported) {
        f64_fallback = view_as_const<double>(img);
        li = std::make_unique<slimcv::LiImage>(f64_fallback.data(), img.n, PixelType::float64);
        pt = PixelType::float64;
    }

    switch (li->kind()) {
        case LiKind::empty:
            return std::numeric_limits<double>::quiet_NaN();
        case LiKind::constant:
            return li->value();
        case LiKind::infinities:
            return 0.0;
        case LiKind::boolean_error:
            throw std::invalid_argument("Cannot threshold boolean image with Li method");
        case LiKind::unsupported:
            throw std::runtime_error("Unsupported Li image");
        case LiKind::ready:
            break;
    }

    double tolerance = tol_in;
    if (!has_tol || tolerance == 0.0) {
        if (pt == PixelType::uint8 || pt == PixelType::uint16) {
            tolerance = 0.5;
        } else {
            const double sp = li->spacing();
            tolerance = std::isnan(sp) ? std::numeric_limits<double>::quiet_NaN() : (sp * 0.5);
        }
    }
    if (tolerance < 0.0) {
        throw std::invalid_argument("Li tolerance must be nonnegative");
    }

    double shifted_guess = 0.0;
    if (has_guess) {
        const double low = li->minimum();
        const double high = li->maximum();
        shifted_guess = guess_in - low;
        if (!(shifted_guess > 0.0 && shifted_guess < high)) {
            throw std::invalid_argument("The initial guess for threshold_li must be within the range of the image.");
        }
    }

    const bool has_cb = !iter_callback.isUndefined() && !iter_callback.isNull();
    struct CbContext {
        emscripten::val* cb;
    } ctx{&iter_callback};
    LiMath math;
    math.log = [](double v, bool single, void*) -> double {
        return single ? static_cast<double>(std::log(static_cast<float>(v))) : std::log(v);
    };
    math.context = &ctx;
    math.iteration = has_cb ? +[](double v, bool /*updated*/, void* c) {
        (*static_cast<CbContext*>(c)->cb)(v);
    } : nullptr;

    const auto res = li->run(tolerance, has_guess, shifted_guess, &math);
    return res.value;
}

WasmArray filters_threshold_histogram(
    const std::string& method_name,
    bool has_img, std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
    int nbins, bool has_hist,
    std::uintptr_t counts_ptr, int counts_dtype_code, const std::vector<double>& counts_shape_js,
    std::uintptr_t centers_ptr, int centers_dtype_code, const std::vector<double>& centers_shape_js,
    bool return_all) {
    WasmInputView img{}, hc{}, hcen{};
    if (has_img) img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (has_hist) {
        hc = WasmInputView::from_wasm_heap(counts_ptr, counts_dtype_code, counts_shape_js);
        if (centers_ptr != 0) hcen = WasmInputView::from_wasm_heap(centers_ptr, centers_dtype_code, centers_shape_js);
    }

    const auto h = prepare_histogram(has_img, img, static_cast<std::size_t>(nbins), has_hist, hc, hcen, true);
    if (method_name == "triangle" && (h.constant || h.centers.size() == 1)) {
        const double val = h.constant ? h.constant_val : h.centers[0];
        return WasmArray::from_vector(std::vector<double>{val}, {1});
    }
    if (method_name == "isodata" && h.centers.size() == 1) {
        return WasmArray::from_vector(std::vector<double>{h.centers[0]}, {1});
    }

    HistogramThreshold kind;
    if (method_name == "yen") kind = HistogramThreshold::yen;
    else if (method_name == "triangle") kind = HistogramThreshold::triangle;
    else if (method_name == "isodata") kind = HistogramThreshold::isodata;
    else throw std::invalid_argument("Unknown histogram threshold method: " + method_name);

    std::vector<double> counts_f32 = h.counts;
    if (kind != HistogramThreshold::triangle) {
        for (double& c : counts_f32) c = static_cast<double>(static_cast<float>(c));
    }

    unsigned warnings = 0;
    const auto indices = slimcv::threshold_indices(
        counts_f32.data(), h.centers.data(), counts_f32.size(), kind, h.float_centers, &warnings, true, h.bin_width);
    if (indices.empty()) {
        throw std::runtime_error("Threshold computation produced no indices");
    }

    if (kind == HistogramThreshold::isodata && return_all) {
        std::vector<double> vals;
        vals.reserve(indices.size());
        for (std::size_t idx : indices) vals.push_back(h.centers[idx]);
        return WasmArray::from_vector(vals, {vals.size()});
    }
    return WasmArray::from_vector(std::vector<double>{h.centers[indices[0]]}, {1});
}

double filters_threshold_minimum(
    bool has_img, std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
    int nbins, int max_num_iter, bool has_hist,
    std::uintptr_t counts_ptr, int counts_dtype_code, const std::vector<double>& counts_shape_js,
    std::uintptr_t centers_ptr, int centers_dtype_code, const std::vector<double>& centers_shape_js) {
    if (max_num_iter <= 0) {
        throw std::invalid_argument("max_num_iter must be positive");
    }
    WasmInputView img{}, hc{}, hcen{};
    if (has_img) img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (has_hist) {
        hc = WasmInputView::from_wasm_heap(counts_ptr, counts_dtype_code, counts_shape_js);
        if (centers_ptr != 0) hcen = WasmInputView::from_wasm_heap(centers_ptr, centers_dtype_code, centers_shape_js);
    }
    const auto h = prepare_histogram(has_img, img, static_cast<std::size_t>(nbins), has_hist, hc, hcen, true);
    std::vector<float> counts_f(h.counts.size());
    for (std::size_t i = 0; i < h.counts.size(); ++i) counts_f[i] = static_cast<float>(h.counts[i]);
    const std::size_t idx = slimcv::threshold_minimum(counts_f.data(), counts_f.size(), static_cast<std::size_t>(max_num_iter));
    return h.centers[idx];
}

WasmArray filters_threshold_multiotsu(
    bool has_img, std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
    int classes, int nbins, bool has_hist,
    std::uintptr_t counts_ptr, int counts_dtype_code, const std::vector<double>& counts_shape_js,
    std::uintptr_t centers_ptr, int centers_dtype_code, const std::vector<double>& centers_shape_js) {
    if (classes < 2 || classes > 16) {
        throw std::invalid_argument("classes must be between 2 and 16");
    }
    WasmInputView img{}, hc{}, hcen{};
    if (has_img) img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (has_hist) {
        hc = WasmInputView::from_wasm_heap(counts_ptr, counts_dtype_code, counts_shape_js);
        if (centers_ptr != 0) hcen = WasmInputView::from_wasm_heap(centers_ptr, centers_dtype_code, centers_shape_js);
    }
    const auto h = prepare_histogram(has_img, img, static_cast<std::size_t>(nbins), has_hist, hc, hcen, true);
    double sum = 0.0;
    for (double c : h.counts) sum += c;
    std::vector<float> prob(h.counts.size());
    std::vector<std::size_t> nonzero_idx;
    for (std::size_t i = 0; i < h.counts.size(); ++i) {
        prob[i] = static_cast<float>(has_hist ? h.counts[i] : (h.counts[i] / sum));
        if (prob[i] != 0.0f) nonzero_idx.push_back(i);
    }
    if (nonzero_idx.size() < static_cast<std::size_t>(classes)) {
        throw std::invalid_argument("Not enough distinct values for requested number of classes");
    }
    if (nonzero_idx.size() == static_cast<std::size_t>(classes)) {
        std::vector<double> out(static_cast<std::size_t>(classes - 1));
        for (std::size_t i = 0; i + 1 < nonzero_idx.size(); ++i) out[i] = h.centers[nonzero_idx[i]];
        return WasmArray::from_vector(out, {out.size()});
    }
    const auto indices = slimcv::threshold_multiotsu(prob.data(), prob.size(), static_cast<std::size_t>(classes));
    if (indices.size() != static_cast<std::size_t>(classes - 1)) {
        throw std::runtime_error("threshold_multiotsu failed to find distinct thresholds");
    }
    std::vector<double> out(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) out[i] = h.centers[indices[i]];
    return WasmArray::from_vector(out, {out.size()});
}

WasmArray filters_local_threshold(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                                  const std::vector<double>& window_js, const std::string& method_name,
                                  double k, bool has_r, double r_val) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const auto window = cast_shape(window_js);
    LocalThreshold op;
    if (method_name == "niblack") op = LocalThreshold::niblack;
    else if (method_name == "sauvola") op = LocalThreshold::sauvola;
    else throw std::invalid_argument("Invalid local threshold method: " + method_name);

    const WasmDType out_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, img.shape);
    LocalThresholdParameters params;
    params.k = k;
    params.r = has_r ? r_val : std::numeric_limits<double>::quiet_NaN();
    params.divide_double = (img.dtype != WasmDType::Float32);
    params.r_double = (img.dtype != WasmDType::Float32);
    params.k_double = (img.dtype != WasmDType::Float32);
    slimcv::local_threshold_into(img.ptr, out.bytes.data(), to_pixel_type(img.dtype), img.shape, window, op, params);
    return out;
}

WasmArray filters_threshold_local(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                                  const std::vector<double>& block_js, const std::string& method_name,
                                  double offset, const std::string& mode_str,
                                  const std::vector<double>& sigmas_in, double cval) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const auto block = cast_shape(block_js);
    const std::size_t ndim = img.shape.size();
    if (block.size() != ndim) {
        throw std::invalid_argument("len(block_size) must equal image.ndim.");
    }
    for (std::size_t b : block) {
        if (b == 0 || b % 2 == 0) {
            throw std::invalid_argument("block_size must be odd!");
        }
    }
    const GaussianBorder border = parse_gaussian_border(mode_str);
    const WasmDType work_dt = (img.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const PixelType work_pt = to_pixel_type(work_dt);

    WasmArray out(work_dt, img.shape);
    if (method_name == "gaussian") {
        std::vector<double> sigmas_vec(ndim);
        for (std::size_t axis = 0; axis < ndim; ++axis) {
            const double s = sigmas_in.empty()
                                 ? (static_cast<double>(block[axis] - 1) / 6.0)
                                 : (sigmas_in.size() == 1 ? sigmas_in[0] : sigmas_in[axis]);
            if (s < 0.0) throw std::invalid_argument("Sigma values less than zero are not valid");
            sigmas_vec[axis] = s;
        }
        std::vector<GaussianBorder> borders(ndim, border);
        if (!try_gaussian_2d_fast(img.ptr, img.dtype, img.shape, sigmas_vec, borders,
                                  cval, true, 4.0, out.bytes.data(), work_dt)) {
            std::vector<GaussianPass> passes;
            for (std::size_t axis = 0; axis < ndim; ++axis) {
                if (sigmas_vec[axis] <= 1e-15) continue;
                GaussianPass p;
                p.axis = axis;
                p.weights = gaussian_weights(sigmas_vec[axis], 4.0);
                p.border = border;
                p.cval = cval;
                passes.push_back(std::move(p));
            }
            slimcv::gaussian_nd_into(img.ptr, out.bytes.data(), to_pixel_type(img.dtype), work_pt, img.shape, passes, true);
        }
    } else if (method_name == "mean" || method_name == "median") {
        WasmArray native(work_dt, img.shape);
        slimcv::gaussian_nd_into(img.ptr, native.bytes.data(), to_pixel_type(img.dtype), work_pt, img.shape, {}, true);
        const std::vector<GaussianBorder> borders(ndim, border);
        const AdaptiveMethod am = (method_name == "mean") ? AdaptiveMethod::mean : AdaptiveMethod::median;
        slimcv::adaptive_filter_into(native.bytes.data(), out.bytes.data(), work_pt, img.shape, block, borders, am, cval, false);
    } else {
        throw std::invalid_argument("Invalid method specified. Please use `generic`, `gaussian`, `mean`, or `median`.");
    }

    if (offset != 0.0 || std::signbit(offset)) {
        slimcv::adaptive_offset_into(out.bytes.data(), out.bytes.data(), out.numel(), work_pt, work_pt, offset);
    }
    return out;
}

// ---------------------------------------------------------------------------
// FFT & Window primitives
// ---------------------------------------------------------------------------

WasmArray filters_fft_r2c(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                          const std::vector<int>& axes_in, int workers) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    if (img.dtype == WasmDType::Complex64 || img.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("fft_r2c requires real input");
    }
    std::vector<std::size_t> axes;
    axes.reserve(axes_in.size());
    for (int a : axes_in) axes.push_back(static_cast<std::size_t>(a));
    if (axes.empty() || img.shape.empty()) {
        throw std::invalid_argument("FFT shape and axes must be nonempty");
    }

    std::vector<std::size_t> out_shape = img.shape;
    out_shape[axes.back()] = img.shape[axes.back()] / 2 + 1;

    if (img.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Complex64, out_shape);
        slimcv::detail::fft_r2c(img.shape, axes, img.as_typed<float>(), out.mut_ptr<std::complex<float>>(), workers);
        return out;
    }
    WasmArray out(WasmDType::Complex128, out_shape);
    if (img.dtype == WasmDType::Float64) {
        slimcv::detail::fft_r2c(img.shape, axes, img.as_typed<double>(), out.mut_ptr<std::complex<double>>(), workers);
    } else {
        const auto f64 = view_as_const<double>(img);
        slimcv::detail::fft_r2c(img.shape, axes, f64.data(), out.mut_ptr<std::complex<double>>(), workers);
    }
    return out;
}

WasmArray filters_fft_c2r(std::uintptr_t spec_ptr, int spec_dtype_code, const std::vector<double>& spec_shape_js,
                          const std::vector<double>& real_shape_js, const std::vector<int>& axes_in, int workers) {
    const auto spec = WasmInputView::from_wasm_heap(spec_ptr, spec_dtype_code, spec_shape_js);
    const auto real_shape = cast_shape(real_shape_js);
    std::vector<std::size_t> axes;
    axes.reserve(axes_in.size());
    for (int a : axes_in) axes.push_back(static_cast<std::size_t>(a));

    if (spec.dtype == WasmDType::Complex64) {
        WasmArray out(WasmDType::Float32, real_shape);
        slimcv::detail::fft_c2r(real_shape, axes, spec.as_typed<std::complex<float>>(), out.mut_ptr<float>(), workers);
        return out;
    }
    if (spec.dtype == WasmDType::Complex128) {
        WasmArray out(WasmDType::Float64, real_shape);
        slimcv::detail::fft_c2r(real_shape, axes, spec.as_typed<std::complex<double>>(), out.mut_ptr<double>(), workers);
        return out;
    }
    throw std::invalid_argument("fft_c2r requires complex64 or complex128 input");
}

WasmArray filters_fft_c2c(std::uintptr_t arr_ptr, int arr_dtype_code, const std::vector<double>& arr_shape_js,
                          const std::vector<int>& axes_in, bool forward, int workers) {
    const auto arr = WasmInputView::from_wasm_heap(arr_ptr, arr_dtype_code, arr_shape_js);
    std::vector<std::size_t> axes;
    axes.reserve(axes_in.size());
    for (int a : axes_in) axes.push_back(static_cast<std::size_t>(a));

    if (arr.dtype == WasmDType::Complex64) {
        WasmArray out(WasmDType::Complex64, arr.shape);
        slimcv::detail::fft_c2c(arr.shape, axes, arr.as_typed<std::complex<float>>(), out.mut_ptr<std::complex<float>>(), forward, workers);
        return out;
    }
    if (arr.dtype == WasmDType::Complex128) {
        WasmArray out(WasmDType::Complex128, arr.shape);
        slimcv::detail::fft_c2c(arr.shape, axes, arr.as_typed<std::complex<double>>(), out.mut_ptr<std::complex<double>>(), forward, workers);
        return out;
    }
    if (arr.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Complex64, arr.shape);
        slimcv::detail::fft_r2c_full(arr.shape, axes, arr.as_typed<float>(), out.mut_ptr<std::complex<float>>(), forward, workers);
        return out;
    }
    WasmArray out(WasmDType::Complex128, arr.shape);
    if (arr.dtype == WasmDType::Float64) {
        slimcv::detail::fft_r2c_full(arr.shape, axes, arr.as_typed<double>(), out.mut_ptr<std::complex<double>>(), forward, workers);
    } else {
        const auto f64 = view_as_const<double>(arr);
        slimcv::detail::fft_r2c_full(arr.shape, axes, f64.data(), out.mut_ptr<std::complex<double>>(), forward, workers);
    }
    return out;
}

WasmArray filters_window_sample(std::uintptr_t win_ptr, int win_dtype_code, const std::vector<double>& win_shape_js,
                                std::uintptr_t coords_ptr, int coords_dtype_code, const std::vector<double>& coords_shape_js,
                                int order, int workers) {
    const auto win = WasmInputView::from_wasm_heap(win_ptr, win_dtype_code, win_shape_js);
    const auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dtype_code, coords_shape_js);
    if (win.shape.size() != 1 || win.n == 0) {
        throw std::invalid_argument("window samples must be a nonempty 1D array");
    }
    const auto win_d = view_as_const<double>(win);
    const auto coords_f = view_as_const<float>(coords);
    WasmArray out(WasmDType::Float64, coords.shape);
    slimcv::detail::window_sample(win_d.data(), win.n, coords_f.data(), coords.n, out.mut_ptr<double>(), order, workers);
    return out;
}

} // namespace slimcv::wasm::filters

namespace slimcv::wasm::capi_detail {

namespace {
bool decode_border_code(int mode_code, GaussianBorder& out) {
    switch (mode_code) {
        case 0: out = GaussianBorder::reflect; return true;
        case 1: out = GaussianBorder::constant; return true;
        case 2: out = GaussianBorder::nearest; return true;
        case 3: out = GaussianBorder::mirror; return true;
        case 4: out = GaussianBorder::wrap; return true;
        default: return false;
    }
}
} // namespace

int sobel_2d_reflect_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w, void* dst) {
    if (h == 0 || w == 0) return -1;
    if (dt == WasmDType::UInt8) {
        slimcv::wasm::filters::edge_gradient_2d_simd(
            static_cast<const std::uint8_t*>(src), static_cast<double*>(dst), h, w, 0.25, 0.5, -1);
        return 0;
    }
    if (dt == WasmDType::Float32) {
        slimcv::wasm::filters::edge_gradient_2d_simd(
            static_cast<const float*>(src), static_cast<float*>(dst), h, w, 0.25, 0.5, -1);
        return 0;
    }
    if (dt == WasmDType::Float64) {
        slimcv::wasm::filters::edge_gradient_2d_simd(
            static_cast<const double*>(src), static_cast<double*>(dst), h, w, 0.25, 0.5, -1);
        return 0;
    }
    return -1;
}

int gaussian_2d_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w,
                    double sr, double sc, int mode_code, double cval,
                    double truncate, bool preserve_range, int out_dt_code, void* dst) {
    if (sr < 0.0 || sc < 0.0 || !std::isfinite(sr) || !std::isfinite(sc) || !std::isfinite(truncate)) {
        return -2;
    }
    GaussianBorder border{};
    if (!decode_border_code(mode_code, border)) {
        return -1;
    }
    WasmDType target_dt = (out_dt_code >= 0)
                              ? static_cast<WasmDType>(out_dt_code)
                              : (dt == WasmDType::Float32 ? WasmDType::Float32 : WasmDType::Float64);
    if (target_dt != WasmDType::Float32 && target_dt != WasmDType::Float64) {
        return -2;
    }
    const std::vector<std::size_t> shape{h, w};
    const std::vector<double> sigmas{sr, sc};
    const std::vector<GaussianBorder> borders{border, border};
    return slimcv::wasm::filters::try_gaussian_2d_fast(
               src, dt, shape, sigmas, borders, cval, preserve_range, truncate, dst, target_dt)
               ? 0
               : -1;
}

int median_3x3_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w,
                   bool cross_only, int mode_code, double cval, void* dst) {
    GaussianBorder border{};
    if (!decode_border_code(mode_code, border)) {
        return -1;
    }
    bool handled = false;
    if (dt == WasmDType::UInt8) {
        const auto cv = static_cast<std::uint8_t>(static_cast<std::int64_t>(cval));
        handled = slimcv::wasm::filters::try_median_3x3_simd(
            static_cast<const std::uint8_t*>(src), static_cast<std::uint8_t*>(dst),
            h, w, border, cv, cross_only);
    } else if (dt == WasmDType::Float32) {
        handled = slimcv::wasm::filters::try_median_3x3_simd(
            static_cast<const float*>(src), static_cast<float*>(dst),
            h, w, border, static_cast<float>(cval), cross_only);
    } else if (dt == WasmDType::Float64) {
        handled = slimcv::wasm::filters::try_median_3x3_simd(
            static_cast<const double*>(src), static_cast<double*>(dst),
            h, w, border, cval, cross_only);
    }
    return handled ? 0 : -1;
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_filters) {
    using namespace emscripten;
    using namespace slimcv::wasm::filters;

    function("filters_gaussian", &filters_gaussian);
    function("filters_difference_of_gaussians", &filters_difference_of_gaussians);
    function("filters_unsharp_mask", &filters_unsharp_mask);
    function("filters_edge_gradient", &filters_edge_gradient);
    function("filters_farid", &filters_farid);
    function("filters_small_edge", &filters_small_edge);
    function("filters_sato", &filters_sato);
    function("filters_meijering", &filters_meijering);
    function("filters_frangi", &filters_frangi);
    function("filters_gabor_kernel", &filters_gabor_kernel);
    function("filters_gabor", &filters_gabor);
    function("filters_median", &filters_median);
    function("filters_correlate_sparse", &filters_correlate_sparse);
    function("filters_rank_order", &filters_rank_order);
    function("filters_apply_hysteresis_threshold", &filters_apply_hysteresis_threshold);
    function("filters_threshold_otsu", &filters_threshold_otsu);
    function("filters_threshold_mean", &filters_threshold_mean);
    function("filters_threshold_li", &filters_threshold_li);
    function("filters_threshold_histogram", &filters_threshold_histogram);
    function("filters_threshold_minimum", &filters_threshold_minimum);
    function("filters_threshold_multiotsu", &filters_threshold_multiotsu);
    function("filters_local_threshold", &filters_local_threshold);
    function("filters_threshold_local", &filters_threshold_local);
    function("filters_fft_r2c", &filters_fft_r2c);
    function("filters_fft_c2r", &filters_fft_c2r);
    function("filters_fft_c2c", &filters_fft_c2c);
    function("filters_window_sample", &filters_window_sample);
}
