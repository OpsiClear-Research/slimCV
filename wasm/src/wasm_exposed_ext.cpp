#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"

#include "slimcv/image_layout_stats.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/pixel_ops.hpp"
#include "slimcv/reconstruction.hpp"
#include "slimcv/spline_filter.hpp"
#include "slimcv/uniform_filter.hpp"
#include "slimcv/windowed_resample.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace slimcv::wasm::exposed {

namespace {

slimcv::ResampleKernel parse_resample_kernel(const std::string& method) {
    if (method == "lanczos") return slimcv::ResampleKernel::lanczos;
    if (method == "bicubic") return slimcv::ResampleKernel::bicubic;
    if (method == "hamming") return slimcv::ResampleKernel::hamming;
    if (method == "box") return slimcv::ResampleKernel::box;
    if (method == "bilinear") return slimcv::ResampleKernel::bilinear;
    if (method == "nearest") return slimcv::ResampleKernel::nearest;
    throw std::invalid_argument("Unsupported resample method: " + method);
}

slimcv::GaussianBorder parse_gaussian_border(const std::string& mode) {
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "constant" || mode == "grid-constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap" || mode == "grid-wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported boundary mode: " + mode);
}

slimcv::MorphologyMode parse_morphology_mode(const std::string& mode) {
    if (mode == "reflect") return slimcv::MorphologyMode::reflect;
    if (mode == "constant") return slimcv::MorphologyMode::constant;
    if (mode == "nearest") return slimcv::MorphologyMode::nearest;
    if (mode == "mirror") return slimcv::MorphologyMode::mirror;
    if (mode == "wrap") return slimcv::MorphologyMode::wrap;
    if (mode == "max") return slimcv::MorphologyMode::maximum;
    if (mode == "min") return slimcv::MorphologyMode::minimum;
    if (mode == "ignore") return slimcv::MorphologyMode::ignore;
    throw std::invalid_argument("Unsupported morphology mode: " + mode);
}

std::vector<std::uint8_t> to_canonical_bool(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) return out;
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) out[i] = p[i] ? 1 : 0;
        return out;
    }
    auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) out[i] = (vals[i] != 0.0) ? 1 : 0;
    return out;
}

slimcv::ReconstructionType to_recon_type(WasmDType dt) {
    using T = slimcv::ReconstructionType;
    switch (dt) {
        case WasmDType::Bool: return T::boolean;
        case WasmDType::UInt8: return T::uint8;
        case WasmDType::Int8: return T::int8;
        case WasmDType::UInt16: return T::uint16;
        case WasmDType::Int16: return T::int16;
        case WasmDType::UInt32: return T::uint32;
        case WasmDType::Int32: return T::int32;
        case WasmDType::UInt64: return T::uint64;
        case WasmDType::Int64: return T::int64;
        case WasmDType::Float32: return T::float32;
        case WasmDType::Float64: return T::float64;
        default: throw std::invalid_argument("Unsupported reconstruction dtype");
    }
}

struct PreparedFootprint {
    std::vector<std::uint8_t> data;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> offset;
};

PreparedFootprint make_cross_footprint(std::size_t ndim) {
    PreparedFootprint fp;
    fp.shape.assign(ndim, 3);
    fp.offset.assign(ndim, 1);
    std::size_t total = 1;
    for (std::size_t d = 0; d < ndim; ++d) total *= 3;
    fp.data.assign(total, 0);
    const auto strides = slimcv::wasm::c_element_strides(fp.shape);
    for (std::size_t i = 0; i < total; ++i) {
        std::size_t rem = i;
        std::size_t l1 = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t c = rem / strides[d];
            rem %= strides[d];
            l1 += (c == 1) ? 0 : 1;
        }
        if (l1 <= 1) fp.data[i] = 1;
    }
    return fp;
}

PreparedFootprint prepare_recon_footprint(
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_fp, std::size_t ndim, bool allow_even_center) {
    PreparedFootprint fp;
    if (!has_fp) {
        fp.shape.assign(ndim, 3);
        fp.offset.assign(ndim, 1);
        std::size_t total = 1;
        for (std::size_t d = 0; d < ndim; ++d) total *= 3;
        fp.data.assign(total, 1);
        return fp;
    }
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    if (fpv.shape.size() != ndim) {
        throw std::invalid_argument("footprint rank must match image rank");
    }
    fp.shape = fpv.shape;
    fp.offset.resize(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        if (fp.shape[d] == 0 || (!allow_even_center && (fp.shape[d] % 2 == 0))) {
            throw std::invalid_argument("footprint dimensions must be positive odd integers");
        }
        fp.offset[d] = fp.shape[d] / 2;
    }
    fp.data = to_canonical_bool(fpv);
    return fp;
}

WasmArray run_reconstruction_dense(
    const void* seed_ptr, WasmDType seed_dt, std::size_t seed_bytes,
    const void* mask_ptr, WasmDType mask_dt, std::size_t mask_bytes,
    const std::vector<std::size_t>& shape,
    PreparedFootprint fp,
    slimcv::ReconstructionMethod method) {
    const std::size_t ndim = shape.size();
    const auto fp_strides_elem = slimcv::wasm::c_element_strides(fp.shape);
    std::size_t center_idx = 0;
    for (std::size_t d = 0; d < ndim; ++d) {
        center_idx += fp.offset[d] * fp_strides_elem[d];
    }
    if (!fp.data.empty()) {
        fp.data[center_idx] = 0;
    }

    const auto seed_strides = slimcv::wasm::c_ptrdiff_byte_strides(shape, dtype_size(seed_dt));
    const auto mask_strides = slimcv::wasm::c_ptrdiff_byte_strides(shape, dtype_size(mask_dt));
    const auto fp_strides = slimcv::wasm::c_ptrdiff_byte_strides(fp.shape, 1);

    slimcv::ReconstructionView seed_view{
        seed_ptr, seed_ptr, seed_bytes,
        {shape.data(), shape.size()}, {seed_strides.data(), seed_strides.size()},
        to_recon_type(seed_dt), false
    };
    slimcv::ReconstructionView mask_view{
        mask_ptr, mask_ptr, mask_bytes,
        {shape.data(), shape.size()}, {mask_strides.data(), mask_strides.size()},
        to_recon_type(mask_dt), false
    };
    slimcv::ReconstructionView fp_view{
        fp.data.data(), fp.data.data(), fp.data.size(),
        {fp.shape.data(), fp.shape.size()}, {fp_strides.data(), fp_strides.size()},
        slimcv::ReconstructionType::boolean, false
    };
    slimcv::ReconstructionFootprint rf{fp_view, {fp.offset.data(), fp.offset.size()}};

    if (!slimcv::reconstruction_ordered(seed_view, mask_view, method)) {
        throw std::invalid_argument(
            method == slimcv::ReconstructionMethod::dilation
                ? "Seed must be <= mask for dilation reconstruction"
                : "Seed must be >= mask for erosion reconstruction");
    }

    const auto req = slimcv::reconstruction_requirements(seed_view, mask_view, rf);
    slimcv::ReconstructionZero zero{};
    if (slimcv::reconstruction_negative_zero(seed_view, mask_view)) {
        zero.supplied = true;
        zero.negative = true;
    }

    std::vector<unsigned char> padded_out(req.output_bytes);
    std::vector<unsigned char> mask_buf(req.mask_bytes);
    std::vector<std::size_t> to_pad(req.samples), from_pad(req.padded_samples);
    std::vector<std::size_t> queue(req.samples), pos(req.samples), heads(req.bucket_heads);
    std::vector<std::ptrdiff_t> neighbors(req.neighbor_capacity);

    slimcv::ReconstructionBuffers bufs{
        {padded_out.data(), padded_out.size()},
        {mask_buf.data(), mask_buf.size()},
        {to_pad.data(), to_pad.size()},
        {from_pad.data(), from_pad.size()},
        {queue.data(), queue.size()},
        {pos.data(), pos.size()},
        {heads.data(), heads.size()},
        {neighbors.data(), neighbors.size()},
    };
    slimcv::reconstruction_into(seed_view, mask_view, rf, method, bufs, zero);

    const WasmDType out_dt = (req.output_type == slimcv::ReconstructionType::float32)
        ? WasmDType::Float32
        : WasmDType::Float64;
    WasmArray out(out_dt, shape);
    std::vector<std::size_t> padded_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        padded_shape[d] = shape[d] + fp.shape[d] - 1;
    }
    const auto p_strides = slimcv::wasm::c_element_strides(padded_shape);
    const auto o_strides = slimcv::wasm::c_element_strides(shape);
    const std::size_t elem_sz = dtype_size(out_dt);
    const std::size_t width = shape.back();
    const std::size_t rows = req.samples / width;
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t rem = r * width;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / o_strides[d];
            rem %= o_strides[d];
            p_idx += (coord + fp.offset[d]) * p_strides[d];
        }
        std::memcpy(out.bytes.data() + r * width * elem_sz,
                    padded_out.data() + p_idx * elem_sz,
                    width * elem_sz);
    }
    return out;
}

std::vector<slimcv::MorphologyFootprint> build_morph_footprints(
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_fp, std::size_t rank) {
    if (!has_fp) {
        slimcv::MorphologyFootprint cross;
        cross.offsets.assign((2 * rank + 1) * rank, 0);
        for (std::size_t d = 0; d < rank; ++d) {
            cross.offsets[d * rank + d] = -1;
            cross.offsets[(2 * rank - d) * rank + d] = 1;
        }
        cross.scipy_separable = (rank == 1);
        return {std::move(cross)};
    }
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    if (fpv.shape.size() != rank) {
        throw std::invalid_argument("footprint and image ranks must match");
    }
    auto fp_bool = to_canonical_bool(fpv);
    slimcv::MorphologyFootprint plan;
    plan.iterations = 1;
    plan.scipy_separable = std::all_of(fpv.shape.begin(), fpv.shape.end(), [](std::size_t n) { return n % 2 != 0; });
    std::vector<std::size_t> center(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        if (fpv.shape[d] == 0) throw std::invalid_argument("footprint dimensions must be positive");
        center[d] = (fpv.shape[d] - 1) / 2;
    }
    std::vector<std::size_t> pos(rank, 0);
    for (std::size_t i = 0; i < fpv.n; ++i) {
        if (fp_bool[i]) {
            for (std::size_t d = 0; d < rank; ++d) {
                plan.offsets.push_back(static_cast<std::ptrdiff_t>(pos[d]) -
                                       static_cast<std::ptrdiff_t>(center[d]));
            }
        } else {
            plan.scipy_separable = false;
        }
        for (std::size_t d = rank; d-- > 0;) {
            if (++pos[d] < fpv.shape[d]) break;
            pos[d] = 0;
        }
    }
    if (plan.offsets.empty()) {
        throw std::invalid_argument("All-zero footprint is not supported");
    }
    return {std::move(plan)};
}

std::ptrdiff_t map_morph_coord(std::ptrdiff_t x, std::ptrdiff_t delta, std::size_t len, slimcv::MorphologyMode mode) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    const std::ptrdiff_t p = x + delta;
    if (p >= 0 && p < n) return p;
    if (mode == slimcv::MorphologyMode::constant ||
        mode == slimcv::MorphologyMode::maximum ||
        mode == slimcv::MorphologyMode::minimum ||
        mode == slimcv::MorphologyMode::ignore) return -1;
    if (mode == slimcv::MorphologyMode::nearest) return p < 0 ? 0 : n - 1;
    if (mode == slimcv::MorphologyMode::mirror && n == 1) return 0;
    const std::ptrdiff_t period = (mode == slimcv::MorphologyMode::wrap) ? n
                                : (mode == slimcv::MorphologyMode::mirror) ? 2 * (n - 1)
                                : 2 * n;
    std::ptrdiff_t y = (x + delta % period) % period;
    if (y < 0) y += period;
    if (mode == slimcv::MorphologyMode::reflect && y >= n) y = 2 * n - 1 - y;
    if (mode == slimcv::MorphologyMode::mirror && y >= n) y = period - y;
    return y;
}

void nan_morph_stencil(const double* src, double* dst, std::size_t count,
                       const std::vector<std::size_t>& shape,
                       const slimcv::MorphologyFootprint& fp,
                       bool erode, slimcv::MorphologyMode mode, double fill) {
    const std::size_t rank = shape.size();
    if (mode == slimcv::MorphologyMode::maximum || (mode == slimcv::MorphologyMode::ignore && erode)) {
        fill = std::numeric_limits<double>::infinity();
    } else if (mode == slimcv::MorphologyMode::minimum || (mode == slimcv::MorphologyMode::ignore && !erode)) {
        fill = -std::numeric_limits<double>::infinity();
    }
    const auto strides = slimcv::wasm::c_element_strides(shape);
    const std::size_t points = fp.offsets.size() / rank;
    std::vector<std::size_t> pos(rank);
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t rem = i;
        for (std::size_t d = 0; d < rank; ++d) {
            pos[d] = rem / strides[d];
            rem %= strides[d];
        }
        double best = 0.0;
        for (std::size_t j = 0; j < points; ++j) {
            std::size_t nbr = 0;
            bool in_bounds = true;
            for (std::size_t d = 0; d < rank; ++d) {
                const auto x = map_morph_coord(static_cast<std::ptrdiff_t>(pos[d]),
                                               fp.offsets[j * rank + d], shape[d], mode);
                if (x < 0) {
                    in_bounds = false;
                    break;
                }
                nbr = nbr * shape[d] + static_cast<std::size_t>(x);
            }
            const double v = in_bounds ? src[nbr] : fill;
            if (j == 0 || (erode ? v < best : v > best)) {
                best = v;
            }
        }
        dst[i] = best;
    }
}

WasmArray run_morph_op(const WasmInputView& iv, const std::vector<slimcv::MorphologyFootprint>& plans,
                       slimcv::MorphologyOp op, slimcv::MorphologyMode mode, double cval) {
    WasmArray out(iv.dtype, iv.shape);
    if (iv.n == 0) return out;
    const auto pt = to_pixel_type(iv.dtype);
    const auto info = slimcv::morphology_into(iv.ptr, out.bytes.data(), pt, pt, iv.shape, plans, op, mode, cval);
    if (info.unsupported_nan) {
        auto f64_in = view_as_const<double>(iv);
        std::vector<double> f64_out(iv.n);
        nan_morph_stencil(f64_in.data(), f64_out.data(), iv.n, iv.shape, plans[0],
                          op == slimcv::MorphologyOp::erosion, mode, cval);
        if (iv.dtype == WasmDType::Float32) {
            float* dst = out.mut_ptr<float>();
            for (std::size_t i = 0; i < iv.n; ++i) dst[i] = static_cast<float>(f64_out[i]);
        } else {
            std::memcpy(out.bytes.data(), f64_out.data(), iv.n * sizeof(double));
        }
    }
    return out;
}

template <typename T>
void subtract_typed(const T* hi, const T* lo, T* dst, std::size_t n) {
    if constexpr (std::is_same_v<T, bool>) {
        for (std::size_t i = 0; i < n; ++i) dst[i] = (hi[i] != lo[i]);
    } else {
        for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<T>(hi[i] - lo[i]);
    }
}

} // namespace

WasmArray exposed_windowed_resample(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double dst_h_d, double dst_w_d,
    const std::string& method,
    double reducing_gap,
    bool premultiply_alpha,
    double crop_x0, double crop_y0, double crop_x1, double crop_y1) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("windowed_resample requires a 2D or 3D (H, W, C) image");
    }
    const std::size_t src_h = iv.shape[0];
    const std::size_t src_w = iv.shape[1];
    const std::size_t channels = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (channels < 1 || channels > 4 || src_h == 0 || src_w == 0) {
        throw std::invalid_argument("windowed_resample requires nonempty image with 1 to 4 channels");
    }
    if (!std::isfinite(dst_h_d) || !std::isfinite(dst_w_d) || dst_h_d < 1.0 || dst_w_d < 1.0) {
        throw std::invalid_argument("windowed_resample destination dimensions must be positive");
    }
    const std::size_t dst_h = static_cast<std::size_t>(dst_h_d);
    const std::size_t dst_w = static_cast<std::size_t>(dst_w_d);

    slimcv::WindowedResampleOptions opts;
    opts.kernel = parse_resample_kernel(method);
    opts.reducing_gap = reducing_gap;
    opts.premultiply_alpha = premultiply_alpha;
    opts.crop_x0 = crop_x0;
    opts.crop_y0 = crop_y0;
    opts.crop_x1 = crop_x1;
    opts.crop_y1 = crop_y1;

    std::vector<std::size_t> out_shape = (iv.shape.size() == 3)
        ? std::vector<std::size_t>{dst_h, dst_w, channels}
        : std::vector<std::size_t>{dst_h, dst_w};

    if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::Float32 || iv.dtype == WasmDType::Float64) {
        WasmArray out(iv.dtype, std::move(out_shape));
        slimcv::windowed_resample_into(iv.ptr, out.bytes.data(), to_pixel_type(iv.dtype),
                                       src_h, src_w, dst_h, dst_w, channels, opts);
        return out;
    }
    auto f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    WasmArray out(WasmDType::Float64, std::move(out_shape));
    slimcv::windowed_resample_into(f64.data(), out.bytes.data(), slimcv::PixelType::float64,
                                   src_h, src_w, dst_h, dst_w, channels, opts);
    return out;
}

WasmArray exposed_spline_filter(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int order, const std::string& mode) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto border = parse_gaussian_border(mode);
    WasmArray out(WasmDType::Float64, iv.shape);
    if (iv.n > 0) {
        if (iv.dtype == WasmDType::Float64) {
            slimcv::spline_filter_into(iv.as_typed<double>(), out.mut_ptr<double>(),
                                       iv.shape, order, border);
        } else {
            auto f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
            slimcv::spline_filter_into(f64.data(), out.mut_ptr<double>(),
                                       iv.shape, order, border);
        }
    }
    return out;
}

WasmArray exposed_uniform_filter(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::vector<double>& size_js, const std::string& mode, double cval) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const std::size_t ndim = iv.shape.size();
    std::vector<std::size_t> windows(ndim, 3);
    if (size_js.size() == 1) {
        if (size_js[0] < 1.0) throw std::invalid_argument("uniform_filter size must be positive");
        std::fill(windows.begin(), windows.end(), static_cast<std::size_t>(size_js[0]));
    } else if (size_js.size() == ndim) {
        for (std::size_t d = 0; d < ndim; ++d) {
            if (size_js[d] < 1.0) throw std::invalid_argument("uniform_filter size entries must be positive");
            windows[d] = static_cast<std::size_t>(size_js[d]);
        }
    } else if (!(ndim == 0 && size_js.empty())) {
        throw std::invalid_argument("uniform_filter size length must match image dimensions");
    }

    const auto border = parse_gaussian_border(mode);
    std::vector<slimcv::GaussianBorder> modes(ndim, border);

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Float32, iv.shape);
        if (iv.n > 0) {
            slimcv::uniform_filter_into(iv.ptr, out.bytes.data(), slimcv::PixelType::float32,
                                        iv.shape, windows, modes, cval);
        }
        return out;
    }
    WasmArray out(WasmDType::Float64, iv.shape);
    if (iv.n > 0) {
        if (iv.dtype == WasmDType::Float64) {
            slimcv::uniform_filter_into(iv.ptr, out.bytes.data(), slimcv::PixelType::float64,
                                        iv.shape, windows, modes, cval);
        } else {
            auto f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
            slimcv::uniform_filter_into(f64.data(), out.bytes.data(), slimcv::PixelType::float64,
                                        iv.shape, windows, modes, cval);
        }
    }
    return out;
}

WasmArray exposed_apply_lut_3d(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t lut_ptr, int lut_dt, const std::vector<double>& lut_sh) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto lv = WasmInputView::from_wasm_heap(lut_ptr, lut_dt, lut_sh);
    if (iv.shape.empty() || iv.shape.back() != 3) {
        throw std::invalid_argument("apply_lut_3d requires trailing RGB axis of size 3");
    }
    if (lv.shape.size() != 4) {
        throw std::invalid_argument("apply_lut_3d requires 4D LUT table (B, G, R, out_channels)");
    }
    const std::size_t size_b = lv.shape[0];
    const std::size_t size_g = lv.shape[1];
    const std::size_t size_r = lv.shape[2];
    const std::size_t out_ch = lv.shape[3];

    std::vector<float> lut_f32_storage;
    const float* lut_f32 = nullptr;
    if (lv.dtype == WasmDType::Float32) {
        lut_f32 = lv.as_typed<float>();
    } else {
        lut_f32_storage = copy_cast_real<float>(lv.ptr, lv.n, lv.dtype);
        lut_f32 = lut_f32_storage.data();
    }

    auto out_shape = iv.shape;
    out_shape.back() = out_ch;
    const std::size_t pixels = iv.n / 3;
    if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::Float32 || iv.dtype == WasmDType::Float64) {
        WasmArray out(iv.dtype, std::move(out_shape));
        if (pixels > 0) {
            slimcv::apply_lut_3d_into(iv.ptr, out.bytes.data(), to_pixel_type(iv.dtype),
                                      pixels, out_ch, size_r, size_g, size_b, lut_f32);
        }
        return out;
    }
    auto f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    WasmArray out(WasmDType::Float64, std::move(out_shape));
    if (pixels > 0) {
        slimcv::apply_lut_3d_into(f64.data(), out.bytes.data(), slimcv::PixelType::float64,
                                  pixels, out_ch, size_r, size_g, size_b, lut_f32);
    }
    return out;
}

WasmArray exposed_alpha_composite(
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh) {
    auto dv = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_sh);
    auto sv = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    if (dv.shape != sv.shape || dv.shape.empty() || dv.shape.back() != 4) {
        throw std::invalid_argument("alpha_composite requires matching RGBA arrays");
    }
    const std::size_t pixels = dv.n / 4;
    if (dv.dtype == sv.dtype &&
        (dv.dtype == WasmDType::UInt8 || dv.dtype == WasmDType::Float32 || dv.dtype == WasmDType::Float64)) {
        WasmArray out(dv.dtype, dv.shape);
        if (pixels > 0) {
            slimcv::alpha_composite_into(dv.ptr, sv.ptr, out.bytes.data(), to_pixel_type(dv.dtype), pixels);
        }
        return out;
    }
    auto df64 = copy_cast_real<double>(dv.ptr, dv.n, dv.dtype);
    auto sf64 = copy_cast_real<double>(sv.ptr, sv.n, sv.dtype);
    WasmArray out(WasmDType::Float64, dv.shape);
    if (pixels > 0) {
        slimcv::alpha_composite_into(df64.data(), sf64.data(), out.bytes.data(),
                                     slimcv::PixelType::float64, pixels);
    }
    return out;
}

WasmArray exposed_orient_2d(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh, int op_code) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("orient_2d requires a 2D or 3D (H, W, C) image");
    }
    if (op_code < 1 || op_code > 8) {
        throw std::invalid_argument("orient_2d tag must be in 1..8");
    }
    const auto op = static_cast<slimcv::DihedralOp>(op_code);
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t channels = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    const std::size_t pixel_bytes = channels * dtype_size(iv.dtype);
    auto out_shape = iv.shape;
    if (op_code >= 5) {
        std::swap(out_shape[0], out_shape[1]);
    }
    WasmArray out(iv.dtype, std::move(out_shape));
    if (h > 0 && w > 0 && pixel_bytes > 0) {
        slimcv::orient_2d_into(iv.ptr, out.bytes.data(), h, w, pixel_bytes, op);
    }
    return out;
}

WasmArray exposed_band_stats(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool has_channel_axis, int channel_axis) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const std::size_t ndim = iv.shape.size();
    std::size_t channels = 1;
    std::vector<std::size_t> spatial_shape = iv.shape;
    std::vector<std::uint8_t> permuted_bytes;
    const void* img_data = iv.ptr;

    if (has_channel_axis) {
        if (ndim == 0) throw std::invalid_argument("channel_axis requires non-scalar image");
        int ax = channel_axis < 0 ? static_cast<int>(ndim) + channel_axis : channel_axis;
        if (ax < 0 || ax >= static_cast<int>(ndim)) {
            throw std::invalid_argument("channel_axis out of bounds");
        }
        const std::size_t c_axis = static_cast<std::size_t>(ax);
        channels = iv.shape[c_axis];
        if (channels == 0) throw std::invalid_argument("band_stats requires positive channel count");
        spatial_shape.erase(spatial_shape.begin() + static_cast<std::ptrdiff_t>(c_axis));
        if (c_axis != ndim - 1 && iv.n > 0) {
            const std::size_t elem_sz = dtype_size(iv.dtype);
            std::size_t outer = 1, inner = 1;
            for (std::size_t d = 0; d < c_axis; ++d) outer *= iv.shape[d];
            for (std::size_t d = c_axis + 1; d < ndim; ++d) inner *= iv.shape[d];
            permuted_bytes.resize(iv.n * elem_sz);
            const auto* src_b = static_cast<const std::uint8_t*>(iv.ptr);
            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t i = 0; i < inner; ++i) {
                    for (std::size_t c = 0; c < channels; ++c) {
                        const std::size_t src_idx = (o * channels + c) * inner + i;
                        const std::size_t dst_idx = (o * inner + i) * channels + c;
                        std::memcpy(permuted_bytes.data() + dst_idx * elem_sz,
                                    src_b + src_idx * elem_sz, elem_sz);
                    }
                }
            }
            img_data = permuted_bytes.data();
        }
    }
    const std::size_t pixels = iv.n / channels;

    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* mask_data = nullptr;
    if (mask_ptr != 0) {
        auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mv.shape != spatial_shape) {
            throw std::invalid_argument("band_stats mask shape must match image spatial dimensions");
        }
        mask_u8 = to_canonical_bool(mv);
        mask_data = mask_u8.data();
    }

    std::vector<slimcv::BandStats> stats(channels);
    if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::UInt16 ||
        iv.dtype == WasmDType::Int32 || iv.dtype == WasmDType::Float32 ||
        iv.dtype == WasmDType::Float64) {
        slimcv::band_stats(img_data, mask_data, to_pixel_type(iv.dtype), pixels, channels, stats.data());
    } else {
        auto f64 = copy_cast_real<double>(img_data, iv.n, iv.dtype);
        slimcv::band_stats(f64.data(), mask_data, slimcv::PixelType::float64, pixels, channels, stats.data());
    }

    WasmArray out = WasmArray::create<double>({channels, 9});
    double* dst = out.mut_ptr<double>();
    for (std::size_t c = 0; c < channels; ++c) {
        const auto& s = stats[c];
        dst[c * 9 + 0] = static_cast<double>(s.count);
        dst[c * 9 + 1] = s.min_val;
        dst[c * 9 + 2] = s.max_val;
        dst[c * 9 + 3] = s.sum;
        dst[c * 9 + 4] = s.sum2;
        dst[c * 9 + 5] = s.mean();
        dst[c * 9 + 6] = s.var();
        dst[c * 9 + 7] = s.stddev();
        dst[c * 9 + 8] = s.rms();
    }
    return out;
}

WasmArray exposed_morphological_gradient(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_fp, const std::string& mode_str, double cval) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("morphological_gradient requires a non-scalar image");
    }
    const auto mode = parse_morphology_mode(mode_str);
    auto plans = build_morph_footprints(fp_ptr, fp_dt, fp_sh, has_fp, iv.shape.size());
    WasmArray dilated = run_morph_op(iv, plans, slimcv::MorphologyOp::dilation, mode, cval);
    WasmArray eroded = run_morph_op(iv, plans, slimcv::MorphologyOp::erosion, mode, cval);
    WasmArray out(iv.dtype, iv.shape);
    if (iv.n == 0) return out;

    const void* dp = dilated.bytes.data();
    const void* ep = eroded.bytes.data();
    void* rp = out.bytes.data();
    switch (iv.dtype) {
        case WasmDType::Bool:
            subtract_typed(static_cast<const bool*>(dp), static_cast<const bool*>(ep), static_cast<bool*>(rp), iv.n);
            break;
        case WasmDType::UInt8:
            subtract_typed(static_cast<const std::uint8_t*>(dp), static_cast<const std::uint8_t*>(ep), static_cast<std::uint8_t*>(rp), iv.n);
            break;
        case WasmDType::Int8:
            subtract_typed(static_cast<const std::int8_t*>(dp), static_cast<const std::int8_t*>(ep), static_cast<std::int8_t*>(rp), iv.n);
            break;
        case WasmDType::UInt16:
            subtract_typed(static_cast<const std::uint16_t*>(dp), static_cast<const std::uint16_t*>(ep), static_cast<std::uint16_t*>(rp), iv.n);
            break;
        case WasmDType::Int16:
            subtract_typed(static_cast<const std::int16_t*>(dp), static_cast<const std::int16_t*>(ep), static_cast<std::int16_t*>(rp), iv.n);
            break;
        case WasmDType::UInt32:
            subtract_typed(static_cast<const std::uint32_t*>(dp), static_cast<const std::uint32_t*>(ep), static_cast<std::uint32_t*>(rp), iv.n);
            break;
        case WasmDType::Int32:
            subtract_typed(static_cast<const std::int32_t*>(dp), static_cast<const std::int32_t*>(ep), static_cast<std::int32_t*>(rp), iv.n);
            break;
        case WasmDType::UInt64:
            subtract_typed(static_cast<const std::uint64_t*>(dp), static_cast<const std::uint64_t*>(ep), static_cast<std::uint64_t*>(rp), iv.n);
            break;
        case WasmDType::Int64:
            subtract_typed(static_cast<const std::int64_t*>(dp), static_cast<const std::int64_t*>(ep), static_cast<std::int64_t*>(rp), iv.n);
            break;
        case WasmDType::Float32:
            subtract_typed(static_cast<const float*>(dp), static_cast<const float*>(ep), static_cast<float*>(rp), iv.n);
            break;
        case WasmDType::Float64:
            subtract_typed(static_cast<const double*>(dp), static_cast<const double*>(ep), static_cast<double*>(rp), iv.n);
            break;
        default:
            throw std::invalid_argument("Unsupported dtype for morphological_gradient");
    }
    return out;
}

WasmArray exposed_binary_fill_holes(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t struct_ptr, int struct_dt, const std::vector<double>& struct_sh,
    bool has_struct) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto in_bool = to_canonical_bool(iv);
    WasmArray out(WasmDType::Bool, iv.shape);
    if (iv.shape.empty()) {
        if (iv.n > 0) out.bytes[0] = in_bool[0];
        return out;
    }
    if (iv.n == 0) return out;

    const std::size_t ndim = iv.shape.size();
    PreparedFootprint fp = has_struct
        ? prepare_recon_footprint(struct_ptr, struct_dt, struct_sh, true, ndim, true)
        : make_cross_footprint(ndim);

    std::vector<std::size_t> pad_before(ndim);
    std::vector<std::size_t> pad_shape(ndim);
    std::size_t pad_total = 1;
    for (std::size_t d = 0; d < ndim; ++d) {
        const std::size_t pb = std::max<std::size_t>(1, fp.offset[d]);
        const std::size_t pa = std::max<std::size_t>(1, fp.shape[d] - 1 - fp.offset[d]);
        pad_before[d] = pb;
        pad_shape[d] = iv.shape[d] + pb + pa;
        pad_total *= pad_shape[d];
    }

    std::vector<std::uint8_t> seed_pad(pad_total, 0);
    std::vector<std::uint8_t> mask_pad(pad_total, 0);
    const auto in_strides = slimcv::wasm::c_element_strides(iv.shape);
    const auto pad_strides = slimcv::wasm::c_element_strides(pad_shape);
    const std::size_t width = iv.shape.back();
    const std::size_t rows = iv.n / width;
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t rem = r * width;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / in_strides[d];
            rem %= in_strides[d];
            p_idx += (coord + pad_before[d]) * pad_strides[d];
        }
        std::memset(seed_pad.data() + p_idx, 1, width);
        std::memcpy(mask_pad.data() + p_idx, in_bool.data() + r * width, width);
    }

    WasmArray recon = run_reconstruction_dense(
        seed_pad.data(), WasmDType::Bool, seed_pad.size(),
        mask_pad.data(), WasmDType::Bool, mask_pad.size(),
        pad_shape, std::move(fp), slimcv::ReconstructionMethod::erosion);

    const double* recon_ptr = recon.ptr<double>();
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t rem = r * width;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / in_strides[d];
            rem %= in_strides[d];
            p_idx += (coord + pad_before[d]) * pad_strides[d];
        }
        for (std::size_t c = 0; c < width; ++c) {
            dst[r * width + c] = (recon_ptr[p_idx + c] != 0.0) ? 1 : 0;
        }
    }
    return out;
}

WasmArray exposed_impose_minima(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mrk_ptr, int mrk_dt, const std::vector<double>& mrk_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_fp) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto mv = WasmInputView::from_wasm_heap(mrk_ptr, mrk_dt, mrk_sh);
    if (iv.shape != mv.shape || iv.n == 0) {
        throw std::invalid_argument("impose_minima requires nonempty matching image and markers");
    }
    auto img_f64 = view_as_const<double>(iv);
    auto mrk_bool = to_canonical_bool(mv);
    auto fp = prepare_recon_footprint(fp_ptr, fp_dt, fp_sh, has_fp, iv.shape.size(), false);

    double lo = img_f64[0], hi = img_f64[0];
    for (std::size_t i = 0; i < iv.n; ++i) {
        if (!std::isfinite(img_f64[i])) {
            throw std::invalid_argument("impose_minima requires finite image values");
        }
        lo = std::min(lo, img_f64[i]);
        hi = std::max(hi, img_f64[i]);
    }
    const double delta = (hi > lo) ? (hi - lo) : (std::abs(lo) > 0.0 ? std::abs(lo) : 1.0);
    const double marker_val = lo - delta;
    const double non_marker_val = hi + delta;

    std::vector<double> seed(iv.n), mask(iv.n);
    for (std::size_t i = 0; i < iv.n; ++i) {
        if (mrk_bool[i]) {
            seed[i] = marker_val;
            mask[i] = marker_val;
        } else {
            seed[i] = non_marker_val;
            mask[i] = img_f64[i];
        }
    }
    return run_reconstruction_dense(
        seed.data(), WasmDType::Float64, iv.n * sizeof(double),
        mask.data(), WasmDType::Float64, iv.n * sizeof(double),
        iv.shape, std::move(fp), slimcv::ReconstructionMethod::erosion);
}

static WasmArray morph_by_reconstruction(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh, bool has_fp,
    const std::string& mode_str, double cval,
    std::uintptr_t rfp_ptr, int rfp_dt, const std::vector<double>& rfp_sh, bool has_rfp,
    bool closing) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("reconstruction morphology requires a non-scalar image");
    }
    if (iv.n == 0) {
        return WasmArray(iv.dtype == WasmDType::Float32 ? WasmDType::Float32 : WasmDType::Float64, iv.shape);
    }
    const auto mode = parse_morphology_mode(mode_str);
    auto plans = build_morph_footprints(fp_ptr, fp_dt, fp_sh, has_fp, iv.shape.size());
    WasmArray marker = run_morph_op(iv, plans,
                                    closing ? slimcv::MorphologyOp::dilation : slimcv::MorphologyOp::erosion,
                                    mode, cval);
    auto fp = prepare_recon_footprint(rfp_ptr, rfp_dt, rfp_sh, has_rfp, iv.shape.size(), false);
    return run_reconstruction_dense(
        marker.bytes.data(), marker.dtype, marker.bytes.size(),
        iv.ptr, iv.dtype, iv.n * dtype_size(iv.dtype),
        iv.shape, std::move(fp),
        closing ? slimcv::ReconstructionMethod::erosion : slimcv::ReconstructionMethod::dilation);
}

WasmArray exposed_opening_by_reconstruction(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh, bool has_fp,
    const std::string& mode_str, double cval,
    std::uintptr_t rfp_ptr, int rfp_dt, const std::vector<double>& rfp_sh, bool has_rfp) {
    return morph_by_reconstruction(img_ptr, img_dt, img_sh, fp_ptr, fp_dt, fp_sh, has_fp,
                                   mode_str, cval, rfp_ptr, rfp_dt, rfp_sh, has_rfp, false);
}

WasmArray exposed_closing_by_reconstruction(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh, bool has_fp,
    const std::string& mode_str, double cval,
    std::uintptr_t rfp_ptr, int rfp_dt, const std::vector<double>& rfp_sh, bool has_rfp) {
    return morph_by_reconstruction(img_ptr, img_dt, img_sh, fp_ptr, fp_dt, fp_sh, has_fp,
                                   mode_str, cval, rfp_ptr, rfp_dt, rfp_sh, has_rfp, true);
}

WasmArray exposed_h_dome(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double h,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh, bool has_fp) {
    if (!std::isfinite(h) || h < 0.0) {
        throw std::invalid_argument("h_dome requires a finite nonnegative height h");
    }
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const bool use_f32 = (iv.dtype == WasmDType::Float32);
    if (iv.n == 0) {
        return WasmArray(use_f32 ? WasmDType::Float32 : WasmDType::Float64, iv.shape);
    }
    if (h == 0.0) {
        WasmArray out(use_f32 ? WasmDType::Float32 : WasmDType::Float64, iv.shape);
        std::memset(out.bytes.data(), 0, out.bytes.size());
        return out;
    }
    auto fp = prepare_recon_footprint(fp_ptr, fp_dt, fp_sh, has_fp, iv.shape.size(), false);
    if (use_f32) {
        const float* in_ptr = iv.as_typed<float>();
        const float hf = static_cast<float>(h);
        std::vector<float> seed(iv.n);
        for (std::size_t i = 0; i < iv.n; ++i) seed[i] = in_ptr[i] - hf;
        WasmArray recon = run_reconstruction_dense(
            seed.data(), WasmDType::Float32, iv.n * sizeof(float),
            in_ptr, WasmDType::Float32, iv.n * sizeof(float),
            iv.shape, std::move(fp), slimcv::ReconstructionMethod::dilation);
        WasmArray out = WasmArray::create<float>(iv.shape);
        const float* rp = recon.ptr<float>();
        float* op = out.mut_ptr<float>();
        for (std::size_t i = 0; i < iv.n; ++i) op[i] = in_ptr[i] - rp[i];
        return out;
    }

    auto f64 = view_as_const<double>(iv);
    std::vector<double> seed(iv.n);
    for (std::size_t i = 0; i < iv.n; ++i) seed[i] = f64[i] - h;
    WasmArray recon = run_reconstruction_dense(
        seed.data(), WasmDType::Float64, iv.n * sizeof(double),
        f64.data(), WasmDType::Float64, iv.n * sizeof(double),
        iv.shape, std::move(fp), slimcv::ReconstructionMethod::dilation);
    WasmArray out = WasmArray::create<double>(iv.shape);
    const double* rp = recon.ptr<double>();
    double* op = out.mut_ptr<double>();
    for (std::size_t i = 0; i < iv.n; ++i) op[i] = f64[i] - rp[i];
    return out;
}

} // namespace slimcv::wasm::exposed

EMSCRIPTEN_BINDINGS(slimcv_exposed_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::exposed;

    function("exposed_windowed_resample", &exposed_windowed_resample);
    function("exposed_spline_filter", &exposed_spline_filter);
    function("exposed_uniform_filter", &exposed_uniform_filter);
    function("exposed_apply_lut_3d", &exposed_apply_lut_3d);
    function("exposed_alpha_composite", &exposed_alpha_composite);
    function("exposed_orient_2d", &exposed_orient_2d);
    function("exposed_band_stats", &exposed_band_stats);
    function("exposed_morphological_gradient", &exposed_morphological_gradient);
    function("exposed_binary_fill_holes", &exposed_binary_fill_holes);
    function("exposed_impose_minima", &exposed_impose_minima);
    function("exposed_opening_by_reconstruction", &exposed_opening_by_reconstruction);
    function("exposed_closing_by_reconstruction", &exposed_closing_by_reconstruction);
    function("exposed_h_dome", &exposed_h_dome);
}
