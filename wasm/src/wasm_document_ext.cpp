#include "wasm_ndarray.hpp"
#include "slimcv/document_dewarp.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::document_ext {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::GaussianBorder parse_border_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported boundary mode: " + mode);
}

slimcv::RemapOrder parse_remap_order(const std::string& order) {
    const std::string key = to_lower_ascii(order);
    if (key == "nearest" || key == "0") return slimcv::RemapOrder::nearest;
    if (key == "linear" || key == "bilinear" || key == "1") return slimcv::RemapOrder::linear;
    if (key == "quadratic" || key == "2") return slimcv::RemapOrder::quadratic;
    if (key == "cubic" || key == "bicubic" || key == "3") return slimcv::RemapOrder::cubic;
    if (key == "quartic" || key == "4") return slimcv::RemapOrder::quartic;
    if (key == "quintic" || key == "5") return slimcv::RemapOrder::quintic;
    if (key == "lanczos" || key == "lanczos3" || key == "6") return slimcv::RemapOrder::lanczos;
    throw std::invalid_argument("Unsupported remap order: " + order);
}

void validate_image_view(const WasmInputView& iv, std::size_t& h, std::size_t& w, std::size_t& ch) {
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must have shape (H, W) or (H, W, C)");
    }
    h = iv.shape[0];
    w = iv.shape[1];
    ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("image dimensions and channels must be positive");
    }
    if (iv.dtype == WasmDType::Complex64 || iv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("image must have a real numeric dtype");
    }
}

double transform_estimate_skew_angle(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double max_angle,
    double coarse_step,
    double fine_step) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);

    slimcv::DocumentSkewOptions opts;
    opts.max_angle = max_angle;
    opts.coarse_step = coarse_step;
    opts.fine_step = fine_step;
    return slimcv::estimate_skew_angle(iv.ptr, to_pixel_type(iv.dtype), h, w, ch, opts);
}

WasmArray transform_deskew_document(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    bool has_angle,
    double angle,
    double max_angle,
    const std::string& border_mode,
    double cval) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);

    slimcv::DocumentDeskewOptions opts;
    if (has_angle) {
        opts.angle = angle;
    }
    opts.max_angle = max_angle;
    opts.border = parse_border_mode(border_mode);
    opts.cval = cval;

    const slimcv::PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out(iv.dtype, iv.shape);
    const bool ok = slimcv::deskew_document_into(
        iv.ptr, out.bytes.data(), pt, h, w, ch, opts);
    if (!ok) {
        throw std::runtime_error("deskew_document failed");
    }
    return out;
}

WasmArray transform_detect_document_quad(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double min_area_ratio) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);

    const auto quad = slimcv::detect_document_quad(
        iv.ptr, to_pixel_type(iv.dtype), h, w, ch, min_area_ratio);
    WasmArray out = WasmArray::create<double>({std::size_t{4}, std::size_t{2}});
    double* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < 4; ++i) {
        dst[i * 2 + 0] = quad[i][0];
        dst[i * 2 + 1] = quad[i][1];
    }
    return out;
}

WasmArray transform_warp_document_quad(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t quad_ptr,
    int quad_dt,
    const std::vector<double>& quad_sh,
    int out_h_in,
    int out_w_in,
    const std::string& order_str,
    const std::string& border_mode,
    double cval) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t src_h = 0;
    std::size_t src_w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, src_h, src_w, ch);

    const auto qv = WasmInputView::from_wasm_heap(quad_ptr, quad_dt, quad_sh);
    if (qv.shape.size() != 2 || qv.shape[0] != 4 || qv.shape[1] != 2) {
        throw std::invalid_argument("quad must have shape (4, 2) in (x, y) coordinates [TL, TR, BR, BL]");
    }
    const auto qf64 = view_as_const<double>(qv);
    std::array<std::array<double, 2>, 4> quad{};
    for (std::size_t i = 0; i < 4; ++i) {
        quad[i][0] = qf64[i * 2 + 0];
        quad[i][1] = qf64[i * 2 + 1];
    }

    std::size_t dst_h = 0;
    std::size_t dst_w = 0;
    if (out_h_in <= 0 && out_w_in <= 0) {
        const auto auto_sz = slimcv::compute_quad_output_shape(quad);
        dst_h = auto_sz[0];
        dst_w = auto_sz[1];
    } else if (out_h_in > 0 && out_w_in > 0) {
        dst_h = static_cast<std::size_t>(out_h_in);
        dst_w = static_cast<std::size_t>(out_w_in);
    } else {
        throw std::invalid_argument("output_shape dimensions must both be positive or both <= 0 for auto");
    }

    slimcv::DocumentQuadWarpOptions opts;
    opts.out_height = dst_h;
    opts.out_width = dst_w;
    opts.order = parse_remap_order(order_str);
    opts.border = parse_border_mode(border_mode);
    opts.cval = cval;

    std::vector<std::size_t> out_shape = (iv.shape.size() == 3)
        ? std::vector<std::size_t>{dst_h, dst_w, ch}
        : std::vector<std::size_t>{dst_h, dst_w};
    const slimcv::PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out(iv.dtype, out_shape);
    const bool ok = slimcv::warp_document_quad_into(
        iv.ptr, out.bytes.data(), pt, src_h, src_w, ch, quad, dst_h, dst_w, opts);
    if (!ok) {
        throw std::runtime_error("warp_document_quad failed");
    }
    return out;
}

WasmArray transform_dewarp_page(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    bool has_baselines,
    std::uintptr_t pts_ptr,
    int pts_dt,
    const std::vector<double>& pts_sh,
    std::uintptr_t off_ptr,
    int off_dt,
    const std::vector<double>& off_sh,
    int num_cols,
    int num_rows,
    double cval) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);
    if (num_cols < 2 || num_rows < 2) {
        throw std::invalid_argument("num_cols and num_rows must be >= 2");
    }

    std::vector<slimcv::DocumentBaseline> baselines;
    if (has_baselines) {
        const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
        const auto ov = WasmInputView::from_wasm_heap(off_ptr, off_dt, off_sh);
        if (pv.shape.size() != 2 || pv.shape[1] != 2) {
            throw std::invalid_argument("baseline points must have shape (TotalPts, 2)");
        }
        if (ov.shape.size() != 1 || ov.shape[0] < 2) {
            throw std::invalid_argument("baseline offsets must be 1D with length >= 2");
        }
        const auto pts = view_as_const<double>(pv);
        const auto offs = copy_cast_real<double>(ov.ptr, ov.n, ov.dtype);
        const std::size_t total_pts = pv.shape[0];
        const std::size_t m = ov.shape[0] - 1;
        baselines.reserve(m);
        for (std::size_t i = 0; i < m; ++i) {
            const std::ptrdiff_t a = static_cast<std::ptrdiff_t>(std::llround(offs[i]));
            const std::ptrdiff_t b = static_cast<std::ptrdiff_t>(std::llround(offs[i + 1]));
            if (a < 0 || b < a || static_cast<std::size_t>(b) > total_pts) {
                throw std::invalid_argument("invalid baseline CSR offsets");
            }
            const std::size_t start = static_cast<std::size_t>(a);
            const std::size_t end = static_cast<std::size_t>(b);
            slimcv::DocumentBaseline bl(end - start);
            for (std::size_t k = start; k < end; ++k) {
                bl[k - start] = {pts[k * 2 + 0], pts[k * 2 + 1]};
            }
            baselines.push_back(std::move(bl));
        }
    }

    slimcv::DocumentDewarpOptions opts;
    opts.num_cols = static_cast<std::size_t>(num_cols);
    opts.num_rows = static_cast<std::size_t>(num_rows);
    opts.cval = cval;

    const slimcv::PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out(iv.dtype, iv.shape);
    const bool ok = slimcv::dewarp_page_into(
        iv.ptr, out.bytes.data(), pt, h, w, ch, baselines, opts);
    if (!ok) {
        throw std::runtime_error("dewarp_page failed");
    }
    return out;
}

} // namespace

} // namespace slimcv::wasm::document_ext

EMSCRIPTEN_BINDINGS(slimcv_document_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::document_ext;

    function("transform_estimate_skew_angle", &transform_estimate_skew_angle);
    function("transform_deskew_document", &transform_deskew_document);
    function("transform_detect_document_quad", &transform_detect_document_quad);
    function("transform_warp_document_quad", &transform_warp_document_quad);
    function("transform_dewarp_page", &transform_dewarp_page);
}
