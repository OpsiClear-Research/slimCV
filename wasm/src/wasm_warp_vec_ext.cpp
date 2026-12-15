#include "wasm_ndarray.hpp"
#include "slimcv/warp_vectorize.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::warp_vec_ext {

struct TraceContoursBezierWasmResult {
    WasmArray control_points; // (TotalSegs, 4, 2) Float64
    WasmArray offsets;        // (K + 1,) Int32 CSR contour offsets (in segments)
    WasmArray is_hole;        // (K,) Bool
};

struct OffsetPolygonWasmResult {
    WasmArray points;  // (TotalPts, 2) Float64
    WasmArray offsets; // (K + 1,) Int32 CSR ring offsets
};

namespace {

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

std::vector<std::uint8_t> to_binary_mask_u8(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) {
        return out;
    }
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            out[i] = p[i] ? std::uint8_t{1} : std::uint8_t{0};
        }
        return out;
    }
    const auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (vals[i] != 0.0) ? std::uint8_t{1} : std::uint8_t{0};
    }
    return out;
}

WasmArray transform_seam_carve(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    int target_height,
    int target_width,
    const std::string& energy_mode,
    bool has_protect,
    std::uintptr_t protect_ptr,
    int protect_dt,
    const std::vector<double>& protect_sh,
    bool has_remove,
    std::uintptr_t remove_ptr,
    int remove_dt,
    const std::vector<double>& remove_sh) {
    if (target_height <= 0 || target_width <= 0) {
        throw std::invalid_argument("target_height and target_width must be positive");
    }
    const auto mode = slimcv::parse_seam_energy_mode(energy_mode);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);

    std::vector<std::uint8_t> pm;
    const std::uint8_t* pm_ptr = nullptr;
    if (has_protect) {
        const auto pv = WasmInputView::from_wasm_heap(protect_ptr, protect_dt, protect_sh);
        if (pv.shape.size() != 2 || pv.shape[0] != h || pv.shape[1] != w) {
            throw std::invalid_argument("protect_mask must have shape (H, W)");
        }
        pm = to_binary_mask_u8(pv);
        pm_ptr = pm.data();
    }

    std::vector<std::uint8_t> rm;
    const std::uint8_t* rm_ptr = nullptr;
    if (has_remove) {
        const auto rv = WasmInputView::from_wasm_heap(remove_ptr, remove_dt, remove_sh);
        if (rv.shape.size() != 2 || rv.shape[0] != h || rv.shape[1] != w) {
            throw std::invalid_argument("remove_mask must have shape (H, W)");
        }
        rm = to_binary_mask_u8(rv);
        rm_ptr = rm.data();
    }

    const std::size_t th = static_cast<std::size_t>(target_height);
    const std::size_t tw = static_cast<std::size_t>(target_width);
    const std::vector<std::size_t> out_shape = (iv.shape.size() == 3)
        ? std::vector<std::size_t>{th, tw, ch}
        : std::vector<std::size_t>{th, tw};

    WasmArray out(iv.dtype, out_shape);
    const bool ok = slimcv::seam_carve_into(
        iv.ptr,
        out.bytes.data(),
        to_pixel_type(iv.dtype),
        h,
        w,
        ch,
        th,
        tw,
        mode,
        pm_ptr,
        rm_ptr);
    if (!ok) {
        throw std::runtime_error("seam_carve failed");
    }
    return out;
}

WasmArray transform_warp_mls(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t src_ptr,
    int src_dt,
    const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr,
    int dst_dt,
    const std::vector<double>& dst_sh,
    const std::string& mode_str,
    double alpha,
    int grid_step) {
    const auto mode = slimcv::parse_mls_mode(mode_str);
    if (!std::isfinite(alpha) || alpha <= 0.0) {
        throw std::invalid_argument("alpha must be finite and positive");
    }
    if (grid_step < 1) {
        throw std::invalid_argument("grid_step must be >= 1");
    }

    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t ch = 0;
    validate_image_view(iv, h, w, ch);

    const auto sv = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto dv = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_sh);
    if (sv.shape.size() != 2 || sv.shape[1] != 2 || sv.shape[0] == 0) {
        throw std::invalid_argument("src_pts must have shape (K, 2) with K >= 1");
    }
    if (dv.shape.size() != 2 || dv.shape[1] != 2 || dv.shape[0] != sv.shape[0]) {
        throw std::invalid_argument("dst_pts must have shape (K, 2) matching src_pts");
    }
    const auto s_f64 = view_as_const<double>(sv);
    const auto d_f64 = view_as_const<double>(dv);

    WasmArray out(iv.dtype, iv.shape);
    const bool ok = slimcv::warp_mls_into(
        iv.ptr,
        out.bytes.data(),
        to_pixel_type(iv.dtype),
        h,
        w,
        ch,
        s_f64.data(),
        d_f64.data(),
        sv.shape[0],
        mode,
        alpha,
        static_cast<std::size_t>(grid_step));
    if (!ok) {
        throw std::runtime_error("warp_mls failed");
    }
    return out;
}

TraceContoursBezierWasmResult transform_trace_contours_bezier(
    std::uintptr_t mask_ptr,
    int mask_dt,
    const std::vector<double>& mask_sh,
    int turdsize,
    double alphamax,
    double opttolerance) {
    if (turdsize < 0) {
        throw std::invalid_argument("turdsize must be non-negative");
    }
    const auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    if (mv.shape.size() != 2) {
        throw std::invalid_argument("mask must be a 2D array");
    }
    const auto bin = to_binary_mask_u8(mv);
    const auto contours = slimcv::trace_contours_bezier(
        bin.empty() ? nullptr : bin.data(),
        mv.shape[0],
        mv.shape[1],
        static_cast<std::size_t>(turdsize),
        alphamax,
        opttolerance);

    const std::size_t k = contours.size();
    std::size_t total_segs = 0;
    for (const auto& c : contours) {
        total_segs += c.num_segments;
    }

    TraceContoursBezierWasmResult out;
    out.control_points = WasmArray::create<double>({total_segs, std::size_t{4}, std::size_t{2}});
    out.offsets = WasmArray::create<std::int32_t>({k + 1});
    out.is_hole = WasmArray::create<bool>({k});
    static_assert(sizeof(bool) == 1);

    double* cp_dst = out.control_points.mut_ptr<double>();
    std::int32_t* off_dst = out.offsets.mut_ptr<std::int32_t>();
    auto* hole_dst = reinterpret_cast<std::uint8_t*>(out.is_hole.mut_ptr<bool>());

    std::size_t cursor = 0;
    for (std::size_t i = 0; i < k; ++i) {
        off_dst[i] = static_cast<std::int32_t>(cursor);
        hole_dst[i] = contours[i].is_hole ? std::uint8_t{1} : std::uint8_t{0};
        if (contours[i].num_segments > 0) {
            std::memcpy(
                cp_dst + cursor * 8,
                contours[i].control_points.data(),
                contours[i].control_points.size() * sizeof(double));
            cursor += contours[i].num_segments;
        }
    }
    off_dst[k] = static_cast<std::int32_t>(cursor);
    return out;
}

WasmArray spatial_constrained_delaunay(
    std::uintptr_t pts_ptr,
    int pts_dt,
    const std::vector<double>& pts_sh,
    bool has_edges,
    std::uintptr_t edges_ptr,
    int edges_dt,
    const std::vector<double>& edges_sh) {
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (pv.shape.size() != 2 || pv.shape[1] != 2) {
        throw std::invalid_argument("points must have shape (N, 2)");
    }
    const auto pts_f64 = view_as_const<double>(pv);

    std::vector<std::int64_t> edges_i64;
    const std::int64_t* e_ptr = nullptr;
    std::size_t num_edges = 0;
    if (has_edges) {
        const auto ev = WasmInputView::from_wasm_heap(edges_ptr, edges_dt, edges_sh);
        if (ev.shape.size() != 2 || ev.shape[1] != 2) {
            throw std::invalid_argument("edges must have shape (E, 2)");
        }
        num_edges = ev.shape[0];
        if (num_edges > 0) {
            edges_i64 = copy_cast_real<std::int64_t>(ev.ptr, ev.n, ev.dtype);
            e_ptr = edges_i64.data();
        }
    }

    const auto tris = slimcv::spatial::constrained_delaunay(
        pv.shape[0] > 0 ? pts_f64.data() : nullptr,
        pv.shape[0],
        e_ptr,
        num_edges);

    const std::size_t n_tris = tris.size() / 3;
    WasmArray out = WasmArray::create<std::int32_t>({n_tris, std::size_t{3}});
    std::int32_t* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < tris.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(tris[i]);
    }
    return out;
}

OffsetPolygonWasmResult spatial_offset_polygon(
    std::uintptr_t poly_ptr,
    int poly_dt,
    const std::vector<double>& poly_sh,
    double distance,
    const std::string& join_type_str,
    double miter_limit,
    int arc_segments) {
    const auto jt = slimcv::spatial::parse_offset_join_type(join_type_str);
    if (arc_segments < 1) {
        throw std::invalid_argument("arc_segments must be >= 1");
    }
    const auto pv = WasmInputView::from_wasm_heap(poly_ptr, poly_dt, poly_sh);
    if (pv.shape.size() != 2 || pv.shape[1] != 2) {
        throw std::invalid_argument("polygon must have shape (N, 2)");
    }
    const auto p_f64 = view_as_const<double>(pv);
    const auto rings = slimcv::spatial::offset_polygon(
        pv.shape[0] > 0 ? p_f64.data() : nullptr,
        pv.shape[0],
        distance,
        jt,
        miter_limit,
        static_cast<std::size_t>(arc_segments));

    const std::size_t k = rings.size();
    std::size_t total_pts = 0;
    for (const auto& ring : rings) {
        total_pts += ring.size() / 2;
    }

    OffsetPolygonWasmResult out;
    out.points = WasmArray::create<double>({total_pts, std::size_t{2}});
    out.offsets = WasmArray::create<std::int32_t>({k + 1});
    double* pts_dst = out.points.mut_ptr<double>();
    std::int32_t* off_dst = out.offsets.mut_ptr<std::int32_t>();

    std::size_t cursor = 0;
    for (std::size_t i = 0; i < k; ++i) {
        off_dst[i] = static_cast<std::int32_t>(cursor);
        if (!rings[i].empty()) {
            std::memcpy(pts_dst + cursor * 2, rings[i].data(), rings[i].size() * sizeof(double));
            cursor += rings[i].size() / 2;
        }
    }
    off_dst[k] = static_cast<std::int32_t>(cursor);
    return out;
}

} // namespace

} // namespace slimcv::wasm::warp_vec_ext

EMSCRIPTEN_BINDINGS(slimcv_warp_vec_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::warp_vec_ext;

    value_object<TraceContoursBezierWasmResult>("transform_TraceContoursBezierResult")
        .field("control_points", &TraceContoursBezierWasmResult::control_points)
        .field("offsets", &TraceContoursBezierWasmResult::offsets)
        .field("is_hole", &TraceContoursBezierWasmResult::is_hole);

    value_object<OffsetPolygonWasmResult>("spatial_OffsetPolygonResult")
        .field("points", &OffsetPolygonWasmResult::points)
        .field("offsets", &OffsetPolygonWasmResult::offsets);

    function("transform_seam_carve", &transform_seam_carve);
    function("transform_warp_mls", &transform_warp_mls);
    function("transform_trace_contours_bezier", &transform_trace_contours_bezier);
    function("spatial_constrained_delaunay", &spatial_constrained_delaunay);
    function("spatial_offset_polygon", &spatial_offset_polygon);
}
