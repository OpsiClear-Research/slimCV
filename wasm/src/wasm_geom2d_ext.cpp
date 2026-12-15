#include "wasm_ndarray.hpp"
#include "slimcv/geom2d_ops.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::geom2d_ext {

struct MinAreaRectWasmResult {
    double center_x = 0.0;
    double center_y = 0.0;
    double width = 0.0;
    double height = 0.0;
    double angle_rad = 0.0;
    WasmArray corners;
};

struct MinEnclosingCircleWasmResult {
    double center_x = 0.0;
    double center_y = 0.0;
    double radius = 0.0;
};

struct PolygonBooleanWasmResult {
    WasmArray points;   // (TotalPts, 2) Float64
    WasmArray offsets;  // (K + 1,) Int32 CSR ring offsets
};

namespace {

std::vector<std::uint8_t> to_binary_mask_u8(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) {
        return out;
    }
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            out[i] = p[i] ? 1 : 0;
        }
        return out;
    }
    const auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (vals[i] != 0.0) ? 1 : 0;
    }
    return out;
}

MinAreaRectWasmResult spatial_min_area_rect(
    std::uintptr_t pts_ptr,
    int pts_dt,
    const std::vector<double>& pts_sh) {
    const auto iv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (iv.shape.size() != 2 || iv.shape[1] != 2) {
        throw std::invalid_argument("points must have shape (N, 2)");
    }
    const auto f64 = view_as_const<double>(iv);
    const auto res = slimcv::spatial::min_area_rect(
        iv.shape[0] > 0 ? f64.data() : nullptr,
        iv.shape[0]);

    MinAreaRectWasmResult out;
    out.center_x = res.center_x;
    out.center_y = res.center_y;
    out.width = res.width;
    out.height = res.height;
    out.angle_rad = res.angle_rad;
    out.corners = WasmArray::create<double>({4, 2});
    std::memcpy(out.corners.mut_ptr<double>(), res.corners.data(), res.corners.size() * sizeof(double));
    return out;
}

MinEnclosingCircleWasmResult spatial_min_enclosing_circle(
    std::uintptr_t pts_ptr,
    int pts_dt,
    const std::vector<double>& pts_sh) {
    const auto iv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (iv.shape.size() != 2 || iv.shape[1] != 2) {
        throw std::invalid_argument("points must have shape (N, 2)");
    }
    const auto f64 = view_as_const<double>(iv);
    const auto res = slimcv::spatial::min_enclosing_circle(
        iv.shape[0] > 0 ? f64.data() : nullptr,
        iv.shape[0]);

    MinEnclosingCircleWasmResult out;
    out.center_x = res.center_x;
    out.center_y = res.center_y;
    out.radius = res.radius;
    return out;
}

WasmArray spatial_clip_polygon_convex(
    std::uintptr_t subj_ptr,
    int subj_dt,
    const std::vector<double>& subj_sh,
    std::uintptr_t clip_ptr,
    int clip_dt,
    const std::vector<double>& clip_sh) {
    const auto sv = WasmInputView::from_wasm_heap(subj_ptr, subj_dt, subj_sh);
    const auto cv = WasmInputView::from_wasm_heap(clip_ptr, clip_dt, clip_sh);
    if (sv.shape.size() != 2 || sv.shape[1] != 2) {
        throw std::invalid_argument("subject must have shape (N, 2)");
    }
    if (cv.shape.size() != 2 || cv.shape[1] != 2) {
        throw std::invalid_argument("clip_polygon must have shape (K, 2)");
    }
    const auto s_f64 = view_as_const<double>(sv);
    const auto c_f64 = view_as_const<double>(cv);
    const auto clipped = slimcv::spatial::clip_polygon_convex(
        sv.shape[0] > 0 ? s_f64.data() : nullptr,
        sv.shape[0],
        cv.shape[0] > 0 ? c_f64.data() : nullptr,
        cv.shape[0]);

    const std::size_t m = clipped.size() / 2;
    WasmArray out = WasmArray::create<double>({m, 2});
    if (m > 0) {
        std::memcpy(out.mut_ptr<double>(), clipped.data(), clipped.size() * sizeof(double));
    }
    return out;
}

PolygonBooleanWasmResult spatial_polygon_boolean(
    std::uintptr_t a_ptr,
    int a_dt,
    const std::vector<double>& a_sh,
    std::uintptr_t b_ptr,
    int b_dt,
    const std::vector<double>& b_sh,
    const std::string& op_str) {
    const auto op = slimcv::spatial::parse_polygon_boolean_op(op_str);
    const auto av = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    const auto bv = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_sh);
    if (av.shape.size() != 2 || av.shape[1] != 2) {
        throw std::invalid_argument("poly_a must have shape (N, 2)");
    }
    if (bv.shape.size() != 2 || bv.shape[1] != 2) {
        throw std::invalid_argument("poly_b must have shape (M, 2)");
    }
    const auto a_f64 = view_as_const<double>(av);
    const auto b_f64 = view_as_const<double>(bv);
    const auto rings = slimcv::spatial::polygon_boolean(
        av.shape[0] > 0 ? a_f64.data() : nullptr,
        av.shape[0],
        bv.shape[0] > 0 ? b_f64.data() : nullptr,
        bv.shape[0],
        op);

    const std::size_t k = rings.size();
    std::size_t total_pts = 0;
    for (const auto& ring : rings) {
        total_pts += ring.size() / 2;
    }

    PolygonBooleanWasmResult out;
    out.points = WasmArray::create<double>({total_pts, 2});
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

WasmArray morphology_prune_skeleton_spurs(
    std::uintptr_t skel_ptr,
    int skel_dt,
    const std::vector<double>& skel_sh,
    double min_length,
    bool preserve_cycles) {
    if (!std::isfinite(min_length) || min_length < 0.0) {
        throw std::invalid_argument("min_length must be finite and non-negative");
    }
    const auto iv = WasmInputView::from_wasm_heap(skel_ptr, skel_dt, skel_sh);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("prune_skeleton_spurs requires a 2D array");
    }
    const std::vector<std::uint8_t> bin = to_binary_mask_u8(iv);
    WasmArray out = WasmArray::create<bool>(iv.shape);
    static_assert(sizeof(bool) == 1);
    auto* dst = reinterpret_cast<std::uint8_t*>(out.mut_ptr<bool>());
    slimcv::prune_skeleton_spurs_into(
        bin.empty() ? nullptr : bin.data(),
        iv.shape[0],
        iv.shape[1],
        dst,
        min_length,
        preserve_cycles);
    return out;
}

} // namespace

} // namespace slimcv::wasm::geom2d_ext

EMSCRIPTEN_BINDINGS(slimcv_geom2d_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::geom2d_ext;

    value_object<MinAreaRectWasmResult>("spatial_MinAreaRectResult")
        .field("center_x", &MinAreaRectWasmResult::center_x)
        .field("center_y", &MinAreaRectWasmResult::center_y)
        .field("width", &MinAreaRectWasmResult::width)
        .field("height", &MinAreaRectWasmResult::height)
        .field("angle_rad", &MinAreaRectWasmResult::angle_rad)
        .field("corners", &MinAreaRectWasmResult::corners);

    value_object<MinEnclosingCircleWasmResult>("spatial_MinEnclosingCircleResult")
        .field("center_x", &MinEnclosingCircleWasmResult::center_x)
        .field("center_y", &MinEnclosingCircleWasmResult::center_y)
        .field("radius", &MinEnclosingCircleWasmResult::radius);

    value_object<PolygonBooleanWasmResult>("spatial_PolygonBooleanResult")
        .field("points", &PolygonBooleanWasmResult::points)
        .field("offsets", &PolygonBooleanWasmResult::offsets);

    function("spatial_min_area_rect", &spatial_min_area_rect);
    function("spatial_min_enclosing_circle", &spatial_min_enclosing_circle);
    function("spatial_clip_polygon_convex", &spatial_clip_polygon_convex);
    function("spatial_polygon_boolean", &spatial_polygon_boolean);
    function("morphology_prune_skeleton_spurs", &morphology_prune_skeleton_spurs);
}
