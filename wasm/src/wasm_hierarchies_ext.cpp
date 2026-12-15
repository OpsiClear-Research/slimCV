#include "wasm_ndarray.hpp"
#include "slimcv/grabcut.hpp"
#include "slimcv/hierarchies.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::hierarchies_ext {

struct WasmGrabCutResult {
    WasmArray mask;
    WasmArray bgd_model;
    WasmArray fgd_model;
};

struct WasmTreeResult {
    WasmArray parent;
    WasmArray traverser;
    WasmArray shape;
};

struct WasmAlphaTreeResult {
    WasmArray parent;
    WasmArray alt;
    WasmArray node_attr;
};

struct WasmHierarchicalWatershedResult {
    WasmArray parent;
    WasmArray alt;
    WasmArray labels;
};

struct WasmMserResult {
    WasmArray bboxes;
    WasmArray areas;
    WasmArray coords;
    WasmArray offsets;
};

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::MaxTreeType wasm_to_max_tree_type(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool:
        case WasmDType::UInt8: return slimcv::MaxTreeType::u8;
        case WasmDType::Int8: return slimcv::MaxTreeType::i8;
        case WasmDType::UInt16: return slimcv::MaxTreeType::u16;
        case WasmDType::Int16: return slimcv::MaxTreeType::i16;
        case WasmDType::UInt32: return slimcv::MaxTreeType::u32;
        case WasmDType::Int32: return slimcv::MaxTreeType::i32;
        case WasmDType::UInt64: return slimcv::MaxTreeType::u64;
        case WasmDType::Int64: return slimcv::MaxTreeType::i64;
        case WasmDType::Float32: return slimcv::MaxTreeType::f32;
        case WasmDType::Float64: return slimcv::MaxTreeType::f64;
        default:
            throw std::invalid_argument("complex dtype is not supported for component trees");
    }
}

slimcv::HierarchyAttribute parse_hierarchy_attr(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "area") return slimcv::HierarchyAttribute::area;
    if (key == "volume") return slimcv::HierarchyAttribute::volume;
    if (key == "dynamics") return slimcv::HierarchyAttribute::dynamics;
    throw std::invalid_argument("unsupported hierarchy attribute: " + method);
}

slimcv::AlphaMetric parse_alpha_metric(const std::string& metric) {
    const std::string key = to_lower_ascii(metric);
    if (key == "l1") return slimcv::AlphaMetric::l1;
    if (key == "linf" || key == "l_inf") return slimcv::AlphaMetric::linf;
    if (key == "l2") return slimcv::AlphaMetric::l2;
    throw std::invalid_argument("unsupported alpha_tree metric: " + metric);
}

slimcv::ExtremaKind parse_extrema_kind(const std::string& extrema) {
    const std::string key = to_lower_ascii(extrema);
    if (key == "maxima" || key == "max") return slimcv::ExtremaKind::maxima;
    if (key == "minima" || key == "min") return slimcv::ExtremaKind::minima;
    throw std::invalid_argument("unsupported extrema kind: " + extrema);
}

} // namespace

WasmGrabCutResult segmentation_grabcut_rect(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int row, int col, int rect_h, int rect_w,
    int iter_count) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("grabcut requires a 2D or 3D image");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t ch = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (row < 0 || col < 0 || rect_h <= 0 || rect_w <= 0) {
        throw std::invalid_argument("grabcut rect must have non-negative origin and positive size");
    }
    auto img_d = view_as_const<double>(v);
    slimcv::GrabCutRect rect{
        static_cast<std::size_t>(row), static_cast<std::size_t>(col),
        static_cast<std::size_t>(rect_h), static_cast<std::size_t>(rect_w)};
    auto res = slimcv::grabcut(
        img_d.data(), h, w, ch,
        slimcv::GrabCutMode::init_with_rect, &rect, nullptr, nullptr, nullptr, iter_count);
    return {
        WasmArray::from_vector(res.mask, {h, w}),
        WasmArray::from_vector(res.bgd_model, {65}),
        WasmArray::from_vector(res.fgd_model, {65})
    };
}

WasmGrabCutResult segmentation_grabcut_mask(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    std::uintptr_t bgd_ptr, int bgd_dt, const std::vector<double>& bgd_sh,
    std::uintptr_t fgd_ptr, int fgd_dt, const std::vector<double>& fgd_sh,
    bool has_models,
    const std::string& mode_str,
    int iter_count) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("grabcut requires a 2D or 3D image");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t ch = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (mv.shape != std::vector<std::size_t>{h, w}) {
        throw std::invalid_argument("grabcut mask shape must match (H, W)");
    }

    auto img_d = view_as_const<double>(v);
    auto mask_u8 = view_as_const<std::uint8_t>(mv);

    const std::string mlow = to_lower_ascii(mode_str);
    slimcv::GrabCutMode mode = slimcv::GrabCutMode::init_with_mask;
    if (mlow == "eval") mode = slimcv::GrabCutMode::eval;
    else if (mlow != "init_with_mask") {
        throw std::invalid_argument("unsupported grabcut mask mode: " + mode_str);
    }

    ConstTypedView<double> bgd_d, fgd_d;
    if (has_models) {
        auto bv = WasmInputView::from_wasm_heap(bgd_ptr, bgd_dt, bgd_sh);
        auto fv = WasmInputView::from_wasm_heap(fgd_ptr, fgd_dt, fgd_sh);
        if (bv.n != 65 || fv.n != 65) {
            throw std::invalid_argument("bgd_model and fgd_model must have 65 elements");
        }
        bgd_d = view_as_const<double>(bv);
        fgd_d = view_as_const<double>(fv);
    }

    auto res = slimcv::grabcut(
        img_d.data(), h, w, ch,
        mode, nullptr, mask_u8.data(),
        has_models ? bgd_d.data() : nullptr,
        has_models ? fgd_d.data() : nullptr,
        iter_count);
    return {
        WasmArray::from_vector(res.mask, {h, w}),
        WasmArray::from_vector(res.bgd_model, {65}),
        WasmArray::from_vector(res.fgd_model, {65})
    };
}

WasmArray segmentation_alpha_expansion(
    std::uintptr_t u_ptr, int u_dt, const std::vector<double>& u_sh,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
    int max_iters,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh) {
    auto uv = WasmInputView::from_wasm_heap(u_ptr, u_dt, u_sh);
    auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
    auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    if (uv.shape.size() != 3) {
        throw std::invalid_argument("unary_costs must have shape (H, W, L)");
    }
    const std::size_t h = uv.shape[0];
    const std::size_t w = uv.shape[1];
    const std::size_t l = uv.shape[2];
    const bool r_compact = (rv.shape == std::vector<std::size_t>{h, w > 0 ? w - 1 : 0});
    const bool d_compact = (dv.shape == std::vector<std::size_t>{h > 0 ? h - 1 : 0, w});
    if ((!r_compact && rv.shape != std::vector<std::size_t>{h, w}) ||
        (!d_compact && dv.shape != std::vector<std::size_t>{h, w})) {
        throw std::invalid_argument("pair_right/pair_down shape mismatch");
    }

    ConstTypedView<std::int64_t> initial;
    if (init_ptr) {
        const auto iv = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
        if (iv.shape.size() != 2 || iv.shape[0] != h || iv.shape[1] != w) {
            throw std::invalid_argument("init_labels must have shape (H, W)");
        }
        if (iv.dtype < WasmDType::UInt8 || iv.dtype > WasmDType::Int64) {
            throw std::invalid_argument("init_labels must have an integer dtype");
        }
        initial = view_as_const<std::int64_t>(iv);
        // The solver checks indices as size_t, which is only 32 bits on wasm32.
        if (iv.dtype == WasmDType::Int64 || iv.dtype == WasmDType::UInt64) {
            for (std::size_t i = 0; i < iv.n; ++i) {
                if (static_cast<std::uint64_t>(initial[i]) >= l) {
                    throw std::invalid_argument("alpha_expansion init_labels out of range");
                }
            }
        }
    }

    auto u_d = view_as_const<double>(uv);
    auto r_d = view_as_const<double>(rv);
    auto d_d = view_as_const<double>(dv);

    auto res = slimcv::alpha_expansion(
        h, w, l, u_d.data(),
        r_d.empty() ? nullptr : r_d.data(), r_compact,
        d_d.empty() ? nullptr : d_d.data(), d_compact,
        max_iters, initial.data());
    return WasmArray::from_vector(res.labels, {h, w});
}

WasmHierarchicalWatershedResult segmentation_hierarchical_watershed(
    std::uintptr_t g_ptr, int g_dt, const std::vector<double>& g_sh,
    std::uintptr_t m_ptr, int m_dt, const std::vector<double>& m_sh,
    bool has_markers,
    const std::string& method_str) {
    auto gv = WasmInputView::from_wasm_heap(g_ptr, g_dt, g_sh);
    if (gv.shape.size() != 2) {
        throw std::invalid_argument("hierarchical_watershed requires 2D gradient");
    }
    const std::size_t h = gv.shape[0];
    const std::size_t w = gv.shape[1];
    auto g_d = view_as_const<double>(gv);
    const auto method = parse_hierarchy_attr(method_str);

    ConstTypedView<std::int64_t> m_i64;
    if (has_markers) {
        auto mv = WasmInputView::from_wasm_heap(m_ptr, m_dt, m_sh);
        if (mv.shape != gv.shape) {
            throw std::invalid_argument("markers shape must match gradient shape");
        }
        m_i64 = view_as_const<std::int64_t>(mv);
    }

    auto res = slimcv::hierarchical_watershed_2d(
        g_d.data(), h, w, method, has_markers ? m_i64.data() : nullptr);
    const std::size_t m = res.parent.size();
    return {
        WasmArray::from_vector(res.parent, {m}),
        WasmArray::from_vector(res.alt, {m}),
        WasmArray::from_vector(res.labels, {h, w})
    };
}

WasmArray segmentation_ultrametric_contour_map(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::string& method_str) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("ultrametric_contour_map requires 2D or 3D array");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t ch = (v.shape.size() == 3) ? v.shape[2] : 1;
    auto img_d = view_as_const<double>(v);
    auto ucm = slimcv::ultrametric_contour_map_2d(
        img_d.data(), h, w, ch, parse_hierarchy_attr(method_str));
    return WasmArray::from_vector(ucm, {2 * h - 1, 2 * w - 1});
}

WasmTreeResult morphology_min_tree(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int connectivity) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto mt_type = wasm_to_max_tree_type(v.dtype);
    auto res = slimcv::min_tree_nd(v.ptr, mt_type, v.shape, connectivity);
    std::vector<std::int64_t> sh_i64(res.shape.size());
    for (std::size_t i = 0; i < res.shape.size(); ++i) {
        sh_i64[i] = static_cast<std::int64_t>(res.shape[i]);
    }
    return {
        WasmArray::from_vector(res.parent, res.shape),
        WasmArray::from_vector(res.traverser, {res.traverser.size()}),
        WasmArray::from_vector(sh_i64, {sh_i64.size()})
    };
}

WasmTreeResult morphology_tree_of_shapes(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (v.shape.size() != 2) {
        throw std::invalid_argument("tree_of_shapes requires a 2D image");
    }
    auto d = view_as_const<double>(v);
    auto res = slimcv::tree_of_shapes_2d(d.data(), v.shape[0], v.shape[1]);
    std::vector<std::int64_t> imm_i64{
        static_cast<std::int64_t>(res.immersed_shape[0]),
        static_cast<std::int64_t>(res.immersed_shape[1])
    };
    return {
        WasmArray::from_vector(res.parent, res.immersed_shape),
        WasmArray::from_vector(res.traverser, {res.traverser.size()}),
        WasmArray::from_vector(imm_i64, {2})
    };
}

WasmAlphaTreeResult morphology_alpha_tree(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::string& metric_str) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("alpha_tree requires a 2D or 3D image");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t ch = (v.shape.size() == 3) ? v.shape[2] : 1;
    auto d = view_as_const<double>(v);
    auto res = slimcv::alpha_tree_2d(d.data(), h, w, ch, parse_alpha_metric(metric_str));
    const std::size_t m = res.parent.size();
    return {
        WasmArray::from_vector(res.parent, {m}),
        WasmArray::from_vector(res.alt, {m}),
        WasmArray::from_vector(res.node_attr, {m})
    };
}

WasmArray morphology_watershed_cuts(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int connectivity) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto d = view_as_const<double>(v);
    auto labels = slimcv::watershed_cuts_nd(d.data(), v.shape, connectivity);
    return WasmArray::from_vector(labels, v.shape);
}

WasmArray morphology_extinction_values(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::string& attr_str, int connectivity, const std::string& extrema_str) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto mt_type = wasm_to_max_tree_type(v.dtype);
    auto ext = slimcv::extinction_values_nd(
        v.ptr, mt_type, v.shape,
        parse_hierarchy_attr(attr_str), connectivity, parse_extrema_kind(extrema_str));
    return WasmArray::from_vector(ext, v.shape);
}

WasmMserResult feature_mser(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double delta, int min_area, int max_area, double max_variation, double min_diversity) {
    auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (v.shape.size() != 2) {
        throw std::invalid_argument("mser requires a 2D grayscale image in WASM");
    }
    const auto mt_type = wasm_to_max_tree_type(v.dtype);
    auto res = slimcv::mser_2d(
        v.ptr, mt_type, v.shape[0], v.shape[1],
        delta, min_area, max_area, max_variation, min_diversity);

    const std::size_t m = res.regions.size();
    std::vector<std::int64_t> bboxes(m * 4, 0);
    std::vector<std::int64_t> areas(m, 0);
    std::vector<std::int64_t> offsets(m + 1, 0);
    std::size_t total_pts = 0;
    for (std::size_t i = 0; i < m; ++i) {
        total_pts += res.regions[i].coords.size();
        offsets[i + 1] = static_cast<std::int64_t>(total_pts);
        areas[i] = res.regions[i].area;
        for (std::size_t j = 0; j < 4; ++j) {
            bboxes[i * 4 + j] = res.regions[i].bbox[j];
        }
    }
    std::vector<std::int64_t> coords;
    coords.reserve(total_pts * 2);
    for (const auto& reg : res.regions) {
        for (const auto& pt : reg.coords) {
            coords.push_back(pt[0]);
            coords.push_back(pt[1]);
        }
    }
    return {
        WasmArray::from_vector(bboxes, {m, 4}),
        WasmArray::from_vector(areas, {m}),
        WasmArray::from_vector(coords, {total_pts, 2}),
        WasmArray::from_vector(offsets, {m + 1})
    };
}

} // namespace slimcv::wasm::hierarchies_ext

EMSCRIPTEN_BINDINGS(slimcv_hierarchies_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::hierarchies_ext;

    value_object<WasmGrabCutResult>("hierarchies_GrabCutResult")
        .field("mask", &WasmGrabCutResult::mask)
        .field("bgd_model", &WasmGrabCutResult::bgd_model)
        .field("fgd_model", &WasmGrabCutResult::fgd_model);

    value_object<WasmTreeResult>("hierarchies_TreeResult")
        .field("parent", &WasmTreeResult::parent)
        .field("traverser", &WasmTreeResult::traverser)
        .field("shape", &WasmTreeResult::shape);

    value_object<WasmAlphaTreeResult>("hierarchies_AlphaTreeResult")
        .field("parent", &WasmAlphaTreeResult::parent)
        .field("alt", &WasmAlphaTreeResult::alt)
        .field("node_attr", &WasmAlphaTreeResult::node_attr);

    value_object<WasmHierarchicalWatershedResult>("hierarchies_HierarchicalWatershedResult")
        .field("parent", &WasmHierarchicalWatershedResult::parent)
        .field("alt", &WasmHierarchicalWatershedResult::alt)
        .field("labels", &WasmHierarchicalWatershedResult::labels);

    value_object<WasmMserResult>("hierarchies_MserResult")
        .field("bboxes", &WasmMserResult::bboxes)
        .field("areas", &WasmMserResult::areas)
        .field("coords", &WasmMserResult::coords)
        .field("offsets", &WasmMserResult::offsets);

    function("segmentation_grabcut_rect", &segmentation_grabcut_rect);
    function("segmentation_grabcut_mask", &segmentation_grabcut_mask);
    function("segmentation_alpha_expansion", &segmentation_alpha_expansion);
    function("segmentation_hierarchical_watershed", &segmentation_hierarchical_watershed);
    function("segmentation_ultrametric_contour_map", &segmentation_ultrametric_contour_map);
    function("morphology_min_tree", &morphology_min_tree);
    function("morphology_tree_of_shapes", &morphology_tree_of_shapes);
    function("morphology_alpha_tree", &morphology_alpha_tree);
    function("morphology_watershed_cuts", &morphology_watershed_cuts);
    function("morphology_extinction_values", &morphology_extinction_values);
    function("feature_mser", &feature_mser);
}
