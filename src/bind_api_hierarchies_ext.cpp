#include "bind_api_common.hpp"
#include "slimcv/grabcut.hpp"
#include "slimcv/hierarchies.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_hierarchies_segmentation(nb::module_& sub, nb::list& names);
void bind_hierarchies_morphology(nb::module_& sub, nb::list& names);
void bind_mser_feature(nb::module_& sub, nb::list& names);

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::MaxTreeType to_max_tree_type(const b::array& arr) {
    const auto dt = arr.dtype();
    if (dt.equal(b::dtype::of<std::uint8_t>())) return slimcv::MaxTreeType::u8;
    if (dt.equal(b::dtype::of<std::uint16_t>())) return slimcv::MaxTreeType::u16;
    if (dt.equal(b::dtype::of<std::uint32_t>())) return slimcv::MaxTreeType::u32;
    if (dt.equal(b::dtype::of<std::uint64_t>())) return slimcv::MaxTreeType::u64;
    if (dt.equal(b::dtype::of<std::int8_t>())) return slimcv::MaxTreeType::i8;
    if (dt.equal(b::dtype::of<std::int16_t>())) return slimcv::MaxTreeType::i16;
    if (dt.equal(b::dtype::of<std::int32_t>())) return slimcv::MaxTreeType::i32;
    if (dt.equal(b::dtype::of<std::int64_t>())) return slimcv::MaxTreeType::i64;
    if (dt.equal(b::dtype::of<float>())) return slimcv::MaxTreeType::f32;
    if (dt.equal(b::dtype::of<double>())) return slimcv::MaxTreeType::f64;
    throw nb::type_error("unsupported image dtype for component tree");
}

b::array prepare_real_c_array(nb::handle obj, int min_ndim, int max_ndim, const char* name) {
    auto arr = b::as_array(obj, min_ndim);
    b::check_array_storage_with_buffers(arr);
    if (arr.ndim() > max_ndim) {
        throw nb::value_error((std::string(name) + " exceeds maximum supported rank").c_str());
    }
    if (arr.size() == 0) {
        throw nb::value_error((std::string(name) + " must be non-empty").c_str());
    }
    if (arr.dtype().kind() == 'b') {
        arr = nb::cast<b::array>(arr.attr("astype")(b::dtype::of<std::uint8_t>()));
    } else if (arr.dtype().kind() == 'f' && arr.itemsize() == 2) {
        arr = b::as_c_array<double>(arr);
    }
    if (!b::is_native_byteorder(arr)) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    arr = b::prepare_aligned_c_array(arr, true, "unable to prepare contiguous image");
    (void)to_max_tree_type(arr);
    return arr;
}

slimcv::HierarchyAttribute parse_hierarchy_attr(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "area") return slimcv::HierarchyAttribute::area;
    if (key == "volume") return slimcv::HierarchyAttribute::volume;
    if (key == "dynamics") return slimcv::HierarchyAttribute::dynamics;
    throw nb::value_error(("unsupported hierarchy method/attribute: '" + method + "'").c_str());
}

slimcv::AlphaMetric parse_alpha_metric(const std::string& metric) {
    const std::string key = to_lower_ascii(metric);
    if (key == "l1") return slimcv::AlphaMetric::l1;
    if (key == "linf" || key == "l_inf") return slimcv::AlphaMetric::linf;
    if (key == "l2") return slimcv::AlphaMetric::l2;
    throw nb::value_error(("unsupported alpha_tree metric: '" + metric + "'").c_str());
}

slimcv::ExtremaKind parse_extrema_kind(const std::string& extrema) {
    const std::string key = to_lower_ascii(extrema);
    if (key == "maxima" || key == "max") return slimcv::ExtremaKind::maxima;
    if (key == "minima" || key == "min") return slimcv::ExtremaKind::minima;
    throw nb::value_error(("unsupported extrema kind: '" + extrema + "'").c_str());
}

struct PreparedEdge2D {
    b::array_t<double, b::array::c_style> arr;
    std::vector<double> scalar_buf;
    const double* ptr = nullptr;
    bool compact = false;
};

PreparedEdge2D prepare_pair_edge_2d(
    nb::handle obj,
    Py_ssize_t h,
    Py_ssize_t w,
    Py_ssize_t compact_h,
    Py_ssize_t compact_w,
    const char* name) {
    auto arr = b::as_c_array<double>(obj);
    PreparedEdge2D out;
    if (arr.ndim() == 0) {
        out.compact = true;
        const std::size_t count = static_cast<std::size_t>(std::max<Py_ssize_t>(0, compact_h) *
                                                           std::max<Py_ssize_t>(0, compact_w));
        out.scalar_buf.assign(count, arr.data()[0]);
        out.ptr = out.scalar_buf.empty() ? nullptr : out.scalar_buf.data();
        return out;
    }
    if (arr.ndim() != 2) {
        throw nb::value_error((std::string(name) + " must be a scalar or 2D array").c_str());
    }
    out.arr = std::move(arr);
    if (out.arr.shape(0) == h && out.arr.shape(1) == w) {
        out.compact = false;
    } else if (out.arr.shape(0) == compact_h && out.arr.shape(1) == compact_w) {
        out.compact = true;
    } else {
        throw nb::value_error((std::string(name) + " shape does not match grid or compact dimensions").c_str());
    }
    out.ptr = out.arr.size() > 0 ? out.arr.data() : nullptr;
    return out;
}

nb::tuple grabcut_py(
    nb::handle image_obj,
    nb::handle mask_or_rect_obj,
    int iter_count,
    const std::string& mode_str,
    nb::handle bgd_model_obj,
    nb::handle fgd_model_obj) {
    auto img = b::as_c_array<double>(image_obj);
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw nb::value_error("grabcut image must be 2D (H, W) or 3D (H, W, C)");
    }
    const Py_ssize_t h = img.shape(0);
    const Py_ssize_t w = img.shape(1);
    const Py_ssize_t ch = (img.ndim() == 3) ? img.shape(2) : 1;
    if (h <= 0 || w <= 0 || (ch != 1 && ch != 3)) {
        throw nb::value_error("grabcut image must have non-empty spatial dims and 1 or 3 channels");
    }

    auto mor_raw = b::as_array(mask_or_rect_obj);
    b::check_array_storage_with_buffers(mor_raw);

    const std::string mode_low = to_lower_ascii(mode_str);
    slimcv::GrabCutMode mode = slimcv::GrabCutMode::init_with_rect;
    if (mode_low == "auto") {
        if (mor_raw.ndim() == 1 && mor_raw.size() == 4) {
            mode = slimcv::GrabCutMode::init_with_rect;
        } else if (mor_raw.ndim() == 2 && mor_raw.shape(0) == h && mor_raw.shape(1) == w) {
            mode = (!bgd_model_obj.is_none() && !fgd_model_obj.is_none())
                ? slimcv::GrabCutMode::eval
                : slimcv::GrabCutMode::init_with_mask;
        } else {
            throw nb::value_error("mask_or_rect must be a 4-element rect or (H, W) mask");
        }
    } else if (mode_low == "init_with_rect") {
        mode = slimcv::GrabCutMode::init_with_rect;
    } else if (mode_low == "init_with_mask") {
        mode = slimcv::GrabCutMode::init_with_mask;
    } else if (mode_low == "eval") {
        mode = slimcv::GrabCutMode::eval;
    } else {
        throw nb::value_error(("unsupported grabcut mode: '" + mode_str + "'").c_str());
    }

    slimcv::GrabCutRect rect{};
    const slimcv::GrabCutRect* rect_ptr = nullptr;
    b::array_t<std::uint8_t, b::array::c_style> mask_arr;
    const std::uint8_t* mask_ptr = nullptr;

    if (mode == slimcv::GrabCutMode::init_with_rect) {
        auto r_arr = b::as_c_array<std::int64_t>(mor_raw);
        if (r_arr.ndim() != 1 || r_arr.size() != 4) {
            throw nb::value_error("rect must be a 4-element sequence (row, col, height, width)");
        }
        const std::int64_t* rp = r_arr.data();
        if (rp[0] < 0 || rp[1] < 0 || rp[2] <= 0 || rp[3] <= 0) {
            throw nb::value_error("grabcut rect coordinates must be non-negative with positive extent");
        }
        rect.row = static_cast<std::size_t>(rp[0]);
        rect.col = static_cast<std::size_t>(rp[1]);
        rect.height = static_cast<std::size_t>(rp[2]);
        rect.width = static_cast<std::size_t>(rp[3]);
        rect_ptr = &rect;
    } else {
        if (mor_raw.ndim() != 2 || mor_raw.shape(0) != h || mor_raw.shape(1) != w) {
            throw nb::value_error("grabcut mask must have shape (H, W)");
        }
        mask_arr = b::as_c_array<std::uint8_t>(mor_raw);
        mask_ptr = mask_arr.data();
    }

    b::array_t<double, b::array::c_style> bgd_in, fgd_in;
    const double* bgd_ptr = nullptr;
    const double* fgd_ptr = nullptr;
    if (!bgd_model_obj.is_none() && !fgd_model_obj.is_none()) {
        bgd_in = b::as_c_array<double>(bgd_model_obj);
        fgd_in = b::as_c_array<double>(fgd_model_obj);
        if (bgd_in.size() != 65 || fgd_in.size() != 65) {
            throw nb::value_error("bgd_model and fgd_model must each have 65 elements");
        }
        bgd_ptr = bgd_in.data();
        fgd_ptr = fgd_in.data();
    }

    slimcv::GrabCutResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::grabcut(
            img.data(),
            static_cast<std::size_t>(h),
            static_cast<std::size_t>(w),
            static_cast<std::size_t>(ch),
            mode,
            rect_ptr,
            mask_ptr,
            bgd_ptr,
            fgd_ptr,
            iter_count);
    }

    auto out_mask = b::alloc_c_array<std::uint8_t>({h, w});
    std::memcpy(out_mask.mutable_data(), res.mask.data(), res.mask.size());
    auto out_bgd = b::alloc_c_array<double>({65});
    std::memcpy(out_bgd.mutable_data(), res.bgd_model.data(), 65 * sizeof(double));
    auto out_fgd = b::alloc_c_array<double>({65});
    std::memcpy(out_fgd.mutable_data(), res.fgd_model.data(), 65 * sizeof(double));
    return nb::make_tuple(std::move(out_mask), std::move(out_bgd), std::move(out_fgd));
}

b::array_t<std::int64_t> alpha_expansion_py(
    nb::handle unary_obj,
    nb::handle pair_right_obj,
    nb::handle pair_down_obj,
    int max_iters,
    nb::handle init_labels_obj) {
    auto unary = b::as_c_array<double>(unary_obj);
    if (unary.ndim() != 3) {
        throw nb::value_error("unary_costs must be a 3D array of shape (H, W, L)");
    }
    const Py_ssize_t h = unary.shape(0);
    const Py_ssize_t w = unary.shape(1);
    const Py_ssize_t n_labels = unary.shape(2);
    if (h < 0 || w < 0 || n_labels < 1) {
        throw nb::value_error("unary_costs must have valid shape (H, W, L >= 1)");
    }

    auto right = prepare_pair_edge_2d(pair_right_obj, h, w, h, w > 0 ? w - 1 : 0, "pair_right");
    auto down = prepare_pair_edge_2d(pair_down_obj, h, w, h > 0 ? h - 1 : 0, w, "pair_down");

    b::array_t<std::int64_t, b::array::c_style> init_arr;
    const std::int64_t* init_ptr = nullptr;
    if (!init_labels_obj.is_none()) {
        init_arr = b::as_c_array<std::int64_t>(init_labels_obj);
        if (init_arr.ndim() != 2 || init_arr.shape(0) != h || init_arr.shape(1) != w) {
            throw nb::value_error("init_labels must have shape (H, W)");
        }
        init_ptr = init_arr.size() > 0 ? init_arr.data() : nullptr;
    }

    slimcv::AlphaExpansionResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::alpha_expansion(
            static_cast<std::size_t>(h),
            static_cast<std::size_t>(w),
            static_cast<std::size_t>(n_labels),
            unary.size() > 0 ? unary.data() : nullptr,
            right.ptr,
            right.compact,
            down.ptr,
            down.compact,
            max_iters,
            init_ptr);
    }

    auto out = b::alloc_c_array<std::int64_t>({h, w});
    if (!res.labels.empty()) {
        std::memcpy(out.mutable_data(), res.labels.data(), res.labels.size() * sizeof(std::int64_t));
    }
    return out;
}

nb::tuple hierarchical_watershed_py(
    nb::handle gradient_obj,
    nb::handle marker_or_weights_obj) {
    auto grad = b::as_c_array<double>(gradient_obj);
    if (grad.ndim() != 2 || grad.size() == 0) {
        throw nb::value_error("gradient must be a non-empty 2D array");
    }
    const Py_ssize_t h = grad.shape(0);
    const Py_ssize_t w = grad.shape(1);

    slimcv::HierarchyAttribute method = slimcv::HierarchyAttribute::dynamics;
    b::array_t<std::int64_t, b::array::c_style> markers_arr;
    const std::int64_t* markers_ptr = nullptr;

    if (!marker_or_weights_obj.is_none()) {
        if (nb::isinstance<nb::str>(marker_or_weights_obj)) {
            method = parse_hierarchy_attr(nb::cast<std::string>(marker_or_weights_obj));
        } else {
            auto mow = b::as_array(marker_or_weights_obj);
            b::check_array_storage_with_buffers(mow);
            if (mow.ndim() != 2 || mow.shape(0) != h || mow.shape(1) != w) {
                throw nb::value_error("marker_or_weights must have shape (H, W) or be a method string");
            }
            const char kind = mow.dtype().kind();
            if (kind == 'i' || kind == 'u' || kind == 'b') {
                markers_arr = b::as_c_array<std::int64_t>(mow);
                markers_ptr = markers_arr.data();
            } else {
                grad = b::as_c_array<double>(mow);
            }
        }
    }

    slimcv::HierarchicalWatershedResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::hierarchical_watershed_2d(
            grad.data(), static_cast<std::size_t>(h), static_cast<std::size_t>(w), method, markers_ptr);
    }

    const auto m = static_cast<Py_ssize_t>(res.parent.size());
    auto out_parent = b::alloc_c_array<std::int64_t>({m});
    auto out_alt = b::alloc_c_array<double>({m});
    auto out_labels = b::alloc_c_array<std::int64_t>({h, w});
    std::memcpy(out_parent.mutable_data(), res.parent.data(), res.parent.size() * sizeof(std::int64_t));
    std::memcpy(out_alt.mutable_data(), res.alt.data(), res.alt.size() * sizeof(double));
    std::memcpy(out_labels.mutable_data(), res.labels.data(), res.labels.size() * sizeof(std::int64_t));
    return nb::make_tuple(std::move(out_parent), std::move(out_alt), std::move(out_labels));
}

b::array_t<double> ultrametric_contour_map_py(
    nb::handle image_or_grad_obj,
    const std::string& hierarchy_method) {
    const auto method = parse_hierarchy_attr(hierarchy_method);
    auto img = b::as_c_array<double>(image_or_grad_obj);
    if ((img.ndim() != 2 && img.ndim() != 3) || img.size() == 0) {
        throw nb::value_error("image_or_grad must be a non-empty 2D or 3D array");
    }
    const Py_ssize_t h = img.shape(0);
    const Py_ssize_t w = img.shape(1);
    const Py_ssize_t ch = (img.ndim() == 3) ? img.shape(2) : 1;

    std::vector<double> ucm;
    {
        nb::gil_scoped_release release;
        ucm = slimcv::ultrametric_contour_map_2d(
            img.data(),
            static_cast<std::size_t>(h),
            static_cast<std::size_t>(w),
            static_cast<std::size_t>(ch),
            method);
    }

    const Py_ssize_t uh = 2 * h - 1;
    const Py_ssize_t uw = 2 * w - 1;
    auto out = b::alloc_c_array<double>({uh, uw});
    std::memcpy(out.mutable_data(), ucm.data(), ucm.size() * sizeof(double));
    return out;
}

nb::tuple min_tree_py(nb::handle image_obj, int connectivity) {
    auto arr = prepare_real_c_array(image_obj, 1, 4, "min_tree");
    const auto type = to_max_tree_type(arr);
    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    std::vector<Py_ssize_t> py_shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(arr.shape(d));
        py_shape[static_cast<std::size_t>(d)] = arr.shape(d);
    }

    slimcv::ComponentTreeResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::min_tree_nd(arr.data(), type, shape, connectivity);
    }

    auto out_parent = b::alloc_c_array<std::int64_t>(py_shape);
    auto out_s = b::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(res.traverser.size())});
    std::memcpy(out_parent.mutable_data(), res.parent.data(), res.parent.size() * sizeof(std::int64_t));
    std::memcpy(out_s.mutable_data(), res.traverser.data(), res.traverser.size() * sizeof(std::int64_t));
    return nb::make_tuple(std::move(out_parent), std::move(out_s));
}

nb::tuple tree_of_shapes_py(nb::handle image_obj) {
    auto arr = b::as_c_array<double>(image_obj);
    if (arr.ndim() != 2 || arr.size() == 0) {
        throw nb::value_error("tree_of_shapes requires a non-empty 2D image");
    }
    const Py_ssize_t h = arr.shape(0);
    const Py_ssize_t w = arr.shape(1);

    slimcv::TreeOfShapesResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::tree_of_shapes_2d(arr.data(), static_cast<std::size_t>(h), static_cast<std::size_t>(w));
    }

    const Py_ssize_t ih = static_cast<Py_ssize_t>(res.immersed_shape[0]);
    const Py_ssize_t iw = static_cast<Py_ssize_t>(res.immersed_shape[1]);
    auto out_parent = b::alloc_c_array<std::int64_t>({ih, iw});
    auto out_s = b::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(res.traverser.size())});
    std::memcpy(out_parent.mutable_data(), res.parent.data(), res.parent.size() * sizeof(std::int64_t));
    std::memcpy(out_s.mutable_data(), res.traverser.data(), res.traverser.size() * sizeof(std::int64_t));
    return nb::make_tuple(std::move(out_parent), std::move(out_s), nb::make_tuple(ih, iw));
}

nb::tuple alpha_tree_py(nb::handle image_obj, const std::string& metric_str) {
    const auto metric = parse_alpha_metric(metric_str);
    auto arr = b::as_c_array<double>(image_obj);
    if ((arr.ndim() != 2 && arr.ndim() != 3) || arr.size() == 0) {
        throw nb::value_error("alpha_tree requires a non-empty 2D or 3D image");
    }
    const Py_ssize_t h = arr.shape(0);
    const Py_ssize_t w = arr.shape(1);
    const Py_ssize_t ch = (arr.ndim() == 3) ? arr.shape(2) : 1;

    slimcv::AlphaTreeResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::alpha_tree_2d(
            arr.data(), static_cast<std::size_t>(h), static_cast<std::size_t>(w),
            static_cast<std::size_t>(ch), metric);
    }

    const auto m = static_cast<Py_ssize_t>(res.parent.size());
    auto out_parent = b::alloc_c_array<std::int64_t>({m});
    auto out_alt = b::alloc_c_array<double>({m});
    auto out_attr = b::alloc_c_array<double>({m});
    std::memcpy(out_parent.mutable_data(), res.parent.data(), res.parent.size() * sizeof(std::int64_t));
    std::memcpy(out_alt.mutable_data(), res.alt.data(), res.alt.size() * sizeof(double));
    std::memcpy(out_attr.mutable_data(), res.node_attr.data(), res.node_attr.size() * sizeof(double));
    return nb::make_tuple(std::move(out_parent), std::move(out_alt), std::move(out_attr));
}

b::array_t<std::int64_t> watershed_cuts_py(nb::handle input_obj, int connectivity) {
    if (nb::isinstance<nb::tuple>(input_obj) || nb::isinstance<nb::list>(input_obj)) {
        auto seq = nb::cast<nb::sequence>(input_obj);
        if (nb::len(seq) != 2) {
            throw nb::value_error("watershed_cuts edge-weight tuple must have length 2: (right, down)");
        }
        auto rw = b::as_c_array<double>(seq[0]);
        auto dw = b::as_c_array<double>(seq[1]);
        if (rw.ndim() != 2 || dw.ndim() != 2) {
            throw nb::value_error("watershed_cuts edge weight arrays must be 2D");
        }
        const Py_ssize_t h = rw.shape(0);
        const Py_ssize_t w = dw.shape(1);
        const bool r_compact = (rw.shape(1) == (w > 0 ? w - 1 : 0));
        const bool d_compact = (dw.shape(0) == (h > 0 ? h - 1 : 0));
        if ((!r_compact && rw.shape(1) != w) || (!d_compact && dw.shape(0) != h)) {
            throw nb::value_error("watershed_cuts edge weights have incompatible shapes");
        }
        std::vector<std::int64_t> labels;
        {
            nb::gil_scoped_release release;
            labels = slimcv::watershed_cuts_edges_2d(
                static_cast<std::size_t>(h), static_cast<std::size_t>(w),
                rw.size() > 0 ? rw.data() : nullptr, r_compact,
                dw.size() > 0 ? dw.data() : nullptr, d_compact);
        }
        auto out = b::alloc_c_array<std::int64_t>({h, w});
        if (!labels.empty()) {
            std::memcpy(out.mutable_data(), labels.data(), labels.size() * sizeof(std::int64_t));
        }
        return out;
    }

    auto img = b::as_c_array<double>(input_obj);
    if (img.ndim() < 1 || img.ndim() > 4 || img.size() == 0) {
        throw nb::value_error("watershed_cuts requires a non-empty 1D..4D array");
    }
    std::vector<std::size_t> shape(static_cast<std::size_t>(img.ndim()));
    std::vector<Py_ssize_t> py_shape(static_cast<std::size_t>(img.ndim()));
    for (Py_ssize_t d = 0; d < img.ndim(); ++d) {
        shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(img.shape(d));
        py_shape[static_cast<std::size_t>(d)] = img.shape(d);
    }

    std::vector<std::int64_t> labels;
    {
        nb::gil_scoped_release release;
        labels = slimcv::watershed_cuts_nd(img.data(), shape, connectivity);
    }

    auto out = b::alloc_c_array<std::int64_t>(py_shape);
    std::memcpy(out.mutable_data(), labels.data(), labels.size() * sizeof(std::int64_t));
    return out;
}

b::array_t<double> extinction_values_py(
    nb::handle image_obj,
    const std::string& attribute_str,
    int connectivity,
    const std::string& extrema_str) {
    const auto attr = parse_hierarchy_attr(attribute_str);
    const auto extrema = parse_extrema_kind(extrema_str);
    auto arr = prepare_real_c_array(image_obj, 1, 4, "extinction_values");
    const auto type = to_max_tree_type(arr);
    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    std::vector<Py_ssize_t> py_shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(arr.shape(d));
        py_shape[static_cast<std::size_t>(d)] = arr.shape(d);
    }

    std::vector<double> ext;
    {
        nb::gil_scoped_release release;
        ext = slimcv::extinction_values_nd(arr.data(), type, shape, attr, connectivity, extrema);
    }

    auto out = b::alloc_c_array<double>(py_shape);
    std::memcpy(out.mutable_data(), ext.data(), ext.size() * sizeof(double));
    return out;
}

nb::tuple mser_py(
    nb::handle image_obj,
    double delta,
    std::int64_t min_area,
    std::int64_t max_area,
    double max_variation,
    double min_diversity) {
    auto raw = b::as_array(image_obj, 2);
    b::check_array_storage_with_buffers(raw);

    b::array prepared;
    if (raw.ndim() == 3 && raw.shape(2) == 3) {
        auto rgb = b::as_c_array<double>(raw);
        const Py_ssize_t h = rgb.shape(0);
        const Py_ssize_t w = rgb.shape(1);
        auto gray = b::alloc_c_array<double>({h, w});
        const double* src = rgb.data();
        double* dst = gray.mutable_data();
        for (Py_ssize_t i = 0; i < h * w; ++i) {
            dst[i] = 0.2125 * src[i * 3 + 0] + 0.7154 * src[i * 3 + 1] + 0.0721 * src[i * 3 + 2];
        }
        prepared = std::move(gray);
    } else if (raw.ndim() == 2) {
        prepared = prepare_real_c_array(raw, 2, 2, "mser");
    } else {
        throw nb::value_error("mser image must be 2D (H, W) or 3D RGB (H, W, 3)");
    }

    const auto type = to_max_tree_type(prepared);
    const std::size_t h = static_cast<std::size_t>(prepared.shape(0));
    const std::size_t w = static_cast<std::size_t>(prepared.shape(1));

    slimcv::MserResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::mser_2d(
            prepared.data(), type, h, w,
            delta, min_area, max_area, max_variation, min_diversity);
    }

    const auto m = static_cast<Py_ssize_t>(res.regions.size());
    nb::list regions_list;
    auto bboxes = b::alloc_c_array<std::int64_t>({m, 4});
    auto areas = b::alloc_c_array<std::int64_t>({m});
    std::int64_t* bbox_ptr = (m > 0) ? bboxes.mutable_data() : nullptr;
    std::int64_t* area_ptr = (m > 0) ? areas.mutable_data() : nullptr;

    for (std::size_t i = 0; i < res.regions.size(); ++i) {
        const auto& reg = res.regions[i];
        const auto k = static_cast<Py_ssize_t>(reg.coords.size());
        auto pts = b::alloc_c_array<std::int64_t>({k, 2});
        if (k > 0) {
            std::memcpy(pts.mutable_data(), reg.coords.data(),
                        reg.coords.size() * 2 * sizeof(std::int64_t));
        }
        regions_list.append(std::move(pts));
        bbox_ptr[i * 4 + 0] = reg.bbox[0];
        bbox_ptr[i * 4 + 1] = reg.bbox[1];
        bbox_ptr[i * 4 + 2] = reg.bbox[2];
        bbox_ptr[i * 4 + 3] = reg.bbox[3];
        area_ptr[i] = reg.area;
    }

    return nb::make_tuple(std::move(regions_list), std::move(bboxes), std::move(areas));
}

} // namespace

void bind_hierarchies_segmentation(nb::module_& sub, nb::list& names) {
    sub.def("grabcut", &grabcut_py,
            "image"_a, "mask_or_rect"_a, "iter_count"_a = 5, "mode"_a = "auto",
            nb::kw_only(), "bgd_model"_a = nb::none(), "fgd_model"_a = nb::none());
    names.append("grabcut");

    sub.def("alpha_expansion", &alpha_expansion_py,
            "unary_costs"_a, "pair_right"_a, "pair_down"_a, "max_iters"_a = 5,
            nb::kw_only(), "init_labels"_a = nb::none());
    names.append("alpha_expansion");

    sub.def("hierarchical_watershed", &hierarchical_watershed_py,
            "gradient"_a, "marker_or_weights"_a = nb::none());
    names.append("hierarchical_watershed");

    sub.def("ultrametric_contour_map", &ultrametric_contour_map_py,
            "image_or_grad"_a, "hierarchy_method"_a = "area");
    names.append("ultrametric_contour_map");
}

void bind_hierarchies_morphology(nb::module_& sub, nb::list& names) {
    sub.def("min_tree", &min_tree_py,
            "image"_a, "connectivity"_a = 1);
    names.append("min_tree");

    sub.def("tree_of_shapes", &tree_of_shapes_py,
            "image"_a);
    names.append("tree_of_shapes");

    sub.def("alpha_tree", &alpha_tree_py,
            "image"_a, "metric"_a = "l1");
    names.append("alpha_tree");

    sub.def("watershed_cuts", &watershed_cuts_py,
            "image_or_edge_weights"_a, "connectivity"_a = 1);
    names.append("watershed_cuts");

    sub.def("extinction_values", &extinction_values_py,
            "image"_a, "attribute"_a = "area", "connectivity"_a = 1,
            nb::kw_only(), "extrema"_a = "maxima");
    names.append("extinction_values");
}

void bind_mser_feature(nb::module_& sub, nb::list& names) {
    sub.def("mser", &mser_py,
            "image"_a, nb::kw_only(),
            "delta"_a = 5.0, "min_area"_a = 60, "max_area"_a = 14400,
            "max_variation"_a = 0.25, "min_diversity"_a = 0.2);
    names.append("mser");
}
