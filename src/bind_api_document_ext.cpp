#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/document_dewarp.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_document_transform(nanobind::module_& sub, nanobind::list& names);

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

b::array prepare_image_input(nb::handle obj) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    if (!b::is_native_byteorder(arr.dtype())) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    arr = b::prepare_aligned_c_array(arr, true, "unable to prepare contiguous image");
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("image must have shape (H, W) or (H, W, C)");
    }
    const auto dt = arr.dtype();
    if (!std::strchr("biuf", dt.kind()) || dt.itemsize() > 8) {
        throw nb::type_error("expected a real numeric image");
    }
    if (dt.num() == NPY_HALF) {
        arr = b::as_c_array<float>(arr);
    }
    if (arr.shape(0) <= 0 || arr.shape(1) <= 0 || (arr.ndim() == 3 && arr.shape(2) <= 0)) {
        throw nb::value_error("image dimensions and channels must be positive");
    }
    return arr;
}

slimcv::GaussianBorder parse_border_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported boundary mode: '" + mode + "'").c_str());
}

slimcv::RemapOrder parse_remap_order(nb::handle order_obj) {
    if (PyIndex_Check(order_obj.ptr()) &&
        (!PyArray_Check(order_obj.ptr()) || nb::borrow<b::array>(order_obj).ndim() == 0)) {
        const auto ord = PyNumber_AsSsize_t(order_obj.ptr(), PyExc_OverflowError);
        if (ord == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (ord < 0 || ord > 6) {
            throw nb::value_error("remap order must be in 0..6");
        }
        return static_cast<slimcv::RemapOrder>(ord);
    }
    if (PyUnicode_Check(order_obj.ptr())) {
        const std::string s = to_lower_ascii(nb::cast<std::string>(order_obj));
        if (s == "nearest") return slimcv::RemapOrder::nearest;
        if (s == "linear" || s == "bilinear") return slimcv::RemapOrder::linear;
        if (s == "quadratic") return slimcv::RemapOrder::quadratic;
        if (s == "cubic" || s == "bicubic") return slimcv::RemapOrder::cubic;
        if (s == "quartic") return slimcv::RemapOrder::quartic;
        if (s == "quintic") return slimcv::RemapOrder::quintic;
        if (s == "lanczos" || s == "lanczos3") return slimcv::RemapOrder::lanczos;
    }
    throw nb::value_error("invalid remap order");
}

b::array alloc_typed_array(const std::vector<Py_ssize_t>& shape, int typenum) {
    switch (typenum) {
        case NPY_BOOL: return b::alloc_c_array<bool>(shape);
        case NPY_UBYTE: return b::alloc_c_array<std::uint8_t>(shape);
        case NPY_BYTE: return b::alloc_c_array<std::int8_t>(shape);
        case NPY_USHORT: return b::alloc_c_array<std::uint16_t>(shape);
        case NPY_SHORT: return b::alloc_c_array<std::int16_t>(shape);
        case NPY_UINT: return b::alloc_c_array<std::uint32_t>(shape);
        case NPY_INT: return b::alloc_c_array<std::int32_t>(shape);
        case NPY_ULONG:
            return (sizeof(unsigned long) == 4)
                ? b::array(b::alloc_c_array<std::uint32_t>(shape))
                : b::array(b::alloc_c_array<std::uint64_t>(shape));
        case NPY_LONG:
            return (sizeof(long) == 4)
                ? b::array(b::alloc_c_array<std::int32_t>(shape))
                : b::array(b::alloc_c_array<std::int64_t>(shape));
        case NPY_ULONGLONG: return b::alloc_c_array<std::uint64_t>(shape);
        case NPY_LONGLONG: return b::alloc_c_array<std::int64_t>(shape);
        case NPY_FLOAT: return b::alloc_c_array<float>(shape);
        case NPY_DOUBLE: return b::alloc_c_array<double>(shape);
        default:
            throw nb::type_error("unsupported image dtype");
    }
}

std::vector<Py_ssize_t> image_out_shape(const b::array& arr, std::size_t h, std::size_t w) {
    if (arr.ndim() == 3) {
        return {static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), arr.shape(2)};
    }
    return {static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};
}

double estimate_skew_angle_py(
    nb::handle image_obj,
    double max_angle,
    double coarse_step,
    double fine_step) {
    auto img = prepare_image_input(image_obj);
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = b::pixel_type(img.dtype());
    const void* ptr = img.data();

    slimcv::DocumentSkewOptions opts;
    opts.max_angle = max_angle;
    opts.coarse_step = coarse_step;
    opts.fine_step = fine_step;

    b::optional_gil_release release(h * w >= 4096);
    return slimcv::estimate_skew_angle(ptr, pt, h, w, ch, opts);
}

b::array deskew_document_py(
    nb::handle image_obj,
    std::optional<double> angle,
    double max_angle,
    const std::string& border_mode,
    double cval) {
    auto img = prepare_image_input(image_obj);
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = b::pixel_type(img.dtype());

    slimcv::DocumentDeskewOptions opts;
    opts.angle = angle;
    opts.max_angle = max_angle;
    opts.border = parse_border_mode(border_mode);
    opts.cval = cval;

    const auto out_shape = image_out_shape(img, h, w);
    auto out = alloc_typed_array(out_shape, img.dtype().num());
    const void* in_ptr = img.data();
    void* out_ptr = out.mutable_data();

    bool ok = false;
    {
        b::optional_gil_release release(h * w >= 4096);
        ok = slimcv::deskew_document_into(in_ptr, out_ptr, pt, h, w, ch, opts);
    }
    if (!ok) {
        throw nb::value_error("deskew_document failed");
    }
    return out;
}

b::array detect_document_quad_py(nb::handle image_obj, double min_area_ratio) {
    auto img = prepare_image_input(image_obj);
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = b::pixel_type(img.dtype());
    const void* ptr = img.data();

    std::array<std::array<double, 2>, 4> quad{};
    {
        b::optional_gil_release release(h * w >= 4096);
        quad = slimcv::detect_document_quad(ptr, pt, h, w, ch, min_area_ratio);
    }

    auto out = b::alloc_c_array<double>({Py_ssize_t{4}, Py_ssize_t{2}});
    double* dst = out.mutable_data();
    for (std::size_t i = 0; i < 4; ++i) {
        dst[i * 2 + 0] = quad[i][0];
        dst[i * 2 + 1] = quad[i][1];
    }
    return out;
}

b::array warp_document_quad_py(
    nb::handle image_obj,
    nb::handle quad_obj,
    nb::handle output_shape_obj,
    nb::handle order_obj,
    const std::string& border_mode,
    double cval) {
    auto img = prepare_image_input(image_obj);
    const std::size_t src_h = static_cast<std::size_t>(img.shape(0));
    const std::size_t src_w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = b::pixel_type(img.dtype());

    auto qraw = b::as_array(quad_obj, 2);
    if (qraw.ndim() != 2 || qraw.shape(0) != 4 || qraw.shape(1) != 2) {
        throw nb::value_error("quad must have shape (4, 2) in (x, y) coordinates [TL, TR, BR, BL]");
    }
    if (!std::strchr("biuf", qraw.dtype().kind())) {
        throw nb::type_error("quad must have real numeric dtype");
    }
    auto qf64 = b::as_c_array<double>(qraw);
    std::array<std::array<double, 2>, 4> quad{};
    for (std::size_t i = 0; i < 4; ++i) {
        quad[i][0] = qf64.data()[i * 2 + 0];
        quad[i][1] = qf64.data()[i * 2 + 1];
    }

    std::size_t dst_h = 0;
    std::size_t dst_w = 0;
    if (output_shape_obj.is_none()) {
        const auto auto_sz = slimcv::compute_quad_output_shape(quad);
        dst_h = auto_sz[0];
        dst_w = auto_sz[1];
    } else {
        auto seq = nb::borrow<nb::sequence>(output_shape_obj);
        if (nb::len(seq) != 2) {
            throw nb::value_error("output_shape must be a 2-tuple (out_h, out_w)");
        }
        const Py_ssize_t oh = PyNumber_AsSsize_t(nb::object(seq[0]).ptr(), PyExc_OverflowError);
        if (oh == -1 && PyErr_Occurred()) throw nb::python_error();
        const Py_ssize_t ow = PyNumber_AsSsize_t(nb::object(seq[1]).ptr(), PyExc_OverflowError);
        if (ow == -1 && PyErr_Occurred()) throw nb::python_error();
        if (oh <= 0 || ow <= 0) {
            throw nb::value_error("output_shape dimensions must be positive");
        }
        dst_h = static_cast<std::size_t>(oh);
        dst_w = static_cast<std::size_t>(ow);
    }

    slimcv::DocumentQuadWarpOptions opts;
    opts.out_height = dst_h;
    opts.out_width = dst_w;
    opts.order = parse_remap_order(order_obj);
    opts.border = parse_border_mode(border_mode);
    opts.cval = cval;

    const auto out_shape = image_out_shape(img, dst_h, dst_w);
    auto out = alloc_typed_array(out_shape, img.dtype().num());
    const void* in_ptr = img.data();
    void* out_ptr = out.mutable_data();

    bool ok = false;
    {
        b::optional_gil_release release(dst_h * dst_w >= 4096);
        ok = slimcv::warp_document_quad_into(
            in_ptr, out_ptr, pt, src_h, src_w, ch, quad, dst_h, dst_w, opts);
    }
    if (!ok) {
        throw nb::value_error("warp_document_quad failed");
    }
    return out;
}

b::array dewarp_page_py(
    nb::handle image_obj,
    nb::handle baselines_obj,
    Py_ssize_t num_cols,
    Py_ssize_t num_rows,
    double cval) {
    auto img = prepare_image_input(image_obj);
    if (num_cols < 2 || num_rows < 2) {
        throw nb::value_error("num_cols and num_rows must be >= 2");
    }

    std::vector<slimcv::DocumentBaseline> baselines;
    if (!baselines_obj.is_none()) {
        if (PyArray_Check(baselines_obj.ptr())) {
            auto barr = b::as_c_array<double>(baselines_obj);
            if (barr.ndim() == 3 && barr.shape(2) == 2) {
                const std::size_t m = static_cast<std::size_t>(barr.shape(0));
                const std::size_t k = static_cast<std::size_t>(barr.shape(1));
                baselines.resize(m);
                const double* p = barr.data();
                for (std::size_t i = 0; i < m; ++i) {
                    baselines[i].resize(k);
                    for (std::size_t j = 0; j < k; ++j) {
                        baselines[i][j] = {p[(i * k + j) * 2 + 0], p[(i * k + j) * 2 + 1]};
                    }
                }
            } else if (barr.ndim() == 2 && barr.shape(1) == 2) {
                const std::size_t k = static_cast<std::size_t>(barr.shape(0));
                slimcv::DocumentBaseline bl(k);
                const double* p = barr.data();
                for (std::size_t j = 0; j < k; ++j) {
                    bl[j] = {p[j * 2 + 0], p[j * 2 + 1]};
                }
                baselines.push_back(std::move(bl));
            } else {
                throw nb::value_error("baselines array must have shape (M, K, 2) or (K, 2)");
            }
        } else {
            auto seq = nb::borrow<nb::sequence>(baselines_obj);
            const std::size_t m = nb::len(seq);
            baselines.reserve(m);
            for (std::size_t i = 0; i < m; ++i) {
                nb::object item = seq[i];
                auto raw = b::as_array(item, 2);
                if (raw.ndim() != 2 || raw.shape(1) != 2) {
                    throw nb::value_error("each baseline must have shape (K_i, 2) in (x, y) coordinates");
                }
                if (!std::strchr("biuf", raw.dtype().kind())) {
                    throw nb::type_error("baseline coordinates must have real numeric dtype");
                }
                auto arr = b::as_c_array<double>(raw);
                const std::size_t k = static_cast<std::size_t>(arr.shape(0));
                slimcv::DocumentBaseline bl(k);
                const double* p = arr.data();
                for (std::size_t j = 0; j < k; ++j) {
                    bl[j] = {p[j * 2 + 0], p[j * 2 + 1]};
                }
                baselines.push_back(std::move(bl));
            }
        }
        if (baselines.empty()) {
            throw nb::value_error("baselines must not be empty when explicitly provided");
        }
    }

    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = b::pixel_type(img.dtype());

    slimcv::DocumentDewarpOptions opts;
    opts.num_cols = static_cast<std::size_t>(num_cols);
    opts.num_rows = static_cast<std::size_t>(num_rows);
    opts.cval = cval;

    const auto out_shape = image_out_shape(img, h, w);
    auto out = alloc_typed_array(out_shape, img.dtype().num());
    const void* in_ptr = img.data();
    void* out_ptr = out.mutable_data();

    bool ok = false;
    {
        b::optional_gil_release release(h * w >= 4096);
        ok = slimcv::dewarp_page_into(in_ptr, out_ptr, pt, h, w, ch, baselines, opts);
    }
    if (!ok) {
        throw nb::value_error("dewarp_page failed");
    }
    return out;
}

} // namespace

void bind_document_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("estimate_skew_angle", &estimate_skew_angle_py,
            "image"_a,
            "max_angle"_a = 45.0,
            "coarse_step"_a = 1.0,
            "fine_step"_a = 0.1);
    names.append("estimate_skew_angle");

    sub.def("deskew_document", &deskew_document_py,
            "image"_a,
            "angle"_a = nb::none(),
            "max_angle"_a = 45.0,
            "border_mode"_a = "constant",
            "cval"_a = 255.0);
    names.append("deskew_document");

    sub.def("detect_document_quad", &detect_document_quad_py,
            "image"_a,
            "min_area_ratio"_a = 0.1);
    names.append("detect_document_quad");

    sub.def("warp_document_quad", &warp_document_quad_py,
            "image"_a,
            "quad"_a,
            "output_shape"_a = nb::none(),
            "order"_a = 1,
            "border_mode"_a = "constant",
            "cval"_a = 0.0);
    names.append("warp_document_quad");

    sub.def("dewarp_page", &dewarp_page_py,
            "image"_a,
            "baselines"_a = nb::none(),
            "num_cols"_a = 16,
            "num_rows"_a = 16,
            "cval"_a = 255.0);
    names.append("dewarp_page");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(estimate_skew_angle, "image, max_angle=45.0, coarse_step=1.0, fine_step=0.1"),
        SLIMCV_EXPOSE_SIGNATURE(deskew_document, "image, angle=None, max_angle=45.0, border_mode='constant', cval=255.0"),
        SLIMCV_EXPOSE_SIGNATURE(detect_document_quad, "image, min_area_ratio=0.1"),
        SLIMCV_EXPOSE_SIGNATURE(warp_document_quad, "image, quad, output_shape=None, order=1, border_mode='constant', cval=0.0"),
        SLIMCV_EXPOSE_SIGNATURE(dewarp_page, "image, baselines=None, num_cols=16, num_rows=16, cval=255.0"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
