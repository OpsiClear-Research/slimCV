#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/remap.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

b::array checked_array(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    return a;
}

b::array native_contiguous(nb::handle obj) {
    auto a = checked_array(obj);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

bool is_scalar_int(nb::handle h) {
    return PyIndex_Check(h.ptr()) &&
           (!PyArray_Check(h.ptr()) || nb::borrow<b::array>(h).ndim() == 0);
}

Py_ssize_t parse_index(nb::handle h) {
    auto n = PyNumber_AsSsize_t(h.ptr(), PyExc_OverflowError);
    if (n == -1 && PyErr_Occurred()) {
        throw nb::python_error();
    }
    return n;
}

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    if (mode == "constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported boundary mode: '" + mode + "'").c_str());
}

slimcv::RemapOrder parse_remap_order(nb::handle order_obj, bool allow_lanczos) {
    if (is_scalar_int(order_obj)) {
        const auto ord = parse_index(order_obj);
        if (ord < 0 || ord > (allow_lanczos ? 6 : 5)) {
            throw nb::value_error(allow_lanczos
                ? "remap order must be in 0..6"
                : "spline order must be in 0..5");
        }
        return static_cast<slimcv::RemapOrder>(ord);
    }
    if (allow_lanczos && PyUnicode_Check(order_obj.ptr())) {
        const auto s = nb::cast<std::string>(order_obj);
        if (s == "nearest") return slimcv::RemapOrder::nearest;
        if (s == "linear" || s == "bilinear") return slimcv::RemapOrder::linear;
        if (s == "quadratic") return slimcv::RemapOrder::quadratic;
        if (s == "cubic" || s == "bicubic") return slimcv::RemapOrder::cubic;
        if (s == "quartic") return slimcv::RemapOrder::quartic;
        if (s == "quintic") return slimcv::RemapOrder::quintic;
        if (s == "lanczos" || s == "lanczos3") return slimcv::RemapOrder::lanczos;
    }
    throw nb::value_error(allow_lanczos
        ? "invalid remap order"
        : "spline order must be an integer in 0..5");
}

b::array alloc_typed_array(const Shape& shape, int typenum) {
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
            throw nb::type_error("unsupported output dtype");
    }
}

nb::object map_coordinates_py(
    nb::handle input,
    nb::handle coordinates,
    nb::handle output,
    int order,
    const std::string& mode,
    double cval,
    bool prefilter) {
    if (order < 0 || order > 5) {
        throw nb::value_error("spline order must be in 0..5");
    }
    const auto border = parse_remap_border(mode);

    auto in_arr = native_contiguous(input);
    if (in_arr.ndim() < 1) {
        throw nb::value_error("input and output rank must be > 0");
    }
    const auto in_dt = in_arr.dtype();
    if (!std::strchr("biuf", in_dt.kind()) || in_dt.itemsize() > 8) {
        throw nb::type_error("expected a real numeric input array");
    }
    if (in_dt.num() == NPY_HALF) {
        in_arr = b::as_c_array<float>(in_arr);
    }
    const auto src_pt = b::pixel_type(in_arr.dtype());

    auto coords_raw = checked_array(coordinates);
    if (!std::strchr("biuf", coords_raw.dtype().kind())) {
        throw nb::type_error("coordinates must have real numeric dtype");
    }
    auto coords_f64 = b::as_c_array<double>(coords_raw);
    if (coords_f64.ndim() < 2) {
        throw nb::value_error("input and output rank must be > 0");
    }
    if (coords_f64.shape(0) != in_arr.ndim()) {
        throw nb::value_error("coordinates first dimension must match input.ndim");
    }

    std::vector<std::size_t> in_shape(static_cast<std::size_t>(in_arr.ndim()));
    for (Py_ssize_t d = 0; d < in_arr.ndim(); ++d) {
        in_shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(in_arr.shape(d));
    }

    const std::size_t out_ndim = static_cast<std::size_t>(coords_f64.ndim() - 1);
    Shape out_shape_py(out_ndim);
    std::vector<std::size_t> out_shape(out_ndim);
    for (std::size_t d = 0; d < out_ndim; ++d) {
        const auto ext = coords_f64.shape(static_cast<Py_ssize_t>(d + 1));
        out_shape_py[d] = ext;
        out_shape[d] = static_cast<std::size_t>(ext);
    }

    bool return_existing = false;
    b::array existing_out;
    b::array work_out;
    int target_typenum = in_arr.dtype().num();

    if (!output.is_none()) {
        if (PyArray_Check(output.ptr())) {
            existing_out = b::validate_out_array(output, out_shape_py, NPY_NOTYPE);
            const auto out_dt = existing_out.dtype();
            if (!std::strchr("biuf", out_dt.kind()) || out_dt.itemsize() > 8) {
                throw nb::type_error("unsupported output dtype");
            }
            return_existing = true;
            auto np = nb::module_::import_("numpy");
            const bool shares = nb::cast<bool>(np.attr("shares_memory")(in_arr, existing_out));
            if (!shares && b::is_aligned_c(existing_out) &&
                b::is_native_byteorder(out_dt) && out_dt.num() != NPY_HALF) {
                work_out = existing_out;
            } else {
                const int alloc_num = (out_dt.num() == NPY_HALF) ? NPY_FLOAT : out_dt.num();
                work_out = alloc_typed_array(out_shape_py, alloc_num);
            }
        } else {
            auto np = nb::module_::import_("numpy");
            auto dt = nb::cast<b::dtype>(np.attr("dtype")(output));
            if (!std::strchr("biuf", dt.kind()) || dt.itemsize() > 8) {
                throw nb::type_error("unsupported output dtype");
            }
            target_typenum = dt.num();
            if (target_typenum == NPY_HALF) {
                work_out = alloc_typed_array(out_shape_py, NPY_FLOAT);
            } else {
                work_out = alloc_typed_array(out_shape_py, target_typenum);
            }
        }
    } else {
        work_out = alloc_typed_array(out_shape_py, target_typenum);
    }

    const auto dst_pt = b::pixel_type(work_out.dtype());
    slimcv::RemapOptions opts;
    opts.order = static_cast<slimcv::RemapOrder>(order);
    opts.border = border;
    opts.cval = cval;
    opts.prefilter = prefilter;

    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::remap_into(
            in_arr.data(), coords_f64.data(), work_out.mutable_data(),
            src_pt, dst_pt, in_shape, out_shape, opts);
    }
    if (!ok) {
        throw nb::value_error("map_coordinates: invalid input or coordinate shape");
    }

    if (return_existing) {
        if (work_out.array_ptr() != existing_out.array_ptr()) {
            if (PyArray_CopyInto(existing_out.array_ptr(), work_out.array_ptr()) < 0) {
                throw nb::python_error();
            }
        }
        return existing_out;
    }
    if (target_typenum == NPY_HALF) {
        auto np = nb::module_::import_("numpy");
        return work_out.attr("astype")(np.attr("float16"));
    }
    return work_out;
}

nb::object remap_py(
    nb::handle image,
    nb::handle map_y,
    nb::handle map_x,
    nb::handle order,
    const std::string& mode,
    double cval,
    bool prefilter) {
    const auto remap_order = parse_remap_order(order, true);
    const auto border = parse_remap_border(mode);

    auto img = native_contiguous(image);
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw nb::value_error("remap requires a 2D (H, W) or 3D (H, W, C) image");
    }
    const auto img_dt = img.dtype();
    if (!std::strchr("biuf", img_dt.kind()) || img_dt.itemsize() > 8) {
        throw nb::type_error("expected a real numeric image");
    }
    if (img_dt.num() == NPY_HALF) {
        img = b::as_c_array<float>(img);
    }

    auto my_raw = checked_array(map_y);
    auto mx_raw = checked_array(map_x);
    if (my_raw.ndim() != 2 || mx_raw.ndim() != 2 ||
        my_raw.shape(0) != mx_raw.shape(0) || my_raw.shape(1) != mx_raw.shape(1)) {
        throw nb::value_error("map_y and map_x must be 2D arrays with matching shapes");
    }
    if (!std::strchr("biuf", my_raw.dtype().kind()) ||
        !std::strchr("biuf", mx_raw.dtype().kind())) {
        throw nb::type_error("map_y and map_x must have real numeric dtypes");
    }

    const std::size_t src_h = static_cast<std::size_t>(img.shape(0));
    const std::size_t src_w = static_cast<std::size_t>(img.shape(1));
    const std::size_t channels = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    if (src_h == 0 || src_w == 0 || channels == 0) {
        throw nb::value_error("remap requires nonempty image dimensions and channels >= 1");
    }

    const std::size_t dst_h = static_cast<std::size_t>(my_raw.shape(0));
    const std::size_t dst_w = static_cast<std::size_t>(my_raw.shape(1));
    Shape out_shape = (img.ndim() == 3)
        ? Shape{my_raw.shape(0), my_raw.shape(1), img.shape(2)}
        : Shape{my_raw.shape(0), my_raw.shape(1)};

    const auto pt = b::pixel_type(img.dtype());
    auto out = alloc_typed_array(out_shape, img.dtype().num());

    const bool both_f32 = (my_raw.dtype().num() == NPY_FLOAT && mx_raw.dtype().num() == NPY_FLOAT);
    slimcv::RemapOptions opts;
    opts.order = remap_order;
    opts.border = border;
    opts.cval = cval;
    opts.prefilter = prefilter;

    bool ok = false;
    if (both_f32) {
        auto my_f32 = b::as_c_array<float>(my_raw);
        auto mx_f32 = b::as_c_array<float>(mx_raw);
        nb::gil_scoped_release release;
        ok = slimcv::remap_2d_into(
            img.data(), my_f32.data(), mx_f32.data(), out.mutable_data(),
            pt, slimcv::PixelType::float32, pt,
            src_h, src_w, channels, dst_h, dst_w, opts);
    } else {
        auto my_f64 = b::as_c_array<double>(my_raw);
        auto mx_f64 = b::as_c_array<double>(mx_raw);
        nb::gil_scoped_release release;
        ok = slimcv::remap_2d_into(
            img.data(), my_f64.data(), mx_f64.data(), out.mutable_data(),
            pt, slimcv::PixelType::float64, pt,
            src_h, src_w, channels, dst_h, dst_w, opts);
    }

    if (!ok) {
        throw nb::value_error("remap: invalid image or coordinate map");
    }
    return out;
}

} // namespace

void bind_remap_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("map_coordinates", &map_coordinates_py,
            "input"_a, "coordinates"_a, "output"_a = nb::none(),
            "order"_a = 3, "mode"_a = "constant", "cval"_a = 0.0, "prefilter"_a = true);
    names.append("map_coordinates");

    sub.def("remap", &remap_py,
            "image"_a, "map_y"_a, "map_x"_a,
            "order"_a = 1, "mode"_a = "constant", "cval"_a = 0.0, "prefilter"_a = true);
    names.append("remap");
}
