#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "compare_images.hpp"
#include "map_array.hpp"
#include "execution.hpp"
#include "slimcv/array_views.hpp"
#include "slimcv/image.hpp"
#include "slimcv/label_points.hpp"
#include "slimcv/montage.hpp"
#include "slimcv/random_noise.hpp"
#include "slimcv/regular_grid.hpp"
#include "slimcv/regular_seeds.hpp"
#include "slimcv/slice_along_axes.hpp"
#include "slimcv/unique_rows.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using b::array;
using b::dtype;

namespace slimcv::api {

// Shared by the three public binders. Validate before a cast or contiguous
// copy, since NumPy itself trusts the strides of a user-supplied ndarray.
array image_array(nb::handle value) {
    auto a = b::as_array(value);
    b::check_array_storage_with_buffers(a);
    if (!b::is_exact_ndarray(a))
        a = array::ensure(a);
    return a;
}

array contiguous(const array& a, int type) {
    b::check_array_storage_with_buffers(a);
    auto* result = PyArray_FROM_OTF(a.ptr(), type, NPY_ARRAY_CARRAY_RO | NPY_ARRAY_FORCECAST);
    if (!result)
        throw nb::python_error();
    return nb::steal<array>(result);
}

nb::tuple limits(const dtype& dt, bool clip_negative) {
    if (dt.kind() == 'b')
        return nb::make_tuple(false, true);
    if (dt.kind() == 'f')
        return nb::make_tuple(clip_negative ? 0 : -1, 1);
    if (dt.kind() != 'u' && dt.kind() != 'i')
        throw nb::type_error("expected a real image dtype");
    auto info = nb::module_::import_("numpy").attr("iinfo")(dt);
    return nb::make_tuple(clip_negative ? nb::object(nb::int_(0)) : nb::object(info.attr("min")),
                          info.attr("max"));
}

nb::object convert(const array& a, int target, bool force_copy) {
    const auto source = a.dtype();
    if ((target == NPY_NOTYPE && source.kind() == 'f') || target == source.num())
        return force_copy ? nb::object(b::copy_array(a)) : nb::object(a);
    if (target == NPY_NOTYPE)
        target = NPY_DOUBLE;
    if (target == NPY_BOOL && source.num() == NPY_DOUBLE && a.ndim() > 0 &&
        b::is_aligned_c(a) && b::is_native_byteorder(source)) {
        auto out = b::empty_c_array<bool>(a.shape(), int(a.ndim()));
        if (a.size()) {
            b::optional_gil_release release(a.size() >= 131072);
            convert_into(a.data(), out.mutable_data(), a.size(), PixelType::float64, PixelType::boolean);
        }
        return out;
    }
    if (source.num() == NPY_HALF && (target == NPY_UINT8 || target == NPY_UINT16 || target == NPY_INT16)) {
        // NumPy quantizes in binary16 when the input word covers the target.
        auto np = nb::module_::import_("numpy");
        if (nb::cast<double>(a.attr("min")()) < -1 || nb::cast<double>(a.attr("max")()) > 1)
            throw nb::value_error("Images of type float must be between -1 and 1.");
        const double scale = target == NPY_UINT8 ? 255 : target == NPY_UINT16 ? 65535 : 32767.5;
        auto values = np.attr("multiply")(a, scale, "dtype"_a = source.attr("type"));
        if (target == NPY_INT16)
            values = np.attr("subtract")(values, 0.5);
        auto dt = nb::steal<dtype>((PyObject*)PyArray_DescrFromType(target));
        auto bounds = limits(dt, false);
        return np.attr("clip")(np.attr("rint")(values), bounds[0], bounds[1]).attr("astype")(dt);
    }
    auto in = a;
    if (source.num() == NPY_HALF)
        in = contiguous(in, NPY_FLOAT);
    const auto input_type = b::pixel_type(in.dtype(), false);
    auto dt = nb::steal<dtype>((PyObject*)PyArray_DescrFromType(target));
    const auto output_type = b::pixel_type(dt);
    const bool fortran = (in.flags() & array::f_style) && !(in.flags() & array::c_style);
    const bool native_aligned = (in.flags() & NPY_ARRAY_ALIGNED) && b::is_native_byteorder(in.dtype());
    if (!(native_aligned && ((in.flags() & array::c_style) || fortran))) {
        if (fortran)
            in = b::as_array(in.attr("ravel")("K"));
        in = contiguous(in, in.dtype().num());
    }
    auto out = fortran ? b::empty_f_array(dt, a.shape(), int(a.ndim()), true)
                       : b::empty_c_array(dt, a.shape(), int(a.ndim()));
    ConversionInfo info;
    {
        b::optional_gil_release release(in.size() >= 131072);
        info = convert_into(in.data(), out.mutable_data(), in.size(), input_type, output_type);
    }
    if (info.downcast_without_scaling) {
        int bits = int(dt.itemsize() * 8) - (dt.kind() == 'i');
        std::string name = bits % 2 ? "int" + std::to_string(bits + 1) : "uint" + std::to_string(bits);
        auto maximum = source.kind() == 'u' ? std::to_string(info.maximum_unsigned)
                                            : std::to_string(info.maximum_signed);
        auto msg = "Downcasting " + nb::cast<std::string>(nb::str(source)) + " to " + name +
                   " without scaling because max value " + maximum + " fits in " + name;
        if (PyErr_WarnEx(PyExc_UserWarning, msg.c_str(), 1))
            throw nb::python_error();
    }
    if (fortran && source.num() == NPY_UINT16 && target == NPY_INT16 && !info.downcast_without_scaling)
        out = b::copy_array(out);
    if (!a.ndim() && target == NPY_BOOL)
        return out[nb::tuple()];
    if (!a.ndim() && source.kind() == 'f' && (dt.kind() == 'i' || dt.kind() == 'u'))
        throw nb::type_error("return arrays must be of ArrayType");
    return out;
}

array rescale_intensity(const array&, nb::handle, nb::handle);

} // namespace slimcv::api

namespace {
using namespace slimcv;
using namespace slimcv::api;

std::vector<Py_ssize_t> shape(const array& a) { return {a.shape(), a.shape() + a.ndim()}; }

Py_ssize_t index(nb::handle obj) {
    auto n = PyNumber_AsSsize_t(obj.ptr(), PyExc_OverflowError);
    if (n == -1 && PyErr_Occurred())
        throw nb::python_error();
    return n;
}

bool scalar_index(nb::handle obj) {
    return PyIndex_Check(obj.ptr()) && (!PyArray_Check(obj.ptr()) || nb::borrow<array>(obj).ndim() == 0);
}

std::vector<Py_ssize_t> indices(nb::handle seq) {
    std::vector<Py_ssize_t> out;
    for (auto v : nb::borrow<nb::iterable>(seq))
        out.push_back(index(v));
    return out;
}

std::vector<Py_ssize_t> per_axis(nb::handle obj, Py_ssize_t rank) {
    if (scalar_index(obj))
        return std::vector<Py_ssize_t>(rank, index(obj));
    return indices(obj);
}

CropView view(const array& a) {
    return {a.data(), shape(a), {a.strides(), a.strides() + a.ndim()}, std::size_t(a.itemsize())};
}

array borrowed_view(const array& owner, const CropView& v) {
    return b::numpy_detail::wrap_array_view(owner, v.shape.data(), v.strides.data(), int(v.shape.size()),
                                            v.data);
}

nb::object sliced(const array& a, const CropPlan& plan, bool copy, const std::string& order) {
    auto idx = b::sized_tuple(a.ndim());
    for (Py_ssize_t i = 0; i < a.ndim(); ++i)
        b::tuple_set_item(idx, i, nb::slice(plan.axes[i].start, plan.axes[i].stop, std::ptrdiff_t{1}));
    nb::object selected = a[idx];
    if (!copy)
        return selected;
    auto np = nb::module_::import_("numpy");
    if (b::has_object(a.dtype()) || !a.itemsize())
        return np.attr("array")(selected, "order"_a = order, "copy"_a = true);
    auto out = b::as_array(np.attr("empty_like")(selected, "order"_a = order));
    crop_copy_into(view(a), plan.axes, out.mutable_data(), {out.strides(), out.strides() + out.ndim()});
    return out;
}

nb::object crop(const array& a, nb::handle width, bool copy, const std::string& order) {
    std::vector<std::pair<Py_ssize_t, Py_ssize_t>> widths;
    if (scalar_index(width)) {
        const auto n = index(width);
        widths.assign(a.ndim(), {n, n});
    } else {
        nb::tuple items(width);
        if (!items.size())
            throw nb::value_error("crop_width cannot be empty");
        if (scalar_index(items[0]) && items.size() <= 2) {
            widths.assign(a.ndim(), {index(items[0]), index(items[items.size() - 1])});
        } else {
            if (items.size() != 1 && items.size() != std::size_t(a.ndim()))
                throw nb::value_error("crop_width must be an integer, a pair, or one pair per axis");
            for (Py_ssize_t i = 0; i < a.ndim(); ++i) {
                auto pair = indices(items[items.size() == 1 ? 0 : i]);
                if (pair.size() != 2)
                    throw nb::value_error("expected a pair of crop widths");
                widths.emplace_back(pair[0], pair[1]);
            }
        }
    }
    std::vector<CropSlice> axes;
    for (Py_ssize_t i = 0; i < a.ndim(); ++i) {
        auto [left, right] = widths[i];
        auto stop = right < a.shape(i) - PY_SSIZE_T_MAX ? PY_SSIZE_T_MAX : a.shape(i) - right;
        axes.push_back({left, stop});
    }
    return sliced(a, crop_view(view(a), axes), copy, order);
}

inline bool exact_seq(PyObject* obj, Py_ssize_t& size_out) {
    if (PyList_CheckExact(obj)) {
        size_out = PyList_GET_SIZE(obj);
        return true;
    }
    if (PyTuple_CheckExact(obj)) {
        size_out = PyTuple_GET_SIZE(obj);
        return true;
    }
    return false;
}

inline PyObject* exact_seq_item(PyObject* obj, Py_ssize_t i) {
    return PyList_CheckExact(obj) ? PyList_GET_ITEM(obj, i) : PyTuple_GET_ITEM(obj, i);
}

nb::object slice_axes_fast(const array& a, PyObject* slices_obj, PyObject* axes_obj, bool copy) {
    const Py_ssize_t ndim = a.ndim();
    if (ndim > 8) return {};
    if (copy && (b::has_object(a.dtype()) || !a.itemsize())) return {};

    Py_ssize_t n_slices = 0;
    if (!exact_seq(slices_obj, n_slices) || n_slices <= 0) return {};

    Py_ssize_t n_axes = n_slices;
    const bool has_axes = axes_obj != Py_None;
    if (has_axes && !exact_seq(axes_obj, n_axes)) return {};

    Py_ssize_t pairs_first[8], pairs_last[8], chosen_axes[8];
    for (Py_ssize_t i = 0; i < n_slices; ++i) {
        PyObject* pair = exact_seq_item(slices_obj, i);
        Py_ssize_t pair_len = 0;
        if (!exact_seq(pair, pair_len) || pair_len != 2) return {};
        PyObject* p0 = exact_seq_item(pair, 0);
        PyObject* p1 = exact_seq_item(pair, 1);
        if (!PyLong_CheckExact(p0) || !PyLong_CheckExact(p1)) return {};
        const Py_ssize_t v0 = PyLong_AsSsize_t(p0);
        if (v0 == -1 && PyErr_Occurred()) { PyErr_Clear(); return {}; }
        const Py_ssize_t v1 = PyLong_AsSsize_t(p1);
        if (v1 == -1 && PyErr_Occurred()) { PyErr_Clear(); return {}; }
        pairs_first[i] = v0;
        pairs_last[i] = v1;
    }
    if (has_axes) {
        if (n_axes > 8) return {};
        for (Py_ssize_t i = 0; i < n_axes; ++i) {
            PyObject* ax_obj = exact_seq_item(axes_obj, i);
            if (!PyLong_CheckExact(ax_obj)) return {};
            const Py_ssize_t ax = PyLong_AsSsize_t(ax_obj);
            if (ax == -1 && PyErr_Occurred()) { PyErr_Clear(); return {}; }
            chosen_axes[i] = ax;
        }
        if (n_axes != n_slices)
            throw std::invalid_argument("axes and slices length mismatch");
    } else {
        if (n_slices > ndim)
            throw std::invalid_argument("too many slices");
        for (Py_ssize_t i = 0; i < n_slices; ++i)
            chosen_axes[i] = i;
    }

    unsigned int seen = 0;
    for (Py_ssize_t i = 0; i < n_slices; ++i) {
        const Py_ssize_t ax = chosen_axes[i];
        if (ax < 0 || ax >= ndim)
            throw std::invalid_argument("slice axis out of range");
        const unsigned int bit = 1u << static_cast<unsigned int>(ax);
        if (seen & bit)
            throw std::invalid_argument("duplicate slice axis");
        seen |= bit;
    }

    Py_ssize_t starts[8], stops[8], out_shape[8], out_strides[8];
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        starts[d] = 0;
        stops[d] = a.shape(d);
    }
    for (Py_ssize_t i = 0; i < n_slices; ++i) {
        const Py_ssize_t ax = chosen_axes[i];
        const Py_ssize_t n = a.shape(ax);
        auto modulo = [n](Py_ssize_t v) {
            if (v >= 0) return v;
            if (!n) throw std::domain_error("negative slice bound on zero axis");
            const auto r = v % n;
            return r < 0 ? r + n : r;
        };
        const Py_ssize_t first = modulo(pairs_first[i]);
        const Py_ssize_t last = modulo(pairs_last[i]);
        if (first > last || last > n)
            throw std::invalid_argument("invalid slice bounds");
        starts[ax] = first;
        stops[ax] = last;
    }

    Py_ssize_t offset = 0;
    bool empty = false;
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        out_shape[d] = stops[d] - starts[d];
        out_strides[d] = a.strides(d);
        empty |= (out_shape[d] == 0);
        if (starts[d] != 0)
            offset += starts[d] * out_strides[d];
    }

    if (!copy) {
        const void* ptr = empty ? a.data() : static_cast<const char*>(a.data()) + offset;
        array out = b::numpy_detail::wrap_array_view(a, out_shape, out_strides, int(ndim), ptr);
        PyArray_UpdateFlags(out.array_ptr(), NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        return out;
    }

    auto out = b::empty_c_array(a.dtype(), out_shape, int(ndim));
    if (!empty) {
        std::vector<CropSlice> crop_axes(static_cast<std::size_t>(ndim));
        for (Py_ssize_t d = 0; d < ndim; ++d)
            crop_axes[static_cast<std::size_t>(d)] = {starts[d], stops[d]};
        crop_copy_into(view(a), crop_axes, out.mutable_data(), {out.strides(), out.strides() + ndim});
    }
    return out;
}

nb::object slice_axes(nb::handle image, nb::handle slices, nb::handle axes, bool copy) {
    Py_ssize_t quick_len = -1;
    if (exact_seq(slices.ptr(), quick_len) && quick_len == 0)
        return nb::borrow<nb::object>(image);
    if (b::is_exact_ndarray(image) && quick_len > 0) {
        auto a = nb::borrow<array>(image);
        b::check_array_storage_with_buffers(a);
        if (auto fast = slice_axes_fast(a, slices.ptr(), axes.ptr(), copy))
            return fast;
    }
    nb::tuple pairs(slices);
    if (!pairs.size())
        return nb::borrow<nb::object>(image);
    auto a = image_array(image);
    std::vector<SliceAlongAxesPair> bounds;
    for (auto pair : pairs) {
        auto values = indices(pair);
        if (values.size() != 2)
            throw nb::value_error("each slice must contain two bounds");
        bounds.push_back({values[0], values[1]});
    }
    auto selected = axes.is_none() ? std::vector<Py_ssize_t>{} : indices(axes);
    auto result = slice_along_axes(view(a), bounds, axes.is_none() ? nullptr : &selected, false);
    return sliced(a, result.plan, copy, "C");
}

nb::object invert(const nb::module_& np, nb::handle image, bool signed_float) {
    auto a = image_array(image);
    const auto dt = a.dtype();
    const auto kind = dt.kind();
    if (!b::is_native_byteorder(dt) || kind == 'c') {
        if (kind == 'f' || kind == 'c')
            return signed_float ? np.attr("negative")(a) : np.attr("subtract")(1, a, "dtype"_a = dt);
        if (kind == 'u' || kind == 'i')
            return np.attr("subtract")(kind == 'u' ? nb::object(limits(dt, false)[1]) : nb::object(nb::int_(-1)),
                                       a, "dtype"_a = dt);
        throw nb::type_error("invert requires a numeric image");
    }
    auto alloc_like = [&](int typenum) -> array {
        PyObject* raw = PyArray_SimpleNew(PyArray_NDIM(a.array_ptr()), PyArray_DIMS(a.array_ptr()), typenum);
        if (!raw) throw nb::python_error();
        return nb::steal<array>(raw);
    };
    if (kind == 'u' || kind == 'i') {
        auto out = alloc_like(dt.num());
        const auto nbytes = static_cast<std::size_t>(out.nbytes());
        if (nbytes) {
            const void* in_ptr = nullptr;
            if (b::is_c_contiguous(a)) {
                in_ptr = a.data();
            } else {
                if (PyArray_CopyInto(out.array_ptr(), a.array_ptr()) < 0) throw nb::python_error();
                in_ptr = out.data();
            }
            const auto* src = static_cast<const std::uint8_t*>(in_ptr);
            auto* dst = static_cast<std::uint8_t*>(out.mutable_data());
            constexpr auto limit =
                static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
            b::optional_gil_release release(nbytes >= 65536);
            if (nbytes <= limit) {
                invert_into(src, dst, 1, nbytes, false);
            } else {
                const int workers = nbytes >= detail::parallel_min ? get_num_threads() : 1;
                detail::partition(nbytes, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                    for (std::size_t i = begin; i < end; ++i) dst[i] = static_cast<std::uint8_t>(~src[i]);
                });
            }
        }
        return out.ndim() ? nb::object(out) : nb::object(out[nb::tuple()]);
    }
    if (kind == 'b') {
        auto out = alloc_like(NPY_BOOL);
        const auto n = static_cast<std::size_t>(out.size());
        if (n) {
            const void* in_ptr = nullptr;
            if (b::is_c_contiguous(a)) {
                in_ptr = a.data();
            } else {
                if (PyArray_CopyInto(out.array_ptr(), a.array_ptr()) < 0) throw nb::python_error();
                in_ptr = out.data();
            }
            const auto* src = static_cast<const std::uint8_t*>(in_ptr);
            auto* dst = static_cast<std::uint8_t*>(out.mutable_data());
            b::optional_gil_release release(n >= 65536);
            const int workers = n >= detail::parallel_min ? get_num_threads() : 1;
            detail::partition(n, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                for (std::size_t i = begin; i < end; ++i) dst[i] = static_cast<std::uint8_t>(src[i] == 0);
            });
        }
        return out.ndim() ? nb::object(out) : nb::object(out[nb::tuple()]);
    }
    auto run_float = [&]<class T>() -> nb::object {
        auto out = alloc_like(dtype::num_of<T>());
        const auto n = static_cast<std::size_t>(out.size());
        if (n) {
            const T* src = nullptr;
            if (b::is_aligned_c(a)) {
                src = static_cast<const T*>(a.data());
            } else {
                if (PyArray_CopyInto(out.array_ptr(), a.array_ptr()) < 0) throw nb::python_error();
                src = static_cast<const T*>(out.data());
            }
            b::optional_gil_release release(static_cast<std::size_t>(out.nbytes()) >= 65536);
            invert_into(src, static_cast<T*>(out.mutable_data()), 1, n, signed_float);
        }
        return out.ndim() ? nb::object(out) : nb::object(out[nb::tuple()]);
    };
    switch (dt.num()) {
    case NPY_FLOAT:
        return run_float.operator()<float>();
    case NPY_DOUBLE:
        return run_float.operator()<double>();
    case NPY_HALF:
        return signed_float ? np.attr("negative")(a) : np.attr("subtract")(1, a);
    default:
        throw nb::type_error("invert requires a real image");
    }
}

nb::object compare_images(nb::handle image0, nb::handle image1, const std::string& method, nb::handle tiles) {
    auto a = image_array(image0), bimg = image_array(image1);
    if (!b::shapes_equal(a, bimg))
        throw nb::value_error("Images must have the same shape.");
    a = b::as_array(convert(a, NPY_NOTYPE, false));
    bimg = b::as_array(convert(bimg, NPY_NOTYPE, false));
    auto initial = a.dtype();
    detail::CompareMethod op;
    detail::CompareGrid grid{};
    if (method == "diff")
        op = detail::CompareMethod::diff;
    else if (method == "blend")
        op = detail::CompareMethod::blend;
    else if (method == "checkerboard") {
        op = detail::CompareMethod::checkerboard;
        if (a.ndim() != 2)
            throw nb::value_error("checkerboard requires two-dimensional images");
        auto counts = indices(tiles);
        if (counts.size() != 2 || counts[0] <= 0 || counts[1] <= 0)
            throw nb::value_error("n_tiles must contain two positive integers");
        grid = {std::size_t(a.shape(0)),
                std::size_t(a.shape(1)),
                std::size_t(a.shape(0) / counts[0]),
                std::size_t(a.shape(1) / counts[1]),
                std::size_t(counts[0]),
                std::size_t(counts[1])};
    } else
        throw nb::value_error("method must be diff, blend, or checkerboard");
    auto np = nb::module_::import_("numpy");
    if (op == detail::CompareMethod::diff && a.ndim() == 2 && a.shape(0) > 1 && a.size() &&
        (initial.num() == NPY_FLOAT || initial.num() == NPY_DOUBLE) && initial.equal(bimg.dtype()) &&
        b::is_native_byteorder(initial) && b::is_native_byteorder(bimg.dtype()) && b::is_aligned_c(a) &&
        b::is_aligned(bimg) && bimg.strides(1) == bimg.itemsize() &&
        (bimg.strides(0) == a.strides(0) || bimg.strides(0) == -a.strides(0))) {
        array out(initial, shape(a));
        if (detail::compare_images_diff_rows_into(a.data(), bimg.data(), out.mutable_data(),
                                                  b::pixel_type(initial), a.shape(0), a.shape(1),
                                                  bimg.strides(0), b::current_workers()))
            return out;
    }
    if (a.dtype().num() == NPY_HALF && bimg.dtype().num() == NPY_HALF && method != "checkerboard")
        return method == "diff" ? np.attr("abs")(np.attr("subtract")(bimg, a))
                                : np.attr("multiply")(0.5, np.attr("add")(bimg, a));
    a = contiguous(a, a.itemsize() <= 4 ? NPY_FLOAT : NPY_DOUBLE);
    bimg = contiguous(bimg, bimg.itemsize() <= 4 ? NPY_FLOAT : NPY_DOUBLE);
    auto dt = method == "checkerboard" || a.itemsize() >= bimg.itemsize() ? a.dtype() : bimg.dtype();
    array out(dt, shape(a));
    const detail::CompareInput first{a.data(), b::pixel_type(a.dtype())};
    const detail::CompareInput second{bimg.data(), b::pixel_type(bimg.dtype())};
    bool ok;
    {
        nb::gil_scoped_release release;
        ok = detail::compare_images_into(first, second, out.mutable_data(), a.size(), op, grid,
                                         b::current_workers());
    }
    if (!ok && method == "diff")
        return np.attr("abs")(np.attr("subtract")(bimg, a));
    if (!ok && method == "blend")
        return np.attr("multiply")(0.5, np.attr("add")(bimg, a));
    if (!ok) {
        auto rows = np.attr("arange")(grid.rows).attr("reshape")(-1, 1);
        auto cols = np.attr("arange")(grid.columns);
        auto r = np.attr("floor_divide")(rows, std::max<std::size_t>(1, grid.row_step));
        auto c = np.attr("floor_divide")(cols, std::max<std::size_t>(1, grid.column_step));
        auto even = np.attr("equal")(np.attr("remainder")(np.attr("add")(r, c), 2), 0);
        auto covered = np.attr("logical_and")(np.attr("less")(rows, grid.row_step * grid.row_tiles),
                                              np.attr("less")(cols, grid.column_step * grid.column_tiles));
        out = b::as_array(np.attr("where")(np.attr("logical_and")(covered, even), a, bimg));
    }
    if (method == "checkerboard")
        out = b::as_array(out.attr("astype")(initial, "copy"_a = false));
    return out.ndim() ? nb::object(out) : nb::object(out[nb::tuple()]);
}

array label_points(nb::handle coords, nb::handle output_shape) {
    auto p = image_array(coords);
    auto dims = indices(output_shape);
    if (p.ndim() != 2 || !p.shape(1) || dims.size() != std::size_t(p.shape(1)))
        throw nb::value_error("Dimensionality of points should match the output shape");
    auto np = nb::module_::import_("numpy");
    if (nb::bool_(np.attr("any")(np.attr("less")(p, 0))))
        throw nb::value_error("Coordinates should be positive and start from 0");
    auto rounded = b::as_c_array<std::int64_t>(p.dtype().kind() == 'f' ? np.attr("rint")(p) : nb::object(p));
    auto out = b::alloc_c_array<std::uint64_t>(dims);
    std::vector<const std::int64_t*> axes;
    for (Py_ssize_t i = 0; i < p.shape(1); ++i)
        axes.push_back(rounded.size() ? rounded.data() + i : rounded.data());
    std::vector<std::ptrdiff_t> strides(dims.size(), rounded.strides(0));
    std::vector<std::size_t> extents(dims.begin(), dims.end());
    detail::LabelPointsInput spec{axes.data(), strides.data(),          extents.data(),
                                  dims.size(), std::size_t(p.shape(0)), std::size_t(out.size())};
    if (!detail::label_points_into(spec, out.mutable_data(), b::current_workers()))
        throw nb::index_error("point coordinate outside the output shape");
    return out;
}

array map_array(nb::handle input_arr, nb::handle input_vals, nb::handle output_vals, nb::handle output) {
    auto a = image_array(input_arr), keys = image_array(input_vals), values = image_array(output_vals);
    if (a.dtype().kind() != 'i' && a.dtype().kind() != 'u')
        throw nb::type_error("The dtype of an array to be remapped should be integer.");
    if (keys.ndim() != 1 || values.ndim() != 1 || keys.size() != values.size())
        throw nb::value_error("mapping keys and values must be one-dimensional and have equal lengths");
    auto out = output.is_none() ? array(values.dtype(), shape(a)) : nb::cast<array>(output);
    if (!b::shapes_equal(a, out) || !out.writeable())
        throw nb::value_error("out must be writable and match the input shape");
    if (b::has_object(out.dtype()) || (out.itemsize() != 1 && out.itemsize() != 2 && out.itemsize() != 4 &&
                                       out.itemsize() != 8 && out.itemsize() != 16))
        throw nb::type_error("unsupported output dtype");
    b::check_array_storage_with_buffers(out);
    auto flat = b::as_array(out.attr("reshape")(-1));
    if (out.size() && !b::spans_overlap(flat, out))
        throw nb::value_error("out must be contiguous or one-dimensional");
    if (flat.size() > 1 && std::abs(flat.strides(0)) < out.itemsize())
        throw nb::value_error("overlapping map output elements");
    keys = b::as_array(keys.attr("astype")(a.dtype(), "copy"_a = false));
    values = b::as_array(values.attr("astype")(out.dtype(), "copy"_a = false));
    if (a.dtype().num() == NPY_UINT8 && out.dtype().num() == NPY_UINT16 && flat.strides(0) == 2) {
        auto indices = b::as_c_array<std::uint8_t>(a);
        detail::map_array_u8_u16_into({indices.data(), std::size_t(indices.size())},
                                      static_cast<const std::uint8_t*>(keys.data()), keys.strides(0),
                                      values.data(), values.strides(0), keys.size(), flat.mutable_data(),
                                      b::current_workers());
        return out;
    }
    // Snapshot indices and keys as well as values when out aliases a source.
    auto ids = b::as_c_array<std::uint64_t>(a);
    auto words = b::as_c_array<std::uint64_t>(keys);
    if (b::spans_overlap(ids, flat))
        ids = b::as_c_array<std::uint64_t>(b::copy_array(ids));
    if (b::spans_overlap(words, flat))
        words = b::as_c_array<std::uint64_t>(b::copy_array(words));
    detail::MapArrayInput spec{ids.data(),
                               std::size_t(ids.size()),
                               words.data(),
                               values.data(),
                               std::size_t(keys.size()),
                               std::size_t(out.itemsize()),
                               unsigned(a.itemsize() * 8),
                               values.strides(0)};
    detail::map_array_into(spec, {flat.mutable_data(), flat.strides(0)}, b::current_workers());
    return out;
}

array unique_rows(nb::handle ar) {
    auto a = image_array(ar);
    if (a.ndim() != 2)
        throw nb::value_error("unique_rows() only makes sense for 2D arrays");
    if (b::has_object(a.dtype()))
        throw nb::type_error("unique_rows requires a fixed-width dtype");
    if (!a.shape(1))
        throw nb::value_error("cannot view zero-width rows as byte strings");
    a = b::prepare_aligned_c_array(a, true, "unable to prepare rows");
    auto indices = b::alloc_c_array<std::int64_t>({a.shape(0)});
    std::size_t count = 0;
    if (a.itemsize()) {
        count =
            detail::unique_rows_indices({static_cast<const unsigned char*>(a.data()), std::size_t(a.shape(0)),
                                         std::size_t(a.shape(1)) * std::size_t(a.itemsize())},
                                        indices.mutable_data(), b::current_workers());
    }
    return b::as_array(a[indices[nb::slice(count)]]);
}

std::vector<RegularGridSlice> grid_fields(nb::handle ar_shape, double points) {
    auto a = image_array(ar_shape);
    if (a.ndim() != 1)
        throw nb::value_error("ar_shape must be one-dimensional");
    if (a.dtype().num() == NPY_HALF)
        a = contiguous(a, NPY_FLOAT);
    if (!(points > 0))
        throw nb::value_error("n_points must be positive");
    try {
        return regular_grid({a.data(),
                             b::pixel_type(a.dtype(), false),
                             false,
                             !b::is_native_byteorder(a.dtype()),
                             {std::size_t(a.shape(0))},
                             {a.strides(0)}},
                            points, NPY_SIZEOF_INTP);
    } catch (const RegularGridError& error) {
        throw nb::value_error(error.what());
    }
}

nb::tuple grid_slices(nb::handle ar_shape, double points) {
    auto fields = grid_fields(ar_shape, points);
    auto slices = b::sized_tuple(fields.size());
    auto scalar = dtype::of<std::intptr_t>().attr("type");
    for (std::size_t i = 0; i < fields.size(); ++i) {
        auto s = fields[i];
        auto slice = s.kind == RegularGridSliceKind::all
                         ? nb::slice(nb::none(), nb::none(), nb::none())
                         : nb::slice(scalar(s.start), nb::none(), scalar(s.step));
        b::tuple_set_item(slices, i, slice);
    }
    return slices;
}

array regular_seeds(nb::handle ar_shape, double points, const dtype& dt) {
    auto dims = indices(ar_shape);
    auto fields = grid_fields(ar_shape, points);
    using SeedType = detail::RegularSeedsType;
    SeedType type = SeedType::i64;
    auto working = dtype::of<std::int64_t>();
    if (b::is_native_byteorder(dt)) {
        for (auto [number, seed_type] : {std::pair<int, SeedType>{NPY_BOOL, SeedType::boolean},
                                         {NPY_UINT8, SeedType::u8},
                                         {NPY_INT8, SeedType::i8},
                                         {NPY_UINT16, SeedType::u16},
                                         {NPY_INT16, SeedType::i16},
                                         {NPY_UINT32, SeedType::u32},
                                         {NPY_INT32, SeedType::i32},
                                         {NPY_UINT64, SeedType::u64},
                                         {NPY_INT64, SeedType::i64},
                                         {NPY_DOUBLE, SeedType::f64}}) {
            if (dt.num() == number) {
                type = seed_type;
                working = dt;
                break;
            }
        }
    }
    // NumPy's zero allocation keeps untouched pages lazy on sparse grids.
    auto out = b::as_array(nb::module_::import_("numpy").attr("zeros")(dims, "dtype"_a = working));
    std::vector<detail::RegularSeedsAxis> axes;
    std::size_t selected = 1;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        const bool all = fields[i].kind == RegularGridSliceKind::all;
        const auto start = all ? 0 : fields[i].start, step = all ? 1 : fields[i].step;
        if (step <= 0)
            throw nb::value_error("grid step must be positive");
        const std::size_t n = dims[i] > start ? 1 + (dims[i] - 1 - start) / step : 0;
        axes.push_back(
            {std::size_t(start), std::size_t(step), n, std::size_t(out.strides(i) / out.itemsize())});
        selected *= n;
    }
    detail::regular_seeds_assign({axes.data(), axes.size(), selected, std::size_t(out.size())},
                                 out.mutable_data(), type, b::current_workers());
    return b::as_array(out.attr("astype")(dt, "copy"_a = false));
}

array montage(nb::handle arr_in, nb::handle fill, bool rescale, nb::handle grid_shape, Py_ssize_t padding,
              nb::handle channel_axis) {
    auto np = nb::module_::import_("numpy");
    auto a = image_array(arr_in);
    if (channel_axis.is_none())
        a = b::as_array(np.attr("expand_dims")(a, -1));
    else
        a = b::as_array(np.attr("moveaxis")(a, channel_axis, -1));
    if (a.ndim() != 4)
        throw nb::value_error("montage requires a stack of 2-D grayscale or channel images");
    auto side = Py_ssize_t(std::ceil(std::sqrt(double(a.shape(0)))));
    auto tiles = grid_shape.is_none() ? std::vector<Py_ssize_t>{side, side} : indices(grid_shape);
    if (tiles.size() != 2 || tiles[0] < 0 || tiles[1] < 0 || padding < 0 ||
        (a.shape(0) && (!tiles[1] || (a.shape(0) - 1) / tiles[1] >= tiles[0])))
        throw nb::value_error("grid_shape must fit the image stack and padding_width must be nonnegative");
    if (rescale)
        for (Py_ssize_t i = 0; i < a.shape(0); ++i)
            a[i] = rescale_intensity(b::as_array(a[i]), nb::str("image"), nb::str("dtype"));
    auto color = nb::isinstance<nb::str>(fill) && nb::cast<std::string>(fill) == "mean"
                     ? a.attr("mean")("axis"_a = nb::make_tuple(0, 1, 2))
                     : nb::borrow<nb::object>(fill);
    auto colors = b::as_array(np.attr("atleast_1d")(color).attr("astype")(a.dtype()));
    if (colors.size() < a.shape(3))
        throw nb::index_error("one fill value is required per channel");
    if (b::has_object(a.dtype()))
        throw nb::type_error("montage requires a fixed-width dtype");
    auto extent = [padding](Py_ssize_t size, Py_ssize_t n) {
        if (size > PY_SSIZE_T_MAX - padding || (n && size + padding > (PY_SSIZE_T_MAX - padding) / n))
            throw nb::value_error("montage output is too large");
        return (size + padding) * n + padding;
    };
    array out(a.dtype(), {extent(a.shape(1), tiles[0]), extent(a.shape(2), tiles[1]), a.shape(3)});
    detail::MontageInput input{a.data(), {}, {}, std::size_t(a.itemsize())};
    std::copy_n(a.shape(), 4, input.shape);
    std::copy_n(a.strides(), 4, input.strides);
    detail::montage_into(
        input, {std::size_t(tiles[0]), std::size_t(tiles[1]), std::size_t(padding)}, colors.data(),
        {out.mutable_data(), std::size_t(out.shape(0)), std::size_t(out.shape(1))}, b::current_workers());
    return channel_axis.is_none() ? b::as_array(out[nb::make_tuple(nb::ellipsis(), 0)]) : out;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif
void apply_normal_noise_inplace(const double* input, double* noise, std::size_t count,
                                bool speckle, bool clip, double low) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const int workers = count >= detail::parallel_min ? get_num_threads() : 1;
    detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (speckle) {
            if (clip) {
                for (std::size_t i = begin; i < end; ++i) {
                    const double x = input[i];
                    const double product = x * noise[i];
                    double val = x + product;
                    if (val < low) val = low;
                    else if (val > 1.0) val = 1.0;
                    noise[i] = val;
                }
            } else {
                for (std::size_t i = begin; i < end; ++i) {
                    const double x = input[i];
                    const double product = x * noise[i];
                    noise[i] = x + product;
                }
            }
        } else {
            if (clip) {
                for (std::size_t i = begin; i < end; ++i) {
                    double val = input[i] + noise[i];
                    if (val < low) val = low;
                    else if (val > 1.0) val = 1.0;
                    noise[i] = val;
                }
            } else {
                for (std::size_t i = begin; i < end; ++i) {
                    noise[i] = input[i] + noise[i];
                }
            }
        }
    });
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma fp_contract(on)
#endif

nb::object random_noise(const nb::module_& np, const nb::object& default_rng,
                        nb::handle image, nb::str mode, nb::handle rng, bool clip, const nb::kwargs& kwargs) {
    const auto name = nb::cast<std::string>(mode.attr("lower")());
    const bool normal = name == "gaussian" || name == "speckle";
    const bool impulse = name == "salt" || name == "pepper" || name == "s&p";
    if (!normal && !impulse && name != "poisson" && name != "localvar")
        throw nb::value_error("unknown noise mode");
    for (auto item : kwargs) {
        auto key = nb::cast<std::string>(item.first);
        if (!(normal && (key == "mean" || key == "var")) && !(impulse && key == "amount") &&
            !(name == "s&p" && key == "salt_vs_pepper") && !(name == "localvar" && key == "local_vars"))
            throw nb::value_error((key + " keyword not allowed for " + name + " noise").c_str());
    }
    auto number = [&](const char* key, double value) {
        return kwargs.contains(key) ? nb::cast<double>(kwargs[key]) : value;
    };
    auto a = image_array(image);
    const char orig_kind = a.dtype().kind();
    const double low = (a.size() > 0 && (orig_kind == 'u' || orig_kind == 'b'))
                           ? 0.
                           : (nb::cast<double>(a.attr("min")()) < 0 ? -1. : 0.);
    a = b::as_array(convert(a, NPY_NOTYPE, false));
    auto generator = default_rng(rng);
    nb::object result;
    if (name == "poisson") {
        const auto n = nb::len(np.attr("unique")(a));
        const double count = std::exp2(std::ceil(std::log2(double(n))));
        auto maximum = a.attr("max")();
        nb::object positive = a;
        if (low < 0)
            positive = np.attr("divide")(np.attr("add")(a, 1.), np.attr("add")(maximum, 1.));
        result = np.attr("divide")(generator.attr("poisson")(np.attr("multiply")(positive, count)), count);
        if (low < 0)
            result = np.attr("subtract")(np.attr("multiply")(result, np.attr("add")(maximum, 1.)), 1.);
    } else if (name == "localvar") {
        auto variance = kwargs.contains("local_vars") ? b::as_array(kwargs["local_vars"])
                                                      : b::as_array(np.attr("full_like")(a, 0.01));
        if (nb::bool_(np.attr("any")(np.attr("less_equal")(variance, 0))))
            throw nb::value_error("All values of local_vars must be > 0.");
        result = np.attr("add")(a, generator.attr("normal")(0, np.attr("sqrt")(variance)));
    } else if (normal) {
        auto input = b::as_c_array<double>(a);
        auto variance = number("var", 0.01);
        if (variance < 0)
            throw nb::value_error("var must be nonnegative");
        auto noise = b::as_c_array<double>(
            generator.attr("normal")(number("mean", 0.), std::sqrt(variance), a.attr("shape")));
        const std::size_t count = static_cast<std::size_t>(input.size());
        const bool speckle = name == "speckle";
        if (a.ndim() > 0 && b::is_owned_contiguous_root(noise) && noise.writeable() &&
            !b::spans_overlap(input, noise)) {
            if (count) {
                b::optional_gil_release release(count * sizeof(double) >= 65536);
                apply_normal_noise_inplace(input.data(), noise.mutable_data(), count, speckle, clip, low);
            }
            return noise;
        }
        auto out = b::alloc_c_array<double>(shape(a));
        for (std::size_t offset = 0; offset < count;) {
            const auto n = std::min<std::size_t>(524288, count - offset);
            random_noise_normal_into(input.data() + offset, noise.data() + offset,
                                     out.mutable_data() + offset, n, speckle);
            offset += n;
        }
        result = nb::object(out);
    } else {
        auto input = b::as_c_array<double>(a);
        auto out = b::alloc_c_array<double>(shape(a));
        b::array_t<double, array::c_style> flipped, salted;
        const double p = number("amount", 0.05);
        const double q = name == "salt" ? 1. : name == "pepper" ? 0. : number("salt_vs_pepper", 0.5);
        if (!(0 <= p && p <= 1 && 0 <= q && q <= 1))
            throw nb::value_error("noise probabilities must be between 0 and 1");
        if (p > 0 && p < 1)
            flipped = b::as_c_array<double>(generator.attr("random")(a.attr("shape")));
        if (q > 0 && q < 1)
            salted = b::as_c_array<double>(generator.attr("random")(a.attr("shape")));
        // Split only the arithmetic. Each RNG call above consumes exactly the
        // same stream as a full-image draw, including at probability endpoints.
        const std::size_t count = static_cast<std::size_t>(input.size());
        for (std::size_t offset = 0; offset < count;) {
            const auto n = std::min<std::size_t>(524288, count - offset);
            random_noise_impulse_into(input.data() + offset, out.mutable_data() + offset, n,
                                      {flipped ? flipped.data() + offset : nullptr, flipped ? n : 0, p},
                                      {salted ? salted.data() + offset : nullptr, salted ? n : 0, q},
                                      low);
            offset += n;
        }
        result = out.attr("astype")(a.dtype(), "copy"_a = false);
    }
    return clip ? np.attr("clip")(result, low, 1.) : result;
}

} // namespace

void bind_api_util(nb::module_& m) {
    auto sub = m.def_submodule("util");
    nb::list names;
    sub.attr("__file__") = nb::none();
    auto np = nb::module_::import_("numpy");
    nb::object default_rng = np.attr("random").attr("default_rng");
    sub.def("invert", [np](nb::handle image, bool signed_float) { return invert(np, image, signed_float); },
            "image"_a, "signed_float"_a = false);
    names.append("invert");
    for (auto [name, type] : {std::pair<const char*, int>{"img_as_float", NPY_NOTYPE},
                              {"img_as_float32", NPY_FLOAT},
                              {"img_as_float64", NPY_DOUBLE},
                              {"img_as_ubyte", NPY_UINT8},
                              {"img_as_uint", NPY_UINT16},
                              {"img_as_int", NPY_INT16},
                              {"img_as_bool", NPY_BOOL}}) {
        sub.def(
            name, [type](nb::handle image, bool copy) { return convert(image_array(image), type, copy); },
            "image"_a, "force_copy"_a = false);
        names.append(name);
    }
    sub.def(
        "dtype_limits", [](nb::handle image, bool clip) { return limits(image_array(image).dtype(), clip); },
        "image"_a, "clip_negative"_a = false);
    sub.def(
        "view_as_blocks",
        [](const array& arr_in, nb::tuple block_shape) {
            auto input = image_array(arr_in);
            return borrowed_view(input, slimcv::view_as_blocks(view(input), indices(block_shape)));
        },
        "arr_in"_a, "block_shape"_a);
    sub.def(
        "view_as_windows",
        [](const array& arr_in, nb::handle window_shape, nb::handle step) {
            auto input = image_array(arr_in);
            auto window = b::as_array(nb::module_::import_("numpy").attr("asarray")(
                window_shape, "dtype"_a = dtype::of<std::intptr_t>()));
            return borrowed_view(input, slimcv::view_as_windows(view(input), per_axis(window, input.ndim()),
                                                                per_axis(step, input.ndim())));
        },
        "arr_in"_a, "window_shape"_a, "step"_a = 1);
    sub.def("compare_images", &compare_images, "image0"_a, "image1"_a, nb::kw_only(), "method"_a = "diff",
            "n_tiles"_a = nb::make_tuple(8, 8));
    sub.def(
        "crop",
        [](nb::handle ar, nb::handle width, bool copy, const std::string& order) {
            return crop(image_array(ar), width, copy, order);
        },
        "ar"_a, "crop_width"_a, "copy"_a = false, "order"_a = "K");
    sub.def("label_points", &label_points, "coords"_a, "output_shape"_a);
    sub.def("map_array", &map_array, "input_arr"_a, "input_vals"_a, "output_vals"_a, "out"_a = nb::none());
    sub.def("montage", &montage, "arr_in"_a, "fill"_a = "mean", "rescale_intensity"_a = false,
            "grid_shape"_a = nb::none(), "padding_width"_a = 0, nb::kw_only(), "channel_axis"_a = nb::none());
    sub.def("random_noise",
            [np, default_rng](nb::handle image, nb::str mode, nb::handle rng, bool clip, const nb::kwargs& kwargs) {
                return random_noise(np, default_rng, image, mode, rng, clip, kwargs);
            },
            "image"_a, "mode"_a = "gaussian", "rng"_a = nb::none(), "clip"_a = true, "kwargs"_a);
    sub.def("regular_grid", &grid_slices, "ar_shape"_a, "n_points"_a);
    sub.def("regular_seeds", &regular_seeds, "ar_shape"_a, "n_points"_a,
            "dtype"_a = nb::borrow<nb::object>((PyObject*)&PyLong_Type));
    sub.def("slice_along_axes", &slice_axes, "image"_a, "slices"_a, "axes"_a = nb::none(), "copy"_a = false);
    sub.def("unique_rows", &unique_rows, "ar"_a);
    for (auto name : {"dtype_limits", "view_as_blocks", "view_as_windows", "compare_images", "crop",
                      "label_points", "map_array", "montage", "random_noise", "regular_grid", "regular_seeds",
                      "slice_along_axes", "unique_rows"})
        names.append(name);
    bind_exposed_util(sub, names);
    sub.attr("__all__") = names;
}
