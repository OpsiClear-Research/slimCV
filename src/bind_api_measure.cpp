#include "bind_api_common.hpp"

// Polygon, contour and moment conventions follow scikit-image's BSD-3-Clause implementation.
// See third_party/scikit-image-LICENSE.txt.
#include "bind_pixel_type.hpp"
#include "border_index.hpp"
#include "euler_number.hpp"
#include "perimeter.hpp"
#include "perimeter_crofton.hpp"
#include "polygon.hpp"
#include "shannon_entropy.hpp"
#include "spline_detail.hpp"
#include "subdivide_polygon_simd.hpp"
#include "uniform_filter.hpp"
#include "slimcv/approximate_polygon.hpp"
#include "slimcv/pearson.hpp"
#include "slimcv/colocalization.hpp"
#include "../wasm/include/wasm_common_math.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <numbers>
#include <optional>

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace d = slimcv::detail;
using namespace nb::literals;
using nb::object;

void bind_measure_models(nb::module_ &);
void bind_measure_regions(nb::module_ &);

namespace slimcv::bindings {
std::optional<slimcv::detail::PositiveRows> ordinary_positive_rows(const array&);
bool numeric_crofton_counts(const array&, std::ptrdiff_t*, int);
nb::list prepared_contours(const array&, const nb::object&, double, bool, bool);
bool surface_level_in_range(const array_t<float, array::c_style>&, const nb::float_&);
nb::tuple api_marching_mesh(const array&, double, int, bool, const nb::object&, const nb::object&,
                            bool valid_direction, bool compact, bool descent, bool& unit_spacing);
} // namespace slimcv::bindings

namespace slimcv {
std::array<std::uint64_t, 3> coloc_intersection_dense(const void *, const void *, std::size_t, ColocType, ColocType);
std::array<std::uint64_t, 3> coloc_intersection_reverse_rows(const void *, const void *, std::size_t, std::size_t);
std::array<std::uint64_t, 3> coloc_intersection_strided(const ColocView &, const ColocView &, const ColocView *,
                                                        unsigned);
int coloc_contiguous_manders(const void *, const void *, std::size_t, ColocType, ColocReductionPlan, bool,
                             std::array<ColocScalar, 3> &);
int coloc_dense_manders(const ColocView &, const ColocView &, const ColocView *, ColocReductionPlan, bool,
                        std::array<ColocScalar, 3> &);
} // namespace slimcv

namespace {
nb::module_ np() {
    return nb::module_::import_("numpy");
}
nb::module_ core() {
    return nb::module_::import_("slimcv._core");
}
nb::module_ builtins() {
    return nb::module_::import_("builtins");
}
nb::slice all() {
    return {nb::none(), nb::none(), nb::none()};
}
nb::slice reverse() {
    return {nb::none(), nb::none(), nb::int_(-1)};
}
bool truth(nb::handle v) {
    int result = PyObject_IsTrue(v.ptr());
    if (result < 0)
        throw nb::python_error();
    return result != 0;
}
Py_ssize_t index(nb::handle v) {
    auto result = PyNumber_AsSsize_t(v.ptr(), PyExc_OverflowError);
    if (result == -1 && PyErr_Occurred())
        throw nb::python_error();
    return result;
}
object power(nb::handle a, nb::handle exponent) {
    auto value = nb::steal<object>(PyNumber_Power(a.ptr(), exponent.ptr(), Py_None));
    if (!value.is_valid())
        throw nb::python_error();
    return value;
}
void check(nb::handle value) {
    if (PyArray_Check(value.ptr()))
        b::check_array_storage_with_buffers(nb::borrow<b::array>(value));
}
b::array array(nb::handle value) {
    auto a = b::as_array(value);
    check(a);
    return a;
}
object memoryview_array(nb::handle value) {
    auto mv = nb::steal<object>(PyMemoryView_FromObject(value.ptr()));
    if (!mv.is_valid())
        throw nb::python_error();
    auto view = nb::steal<object>(PyArray_FromAny(mv.ptr(), nullptr, 0, 0, 0, nullptr));
    if (!view.is_valid())
        throw nb::python_error();
    return view;
}
object not_implemented(const char *msg) {
    PyErr_SetString(PyExc_NotImplementedError, msg);
    throw nb::python_error();
}

object label(object input, object background, bool return_num, object connectivity) {
    auto a = array(input);
    const bool boolean = a.dtype().kind() == 'b';
    const int rank = int(a.ndim());
    const auto conn = connectivity.is_none() ? rank : index(connectivity);
    if (!boolean && (rank < 1 || rank > 4))
        return not_implemented(
            ("Only images of dimension 1-4 are supported, got a " + std::to_string(rank) + "D one")
                .c_str());
    if (conn < 1 || conn > rank)
        throw nb::value_error(("Connectivity for " + std::to_string(rank) + "D image should be in [1, ..., " +
                               std::to_string(rank) + "]. Got " + std::to_string(conn) + ".")
                                  .c_str());
    auto output_type =
        boolean && a.size() < INT32_MAX - 1 ? b::dtype::of<int32_t>() : b::dtype::of<Py_ssize_t>();
    object key = boolean                ? object(nb::int_(background.equal(nb::int_(1)) ? 1 : 0))
                 : background.is_none() ? object(nb::int_(0))
                                        : core().attr("components_background")(background);
    // scikit-image historically numbers (H, W, 1) integer images after
    // swapping axes 0 and 2. New ranks use the original logical C order.
    const bool legacy_order = !boolean && rank == 3 && a.shape(2) == 1 && a.shape(0) > 1 && a.shape(1) > 1;
    if (legacy_order)
        a = nb::cast<b::array>(a.attr("swapaxes")(0, 2));
    auto backend = core();
    object result = backend.attr("components_label_dense")(a, key, conn, output_type);
    if (result.is_none()) {
        object prepared;
        if (boolean)
            prepared = backend.attr("components_prepare_bool")(a);
        else if (a.dtype().kind() == 'i' || a.dtype().kind() == 'u')
            prepared = backend.attr("components_prepare_index")(a)[0];
        else
            prepared = np().attr("require")(a.attr("astype")(np().attr("intp"), "copy"_a = false),
                                            np().attr("intp"), nb::make_tuple("C", "A"));
        result = backend.attr("components_label")(prepared, key, conn, boolean, output_type);
    }
    if (legacy_order)
        result = nb::make_tuple(result[0].attr("swapaxes")(0, 2), result[1]);
    return return_num ? result : object(result[0]);
}

object shannon_entropy(object image, object base) {
    auto a = array(image);
    std::vector<std::ptrdiff_t> counts;
    const auto kind = a.dtype().kind();
    const int workers = b::current_workers();
    if (kind == 'b' || kind == 'i' || kind == 'u' || (kind == 'f' && a.dtype().char_() != 'g')) {
        object dt =
            a.dtype().char_() == 'e' ? object(b::dtype::of<float>()) : a.dtype().attr("newbyteorder")("=");
        auto data = b::as_array(np().attr("require")(a, dt, nb::make_tuple("C", "A")));
        check(data);
        const auto type = b::pixel_type(data.dtype());
        const auto *pixels = data.data();
        const auto size = data.size();
        nb::gil_scoped_release release;
        counts = d::shannon_sorted_counts(pixels, size, type, workers);
    } else {
        // Preserve NumPy's ordering for structured, text and object symbols.
        auto sorted = np().attr("sort")(a.attr("ravel")());
        object previous;
        for (nb::handle item : sorted) {
            bool equal = previous.is_valid() && previous.equal(item);
            if (!equal && previous.is_valid() && (kind == 'c' || kind == 'f' || kind == 'M' || kind == 'm'))
                equal = truth(np().attr("isnan")(previous)) && truth(np().attr("isnan")(item));
            if (equal)
                ++counts.back();
            else
                counts.push_back(1);
            previous = nb::borrow<object>(item);
        }
    }
    if (!base.is_none() && base <= nb::int_(0))
        throw nb::value_error("`base` must be a positive number or `None`.");
    const double entropy = d::shannon_entropy_counts(counts.data(), counts.size(), workers);
    auto result = np().attr("float64")(entropy);
    return base.is_none() ? result : result / nb::float_(std::log(nb::cast<double>(base)));
}

object points_in_poly(object points, object verts) {
    auto p = array(points), v = array(verts);
    if (b::is_exact_ndarray(p) && b::is_exact_ndarray(v) && p.ndim() == 2 && v.ndim() == 2 &&
        p.shape(1) >= 2 && v.shape(1) >= 2 && p.dtype().num() == NPY_DOUBLE &&
        v.dtype().num() == NPY_DOUBLE && (p.flags() & NPY_ARRAY_ALIGNED) &&
        (v.flags() & NPY_ARRAY_ALIGNED) && b::is_native_byteorder(p.dtype()) &&
        b::is_native_byteorder(v.dtype())) {
        const Py_ssize_t count = p.shape(0), verts_n = v.shape(0);
        if (verts_n == 0 && count != 0)
            throw nb::value_error("polygon vertices must be nonempty for nonempty work");

        auto copy_cols = [](const b::array &src, Py_ssize_t rows, double *x_out, double *y_out) {
            if (rows <= 0)
                return;
            const Py_ssize_t s0 = src.strides(0), s1 = src.strides(1);
            if (s0 == Py_ssize_t(2 * sizeof(double)) && s1 == Py_ssize_t(sizeof(double))) {
                const auto *d = static_cast<const double *>(src.data());
                for (Py_ssize_t i = 0; i < rows; ++i) {
                    x_out[i] = d[2 * i];
                    y_out[i] = d[2 * i + 1];
                }
            } else {
                const auto *bytes = static_cast<const char *>(src.data());
                for (Py_ssize_t i = 0; i < rows; ++i) {
                    x_out[i] = *reinterpret_cast<const double *>(bytes + i * s0);
                    y_out[i] = *reinterpret_cast<const double *>(bytes + i * s0 + s1);
                }
            }
        };

        double px_stack[512], py_stack[512], vx_stack[64], vy_stack[64];
        std::vector<double> px_heap, py_heap, vx_heap, vy_heap;
        double *px = px_stack, *py = py_stack, *vx = vx_stack, *vy = vy_stack;
        if (count > 512) {
            px_heap.resize(std::size_t(count));
            py_heap.resize(std::size_t(count));
            px = px_heap.data();
            py = py_heap.data();
        }
        if (verts_n > 64) {
            vx_heap.resize(std::size_t(verts_n));
            vy_heap.resize(std::size_t(verts_n));
            vx = vx_heap.data();
            vy = vy_heap.data();
        }
        copy_cols(p, count, px, py);
        copy_cols(v, verts_n, vx, vy);

        b::array_t<bool> output(count);
        if (count > 0) {
            const int workers = b::current_workers();
            const d::PolygonView poly{vx, vy, std::size_t(verts_n)};
            auto *out = reinterpret_cast<std::uint8_t *>(output.mutable_data());
            if (workers > 1 || std::size_t(count) * std::size_t(verts_n) >= 4096) {
                nb::gil_scoped_release release;
                d::points_in_poly(poly, px, py, std::size_t(count), out, workers);
            } else {
                d::points_in_poly(poly, px, py, std::size_t(count), out, workers);
            }
        }
        return memoryview_array(output);
    }
    auto column = [](const b::array &a, int i) {
        return a[nb::make_tuple(all(), i)].attr("astype")("float64");
    };
    return memoryview_array(core().attr("points_in_poly")(column(p, 0), column(p, 1), column(v, 0),
                                                          column(v, 1), b::current_workers()));
}

object grid_points_in_poly(object shape, object verts, object binarize) {
    auto v = array(verts);
    auto x = v[nb::make_tuple(all(), 0)].attr("astype")("float64");
    auto y = v[nb::make_tuple(all(), 1)].attr("astype")("float64");
    if ((PyTuple_Check(shape.ptr()) || PyList_Check(shape.ptr())) && nb::len(shape) < 2)
        throw nb::value_error("polygon grid shape requires at least two dimensions");
    auto rows = index(shape[0]);
    auto cols = index(shape[1]);
    auto output = core().attr("grid_points_in_poly")(x, y, rows, cols, b::current_workers());
    return truth(binarize) ? output.attr("astype")("bool") : output;
}

object block_reduce(object image, object block_size, object func, object cval, object kwargs) {
    const int rank = nb::cast<int>(image.attr("ndim"));
    if (truth(np().attr("isscalar")(block_size)))
        block_size = nb::make_tuple(block_size) * nb::int_(rank);
    if (int(nb::len(block_size)) != rank)
        throw nb::value_error("`block_size` must be a scalar or have the same length as `image.shape`");
    nb::list padding, shape, strides, axes;
    bool needs_pad = false;
    for (int i = 0; i < rank; ++i) {
        object width = block_size[i], dim = image.attr("shape")[i];
        if (width < nb::int_(1))
            throw nb::value_error(
                "Down-sampling factors must be >= 1. Use `skimage.transform.resize` to up-sample an image.");
        auto remainder = dim % width;
        object pad = truth(remainder) ? width - remainder : object(nb::int_(0));
        needs_pad |= truth(pad);
        padding.append(nb::make_tuple(0, pad));
    }
    check(image);
    if (needs_pad)
        image = np().attr("pad")(image, padding, "constant", "constant_values"_a = cval);
    if (!PyTuple_Check(block_size.ptr()))
        throw nb::type_error("block needs to be a tuple");
    if (kwargs.is_none())
        kwargs = nb::dict();
    for (auto width : block_size)
        index(width);
    if (func.is(np().attr("sum")) && !nb::len(kwargs) && b::is_exact_ndarray(image) &&
        !truth(np().attr("iscomplexobj")(cval))) {
        auto result = core().attr("block_reduce_sum")(image, block_size);
        if (!result.is_none())
            return rank ? result : object(result[nb::tuple()]);
    }
    for (int i = 0; i < rank; ++i) {
        auto width = index(block_size[i]);
        shape.append(index(image.attr("shape")[i]) / width);
        strides.append(image.attr("strides")[i] * nb::int_(width));
        axes.append(rank + i);
    }
    for (int i = 0; i < rank; ++i) {
        shape.append(block_size[i]);
        strides.append(image.attr("strides")[i]);
    }
    auto blocked = np().attr("lib")
                       .attr("stride_tricks")
                       .attr("as_strided")(image, nb::tuple(shape), nb::tuple(strides));
    return func(blocked, "axis"_a = nb::tuple(axes), **kwargs);
}

object mesh_surface_area(object verts, object faces) {
    check(verts);
    check(faces);
    const int profile = PyArray_GetNDArrayCVersion() >= 0x02000000 ? 2 : 1;
    bool indexed = false;
    if (b::is_exact_ndarray(verts) && b::is_exact_ndarray(faces)) {
        const auto v = nb::borrow<b::array>(verts), f = nb::borrow<b::array>(faces);
        if (v.ndim() == 2 && v.shape(1) == 3 && b::is_aligned_c(v) && b::is_native_byteorder(v) &&
            (v.dtype().num() == NPY_FLOAT || v.dtype().num() == NPY_DOUBLE) &&
            f.ndim() == 2 && f.shape(1) >= 3 && PyTypeNum_ISINTEGER(f.dtype().num())) {
            indexed = true;
            auto sum = core().attr("mesh_surface_area_indexed")(v, f, profile, np().attr("getbufsize")(),
                                                                 b::current_workers());
            if (!sum.is_none()) return sum / nb::float_(2.);
        }
    }
    object triangles = verts[faces];
    // An indexed refusal replays NumPy indexing and floating operations in
    // source order; retrying the same refused face arithmetic would be redundant.
    if (!indexed && b::is_exact_ndarray(triangles)) {
        auto t = nb::borrow<b::array>(triangles);
        if (t.ndim() == 3 && t.shape(1) >= 3 && t.shape(2) == 3 && std::strchr("fd", t.dtype().char_())) {
            object native = np().attr("ascontiguousarray")(t, t.dtype().attr("newbyteorder")("="));
            auto sum = core().attr("mesh_surface_area")(native, profile, np().attr("getbufsize")(),
                                                         b::current_workers());
            if (!sum.is_none())
                return sum / nb::float_(2.);
        }
    }
    auto a = triangles[nb::make_tuple(all(), 0, all())] - triangles[nb::make_tuple(all(), 1, all())];
    auto bvec = triangles[nb::make_tuple(all(), 0, all())] - triangles[nb::make_tuple(all(), 2, all())];
    auto cross = np().attr("cross")(a, bvec);
    return power(power(cross, nb::int_(2)).attr("sum")("axis"_a = 1), nb::float_(0.5)).attr("sum")() /
           nb::float_(2.);
}

object float_type(const b::dtype &dtype) {
    if (dtype.kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    return dtype.char_() == 'e' || dtype.char_() == 'f' ? np().attr("float32") : np().attr("float64");
}
nb::tuple zeros_index(int ndim) {
    return nb::tuple(nb::make_tuple(0) * nb::int_(ndim));
}
object indices(const std::vector<int> &lengths) {
    nb::list ranges;
    for (int length : lengths)
        ranges.append(builtins().attr("range")(length));
    return nb::module_::import_("itertools").attr("product")(*nb::tuple(ranges));
}

void matmul_status(int flags) {
    if (!flags)
        return;
    auto settings = np().attr("geterr")(), handler = np().attr("geterrcall")();
    struct Flag {
        int bit;
        const char *key, *message;
    };
    for (auto flag : {Flag{1, "divide", "divide by zero"},
                      {2, "over", "overflow"},
                      {4, "under", "underflow"},
                      {8, "invalid", "invalid value"}}) {
        if (!(flags & flag.bit))
            continue;
        auto action = nb::cast<std::string>(settings[flag.key]);
        std::string msg = std::string(flag.message) + " encountered in matmul";
        if (action == "raise") {
            PyErr_SetString(PyExc_FloatingPointError, msg.c_str());
            throw nb::python_error();
        }
        if (action == "warn" && PyErr_WarnEx(PyExc_RuntimeWarning, msg.c_str(), 1) < 0)
            throw nb::python_error();
        if (action == "call")
            handler(flag.message, flags);
        if (action == "log")
            handler.attr("write")("Warning: " + msg + "\n");
        if (action == "print")
            PySys_WriteStderr("Warning: %s\n", msg.c_str());
    }
}

object project_moments(object image, object center, object order, object spacing) {
    int ndim = nb::cast<int>(image.attr("ndim"));
    auto dtype = float_type(nb::borrow<b::dtype>(image.attr("dtype")));
    if (spacing.is_none())
        spacing = np().attr("ones")(ndim, dtype);
    object calc = image.attr("astype")(dtype, "copy"_a = false);
    auto orders = np().attr("arange")(order + nb::int_(1), "dtype"_a = dtype);
    for (int axis = 0; axis < ndim; ++axis) {
        object delta = np().attr("arange")(image.attr("shape")[axis], "dtype"_a = dtype);
        check(spacing);
        delta = delta * spacing[axis];
        check(center);
        delta = delta - center[axis];
        object powers = power(delta[nb::make_tuple(all(), nb::none())], orders);
        auto common = np().attr("result_type")(calc, powers);
        calc = calc.attr("astype")(common, "copy"_a = false);
        powers = powers.attr("astype")(common, "copy"_a = false);
        auto projected = core().attr("moments_project")(calc, powers, axis, b::current_workers());
        matmul_status(nb::cast<int>(projected[1]));
        calc = projected[0];
        auto front = np().attr("moveaxis")(calc, axis, 0);
        calc = np().attr("moveaxis")(np().attr("ascontiguousarray")(front), 0, axis);
    }
    return calc;
}

object raw_moments(object image, int order, object spacing) {
    check(image);
    return project_moments(image, zeros_index(nb::cast<int>(image.attr("ndim"))), nb::int_(order), spacing);
}

object centroid_from_raw(const object &raw, int ndim) {
    auto first = nb::tuple(np().attr("eye")(ndim, "dtype"_a = "intp"));
    return raw[first] / raw[zeros_index(ndim)];
}

// Low orders use the source's cancellation-resistant analytical expressions.
object low_order_central(object m, int ndim, int order);

object central_moments(object image, object center, int order, object spacing) {
    check(image);
    if (!center.is_none())
        return project_moments(image, center, nb::int_(order), spacing);
    auto raw = raw_moments(image, order, spacing);
    int ndim = nb::cast<int>(image.attr("ndim"));
    if ((ndim == 2 || ndim == 3) && order < 4)
        return low_order_central(raw, ndim, order);
    auto result = np().attr("zeros_like")(raw);
    auto centers = centroid_from_raw(raw, ndim);
    auto comb = nb::module_::import_("math").attr("comb");
    for (auto powers : indices(std::vector<int>(ndim, order + 1))) {
        auto exponent = nb::cast<std::vector<int>>(powers);
        if (std::accumulate(exponent.begin(), exponent.end(), 0) > order)
            continue;
        std::vector<int> limits = exponent;
        for (auto &v : limits)
            ++v;
        for (auto idx : indices(limits)) {
            object term = raw[idx];
            for (int i = 0; i < ndim; ++i) {
                auto e = nb::int_(exponent[i]);
                term = term * comb(e, idx[i]) * power(-centers[i], e - idx[i]);
            }
            result[powers] = result[powers] + term;
        }
    }
    return result;
}

object coords_moments(object coords, object center, int order) {
    if (PyTuple_Check(coords.ptr()))
        coords = np().attr("stack")(coords, "axis"_a = -1);
    auto a = array(coords);
    if (!a.size())
        throw nb::value_error("The parameter `image` cannot be an empty array");
    if (a.ndim() != 2)
        throw nb::value_error("The parameter `image` must be a 2-dimensional array");
    int ndim = int(a.shape(1));
    auto dtype = float_type(nb::borrow<b::dtype>(coords.attr("dtype")));
    if (center.is_none())
        center = np().attr("mean")(coords, "axis"_a = 0, "dtype"_a = "float64");
    auto centered = coords.attr("astype")(dtype, "copy"_a = false) - center;
    nb::list monomials;
    for (int p = 0; p <= order; ++p)
        monomials.append(power(centered, nb::int_(p)));
    auto powers = np().attr("stack")(monomials, "axis"_a = -1);
    auto kind = nb::borrow<b::array>(powers).dtype().kind();
    if (kind == 'f' && order > 0) {
        auto result = core().attr("moments_coords_reduce")(np().attr("ascontiguousarray")(powers),
                                                           b::current_workers());
        if (!result.is_none())
            return result;
    }
    powers = powers.attr("reshape")(powers.attr("shape") + nb::make_tuple(1) * nb::int_(ndim - 1));
    object product = nb::int_(1);
    for (int i = 0; i < ndim; ++i)
        product = product * np().attr("moveaxis")(powers[nb::make_tuple(all(), i)], 1, 1 + i);
    return np().attr("sum")(product, "axis"_a = 0);
}

object normalized(object mu, int order, object spacing) {
    check(mu);
    int ndim = nb::cast<int>(mu.attr("ndim"));
    if (b::is_exact_ndarray(mu) && order == 3 && spacing.is_none()) {
        const auto a = nb::borrow<b::array>(mu);
        if (ndim == 2 && a.shape(0) == 4 && a.shape(1) == 4 && std::strchr("fd", a.dtype().char_()) &&
            b::is_native_byteorder(a.dtype()) && !b::has_metadata(a.dtype()) && b::is_aligned(a) &&
            (a.flags() & (NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS))) {
            auto batch = core().attr("moments_normalize")(a, a.dtype().char_() == 'f' &&
                                                                 PyArray_GetNDArrayCVersion() >= 0x02000000);
            if (!batch.is_none())
                return batch;
        }
    }
    for (auto n : mu.attr("shape"))
        if (index(n) <= order)
            throw nb::value_error("Shape of image moments must be >= `order`");
    if (spacing.is_none())
        spacing = np().attr("ones")(ndim);
    auto output = np().attr("zeros_like")(mu);
    object mass = mu.attr("ravel")()[0];
    object scale = builtins().attr("min")(spacing);
    for (auto key : indices(std::vector<int>(ndim, order + 1))) {
        int degree = 0;
        for (auto p : key)
            degree += nb::cast<int>(p);
        if (degree < 2)
            output[key] = std::numeric_limits<double>::quiet_NaN();
        else {
            auto first = mu[key] / power(scale, nb::int_(degree));
            output[key] = first / power(mass, nb::float_(double(degree) / ndim + 1));
        }
    }
    return output;
}

object hu(object nu) {
    check(nu);
    auto dtype = nu.attr("dtype").equal(b::dtype::of<float>()) ? "float32" : "float64";
    return memoryview_array(core().attr("moments_hu")(nu.attr("astype")(dtype, "copy"_a = false)));
}

object inertia_tensor(object image, object mu, object spacing) {
    if (mu.is_none())
        mu = central_moments(image, nb::none(), 2, spacing);
    check(mu);
    const auto ndim = nb::cast<int>(image.attr("ndim"));
    object mass = mu[zeros_index(ndim)];
    auto result = np().attr("zeros")(nb::make_tuple(ndim, ndim), mu.attr("dtype"));
    auto corners = nb::tuple(nb::int_(2) * np().attr("eye")(ndim, "dtype"_a = "intp"));
    object diag = mu[corners];
    object total = np().attr("sum")(diag);
    result[np().attr("diag_indices")(ndim)] = (total - diag) / mass;
    std::vector<int> idx(ndim, 0);
    for (int i = 0; i < ndim; ++i) {
        idx[i] = 1;
        for (int j = i + 1; j < ndim; ++j) {
            idx[j] = 1;
            auto key = nb::tuple(nb::cast(idx));
            result[nb::make_tuple(i, j)] = -mu[key] / mass;
            result[nb::make_tuple(j, i)] = -mu[key] / mass;
            idx[j] = 0;
        }
        idx[i] = 0;
    }
    return result;
}
object eigvals(object image, object mu, object tensor, object spacing) {
    if (tensor.is_none())
        tensor = inertia_tensor(image, mu, spacing);
    check(tensor);
    object values = nb::none();
    if (b::is_exact_ndarray(tensor))
        values = core().attr("inertia_eigvals")(tensor);
    if (values.is_none())
        values = np().attr("linalg").attr("eigvalsh")(tensor);
    np().attr("clip")(values, 0, nb::none(), "out"_a = values);
    return builtins().attr("sorted")(values, "reverse"_a = true);
}

object low_order_central(object m, int ndim, int order) {
    object dtype = m.attr("dtype");
    m = m.attr("astype")("float64", "copy"_a = false);
    auto result = np().attr("zeros_like")(m);
    if (ndim == 2) {
        object cx = (m[nb::make_tuple(1, 0)] / m[nb::make_tuple(0, 0)]);
        object cy = (m[nb::make_tuple(0, 1)] / m[nb::make_tuple(0, 0)]);
        result[nb::make_tuple(0, 0)] = m[nb::make_tuple(0, 0)];
        if (order > 1) {
            result[nb::make_tuple(1, 1)] = (m[nb::make_tuple(1, 1)] - (cx * m[nb::make_tuple(0, 1)]));
            result[nb::make_tuple(2, 0)] = (m[nb::make_tuple(2, 0)] - (cx * m[nb::make_tuple(1, 0)]));
            result[nb::make_tuple(0, 2)] = (m[nb::make_tuple(0, 2)] - (cy * m[nb::make_tuple(0, 1)]));
        }
        if (order > 2) {
            result[nb::make_tuple(2, 1)] =
                ((((m[nb::make_tuple(2, 1)] - ((nb::int_(2) * cx) * m[nb::make_tuple(1, 1)])) -
                   (cy * m[nb::make_tuple(2, 0)])) +
                  (power(cx, nb::int_(2)) * m[nb::make_tuple(0, 1)])) +
                 ((cy * cx) * m[nb::make_tuple(1, 0)]));
            result[nb::make_tuple(1, 2)] =
                (((m[nb::make_tuple(1, 2)] - ((nb::int_(2) * cy) * m[nb::make_tuple(1, 1)])) -
                  (cx * m[nb::make_tuple(0, 2)])) +
                 (((nb::int_(2) * cy) * cx) * m[nb::make_tuple(0, 1)]));
            result[nb::make_tuple(3, 0)] =
                ((m[nb::make_tuple(3, 0)] - ((nb::int_(3) * cx) * m[nb::make_tuple(2, 0)])) +
                 ((nb::int_(2) * power(cx, nb::int_(2))) * m[nb::make_tuple(1, 0)]));
            result[nb::make_tuple(0, 3)] =
                ((m[nb::make_tuple(0, 3)] - ((nb::int_(3) * cy) * m[nb::make_tuple(0, 2)])) +
                 ((nb::int_(2) * power(cy, nb::int_(2))) * m[nb::make_tuple(0, 1)]));
        }
    } else {
        object cx = (m[nb::make_tuple(1, 0, 0)] / m[nb::make_tuple(0, 0, 0)]);
        object cy = (m[nb::make_tuple(0, 1, 0)] / m[nb::make_tuple(0, 0, 0)]);
        object cz = (m[nb::make_tuple(0, 0, 1)] / m[nb::make_tuple(0, 0, 0)]);
        result[nb::make_tuple(0, 0, 0)] = m[nb::make_tuple(0, 0, 0)];
        if (order > 1) {
            result[nb::make_tuple(0, 0, 2)] =
                ((-cz * m[nb::make_tuple(0, 0, 1)]) + m[nb::make_tuple(0, 0, 2)]);
            result[nb::make_tuple(0, 1, 1)] =
                ((-cy * m[nb::make_tuple(0, 0, 1)]) + m[nb::make_tuple(0, 1, 1)]);
            result[nb::make_tuple(0, 2, 0)] =
                ((-cy * m[nb::make_tuple(0, 1, 0)]) + m[nb::make_tuple(0, 2, 0)]);
            result[nb::make_tuple(1, 0, 1)] =
                ((-cx * m[nb::make_tuple(0, 0, 1)]) + m[nb::make_tuple(1, 0, 1)]);
            result[nb::make_tuple(1, 1, 0)] =
                ((-cx * m[nb::make_tuple(0, 1, 0)]) + m[nb::make_tuple(1, 1, 0)]);
            result[nb::make_tuple(2, 0, 0)] =
                ((-cx * m[nb::make_tuple(1, 0, 0)]) + m[nb::make_tuple(2, 0, 0)]);
        }
        if (order > 2) {
            result[nb::make_tuple(0, 0, 3)] =
                ((((nb::int_(2) * power(cz, nb::int_(2))) * m[nb::make_tuple(0, 0, 1)]) -
                  ((nb::int_(3) * cz) * m[nb::make_tuple(0, 0, 2)])) +
                 m[nb::make_tuple(0, 0, 3)]);
            result[nb::make_tuple(0, 1, 2)] =
                (((-cy * m[nb::make_tuple(0, 0, 2)]) +
                  ((nb::int_(2) * cz) * ((cy * m[nb::make_tuple(0, 0, 1)]) - m[nb::make_tuple(0, 1, 1)]))) +
                 m[nb::make_tuple(0, 1, 2)]);
            result[nb::make_tuple(0, 2, 1)] =
                ((((power(cy, nb::int_(2)) * m[nb::make_tuple(0, 0, 1)]) -
                   ((nb::int_(2) * cy) * m[nb::make_tuple(0, 1, 1)])) +
                  (cz * ((cy * m[nb::make_tuple(0, 1, 0)]) - m[nb::make_tuple(0, 2, 0)]))) +
                 m[nb::make_tuple(0, 2, 1)]);
            result[nb::make_tuple(0, 3, 0)] =
                ((((nb::int_(2) * power(cy, nb::int_(2))) * m[nb::make_tuple(0, 1, 0)]) -
                  ((nb::int_(3) * cy) * m[nb::make_tuple(0, 2, 0)])) +
                 m[nb::make_tuple(0, 3, 0)]);
            result[nb::make_tuple(1, 0, 2)] =
                (((-cx * m[nb::make_tuple(0, 0, 2)]) +
                  ((nb::int_(2) * cz) * ((cx * m[nb::make_tuple(0, 0, 1)]) - m[nb::make_tuple(1, 0, 1)]))) +
                 m[nb::make_tuple(1, 0, 2)]);
            result[nb::make_tuple(1, 1, 1)] =
                ((((-cx * m[nb::make_tuple(0, 1, 1)]) +
                   (cy * ((cx * m[nb::make_tuple(0, 0, 1)]) - m[nb::make_tuple(1, 0, 1)]))) +
                  (cz * ((cx * m[nb::make_tuple(0, 1, 0)]) - m[nb::make_tuple(1, 1, 0)]))) +
                 m[nb::make_tuple(1, 1, 1)]);
            result[nb::make_tuple(1, 2, 0)] =
                (((-cx * m[nb::make_tuple(0, 2, 0)]) -
                  ((nb::int_(2) * cy) * ((-cx * m[nb::make_tuple(0, 1, 0)]) + m[nb::make_tuple(1, 1, 0)]))) +
                 m[nb::make_tuple(1, 2, 0)]);
            result[nb::make_tuple(2, 0, 1)] =
                ((((power(cx, nb::int_(2)) * m[nb::make_tuple(0, 0, 1)]) -
                   ((nb::int_(2) * cx) * m[nb::make_tuple(1, 0, 1)])) +
                  (cz * ((cx * m[nb::make_tuple(1, 0, 0)]) - m[nb::make_tuple(2, 0, 0)]))) +
                 m[nb::make_tuple(2, 0, 1)]);
            result[nb::make_tuple(2, 1, 0)] =
                ((((power(cx, nb::int_(2)) * m[nb::make_tuple(0, 1, 0)]) -
                   ((nb::int_(2) * cx) * m[nb::make_tuple(1, 1, 0)])) +
                  (cy * ((cx * m[nb::make_tuple(1, 0, 0)]) - m[nb::make_tuple(2, 0, 0)]))) +
                 m[nb::make_tuple(2, 1, 0)]);
            result[nb::make_tuple(3, 0, 0)] =
                ((((nb::int_(2) * power(cx, nb::int_(2))) * m[nb::make_tuple(1, 0, 0)]) -
                  ((nb::int_(3) * cx) * m[nb::make_tuple(2, 0, 0)])) +
                 m[nb::make_tuple(3, 0, 0)]);
        }
    }
    return result.attr("astype")(dtype, "copy"_a = false);
}
constexpr std::int8_t coefs2d_4[16] = {0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0};
constexpr std::int8_t coefs2d_8[16] = {0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0};
constexpr std::int8_t coefs3d_26[256] = {
    0,  1,  1,  0,  1,  0,  -2, -1, 1,  -2, 0,  -1, 0,  -1, -1, 0,  1,  0,  -2, -1, -2, -1, -1, -2, -6, -3,
    -3, -2, -3, -2, 0,  -1, 1,  -2, 0,  -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0,  -2, -1, 0,  -1, -1, 0,
    -3, -2, 0,  -1, -3, 0,  -2, -1, 0,  1,  1,  0,  1,  -2, -6, -3, 0,  -1, -3, -2, -2, -1, -3, 0,  -1, -2,
    -2, -1, 0,  -1, -3, -2, -1, 0,  0,  -1, -3, 0,  0,  1,  -2, -1, 1,  0,  -2, -1, -3, 0,  -3, 0,  0,  1,
    -1, 4,  0,  3,  0,  3,  1,  2,  -1, -2, -2, -1, -2, -1, 1,  0,  0,  3,  1,  2,  1,  2,  2,  1,  1,  -6,
    -2, -3, -2, -3, -1, 0,  0,  -3, -1, -2, -1, -2, -2, -1, -2, -3, -1, 0,  -1, 0,  4,  3,  -3, 0,  0,  1,
    0,  1,  3,  2,  0,  -3, -1, -2, -3, 0,  0,  1,  -1, 0,  0,  -1, -2, 1,  -1, 0,  -1, -2, -2, -1, 0,  1,
    3,  2,  -2, 1,  -1, 0,  1,  2,  2,  1,  0,  -3, -3, 0,  -1, -2, 0,  1,  -1, 0,  -2, 1,  0,  -1, -1, 0,
    -1, -2, 0,  1,  -2, -1, 3,  2,  -2, 1,  1,  2,  -1, 0,  2,  1,  -1, 0,  -2, 1,  -2, 1,  1,  2,  -2, 3,
    -1, 2,  -1, 2,  0,  1,  0,  -1, -1, 0,  -1, 0,  2,  1,  -1, 2,  0,  1,  0,  1,  1,  0};

constexpr auto coefs3d_6 = [] {
    std::array<std::int8_t, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = coefs3d_26[255 - i];
    return table;
}();

bool narrow_euler_connectivity(const object& conn, bool volume) {
    if (volume && conn.equal(nb::int_(2)))
        not_implemented("For 3D images, Euler number is implemented for connectivities 1 and 3 only");
    return conn.equal(nb::int_(1));
}

object euler_scalar(std::int64_t result, bool volume) {
    return volume ? object(nb::int_(result)) : np().attr("intp")(result);
}

object euler(object image, object connectivity) {
    check(image);
    if (b::is_exact_ndarray(image)) {
        const auto a = nb::borrow<b::array>(image);
        const auto n = a.ndim();
        if (n == 2 || n == 3) {
            if (const auto pixels = b::ordinary_positive_rows(a)) {
                const bool volume = n == 3;
                const auto* narrow = volume ? coefs3d_6.data() : coefs2d_4;
                const auto* wide = volume ? coefs3d_26 : coefs2d_8;
                // Exact builtin integers cannot run comparison callbacks. For
                // any other selector, take both sums before it can mutate image.
                const bool known = connectivity.is_none() || PyLong_CheckExact(connectivity.ptr()) ||
                                   PyBool_Check(connectivity.ptr());
                const bool first = known && !connectivity.is_none() && narrow_euler_connectivity(connectivity, volume);
                const auto* lut = first ? narrow : wide;
                const std::array<std::size_t, 3> shape{volume ? static_cast<std::size_t>(a.shape(0)) : 1,
                    static_cast<std::size_t>(a.shape(n - 2)), static_cast<std::size_t>(a.shape(n - 1))};
                const auto workers = b::current_workers();
                std::array<d::EulerSum, 2> totals;
                const void* data = a.data();
                const bool fortran = !b::is_c_contiguous(a);
                {
                    nb::gil_scoped_release release;
                    totals = d::euler_sums(data, *pixels, shape, volume, fortran, lut, known ? nullptr : narrow, workers);
                }
                const auto& sum = totals[!known && narrow_euler_connectivity(connectivity, volume) ? 1 : 0];
                if (sum.magnitude > d::euler_budget)
                    throw std::overflow_error("Euler characteristic exceeds integer range");
                return euler_scalar(volume ? sum.numerator / 8 : sum.numerator, volume);
            }
        }
    }
    auto mask = nb::steal<object>(PyObject_RichCompare(image.ptr(), nb::int_(0).ptr(), Py_GT));
    if (!mask.is_valid())
        throw nb::python_error();
    object binary = mask.attr("astype")("uint8");
    auto padded = b::as_c_array<uint8_t>(np().attr("pad")(binary, 1));
    const bool volume = padded.ndim() == 3;
    if (!volume && padded.ndim() != 2)
        throw std::runtime_error("weights.ndim (3) must match len(axes)");
    auto conn = connectivity.is_none() ? object(nb::int_(padded.ndim())) : connectivity;
    const bool narrow = narrow_euler_connectivity(conn, volume);
    const auto n = padded.ndim();
    d::EulerInput view{padded.data(), volume ? size_t(padded.shape(0)) : 1, size_t(padded.shape(n - 2)),
                       size_t(padded.shape(n - 1))};
    const auto* table = volume ? (narrow ? coefs3d_6.data() : coefs3d_26) : (narrow ? coefs2d_4 : coefs2d_8);
    std::array<std::ptrdiff_t, 256> hist{};
    int64_t result = 0;
    const auto workers = b::current_workers();
    d::euler_counts(view, volume, hist.data(), workers);
    if (!d::euler_weighted(hist.data(), table, volume, result, workers))
        throw std::overflow_error("Euler characteristic exceeds integer range");
    return euler_scalar(result, volume);
}

object perimeter(object image, object neighborhood) {
    if (nb::cast<int>(image.attr("ndim")) != 2)
        return not_implemented("`perimeter` supports 2D images only");
    bool cross = neighborhood.equal(nb::int_(4));
    check(image);
    const bool bytes = b::is_exact_ndarray(image) && nb::borrow<b::array>(image).dtype().num() == NPY_UINT8;
    auto a = b::as_c_array<uint8_t>(bytes ? image : image.attr("astype")("uint8"));
    std::array<std::ptrdiff_t, 256> counts{};
    const int workers = b::current_workers();
    auto n = d::perimeter_counts(a.data(), a.shape(0), a.shape(1), cross, counts.data(), workers);
    std::array<double, 50> weights{};
    for (int i : {5, 7, 15, 17, 25, 27})
        weights[i] = 1;
    weights[21] = weights[33] = std::sqrt(2.);
    weights[13] = weights[23] = (1 + std::sqrt(2.)) / 2;
    if (n != weights.size()) {
        // Expose the same dimension error for nonbinary byte patterns.
        return np().attr("dot")(nb::cast(std::vector<std::ptrdiff_t>(counts.begin(), counts.begin() + n)),
                                nb::cast(std::vector<double>(weights.begin(), weights.end())));
    }
    return np().attr("float64")(d::perimeter_weighted(counts.data(), weights.data(), workers));
}

object crofton(object image, object directions) {
    if (nb::cast<int>(image.attr("ndim")) != 2)
        return not_implemented("`perimeter_crofton` supports 2D images only");
    check(image);
    const int workers = b::current_workers();
    std::array<std::ptrdiff_t, 16> counts{};
    if (!b::is_exact_ndarray(image) || !b::numeric_crofton_counts(nb::borrow<b::array>(image), counts.data(), workers)) {
        auto a = b::as_c_array<uint8_t>(np().attr("greater")(image, 0));
        d::crofton_counts({a.data(), slimcv::PixelType::uint8, size_t(a.shape(0)), size_t(a.shape(1))},
                          counts.data(), workers);
    }
    const auto pi = std::numbers::pi, q = pi / (4 * std::sqrt(2.)), s = pi / 4 * (1 + 1 / std::sqrt(2.));
    std::array<double, 16> weights = {0, s, q, 2 * q, 0, s, 0, q, pi / 4, pi / 2, q, q, pi / 4, pi / 2, 0, 0};
    if (directions.equal(nb::int_(2)))
        weights = {0, pi / 2, 0, 0, 0, pi / 2, 0, 0, pi / 2, pi, 0, 0, pi / 2, pi, 0, 0};
    return np().attr("float64")(d::crofton_perimeter(counts.data(), weights.data(), workers));
}

b::array binary_mask(object input, const char *name) {
    auto a = array(input);
    if (a.dtype().kind() == 'b')
        return a;
    auto bad = np().attr("not_equal")(a, 1) & np().attr("not_equal")(a, 0);
    if (truth(bad.attr("any")()))
        throw nb::value_error((std::string(name) + " array is not of dtype boolean or contains values other "
                                                   "than 0 and 1 so cannot be safely cast to boolean array.")
                                  .c_str());
    return b::as_array(a.attr("astype")("bool"));
}
enum class Coloc { intersection, manders, overlap, pearson };
object colocalize(object first, object second, object mask, Coloc mode);

double pearson_probability(double r, size_t n) {
    if (std::isnan(r))
        return r;
    if (n == 2 || r == 0.)
        return 1.;
    if (std::abs(r) >= 1.)
        return 0.;
    const double a = (double(n) - 2.) / 2.;
    using namespace slimcv::wasm::math;
    // The equivalent one-sided beta form avoids subtracting two nearly
    // equal large log-gamma terms for a symmetric distribution near its mean.
    if (a > 128.) {
        const double t = r * r, x = (1. - std::abs(r)) * (1. + std::abs(r));
        const double log_ratio = a < 4096 ? std::lgamma(a + .5) - std::lgamma(a)
                                          : .5 * std::log(a) - 1. / (8. * a) + 1. / (192. * a * a * a);
        const double log_x = t < .5 ? std::log1p(-t) : std::log(x);
        const double factor =
            std::exp(a * log_x + std::log(std::abs(r)) + log_ratio - .5 * std::log(std::numbers::pi));
        if (t < 1.5 / (a + 2.5))
            return 1. - 2. * factor * beta_continued_fraction<BetaPolicy::pearson>(.5, a, t);
        return factor * beta_continued_fraction<BetaPolicy::pearson>(a, .5, x) / a;
    }
    return std::min(1., 2. * regularized_beta<BetaPolicy::pearson>(a, a, (1. - std::abs(r)) / 2.));
}

object pearson(const b::array &left, const b::array &right) {
    if (left.dtype().kind() == 'c' || right.dtype().kind() == 'c')
        throw nb::value_error("This function does not support complex data");
    auto x = b::as_c_array<double>(left), y = b::as_c_array<double>(right);
    const auto n = x.size();
    if (n < 2)
        throw nb::value_error("`x` and `y` must have length at least 2.");
    const auto *px = x.data();
    const auto *py = y.data();
    slimcv::PearsonResult fit;
    auto beta = [](double shape, double value, double &tail, void *) {
        tail = .5 * pearson_probability(2. * value - 1., size_t(2. * (shape + 1.)));
        return true;
    };
    if (slimcv::pearson_corr_coeff(px, py, nullptr, n, fit, {beta, nullptr}))
        return nb::make_tuple(fit.correlation, fit.p_value);
    const auto same = [n](const double *v) {
        return std::all_of(v + 1, v + n, [v](double x) { return *v == x; });
    };
    if (same(px) || same(py)) {
        if (PyErr_WarnEx(PyExc_RuntimeWarning,
                         "An input array is constant; the correlation coefficient is not defined.", 1) < 0)
            throw nb::python_error();
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        return nb::make_tuple(nan, nan);
    }
    // Center before scaling to retain differences in nearly constant samples.
    auto centered = [](const b::array &a) {
        auto v = a - a.attr("mean")();
        auto scale = np().attr("abs")(v).attr("max")();
        auto unit = v / scale;
        return unit / np().attr("linalg").attr("norm")(unit);
    };
    auto a = centered(b::as_array(x.attr("ravel")())), bvec = centered(b::as_array(y.attr("ravel")()));
    double r = std::clamp(nb::cast<double>(np().attr("dot")(a, bvec)), -1., 1.);
    if (n == 2 && std::isfinite(r))
        r = std::round(r);
    return nb::make_tuple(r, pearson_probability(r, n));
}

std::optional<slimcv::ColocType> coloc_type_of(const b::dtype &dt) {
    const auto size = dt.itemsize();
    if (size > 1 && !b::is_native_byteorder(dt))
        return std::nullopt;
    const char kind = dt.kind();
    if (kind == 'b' && size == 1)
        return slimcv::ColocType::boolean;
    if (kind == 'u') {
        if (size == 1) return slimcv::ColocType::uint8;
        if (size == 2) return slimcv::ColocType::uint16;
        if (size == 4) return slimcv::ColocType::uint32;
        if (size == 8) return slimcv::ColocType::uint64;
    } else if (kind == 'i') {
        if (size == 1) return slimcv::ColocType::int8;
        if (size == 2) return slimcv::ColocType::int16;
        if (size == 4) return slimcv::ColocType::int32;
        if (size == 8) return slimcv::ColocType::int64;
    } else if (kind == 'f') {
        if (size == 2) return slimcv::ColocType::float16;
        if (size == 4) return slimcv::ColocType::float32;
        if (size == 8) return slimcv::ColocType::float64;
    }
    return std::nullopt;
}

slimcv::ColocReductionPlan coloc_plan() {
    static const slimcv::ColocProfile profile = [] {
        auto ver = nb::cast<std::string>(np().attr("__version__"));
        const auto dot = ver.find('.');
        const int major = std::stoi(ver.substr(0, dot));
        return major < 2 ? slimcv::ColocProfile::numpy_1244 : slimcv::ColocProfile::numpy_254;
    }();
    return {profile, 8192};
}

struct ColocViewOwner {
    std::array<std::size_t, slimcv::colocalization_max_rank> shape{};
    std::array<std::ptrdiff_t, slimcv::colocalization_max_rank> strides{};
    slimcv::ColocView view{};

    ColocViewOwner(const b::array &arr, slimcv::ColocType type) {
        const auto rank = std::size_t(arr.ndim());
        const auto item = slimcv::coloc_itemsize(type);
        bool empty = false;
        std::size_t neg = 0, pos = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            shape[i] = std::size_t(arr.shape(Py_ssize_t(i)));
            strides[i] = std::ptrdiff_t(arr.strides(Py_ssize_t(i)));
            if (shape[i] == 0)
                empty = true;
        }
        const auto *data = static_cast<const unsigned char *>(arr.data());
        if (!empty) {
            for (std::size_t i = 0; i < rank; ++i) {
                const auto s = strides[i];
                const auto mag = s < 0 ? std::size_t(-(s + 1)) + 1 : std::size_t(s);
                const auto span = (shape[i] - 1) * mag;
                if (s < 0)
                    neg += span;
                else
                    pos += span;
            }
            pos += item;
        }
        view.data = data;
        view.allocation = empty ? data : data - neg;
        view.allocation_bytes = empty ? 0 : neg + pos;
        view.shape = {shape.data(), rank};
        view.strides = {strides.data(), rank};
        view.type = type;
        view.swapped = false;
    }
};

bool same_dense_order(const b::array &a, const b::array &b) {
    return (b::is_c_contiguous(a) && b::is_c_contiguous(b)) ||
           (((a.flags() & NPY_ARRAY_F_CONTIGUOUS) != 0) && ((b.flags() & NPY_ARRAY_F_CONTIGUOUS) != 0));
}

bool is_reverse_leading_bool(const b::array &x, const b::array &y, std::size_t &width) {
    if (!b::is_c_contiguous(x) || x.ndim() < 1 || x.shape(0) <= 0)
        return false;
    const auto n = std::size_t(x.size());
    const auto rows = std::size_t(x.shape(0));
    if (n == 0 || n % rows != 0)
        return false;
    width = n / rows;
    if (width == 0 || y.strides(0) != -std::ptrdiff_t(width))
        return false;
    for (Py_ssize_t k = 1; k < x.ndim(); ++k) {
        if (x.shape(k) > 1 && y.strides(k) != x.strides(k))
            return false;
    }
    return true;
}

object coloc_scalar_object(const slimcv::ColocScalar &s) {
    if (s.type == slimcv::ColocType::float32) {
        const auto raw = static_cast<std::uint32_t>(s.bits);
        float v;
        std::memcpy(&v, &raw, sizeof(v));
        auto dt = b::dtype::of<float>();
        auto obj = nb::steal<object>(PyArray_Scalar(&v, dt.descr(), nullptr));
        if (!obj.is_valid())
            throw nb::python_error();
        return obj;
    }
    double v;
    std::memcpy(&v, &s.bits, sizeof(v));
    auto dt = b::dtype::of<double>();
    auto obj = nb::steal<object>(PyArray_Scalar(&v, dt.descr(), nullptr));
    if (!obj.is_valid())
        throw nb::python_error();
    return obj;
}

object colocalize(object first, object second, object mask, Coloc mode) {
    if (mode != Coloc::pearson) {
        auto ax = array(first);
        auto ay = array(second);
        const auto tx = coloc_type_of(ax.dtype());
        const auto ty = coloc_type_of(ay.dtype());
        if (tx && ty && b::shapes_equal(ax, ay) && ax.ndim() <= Py_ssize_t(slimcv::colocalization_max_rank)) {
            const auto n = std::size_t(ax.size());
            if (mode == Coloc::intersection) {
                if (mask.is_none()) {
                    if (n == 0)
                        return object(nb::int_(0));
                    std::array<std::uint64_t, 3> counts{0, 0, 1};
                    std::size_t rev_width = 0;
                    if (same_dense_order(ax, ay)) {
                        const void *px = ax.data(), *py = ay.data();
                        nb::gil_scoped_release release;
                        counts = slimcv::coloc_intersection_dense(px, py, n, *tx, *ty);
                    } else if (*tx == slimcv::ColocType::boolean && *ty == slimcv::ColocType::boolean &&
                               is_reverse_leading_bool(ax, ay, rev_width)) {
                        const void *px = ax.data(), *py = ay.data();
                        nb::gil_scoped_release release;
                        counts = slimcv::coloc_intersection_reverse_rows(px, py, n, rev_width);
                    } else if (slimcv::coloc_itemsize(*tx) == 1 && slimcv::coloc_itemsize(*ty) == 1) {
                        ColocViewOwner vx(ax, *tx), vy(ay, *ty);
                        const unsigned int_inputs = unsigned(*tx != slimcv::ColocType::boolean) |
                                                    (unsigned(*ty != slimcv::ColocType::boolean) << 1);
                        nb::gil_scoped_release release;
                        counts = slimcv::coloc_intersection_strided(vx.view, vy.view, nullptr, int_inputs);
                    }
                    if (counts[2] == 0) {
                        return counts[0] ? object(nb::float_(double(counts[1]) / double(counts[0])))
                                         : object(nb::int_(0));
                    }
                } else {
                    auto am = array(mask);
                    const auto tm = coloc_type_of(am.dtype());
                    if (tm && b::shapes_equal(ax, am) && slimcv::coloc_itemsize(*tx) == 1 &&
                        slimcv::coloc_itemsize(*ty) == 1 && slimcv::coloc_itemsize(*tm) == 1) {
                        if (n == 0)
                            return object(nb::int_(0));
                        ColocViewOwner vx(ax, *tx), vy(ay, *ty), vm(am, *tm);
                        const unsigned int_inputs = unsigned(*tx != slimcv::ColocType::boolean) |
                                                    (unsigned(*ty != slimcv::ColocType::boolean) << 1) |
                                                    (unsigned(*tm != slimcv::ColocType::boolean) << 2);
                        std::array<std::uint64_t, 3> counts{0, 0, 1};
                        {
                            nb::gil_scoped_release release;
                            counts = slimcv::coloc_intersection_strided(vx.view, vy.view, &vm.view, int_inputs);
                        }
                        if (counts[2] == 0) {
                            return counts[0] ? object(nb::float_(double(counts[1]) / double(counts[0])))
                                             : object(nb::int_(0));
                        }
                    }
                }
            } else if (n > 0 && (*tx == slimcv::ColocType::float32 || *tx == slimcv::ColocType::float64)) {
                const bool overlap = (mode == Coloc::overlap);
                const bool y_ok = overlap ? (*ty == *tx) : (*ty == slimcv::ColocType::boolean);
                if (y_ok) {
                    const auto plan = coloc_plan();
                    std::array<slimcv::ColocScalar, 3> res{};
                    int status = 0;
                    if (mask.is_none()) {
                        if (same_dense_order(ax, ay)) {
                            const void *px = ax.data(), *py = ay.data();
                            nb::gil_scoped_release release;
                            status = slimcv::coloc_contiguous_manders(px, py, n, *tx, plan, overlap, res);
                        } else {
                            ColocViewOwner vx(ax, *tx), vy(ay, *ty);
                            nb::gil_scoped_release release;
                            status = slimcv::coloc_dense_manders(vx.view, vy.view, nullptr, plan, overlap, res);
                        }
                    } else {
                        auto am = array(mask);
                        const auto tm = coloc_type_of(am.dtype());
                        if (tm && *tm == slimcv::ColocType::boolean && b::shapes_equal(ax, am)) {
                            ColocViewOwner vx(ax, *tx), vy(ay, *ty), vm(am, *tm);
                            nb::gil_scoped_release release;
                            status = slimcv::coloc_dense_manders(vx.view, vy.view, &vm.view, plan, overlap, res);
                        }
                    }
                    if (status == 1)
                        throw nb::value_error(overlap ? "image0 contains negative values"
                                                      : "image contains negative values");
                    if (status == 2)
                        throw nb::value_error("image1 contains negative values");
                    if (status == 3) {
                        if (!overlap) {
                            if (*tx == slimcv::ColocType::float32) {
                                const auto raw0 = static_cast<std::uint32_t>(res[0].bits);
                                const auto raw1 = static_cast<std::uint32_t>(res[1].bits);
                                float total, numer;
                                std::memcpy(&total, &raw0, sizeof(total));
                                std::memcpy(&numer, &raw1, sizeof(numer));
                                if (total == 0.0f)
                                    return object(nb::int_(0));
                                float ratio = numer / total;
                                auto dt = b::dtype::of<float>();
                                auto obj = nb::steal<object>(PyArray_Scalar(&ratio, dt.descr(), nullptr));
                                if (!obj.is_valid())
                                    throw nb::python_error();
                                return obj;
                            }
                            double total, numer;
                            std::memcpy(&total, &res[0].bits, sizeof(total));
                            std::memcpy(&numer, &res[1].bits, sizeof(numer));
                            if (total == 0.0)
                                return object(nb::int_(0));
                            double ratio = numer / total;
                            auto dt = b::dtype::of<double>();
                            auto obj = nb::steal<object>(PyArray_Scalar(&ratio, dt.descr(), nullptr));
                            if (!obj.is_valid())
                                throw nb::python_error();
                            return obj;
                        }
                        auto sx = coloc_scalar_object(res[0]);
                        auto sy = coloc_scalar_object(res[1]);
                        auto dot = coloc_scalar_object(res[2]);
                        return dot / power(sx * sy, nb::float_(0.5));
                    }
                }
            }
        }
    }
    auto x = mode == Coloc::intersection ? binary_mask(first, "image0_mask") : array(first);
    auto y = mode == Coloc::intersection || mode == Coloc::manders ? binary_mask(second, "image1_mask")
                                                                   : array(second);
    if (!x.attr("shape").equal(y.attr("shape")))
        throw nb::value_error("Input images must have the same dimensions.");
    if (!mask.is_none()) {
        auto selected = binary_mask(mask, "mask");
        if (!selected.attr("shape").equal(x.attr("shape")))
            throw nb::value_error("Input images must have the same dimensions.");
        x = b::as_array(x[selected]);
        y = b::as_array(y[selected]);
    }
    if (mode == Coloc::pearson)
        return pearson(x, y);
    if (mode == Coloc::intersection) {
        auto count = np().attr("count_nonzero")(x);
        return truth(count) ? np().attr("count_nonzero")(np().attr("logical_and")(x, y)) / count
                            : object(nb::int_(0));
    }
    if (x.attr("min")() < nb::int_(0))
        throw nb::value_error(mode == Coloc::manders ? "image contains negative values"
                                                     : "image0 contains negative values");
    if (mode == Coloc::manders) {
        auto total = x.attr("sum")();
        return truth(total) ? (x * y).attr("sum")() / total : object(nb::int_(0));
    }
    if (y.attr("min")() < nb::int_(0))
        throw nb::value_error("image1 contains negative values");
    auto sx = np().attr("square")(x).attr("sum")();
    auto sy = np().attr("square")(y).attr("sum")();
    return (x * y).attr("sum")() / power(sx * sy, nb::float_(0.5));
}

object marching_cubes(object volume, object level, object spacing, std::string direction, object step_size,
                      bool allow_degenerate, std::string method, object mask) {
    if (method != "lewiner" && method != "lorensen")
        throw nb::value_error("method should be either 'lewiner' or 'lorensen'");
    if (!PyArray_Check(volume.ptr()) || nb::borrow<b::array>(volume).ndim() != 3)
        throw nb::value_error("Input volume should be a 3D numpy array.");
    auto a = b::as_c_array<float>(volume);
    if (!a.dtype().is(b::dtype::of<float>()))
        a = nb::borrow<decltype(a)>(a.attr("view")(b::dtype::of<float>()));
    if (*std::min_element(a.shape(), a.shape() + 3) < 2)
        throw nb::value_error("Input array must be at least 2x2x2.");
    double iso;
    if (level.is_none()) {
        object low = a.attr("min")(), high = a.attr("max")();
        iso = nb::cast<double>(nb::float_(0.5) * (low + high));
    } else {
        const auto converted = nb::float_(level);
        iso = nb::cast<double>(converted);
        if (!b::surface_level_in_range(a, converted))
            throw nb::value_error("Surface level must be within volume data range.");
    }
    if (nb::len(spacing) != 3)
        throw nb::value_error("`spacing` must consist of three floats.");
    auto step = index(builtins().attr("int")(step_size));
    if (step < 1)
        throw nb::value_error("step_size must be at least one.");
    if (!mask.is_none()) {
        auto m = array(mask);
        if (!m.attr("shape").equal(a.attr("shape")))
            throw nb::value_error("volume and mask must have the same shape.");
        mask = b::as_c_array<uint8_t>(m);
    }
    const bool descent = direction == "descent";
    bool unit_spacing = false;
    auto mesh = b::api_marching_mesh(a, iso, int(std::min<Py_ssize_t>(step, INT_MAX)), method == "lorensen",
                                     mask, spacing, descent || direction == "ascent", !allow_degenerate,
                                     descent, unit_spacing);
    if (!nb::len(object(mesh[0])))
        throw std::runtime_error("No surface found at the given iso value.");
    if (!allow_degenerate && unit_spacing) return mesh;
    auto flip = nb::make_tuple(all(), reverse());
    object vertices = mesh[0][flip], faces = mesh[1], normals = mesh[2][flip], values = mesh[3];
    if (descent)
        faces = faces[flip];
    else if (direction != "ascent")
        throw nb::value_error(
            ("Incorrect input " + direction + " in `gradient_direction`, see docstring.").c_str());
    if (!unit_spacing)
        vertices = vertices * np().attr("r_")[spacing];
    if (!allow_degenerate)
        return core().attr("measure_marching_cubes_remove_degenerate")(
            vertices.attr("astype")("float32", "copy"_a = false), faces, normals, values);
    return nb::make_tuple(vertices, faces, normals, values);
}


object find_contours(object image, object level, std::string connected, std::string orientation,
                     object mask) {
    if (connected != "low" && connected != "high")
        throw nb::value_error("Parameters \"fully_connected\" must be either \"high\" or \"low\".");
    if (orientation != "low" && orientation != "high")
        throw nb::value_error("Parameters \"positive_orientation\" must be either \"high\" or \"low\".");
    auto a = array(image);
    if (a.ndim() < 2 || a.shape(0) < 2 || a.shape(1) < 2)
        throw nb::value_error("Input array must be at least 2x2.");
    if (a.ndim() != 2)
        throw nb::value_error("Only 2D arrays are supported.");
    if (!mask.is_none()) {
        auto m = array(mask);
        if (!m.attr("shape").equal(a.attr("shape")))
            throw nb::value_error("Parameters \"array\" and \"mask\" must have same shape.");
        if (m.dtype().kind() != 'b')
            throw nb::type_error("Parameter \"mask\" must be a binary array.");
        mask = b::as_c_array<bool>(m);
    }
    if (level.is_none()) {
        auto low = np().attr("nanmin")(a);
        auto high = np().attr("nanmax")(a);
        level = (low + high) / nb::float_(2.);
    }
    double iso = nb::cast<double>(nb::float_(level));
    b::array values;
    if (a.dtype().num() == NPY_UINT8) values = b::as_c_array<std::uint8_t>(a);
    else if (a.dtype().num() == NPY_FLOAT) values = b::as_c_array<float>(a);
    else values = b::as_c_array<double>(a);
    return b::prepared_contours(values, mask, iso, connected == "high", orientation == "high");
}

object approximate_polygon(object coords, object tolerance) {
    if (tolerance <= nb::int_(0))
        return coords;
    auto source = array(coords);
    if (source.ndim() && !source.shape(0))
        throw nb::index_error("index 0 is out of bounds for an empty polygon");
    if (source.ndim() != 2 || source.shape(1) != 2)
        throw nb::value_error("coords must have shape (N, 2), N > 0");
    auto count = source.shape(0);
    auto keep = b::alloc_c_array<bool>({count});
    if (source.dtype().char_() == 'd') {
        auto a = b::as_c_array<double>(source);
        std::vector<double> distances(count);
        auto *mask = reinterpret_cast<uint8_t *>(keep.mutable_data());
        if (d::approximate_polygon_select({a.data(), size_t(count), 2, 1}, nb::cast<double>(tolerance), mask,
                                          distances.data(), b::current_workers()))
            return source[keep];
    }
    // Preserve the input dtype's arithmetic (in particular unsigned
    // subtraction) before assigning segment distances to the double buffer.
    std::fill_n(keep.mutable_data(), count, false);
    keep.mutable_data()[0] = keep.mutable_data()[count - 1] = true;
    auto distances = b::alloc_c_array<double>({count});
    std::vector<std::pair<Py_ssize_t, Py_ssize_t>> pending{{0, count - 1}};
    while (!pending.empty()) {
        auto [i, j] = pending.back();
        pending.pop_back();
        if (j - i <= 1)
            continue;
        object r0 = source[nb::make_tuple(i, 0)], c0 = source[nb::make_tuple(i, 1)];
        object r1 = source[nb::make_tuple(j, 0)], c1 = source[nb::make_tuple(j, 1)];
        auto dr = r1 - r0, dc = c1 - c0;
        auto angle = -np().attr("arctan2")(dr, dc);
        auto sine = np().attr("sin")(angle), cosine = np().attr("cos")(angle);
        auto offset = c0 * sine + r0 * cosine;
        nb::slice span(i + 1, j);
        object r = source[nb::make_tuple(span, 0)], c = source[nb::make_tuple(span, 1)];
        auto dr0 = r - r0, dc0 = c - c0, dr1 = r - r1, dc1 = c - c1;
        auto perpendicular =
            np().attr("greater")(dr0 * dr + dc0 * dc, 0) & np().attr("greater")((-dr1) * dr - dc1 * dc, 0);
        auto endpoints = np().attr("logical_not")(perpendicular);
        object segment = distances[span];
        segment[perpendicular] =
            np().attr("abs")(r[perpendicular] * cosine + c[perpendicular] * sine - offset);
        auto norm = [&](const object &dx, const object &dy) {
            return np().attr("sqrt")(power(dx[endpoints], nb::int_(2)) + power(dy[endpoints], nb::int_(2)));
        };
        segment[endpoints] = np().attr("minimum")(norm(dc0, dr0), norm(dc1, dr1));
        if (truth(np().attr("greater")(segment, tolerance).attr("any")())) {
            auto split = i + 1 + index(np().attr("argmax")(segment));
            keep.mutable_data()[split] = true;
            pending.emplace_back(split, j);
            pending.emplace_back(i, split);
        }
    }
    return source[keep];
}

object subdivide_polygon(object coords, object requested_degree, bool ends) {
    // Spline masks use Python's numeric key equality, including integral floating-point degrees.
    if (PyObject_Hash(requested_degree.ptr()) == -1 && PyErr_Occurred())
        throw nb::python_error();
    int degree = 1;
    while (degree <= 7 && !requested_degree.equal(nb::int_(degree)))
        ++degree;
    const auto *weights = d::subdivide_polygon_weights(degree);
    if (!weights)
        throw nb::value_error("Invalid B-Spline degree. Only degree 1 - 7 is supported.");
    auto source = array(coords);
    if (source.ndim() < 2 || !source.shape(0))
        throw nb::index_error("cannot select the first vertex of the polygon");
    if (source.ndim() != 2 || source.shape(1) != 2)
        throw nb::value_error("coords must have shape (N, 2), N > 0");
    const bool closed = truth(np().attr("equal")(source[0], source[-1]).attr("all")());
    auto n = source.shape(0) - int(closed);
    if (!n)
        throw nb::index_error("no vertices remain after removing the closing point");
    if (!closed && n < weights->count)
        throw nb::value_error("polygon has too few vertices for the spline degree");
    auto a = b::as_c_array<double>(source);
    auto count = closed ? n : n - weights->count + 1;
    auto output = b::alloc_c_array<double>({2 * count + (closed ? 1 : ends ? 2 : 0), 2});
    d::SubdividePolygonInput view{a.data(), size_t(n), 2, 1};
    auto *dest = output.mutable_data();
    if (!d::subdivide_polygon_into(view, degree, closed, ends, dest, b::current_workers())) {
        auto *body = dest + (ends && !closed ? 2 : 0);
        for (Py_ssize_t i = 0; i < count; ++i)
            d::subdivide_polygon_point(view, i, *weights, closed, body);
        if (closed)
            std::copy_n(dest, 2, dest + 4 * count);
        else if (ends) {
            std::copy_n(a.data(), 2, dest);
            std::copy_n(a.data() + 2 * (n - 1), 2, body + 4 * count);
        }
    }
    return output;
}

object profile_coordinates(object src, object dst, object linewidth) {
    auto endpoint = [](const object &point) {
        auto xy = np().attr("asarray")(point, "float64");
        auto count = nb::len(xy);
        if (count < 2)
            throw nb::value_error(
                ("not enough values to unpack (expected 2, got " + std::to_string(count) + ")").c_str());
        if (count > 2)
            throw nb::value_error("too many values to unpack (expected 2)");
        return xy;
    };
    auto a = endpoint(src);
    auto z = endpoint(dst);
    auto delta = z - a;
    auto theta = np().attr("arctan2")(delta[0], delta[1]);
    auto length =
        builtins().attr("int")(np().attr("ceil")(np().attr("hypot")(delta[0], delta[1]) + nb::int_(1)));
    auto rows = np().attr("linspace")(a[0], z[0], length);
    auto cols = np().attr("linspace")(a[1], z[1], length);
    auto cw = (linewidth - nb::int_(1)) * np().attr("sin")(-theta) / nb::int_(2);
    auto rw = (linewidth - nb::int_(1)) * np().attr("cos")(theta) / nb::int_(2);
    if (PyLong_CheckExact(linewidth.ptr()) && linewidth > nb::int_(0) && linewidth <= nb::int_(1000000)) {
        auto width = index(linewidth);
        auto result = core().attr("profile_coordinates")(rows, cols, width, rw, cw, b::current_workers());
        if (!result.is_none())
            return result;
    }
    nb::list planes;
    for (auto [centers, radius] : {std::pair{rows, rw}, std::pair{cols, cw}}) {
        nb::list lines;
        for (auto c : centers)
            lines.append(np().attr("linspace")(c - radius, c + radius, linewidth));
        planes.append(np().attr("stack")(lines));
    }
    return np().attr("stack")(planes);
}

using Border = slimcv::GaussianBorder;
object sample_plane(const b::array &plane, const b::array &coords, int order, std::string mode, object cval) {
    if (!plane.shape(0) || !plane.shape(1))
        throw nb::value_error("profile_line cannot sample an empty image dimension");
    if (mode == "constant")
        mode = "grid-constant";
    if (mode == "wrap")
        mode = "grid-wrap";
    if (mode == "grid-mirror")
        mode = "reflect";
    Border border;
    if (mode == "grid-constant")
        border = Border::constant;
    else if (mode == "grid-wrap")
        border = Border::wrap;
    else if (mode == "reflect")
        border = Border::reflect;
    else if (mode == "mirror")
        border = Border::mirror;
    else if (mode == "nearest")
        border = Border::nearest;
    else
        throw std::runtime_error("boundary mode not supported");
    const auto dtype = plane.dtype();
    if (dtype.kind() == 'c') {
        auto real =
            sample_plane(b::as_array(plane.attr("real")), coords, order, mode, np().attr("real")(cval));
        auto imag =
            sample_plane(b::as_array(plane.attr("imag")), coords, order, mode, np().attr("imag")(cval));
        auto result = np().attr("empty")(real.attr("shape"), dtype.attr("newbyteorder")("="));
        result.attr("real") = real;
        result.attr("imag") = imag;
        return result;
    }
    double fill = nb::cast<double>(nb::float_(cval));
    if (dtype.char_() == 'e' ||
        (dtype.kind() != 'f' && dtype.kind() != 'u' && dtype.kind() != 'i' && dtype.kind() != 'b'))
        throw std::runtime_error("data type not supported");
    if (order <= 1 && std::strchr("?Bfd", dtype.char_())) {
        auto prepared = np().attr("require")(plane, dtype.attr("newbyteorder")("="), nb::make_tuple("A"));
        auto result =
            core().attr("profile_sample")(prepared, coords, order, mode, fill, b::current_workers());
        if (!result.is_none())
            return result;
    }
    object source = plane;
    int pad = order > 1 && (border == Border::constant || border == Border::nearest) ? 12 : 0;
    if (pad)
        source = border == Border::constant
                     ? np().attr("pad")(plane, pad, "constant", "constant_values"_a = fill)
                     : np().attr("pad")(plane, pad, "edge");
    auto input = b::as_c_array<double>(source);
    const auto h = input.shape(0), w = input.shape(1);
    const double *coeff = input.data();
    std::vector<double> filtered;
    if (order > 1) {
        filtered.resize(input.size());
        d::spline_filter_into(coeff, filtered.data(), {size_t(h), size_t(w)}, order, border);
        coeff = filtered.data();
    }
    auto output = b::alloc_c_array<double>({coords.shape(1), coords.shape(2)});
    auto *positions = static_cast<const double *>(coords.data());
    const auto count = output.size();
    for (Py_ssize_t i = 0; i < count; ++i) {
        double r = positions[i] + pad, c = positions[count + i] + pad;
        if (!std::isfinite(r) || !std::isfinite(c) || std::abs(r) > double(PY_SSIZE_T_MAX / 2) ||
            std::abs(c) > double(PY_SSIZE_T_MAX / 2))
            throw nb::value_error("profile coordinates exceed index range");
        auto rw = d::spline_weights(r, order), cw = d::spline_weights(c, order);
        auto r0 = Py_ssize_t(std::floor(r + (order % 2 ? 0. : .5))) - order / 2;
        auto c0 = Py_ssize_t(std::floor(c + (order % 2 ? 0. : .5))) - order / 2;
        double sum = 0.;
        for (int y = 0; y <= order; ++y)
            for (int x = 0; x <= order; ++x) {
                auto iy = d::map_border_index(r0 + y, h, border);
                auto ix = d::map_border_index(c0 + x, w, border);
                double v = iy < 0 || ix < 0 ? fill : coeff[iy * w + ix];
                sum += v * rw[y] * cw[x];
            }
        output.mutable_data()[i] = dtype.kind() == 'i' || dtype.kind() == 'u' ? std::round(sum) : sum;
    }
    object result = output;
    if (dtype.kind() == 'i' || dtype.kind() == 'u') {
        auto ii = np().attr("iinfo")(dtype);
        result = np().attr("clip")(result, ii.attr("min"), ii.attr("max"));
    }
    return result.attr("astype")(dtype.attr("newbyteorder")("="), "copy"_a = false);
}

object profile_line(object image, object src, object dst, object linewidth, object order_arg,
                    std::string mode, object cval, object reduce) {
    object dtype = image.attr("dtype");
    bool boolean = dtype.equal(b::dtype::of<bool>());
    int order = order_arg.is_none() ? (boolean ? 0 : 1) : int(index(order_arg));
    if (order < 0 || order > 5)
        throw nb::value_error("Spline interpolation order has to be in the range 0-5.");
    if (boolean && order)
        throw nb::value_error("Input image dtype is bool. Interpolation is not defined with bool data type. "
                              "Please set order to 0 or explicitly cast input image to another data type.");
    auto coords = b::as_array(profile_coordinates(src, dst, linewidth));
    auto a = array(image);
    object pixels;
    if (a.ndim() == 3) {
        nb::list planes;
        for (Py_ssize_t i = 0; i < a.shape(2); ++i)
            planes.append(
                sample_plane(b::as_array(a[nb::make_tuple(all(), all(), i)]), coords, order, mode, cval));
        pixels = np().attr("asarray")(planes).attr("transpose")(1, 2, 0);
    } else {
        if (a.ndim() != 2)
            throw std::runtime_error("invalid shape for coordinate array");
        pixels = sample_plane(a, coords, order, mode, cval);
    }
    pixels = np().attr("flip")(pixels, "axis"_a = 1);
    if (reduce.is_none())
        return pixels;
    try {
        return reduce(pixels, "axis"_a = 1);
    } catch (nb::python_error &e) {
        if (!e.matches(PyExc_TypeError))
            throw;
    }
    return np().attr("apply_along_axis")(reduce, 1, pixels);
}

object uniform_axis(const b::array &image, int axis, Py_ssize_t width) {
    if (image.ndim() <= 4) {
        auto out = core().attr("uniform_filter1d")(image, axis, width, b::current_workers());
        if (!out.is_none())
            return out;
    }
    auto in = b::as_c_array<double>(np().attr("moveaxis")(image, axis, -1));
    auto length = in.shape(in.ndim() - 1);
    auto result = b::alloc_c_array<double>(std::vector<Py_ssize_t>(in.shape(), in.shape() + in.ndim()));
    for (Py_ssize_t offset = 0; offset < in.size(); offset += length) {
        auto pixel = [&](Py_ssize_t x) {
            return in.data()[offset + d::map_border_index(x, length, Border::reflect)];
        };
        double sum = 0;
        for (Py_ssize_t k = 0; k < width; ++k)
            sum += pixel(k - width / 2);
        result.mutable_data()[offset] = sum / width;
        for (Py_ssize_t x = 1; x < length; ++x) {
            sum += pixel(x + width - width / 2 - 1) - pixel(x - width / 2 - 1);
            result.mutable_data()[offset + x] = sum / width;
        }
    }
    return np().attr("moveaxis")(result.attr("astype")(image.dtype()), -1, axis);
}

object sobel_axis(const object &image, int ndim, int axis) {
    std::vector<int> shape(ndim, 3);
    nb::list positions, weights;
    for (auto point : indices(shape)) {
        if (index(point[axis]) == 1)
            continue;
        double weight = index(point[axis]) == 0 ? -1. : 1.;
        for (int i = 0; i < ndim; ++i)
            if (i != axis)
                weight *= index(point[i]) == 1 ? .5 : .25;
        positions.append(point);
        weights.append(weight);
    }
    auto prepared = np().attr("require")(image, "float64", nb::make_tuple("C", "A", "O"));
    auto result = core().attr("correlate_sparse")(prepared, nb::tuple(nb::cast(shape)), nb::tuple(positions),
                                                  np().attr("array")(weights), 0, false);
    return np().attr("abs")(result[0].attr("astype")(image.attr("dtype"), "copy"_a = false));
}

std::size_t blur_reduction_block(const b::array &image, npy_intp buffer) {
    const Py_ssize_t shape[]{image.shape(0) - 3, image.shape(1) - 3};
    if (shape[0] * shape[1] <= buffer)
        return std::size_t(shape[0] * shape[1]);
    // NumPy's buffered add.reduce groups a strided crop differently across
    // versions and setbufsize settings. Query the actual iterator geometry
    // without allocating its buffers. The scalar result has zero strides
    // throughout, so only the input determines the span, in elements.
    const Py_ssize_t strides[]{image.strides(0), image.strides(1)};
    auto crop = b::array_view(image, shape, strides, image.data(2, 2));
    PyArrayObject *operand = crop.array_ptr();
    npy_uint32 flags = NPY_ITER_READONLY | NPY_ITER_ALIGNED;
    auto *iterator = NpyIter_AdvancedNew(1, &operand,
        NPY_ITER_BUFFERED | NPY_ITER_DELAY_BUFALLOC | NPY_ITER_EXTERNAL_LOOP | NPY_ITER_GROWINNER,
        NPY_KEEPORDER, NPY_NO_CASTING, &flags, nullptr, -1, nullptr, nullptr, buffer);
    if (!iterator)
        throw nb::python_error();
    const auto block = NpyIter_GetBufferSize(iterator);
    if (NpyIter_Deallocate(iterator) != NPY_SUCCEED)
        throw nb::python_error();
    return std::size_t(block);
}

object native_blur_scores(const b::array &image, Py_ssize_t window) {
    if (window < 1)
        throw std::runtime_error("incorrect filter size");
    const auto dt = image.dtype();
    const b::ValidatedView input(image, dt, "blur input changed during dispatch");
    auto numpy = np();
    const bool single = dt.num() == NPY_FLOAT;
    // The full-image float32 Sobel cast can signal underflow even at a
    // discarded edge. Keep the original stages when that cast is observable.
    if (single && !numpy.attr("geterr")()["under"].equal(nb::str("ignore")))
        return {};
    // np.maximum(np.float64(epsilon), float32_array) promotes differently
    // under NumPy's legacy and weak scalar promotion rules.
    const bool single_sum = single && numpy.attr("result_type")(
        image, numpy.attr("float64")(std::numeric_limits<double>::epsilon())).equal(dt);
    const auto buffer = nb::cast<npy_intp>(numpy.attr("getbufsize")());
    input.validate();
    const auto block = blur_reduction_block(image, buffer);
    const auto rows = std::size_t(image.shape(0)), cols = std::size_t(image.shape(1));
    auto run = [&]<class T, class Sum>() -> object {
        Sum scores[2];
        if (!b::ValidatedView::with_gil_released<const T>([&](auto pixels) {
                return d::blur_effect_2d(pixels.data(), rows, cols, std::size_t(window), block, scores);
            }, input))
            return {};
        nb::list result;
        const auto dtype = b::dtype::of<Sum>();
        for (auto &score : scores) {
            auto scalar = nb::steal<object>(PyArray_Scalar(&score, dtype.descr(), nullptr));
            if (!scalar.is_valid())
                throw nb::python_error();
            result.append(scalar);
        }
        return result;
    };
    if (!single)
        return run.template operator()<double, double>();
    return single_sum ? run.template operator()<float, float>() : run.template operator()<float, double>();
}

object blur_effect(object image, object h_size, object channel_axis, object reduce) {
    if (!channel_axis.is_none()) {
        image = np().attr("moveaxis")(image, channel_axis, -1);
        auto rgb = array(image);
        if (rgb.shape(rgb.ndim() - 1) != 3)
            throw nb::value_error("the input array must have size 3 along the channel axis");
        object dtype = float_type(rgb.dtype());
        auto pixels = core().attr("util").attr("img_as_float")(rgb).attr("astype")(dtype, "copy"_a = false);
        auto weights = np().attr("array")(nb::make_tuple(.2125, .7154, .0721), dtype);
        image = np().attr("matmul")(pixels, weights);
    }
    int ndim = nb::cast<int>(image.attr("ndim"));
    auto a = array(image);
    if (a.dtype().kind() == 'c')
        throw nb::value_error("Cannot convert from complex to float");
    if (a.dtype().char_() == 'e')
        throw std::runtime_error("array type dtype('float16') not supported");
    if (a.dtype().kind() != 'f' || !b::is_exact_ndarray(a))
        a = b::as_array(core().attr("util").attr("img_as_float")(a));
    const bool plane = ndim == 2 && a.ndim() == 2 && a.shape(0) >= 4 && a.shape(1) >= 4 &&
                       (a.dtype().num() == NPY_FLOAT || a.dtype().num() == NPY_DOUBLE) &&
                       PyLong_CheckExact(h_size.ptr());
    if (!plane || !b::is_aligned_c(a) || !b::is_native_byteorder(a.dtype()))
        a = b::as_array(np().attr("require")(a, a.dtype().attr("newbyteorder")("="),
                                             nb::make_tuple("C", "A", "O")));
    if (a.ndim() && !a.size())
        throw nb::value_error("blur filtering requires positive spatial axes");
    if (plane) {
        auto result = native_blur_scores(a, index(h_size));
        if (result.is_valid())
            return reduce.is_none() ? result : reduce(result);
        if (!a.owndata())
            a = b::copy_array(a);
    }
    nb::list interior, scores;
    for (int i = 0; i < ndim; ++i)
        interior.append(nb::slice(Py_ssize_t(2), a.shape(i) - 1));
    auto slices = nb::tuple(interior);
    auto epsilon = np().attr("spacing")(np().attr("float64")(1));
    for (int axis = 0; axis < ndim; ++axis) {
        auto width = index(h_size);
        if (width < 1)
            throw std::runtime_error("incorrect filter size");
        auto blurred = uniform_axis(a, axis, width);
        auto sharp = np().attr("maximum")(epsilon, sobel_axis(a, ndim, axis));
        auto smooth = np().attr("maximum")(epsilon, sobel_axis(blurred, ndim, axis));
        auto delta = np().attr("maximum")(0, sharp - smooth);
        auto m1 = sharp[slices].attr("sum")(), m2 = delta[slices].attr("sum")();
        scores.append(np().attr("abs")(m1 - m2) / m1);
    }
    return reduce.is_none() ? object(scores) : reduce(scores);
}

} // namespace

void bind_api_measure(nb::module_ &m) {
    auto sub = m.def_submodule("measure");
    sub.attr("__file__") = nb::none();
    sub.def("label", &label, "label_image"_a, "background"_a = nb::none(), "return_num"_a = false,
            "connectivity"_a = nb::none());
    sub.def("shannon_entropy", &shannon_entropy, "image"_a, "base"_a.none() = 2);
    sub.def("points_in_poly", &points_in_poly, "points"_a, "verts"_a);
    sub.def("grid_points_in_poly", &grid_points_in_poly, "shape"_a, "verts"_a, "binarize"_a = true);
    sub.def(
        "moments",
        [](object image, object order, object spacing) {
            check(image);
            return project_moments(image, zeros_index(nb::cast<int>(image.attr("ndim"))), order, spacing);
        },
        "image"_a, "order"_a = 3, nb::kw_only(), "spacing"_a = nb::none());
    sub.def(
        "moments_central",
        [](object image, object center, int order, object spacing, nb::kwargs) {
            return central_moments(image, center, order, spacing);
        },
        "image"_a, "center"_a = nb::none(), "order"_a = 3, nb::kw_only(), "spacing"_a = nb::none(),
        "kwargs"_a);
    sub.def(
        "centroid",
        [](object image, object spacing) {
            return centroid_from_raw(raw_moments(image, 1, spacing), nb::cast<int>(image.attr("ndim")));
        },
        "image"_a, nb::kw_only(), "spacing"_a = nb::none());
    sub.def("inertia_tensor", &inertia_tensor, "image"_a.none(), "mu"_a = nb::none(), nb::kw_only(),
            "spacing"_a = nb::none());
    sub.def("inertia_tensor_eigvals", &eigvals, "image"_a.none(), "mu"_a = nb::none(), "T"_a = nb::none(),
            nb::kw_only(), "spacing"_a = nb::none());
    sub.def(
        "moments_coords", [](object coords, int order) { return coords_moments(coords, nb::int_(0), order); },
        "coords"_a, "order"_a = 3);
    sub.def("moments_coords_central", &coords_moments, "coords"_a, "center"_a = nb::none(), "order"_a = 3);
    sub.def("moments_normalized", &normalized, "mu"_a, "order"_a = 3, "spacing"_a = nb::none());
    sub.def("moments_hu", &hu, "nu"_a);
    sub.def("block_reduce", &block_reduce, "image"_a, "block_size"_a = 2, "func"_a = np().attr("sum"),
            "cval"_a = 0, "func_kwargs"_a = nb::none());
    sub.def("blur_effect", &blur_effect, "image"_a, "h_size"_a = 11, "channel_axis"_a = nb::none(),
            "reduce_func"_a.none() = np().attr("max"));
    sub.def("profile_line", &profile_line, "image"_a, "src"_a, "dst"_a, "linewidth"_a = 1,
            "order"_a = nb::none(), "mode"_a = "reflect", "cval"_a = 0., nb::kw_only(),
            "reduce_func"_a.none() = np().attr("mean"));
    sub.def("_line_profile_coordinates", &profile_coordinates, "src"_a, "dst"_a, "linewidth"_a = 1);
    sub.def("mesh_surface_area", &mesh_surface_area, "verts"_a, "faces"_a);
    sub.def("euler_number", &euler, "image"_a, "connectivity"_a = nb::none());
    sub.def("perimeter", &perimeter, "image"_a, "neighborhood"_a = 4);
    sub.def("perimeter_crofton", &crofton, "image"_a, "directions"_a = 4);
    sub.def("find_contours", &find_contours, "image"_a, "level"_a = nb::none(), "fully_connected"_a = "low",
            "positive_orientation"_a = "low", nb::kw_only(), "mask"_a = nb::none());
    sub.def("marching_cubes", &marching_cubes, "volume"_a, "level"_a = nb::none(), nb::kw_only(),
            "spacing"_a = nb::make_tuple(1., 1., 1.), "gradient_direction"_a = "descent", "step_size"_a = 1,
            "allow_degenerate"_a = true, "method"_a = "lewiner", "mask"_a = nb::none());
    sub.def(
        "intersection_coeff",
        [](object x, object y, object mask) { return colocalize(x, y, mask, Coloc::intersection); },
        "image0_mask"_a, "image1_mask"_a, "mask"_a = nb::none());
    sub.def(
        "manders_coloc_coeff",
        [](object x, object y, object mask) { return colocalize(x, y, mask, Coloc::manders); }, "image0"_a,
        "image1_mask"_a, "mask"_a = nb::none());
    sub.def(
        "manders_overlap_coeff",
        [](object x, object y, object mask) { return colocalize(x, y, mask, Coloc::overlap); }, "image0"_a,
        "image1"_a, "mask"_a = nb::none());
    sub.def(
        "pearson_corr_coeff",
        [](object x, object y, object mask) { return colocalize(x, y, mask, Coloc::pearson); }, "image0"_a,
        "image1"_a, "mask"_a = nb::none());
    sub.def("approximate_polygon", &approximate_polygon, "coords"_a, "tolerance"_a);
    sub.def("subdivide_polygon", &subdivide_polygon, "coords"_a, "degree"_a.none() = 2,
            "preserve_ends"_a = false);
    bind_measure_models(sub);
    bind_measure_regions(sub);
    nb::list names;
    for (const char *name : {"label",
                             "shannon_entropy",
                             "points_in_poly",
                             "grid_points_in_poly",
                             "moments",
                             "moments_central",
                             "centroid",
                             "inertia_tensor",
                             "inertia_tensor_eigvals",
                             "moments_coords",
                             "moments_coords_central",
                             "moments_normalized",
                             "moments_hu",
                             "regionprops",
                             "regionprops_table",
                             "find_contours",
                             "marching_cubes",
                             "mesh_surface_area",
                             "euler_number",
                             "perimeter",
                             "perimeter_crofton",
                             "profile_line",
                             "block_reduce",
                             "blur_effect",
                             "intersection_coeff",
                             "manders_coloc_coeff",
                             "manders_overlap_coeff",
                             "pearson_corr_coeff",
                             "approximate_polygon",
                             "subdivide_polygon",
                             "LineModelND",
                             "CircleModel",
                             "EllipseModel",
                             "RansacModelProtocol",
                             "ransac"})
        names.append(name);
    bind_usac_measure(sub, names);
    bind_contours_measure(sub, names);
    bind_topology_measure(sub, names);
    bind_radiomics_measure(sub, names);
    sub.attr("__all__") = names;
}
