#pragma once
#include "bind_api_common.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace nb = nanobind;
namespace sb = slimcv::bindings;
namespace slimcv::api {
sb::array image_array(nb::handle);
sb::array contiguous(const sb::array &, int);
nb::object convert(const sb::array &, int, bool);
} // namespace slimcv::api

namespace slimcv::feature_api {
using namespace nb::literals;
using api::contiguous;
using api::image_array;
using nb::list;
using nb::object;
using sb::array;
inline auto np() {
    return nb::module_::import_("numpy");
}
inline auto core() {
    return nb::module_::import_("slimcv._core");
}
inline object owned(object result, const char *name) {
    if (result.is_none()) {
        PyErr_Format(PyExc_NotImplementedError, "%s does not support these inputs", name);
        throw nb::python_error();
    }
    return result;
}
inline double real(nb::handle x) {
    double value = PyFloat_AsDouble(x.ptr());
    if (PyErr_Occurred())
        throw nb::python_error();
    return value;
}
inline bool truth(nb::handle x) {
    int value = PyObject_IsTrue(x.ptr());
    if (value < 0)
        throw nb::python_error();
    return value != 0;
}
inline object at(nb::handle a, Py_ssize_t i) {
    return nb::borrow<object>(a)[nb::int_(i)];
}
inline nb::slice span(Py_ssize_t a, Py_ssize_t b, Py_ssize_t step) {
    return nb::slice(a, b, step);
}
inline nb::slice all() {
    return nb::slice(nb::none(), nb::none(), nb::none());
}
inline nb::slice reverse() {
    return nb::slice(nb::none(), nb::none(), nb::int_(-1));
}
inline object column(object a, int i) {
    return a[nb::make_tuple(all(), i)];
}
inline void warn(const char *text, PyObject *category = PyExc_UserWarning) {
    if (PyErr_WarnEx(category, text, 1))
        throw nb::python_error();
}
inline array native(array a) {
    if (!sb::is_native_byteorder(a.dtype()))
        a = sb::as_array(core().attr("edge_native")(a));
    if (a.dtype().num() == NPY_HALF)
        a = sb::as_array(core().attr("edge_half")(a));
    return a;
}
inline array packed(object input) {
    auto a = native(image_array(input));
    return contiguous(a, a.dtype().num());
}
inline array canonical(array a) {
    if (!a.writeable() || sb::has_metadata(a.dtype()) || a.dtype().char_() == 'g') {
        auto dt = a.dtype().char_() == 'g' ? object(np().attr("float64")) : object(a.dtype().attr("type"));
        auto clean = np().attr("empty")(a.attr("shape"), dt);
        clean[nb::ellipsis()] = a;
        return sb::as_array(clean);
    }
    return a;
}
inline array floating(array a) {
    if (a.dtype().kind() == 'c')
        throw nb::value_error(
            ("Cannot convert from " + nb::cast<std::string>(nb::str(a.dtype())) + " to float64.").c_str());
    return sb::as_array(api::convert(
        native(a), a.dtype().kind() == 'f' && a.itemsize() <= 4 ? NPY_FLOAT : NPY_DOUBLE, false));
}
inline void rank(array a, int n, const char *name = "image") {
    if (!a.size())
        throw nb::value_error(("The parameter `" + std::string(name) + "` cannot be an empty array").c_str());
    if (a.ndim() != n)
        throw nb::value_error(("The parameter `" + std::string(name) + "` must be a " + std::to_string(n) +
                               "-dimensional array")
                                  .c_str());
}
inline std::vector<object> axes(object value, int n, const char *error = nullptr) {
    if (PyUnicode_Check(value.ptr()) || !PySequence_Check(value.ptr()) ||
        (PyArray_Check(value.ptr()) && !PyArray_NDIM((PyArrayObject *)value.ptr())))
        return std::vector<object>(n, value);
    if (nb::len(value) != size_t(n)) {
        if (error)
            throw nb::value_error(error);
        throw std::runtime_error("sequence argument must have length equal to input rank");
    }
    std::vector<object> result;
    for (auto v : value)
        result.push_back(nb::borrow<object>(v));
    return result;
}
inline int border(object v) {
    std::string m = nb::cast<std::string>(v);
    if (m == "reflect" || m == "grid-mirror")
        return 0;
    if (m == "constant" || m == "grid-constant")
        return 1;
    if (m == "nearest")
        return 2;
    if (m == "mirror")
        return 3;
    if (m == "wrap" || m == "grid-wrap")
        return 4;
    throw std::runtime_error("boundary mode not supported");
}
inline object weights(object sigma, double truncate, bool derivative = false) {
    double radius = std::floor(real(sigma) * truncate + .5);
    if (!(radius >= 0 && radius <= (INT_MAX - 1) / 2))
        throw nb::value_error("invalid Gaussian radius");
    auto n = np();
    auto x = n.attr("arange")(-int(radius), int(radius) + 1);
    object variance = sigma * sigma;
    object w = n.attr("exp")(nb::float_(-.5) / variance * (x * x));
    w = w / w.attr("sum")();
    if (derivative) {
        // Match the polynomial derivative, including the positive zero at the origin.
        object coefficient = (n.attr("ones")(1) / (-variance))[0];
        auto polynomial = x * coefficient + nb::float_(0.);
        w = polynomial * w;
    }
    w = n.attr("ascontiguousarray")(w[reverse()], n.attr("float64"));
    w.attr("setflags")(false);
    return w;
}
inline int choice(const std::string &key, std::initializer_list<const char *> names) {
    int i = 0;
    for (auto name : names) {
        if (key == name)
            return i;
        ++i;
    }
    throw nb::value_error(("Unknown option " + key).c_str());
}
constexpr double infinity = std::numeric_limits<double>::infinity();
void bind_tensors(nb::module_ &);
void bind_peaks(nb::module_ &);
void bind_descriptors(nb::module_ &);
void bind_texture(nb::module_ &);
void bind_detectors(nb::module_ &);
void bind_orb(nb::module_ &);
void bind_sift(nb::module_ &);
void bind_fisher(nb::module_ &);
} // namespace slimcv::feature_api
