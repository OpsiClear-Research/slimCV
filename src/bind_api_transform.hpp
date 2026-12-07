#pragma once
#include "bind_api_common.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace transform_api {
namespace nb = nanobind;
using namespace nb::literals;
using namespace slimcv::bindings;
using Obj = nb::object;
using Shape = std::vector<Py_ssize_t>;
inline auto core() { return nb::module_::import_("slimcv._core"); }
inline auto np() { return nb::module_::import_("numpy"); }
inline auto linalg() { return nb::module_::import_("numpy.linalg"); }
inline Obj require(Obj result, const char* name) {
    if (result.is_none())
        throw nb::value_error((std::string(name) + ": unsupported input").c_str());
    return result;
}
inline void warn(const char* message, PyObject* category = PyExc_UserWarning) {
    if (PyErr_WarnEx(category, message, 1) < 0)
        throw nb::python_error();
}
inline array input(nb::handle obj) {
    auto a = as_array(obj);
    check_array_storage_with_buffers(a);
    return a;
}
inline Shape shape_of(const array& a) { return Shape(a.shape(), a.shape() + a.ndim()); }
inline nb::tuple tuple_of(const Shape& v) { return nb::tuple(nb::cast(v)); }
inline array move_axis(array a, int from, int to) {
    Shape perm(a.ndim());
    std::iota(perm.begin(), perm.end(), 0);
    perm.erase(perm.begin() + from);
    perm.insert(perm.begin() + to, from);
    return nb::cast<array>(a.attr("transpose")(tuple_of(perm)));
}
inline double number(nb::handle obj) {
    double v = PyFloat_AsDouble(obj.ptr());
    if (PyErr_Occurred())
        throw nb::python_error();
    return v;
}
inline Py_ssize_t index(nb::handle obj) {
    auto v = PyNumber_AsSsize_t(obj.ptr(), PyExc_OverflowError);
    if (PyErr_Occurred())
        throw nb::python_error();
    return v;
}
inline Py_ssize_t extent(double v) {
    if (!std::isfinite(v) || v < 0 || v >= double(PY_SSIZE_T_MAX))
        throw nb::value_error("invalid output extent");
    return static_cast<Py_ssize_t>(v);
}
inline int border(const std::string& mode) {
    const std::vector<std::string> names{"symmetric", "constant", "edge", "reflect", "wrap"};
    auto it = std::find(names.begin(), names.end(), mode);
    if (it == names.end())
        throw nb::value_error(
            ("Unknown mode: '" + mode +
             "', or cannot translate mode. The mode should be one of 'constant', 'edge', 'symmetric', "
             "'reflect', or 'wrap'. See the documentation of numpy.pad for more info.")
                .c_str());
    return int(it - names.begin());
}
inline array floating(array a, bool preserve) {
    if (a.dtype().kind() == 'f' && a.itemsize() >= 4 && a.itemsize() <= 8)
        return a;
    if (!is_native_byteorder(a.dtype()))
        a = nb::cast<array>(core().attr("edge_native")(a));
    if (a.dtype().num() == NPY_HALF)
        return nb::cast<array>(core().attr("edge_half")(a));
    return nb::cast<array>(core().attr("gaussian_nd")(a, nb::list(), nb::list(), nb::list(), 0., preserve,
                                                      dtype::of<double>())[0]);
}
inline auto real_points(nb::handle obj) {
    auto a = input(obj);
    if (!strchr("biuf", a.dtype().kind()))
        throw nb::type_error("expected real numeric coordinates");
    return as_c_array<double>(a);
}
void bind_resampling(nb::module_&);
void bind_geometry(nb::module_&);
void bind_non_linear(nb::module_&);
void bind_projections(nb::module_&);
void bind_warps(nb::module_&);
} // namespace transform_api
