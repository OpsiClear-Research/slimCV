#include <slimcv/ellipsoid_stats.hpp>

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;
namespace {

bool exact_builtin_radius(nb::handle value, double& radius) {
    if (PyFloat_CheckExact(value.ptr())) {
        radius = PyFloat_AS_DOUBLE(value.ptr());
        return true;
    }
    if (!PyLong_CheckExact(value.ptr()) && !PyBool_Check(value.ptr())) return false;
    int overflow = 0;
    const auto integer = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (PyErr_Occurred()) throw nb::python_error();
    constexpr long long exact_limit = 1LL << 53;
    if (overflow || integer < -exact_limit || integer > exact_limit) return false;
    radius = static_cast<double>(integer);
    return true;
}

}

void bind_ellipsoid_stats(nb::module_& module) {
    module.def("_ellipsoid_stats_builtin", [](nb::handle a, nb::handle b, nb::handle c) -> nb::object {
        double x, y, z;
        if (!exact_builtin_radius(a, x) || !exact_builtin_radius(b, y) || !exact_builtin_radius(c, z))
            return nb::none();
        if (x <= 0 || y <= 0 || z <= 0)
            throw nb::value_error("Parameters a, b, and c must all be > 0");
        const auto result = slimcv::ellipsoid_stats(x, y, z);
        if (!result) return nb::none();
        return nb::make_tuple(result->volume, result->surface_area);
    });
    module.def("_ellipsoid_stats_rg", [](double x, double y, double z) -> nb::object {
        const auto result = slimcv::detail::ellipsoid_carlson_rg(x, y, z);
        if (!result) return nb::none();
        return nb::float_(*result);
    });
}
