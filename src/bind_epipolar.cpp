#ifdef SLIMCV_EPIPOLAR_PRIVATE_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/epipolar.hpp"
#include "bind_array_storage.hpp"

#include <cstdint>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;
namespace {

bool doubles(const slimcv::bindings::array& array, Py_ssize_t rows, Py_ssize_t columns) {
    const int dimensions = columns < 0 ? 1 : 2;
    if (array.ndim() != dimensions || (rows >= 0 && array.shape(0) != rows) ||
        (dimensions == 2 && array.shape(1) != columns) ||
        !(array.flags() & slimcv::bindings::array::c_style) ||
        !array.dtype().is(slimcv::bindings::dtype::of<double>()) ||
        reinterpret_cast<std::uintptr_t>(array.data()) % alignof(double) != 0) return false;
    try {
        slimcv::bindings::check_array_storage(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

const double* data(const slimcv::bindings::array& array) {
    return static_cast<const double*>(array.data());
}

nb::object lines(const slimcv::bindings::array& points, const slimcv::bindings::array& matrix) {
    if (!doubles(points, -1, 2) || !doubles(matrix, 3, 3)) return nb::none();
    const auto count = static_cast<std::size_t>(points.shape(0));
    slimcv::bindings::array_t<double> output({points.shape(0), Py_ssize_t{3}});
    if (!doubles(points, Py_ssize_t(count), 2) || !doubles(matrix, 3, 3))
        throw nb::value_error("epipolar inputs changed during allocation");
    auto* dst = output.mutable_data();
    const auto* src = data(points);
    const auto* coeff = data(matrix);
    if (count < 1024) {
        if (!slimcv::epipolar_lines(src, count, coeff, dst)) return nb::none();
    } else {
        bool finite;
        {
            nb::gil_scoped_release release;
            finite = slimcv::epipolar_lines(src, count, coeff, dst);
        }
        if (!finite) return nb::none();
    }
    return output;
}

nb::object residuals(const slimcv::bindings::array& src, const slimcv::bindings::array& dst, const slimcv::bindings::array& matrix) {
    if (!doubles(src, -1, 2) || !doubles(dst, src.shape(0), 2) ||
        !doubles(matrix, 3, 3)) return nb::none();
    const auto count = static_cast<std::size_t>(src.shape(0));
    slimcv::bindings::array_t<double> output(src.shape(0));
    if (!doubles(src, Py_ssize_t(count), 2) || !doubles(dst, Py_ssize_t(count), 2) ||
        !doubles(matrix, 3, 3))
        throw nb::value_error("epipolar inputs changed during allocation");
    const auto* left = data(src);
    const auto* right = data(dst);
    const auto* coeff = data(matrix);
    auto* values = output.mutable_data();
    bool finite;
    {
        nb::gil_scoped_release release;
        finite = slimcv::epipolar_residuals(left, right, count, coeff, values);
    }
    if (!finite) return nb::none();
    return output;
}

nb::object constraints(const slimcv::bindings::array& src, const slimcv::bindings::array& dst, unsigned scaling) {
    if (!doubles(src, -1, 2) || src.shape(0) < 8 ||
        !doubles(dst, src.shape(0), 2) || scaling > 2) return nb::none();
    const auto count = static_cast<std::size_t>(src.shape(0));
    slimcv::bindings::array_t<double> equations({src.shape(0), Py_ssize_t{9}});
    slimcv::bindings::array_t<double> left({3, 3}), right({3, 3});
    if (!doubles(src, Py_ssize_t(count), 2) || !doubles(dst, Py_ssize_t(count), 2))
        throw nb::value_error("epipolar inputs changed during allocation");
    const auto* src_points = data(src);
    const auto* dst_points = data(dst);
    auto* rows = equations.mutable_data();
    auto* left_matrix = left.mutable_data();
    auto* right_matrix = right.mutable_data();
    bool valid;
    {
        nb::gil_scoped_release release;
        valid = slimcv::epipolar_constraints(src_points, dst_points, count,
            static_cast<slimcv::EpipolarScaling>(scaling), rows, left_matrix, right_matrix);
    }
    if (!valid) return nb::none();
    return nb::make_tuple(equations, left, right);
}

nb::object matrix(const slimcv::bindings::array& u, const slimcv::bindings::array& values, const slimcv::bindings::array& vt,
                  const slimcv::bindings::array& src, const slimcv::bindings::array& dst, bool essential) {
    if (!doubles(u, 3, 3) || !doubles(values, 3, -1) || !doubles(vt, 3, 3) ||
        !doubles(src, 3, 3) || !doubles(dst, 3, 3)) return nb::none();
    slimcv::bindings::array_t<double> output({3, 3});
    if (!doubles(u, 3, 3) || !doubles(values, 3, -1) || !doubles(vt, 3, 3) ||
        !doubles(src, 3, 3) || !doubles(dst, 3, 3))
        throw nb::value_error("epipolar inputs changed during allocation");
    slimcv::epipolar_matrix(data(u), data(values), data(vt), data(src), data(dst),
                               essential, output.mutable_data());
    return output;
}

}  // namespace

void bind_epipolar(nb::module_& module) {
    using nb::arg;
    module.def("epipolar_lines", &lines, arg("points").noconvert(), arg("matrix").noconvert());
    module.def("epipolar_residuals", &residuals, arg("src").noconvert(), arg("dst").noconvert(),
               arg("matrix").noconvert());
    module.def("epipolar_constraints", &constraints, arg("src").noconvert(), arg("dst").noconvert(),
               arg("scaling"));
    module.def("epipolar_matrix", &matrix, arg("u").noconvert(), arg("values").noconvert(),
               arg("vt").noconvert(), arg("src").noconvert(), arg("dst").noconvert(), arg("essential"));
}

#ifdef SLIMCV_EPIPOLAR_PRIVATE_MODULE
NB_MODULE(_epipolar_native, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_epipolar(module);
}
#endif
