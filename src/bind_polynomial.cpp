#ifdef SLIMCV_POLYNOMIAL_PRIVATE_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/polynomial.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cstdint>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;
namespace {
using namespace slimcv::bindings;

bool doubles(const slimcv::bindings::array& input, Py_ssize_t dimensions) {
    if (input.ndim() != dimensions || !(input.flags() & slimcv::bindings::array::c_style) ||
        !input.dtype().is(slimcv::bindings::dtype::of<double>()) ||
        reinterpret_cast<std::uintptr_t>(input.data()) % alignof(double) != 0) return false;
    try {
        slimcv::bindings::check_array_storage(input);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

const double* data(const slimcv::bindings::array& input) {
    return static_cast<const double*>(input.data());
}

nb::object apply(const slimcv::bindings::array& coords, const slimcv::bindings::array& params) {
    if (!doubles(coords, 2) || !doubles(params, 2) ||
        coords.shape(1) != 2 || params.shape(0) != 2) return nb::none();
    const Py_ssize_t shape[]{coords.shape(0), 2};
    const auto terms = static_cast<std::size_t>(params.shape(1));
    auto output = empty_c_array<double>(shape);
    if (!doubles(coords, 2) || !doubles(params, 2) || coords.shape(0) != shape[0] ||
        coords.shape(1) != 2 || params.shape(0) != 2 || std::size_t(params.shape(1)) != terms)
        return nb::none();
    const auto* points = data(coords);
    const auto* coefficients = data(params);
    const auto count = static_cast<std::size_t>(shape[0]);
    auto* dst = output.mutable_data();
    bool finite;
    {
        optional_gil_release release(output.size() >= 4096);
        finite = slimcv::polynomial_apply(points, count, coefficients, terms, dst);
    }
    if (!finite) return nb::none();
    return output;
}

nb::object constraints(const slimcv::bindings::array& src, const slimcv::bindings::array& dst, unsigned order,
                       const nb::object& weights) {
    if (order > slimcv::polynomial_max_order || !doubles(src, 2) || !doubles(dst, 2) ||
        src.shape(1) != 2 || dst.shape(1) != 2 || dst.shape(0) != src.shape(0)) return nb::none();
    const auto count = src.shape(0);
    const Py_ssize_t columns = (order + 1) * (order + 2) + 1;
    // An underdetermined nullspace is intentionally handled by the provider.
    if (count < columns / 2 || count > PY_SSIZE_T_MAX / (2 * columns)) return nb::none();
    slimcv::bindings::array weights_array;
    if (!weights.is_none()) {
        if (!nb::isinstance<slimcv::bindings::array>(weights)) return nb::none();
        weights_array = nb::borrow<slimcv::bindings::array>(weights);
        if (!doubles(weights_array, 1) || weights_array.shape(0) != count) return nb::none();
    }
    const Py_ssize_t shape[]{2 * count, columns};
    auto equations = empty_c_array<double>(shape);
    if (!doubles(src, 2) || !doubles(dst, 2) || src.shape(0) != count ||
        dst.shape(0) != count || src.shape(1) != 2 || dst.shape(1) != 2 ||
        (!weights.is_none() && (!doubles(weights_array, 1) || weights_array.shape(0) != count)))
        return nb::none();
    const double* confidences = nullptr;
    if (!weights.is_none()) confidences = data(weights_array);
    const auto* src_points = data(src);
    const auto* dst_points = data(dst);
    auto* rows = equations.mutable_data();
    bool valid;
    {
        optional_gil_release release(equations.size() >= 4096);
        valid = slimcv::polynomial_constraints(src_points, dst_points, confidences,
            static_cast<std::size_t>(count), order, rows);
    }
    if (!valid) return nb::none();
    return equations;
}

}  // namespace

void bind_polynomial(nb::module_& module) {
    using nb::arg;
    module.def("polynomial_apply", &apply, arg("coords").noconvert(), arg("params").noconvert());
    module.def("polynomial_constraints", &constraints, arg("src").noconvert(),
               arg("dst").noconvert(), arg("order"), arg("weights").none());
}

#ifdef SLIMCV_POLYNOMIAL_PRIVATE_MODULE
NB_MODULE(_polynomial_native, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_polynomial(module);
}
#endif
