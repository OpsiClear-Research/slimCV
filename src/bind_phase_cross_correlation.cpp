#include "slimcv/phase_cross_correlation.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <type_traits>

namespace nb = nanobind;

namespace {

bool admitted_array(const slimcv::bindings::array& array) {
    return array.ndim() == 2 && array.shape(0) > 0 && array.shape(1) > 0 &&
           (array.flags() & slimcv::bindings::array::c_style) && array.writeable();
}

template<class T>
bool typed_array(const slimcv::bindings::array& array) {
    const auto dtype = array.dtype();
    // NumPy gives longdouble a distinct type number even when its byte
    // representation is identical to double, as it is on Windows.
    return dtype.num() == slimcv::bindings::dtype::of<T>().num() &&
           array.itemsize() == static_cast<Py_ssize_t>(sizeof(T)) &&
           slimcv::bindings::is_native_byteorder(dtype) && !slimcv::bindings::has_metadata(dtype) &&
           reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) == 0;
}

template<class T, class Input>
nb::object execute(const slimcv::bindings::array& reference, const slimcv::bindings::array& moving,
                   slimcv::PhaseCorrelationOptions options, const nb::object& scalar,
                   const nb::object& error_scalar) {
    if (!typed_array<Input>(reference) || !typed_array<Input>(moving)) return nb::none();
    slimcv::bindings::check_array_storage(reference);
    slimcv::bindings::check_array_storage(moving);
    const auto height = static_cast<std::size_t>(reference.shape(0));
    const auto width = static_cast<std::size_t>(reference.shape(1));
    const auto* a = static_cast<const Input*>(reference.data());
    const auto* b = static_cast<const Input*>(moving.data());
    slimcv::PhaseCorrelationResult<T> result{};
    bool success;
    {
        nb::gil_scoped_release release;
        if constexpr (std::is_same_v<T, Input>)
            success = slimcv::phase_cross_correlation(a, b, height, width, options, result);
        else
            success = slimcv::phase_cross_correlation_fourier(a, b, height, width, options, result);
    }
    if (!success) return nb::none();
    slimcv::bindings::array_t<T> shift(2);
    std::copy(result.shift.begin(), result.shift.end(), shift.mutable_data());
    return nb::make_tuple(shift, error_scalar(result.error), scalar(result.phasediff));
}

} // namespace

void bind_phase_cross_correlation(nb::module_& module) {
    auto numpy = nb::module_::import_("numpy");
    auto single = numpy.attr("float32");
    auto wide = numpy.attr("float64");
    const auto result_dtype = numpy.attr("result_type")(numpy.attr("complex64")(0), 1.0);
    const bool legacy = nb::cast<int>(result_dtype.attr("itemsize")) > static_cast<int>(sizeof(std::complex<float>));
    nb::object single_error = legacy ? wide : single;
    module.def("phase_cross_correlation",
        [single = nb::object(single), wide = nb::object(wide), single_error]
        (nb::handle left, nb::handle right, int factor, bool fourier, bool normalize) -> nb::object {
            if (!slimcv::bindings::is_exact_ndarray(left) || !slimcv::bindings::is_exact_ndarray(right) ||
                factor < 1 || factor > slimcv::phase_correlation_max_upsample)
                return nb::none();
            const auto reference = nb::borrow<slimcv::bindings::array>(left);
            const auto moving = nb::borrow<slimcv::bindings::array>(right);
            if (!admitted_array(reference) || !admitted_array(moving) ||
                reference.shape(0) != moving.shape(0) || reference.shape(1) != moving.shape(1))
                return nb::none();
            const slimcv::PhaseCorrelationOptions options{factor, normalize};
            const auto itemsize = reference.itemsize();
            if (fourier) {
                if (itemsize == sizeof(std::complex<float>))
                    return execute<float, std::complex<float>>(reference, moving, options, single, single_error);
                return execute<double, std::complex<double>>(reference, moving, options, wide, wide);
            }
            if (itemsize == sizeof(float))
                return execute<float, float>(reference, moving, options, single, single_error);
            return execute<double, double>(reference, moving, options, wide, wide);
        }, nb::arg("reference"), nb::arg("moving"), nb::arg("factor").noconvert(),
        nb::arg("fourier").noconvert(), nb::arg("normalize").noconvert());
}
