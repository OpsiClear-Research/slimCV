#include "fft_internal.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/complex.h>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
namespace {
using slimcv::bindings::check_array_storage;
using Shape = std::vector<std::size_t>;
Shape dimensions(const slimcv::bindings::array& input) {
    return Shape(input.shape(), input.shape() + input.ndim());
}
void validate(const Shape& shape, const Shape& axes) {
    if (shape.empty() || axes.empty()) throw nb::value_error("FFT shape/axes must be nonempty");
    std::size_t count = 1;
    for (auto size : shape) {
        if (!size || size > std::size_t(PY_SSIZE_T_MAX) / count)
            throw nb::value_error("FFT dimensions must be positive and addressable");
        count *= size;
    }
    std::vector<bool> seen(shape.size(), false);
    for (auto axis : axes) {
        if (axis >= shape.size() || seen[axis]) throw nb::value_error("FFT axes must be distinct and in range");
        seen[axis] = true;
    }
}
bool single_precision(const slimcv::bindings::array& input) {
    const auto kind = input.dtype().kind();
    const auto item = input.itemsize();
    if ((kind == 'f' && item > 8) || (kind == 'c' && item > 16) ||
        (kind != 'f' && kind != 'c' && kind != 'i' && kind != 'u' && kind != 'b')) {
        PyErr_SetString(PyExc_NotImplementedError, "owned FFT supports standard real and complex numeric dtypes");
        throw nb::python_error();
    }
    return (kind == 'f' && item <= 4) || (kind == 'c' && item <= 8);
}
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style | slimcv::bindings::array::forcecast>;
template<class T> void check_prepared(const Array<T>& input, const Shape& shape, bool require_alignment = true) {
    // Allocation is a callback boundary; revalidate only here before release.
    check_array_storage(input);
    if (dimensions(input) != shape || !Array<T>::check_(input) ||
        (require_alignment && reinterpret_cast<std::uintptr_t>(input.data()) % alignof(T)))
        throw nb::value_error("FFT input changed during allocation");
}
template<class T> Array<T> prepare(const slimcv::bindings::array& input) {
    check_array_storage(input);
    auto result = Array<T>::ensure(input);
    if (!result) throw nb::type_error("unable to prepare FFT input");
    // PocketFFT's typed buffers must be aligned; ndarray contiguity alone
    // permits an unaligned buffer offset. Copy just that admitted case.
    if (reinterpret_cast<std::uintptr_t>(result.data()) % alignof(T)) {
        const auto shape = dimensions(result);
        slimcv::bindings::array_t<T> aligned(std::vector<Py_ssize_t>(shape.begin(), shape.end()));
        check_prepared(result, shape, false);
        std::memcpy(aligned.mutable_data(), result.data(), std::size_t(result.nbytes()));
        return nb::steal<Array<T>>(aligned.release());
    }
    return result;
}
template<class T> slimcv::bindings::array real_forward(const slimcv::bindings::array& input, const Shape& axes, int workers,
                                            bool full = false, bool forward = true) {
    auto values = prepare<T>(input);
    const auto shape = dimensions(values);
    validate(shape, axes);
    auto output_shape = shape;
    if (!full) output_shape[axes.back()] = shape[axes.back()] / 2 + 1;
    slimcv::bindings::array_t<std::complex<T>> output(std::vector<Py_ssize_t>(output_shape.begin(), output_shape.end()));
    check_prepared(values, shape);
    const auto* in_ptr = values.data();
    auto* out_ptr = output.mutable_data();
    {
        nb::gil_scoped_release release;
        if (full) slimcv::detail::fft_r2c_full(shape, axes, in_ptr, out_ptr, forward, workers);
        else slimcv::detail::fft_r2c(shape, axes, in_ptr, out_ptr, workers);
    }
    return output;
}
template<class T> slimcv::bindings::array real_inverse(const slimcv::bindings::array& input, const Shape& shape,
                                         const Shape& axes, int workers) {
    validate(shape, axes);
    auto expected = shape;
    expected[axes.back()] = shape[axes.back()] / 2 + 1;
    if (dimensions(input) != expected) throw nb::value_error("FFT spectrum shape does not match real shape");
    auto values = prepare<std::complex<T>>(input);
    slimcv::bindings::array_t<T> output(std::vector<Py_ssize_t>(shape.begin(), shape.end()));
    check_prepared(values, expected);
    const auto* in_ptr = values.data();
    auto* out_ptr = output.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::detail::fft_c2r(shape, axes, in_ptr, out_ptr, workers);
    }
    return output;
}
template<class T> slimcv::bindings::array complex_transform(const slimcv::bindings::array& input, const Shape& axes,
                                              bool forward, int workers) {
    if (input.dtype().kind() != 'c')
        return real_forward<T>(input, axes, workers, true, forward);
    auto values = prepare<std::complex<T>>(input);
    const auto shape = dimensions(values);
    validate(shape, axes);
    slimcv::bindings::array_t<std::complex<T>> output(std::vector<Py_ssize_t>(shape.begin(), shape.end()));
    check_prepared(values, shape);
    const auto* in_ptr = values.data();
    auto* out_ptr = output.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::detail::fft_c2c(shape, axes, in_ptr, out_ptr, forward, workers);
    }
    return output;
}
} // namespace

void bind_fft(nb::module_& module) {
    slimcv::bindings::init_array_storage();
    module.def("fft_check", &check_array_storage, nb::arg("array").noconvert());
    module.def("fft_r2c", [](const slimcv::bindings::array& input, const Shape& axes, int workers) {
        if (input.dtype().kind() == 'c') throw nb::type_error("x must be a real sequence");
        return single_precision(input) ? real_forward<float>(input, axes, workers)
                                       : real_forward<double>(input, axes, workers);
    }, nb::arg("array").noconvert(), nb::arg("axes"), nb::arg("workers"));
    module.def("fft_c2r", [](const slimcv::bindings::array& input, const Shape& shape, const Shape& axes, int workers) {
        return single_precision(input) ? real_inverse<float>(input, shape, axes, workers)
                                       : real_inverse<double>(input, shape, axes, workers);
    }, nb::arg("spectrum").noconvert(), nb::arg("shape"), nb::arg("axes"), nb::arg("workers"));
    module.def("fft_c2c", [](const slimcv::bindings::array& input, const Shape& axes, bool forward, int workers) {
        return single_precision(input) ? complex_transform<float>(input, axes, forward, workers)
                                       : complex_transform<double>(input, axes, forward, workers);
    }, nb::arg("array").noconvert(), nb::arg("axes"), nb::arg("forward"), nb::arg("workers"));
}
