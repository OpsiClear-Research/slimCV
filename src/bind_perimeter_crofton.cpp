#include "perimeter_crofton.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style | slimcv::bindings::array::forcecast>;
}
namespace slimcv::bindings {
std::optional<slimcv::detail::PositiveRows> positive_dtype(const dtype&);

bool numeric_crofton_counts(const array& input, std::ptrdiff_t* histogram, int workers) {
    const auto dt = input.dtype();
    auto pixels = positive_dtype(dt);
    if (!pixels || input.ndim() != 2) return false;
    check_array_storage_with_buffers(input);
    array prepared = input;
    if (!(input.flags() & (array::c_style | array::f_style))) {
        auto* raw = PyArray_FROM_OTF(input.ptr(), dt.num(), NPY_ARRAY_CARRAY_RO | NPY_ARRAY_ENSUREARRAY);
        if (!raw) throw nb::python_error();
        prepared = nb::steal<array>(raw);
        check_array_storage_with_buffers(prepared);
        pixels = positive_dtype(prepared.dtype());
    }
    const auto* data = prepared.data();
    const auto height = static_cast<std::size_t>(prepared.shape(0));
    const auto width = static_cast<std::size_t>(prepared.shape(1));
    const bool transpose = !is_c_contiguous(prepared);
    nb::gil_scoped_release release;
    slimcv::detail::crofton_counts(data, *pixels, transpose ? width : height, transpose ? height : width,
                                   histogram, workers);
    if (transpose) {
        for (unsigned code = 0; code < 16; ++code) {
            const auto other = slimcv::detail::reversed_stencil_axes(code, false);
            if (code < other) std::swap(histogram[code], histogram[other]);
        }
    }
    return true;
}
} // namespace slimcv::bindings

namespace {
slimcv::bindings::array_t<Py_ssize_t> counts(const slimcv::bindings::array& input, int workers) {
    std::array<std::ptrdiff_t, 16> histogram{};
    if (!slimcv::bindings::numeric_crofton_counts(input, histogram.data(), workers))
        throw nb::type_error("Crofton counts require ordinary real storage");
    static_assert(sizeof(Py_ssize_t) == sizeof(histogram[0]));
    auto output = slimcv::bindings::empty_c_array<Py_ssize_t>({16});
    const Py_ssize_t out_shape[]{16};
    slimcv::bindings::revalidate_array(output, slimcv::bindings::dtype::of<Py_ssize_t>(), out_shape, 1,
                                          true, true, true, false, "Crofton output changed during allocation");
    std::memcpy(output.mutable_data(), histogram.data(), sizeof(histogram));
    return output;
}
}
void bind_perimeter_crofton(nb::module_& module) {
    module.def("crofton_counts", [](const slimcv::bindings::array& input, int workers) -> nb::object {
        if (input.ndim() != 2) throw nb::value_error("Crofton counts require a 2D array");
        return counts(input, workers);
    }, nb::arg("image").noconvert(), nb::arg("workers"));
    module.def("crofton_perimeter", [](const slimcv::bindings::array& histogram, const slimcv::bindings::array& coefficients, int workers) {
        if (histogram.ndim()!=1 || histogram.size()!=16 || !Array<Py_ssize_t>::check_(histogram)
            || reinterpret_cast<std::uintptr_t>(histogram.data()) % alignof(Py_ssize_t)
            || coefficients.ndim()!=1 || coefficients.size()!=16 || !Array<double>::check_(coefficients)
            || reinterpret_cast<std::uintptr_t>(coefficients.data()) % alignof(double))
            throw nb::value_error("Crofton weighting requires sixteen native intp counts and double coefficients");
        slimcv::bindings::check_array_storage(histogram);
        slimcv::bindings::check_array_storage(coefficients);
        const auto* h = static_cast<const Py_ssize_t*>(histogram.data());
        const auto* c = static_cast<const double*>(coefficients.data());
        nb::gil_scoped_release release;
        return slimcv::detail::crofton_perimeter(h, c, workers);
    }, nb::arg("histogram").noconvert(), nb::arg("coefficients").noconvert(), nb::arg("workers"));
}
