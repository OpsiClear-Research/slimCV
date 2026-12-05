#include "uniform_filter.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;

template<class T>
nb::object apply(const slimcv::bindings::array& image, std::size_t axis,
                 std::size_t window, int workers, slimcv::PixelType type) {
    const std::vector<Py_ssize_t> dimensions(image.shape(), image.shape()+image.ndim());
    slimcv::bindings::array_t<T> output(dimensions);
    // This is the actual prepared-buffer boundary after the final allocation.
    slimcv::bindings::check_array_storage(image);
    if (!Array<T>::check_(image) || image.ndim()!=Py_ssize_t(dimensions.size()) ||
        !std::equal(dimensions.begin(), dimensions.end(), image.shape()) ||
        reinterpret_cast<std::uintptr_t>(image.data()) % alignof(T))
        throw nb::value_error("uniform input changed or is unaligned at allocation");
    const std::vector<std::size_t> shape(dimensions.begin(), dimensions.end());
    const auto* input = image.data();
    auto* destination = output.mutable_data();
    bool accepted;
    {
        nb::gil_scoped_release release;
        accepted = slimcv::detail::uniform_filter1d_into(
            input, destination, type, shape, axis, window, workers);
    }
    if (!accepted) return nb::none();
    return output;
}
}

void bind_uniform_filter(nb::module_& module) {
    module.def("uniform_filter1d", [](const slimcv::bindings::array& image, std::size_t axis,
               std::size_t window, int workers) -> nb::object {
        if (image.ndim()<1 || image.ndim()>3 || axis>=std::size_t(image.ndim()) ||
            !window || std::any_of(image.shape(), image.shape()+image.ndim(),
                                  [](Py_ssize_t n){return n<=0;}))
            throw nb::value_error("uniform filtering requires positive rank1..3 shape, axis and window");
        if (Array<float>::check_(image))
            return apply<float>(image,axis,window,workers,slimcv::PixelType::float32);
        if (Array<double>::check_(image))
            return apply<double>(image,axis,window,workers,slimcv::PixelType::float64);
        throw nb::type_error("uniform filtering requires prepared native contiguous float32/64");
    }, nb::arg("image").noconvert(), nb::arg("axis"), nb::arg("window"), nb::arg("workers"));
}
