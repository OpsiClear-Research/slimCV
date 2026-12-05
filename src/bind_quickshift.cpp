#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "slimcv/quickshift.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nb = nanobind;
namespace {

template<class T>
bool ordinary(const slimcv::bindings::array& array, char precision) {
    const auto dtype = array.dtype();
    return slimcv::bindings::is_exact_ndarray(array) &&
           (array.flags() & slimcv::bindings::array::c_style) && array.writeable() &&
           reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) == 0 &&
           dtype.char_() == precision && dtype.equal(slimcv::bindings::dtype::of<T>()) &&
           slimcv::bindings::is_native_byteorder(dtype) &&
           !slimcv::bindings::has_metadata(dtype);
}

template<class T>
nb::object run(const slimcv::bindings::array& image, const slimcv::bindings::array& noise, T kernel, T cutoff) {
    if (!std::isfinite(kernel) || kernel < 1 || kernel > 65536 ||
        !std::isfinite(cutoff) || cutoff < 0) {
        throw nb::value_error("unsupported quickshift parameters");
    }
    slimcv::bindings::check_array_storage(image);
    slimcv::bindings::check_array_storage(noise);
    const auto height = image.shape(0);
    const auto width = image.shape(1);
    const auto channels = image.shape(2);
    const auto image_size = image.size();
    const auto noise_size = noise.size();
    slimcv::bindings::array_t<std::ptrdiff_t> output({height, width});
    const Py_ssize_t img_shape[]{height, width, channels};
    const Py_ssize_t noise_shape[]{height, width};
    slimcv::bindings::revalidate_array(image, slimcv::bindings::dtype::of<T>(), img_shape, 3, true, true, true, false,
                                          "quickshift image changed during allocation");
    slimcv::bindings::revalidate_array(noise, slimcv::bindings::dtype::of<T>(), noise_shape, 2, true, true, true, false,
                                          "quickshift noise changed during allocation");
    const auto* values = static_cast<const T*>(image.data());
    const auto* jitter = static_cast<const T*>(noise.data());
    auto* labels = output.mutable_data();
    bool finite;
    {
        nb::gil_scoped_release release;
        finite = std::all_of(values, values + image_size, [](T v) { return std::isfinite(v); }) &&
                 std::all_of(jitter, jitter + noise_size, [](T v) { return std::isfinite(v); });
        if (finite) slimcv::quickshift_into(values, jitter, labels, height, width, channels, kernel, cutoff);
    }
    if (!finite) return nb::none();
    return output;
}

} // namespace

void bind_quickshift(nb::module_& module) {
    module.def("quickshift_prepared", [](const slimcv::bindings::array& image, const slimcv::bindings::array& noise,
                                        double kernel, double cutoff) -> nb::object {
        if (image.ndim() != 3 || noise.ndim() != 2 || image.size() == 0 ||
            image.shape(0) > 65536 || image.shape(1) > 65536 ||
            noise.shape(0) != image.shape(0) || noise.shape(1) != image.shape(1)) {
            throw nb::value_error("quickshift requires an HWC image and a matching HW noise array");
        }
        if (ordinary<double>(image, 'd') && ordinary<double>(noise, 'd'))
            return run(image, noise, kernel, cutoff);
        if (ordinary<float>(image, 'f') && ordinary<float>(noise, 'f'))
            return run(image, noise, static_cast<float>(kernel), static_cast<float>(cutoff));
        throw nb::type_error("quickshift requires writable contiguous float32 or float64 storage");
    }, nb::arg("image").noconvert(), nb::arg("noise").noconvert(),
       nb::arg("kernel_size"), nb::arg("max_dist"));
}
