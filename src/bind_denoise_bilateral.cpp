#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include "slimcv/denoise_bilateral.hpp"
#include "bind_array_storage.hpp"

#include "bind_helpers.hpp"

#include <cfenv>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;

namespace {

template<class T>
void bilateral(const void* image, std::size_t count, const Py_ssize_t* shape,
               double maximum, std::size_t window, double cval,
               const void* color, std::size_t bins, const void* spatial,
               std::size_t spatial_count, void* output) {
    slimcv::denoise_bilateral_constant_into(
        static_cast<const T*>(image), count, static_cast<std::size_t>(shape[0]),
        static_cast<std::size_t>(shape[1]), static_cast<std::size_t>(shape[2]), maximum, window, cval,
        static_cast<const T*>(color), bins, static_cast<const T*>(spatial), spatial_count,
        static_cast<T*>(output), count);
}

}  // namespace

void bind_denoise_bilateral(nb::module_& module) {
    module.def("denoise_bilateral_constant", [](const slimcv::bindings::array& image, double maximum,
               std::size_t window, double cval, const slimcv::bindings::array& color,
               const slimcv::bindings::array& spatial) -> nb::object {
        if (image.ndim() != 3 || color.ndim() != 1 || spatial.ndim() != 1 ||
            !bindings::is_aligned_c(image) || !bindings::is_aligned_c(color) || !bindings::is_aligned_c(spatial) ||
            !image.dtype().equal(color.dtype()) || !image.dtype().equal(spatial.dtype()))
            throw nb::value_error("bilateral filtering requires matched contiguous prepared arrays");
        if (std::fegetround() != FE_TONEAREST)
            return nb::none();
        slimcv::bindings::check_array_storage(image);
        slimcv::bindings::check_array_storage(color);
        slimcv::bindings::check_array_storage(spatial);
        const auto dtype = image.dtype();
        const bool single = dtype.equal(slimcv::bindings::dtype::of<float>());
        if (!single && !dtype.equal(slimcv::bindings::dtype::of<double>()))
            throw nb::type_error("bilateral filtering requires native float32 or float64");

        constexpr bindings::ViewRequirements requirements{.allow_buffers = false};
        const bindings::ValidatedView input(image, dtype, "bilateral image changed during allocation", requirements);
        const bindings::ValidatedView color_lut(color, dtype, "bilateral color_lut changed during allocation", requirements);
        const bindings::ValidatedView spatial_lut(spatial, dtype, "bilateral spatial_lut changed during allocation", requirements);
        const auto* shape = input.shape_data();
        auto result = bindings::empty_c_array(dtype, shape, 3);
        input.validate();
        color_lut.validate();
        spatial_lut.validate();
        const auto* values = input.data();
        const auto* colors = color_lut.data();
        const auto* spatial_weights = spatial_lut.data();
        auto* output = result.mutable_data();
        const auto count = static_cast<std::size_t>(input.size());
        const auto bins = static_cast<std::size_t>(color_lut.size());
        const auto spatial_count = static_cast<std::size_t>(spatial_lut.size());
        {
            nb::gil_scoped_release release;
            const auto run = single ? &bilateral<float> : &bilateral<double>;
            run(values, count, shape, maximum, window, cval, colors, bins,
                spatial_weights, spatial_count, output);
        }
        return result;
    }, nb::arg("image").noconvert(), nb::arg("maximum"), nb::arg("window"), nb::arg("cval"),
       nb::arg("color_lut").noconvert(), nb::arg("spatial_lut").noconvert());
}
