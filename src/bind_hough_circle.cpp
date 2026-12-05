#include "slimcv/hough_circle.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cfenv>

namespace nb = nanobind;

void bind_hough_circle(nb::module_& module) {
    module.def("hough_circle_accumulate", [](const slimcv::bindings::array& image, const std::vector<int>& radii,
               bool normalize, bool full_output) -> nb::object {
        if (!slimcv::bindings::is_exact_ndarray(image) || image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) && !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())))
            throw nb::value_error("hough_circle requires an ordinary C-order Boolean or uint8 image");
        const auto height = image.shape(0), width = image.shape(1);
        if (height < 1 || height > 512 || width < 1 || width > 512 || std::fegetround() != FE_TONEAREST)
            return nb::none();
        const auto plane = slimcv::hough_circle_plane(int(height), int(width), radii, full_output);
        if (!plane)
            return nb::none();
        slimcv::bindings::array_t<double> result({Py_ssize_t(radii.size()), Py_ssize_t(plane->height), Py_ssize_t(plane->width)});
        slimcv::bindings::check_array_storage(image);
        if (image.ndim() != 2 || image.shape(0) != height || image.shape(1) != width ||
            !(image.flags() & slimcv::bindings::array::c_style) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) && !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())))
            throw nb::value_error("hough_circle image changed during output preparation");
        const auto* input = static_cast<const std::uint8_t*>(image.data());
        auto* accumulator = result.mutable_data();
        const auto output_count = std::size_t(result.size());
        {
            nb::gil_scoped_release release;
            slimcv::hough_circle_into(input, std::size_t(height) * width, int(height), int(width),
                radii, normalize, full_output, accumulator, output_count);
        }
        return result;
    }, nb::arg("image").noconvert(), nb::arg("radii"), nb::arg("normalize"), nb::arg("full_output"));
}
