#include "slimcv/hough_ellipse.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <cstring>
#include <type_traits>

namespace nb = nanobind;

void bind_hough_ellipse(nb::module_& module) {
    using Record = slimcv::HoughEllipseDetection;
    static_assert(std::is_trivially_copyable_v<Record>);
    const auto fields = nb::make_tuple("accumulator", "yc", "xc", "a", "b", "orientation");
    const auto f64 = slimcv::bindings::dtype::of<double>();
    const auto dtype = slimcv::bindings::dtype(nb::list(fields),
        nb::list(nb::make_tuple(slimcv::bindings::dtype::of<std::intptr_t>(), f64, f64, f64, f64, f64)),
        nb::list(nb::make_tuple(offsetof(Record, accumulator), offsetof(Record, yc), offsetof(Record, xc),
                                offsetof(Record, a), offsetof(Record, b), offsetof(Record, orientation))), sizeof(Record));
    module.def("hough_ellipse_bounded", [dtype](const slimcv::bindings::array& image, int threshold, double accuracy,
               int min_size, std::optional<int> max_size) -> nb::object {
        if (!slimcv::bindings::is_exact_ndarray(image) || image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) && !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())))
            throw nb::value_error("hough_ellipse requires an ordinary C-order Boolean or uint8 image");
        const auto height = image.shape(0), width = image.shape(1);
        if (height < 0 || height > 64 || width < 0 || width > 64)
            return nb::none();
        slimcv::bindings::check_array_storage(image);
        const auto* input = static_cast<const std::uint8_t*>(image.data());
        const auto count = std::size_t(image.size());
        std::optional<slimcv::HoughEllipseResult> results;
        {
            nb::gil_scoped_release release;
            results = slimcv::hough_ellipse_bounded(input, count, int(height), int(width),
                threshold, accuracy, min_size, max_size);
        }
        if (!results)
            return nb::none();
        if (!results->has_foreground) {
            const Py_ssize_t shape[]{0, 6};
            return slimcv::bindings::empty_c_array<double>(shape);
        }
        const auto size = results->detections.size();
        const Py_ssize_t shape[]{Py_ssize_t(size)};
        auto array = slimcv::bindings::empty_c_array(dtype, shape, 1);
        if (size)
            std::memcpy(array.mutable_data(), results->detections.data(), size * sizeof(Record));
        return array;
    }, nb::arg("image").noconvert(), nb::arg("threshold"), nb::arg("accuracy"),
       nb::arg("min_size"), nb::arg("max_size"));
}
