#include "slimcv/hough_line.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

#include <cfenv>
#include <cmath>
#include <cstring>

namespace nb = nanobind;

namespace {

void check_theta(const slimcv::bindings::array& theta, const nb::object& ndarray) {
    if (!theta.type().is(ndarray) || theta.ndim() != 1 ||
        !theta.dtype().equal(slimcv::bindings::dtype::of<double>()))
        throw nb::value_error("hough_line requires ordinary float64 theta storage");
    slimcv::bindings::check_array_storage(theta);
    for (Py_ssize_t index = 0; index < theta.size(); ++index) {
        double angle;
        std::memcpy(&angle, theta.data(index), sizeof(angle));
        if (!std::isfinite(angle))
            throw nb::value_error("hough_line requires finite theta");
    }
}

bool aligned_c(const slimcv::bindings::array& value, std::size_t alignment) {
    return (value.flags() & slimcv::bindings::array::c_style) &&
           reinterpret_cast<std::uintptr_t>(value.data()) % alignment == 0;
}

const double* checked_trig(const slimcv::bindings::array& value, Py_ssize_t count) {
    if (value.ndim() != 1 || value.size() != count ||
        !value.dtype().equal(slimcv::bindings::dtype::of<double>()) || !aligned_c(value, alignof(double)))
        throw nb::value_error("hough_line requires aligned native trigonometric buffers");
    slimcv::bindings::check_array_storage(value);
    return static_cast<const double*>(value.data());
}

}  // namespace

void bind_hough_line(nb::module_& module) {
    const auto numpy = nb::module_::import_("numpy");
    const nb::object ndarray = numpy.attr("ndarray");
    const nb::object cosine = numpy.attr("cos");
    const nb::object sine = numpy.attr("sin");
    module.def("hough_line_check_theta", [ndarray](const slimcv::bindings::array& theta) {
        check_theta(theta, ndarray);
    }, nb::arg("theta").noconvert());

    module.def("hough_line_accumulate", [ndarray, cosine, sine](const slimcv::bindings::array& image,
               const slimcv::bindings::array& theta) {
        if (std::fegetround() != FE_TONEAREST)
            throw nb::value_error("hough_line requires round-to-nearest");
        if (!image.type().is(ndarray) || image.ndim() != 2 || !aligned_c(image, 1) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) &&
             !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())))
            throw nb::value_error("hough_line requires an ordinary C-order Boolean or uint8 image");
        const auto height = std::size_t(image.shape(0));
        const auto width = std::size_t(image.shape(1));
        const auto count = theta.size();
        const auto offset = slimcv::hough_line_offset(height, width, std::size_t(count));
        check_theta(theta, ndarray);
        if (!aligned_c(theta, alignof(double)))
            throw nb::value_error("hough_line requires aligned C-order theta");
        const auto cosines = nb::cast<slimcv::bindings::array>(cosine(theta));
        const auto sines = nb::cast<slimcv::bindings::array>(sine(theta));
        slimcv::bindings::array_t<std::uint64_t> accumulator({Py_ssize_t(2 * offset + 1), count});
        // Provider calls and output allocation precede final input buffer access.
        if (image.ndim() != 2 || image.shape(0) != Py_ssize_t(height) ||
            image.shape(1) != Py_ssize_t(width) || !aligned_c(image, 1) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) &&
             !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())))
            throw nb::value_error("hough_line image changed during preparation");
        slimcv::bindings::check_array_storage(image);
        const auto* cos_data = checked_trig(cosines, count);
        const auto* sin_data = checked_trig(sines, count);
        const auto* pixels = static_cast<const std::uint8_t*>(image.data());
        auto* votes = accumulator.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::hough_line_into(pixels, height * width, height, width, cos_data, sin_data,
                                      std::size_t(count), votes, std::size_t(2 * offset + 1) * count);
        }
        return accumulator;
    }, nb::arg("image").noconvert(), nb::arg("theta").noconvert());
}
