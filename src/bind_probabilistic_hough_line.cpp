#include "slimcv/probabilistic_hough_line.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cfenv>

namespace nb = nanobind;

void bind_probabilistic_hough_line(nb::module_& module) {
    const auto ordinary = [](const slimcv::bindings::array& value, int ndim) {
        return slimcv::bindings::is_exact_ndarray(value) && value.ndim() == ndim &&
               slimcv::bindings::is_aligned_c(value) &&
               !slimcv::bindings::has_metadata(value.dtype()) &&
               slimcv::bindings::is_native_byteorder(value.dtype());
    };
    module.def("probabilistic_hough_foreground", [ordinary](const slimcv::bindings::array& image) -> nb::object {
        if (!ordinary(image, 2) ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) && !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())) ||
            image.shape(0) < 1 || image.shape(0) > 256 || image.shape(1) < 1 || image.shape(1) > 256)
            throw nb::value_error("probabilistic_hough_line requires a bounded ordinary byte mask");
        slimcv::bindings::check_array_storage(image);
        if (std::fegetround() != FE_TONEAREST)
            return nb::none();
        const auto* bytes = static_cast<const std::uint8_t*>(image.data());
        const auto size = image.size();
        std::size_t count = 0;
        for (Py_ssize_t i = 0; i < size; ++i)
            count += bytes[i] != 0;
        if (count > 4096)
            return nb::none();
        return nb::int_(count);
    }, nb::arg("image").noconvert());
    module.def("probabilistic_hough_check_theta", [](const slimcv::bindings::array& theta) {
        slimcv::bindings::check_array_storage(theta);
    }, nb::arg("theta").noconvert());
    module.def("probabilistic_hough_line_ordered", [ordinary](const slimcv::bindings::array& image, const slimcv::bindings::array& cosines,
               const slimcv::bindings::array& sines, const slimcv::bindings::array& permutation, int threshold, int line_length, int line_gap) {
        if (!ordinary(image, 2) || image.shape(0) < 1 || image.shape(0) > 256 ||
            image.shape(1) < 1 || image.shape(1) > 256 ||
            (!image.dtype().equal(slimcv::bindings::dtype::of<bool>()) && !image.dtype().equal(slimcv::bindings::dtype::of<std::uint8_t>())) ||
            !ordinary(cosines, 1) || !ordinary(sines, 1) || cosines.size() != sines.size() ||
            !cosines.dtype().equal(slimcv::bindings::dtype::of<double>()) || !sines.dtype().equal(slimcv::bindings::dtype::of<double>()) ||
            !ordinary(permutation, 1) || !permutation.dtype().equal(slimcv::bindings::dtype::of<std::intptr_t>()))
            throw nb::value_error("probabilistic_hough_line requires ordinary mask, trig and permutation storage");
        for (const auto* value : {&image, &cosines, &sines, &permutation})
            slimcv::bindings::check_array_storage(*value);

        const auto* mask = static_cast<const std::uint8_t*>(image.data());
        const auto* c = static_cast<const double*>(cosines.data());
        const auto* s = static_cast<const double*>(sines.data());
        const auto* order = static_cast<const std::intptr_t*>(permutation.data());
        const auto size = std::size_t(image.size());
        const auto height = int(image.shape(0)), width = int(image.shape(1));
        const auto angles = std::size_t(cosines.size()), count = std::size_t(permutation.size());
        std::vector<slimcv::ProbabilisticHoughSegment> lines;
        {
            nb::gil_scoped_release release;
            lines = slimcv::probabilistic_hough_line_ordered(mask, size, height, width, c, s, angles,
                order, count, threshold, line_length, line_gap);
        }
        nb::list result;
        for (const auto& line : lines)
            result.append(nb::make_tuple(nb::make_tuple(line.first.x, line.first.y),
                                         nb::make_tuple(line.second.x, line.second.y)));
        return result;
    }, nb::arg("image").noconvert(), nb::arg("cosines").noconvert(), nb::arg("sines").noconvert(),
       nb::arg("permutation").noconvert(), nb::arg("threshold"), nb::arg("line_length"), nb::arg("line_gap"));
}
