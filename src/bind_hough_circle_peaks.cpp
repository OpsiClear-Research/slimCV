#include "slimcv/hough_circle_peaks.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

#include <cstdint>

namespace nb = nanobind;

void bind_hough_circle_peaks(nb::module_& module) {
    module.def("hough_circle_peak_check_radii", [](const slimcv::bindings::array& radii) {
        slimcv::bindings::check_array_storage(radii);
    }, nb::arg("radii").noconvert());
    module.def("hough_circle_peak_indices", [](const slimcv::bindings::array& votes, int min_xdistance,
               int min_ydistance, std::optional<double> threshold) -> nb::object {
        if (!slimcv::bindings::is_exact_ndarray(votes) || votes.ndim() != 3 ||
            !slimcv::bindings::is_aligned_c(votes) ||
            slimcv::bindings::has_metadata(votes.dtype()) ||
            !slimcv::bindings::is_native_byteorder(votes.dtype()) ||
            !votes.dtype().equal(slimcv::bindings::dtype::of<double>()) || votes.shape(0) < 1 || votes.shape(0) > 16 ||
            votes.shape(1) < 1 || votes.shape(1) > 256 || votes.shape(2) < 1 || votes.shape(2) > 256)
            throw nb::value_error("hough_circle_peaks requires a bounded ordinary float64 volume");
        slimcv::bindings::check_array_storage(votes);

        const int count = int(votes.shape(0));
        const int height = int(votes.shape(1)), width = int(votes.shape(2));
        const auto* data = static_cast<const double*>(votes.data());
        const auto plane_size = std::size_t(height * width);
        std::vector<std::vector<slimcv::HoughCirclePeak>> planes;
        planes.reserve(count);
        {
            nb::gil_scoped_release release;
            for (int i = 0; i < count; ++i) {
                auto peaks = slimcv::hough_circle_peak_indices(data + i * plane_size, plane_size,
                    height, width, min_xdistance, min_ydistance, threshold);
                if (!peaks)
                    break;
                planes.push_back(std::move(*peaks));
            }
        }
        if (planes.size() != std::size_t(count))
            return nb::none();
        nb::list result;
        for (const auto& peaks : planes) {
            const auto size = Py_ssize_t(peaks.size());
            slimcv::bindings::array_t<double> intensity(size);
            slimcv::bindings::array_t<std::intptr_t> x(size), y(size);
            auto* intensity_data = intensity.mutable_data();
            auto* x_data = x.mutable_data();
            auto* y_data = y.mutable_data();
            for (Py_ssize_t i = 0; i < size; ++i) {
                intensity_data[i] = peaks[i].vote;
                x_data[i] = peaks[i].column;
                y_data[i] = peaks[i].row;
            }
            result.append(nb::make_tuple(std::move(intensity), std::move(x), std::move(y)));
        }
        return result;
    }, nb::arg("votes").noconvert(), nb::arg("min_xdistance"), nb::arg("min_ydistance"), nb::arg("threshold"));
}
