#include "slimcv/hough_line_peaks.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nb = nanobind;

namespace {

template<class T>
void check_array(const slimcv::bindings::array& value, int rank) {
    if (!slimcv::bindings::is_exact_ndarray(value) || value.ndim() != rank ||
        !slimcv::bindings::is_native_byteorder(value) ||
        !value.dtype().equal(slimcv::bindings::dtype::of<T>()) || !(value.flags() & slimcv::bindings::array::c_style) ||
        reinterpret_cast<std::uintptr_t>(value.data()) % alignof(T))
        throw nb::value_error("hough_line_peaks requires aligned native C-order arrays");
    slimcv::bindings::check_array_storage(value);
}

bool finite(const slimcv::bindings::array& value) {
    const auto* data = static_cast<const double*>(value.data());
    return std::all_of(data, data + value.size(), [](double item) { return std::isfinite(item); });
}

}  // namespace

void bind_hough_line_peaks(nb::module_& module) {
    module.def("hough_line_peak_indices", [](const slimcv::bindings::array& accumulator, const slimcv::bindings::array& angles,
               const slimcv::bindings::array& distances, int distance_radius, int angle_radius,
               std::optional<double> threshold) -> nb::object {
        check_array<std::uint64_t>(accumulator, 2);
        check_array<double>(angles, 1);
        check_array<double>(distances, 1);
        const auto height = accumulator.shape(0);
        const auto width = accumulator.shape(1);
        if (height < 1 || height > 1024 || width < 1 || width > 512 ||
            distances.size() != height || angles.size() != width)
            throw nb::value_error("hough_line_peaks accumulator shape and coordinate lengths differ");
        if (!finite(angles) || !finite(distances))
            return nb::none();
        const auto* input = static_cast<const std::uint64_t*>(accumulator.data());
        const auto count = std::size_t(accumulator.size());
        std::vector<slimcv::HoughLinePeak> peaks;
        try {
            nb::gil_scoped_release release;
            peaks = slimcv::hough_line_peak_indices(input, count, int(height), int(width),
                distance_radius, angle_radius, threshold);
        } catch (const std::overflow_error&) {
            return nb::none();
        }
        const auto size = Py_ssize_t(peaks.size());
        slimcv::bindings::array_t<std::uint64_t> votes(size);
        slimcv::bindings::array_t<std::int32_t> rows(size), columns(size);
        auto* counts = votes.mutable_data();
        auto* row = rows.mutable_data();
        auto* column = columns.mutable_data();
        for (std::size_t i = 0; i < peaks.size(); ++i) {
            counts[i] = peaks[i].votes;
            row[i] = peaks[i].distance;
            column[i] = peaks[i].angle;
        }
        return nb::make_tuple(votes, rows, columns);
    }, nb::arg("hspace").noconvert(), nb::arg("angles").noconvert(), nb::arg("dists").noconvert(),
       nb::arg("min_distance"), nb::arg("min_angle"), nb::arg("threshold"));
}
