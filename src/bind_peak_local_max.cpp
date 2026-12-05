#include "slimcv/peak_local_max.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>

#include <algorithm>
#include <stdexcept>

namespace nb = nanobind;

namespace {

bool exact_array(const nb::handle array) {
    return slimcv::bindings::is_exact_ndarray(array);
}

void check_array(const slimcv::bindings::array& array) {
    if (!exact_array(array) || array.ndim() != 2 ||
        !slimcv::bindings::is_aligned_c(array) || !array.writeable() ||
        !slimcv::bindings::is_native_byteorder(array) ||
        slimcv::bindings::has_metadata(array.dtype()))
        throw nb::value_error("peak routines require aligned native C-order arrays");
    slimcv::bindings::check_array_storage(array);
}

void check_image(const slimcv::bindings::array& image) {
    check_array(image);
    const char code = image.dtype().char_();
    if (!((code == 'B' && image.itemsize() == 1) || (code == 'f' && image.itemsize() == Py_ssize_t(sizeof(float))) ||
          (code == 'd' && image.itemsize() == Py_ssize_t(sizeof(double)))) || image.size() < 1 || image.size() > 16777216 ||
        image.shape(0) > 65536 || image.shape(1) > 65536)
        throw nb::value_error("unsupported peak image dtype or extent");
}

template<class T>
std::vector<slimcv::PeakCoordinate> coordinates(const slimcv::bindings::array& corners) {
    const auto* data = static_cast<const T*>(corners.data());
    std::vector<slimcv::PeakCoordinate> result;
    result.reserve(std::size_t(corners.shape(0)));
    for (Py_ssize_t i = 0; i < corners.shape(0); ++i) {
        const auto row = data[2 * i], column = data[2 * i + 1];
        if (row < 1 || row > 65536 || column < 1 || column > 65536)
            throw std::overflow_error("corner coordinates outside native range");
        result.push_back({std::ptrdiff_t(row), std::ptrdiff_t(column)});
    }
    return result;
}

}  // namespace

void bind_peak_local_max(nb::module_& module) {
    module.def("peak_local_max_2d", [](const slimcv::bindings::array& image, const nb::object& label_arg,
        int distance, std::optional<double> absolute, std::optional<double> relative,
        std::array<int, 2> border, std::size_t max_peaks, std::size_t max_per_label,
        int norm, bool corner, bool indices, bool wide_relative_product, double p_norm) -> nb::object {
        check_image(image);
        if (norm < 0 || norm > 3)
            throw nb::value_error("unsupported peak norm");
        const int height = int(image.shape(0)), width = int(image.shape(1));
        slimcv::PeakLabels labels;
        if (!label_arg.is_none()) {
            if (!exact_array(label_arg))
                throw nb::value_error("unsupported peak label array");
            const auto array = nb::borrow<slimcv::bindings::array>(label_arg);
            check_array(array);
            if (array.shape(0) != height || array.shape(1) != width || array.dtype().kind() != 'i')
                throw nb::value_error("incompatible peak label array");
            if (array.itemsize() == 4)
                labels = static_cast<const std::int32_t*>(array.data());
            else if (array.itemsize() == 8)
                labels = static_cast<const std::int64_t*>(array.data());
            else
                throw nb::value_error("unsupported peak label dtype");
        }
        const char code = image.dtype().char_();
        const auto* data = image.data();
        const slimcv::LocalPeakOptions options{distance, absolute, relative, border, max_peaks, max_per_label,
                                                 static_cast<slimcv::PeakNorm>(norm), corner, wide_relative_product, p_norm};
        std::vector<slimcv::PeakCoordinate> points;
        try {
            nb::gil_scoped_release release;
            if (code == 'f')
                points = slimcv::peak_local_max(static_cast<const float*>(data), height, width, options, labels);
            else if (code == 'd')
                points = slimcv::peak_local_max(static_cast<const double*>(data), height, width, options, labels);
            else
                points = slimcv::peak_local_max(static_cast<const std::uint8_t*>(data), height, width, options, labels);
        } catch (const std::overflow_error&) {
            return nb::none();
        }
        if (!indices) {
            slimcv::bindings::array_t<bool> output(std::array<Py_ssize_t, 2>{height, width});
            auto* mask = output.mutable_data();
            std::fill_n(mask, std::size_t(height) * std::size_t(width), false);
            for (const auto& point : points)
                mask[point[0] * width + point[1]] = true;
            return output;
        }
        slimcv::bindings::array_t<Py_ssize_t> output(std::array<Py_ssize_t, 2>{Py_ssize_t(points.size()), 2});
        auto* coordinates = output.mutable_data();
        for (const auto& point : points) {
            *coordinates++ = point[0];
            *coordinates++ = point[1];
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("labels").none(), nb::arg("min_distance"), nb::arg("threshold_abs"),
       nb::arg("threshold_rel"), nb::arg("border"), nb::arg("max_peaks"), nb::arg("max_peaks_per_label"),
       nb::arg("norm"), nb::arg("corner"), nb::arg("indices"), nb::arg("wide_relative_product") = false,
       nb::arg("p_norm") = 2);

    module.def("corner_subpix_2d", [](const slimcv::bindings::array& image, const slimcv::bindings::array& corners,
        int window, double critical_dot, double critical_edge) -> nb::object {
        check_image(image);
        check_array(corners);
        const auto count = corners.shape(0);
        if (corners.shape(1) != 2 || count > 262144 || corners.dtype().kind() != 'i' ||
            !(corners.itemsize() == 4 || corners.itemsize() == 8))
            throw nb::value_error("unsupported corner coordinates");
        const bool wide_coordinates = corners.itemsize() == 8;
        const auto img_dtype = image.dtype();
        const auto corners_dtype = corners.dtype();
        const char code = img_dtype.char_();
        const int height = int(image.shape(0)), width = int(image.shape(1));
        const Py_ssize_t img_shape[]{height, width};
        const Py_ssize_t shape[]{count, 2};
        auto output = slimcv::bindings::empty_c_array(
            code == 'f' ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>(), shape, 2);
        slimcv::bindings::revalidate_array(image, img_dtype, img_shape, 2, true, true, true, false,
                                              "corner_subpix image changed during allocation");
        slimcv::bindings::revalidate_array(corners, corners_dtype, shape, 2, true, true, true, false,
                                              "corner_subpix corners changed during allocation");
        const auto* data = image.data();
        auto* dest = output.mutable_data();
        try {
            const auto points = wide_coordinates ? coordinates<std::int64_t>(corners) : coordinates<std::int32_t>(corners);
            nb::gil_scoped_release release;
            if (code == 'f')
                slimcv::corner_subpix_into(static_cast<const float*>(data), height, width, points.data(),
                    points.size(), window, critical_dot, critical_edge, static_cast<float*>(dest));
            else if (code == 'd')
                slimcv::corner_subpix_into(static_cast<const double*>(data), height, width, points.data(),
                    points.size(), window, critical_dot, critical_edge, static_cast<double*>(dest));
            else
                slimcv::corner_subpix_into(static_cast<const std::uint8_t*>(data), height, width, points.data(),
                    points.size(), window, critical_dot, critical_edge, static_cast<double*>(dest));
        } catch (const std::overflow_error&) {
            return nb::none();
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("corners").noconvert(), nb::arg("window_size"),
       nb::arg("critical_dot"), nb::arg("critical_edge"));
}
