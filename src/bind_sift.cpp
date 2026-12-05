#include "slimcv/sift.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace nb = nanobind;

namespace {
using slimcv::PixelType;

PixelType sift_pixel_type(const slimcv::bindings::dtype& type) {
    if (type.char_() == 'g') throw nb::value_error("Unsupported SIFT input dtype");
    try {
        return slimcv::bindings::pixel_type(type);
    } catch (const nanobind::builtin_exception& ) {
        throw nb::value_error("Unsupported SIFT input dtype");
    }
}

void check_storage(const slimcv::bindings::array& array) {
    if (array.ndim() != 2 || !slimcv::bindings::is_aligned_c(array) ||
        !slimcv::bindings::is_native_byteorder(array) ||
        array.shape(0) > std::numeric_limits<int>::max() ||
        array.shape(1) > std::numeric_limits<int>::max())
        throw nb::value_error("SIFT requires a contiguous 2-D native-endian array");
    slimcv::bindings::check_array_storage(array);
}

std::size_t descriptor_columns(int n_hist, int n_ori) {
    if (n_hist < 0 || n_ori < 0)
        throw nb::value_error("Invalid SIFT descriptor dimensions");
    const auto h = static_cast<std::size_t>(n_hist);
    const auto o = static_cast<std::size_t>(n_ori);
    if (h > 0 && h > std::numeric_limits<std::size_t>::max() / h)
        throw std::overflow_error("SIFT descriptor size overflow");
    const std::size_t sq = h * h;
    if (sq > 0 && o > std::numeric_limits<std::size_t>::max() / sq)
        throw std::overflow_error("SIFT descriptor size overflow");
    return sq * o;
}

slimcv::bindings::array descriptors(const std::vector<std::uint8_t>& bytes, Py_ssize_t rows, std::size_t columns) {
    if (rows < 0 || columns > static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()) ||
        (columns > 0 && static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() / columns) ||
        bytes.size() != static_cast<std::size_t>(rows) * columns)
        throw nb::value_error("SIFT descriptor size mismatch");
    slimcv::bindings::array_t<std::uint8_t> output(slimcv::bindings::array::ShapeContainer{rows, Py_ssize_t(columns)});
    if (!bytes.empty()) std::copy(bytes.begin(), bytes.end(), output.mutable_data());
    return output;
}

int index(double val) {
    if (!(val >= 0 && val <= std::numeric_limits<int>::max()) || val != int(val))
        throw nb::value_error("Expected a SIFT scale or octave index");
    return int(val);
}
} // namespace

void bind_sift(nb::module_& module) {
    module.def("sift", [](const slimcv::bindings::array& image, int upsampling, int n_octaves, int n_scales,
                          double sigma_min, double sigma_in, double c_dog, double c_edge,
                          int n_bins, double lambda_ori, double c_max, double lambda_descr,
                          int n_hist, int n_ori, bool describe, nb::object stored) -> nb::object {
        check_storage(image);
        const auto in_dtype = image.dtype();
        const Py_ssize_t in_shape[]{image.shape(0), image.shape(1)};
        const auto type = sift_pixel_type(in_dtype);
        const slimcv::SiftOptions options{upsampling, n_octaves, n_scales, sigma_min, sigma_in,
                                             c_dog, c_edge, n_bins, lambda_ori, c_max, lambda_descr,
                                             n_hist, n_ori};
        const int height = int(in_shape[0]), width = int(in_shape[1]);
        if (!stored.is_none()) {
            const auto descr_cols = descriptor_columns(n_hist, n_ori);
            const auto array = nb::cast<slimcv::bindings::array>(stored);
            check_storage(array);
            if (array.shape(1) != 6 || !array.dtype().is(slimcv::bindings::dtype::of<double>()))
                throw nb::value_error("Invalid SIFT keypoint array");
            const auto* input = static_cast<const double*>(array.data());
            const auto key_rows = array.shape(0);
            std::vector<slimcv::SiftKeypoint> keys;
            keys.reserve(static_cast<std::size_t>(key_rows));
            for (Py_ssize_t i = 0; i < key_rows; ++i, input += 6)
                keys.push_back({input[0], input[1], input[2], input[3], index(input[4]), index(input[5])});
            slimcv::bindings::revalidate_array(image, in_dtype, in_shape, 2, true, true, false, false,
                                                  "SIFT image changed during keypoint conversion");
            const void* image_data = image.data();
            std::vector<std::uint8_t> output;
            bool zero_norm = false;
            {
                nb::gil_scoped_release unlock;
                output = slimcv::sift_extract(image_data, height, width, type, options, keys, &zero_norm);
            }
            if (zero_norm) throw nb::value_error("SIFT requires nonzero finite descriptor norms");
            return descriptors(output, key_rows, descr_cols);
        }
        const std::size_t descr_cols = describe ? descriptor_columns(n_hist, n_ori) : 0;
        const void* image_data = image.data();
        slimcv::SiftResult result;
        {
            nb::gil_scoped_release unlock;
            result = slimcv::sift_detect(image_data, height, width, type, options, describe);
        }
        if (result.descriptor_has_zero_norm)
            throw nb::value_error("SIFT requires nonzero finite descriptor norms");
        const auto count = static_cast<Py_ssize_t>(result.keypoints.size());
        slimcv::bindings::array_t<double> positions(slimcv::bindings::array::ShapeContainer{count, Py_ssize_t(2)});
        slimcv::bindings::array_t<double> sigmas(count), orientations(count);
        slimcv::bindings::array_t<std::intptr_t> scales(count), octaves(count);
        auto* xy = positions.mutable_data();
        auto* sigma = sigmas.mutable_data();
        auto* angle = orientations.mutable_data();
        auto* scale = scales.mutable_data();
        auto* octave = octaves.mutable_data();
        for (const auto& key : result.keypoints) {
            *xy++ = key.row;
            *xy++ = key.col;
            *sigma++ = key.sigma;
            *angle++ = key.orientation;
            *scale++ = key.scale;
            *octave++ = key.octave;
        }
        nb::object values = nb::none();
        if (describe) values = descriptors(result.descriptors, count, descr_cols);
        return nb::make_tuple(positions, sigmas, orientations, scales, octaves, values,
                              result.promoted_positions, result.multiple_orientations);
    }, nb::arg("image"), nb::arg("upsampling"), nb::arg("n_octaves"), nb::arg("n_scales"),
       nb::arg("sigma_min"), nb::arg("sigma_in"), nb::arg("c_dog"), nb::arg("c_edge"),
       nb::arg("n_bins"), nb::arg("lambda_ori"), nb::arg("c_max"), nb::arg("lambda_descr"),
       nb::arg("n_hist"), nb::arg("n_ori"), nb::arg("describe"), nb::arg("stored").none());
}
