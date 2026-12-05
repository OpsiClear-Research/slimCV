#include "slimcv/blob_detectors.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>

namespace nb = nanobind;

void bind_blob_detectors(nb::module_& module) {
    module.def("blob_detect", [](const slimcv::bindings::array& image, int method,
               const std::vector<std::array<double, 2>>& scales, bool scalar_sigma,
               double normalization, std::optional<double> threshold,
               std::optional<double> threshold_relative, double overlap,
               const std::array<std::size_t, 2>& exclude_border) -> nb::object {
        const auto dtype = image.dtype();
        const char kind = dtype.char_();
        if (!slimcv::bindings::is_exact_ndarray(image) || image.ndim() != 2 ||
            slimcv::bindings::has_metadata(dtype) || !slimcv::bindings::is_native_byteorder(dtype) ||
            !slimcv::bindings::is_aligned_c(image) || !image.writeable() ||
            (kind != 'B' && kind != 'f' && kind != 'd') || method < 0 || method > 2 ||
            (method == 2 && !scalar_sigma))
            throw nb::value_error("blob_detect requires an ordinary aligned native 2D image and method");
        slimcv::bindings::check_array_storage(image);
        const auto type = slimcv::bindings::pixel_type(dtype);
        if (std::size_t(dtype.itemsize()) != slimcv::pixel_size(type))
            throw nb::value_error("blob_detect requires the expected native dtype itemsize");
        const slimcv::BlobDetectionOptions options{static_cast<slimcv::BlobMethod>(method),
            scales, normalization, threshold, threshold_relative, overlap, exclude_border};
        const auto* input = image.data();
        const auto count = std::size_t(image.size()), height = std::size_t(image.shape(0)),
                   width = std::size_t(image.shape(1));
        std::optional<std::vector<slimcv::BlobDetection>> blobs;
        {
            nb::gil_scoped_release release;
            blobs = slimcv::blob_detect(input, count, type, height, width, options);
        }
        if (!blobs)
            return nb::none();

        const auto rows = Py_ssize_t(blobs->size());
        const Py_ssize_t columns = scalar_sigma ? 3 : 4;
        const auto copy_output = [&](auto example) -> nb::object {
            using T = decltype(example);
            slimcv::bindings::array_t<T> result({rows, columns});
            auto* output = result.mutable_data();
            for (const auto& blob : *blobs) {
                *output++ = T(blob.row);
                *output++ = T(blob.column);
                *output++ = T(blob.sigma[0]);
                if (!scalar_sigma)
                    *output++ = T(blob.sigma[1]);
            }
            return result;
        };
        if (rows && method != 2 && type == slimcv::PixelType::float32)
            return copy_output(float{});
        return copy_output(double{});
    }, nb::arg("image").noconvert(), nb::arg("method"), nb::arg("scales"), nb::arg("scalar_sigma"),
       nb::arg("normalization"), nb::arg("threshold"), nb::arg("threshold_relative"),
       nb::arg("overlap"), nb::arg("exclude_border"));
}
