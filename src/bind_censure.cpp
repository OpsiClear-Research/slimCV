#ifdef SLIMCV_PRIVATE_CENSURE_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/censure.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

namespace nb = nanobind;

void bind_censure(nb::module_& module) {
    module.def("censure_detect", [](const slimcv::bindings::array& image, int min_scale, int max_scale, int mode,
                                   double non_max_threshold, double line_threshold) -> nb::object {
        if (image.ndim() != 2 || !slimcv::bindings::is_aligned_c(image) || mode < 0 || mode > 2) {
            throw nb::value_error("invalid CENSURE input");
        }
        const bool single = image.dtype().equal(slimcv::bindings::dtype::of<float>());
        if ((!single && !image.dtype().equal(slimcv::bindings::dtype::of<double>())) ||
            !slimcv::bindings::is_native_byteorder(image)) {
            throw nb::value_error("CENSURE requires a native float32 or float64 image");
        }
        slimcv::bindings::check_array_storage(image);
        const auto rows = static_cast<std::size_t>(image.shape(0));
        const auto columns = static_cast<std::size_t>(image.shape(1));
        const slimcv::CensureOptions options{
            min_scale, max_scale, static_cast<slimcv::CensureMode>(mode), non_max_threshold, line_threshold,
        };
        const void* input = image.data();
        std::optional<std::vector<slimcv::CensureKeypoint>> result;
        {
            nb::gil_scoped_release release;
            if (single) {
                result = slimcv::censure_detect(static_cast<const float*>(input), rows, columns, options);
            } else {
                result = slimcv::censure_detect(static_cast<const double*>(input), rows, columns, options);
            }
        }
        if (!result) {
            return nb::none();
        }
        const auto count = static_cast<Py_ssize_t>(result->size());
        slimcv::bindings::array_t<Py_ssize_t> keypoints({count, Py_ssize_t{2}});
        slimcv::bindings::array_t<Py_ssize_t> scales(count);
        auto* coordinates = keypoints.mutable_data();
        auto* levels = scales.mutable_data();
        for (Py_ssize_t i = 0; i < count; ++i) {
            const auto& keypoint = (*result)[static_cast<std::size_t>(i)];
            coordinates[2 * i] = static_cast<Py_ssize_t>(keypoint.row);
            coordinates[2 * i + 1] = static_cast<Py_ssize_t>(keypoint.column);
            levels[i] = keypoint.scale;
        }
        return nb::make_tuple(keypoints, scales);
    }, nb::arg("image").noconvert(), nb::arg("min_scale"), nb::arg("max_scale"),
       nb::arg("mode"), nb::arg("non_max_threshold"), nb::arg("line_threshold"));
}

#ifdef SLIMCV_PRIVATE_CENSURE_MODULE
NB_MODULE(_wave18_censure, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_censure(module);
}
#endif
