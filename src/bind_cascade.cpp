#ifdef SLIMCV_PRIVATE_CASCADE_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif
#include "slimcv/cascade.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace nb = nanobind;

void bind_cascade(nb::module_& module) {
    using slimcv::Cascade;
    using slimcv::CascadeDetection;
    nb::exception<slimcv::CascadeXmlError>(module, "_CascadeXmlError");
    module.def("_check_cascade_image_storage", &slimcv::bindings::check_array_storage);
    nb::class_<Cascade>(module, "_CascadeModel")
        .def(nb::new_([](const nb::bytes& xml, float eps) {
            return Cascade(std::string_view(xml.c_str(), xml.size()), eps);
        }))
        .def_rw("eps", &Cascade::eps)
        .def_rw("window_height", &Cascade::window_height)
        .def_rw("window_width", &Cascade::window_width)
        .def_rw("stages_number", &Cascade::stages_number)
        .def_rw("stumps_number", &Cascade::stumps_number)
        .def_rw("features_number", &Cascade::features_number)
        .def("detect", [](const Cascade& cascade,
                          const slimcv::bindings::array_t<float, slimcv::bindings::array::c_style>& integral,
                          const slimcv::bindings::array_t<float, slimcv::bindings::array::c_style>& scales, float step,
                          int neighbors, float threshold) {
            if (integral.ndim() != 2 || scales.ndim() != 1 ||
                integral.shape(0) > std::numeric_limits<int>::max() ||
                integral.shape(1) > std::numeric_limits<int>::max()) {
                throw nb::value_error("Invalid cascade integral image or scale array");
            }
            const auto rows = static_cast<int>(integral.shape(0));
            const auto columns = static_cast<int>(integral.shape(1));
            slimcv::bindings::check_array_storage(integral);
            slimcv::bindings::check_array_storage(scales);
            const auto* input = integral.data();
            const auto* first = scales.data();
            if (reinterpret_cast<std::uintptr_t>(input) % alignof(float) ||
                reinterpret_cast<std::uintptr_t>(first) % alignof(float)) {
                throw nb::value_error("Cascade integral image and scales must be aligned");
            }
            const std::vector<float> multipliers(first, first + scales.size());
            const Cascade snapshot(cascade);
            std::vector<CascadeDetection> boxes;
            {
                nb::gil_scoped_release release;
                boxes = snapshot.detect(input, rows, columns, multipliers, step, neighbors, threshold);
            }
            nb::list result;
            for (const auto& box : boxes) {
                nb::dict item;
                item["r"] = box.r;
                item["c"] = box.c;
                item["width"] = box.width;
                item["height"] = box.height;
                result.append(item);
            }
            return result;
        }, nb::arg("integral").noconvert(), nb::arg("scales").noconvert(),
           nb::arg("step"), nb::arg("neighbors"), nb::arg("threshold"));
}

#ifdef SLIMCV_PRIVATE_CASCADE_MODULE
NB_MODULE(cascade_private, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_cascade(module);
}
#endif
