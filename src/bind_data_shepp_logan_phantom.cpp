#include <slimcv/data_shepp_logan_phantom.hpp>

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

#include <stdexcept>

namespace nb = nanobind;

void bind_data_shepp_logan_phantom(nb::module_& module) {
    module.def("data_shepp_logan_phantom", []() {
        slimcv::bindings::array_t<double> result(
            {static_cast<Py_ssize_t>(slimcv::data_shepp_logan_phantom_rows),
             static_cast<Py_ssize_t>(slimcv::data_shepp_logan_phantom_columns)});
        auto* output = result.mutable_data();
        nb::gil_scoped_release release;
        if (!slimcv::data_shepp_logan_phantom_f64_into(output, slimcv::data_shepp_logan_phantom_elements)) {
            throw std::runtime_error("data_shepp_logan_phantom failed");
        }
        return result;
    });
}
