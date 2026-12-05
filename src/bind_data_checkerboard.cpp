#include <slimcv/data_checkerboard.hpp>

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

#include <stdexcept>

namespace nb = nanobind;

void bind_data_checkerboard(nb::module_& module) {
    module.def("data_checkerboard", []() {
        slimcv::bindings::array_t<std::uint8_t> result(
            {static_cast<Py_ssize_t>(slimcv::data_checkerboard_rows),
             static_cast<Py_ssize_t>(slimcv::data_checkerboard_columns)});
        auto* output = result.mutable_data();
        nb::gil_scoped_release release;
        if (!slimcv::data_checkerboard_u8_into(output, slimcv::data_checkerboard_elements)) {
            throw std::runtime_error("data_checkerboard failed");
        }
        return result;
    });
}
