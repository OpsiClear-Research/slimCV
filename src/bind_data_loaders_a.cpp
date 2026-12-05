#ifdef SLIMCV_DATA_LOADERS_A_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/data_loaders_a.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <vector>

namespace nb = nanobind;

void bind_data_loaders_a(nb::module_& module) {
    module.def("data_loaders_a_copy",
        [](const nb::bytes& payload, const slimcv::bindings::dtype& dtype,
           const std::vector<Py_ssize_t>& shape) {
            char* source = nullptr;
            Py_ssize_t bytes = 0;
            if (PyBytes_AsStringAndSize(payload.ptr(), &source, &bytes) != 0) {
                throw nb::python_error();
            }
            const auto itemsize = dtype.itemsize();
            if (itemsize <= 0 || bytes == 0 || bytes % itemsize != 0 ||
                slimcv::bindings::has_object(dtype)) {
                throw nb::value_error("expected a nonempty fixed-width sample buffer");
            }
            const auto items = bytes / itemsize;
            Py_ssize_t count = 1;
            for (const auto dimension : shape) {
                if (dimension <= 0 || dimension > items / count) {
                    throw nb::value_error("sample shape does not match its buffer");
                }
                count *= dimension;
            }
            if (count != items) {
                throw nb::value_error("sample shape does not match its buffer");
            }
            // Python bytes are immutable and the destination has no external owner.
            auto result = slimcv::bindings::array(dtype, shape);
            auto* destination = result.mutable_data();
            {
                nb::gil_scoped_release release;
                const auto size = static_cast<std::size_t>(bytes);
                slimcv::copy_sample_data_into(source, size, destination, size);
            }
            return result;
        },
        nb::arg("payload").noconvert(), nb::arg("dtype").noconvert(), nb::arg("shape"));
}

#ifdef SLIMCV_DATA_LOADERS_A_STANDALONE
NB_MODULE(_core, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_data_loaders_a(module);
}
#endif
