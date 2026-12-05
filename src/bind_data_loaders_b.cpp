#ifdef SLIMCV_DATA_LOADERS_B_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/data_loaders_b.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {
slimcv::bindings::array materialize(const nb::bytes& pixels, const slimcv::bindings::dtype& dtype,
                      const std::vector<Py_ssize_t>& shape) {
    const auto item_size = dtype.itemsize();
    const auto kind = dtype.kind();
    if (!((kind == 'u' && item_size == 1) || (kind == 'f' && item_size == 4))) {
        throw nb::type_error("sample pixels require uint8 or float32");
    }
    if (shape.empty() || shape.size() > 3) {
        throw nb::value_error("sample shape must have one to three dimensions");
    }
    // The private decoder publishes immutable bytes, so the source allocation
    // stays bounded and stable throughout the copy.
    const auto size = PyBytes_GET_SIZE(pixels.ptr());
    auto expected = item_size;
    for (const auto extent : shape) {
        if (extent <= 0 || extent > size / expected) {
            throw nb::value_error("sample buffer does not match shape");
        }
        expected *= extent;
    }
    if (expected != size) {
        throw nb::value_error("sample buffer does not match shape");
    }
    slimcv::bindings::array result(dtype, shape);
    const auto rows = static_cast<std::size_t>(shape.front());
    const auto count = static_cast<std::size_t>(size);
    const auto* source = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(pixels.ptr()));
    auto* destination = static_cast<std::uint8_t*>(result.mutable_data());
    {
        nb::gil_scoped_release release;
        slimcv::copy_data_rows(source, count, destination, count, rows, count / rows);
    }
    return result;
}
} // namespace

void bind_data_loaders_b(nb::module_& module) {
    module.def("data_loaders_b_materialize", &materialize,
               nb::arg("pixels").noconvert(), nb::arg("dtype").noconvert(),
               nb::arg("shape"));
}

#ifdef SLIMCV_DATA_LOADERS_B_STANDALONE
NB_MODULE(_data_loaders_b_native, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_data_loaders_b(module);
}
#endif
