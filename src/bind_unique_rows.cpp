#include "unique_rows.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstdint>
#include <limits>

namespace nb = nanobind;

void bind_unique_rows(nb::module_& module) {
    module.def("unique_rows_apply", [](const slimcv::bindings::array& array, int workers) -> nb::object {
        if (workers < 1 || workers > 1024)
            throw nb::value_error("unique-rows worker snapshot outside [1,1024]");
        const auto in_dtype = array.dtype();
        if (array.ndim() != 2 || !(array.flags() & slimcv::bindings::array::c_style)
                || slimcv::bindings::has_object(in_dtype)) return nb::none();
        const auto columns = std::size_t(array.shape(1));
        const auto bytes = std::size_t(array.itemsize());
        const auto rows = std::size_t(array.shape(0));
        if (!bytes || !columns || columns > std::size_t(std::numeric_limits<Py_ssize_t>::max()) / bytes)
            return nb::none();
        const auto width = columns * bytes;
        if (rows > std::size_t(std::numeric_limits<Py_ssize_t>::max()) / width)
            return nb::none();
        slimcv::bindings::check_array_storage(array);
        auto output = slimcv::bindings::array_t<std::int64_t>(Py_ssize_t(rows));
        const Py_ssize_t in_shape[]{Py_ssize_t(rows), Py_ssize_t(columns)};
        slimcv::bindings::revalidate_array(array, in_dtype, in_shape, 2, true, false, false, false,
                                              "unique_rows input changed during allocation");
        auto* destination = output.mutable_data();
        const slimcv::detail::UniqueRowsInput input{
            static_cast<const unsigned char*>(array.data()), rows, width};
        std::size_t count;
        {
            nb::gil_scoped_release release;
            count = slimcv::detail::unique_rows_indices(input, destination, workers);
        }
        npy_intp extent = static_cast<npy_intp>(count);
        PyArray_Dims shape{&extent, 1};
        auto resized = nb::steal<nb::object>(PyArray_Resize(output.array_ptr(), &shape, 0, NPY_CORDER));
        if (!resized) throw nb::python_error();
        return output;
    }, nb::arg("array").noconvert(), nb::arg("workers"));
}
