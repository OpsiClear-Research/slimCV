#include "regular_seeds.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <limits>

namespace nb = nanobind;

void bind_regular_seeds(nb::module_& module) {
    module.def("regular_seeds_apply", [](slimcv::bindings::array output,
               const nb::tuple& grid, int workers) {
        namespace bindings = slimcv::bindings;
        if (workers < 1 || workers > 1024)
            throw nb::value_error("regular-seeds worker snapshot outside [1,1024]");
        if (output.ndim() > 32
                || grid.size() != std::size_t(output.ndim())
                || !(output.flags() & slimcv::bindings::array::c_style) || !output.writeable()) return false;
        const auto dtype = output.dtype();
        const auto kind = dtype.kind();
        const auto bytes = std::size_t(output.itemsize());
        using slimcv::detail::RegularSeedsType;
        RegularSeedsType type;
        if (kind == 'b' && bytes == 1) type = RegularSeedsType::boolean;
        else if (kind == 'i' || kind == 'u') {
            switch (bytes) {
                case 1: type = kind == 'i' ? RegularSeedsType::i8 : RegularSeedsType::u8; break;
                case 2: type = kind == 'i' ? RegularSeedsType::i16 : RegularSeedsType::u16; break;
                case 4: type = kind == 'i' ? RegularSeedsType::i32 : RegularSeedsType::u32; break;
                case 8: type = kind == 'i' ? RegularSeedsType::i64 : RegularSeedsType::u64; break;
                default: return false;
            }
        } else if (kind == 'f' && bytes == 4) type = RegularSeedsType::f32;
        else if (kind == 'f' && bytes == 8) type = RegularSeedsType::f64;
        else return false;
        if (!bindings::is_native_byteorder(dtype) || !bindings::is_aligned(output)) return false;
        bindings::check_array_storage(output);
        const auto ndim = output.ndim();
        std::array<Py_ssize_t, 32> shape_snap{};
        std::array<Py_ssize_t, 32> stride_snap{};
        for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            shape_snap[axis] = output.shape(axis);
            stride_snap[axis] = output.strides(axis);
        }
        std::array<slimcv::detail::RegularSeedsAxis, 32> axes;
        bool empty = false;
        for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            if (!nb::isinstance<nb::slice>(grid[axis]) || stride_snap[axis] < 0
                    || std::size_t(stride_snap[axis]) % bytes) return false;
            Py_ssize_t start, stop, step, count;
            if (PySlice_GetIndicesEx(grid[axis].ptr(), shape_snap[axis],
                    &start, &stop, &step, &count) < 0) throw nb::python_error();
            if (step <= 0) return false;
            axes[axis] = {std::size_t(start), std::size_t(step), std::size_t(count),
                          std::size_t(stride_snap[axis]) / bytes};
            empty = empty || count == 0;
        }
        // PySlice_GetIndicesEx can run Python __index__ hooks; revalidate output before writing.
        if (output.ndim() != ndim || !(output.flags() & slimcv::bindings::array::c_style) || !output.writeable() ||
                !output.dtype().is(dtype) || !bindings::is_aligned(output))
            throw nb::value_error("regular-seeds output changed during slice conversion");
        for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            if (output.shape(axis) != shape_snap[axis] || output.strides(axis) != stride_snap[axis])
                throw nb::value_error("regular-seeds output changed during slice conversion");
        }
        bindings::check_array_storage(output);
        const auto output_count = std::size_t(output.size());
        std::size_t selected = empty ? 0 : 1;
        if (!empty) for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            if (selected > output_count / axes[axis].count) return false;
            selected *= axes[axis].count;
        }
        if (selected > std::size_t(std::numeric_limits<std::int64_t>::max())
                || (type == RegularSeedsType::f32 && selected > (std::uint64_t(1) << 24))
                || (type == RegularSeedsType::f64 && selected > (std::uint64_t(1) << 53))) return false;
        const slimcv::detail::RegularSeedsGrid descriptor{
            axes.data(), std::size_t(ndim), selected, output_count};
        auto* destination = output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::detail::regular_seeds_assign(descriptor, destination, type, workers);
        }
        return true;
    }, nb::arg("output").noconvert(), nb::arg("grid").noconvert(), nb::arg("workers"));
}
