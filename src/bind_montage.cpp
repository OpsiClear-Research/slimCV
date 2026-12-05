#include <slimcv/montage.hpp>
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <limits>

namespace nb = nanobind;

void bind_montage(nb::module_& module) {
    module.def("montage_apply", [](const slimcv::bindings::array& input, const slimcv::bindings::array& fill,
               slimcv::bindings::array output, const std::array<std::size_t, 3>& grid, int workers) {
        if (workers < 1 || workers > 1024)
            throw nb::value_error("montage worker snapshot outside [1,1024]");
        if (input.ndim() != 4 || fill.ndim() != 1 || output.ndim() != 3
                || !output.owndata() || !output.writeable()
                || !(output.flags() & slimcv::bindings::array::c_style)
                || !(fill.flags() & slimcv::bindings::array::c_style)
                || !grid[0] || !grid[1]) return false;
        const auto dtype = input.dtype();
        const auto kind = dtype.kind();
        const auto bytes = std::size_t(input.itemsize());
        const bool pod = (kind == 'b' && bytes == 1)
            || ((kind == 'i' || kind == 'u') && (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8))
            || (kind == 'f' && (bytes == 2 || bytes == 4 || bytes == 8))
            || (kind == 'c' && (bytes == 8 || bytes == 16));
        if (!pod || !dtype.equal(fill.dtype()) || !dtype.equal(output.dtype())) return false;
        const auto images = std::size_t(input.shape(0));
        const auto rows = std::size_t(input.shape(1));
        const auto columns = std::size_t(input.shape(2));
        const auto channels = std::size_t(input.shape(3));
        const auto height = std::size_t(output.shape(0));
        const auto width = std::size_t(output.shape(1));
        if (std::size_t(fill.size()) < channels || std::size_t(output.shape(2)) != channels
                || grid[2] > height || grid[2] > width
                || (height-grid[2]) % grid[0] || (width-grid[2]) % grid[1]
                || (height-grid[2]) / grid[0] < grid[2]
                || (width-grid[2]) / grid[1] < grid[2]
                || (height-grid[2]) / grid[0] - grid[2] != rows
                || (width-grid[2]) / grid[1] - grid[2] != columns
                || (images && (images-1) / grid[1] >= grid[0])) return false;
        // All providers/callbacks precede this boundary. Validate the actual
        // three buffers once, then pass fixed byte descriptors without Python.
        slimcv::bindings::check_array_storage(input);
        slimcv::bindings::check_array_storage(fill);
        slimcv::bindings::check_array_storage(output);
        slimcv::detail::MontageInput descriptor{input.data(), {}, {}, bytes};
        const auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
        for (int axis = 0; axis < 4; ++axis) {
            descriptor.shape[axis] = std::size_t(input.shape(axis));
            descriptor.strides[axis] = input.strides(axis);
        }
        if (std::size_t(output.nbytes()) > limit || std::size_t(fill.nbytes()) > limit) return false;
        if (slimcv::bindings::spans_overlap(input, output)
                || slimcv::bindings::spans_overlap(fill, output)) return false;
        const auto* fill_data = fill.data();
        auto* destination = output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::detail::montage_into(descriptor, {grid[0],grid[1],grid[2]}, fill_data,
                                          {destination,height,width}, workers);
        }
        return true;
    }, nb::arg("input").noconvert(), nb::arg("fill").noconvert(),
       nb::arg("output").noconvert(), nb::arg("grid"), nb::arg("workers"));
}
