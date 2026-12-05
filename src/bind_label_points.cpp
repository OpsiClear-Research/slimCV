#include "label_points.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace nb = nanobind;

void bind_label_points(nb::module_& module) {
    module.def("label_points_apply", [](const nb::tuple& indices,
               const nb::tuple& shape, int workers) -> nb::object {
        namespace bindings = slimcv::bindings;
        if (workers < 1 || workers > 1024)
            throw nb::value_error("label-points worker snapshot outside [1,1024]");
        if (shape.size() == 0 || shape.size() > 32 || indices.size() != shape.size()) return nb::none();
        std::vector<Py_ssize_t> sizes;
        std::vector<std::size_t> dimensions;
        std::size_t count = 1;
        for (const auto value : shape) {
            if (!PyLong_CheckExact(value.ptr())) return nb::none();
            int overflow = 0;
            const auto size = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
            if (overflow || size < 0) return nb::none();
            sizes.push_back(Py_ssize_t(size));
            dimensions.push_back(std::size_t(size));
        }
        for (const auto size : dimensions) if (!size) { count = 0; break; }
        if (count) for (const auto size : dimensions) {
            if (size > std::size_t(std::numeric_limits<Py_ssize_t>::max()) / sizeof(std::uint64_t) / count)
                return nb::none();
            count *= size;
        }
        std::vector<slimcv::bindings::array> owners;
        owners.reserve(indices.size());
        std::size_t points = 0;
        for (std::size_t axis = 0; axis < indices.size(); ++axis) {
            if (!nb::isinstance<slimcv::bindings::array>(indices[axis])) return nb::none();
            auto array = nb::borrow<slimcv::bindings::array>(indices[axis]);
            if (array.ndim() != 1 || array.dtype().kind() != 'i' || array.itemsize() != 8 ||
                !bindings::is_native_byteorder(array.dtype()) || !bindings::is_aligned(array) ||
                (array.strides(0) % static_cast<Py_ssize_t>(alignof(std::int64_t))) != 0)
                return nb::none();
            if (!axis) points = std::size_t(array.size());
            else if (std::size_t(array.size()) != points) return nb::none();
            bindings::check_array_storage(array);
            owners.push_back(std::move(array));
        }
        // Allocate before acquiring raw pointers, then revalidate owners.
        auto output = bindings::empty_c_array<std::uint64_t>(sizes.data(), static_cast<int>(sizes.size()), true);
        std::vector<const std::int64_t*> axes;
        std::vector<std::ptrdiff_t> strides;
        axes.reserve(owners.size());
        strides.reserve(owners.size());
        for (const auto& array : owners) {
            if (array.ndim() != 1 || array.dtype().kind() != 'i' || array.itemsize() != 8 ||
                !bindings::is_native_byteorder(array.dtype()) || !bindings::is_aligned(array) ||
                (array.strides(0) % static_cast<Py_ssize_t>(alignof(std::int64_t))) != 0 ||
                std::size_t(array.size()) != points)
                throw nb::value_error("label-points index storage changed during allocation");
            bindings::check_array_storage(array);
            axes.push_back(static_cast<const std::int64_t*>(array.data()));
            strides.push_back(array.strides(0));
        }
        const slimcv::detail::LabelPointsInput input{
            axes.data(), strides.data(), dimensions.data(), dimensions.size(), points, count};
        auto* destination = output.mutable_data();
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted = slimcv::detail::label_points_into(input, destination, workers);
        }
        if (!accepted) return nb::none();
        return std::move(output);
    }, nb::arg("indices").noconvert(), nb::arg("shape").noconvert(), nb::arg("workers"));
}
