#include "slimcv/remove_objects_by_distance.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>

namespace nb = nanobind;

namespace {

using Norm = slimcv::ObjectDistanceNorm;
using Shape = std::array<std::size_t, slimcv::object_distance_max_rank>;

bool ordinary_array(const slimcv::bindings::array& array) {
    const auto dtype = array.dtype();
    return slimcv::bindings::is_aligned_c(array) && array.writeable() &&
           slimcv::bindings::is_native_byteorder(dtype) &&
           !slimcv::bindings::has_metadata(dtype);
}

template<class T>
nb::object filter(const slimcv::bindings::array& image, const Shape& shape,
                  const std::vector<double>& spacing, double radius, Norm norm,
                  const slimcv::bindings::array* priority) {
    const auto rank = static_cast<std::size_t>(image.ndim());
    const auto count = static_cast<std::size_t>(image.size());
    const auto priority_count = priority ? static_cast<std::size_t>(priority->size()) : 0;
    const auto img_dtype = image.dtype();
    Py_ssize_t dims[slimcv::object_distance_max_rank]{};
    for (std::size_t i = 0; i < rank; ++i) dims[i] = Py_ssize_t(shape[i]);
    auto output = slimcv::bindings::empty_c_array(img_dtype, dims, int(rank));
    slimcv::bindings::revalidate_array(image, img_dtype, dims, Py_ssize_t(rank), true, true, true, false,
                                          "remove_objects_by_distance image changed during allocation");
    if (priority) {
        const Py_ssize_t p_shape[]{Py_ssize_t(priority_count)};
        slimcv::bindings::revalidate_array(*priority, slimcv::bindings::dtype::of<double>(), p_shape, 1,
                                              true, true, true, false,
                                              "remove_objects_by_distance priority changed during allocation");
    }
    const auto* labels = static_cast<const T*>(image.data());
    const auto* scores = priority ? static_cast<const double*>(priority->data()) : nullptr;
    auto* result = static_cast<T*>(output.mutable_data());
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::remove_objects_by_distance_into(
            labels, count, rank, shape.data(), spacing.data(), radius, norm,
            scores, priority_count, result, count);
    }
    if (supported)
        return output;
    return nb::none();
}

}  // namespace

void bind_remove_objects_by_distance(nb::module_& module) {
    module.def("remove_objects_by_distance_integer",
        [](nb::handle labels, double radius, double p_norm, const std::vector<double>& spacing,
           nb::handle scores) -> nb::object {
            if (!slimcv::bindings::is_exact_ndarray(labels) ||
                !(0 <= radius && radius <= 1048576) || std::fegetround() != FE_TONEAREST)
                return nb::none();
            Norm norm;
            if (p_norm == 1)
                norm = Norm::manhattan;
            else if (p_norm == 2)
                norm = Norm::euclidean;
            else if (std::isinf(p_norm) && p_norm > 0)
                norm = Norm::chebyshev;
            else
                return nb::none();

            const auto image = nb::borrow<slimcv::bindings::array>(labels);
            if (image.ndim() < 1 || image.ndim() > Py_ssize_t(slimcv::object_distance_max_rank) ||
                spacing.size() != static_cast<std::size_t>(image.ndim()) ||
                !ordinary_array(image))
                return nb::none();
            Shape shape{};
            std::size_t count = 1;
            for (std::size_t axis = 0; axis < spacing.size(); ++axis) {
                const double factor = spacing[axis];
                const auto extent = image.shape(axis);
                if (!(1.0 / 16 <= factor && factor <= 16) || std::trunc(factor * 16) != factor * 16 ||
                    extent <= 0 || extent > static_cast<Py_ssize_t>(slimcv::object_distance_max_extent))
                    return nb::none();
                shape[axis] = static_cast<std::size_t>(extent);
                if (count > slimcv::object_distance_max_elements / shape[axis])
                    return nb::none();
                count *= shape[axis];
            }

            slimcv::bindings::array priority = nb::steal<slimcv::bindings::array>(nullptr);
            const slimcv::bindings::array* priority_ptr = nullptr;
            if (!scores.is_none()) {
                if (!slimcv::bindings::is_exact_ndarray(scores))
                    return nb::none();
                priority = nb::borrow<slimcv::bindings::array>(scores);
                if (priority.ndim() != 1 || priority.size() <= 0 ||
                    priority.dtype().char_() != 'd' ||
                    !priority.dtype().equal(slimcv::bindings::dtype::of<double>()) || !ordinary_array(priority))
                    return nb::none();
                priority_ptr = &priority;
            }
            slimcv::bindings::check_array_storage(image);
            if (priority_ptr)
                slimcv::bindings::check_array_storage(priority);

            const auto dtype = image.dtype();
#define SLIMCV_DISTANCE_DTYPE(T)                                                  \
            if (dtype.equal(slimcv::bindings::dtype::of<T>()))                                     \
                return filter<T>(image, shape, spacing, radius, norm, priority_ptr)
            SLIMCV_DISTANCE_DTYPE(std::int8_t);
            SLIMCV_DISTANCE_DTYPE(std::uint8_t);
            SLIMCV_DISTANCE_DTYPE(std::int16_t);
            SLIMCV_DISTANCE_DTYPE(std::uint16_t);
            SLIMCV_DISTANCE_DTYPE(std::int32_t);
            SLIMCV_DISTANCE_DTYPE(std::uint32_t);
            SLIMCV_DISTANCE_DTYPE(std::int64_t);
            SLIMCV_DISTANCE_DTYPE(std::uint64_t);
#undef SLIMCV_DISTANCE_DTYPE
            return nb::none();
        }, nb::arg("label_image"), nb::arg("min_distance").noconvert(),
        nb::arg("p_norm").noconvert(), nb::arg("spacing"), nb::arg("priority").none());
}
