#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "slimcv/medial_axis.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cstring>

namespace nb = nanobind;

namespace {

bool plain_array(const nb::handle& input) {
    return slimcv::bindings::is_exact_ndarray(input);
}

bool bounded(const slimcv::bindings::array& array) {
    try {
        slimcv::bindings::check_array_storage(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

bool boolean_image(const slimcv::bindings::array& array) {
    return array.ndim() == 2 && array.dtype().equal(slimcv::bindings::dtype::of<bool>())
        && !slimcv::bindings::has_metadata(array.dtype())
        && (array.flags() & slimcv::bindings::array::c_style)
        && array.shape(0) > 0 && array.shape(1) > 0
        && std::size_t(array.shape(0)) <= slimcv::medial_axis_max_extent
        && std::size_t(array.shape(1)) <= slimcv::medial_axis_max_extent && bounded(array);
}

bool same_shape(const slimcv::bindings::array& a, const slimcv::bindings::array& b) {
    return a.ndim() == 2 && b.ndim() == 2 && a.shape(0) == b.shape(0) && a.shape(1) == b.shape(1);
}

nb::object prepare(const nb::handle& input, const nb::handle& mask) {
    if (!plain_array(input) || (!mask.is_none() && !plain_array(mask))) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    if (!boolean_image(image)) {
        return nb::none();
    }
    auto prepared = slimcv::bindings::empty_c_array<bool>({image.shape(0), image.shape(1)});
    if (!same_shape(image, prepared) || !boolean_image(image)) return nb::none();
    const std::uint8_t* mask_data = nullptr;
    if (!mask.is_none()) {
        const auto array = nb::borrow<slimcv::bindings::array>(mask);
        if (!same_shape(image, array) || !boolean_image(array)) return nb::none();
        mask_data = static_cast<const std::uint8_t*>(array.data());
    }
    static_assert(sizeof(bool) == 1);
    auto* output = reinterpret_cast<std::uint8_t*>(prepared.mutable_data());
    const auto* data = static_cast<const std::uint8_t*>(image.data());
    std::size_t foreground = 0;
    for (std::size_t i = 0; i < std::size_t(image.size()); ++i) {
        const auto selected = mask_data ? mask_data[i] : 1;
        // Normalize only the established Boolean domain. Other descriptors
        // and unchecked buffers stay on the compatibility route.
        if (data[i] > 1 || selected > 1) {
            return nb::none();
        }
        output[i] = static_cast<std::uint8_t>(data[i] & selected);
        foreground += output[i];
    }
    return nb::make_tuple(std::move(prepared), foreground);
}

template <class T>
bool valid_provider_buffer(const slimcv::bindings::array& array) {
    return (array.flags() & slimcv::bindings::array::c_style) && array.dtype().equal(slimcv::bindings::dtype::of<T>())
        && reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) == 0 && bounded(array);
}

slimcv::bindings::array_t<bool> ordered(const nb::handle& input, const nb::handle& field, const nb::handle& ties) {
    if (!plain_array(input) || !plain_array(field) || !plain_array(ties)) {
        throw nb::value_error("medial_axis requires ordinary ndarray provider values");
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    const auto distance = nb::borrow<slimcv::bindings::array>(field);
    const auto priority = nb::borrow<slimcv::bindings::array>(ties);
    if (!boolean_image(image) || !same_shape(image, distance) || priority.ndim() != 1
        || !valid_provider_buffer<double>(distance) || !valid_provider_buffer<std::int64_t>(priority)) {
        throw nb::value_error("medial_axis requires bounded matching EDT and permutation buffers");
    }
    const auto* image_data = static_cast<const std::uint8_t*>(image.data());
    const auto* distance_data = static_cast<const double*>(distance.data());
    const auto* priority_data = static_cast<const std::int64_t*>(priority.data());
    const auto distance_count = std::size_t(distance.size()), priority_count = std::size_t(priority.size());
    const auto rows = image.shape(0), columns = image.shape(1);
    std::vector<std::uint8_t> result;
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::medial_axis_ordered(
            image_data, distance_data, distance_count, priority_data, priority_count,
            std::size_t(rows), std::size_t(columns), result);
    }
    if (!supported) {
        throw nb::value_error("medial_axis requires finite distances and unique foreground priorities");
    }
    auto output = slimcv::bindings::empty_c_array<bool>({rows, columns});
    std::memcpy(output.mutable_data(), result.data(), result.size());
    return output;
}

}  // namespace

void bind_medial_axis(nb::module_& module) {
    module.def("medial_axis_prepare", &prepare, nb::arg("image"), nb::arg("mask").none());
    module.def("medial_axis_ordered", &ordered, nb::arg("prepared"), nb::arg("distance"), nb::arg("priorities"));
}
