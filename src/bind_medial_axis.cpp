#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "slimcv/medial_axis.hpp"
#include "skeletonize_internal.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"


namespace nb = nanobind;

namespace {

bool plain_array(const nb::handle& input) {
    return PyArray_Check(input.ptr());
}

bool bounded(const slimcv::bindings::array& array) {
    try {
        slimcv::bindings::check_array_storage_with_buffers(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

bool boolean_image(const slimcv::bindings::array& array) {
    return array.ndim() == 2 && array.dtype().equal(slimcv::bindings::dtype::of<bool>())
        && (array.flags() & slimcv::bindings::array::c_style)
        && array.shape(0) > 0 && array.shape(1) > 0 && bounded(array);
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
    namespace b = slimcv::bindings;
    const auto rows = image.shape(0), columns = image.shape(1);
    const b::ValidatedView fg(image, b::dtype::of<bool>(), "medial_axis foreground changed during allocation");
    const b::ValidatedView edt(distance, b::dtype::of<double>(), "medial_axis distance changed during allocation");
    const b::ValidatedView ties_view(priority, b::dtype::of<std::int64_t>(), "medial_axis priorities changed during allocation");
    auto output = b::empty_c_array<bool>({rows, columns});
    const b::ValidatedView result(output, b::dtype::of<bool>(), "medial_axis output changed during allocation",
                                  {.writeable = true});
    const bool supported = b::ValidatedView::with_gil_released<const std::uint8_t, const double,
        const std::int64_t, std::uint8_t>([&](auto mask, auto field_values, auto ranks, auto out) {
        return slimcv::detail::medial_axis_ordered_into(mask.data(), field_values.data(), field_values.size(),
            ranks.data(), ranks.size(), static_cast<std::size_t>(rows), static_cast<std::size_t>(columns),
            out.data(), false);
    }, fg, edt, ties_view, result);
    if (!supported) {
        throw nb::value_error("medial_axis requires finite distances and unique foreground priorities");
    }
    return output;
}

}  // namespace

void bind_medial_axis(nb::module_& module) {
    module.def("medial_axis_prepare", &prepare, nb::arg("image"), nb::arg("mask").none());
    module.def("medial_axis_ordered", &ordered, nb::arg("prepared"), nb::arg("distance"), nb::arg("priorities"));
}
