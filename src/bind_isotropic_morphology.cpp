#include "slimcv/isotropic_morphology.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <array>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;

namespace {

bool signaling_nan(double value) {
    std::uint64_t word;
    std::memcpy(&word, &value, sizeof(word));
    constexpr std::uint64_t exponent = UINT64_C(0x7ff0000000000000);
    constexpr std::uint64_t fraction = UINT64_C(0x000fffffffffffff);
    constexpr std::uint64_t quiet = UINT64_C(0x0008000000000000);
    return (word & exponent) == exponent && (word & fraction) && !(word & quiet);
}

bool contiguous_bool(const slimcv::bindings::array& array) {
    return array.dtype().equal(slimcv::bindings::dtype::of<bool>()) &&
           (array.flags() & slimcv::bindings::array::c_style) &&
           bindings::is_aligned(array);
}

}  // namespace

void bind_isotropic_morphology(nb::module_& module) {
    module.def("isotropic_morphology_mask", [](const slimcv::bindings::array& image, double radius,
               const std::vector<double>& spacing, int operation, const nb::object& out) -> nb::object {
        if (image.ndim() < 1 || image.ndim() > 3 || !contiguous_bool(image) ||
            spacing.size() != static_cast<std::size_t>(image.ndim()))
            throw nb::value_error("isotropic morphology requires a C-order mask and matching spacing");
        if (signaling_nan(radius) || std::fegetround() != FE_TONEAREST)
            return nb::none();

        bindings::check_array_storage(image);
        const auto rank = static_cast<std::size_t>(image.ndim());
        std::array<std::size_t, 3> shape{};
        for (std::size_t axis = 0; axis < rank; ++axis)
            shape[axis] = static_cast<std::size_t>(image.shape(axis));
        const auto count = static_cast<std::size_t>(image.size());

        if (out.is_none()) {
            auto result = bindings::empty_c_array(image.dtype(), image.shape(), int(rank));
            if (image.ndim() != result.ndim() || !contiguous_bool(image) ||
                !bindings::shapes_equal(image, result))
                throw nb::value_error("isotropic morphology mask changed during allocation");
            bindings::check_array_storage(image);
            const auto* input_data = static_cast<const std::uint8_t*>(image.data());
            auto* result_data = static_cast<std::uint8_t*>(result.mutable_data());
            {
                nb::gil_scoped_release release;
                slimcv::isotropic_morphology_into(
                    input_data, count, rank, shape.data(), spacing.data(), radius,
                    static_cast<slimcv::IsotropicOperation>(operation), result_data, count);
            }
            return result;
        }

        if (!nb::isinstance<slimcv::bindings::array>(out))
            throw nb::type_error("isotropic morphology out must be an ndarray");
        slimcv::bindings::array destination = nb::borrow<slimcv::bindings::array>(out);
        if (!contiguous_bool(destination) || !destination.writeable() ||
            !bindings::shapes_equal(image, destination))
            throw nb::value_error("isotropic morphology out must match the C-order mask");
        bindings::check_array_storage(destination);

        if (!bindings::spans_overlap(image, destination)) {
            const auto* input_data = static_cast<const std::uint8_t*>(image.data());
            auto* dest_data = static_cast<std::uint8_t*>(destination.mutable_data());
            {
                nb::gil_scoped_release release;
                slimcv::isotropic_morphology_into(
                    input_data, count, rank, shape.data(), spacing.data(), radius,
                    static_cast<slimcv::IsotropicOperation>(operation), dest_data, count);
            }
            return out;
        }

        auto result = bindings::empty_c_array(image.dtype(), image.shape(), int(rank));
        if (image.ndim() != result.ndim() || !contiguous_bool(image) ||
            !bindings::shapes_equal(image, result))
            throw nb::value_error("isotropic morphology mask changed during allocation");
        bindings::check_array_storage(image);
        if (!contiguous_bool(destination) || !destination.writeable() ||
            !bindings::shapes_equal(destination, result))
            throw nb::value_error("isotropic morphology out must match the C-order mask");
        bindings::check_array_storage(destination);
        const auto* input_data = static_cast<const std::uint8_t*>(image.data());
        auto* result_data = static_cast<std::uint8_t*>(result.mutable_data());
        {
            nb::gil_scoped_release release;
            slimcv::isotropic_morphology_into(
                input_data, count, rank, shape.data(), spacing.data(), radius,
                static_cast<slimcv::IsotropicOperation>(operation), result_data, count);
        }
        if (count) std::memcpy(destination.mutable_data(), result_data, count);
        return out;
    }, nb::arg("image").noconvert(), nb::arg("radius"), nb::arg("spacing"),
       nb::arg("operation"), nb::arg("out") = nb::none());
}
