#include "slimcv/pearson.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace {

bool beta_tail(double shape, double x, double& output, void* context) {
    nb::gil_scoped_acquire acquire;
    const auto& provider = *static_cast<const nb::callable*>(context);
    const auto value = provider(shape, x);
    if (value.is_none()) return false;
    output = nb::cast<double>(value);
    return true;
}

} // namespace

void bind_pearson(nb::module_& module) {
    module.def("pearson_f64", [](const slimcv::bindings::array& left, const slimcv::bindings::array& right,
                                 const nb::object& mask, nb::callable provider) -> nb::object {
        namespace bindings = slimcv::bindings;
        using Image = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;
        using Mask = slimcv::bindings::array_t<bool, slimcv::bindings::array::c_style>;
        if (left.ndim() < 1 || left.ndim() > 2 || !bindings::shapes_equal(left, right) ||
            !Image::check_(left) || !Image::check_(right) ||
            !bindings::is_aligned(left) || !bindings::is_aligned(right) ||
            left.size() < 2 || left.size() > (1 << 20))
            throw nb::value_error("Pearson requires matching bounded native aligned C-order float64 images");

        bindings::check_array_storage(left);
        bindings::check_array_storage(right);
        const std::uint8_t* selection = nullptr;
        if (!mask.is_none()) {
            if (!Mask::check_(mask))
                throw nb::type_error("Pearson mask must be a C-order Boolean array");
            const auto array = nb::borrow<slimcv::bindings::array>(mask);
            if (!bindings::shapes_equal(left, array) || !bindings::is_aligned(array))
                throw nb::value_error("Pearson mask must match image shape");
            bindings::check_array_storage(array);
            selection = static_cast<const std::uint8_t*>(array.data());
        }

        slimcv::PearsonResult result;
        const auto* a = static_cast<const double*>(left.data());
        const auto* b = static_cast<const double*>(right.data());
        const auto size = static_cast<std::size_t>(left.size());
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::pearson_corr_coeff(a, b, selection, size, result, {beta_tail, &provider});
        }
        if (!supported) return nb::none();
        return nb::make_tuple(result.correlation, result.p_value);
    }, nb::arg("left").noconvert(), nb::arg("right").noconvert(), nb::arg("mask").none(),
       nb::arg("beta_tail"));
}
