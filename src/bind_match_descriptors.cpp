#include "slimcv/match_descriptors.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {

bool descriptor_array(const slimcv::bindings::array& array) {
    return slimcv::bindings::is_exact_ndarray(array) &&
           array.ndim() == 2 && array.shape(0) > 0 && array.shape(1) > 0 &&
           (array.flags() & slimcv::bindings::array::c_style) && array.dtype().kind() == 'b' &&
           array.itemsize() == 1;
}

} // namespace

void bind_match_descriptors(nb::module_& module) {
    module.def("match_descriptors_bool", [](nb::handle left, nb::handle right, double max_distance,
                                         bool cross_check, double max_ratio) -> nb::object {
        if (!nb::isinstance<slimcv::bindings::array>(left) || !nb::isinstance<slimcv::bindings::array>(right))
            return nb::none();
        const auto a = nb::borrow<slimcv::bindings::array>(left);
        const auto b = nb::borrow<slimcv::bindings::array>(right);
        if (!descriptor_array(a) || !descriptor_array(b) || a.shape(1) != b.shape(1) ||
            a.shape(0) > static_cast<Py_ssize_t>(slimcv::match_descriptors_max_rows) ||
            b.shape(0) > static_cast<Py_ssize_t>(slimcv::match_descriptors_max_rows) ||
            a.shape(1) > static_cast<Py_ssize_t>(slimcv::match_descriptors_max_width))
            return nb::none();
        try {
            slimcv::bindings::check_array_storage(a);
            slimcv::bindings::check_array_storage(b);
        } catch (const nanobind::builtin_exception& ) {
            return nb::none();
        }
        const auto* a_data = static_cast<const std::uint8_t*>(a.data());
        const auto* b_data = static_cast<const std::uint8_t*>(b.data());
        const auto a_rows = std::size_t(a.shape(0)), b_rows = std::size_t(b.shape(0));
        const auto width = std::size_t(a.shape(1));
        std::vector<slimcv::DescriptorMatch> matches;
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::match_descriptors_bool(
                a_data, a_rows, b_data, b_rows, width, {max_distance, cross_check, max_ratio}, matches);
        }
        if (!supported) return nb::none();

        const auto count = static_cast<Py_ssize_t>(matches.size());
        const auto stride = count ? static_cast<Py_ssize_t>(sizeof(std::intptr_t)) : 0;
        slimcv::bindings::array_t<std::intptr_t> output(slimcv::bindings::array::ShapeContainer{count, Py_ssize_t{2}},
                                         slimcv::bindings::array::StridesContainer{2 * stride, stride});
        auto* data = output.mutable_data();
        for (const auto& pair : matches) {
            *data++ = pair[0];
            *data++ = pair[1];
        }
        return output;
    }, nb::arg("left"), nb::arg("right"), nb::arg("max_distance").noconvert(),
       nb::arg("cross_check").noconvert(), nb::arg("max_ratio").noconvert());
}
