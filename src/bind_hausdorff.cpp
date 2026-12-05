#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include "slimcv/hausdorff.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

namespace nb = nanobind;

namespace {

bool mask_dtype(const slimcv::bindings::array& array) {
    return slimcv::bindings::array_t<bool, slimcv::bindings::array::c_style>::check_(array) ||
           slimcv::bindings::array_t<std::uint8_t, slimcv::bindings::array::c_style>::check_(array);
}

slimcv::HausdorffMask mask(const slimcv::bindings::array& array) {
    slimcv::bindings::check_array_storage(array);
    slimcv::HausdorffMask input{static_cast<const std::uint8_t*>(array.data()), {}};
    for (Py_ssize_t axis = 0; axis < array.ndim(); ++axis)
        input.shape[axis] = static_cast<std::size_t>(array.shape(axis));
    return input;
}

slimcv::bindings::array pair_point(const slimcv::HausdorffResult& result,
                     std::size_t side, Py_ssize_t rank) {
    const auto count = static_cast<Py_ssize_t>(result.count[side]);
    auto coordinates = slimcv::bindings::empty_c_array<Py_ssize_t>({rank, count});
    auto* data = coordinates.mutable_data();
    for (Py_ssize_t axis = 0; axis < rank; ++axis)
        for (Py_ssize_t i = 0; i < count; ++i)
            data[axis * count + i] = result.points[side][i][axis];
    return slimcv::bindings::array_view(
        coordinates, {rank}, {count * Py_ssize_t(sizeof(Py_ssize_t))},
        data + result.attaining[side]);
}

} // namespace

void bind_hausdorff(nb::module_& module) {
    module.def("hausdorff_mask", [](const slimcv::bindings::array& a, const slimcv::bindings::array& b, int mode) -> nb::object {
        if (a.ndim() < 1 || a.ndim() > 4 || a.ndim() != b.ndim() ||
            !mask_dtype(a) || !mask_dtype(b) || mode < 0 || mode > 2)
            throw nb::value_error("Hausdorff requires matching mask ranks and a supported mode");
        const auto operation = static_cast<slimcv::HausdorffOperation>(mode);
        slimcv::HausdorffResult result;
        const auto left = mask(a), right = mask(b);
        const auto rank = static_cast<std::size_t>(a.ndim());
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::hausdorff(left, right, rank, operation, result);
        }
        if (!supported) return nb::none();
        const bool both_nonempty = result.count[0] && result.count[1];
        if (operation == slimcv::HausdorffOperation::pair) {
            if (!both_nonempty) return nb::tuple();
            return nb::make_tuple(pair_point(result, 0, a.ndim()), pair_point(result, 1, a.ndim()));
        }
        if (!result.count[0] && !result.count[1]) return nb::int_(0);
        if (!both_nonempty) return nb::float_(result.distance);
        return slimcv::bindings::dtype::of<double>().attr("type")(result.distance);
    }, nb::arg("image0").noconvert(), nb::arg("image1").noconvert(), nb::arg("mode"));
}
