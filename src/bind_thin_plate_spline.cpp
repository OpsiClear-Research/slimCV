#include "slimcv/thin_plate_spline.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;

namespace {

using Coordinates = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;

bool valid(const Coordinates& value) {
    if (value.ndim() != 2 || value.shape(1) != 2 ||
        reinterpret_cast<std::uintptr_t>(value.data()) % alignof(double)) return false;
    try {
        slimcv::bindings::check_array_storage(value);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

} // namespace

void bind_thin_plate_spline(nb::module_& module) {
    module.def("thin_plate_spline_fit", [](const Coordinates& src, const Coordinates& dst) -> nb::object {
        if (!valid(src) || !valid(dst) || src.shape(0) != dst.shape(0)) return nb::none();
        std::vector<double> weights;
        const auto* source = src.data();
        const auto* destination = dst.data();
        const auto size = static_cast<std::size_t>(src.shape(0));
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::thin_plate_spline_fit(source, destination, size, weights);
        }
        if (!supported) return nb::none();
        if (size > static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max()) - 3)
            throw nb::value_error("thin plate spline size overflow");
        slimcv::bindings::array_t<double> output({static_cast<Py_ssize_t>(size) + 3, Py_ssize_t{2}});
        std::copy(weights.begin(), weights.end(), output.mutable_data());
        return output;
    }, nb::arg("src").noconvert(), nb::arg("dst").noconvert());
    module.def("thin_plate_spline_apply", [](const Coordinates& src, const Coordinates& weights,
                                            const Coordinates& coords) -> nb::object {
        if (!valid(src) || !valid(weights) || !valid(coords) || weights.shape(0) != src.shape(0) + 3)
            return nb::none();
        const auto controls = static_cast<std::size_t>(src.shape(0));
        const auto points = static_cast<std::size_t>(coords.shape(0));
        const auto f64 = slimcv::bindings::dtype::of<double>();
        const bindings::ViewRequirements storage{.allow_buffers = false};
        const bindings::ValidatedView src_view(src, f64, "tps src changed during allocation", storage);
        const bindings::ValidatedView weights_view(weights, f64, "tps weights changed during allocation", storage);
        const bindings::ValidatedView coords_view(coords, f64, "tps coords changed during allocation", storage);
        slimcv::bindings::array_t<double> output({coords.shape(0), Py_ssize_t{2}});
        const bindings::ValidatedView out_view(output, f64, "tps output changed during allocation",
                                               {.writeable = true, .allow_buffers = false});
        const bool supported = bindings::ValidatedView::with_gil_released<const double, const double,
                                                                          const double, double>(
            [&](auto source, auto coefficients, auto coordinates, auto result) {
                return slimcv::thin_plate_spline_apply(source.data(), coefficients.data(), controls,
                    coordinates.data(), points, result.data());
            }, src_view, weights_view, coords_view, out_view);
        return supported ? nb::object(output) : nb::none();
    }, nb::arg("src").noconvert(), nb::arg("weights").noconvert(), nb::arg("coords").noconvert());
}
