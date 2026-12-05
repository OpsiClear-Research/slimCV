#include <slimcv/line_nd.hpp>
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <limits>
#include <vector>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
using slimcv::detail::LineNDType;

slimcv::bindings::dtype float16_dtype() {
    return slimcv::bindings::dtype("float16");
}

bool vector(const nb::object& object, slimcv::detail::LineNDVector& output) {
    if (!nb::isinstance<slimcv::bindings::array>(object)) return false;
    const auto array = nb::borrow<slimcv::bindings::array>(object);
    // A separate direct builtin entry is a boundary too. Public conversion
    // supplies owned C arrays; snapshots are read before releasing the GIL.
    if (array.ndim() > 1 || !array.owndata() || !(array.flags() & slimcv::bindings::array::c_style)
            || !bindings::is_native_byteorder(array.dtype())) return false;
    const char kind = array.dtype().kind();
    const auto bytes = array.itemsize();
    LineNDType type;
    if (kind == 'f' && bytes == 2) type = LineNDType::float16;
    else if (kind == 'f' && bytes == 4) type = LineNDType::float32;
    else if (kind == 'f' && bytes == 8) type = LineNDType::float64;
    else if (kind == 'i' && bytes == 1) type = LineNDType::int8;
    else if (kind == 'u' && bytes == 1) type = LineNDType::uint8;
    else if (kind == 'i' && bytes == 8) type = LineNDType::int64;
    else if (kind == 'u' && bytes == 8) type = LineNDType::uint64;
    else return false;
    output = {array.data(), std::size_t(array.size()),
              array.ndim() ? array.strides(0) : bytes, type};
    return true;
}
}

void bind_line_nd(nb::module_& module) {
    module.def("draw_line_nd", [](const nb::object& start, const nb::object& stop,
                                bool endpoint, bool integer, int workers, bool scalar_modulo_native) -> nb::object {
        if (workers < 1 || workers > 1024) throw nb::value_error("line ND worker snapshot outside [1,1024]");
        slimcv::detail::LineNDVector first{}, last{};
        if (!vector(start, first) || !vector(stop, last) || first.type != last.type) return nb::none();
        const bool first_scalar = nb::borrow<slimcv::bindings::array>(start).ndim() == 0;
        const bool last_scalar = nb::borrow<slimcv::bindings::array>(stop).ndim() == 0;
        if (first_scalar != last_scalar || (first_scalar && first.type != LineNDType::float64)) return nb::none();
        slimcv::detail::LineNDPlan plan;
        if (!slimcv::detail::line_nd_prepare(first, last, endpoint, integer, plan,
                scalar_modulo_native ? slimcv::detail::LineNDScalarPromotion::weak_input
                                     : slimcv::detail::LineNDScalarPromotion::legacy_float64)) return nb::none();
        const bool scalar = first_scalar;
        const auto dtype = integer ? slimcv::bindings::dtype::of<std::intptr_t>()
            : plan.precision == LineNDType::float16 ? float16_dtype()
            : plan.precision == LineNDType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const auto bytes = dtype.itemsize();
        if (plan.points > std::size_t(std::numeric_limits<Py_ssize_t>::max())
                          / std::size_t(bytes) / plan.dimensions) return nb::none();
        const auto points = Py_ssize_t(plan.points), dimensions = Py_ssize_t(plan.dimensions);
        std::vector<Py_ssize_t> shape, strides;
        Py_ssize_t point_step, dimension_step;
        if (scalar) {
            shape = {points}; strides = {points ? bytes : 0};
            point_step = bytes; dimension_step = bytes;
        } else if (integer) {
            shape = {dimensions, points};
            if (!points) strides = {0, 0};
            else if (dimensions > 1 && points > 1) strides = {bytes, dimensions * bytes};
            else strides = {points * bytes, bytes};
            dimension_step = strides[0]; point_step = strides[1];
        } else {
            shape = {points, dimensions};
            strides = points ? std::vector<Py_ssize_t>{dimensions * bytes, bytes}
                             : std::vector<Py_ssize_t>{0, 0};
            point_step = strides[0]; dimension_step = strides[1];
        }
        slimcv::bindings::array base(dtype, shape, strides);
        auto* output = base.mutable_data();
        slimcv::detail::LineNDFPEvents events;
        {
            nb::gil_scoped_release release;
            events = slimcv::detail::line_nd_into(plan, output, point_step,
                                                   dimension_step, workers);
        }
        return nb::make_tuple(base, events.divide_underflow, events.multiply_underflow);
    }, nb::arg("start"), nb::arg("stop"), nb::arg("endpoint"), nb::arg("integer"), nb::arg("workers"), nb::arg("scalar_modulo_native"));
}
