#include <slimcv/order_angles_golden_ratio.hpp>

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cfenv>
#include <cstring>
#include <limits>
#include <optional>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

namespace nb = nanobind;
namespace {
using slimcv::ComponentsView;
using slimcv::PixelType;

std::optional<ComponentsView> view(const slimcv::bindings::array& array) {
    if (array.ndim() != 1 || array.shape(0) > 16) return std::nullopt;
    const auto dtype = array.dtype();
    const auto kind = dtype.kind();
    const auto item = array.itemsize();
    ComponentsView result;
    if (kind == 'f' && item == 2) {
        result.type = PixelType::float32;
        result.half = true;
    } else if (dtype.char_() == 'g') {
        return std::nullopt;
    } else {
        try {
            result.type = slimcv::bindings::pixel_type(dtype, false);
        } catch (const nanobind::builtin_exception& ) {
            return std::nullopt;
        }
    }

    const auto base = array.base();
    if (base && (PyMemoryView_Check(base.ptr()) || PyByteArray_CheckExact(base.ptr())))
        return std::nullopt;
    slimcv::bindings::check_array_storage(array);
    result.data = array.data();
    result.shape = {static_cast<std::size_t>(array.shape(0))};
    result.strides = {array.strides(0)};
    result.swap = !slimcv::bindings::is_native_byteorder(array.dtype());
    return result;
}

template<class T> T load(const ComponentsView& array, std::size_t i) {
    T result;
    const auto* source = static_cast<const char*>(array.data) + std::ptrdiff_t(i) * array.strides[0];
    std::memcpy(&result, source, sizeof(result));
    if (array.swap) {
        auto* bytes = reinterpret_cast<unsigned char*>(&result);
        std::reverse(bytes, bytes + sizeof(result));
    }
    return result;
}

template<class Word>
bool normal_or_zero(Word word, Word smallest_normal, Word limit) {
    // Classify the raw IEEE magnitude. Even a signaling NaN must not touch FP
    // state before the selected upstream generator begins.
    const auto magnitude = word & (std::numeric_limits<Word>::max() >> 1);
    return magnitude == 0 || (magnitude >= smallest_normal && magnitude <= limit);
}

template<class T> bool signed_angle(T angle) {
    return angle >= -360 && angle <= 360;
}

bool supported_value(const ComponentsView& array, std::size_t i) {
    if (array.half)
        return normal_or_zero<std::uint16_t>(load<std::uint16_t>(array, i), 0x0400, 0x5da0);
    switch (array.type) {
    case PixelType::boolean: return load<std::uint8_t>(array, i) <= 1;
    case PixelType::int8:
    case PixelType::uint8: return true;
    case PixelType::int16: return signed_angle(load<std::int16_t>(array, i));
    case PixelType::int32: return signed_angle(load<std::int32_t>(array, i));
    case PixelType::int64: return signed_angle(load<std::int64_t>(array, i));
    case PixelType::uint16: return load<std::uint16_t>(array, i) <= 360;
    case PixelType::uint32: return load<std::uint32_t>(array, i) <= 360;
    case PixelType::uint64: return load<std::uint64_t>(array, i) <= 360;
    case PixelType::float32:
        return normal_or_zero<std::uint32_t>(load<std::uint32_t>(array, i), 0x00800000, 0x43b40000);
    case PixelType::float64:
        return normal_or_zero<std::uint64_t>(load<std::uint64_t>(array, i),
                                             UINT64_C(0x0010000000000000), UINT64_C(0x4076800000000000));
    }
    return false;
}

struct State {
    slimcv::bindings::array owner;
    slimcv::GoldenAngleOrder order;
    std::int64_t first;

    State(const slimcv::bindings::array& array, const ComponentsView& input, bool weak)
        : owner(array),
          order(input, weak ? slimcv::GoldenScalarPolicy::weak_input
                            : slimcv::GoldenScalarPolicy::wide),
          first(order.begin()) {}
};
}

void bind_order_angles_golden_ratio(nb::module_& module) {
    nb::class_<State>(module, "GoldenAngleState")
        .def_prop_ro("first", [](const State& state) { return state.first; })
        .def_prop_ro("worker_budget", [](const State& state) { return state.order.worker_budget(); })
        .def_prop_ro("remaining_indices", [](const State& state) { return state.order.remaining(); });
    module.def("_order_angles_begin", [](const slimcv::bindings::array& array, bool weak) -> nb::object {
        if (std::fegetround() != FE_TONEAREST) return nb::none();
        const auto input = view(array);
        if (!input) return nb::none();
        for (std::size_t i = 0; i < input->shape[0]; ++i)
            if (!supported_value(*input, i)) return nb::none();
        return nb::cast(State(array, *input, weak));
    }, nb::arg("input").noconvert(), nb::arg("weak"));
    module.def("_order_angles_resume", [](State& state) { return state.order.resume(); });
    module.def("_order_angles_next", [](State& state, const slimcv::bindings::array& array) {
        const auto input = view(array);
        if (!input || std::fegetround() != FE_TONEAREST)
            throw nb::value_error("golden-angle live input left the native domain");
        for (auto i : state.order.remaining()) {
            if (i >= input->shape[0] || !supported_value(*input, i))
                throw nb::value_error("golden-angle live input left the native domain");
        }
        return state.order.next(*input);
    }, nb::arg("state"), nb::arg("live").noconvert());
}