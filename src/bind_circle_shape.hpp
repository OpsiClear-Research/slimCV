#pragma once

#include "bind_array_storage.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace slimcv::bindings {

template<class T> bool circle_shape_values(const array& value, std::intptr_t& height, std::intptr_t& width) {
    const auto* data = static_cast<const unsigned char*>(value.data());
    std::intptr_t bounds[2];
    for (std::size_t i = 0; i < 2; ++i) {
        T item; std::memcpy(&item, data + std::ptrdiff_t(i) * value.strides(0), sizeof(T));
        if constexpr (std::is_unsigned_v<T>) {
            if constexpr (sizeof(T) >= sizeof(std::intptr_t)) if (item > T(std::numeric_limits<std::intptr_t>::max())) return false;
        } else if constexpr (sizeof(T) > sizeof(std::intptr_t)) {
            if (item < T(std::numeric_limits<std::intptr_t>::min()) || item > T(std::numeric_limits<std::intptr_t>::max())) return false;
        }
        bounds[i] = std::intptr_t(item);
    }
    height = bounds[0]; width = bounds[1]; return true;
}

template<class NativeByteOrder>
bool integer_shape(const nanobind::object& object, std::intptr_t& height, std::intptr_t& width, NativeByteOrder native_byte_order) {
    namespace nb = nanobind;
    if (PyTuple_CheckExact(object.ptr())) {
        if (PyTuple_GET_SIZE(object.ptr()) != 2) return false;
        auto* a = PyTuple_GET_ITEM(object.ptr(), 0); auto* b = PyTuple_GET_ITEM(object.ptr(), 1);
        if (!PyLong_CheckExact(a) || !PyLong_CheckExact(b)) return false;
        height = PyLong_AsSsize_t(a); if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        width = PyLong_AsSsize_t(b); if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        return true;
    }
    if (!nb::isinstance<array>(object)) return false;
    const auto value = nb::borrow<array>(object);
    if (value.ndim() != 1 || value.size() < 2 || !native_byte_order(value)) return false;
    const auto kind = value.dtype().kind(); const auto bytes = value.itemsize();
    if ((kind != 'i' && kind != 'u') || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8)) return false;
    check_array_storage(value);
    if (kind == 'i') {
        if (bytes == 1) return circle_shape_values<std::int8_t>(value, height, width);
        if (bytes == 2) return circle_shape_values<std::int16_t>(value, height, width);
        if (bytes == 4) return circle_shape_values<std::int32_t>(value, height, width);
        return circle_shape_values<std::int64_t>(value, height, width);
    }
    if (bytes == 1) return circle_shape_values<std::uint8_t>(value, height, width);
    if (bytes == 2) return circle_shape_values<std::uint16_t>(value, height, width);
    if (bytes == 4) return circle_shape_values<std::uint32_t>(value, height, width);
    return circle_shape_values<std::uint64_t>(value, height, width);
}

} // namespace slimcv::bindings
