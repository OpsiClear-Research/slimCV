#pragma once

#include "slimcv/convert.hpp"
#include "bind_helpers.hpp"

namespace slimcv::bindings {

inline bool dtype_matches(const dtype& a, const dtype& b) {
    return a.is(b) || (a.itemsize() == b.itemsize() && a.kind() == b.kind() && a.equal(b));
}

inline slimcv::PixelType pixel_type(const dtype& dt, bool require_native = true) {
    using Type = slimcv::PixelType;
    const auto kind = dt.kind();
    const auto size = dt.itemsize();
    if (require_native && size > 1 && !is_native_byteorder(dt))
        throw nanobind::type_error("native byte order is required");
    if (kind == 'b' && size == 1) return Type::boolean;
    if (kind == 'u') {
        if (size == 1) return Type::uint8;
        if (size == 2) return Type::uint16;
        if (size == 4) return Type::uint32;
        if (size == 8) return Type::uint64;
    }
    if (kind == 'i') {
        if (size == 1) return Type::int8;
        if (size == 2) return Type::int16;
        if (size == 4) return Type::int32;
        if (size == 8) return Type::int64;
    }
    if (kind == 'f') {
        if (size == 4) return Type::float32;
        if (size == 8) return Type::float64;
    }
    throw nanobind::type_error("unsupported dtype for native conversion");
}

} // namespace slimcv::bindings
