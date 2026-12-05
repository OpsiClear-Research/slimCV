#pragma once
#include "bind_pixel_type.hpp"

namespace slimcv::bindings {

inline PixelType real_pixel_type(const dtype& dt) {
    return pixel_type(dt, true);
}

} // namespace slimcv::bindings
