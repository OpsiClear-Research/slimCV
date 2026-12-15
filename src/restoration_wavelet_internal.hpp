#pragma once

#include <algorithm>
#include <cstddef>

namespace slimcv::detail {

// img_as_float is linear except at the most negative signed integer. Widen
// before subtraction to avoid signed overflow; a flat image has no measurable
// range ratio, so use the dtype's conversion factor rather than 0 / 0.
inline double wavelet_sigma_scale(double minimum, double maximum, double dtype_max) {
    const double scale = 1.0 / dtype_max;
    const double span = maximum - minimum;
    const double converted = std::max(-1.0, maximum * scale) - std::max(-1.0, minimum * scale);
    return span > 0 && converted > 0 ? converted / span : scale;
}

template<class T>
void clip_integer_wavelet(T* output, std::size_t count, bool negative) {
    const T lower = negative ? T(-1) : T(0);
    for (std::size_t i = 0; i < count; ++i)
        output[i] = std::clamp(output[i], lower, T(1));
}

}  // namespace slimcv::detail
