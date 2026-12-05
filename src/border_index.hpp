#pragma once

#include <algorithm>
#include <cstddef>

namespace slimcv::detail {

template <class Border>
inline std::ptrdiff_t map_border_index(std::ptrdiff_t x, std::size_t length, Border mode) noexcept {
    const auto n = static_cast<std::ptrdiff_t>(length);
    if (x >= 0 && x < n) return x;
    if (mode == Border::constant) return -1;
    if (mode == Border::nearest) return std::clamp(x, std::ptrdiff_t(0), n - 1);
    if (mode == Border::wrap) {
        x %= n;
        return x < 0 ? x + n : x;
    }
    if (n == 1) return 0;
    const auto period = (mode == Border::reflect) ? 2 * n : 2 * (n - 1);
    x %= period;
    if (x < 0) x += period;
    if (x < n) return x;
    return (mode == Border::reflect) ? (period - 1 - x) : (period - x);
}

} // namespace slimcv::detail
