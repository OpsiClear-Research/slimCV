#pragma once
#include <cstddef>

namespace slimcv::detail {
inline bool try_multiply(std::size_t a, std::size_t b, std::size_t limit, std::size_t& out) noexcept {
    if (b != 0 && a > limit / b) return false;
    out = a * b;
    return true;
}

inline bool try_add(std::size_t a, std::size_t b, std::size_t limit, std::size_t& out) noexcept {
    if (b > limit || a > limit - b) return false;
    out = a + b;
    return true;
}
}
