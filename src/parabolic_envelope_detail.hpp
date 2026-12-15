#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace slimcv::detail {

inline bool parabolic_hidden_int(
    std::int64_t a_pos,
    std::int64_t b_pos,
    std::int64_t c_pos,
    std::int64_t a_cost,
    std::int64_t b_cost,
    std::int64_t c_cost) noexcept {
    // Exact integer-squared cross-multiplication for 0 <= a_pos < b_pos < c_pos < 65536.
    const std::int64_t lhs =
        (b_cost - a_cost + (b_pos * b_pos - a_pos * a_pos)) * (c_pos - b_pos);
    const std::int64_t rhs =
        (c_cost - b_cost + (c_pos * c_pos - b_pos * b_pos)) * (b_pos - a_pos);
    return lhs >= rhs;
}

inline double parabolic_intersection(
    std::ptrdiff_t p,
    std::ptrdiff_t q,
    double fp,
    double fq,
    double scale) noexcept {
    if (scale == 0.0) {
        return fq < fp ? -std::numeric_limits<double>::infinity()
                       : std::numeric_limits<double>::infinity();
    }
    const double dp = static_cast<double>(p);
    const double dq = static_cast<double>(q);
    return 0.5 * ((dq + dp) + (fq - fp) / (scale * (dq - dp)));
}

} // namespace slimcv::detail
