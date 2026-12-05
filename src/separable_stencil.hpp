#pragma once

#include "border_index.hpp"
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace slimcv::detail {

inline std::pair<std::size_t, std::size_t> axis_layout(
    const std::size_t* shape, std::size_t ndim, std::size_t axis) noexcept {
    std::size_t stride = 1;
    for (std::size_t d = axis + 1; d < ndim; ++d) stride *= shape[d];
    return {shape[axis], stride};
}

inline auto axis_layout(const std::vector<std::size_t>& shape, std::size_t axis) noexcept {
    return axis_layout(shape.data(), shape.size(), axis);
}

template<class Border>
inline std::pair<std::ptrdiff_t, std::ptrdiff_t> border_pair(
    std::ptrdiff_t center, std::ptrdiff_t distance, std::size_t length, Border mode) noexcept {
    return {map_border_index(center - distance, length, mode),
            map_border_index(center + distance, length, mode)};
}

template<class Border>
inline void fill_border_map(std::span<std::ptrdiff_t> map, std::ptrdiff_t first,
                            std::size_t length, Border mode) noexcept {
    for (std::size_t i = 0; i < map.size(); ++i)
        map[i] = map_border_index(first + std::ptrdiff_t(i), length, mode);
}

enum class FoldedPointMode { weighted, unit, paired };

// samples(j) supplies the pair at distance radius - j. The unit mode keeps
// Sobel smoothing's unweighted addition; all modes evaluate the center tap.
template<FoldedPointMode Mode = FoldedPointMode::weighted, class Samples>
inline auto folded_point(double center, double center_weight, const double* weights,
                         std::size_t radius, const Samples& samples,
                         bool antisymmetric = false, std::size_t start = 0,
                         const double* derivative_weights = nullptr, std::size_t derivative_start = 0) {
    double sum = center * center_weight;
    double derivative_sum = 0.;
    if constexpr (Mode == FoldedPointMode::paired)
        derivative_sum = center * derivative_weights[radius];
    for (std::size_t j = 0; j < radius; ++j) {
        const auto [left, right] = samples(j);
        if constexpr (Mode == FoldedPointMode::unit) {
            sum += left + right;
        } else if (j >= start) {
            sum += (antisymmetric ? left - right : left + right) * weights[j];
        }
        if constexpr (Mode == FoldedPointMode::paired) {
            if (j >= derivative_start) derivative_sum += (left - right) * derivative_weights[j];
        }
    }
    if constexpr (Mode == FoldedPointMode::paired) return std::pair{sum, derivative_sum};
    else return sum;
}

// The caller handles empty-chain copies and any source/destination aliasing.
template<class Input, class Output, class Pass>
inline bool run_pass_chain(const Input* input, Output* output, Output* scratch,
                           std::size_t passes, Pass&& pass) {
    if (!passes) return true;
    auto* destination = passes % 2 ? output : scratch;
    if (!pass(std::size_t{0}, input, destination)) return false;
    for (std::size_t i = 1; i < passes; ++i) {
        const Output* current = destination;
        destination = (passes - i) % 2 ? output : scratch;
        if (!pass(i, current, destination)) return false;
    }
    return true;
}

} // namespace slimcv::detail
