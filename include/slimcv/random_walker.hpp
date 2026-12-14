#pragma once

#include "convert.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace slimcv {

struct RandomWalkerOptions {
    static constexpr std::size_t max_rank = 4;
    double beta = 130;
    double tolerance = 1e-3;
    double probability_tolerance = 1e-3;
    std::array<double, max_rank> spacing{1, 1, 1, 1};  // In input axis order.
    bool return_probabilities = false;
};

struct RandomWalkerResult {
    std::size_t classes = 0;
    std::vector<std::int64_t> labels;
    std::vector<double> probabilities;
    bool convergence_warning = false;
    bool probability_warning = false;
};

// Aligned C-order 1D–4D scalar field (float64, float32, or uint8), and
// fixed-width integer markers. Markers must include positive seeds and zeros.
// Positive seed values map in increasing order to classes 1, ..., classes;
// ties select the first class. Full probabilities have shape (classes, *shape).
// Nullopt denotes unsupported or numerically degenerate inputs. Independent
// classes can run in parallel; each Jacobi-preconditioned CG solve is ordered.
std::optional<RandomWalkerResult> random_walker(
    const void* data, PixelType data_type, const void* markers, PixelType marker_type,
    const std::vector<std::size_t>& shape, const RandomWalkerOptions& options = {});

namespace detail {
// Bindings can allocate the final class-major output once the seed count is known.
std::optional<RandomWalkerResult> random_walker_with_output(
    const void* data, PixelType data_type, const void* markers, PixelType marker_type,
    const std::vector<std::size_t>& shape, const RandomWalkerOptions& options,
    double* (*allocate)(void*, std::size_t classes), void* context);
}  // namespace detail

}  // namespace slimcv
