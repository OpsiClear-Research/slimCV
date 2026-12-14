#pragma once

#include "gaussian_nd.hpp"
#include <cstddef>
#include <span>

namespace slimcv {

enum class EdgeFilter { sobel, prewitt, scharr };

// Positive, row-major spatial extents (rank 1..4). The aligned output must
// have the same shape and be disjoint from input. Float32 stays float32;
// all other real inputs produce float64, with integer intensities normalized.
// A nonnegative axis selects its signed derivative. With axis = -1, a line
// retains its sign and higher ranks return the RMS of all axis responses.
void gradient_nd_into(const void* input, void* output, PixelType source,
                      std::span<const std::size_t> shape, EdgeFilter filter, int axis = -1);

// As above, with an explicit boundary mode instead of half-sample reflect.
// For constant padding, cval is in the converted image's intensity range.
void gradient_nd_into(const void* input, void* output, PixelType source,
                      std::span<const std::size_t> shape, EdgeFilter filter, int axis,
                      GaussianBorder border, double cval);

} // namespace slimcv
