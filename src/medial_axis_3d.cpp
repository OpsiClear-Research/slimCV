#include "slimcv/medial_axis_3d.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/skeletonize.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace slimcv {

void medial_axis_3d_into(
    const std::uint8_t* image,
    std::size_t depth,
    std::size_t rows,
    std::size_t cols,
    std::uint8_t* skeleton_out,
    double* distance_out) {

    if (depth == 0 || rows == 0 || cols == 0) {
        return;
    }
    if (!image || !skeleton_out) {
        throw std::invalid_argument("medial_axis_3d_into requires non-null image and skeleton_out buffers");
    }

    constexpr std::size_t limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (rows > limit / cols || depth > limit / (rows * cols)) {
        throw std::overflow_error("medial_axis_3d_into volume dimensions overflow");
    }

    if (distance_out != nullptr) {
        const std::array<std::size_t, 3> shape{depth, rows, cols};
        distance_transform_edt_into(
            image,
            std::span<const std::size_t>(shape.data(), shape.size()),
            {},
            distance_out,
            nullptr,
            get_num_threads());
    }

    skeletonize_lee_into(
        image,
        depth,
        rows,
        cols,
        SkeletonizeInput::uint8,
        skeleton_out);
}

} // namespace slimcv
