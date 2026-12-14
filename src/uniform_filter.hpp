#pragma once
#include "slimcv/uniform_filter.hpp"
#include <span>

namespace slimcv::detail {

// Validated shape and worker count. The first pass writes to output for
// odd ranks and scratch for even ranks; input may alias the other buffer.
template<class T>
bool uniform_filter_axes_into(const T* input, T* output, T* scratch, std::size_t count,
                              std::span<const std::size_t> shape, std::size_t window, int workers);

// Native C-order image, both dimensions >= 4. `block` is the NumPy reduction
// span for the [2:-1, 2:-1] crop, in elements. On refusal discard both scores.
template<class T, class Sum>
bool blur_effect_2d(const T* input, std::size_t rows, std::size_t cols, std::size_t window,
                    std::size_t block, Sum* scores);

// Visit contiguous runs of a nonempty C-order crop in increasing offset order.
template<class Row>
void for_each_window_row(std::span<const std::size_t> shape, std::size_t before,
                         std::size_t after, Row row) {
    const auto visit = [&](auto& self, std::size_t axis, std::size_t offset) -> void {
        const auto length = shape[axis];
        const auto begin = offset * length + before;
        const auto end = (offset + 1) * length - after;
        if (axis + 1 == shape.size()) {
            row(begin, end);
        } else {
            for (auto i = begin; i < end; ++i) self(self, axis + 1, i);
        }
    };
    visit(visit, 0, 0);
}

} // namespace slimcv::detail
