#pragma once

#include "slimcv/fft.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace slimcv::detail {

inline std::vector<std::size_t> fft_default_axes(std::size_t rank, std::size_t count) {
    if (count == 0) count = rank;
    if (count == 0 || count > rank) throw std::invalid_argument("invalid number of FFT axes for input rank");
    std::vector<std::size_t> axes(count);
    std::iota(axes.begin(), axes.end(), rank - count);
    return axes;
}

// Axes are normalized by the binding. Sizes arrive as Python indices or JS numbers.
template <class T, class Size>
std::vector<std::size_t> irfftn_output_shape(const std::vector<std::size_t>& input_shape,
                                             const std::vector<std::size_t>& axes,
                                             const std::vector<Size>& sizes) {
    constexpr auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(std::complex<T>);
    auto shape = input_shape;
    if (sizes.empty()) {
        auto& n = shape[axes.back()];
        if (n <= 1 || n - 1 > limit / 2) throw std::invalid_argument("invalid inferred FFT length");
        n = 2 * (n - 1);
    } else {
        if (sizes.size() != axes.size()) throw std::invalid_argument("s and axes must have same length");
        for (std::size_t i = 0; i < axes.size(); ++i) {
            const auto n = sizes[i];
            if (!(n > 0 && n <= static_cast<Size>(limit)) || static_cast<Size>(static_cast<std::size_t>(n)) != n) {
                throw std::invalid_argument("s must contain positive integer FFT lengths within range");
            }
            shape[axes[i]] = static_cast<std::size_t>(n);
        }
    }
    // Apply the FFT layout's byte-stride bound before allocating output or scratch.
    std::size_t count = 1;
    for (auto n : shape) {
        if (!n || count > limit / n) throw std::invalid_argument("FFT shape extent overflow or zero");
        count *= n;
    }
    return shape;
}

template <class T>
void irfftn_resized_into(const std::complex<T>* input, T* output,
                         std::span<const std::size_t> input_shape, std::span<const std::size_t> shape,
                         std::span<const std::size_t> axes, bool ortho, bool forward_norm) {
    const auto packed = axes.back();
    const auto extent = [&](std::size_t d) { return d == packed ? shape[d] / 2 + 1 : shape[d]; };

    // Collapse the unchanged contiguous suffix. Matching layouts (including odd
    // real lengths) and a crop of the leading dimension need no temporary.
    std::size_t last = shape.size() - 1, inner = 1;
    while (last && input_shape[last] == extent(last)) {
        inner *= input_shape[last--];
    }
    std::vector<std::complex<T>> resized;
    if (last || input_shape[0] < extent(0)) {
        const auto width = inner * std::min(input_shape[last], extent(last));
        std::size_t rows = 1, size = inner * extent(last);
        for (std::size_t d = 0; d < last; ++d) {
            rows *= std::min(input_shape[d], extent(d));
            size *= extent(d);
        }
        resized.resize(size);  // Uncopied frequencies stay zero.
        for (std::size_t row = 0; row < rows && width; ++row) {
            std::size_t index = row, src = 0, dst = 0;
            std::size_t src_stride = inner * input_shape[last], dst_stride = inner * extent(last);
            for (std::size_t d = last; d-- > 0;) {
                const auto n = std::min(input_shape[d], extent(d));
                const auto coord = index % n;
                index /= n;
                src += coord * src_stride;
                dst += coord * dst_stride;
                src_stride *= input_shape[d];
                dst_stride *= extent(d);
            }
            std::copy_n(input + src, width, resized.data() + dst);
        }
        input = resized.data();
    }
    slimcv::irfftn_into(input, output, shape, axes, ortho, forward_norm);
}

}  // namespace slimcv::detail
