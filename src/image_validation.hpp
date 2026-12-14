#pragma once
#include "checked_math.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace slimcv::detail {

// Match the height/width API's size limit, including promoted intermediates.
inline std::size_t image_pixels(std::span<const std::size_t> shape, std::size_t channels = 1) {
    if (shape.empty() || shape.size() > 4 || (channels != 1 && channels != 3))
        throw std::invalid_argument("expected 1 to 4 spatial dimensions and one or three channels");
    const auto limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(double) / channels;
    std::size_t count = 1;
    for (auto length : shape) {
        if (!length) throw std::invalid_argument("image must be nonempty and nonnull");
        if (!try_multiply(count, length, limit, count)) throw std::overflow_error("image dimensions overflow");
    }
    return count;
}

inline std::uintptr_t check_image_buffer(const void* data, std::size_t bytes, std::size_t alignment) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    if (!data || address % alignment)
        throw std::invalid_argument("image data must be nonnull and naturally aligned");
    if (bytes - 1 > (std::numeric_limits<std::uintptr_t>::max)() - address)
        throw std::overflow_error("image address range overflows");
    return address;
}

inline void check_image_buffers(const void* input, std::size_t input_bytes, std::size_t input_alignment,
                                void* output, std::size_t output_bytes, std::size_t output_alignment) {
    const auto src = check_image_buffer(input, input_bytes, input_alignment);
    const auto dst = check_image_buffer(output, output_bytes, output_alignment);
    if (src <= dst ? dst - src < input_bytes : src - dst < output_bytes)
        throw std::invalid_argument("image input and output must not overlap");
}

} // namespace slimcv::detail
