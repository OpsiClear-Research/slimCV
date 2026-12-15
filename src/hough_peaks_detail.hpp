#pragma once

#include "slimcv/components.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::detail::hough_peaks {

// Constant-zero padding does not increase maxima of a nonnegative accumulator.
template <std::size_t DequeCapacity, class Vote>
void maximum_line(const Vote* input, Vote* output, int length, int stride, int radius,
                  int* heap_deque = nullptr) {
    std::array<int, DequeCapacity> stack_deque;
    std::vector<int> local_deque;
    int* deque = stack_deque.data();
    if (static_cast<std::size_t>(length) > DequeCapacity) {
        if (heap_deque) {
            deque = heap_deque;
        } else {
            local_deque.resize(static_cast<std::size_t>(length));
            deque = local_deque.data();
        }
    }
    int head = 0, tail = 0, next = 0;
    for (int point = 0; point < length; ++point) {
        while (head < tail && deque[head] < point - radius)
            ++head;
        for (; next < length && next <= point + radius; ++next) {
            while (head < tail &&
                   input[static_cast<std::ptrdiff_t>(deque[tail - 1]) * stride] <=
                   input[static_cast<std::ptrdiff_t>(next) * stride])
                --tail;
            deque[tail++] = next;
        }
        output[static_cast<std::ptrdiff_t>(point) * stride] =
            input[static_cast<std::ptrdiff_t>(deque[head]) * stride];
    }
}

template <class Vote, class Statistic>
struct Component {
    Vote maximum = 0;
    Statistic samples = 0;
    Statistic row_sum = 0;
    Statistic column_sum = 0;
    Statistic first_id = 0;
};

template <class Statistic>
int rounded_centroid(Statistic sum, Statistic samples) {
    const auto whole = sum / samples;
    const auto twice_remainder = 2 * (sum % samples);
    return int(whole + (twice_remainder > samples || (twice_remainder == samples && whole % 2)));
}

template <class Vote>
void suppress(Vote* filtered, int height, int width, int row, int column,
              int radius_y, int radius_x) {
    const int left = column - radius_x;
    const int right = column + radius_x + 1;
    const std::size_t w = static_cast<std::size_t>(width);
    // The provider excludes row zero before wrapping columns and mirroring rows.
    for (int y = std::max(1, row - radius_y); y < std::min(height, row + radius_y + 1); ++y) {
        auto* direct = filtered + static_cast<std::size_t>(y) * w;
        std::fill(direct + std::max(0, left), direct + std::min(width, right), Vote{0});
        auto* mirror = filtered + static_cast<std::size_t>(height - y) * w;
        if (left < 0)
            std::fill(mirror + (width + left), mirror + width, Vote{0});
        if (right > width)
            std::fill(mirror, mirror + (right - width), Vote{0});
    }
}

template <class Peak, std::size_t DequeCapacity, class Statistic, class Vote, class AboveLevel>
std::vector<Peak> collect(const Vote* accumulator, std::size_t count, int height, int width,
                          int radius_y, int radius_x, AboveLevel above_level) {
    std::vector<Vote> vertical(count);
    std::vector<Vote> filtered(count);
    const std::size_t w = static_cast<std::size_t>(width);
    const int workers = detail::active_workers(count);
    detail::partition(w, workers, [&](std::size_t x_begin, std::size_t x_end, std::size_t) {
        std::vector<int> deque(static_cast<std::size_t>(height) > DequeCapacity ? static_cast<std::size_t>(height) : 0);
        int* heap = deque.empty() ? nullptr : deque.data();
        for (std::size_t x = x_begin; x < x_end; ++x)
            maximum_line<DequeCapacity>(accumulator + x, vertical.data() + x, height, width, radius_y, heap);
    });
    detail::partition(static_cast<std::size_t>(height), workers,
        [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
            std::vector<int> deque(w > DequeCapacity ? w : 0);
            int* heap = deque.empty() ? nullptr : deque.data();
            for (std::size_t row = r_begin; row < r_end; ++row)
                maximum_line<DequeCapacity>(vertical.data() + row * w, filtered.data() + row * w,
                                            width, 1, radius_x, heap);
        });

    std::vector<std::uint8_t> mask(count);
    detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i)
            mask[i] = accumulator[i] == filtered[i] && above_level(accumulator[i]);
    });
    std::vector<std::int32_t> labels(count);
    const auto label_count = components_label_bool_into(mask.data(), labels.data(), false,
        {std::size_t(height), w}, 0, 2);
    std::vector<Component<Vote, Statistic>> components(label_count);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto position = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);
            const auto id = labels[position];
            if (!id)
                continue;
            auto& c = components[static_cast<std::size_t>(id - 1)];
            c.maximum = std::max(c.maximum, filtered[position]);
            ++c.samples;
            c.row_sum += y;
            c.column_sum += x;
            c.first_id = id;
        }
    }
    std::sort(components.begin(), components.end(), [](const auto& a, const auto& b) {
        return a.maximum == b.maximum ? a.first_id > b.first_id : a.maximum > b.maximum;
    });

    std::vector<Peak> peaks;
    peaks.reserve(components.size());
    for (const auto& c : components) {
        const auto row = rounded_centroid(c.row_sum, c.samples);
        const auto column = rounded_centroid(c.column_sum, c.samples);
        const auto value = filtered[static_cast<std::size_t>(row) * w + static_cast<std::size_t>(column)];
        if (above_level(value)) {
            suppress(filtered.data(), height, width, row, column, radius_y, radius_x);
            peaks.push_back({value, row, column});
        }
    }
    return peaks;
}

}  // namespace slimcv::detail::hough_peaks
