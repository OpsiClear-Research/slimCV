#pragma once

#include "slimcv/components.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::detail::hough_peaks {

// Constant-zero padding does not increase maxima of a nonnegative accumulator.
template <std::size_t DequeCapacity, class Vote>
void maximum_line(const Vote* input, Vote* output, int length, int stride, int radius) {
    std::array<int, DequeCapacity> deque;
    int head = 0, tail = 0, next = 0;
    for (int point = 0; point < length; ++point) {
        while (head < tail && deque[head] < point - radius)
            ++head;
        for (; next < length && next <= point + radius; ++next) {
            while (head < tail && input[deque[tail - 1] * stride] <= input[next * stride])
                --tail;
            deque[tail++] = next;
        }
        output[point * stride] = input[deque[head] * stride];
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
    // The provider excludes row zero before wrapping columns and mirroring rows.
    for (int y = std::max(1, row - radius_y); y < std::min(height, row + radius_y + 1); ++y) {
        auto* direct = filtered + y * width;
        std::fill(direct + std::max(0, left), direct + std::min(width, right), Vote{0});
        auto* mirror = filtered + (height - y) * width;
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
    for (int x = 0; x < width; ++x)
        maximum_line<DequeCapacity>(accumulator + x, vertical.data() + x, height, width, radius_y);
    for (int row = 0; row < height; ++row)
        maximum_line<DequeCapacity>(vertical.data() + row * width, filtered.data() + row * width, width, 1, radius_x);

    std::vector<std::uint8_t> mask(count);
    for (std::size_t i = 0; i < count; ++i)
        mask[i] = accumulator[i] == filtered[i] && above_level(accumulator[i]);
    std::vector<std::int32_t> labels(count);
    const auto label_count = components_label_bool_into(mask.data(), labels.data(), false,
        {std::size_t(height), std::size_t(width)}, 0, 2);
    std::vector<Component<Vote, Statistic>> components(label_count);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto position = y * width + x;
            const auto id = labels[position];
            if (!id)
                continue;
            auto& c = components[id - 1];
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
        const auto value = filtered[row * width + column];
        if (above_level(value)) {
            suppress(filtered.data(), height, width, row, column, radius_y, radius_x);
            peaks.push_back({value, row, column});
        }
    }
    return peaks;
}

}  // namespace slimcv::detail::hough_peaks
