#include "slimcv/hough_line_peaks.hpp"
#include "hough_peaks_detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slimcv {

std::vector<HoughLinePeak> hough_line_peak_indices(
    const std::uint64_t* accumulator, std::size_t count, int height, int width,
    int min_distance, int min_angle, std::optional<double> threshold) {
    if (height < 1 || height > 1024 || width < 1 || width > 512 ||
        count != std::size_t(height) * std::size_t(width) || count >= 262144 ||
        min_distance < 0 || min_distance > 32 || min_angle < 0 || std::min(min_angle, width) > 32 ||
        (threshold && (!std::isfinite(*threshold) || *threshold < 0)))
        throw std::invalid_argument("hough_line_peaks shape or controls are outside the bounded domain");
    const auto address = reinterpret_cast<std::uintptr_t>(accumulator);
    if (!accumulator || address % alignof(std::uint64_t) ||
        count > (std::numeric_limits<std::uintptr_t>::max() - address) / sizeof(std::uint64_t))
        throw std::invalid_argument("invalid hough_line_peaks accumulator span");
    min_angle = std::min(min_angle, width);
    const auto maximum = *std::max_element(accumulator, accumulator + count);
    if (maximum > 1048576)
        throw std::overflow_error("hough_line_peaks accumulator votes are outside the bounded domain");
    const double level = threshold.value_or(0.5 * double(maximum));
    if (double(maximum) <= level)
        return {};

    return detail::hough_peaks::collect<HoughLinePeak, 1024, std::size_t>(
        accumulator, count, height, width, min_distance, min_angle,
        [level](std::uint64_t vote) { return double(vote) > level; });
}

}  // namespace slimcv
