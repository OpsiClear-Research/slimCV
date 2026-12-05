#include "slimcv/hough_circle_peaks.hpp"
#include "hough_peaks_detail.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slimcv {

std::optional<std::vector<HoughCirclePeak>> hough_circle_peak_indices(const double* plane,
    std::size_t count, int height, int width, int min_xdistance, int min_ydistance,
    std::optional<double> threshold) {
    if (height < 1 || height > 256 || width < 1 || width > 256 ||
        count != std::size_t(height * width) || min_xdistance < 0 || min_xdistance > std::min(32, width) ||
        min_ydistance < 0 || min_ydistance > 32 || (threshold && (!std::isfinite(*threshold) || *threshold < 0)))
        throw std::invalid_argument("hough_circle_peaks plane or controls are outside the bounded domain");
    const auto address = reinterpret_cast<std::uintptr_t>(plane);
    if (!plane || address % alignof(double) ||
        count > (std::numeric_limits<std::uintptr_t>::max() - address) / sizeof(double))
        throw std::invalid_argument("invalid hough_circle_peaks plane span");
    if (std::fegetround() != FE_TONEAREST)
        return std::nullopt;

    double maximum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double vote = plane[i];
        // Keep provider floating-point warning behavior for tiny subnormal arithmetic.
        if (!std::isfinite(vote) || vote < 0 || (vote > 0 && vote < 2 * std::numeric_limits<double>::min()))
            return std::nullopt;
        maximum = std::max(maximum, vote);
    }
    const double level = threshold.value_or(0.5 * maximum);
    if (maximum <= level)
        return std::vector<HoughCirclePeak>{};

    return detail::hough_peaks::collect<HoughCirclePeak, 256, int>(
        plane, count, height, width, min_ydistance, min_xdistance,
        [level](double vote) { return vote > level; });
}

}  // namespace slimcv
