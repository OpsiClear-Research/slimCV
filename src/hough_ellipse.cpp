#include "slimcv/hough_ellipse.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

constexpr int point_limit = 128;
constexpr std::size_t edge_limit = 1823;
constexpr double pi = 0x1.921fb54442d18p+1;

struct Point {
    double row;
    double column;
};

// An ascending exact-dyadic grid with NumPy's exclusive arange stop and
// right-inclusive last histogram bin. Return the first maximum bin.
std::optional<std::pair<int, double>> histogram(const double* values, std::size_t size, double step,
    double inv_step, const std::array<double, edge_limit>& edges,
    std::array<int, edge_limit>& counts, std::array<std::size_t, point_limit>& touched) {
    const auto end = *std::max_element(values, values + size);
    const auto bins = std::size_t(std::ceil((end + step) / step));
    if (bins < 2 || bins > edges.size())
        return std::nullopt;
    const double last_edge = edges[bins - 1];
    const std::size_t last_bin = bins - 2;
    std::size_t touched_count = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const double value = values[i];
        if (value >= 0.0 && value <= last_edge) {
            std::size_t index = static_cast<std::size_t>(value * inv_step);
            if (index > last_bin) index = last_bin;
            while (index + 1 < bins && value >= edges[index + 1]) ++index;
            while (index > 0 && value < edges[index]) --index;
            if (index > last_bin) index = last_bin;
            if (counts[index] == 0)
                touched[touched_count++] = index;
            ++counts[index];
        }
    }
    int best_count = 0;
    std::size_t best_bin = 0;
    for (std::size_t i = 0; i < touched_count; ++i) {
        const std::size_t idx = touched[i];
        const int c = counts[idx];
        if (c > best_count || (c == best_count && idx < best_bin)) {
            best_count = c;
            best_bin = idx;
        }
        counts[idx] = 0;
    }
    return std::pair<int, double>{best_count, edges[best_bin]};
}

}  // namespace

std::optional<HoughEllipseResult> hough_ellipse_bounded(const std::uint8_t* image, std::size_t image_count,
    int height, int width, int threshold, double accuracy, int min_size, std::optional<int> max_size) {
    if (height < 0 || height > 64 || width < 0 || width > 64 || threshold < 0 || threshold > 128 ||
        min_size < 1 || min_size > 64 || (max_size && (*max_size < 1 || *max_size > 32)) ||
        (accuracy != 0.75 && accuracy != 1.0 && accuracy != 1.5 && accuracy != 2.0) ||
        std::fegetround() != FE_TONEAREST)
        return std::nullopt;
    if (image_count != std::size_t(height) * width ||
        (image_count && (!image || image_count > std::numeric_limits<std::uintptr_t>::max() -
                                                    reinterpret_cast<std::uintptr_t>(image))))
        throw std::invalid_argument("invalid hough_ellipse image span");

    HoughEllipseResult output;
    std::array<Point, point_limit> points;
    std::size_t foreground = 0;
    for (int row = 0; row < height; ++row) {
        for (int column = 0; column < width; ++column) {
            if (image[row * width + column]) {
                if (foreground == points.size())
                    return std::nullopt;
                points[foreground++] = {double(row), double(column)};
            }
        }
    }
    if (!foreground)
        return output;
    output.has_foreground = true;

    const int extent = std::min(height, width);
    const int half = extent / 2;
    const double minor_limit = max_size.value_or(half + (extent % 2 && half % 2));
    const double max_minor_squared = minor_limit * minor_limit;
    const double step = accuracy * accuracy;
    const double inv_step = 1.0 / step;
    const double min_size_squared = double(min_size) * double(min_size);
    const std::size_t total_pairs = foreground * (foreground - 1) / 2;
    if (!total_pairs)
        return output;
    const int workers = detail::active_workers(total_pairs * foreground);
    std::vector<std::array<double, edge_limit>> all_edges(1);
    for (std::size_t i = 0; i < edge_limit; ++i)
        all_edges[0][i] = double(i) * step;
    const auto& edges = all_edges[0];

    std::atomic<bool> ok{true};
    std::vector<std::vector<HoughEllipseDetection>> local_detections(static_cast<std::size_t>(workers));
    detail::partition(total_pairs, workers, [&](std::size_t p_begin, std::size_t p_end, std::size_t worker) {
        if (p_begin >= p_end) return;
        std::array<double, point_limit> minor_squares;
        std::array<int, edge_limit> counts{};
        std::array<std::size_t, point_limit> touched;
        auto& dest = local_detections[worker];

        // Recover starting (i, j) for linear pair index p_begin = i*(i-1)/2 + j.
        std::size_t i = static_cast<std::size_t>(0.5 * (1.0 + std::sqrt(1.0 + 8.0 * double(p_begin))));
        while (i * (i - 1) / 2 > p_begin) --i;
        while ((i + 1) * i / 2 <= p_begin) ++i;
        std::size_t j = p_begin - i * (i - 1) / 2;

        for (std::size_t p = p_begin; p < p_end; ++p) {
            if (!ok.load(std::memory_order_relaxed)) return;
            const auto p1 = points[i];
            const auto p2 = points[j];
            const double pair_dx = p1.column - p2.column;
            const double pair_dy = p1.row - p2.row;
            const double pair_sq = pair_dx * pair_dx + pair_dy * pair_dy;
            if (pair_sq > min_size_squared) {
                double a = 0.5 * std::sqrt(pair_sq);
                const double a_sq = a * a;
                const double xc = 0.5 * (p1.column + p2.column);
                const double yc = 0.5 * (p1.row + p2.row);
                std::size_t accepted = 0;
                for (std::size_t k = 0; k < foreground; ++k) {
                    const auto p3 = points[k];
                    const double center_dx = p3.column - xc;
                    const double center_dy = p3.row - yc;
                    const double d_sq = center_dx * center_dx + center_dy * center_dy;
                    if (d_sq <= min_size_squared)
                        continue;
                    const double d = std::sqrt(d_sq);
                    const double dx = p3.column - p1.column;
                    const double dy = p3.row - p1.row;
                    double cosine_squared = (a_sq + d * d - dx * dx - dy * dy) / (2 * a * d);
                    cosine_squared *= cosine_squared;
                    const double divisor = a_sq - d * d * cosine_squared;
                    if (divisor > 0 && cosine_squared < 1) {
                        const double b_squared = a_sq * d * d * (1 - cosine_squared) / divisor;
                        if (b_squared <= max_minor_squared)
                            minor_squares[accepted++] = b_squared;
                    }
                }
                if (accepted) {
                    const auto peak = histogram(minor_squares.data(), accepted, step, inv_step, edges, counts, touched);
                    if (!peak) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    if (peak->first > threshold) {
                        double b = std::sqrt(peak->second);
                        double orientation = std::atan2(pair_dx, pair_dy);
                        if (orientation != 0.0) {
                            orientation = pi - orientation;
                            if (orientation > pi) {
                                orientation -= pi / 2.0;
                                std::swap(a, b);
                            }
                        }
                        dest.push_back({peak->first, yc, xc, a, b, orientation});
                    }
                }
            }
            if (++j == i) {
                ++i;
                j = 0;
            }
        }
    });
    if (!ok.load(std::memory_order_relaxed))
        return std::nullopt;
    for (auto& chunk : local_detections)
        output.detections.insert(output.detections.end(), chunk.begin(), chunk.end());
    return output;
}

}  // namespace slimcv
