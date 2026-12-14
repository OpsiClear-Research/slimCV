#include "slimcv/convex_hull_image.hpp"
#include "polygon.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

using Coord = std::int64_t;
using Point = std::pair<Coord, Coord>;

Coord turn(const Point& a, const Point& b, const Point& c) {
    return (b.first - a.first) * (c.second - a.second) -
           (b.second - a.second) * (c.first - a.first);
}

void emit_row_extremes(std::vector<Point>& points, Coord row, Coord min_col, Coord max_col) {
    points.emplace_back(row, min_col);
    if (min_col != max_col)
        points.emplace_back(row, max_col);
}

template<class Iterator>
void append_chain(std::vector<Point>& hull, Iterator begin, Iterator end) {
    const auto base = hull.size();
    for (; begin != end; ++begin) {
        while (hull.size() >= base + 2 && turn(hull[hull.size() - 2], hull.back(), *begin) <= 0)
            hull.pop_back();
        hull.push_back(*begin);
    }
    hull.pop_back();
}

struct Raster {
    std::vector<Point> points, hull;
    std::vector<double> x, y, row_lo, row_hi;

    bool fill(std::span<const detail::HullRow> spans, std::size_t head, std::size_t height,
              std::size_t width, bool offset_coordinates, bool include_borders,
              bool overlay, std::uint8_t* output);
};

bool Raster::fill(std::span<const detail::HullRow> spans, std::size_t head, std::size_t height,
                  std::size_t width, bool offset_coordinates, bool include_borders,
                  bool overlay, std::uint8_t* output) {
    points.clear();
    auto first_row = spans[head].row, last_row = first_row;
    auto first_col = width, last_col = std::size_t{0};
    bool has_pending = false;
    Coord pending_row = 0, pending_min = 0, pending_max = 0;
    for (auto s = head; s != detail::hull_end; s = spans[s].next) {
        const auto [row, start, end, next] = spans[s];
        last_row = row;
        first_col = std::min(first_col, start);
        last_col = std::max(last_col, end);
        const Coord r2 = 2 * static_cast<Coord>(row);
        const Coord c_lo = 2 * static_cast<Coord>(start);
        const Coord c_hi = 2 * static_cast<Coord>(end);
        if (!offset_coordinates) {
            emit_row_extremes(points, r2, c_lo, c_hi);
        } else {
            if (has_pending) {
                if (pending_row == r2 - 1) {
                    emit_row_extremes(points, r2 - 1, std::min(pending_min, c_lo), std::max(pending_max, c_hi));
                } else {
                    emit_row_extremes(points, pending_row, pending_min, pending_max);
                    emit_row_extremes(points, r2 - 1, c_lo, c_hi);
                }
            } else {
                emit_row_extremes(points, r2 - 1, c_lo, c_hi);
            }
            points.emplace_back(r2, c_lo - 1);
            points.emplace_back(r2, c_hi + 1);
            has_pending = true;
            pending_row = r2 + 1;
            pending_min = c_lo;
            pending_max = c_hi;
        }
    }
    if (has_pending)
        emit_row_extremes(points, pending_row, pending_min, pending_max);
    if (points.size() < 3) return false;
    hull.clear();
    hull.reserve(points.size());
    append_chain(hull, points.begin(), points.end());
    append_chain(hull, points.rbegin(), points.rend());
    if (hull.size() < 3) return false;

    // A half-pixel offset cannot reach the next integer coordinate outside
    // the bounding box of the foreground centers.
    const std::size_t vertices = hull.size();
    x.clear();
    y.clear();
    x.reserve(vertices);
    y.reserve(vertices);
    double x_min = std::numeric_limits<double>::infinity();
    double x_max = -std::numeric_limits<double>::infinity();
    for (const auto& vertex : hull) {
        const double vx = 0.5 * static_cast<double>(vertex.first) - static_cast<double>(first_row);
        const double vy = 0.5 * static_cast<double>(vertex.second) - static_cast<double>(first_col);
        x.push_back(vx);
        y.push_back(vy);
        x_min = std::min(x_min, vx);
        x_max = std::max(x_max, vx);
    }
    const auto rows = last_row - first_row + 1;
    const auto cols = last_col - first_col + 1;
    row_lo.assign(rows, std::numeric_limits<double>::infinity());
    row_hi.assign(rows, -std::numeric_limits<double>::infinity());
    for (std::size_t k = 0; k < vertices; ++k) {
        const std::size_t next = k + 1 == vertices ? 0 : k + 1;
        double x0 = x[k], y0 = y[k], x1 = x[next], y1 = y[next];
        if (x0 == x1) {
            if (x0 >= 0.0 && x0 <= static_cast<double>(rows - 1) && x0 == std::floor(x0)) {
                const auto r = static_cast<std::size_t>(x0);
                row_lo[r] = std::min(row_lo[r], std::min(y0, y1));
                row_hi[r] = std::max(row_hi[r], std::max(y0, y1));
            }
            continue;
        }
        if (x0 > x1) {
            std::swap(x0, x1);
            std::swap(y0, y1);
        }
        if (x1 < 0.0 || x0 > static_cast<double>(rows - 1)) continue;
        const auto r_begin = x0 <= 0.0 ? std::size_t{0} : static_cast<std::size_t>(std::ceil(x0));
        const auto r_end = x1 >= static_cast<double>(rows - 1)
            ? rows - 1 : static_cast<std::size_t>(std::floor(x1));
        const double slope = (y1 - y0) / (x1 - x0);
        for (std::size_t r = r_begin; r <= r_end; ++r) {
            const double y_at = y0 + (static_cast<double>(r) - x0) * slope;
            row_lo[r] = std::min(row_lo[r], y_at);
            row_hi[r] = std::max(row_hi[r], y_at);
        }
    }

    const detail::PolygonView poly{x.data(), y.data(), vertices};
    const auto cols_s = static_cast<std::ptrdiff_t>(cols);
    if (!overlay) std::fill_n(output, height * width, std::uint8_t{0});
    for (std::size_t r = 0; r < rows; ++r) {
        const double lo = row_lo[r], hi = row_hi[r];
        if (lo > hi) continue;
        auto* target = output + (first_row + r) * width + first_col;
        const auto lo_f = static_cast<std::ptrdiff_t>(std::floor(lo));
        const auto lo_c = static_cast<std::ptrdiff_t>(std::ceil(lo));
        const auto hi_f = static_cast<std::ptrdiff_t>(std::floor(hi));
        const auto hi_c = static_cast<std::ptrdiff_t>(std::ceil(hi));
        const auto b0 = std::max<std::ptrdiff_t>(0, lo_f - 1);
        const auto b1 = std::min<std::ptrdiff_t>(cols_s - 1, lo_c + 1);
        const auto e0 = std::max<std::ptrdiff_t>(0, hi_f - 1);
        const auto e1 = std::min<std::ptrdiff_t>(cols_s - 1, hi_c + 1);
        const auto in_begin = std::max<std::ptrdiff_t>(0, lo_c + 2);
        const auto in_end = std::min<std::ptrdiff_t>(cols_s, hi_f - 1);
        const double rx = static_cast<double>(r);
        auto classify = [&](std::ptrdiff_t first_c, std::ptrdiff_t last_c) {
            for (auto c = first_c; c <= last_c; ++c) {
                const auto lbl = detail::polygon_label(poly, rx, static_cast<double>(c));
                if (include_borders ? lbl != 0 : lbl == 1) target[c] = 1;
            }
        };
        if (in_begin < in_end) {
            classify(b0, b1);
            if (include_borders || (rx > x_min && rx < x_max))
                std::fill(target + in_begin, target + in_end, std::uint8_t{1});
            classify(std::max(b1 + 1, e0), e1);
        } else {
            classify(b0, e1);
        }
    }
    return true;
}
} // namespace

void detail::check_hull_extent(std::size_t height, std::size_t width) {
    // Doubled lattice coordinates span at most 2H by 2W. Both products
    // and their difference in the turn predicate must fit signed 64 bits.
    constexpr auto address_limit = static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    constexpr auto area_limit = std::min(address_limit, static_cast<std::uint64_t>(INT64_MAX) / 8);
    constexpr auto coord_limit = std::min(address_limit - 4, UINT64_C(1) << 50);
    if (height > coord_limit || width > coord_limit || (width && height > area_limit / width))
        throw std::overflow_error("convex hull extent overflows");
}

bool detail::rasterize_hull_rows(std::span<const HullRow> spans, std::span<const std::size_t> heads,
                                 std::size_t h, std::size_t w, bool offset, bool borders,
                                 bool overlay, std::uint8_t* output) {
    Raster raster;
    for (auto head : heads) {
        const auto& first = spans[head];
        if (overlay && first.next == hull_end && first.first == first.last) continue;
        if (!raster.fill(spans, head, h, w, offset, borders, overlay, output)) return false;
    }
    return true;
}

bool detail::hull_image_into(const std::uint8_t* image, std::size_t h, std::size_t w,
                             bool offset, bool borders, bool require_canonical, std::uint8_t* output) {
    if (!image || !output || !h || !w) return false;
    check_hull_extent(h, w);
    std::vector<HullRow> spans;
    for (std::size_t row = 0; row < h; ++row) {
        auto first = w, last = std::size_t{0};
        for (std::size_t col = 0; col < w; ++col) {
            const auto v = image[row * w + col];
            if (require_canonical && v > 1) return false;
            if (v) {
                if (first == w) first = col;
                last = col;
            }
        }
        if (first != w) spans.push_back({row, first, last, spans.size() + 1});
    }
    if (spans.empty()) return false;
    spans.back().next = hull_end;
    const std::size_t head = 0;
    return rasterize_hull_rows(spans, {&head, 1}, h, w, offset, borders, false, output);
}

bool convex_hull_image_into(const std::uint8_t* image, std::size_t height, std::size_t width,
                            bool offset_coordinates, bool include_borders, std::uint8_t* output) {
    return height <= convex_hull_image_max_extent && width <= convex_hull_image_max_extent &&
           detail::hull_image_into(image, height, width, offset_coordinates, include_borders, true, output);
}

} // namespace slimcv
