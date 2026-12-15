#include "slimcv/piecewise_affine.hpp"
#include "slimcv/spatial_geometry.hpp"
#include "execution.hpp"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace slimcv {
namespace {

using Point = std::array<double, 2>;
using Index = std::int32_t;
constexpr double geometry_tolerance = 64 * std::numeric_limits<double>::epsilon();
constexpr double barycentric_tolerance = 100 * std::numeric_limits<double>::epsilon();
constexpr double query_limit = 1e12;
constexpr std::size_t max_simplices = 2 * piecewise_affine_max_controls;

Point at(const double* data, Index index) {
    return {data[2 * index], data[2 * index + 1]};
}

double orient(const Point& a, const Point& b, const Point& c) {
    return (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]);
}

double in_circle(const Point& a, const Point& b, const Point& c, const Point& p) {
    const double x = a[0] - p[0], y = a[1] - p[1];
    const double u = b[0] - p[0], v = b[1] - p[1];
    const double s = c[0] - p[0], t = c[1] - p[1];
    return (x * x + y * y) * (u * t - v * s) - (u * u + v * v) * (x * t - y * s) +
           (s * s + t * t) * (x * v - y * u);
}

bool bounded(const double* values, std::size_t count, double limit) {
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i]) || std::abs(values[i]) > limit) return false;
    return true;
}

bool triangulate(const double* src, Index count, std::vector<PiecewiseSimplex>& triangles) {
    Point lo = at(src, 0), hi = lo;
    for (Index i = 1; i < count; ++i) {
        for (std::size_t k = 0; k < 2; ++k) {
            lo[k] = std::min(lo[k], src[2 * i + k]);
            hi[k] = std::max(hi[k], src[2 * i + k]);
        }
    }
    const double scale = std::max(hi[0] - lo[0], hi[1] - lo[1]);
    if (scale == 0) return false;
    std::vector<Point> points;
    points.reserve(count + 3);
    for (Index i = 0; i < count; ++i) {
        const Point point{(src[2 * i] - lo[0]) / scale, (src[2 * i + 1] - lo[1]) / scale};
        if (std::find(points.begin(), points.end(), point) != points.end()) return false;
        points.push_back(point);
    }
    // Bowyer-Watson insertion. The enclosing triangle is discarded before
    // checking the resulting planar mesh for ambiguous incircle predicates.
    points.insert(points.end(), {{-64, -32}, {65, -32}, {0.5, 64}});
    // A planar triangulation inside the enclosing triangle adds two faces
    // per insertion. Reuse flat edge storage across insertion cavities.
    const auto triangle_capacity = 2 * std::size_t(count) + 1;
    triangles.reserve(triangle_capacity);
    std::vector<std::pair<Index, Index>> edges;
    edges.reserve(3 * triangle_capacity);
    triangles.push_back({count, count + 1, count + 2});
    for (Index point = 0; point < count; ++point) {
        edges.clear();
        auto kept = triangles.begin();
        for (const auto tri : triangles) {
            if (in_circle(points[tri[0]], points[tri[1]], points[tri[2]], points[point]) <= 0) {
                *kept++ = tri;
                continue;
            }
            for (std::size_t k = 0; k < 3; ++k) {
                const auto ends = std::minmax(tri[k], tri[(k + 1) % 3]);
                edges.emplace_back(ends.first, ends.second);
            }
        }
        triangles.erase(kept, triangles.end());
        // Lexicographic order preserves the triangle order of the edge map.
        std::sort(edges.begin(), edges.end());
        for (auto first = edges.begin(); first != edges.end();) {
            const auto [a, b] = *first;
            auto next = first + 1;
            while (next != edges.end() && *next == *first) ++next;
            const bool boundary = next == first + 1;
            first = next;
            if (!boundary) continue;
            const double direction = orient(points[a], points[b], points[point]);
            if (direction > 0) triangles.push_back({a, b, point});
            if (direction < 0) triangles.push_back({b, a, point});
        }
    }
    triangles.erase(std::remove_if(triangles.begin(), triangles.end(), [&](const auto& tri) {
        return *std::max_element(tri.begin(), tri.end()) >= count;
    }), triangles.end());
    std::vector<bool> seen(count);
    for (const auto& tri : triangles) {
        if (orient(points[tri[0]], points[tri[1]], points[tri[2]]) <= geometry_tolerance) return false;
        for (const auto vertex : tri) seen[vertex] = true;
        for (Index i = 0; i < count; ++i) {
            if (i == tri[0] || i == tri[1] || i == tri[2]) continue;
            if (in_circle(points[tri[0]], points[tri[1]], points[tri[2]], points[i]) >= -geometry_tolerance)
                return false;
        }
    }
    return std::all_of(seen.begin(), seen.end(), [](bool value) { return value; });
}

bool fit_triangle(const double* src, const double* dst, const PiecewiseSimplex& tri,
                  PiecewiseTriangle& triangle, PiecewiseMatrix& matrix) {
    const auto a = at(src, tri[0]), b = at(src, tri[1]), c = at(src, tri[2]);
    const double ux = a[0] - c[0], uy = a[1] - c[1], vx = b[0] - c[0], vy = b[1] - c[1];
    const double det = ux * vy - uy * vx;
    const double scale = std::max({std::abs(ux), std::abs(uy), std::abs(vx), std::abs(vy)});
    if (scale == 0 || std::abs(det) <= geometry_tolerance * scale * scale || std::abs(det) < 1e-200)
        return false;
    const auto s = at(dst, tri[0]), t = at(dst, tri[1]), o = at(dst, tri[2]);
    if (s == t && s == o) return false;
    triangle = {vy / det, -vx / det, -uy / det, ux / det, c[0], c[1]};
    matrix = {0, 0, 0, 0, 0, 0, 0, 0, 1};
    for (std::size_t k = 0; k < 2; ++k) {
        const auto row = 3 * k;
        matrix[row] = (s[k] - o[k]) * triangle[0] + (t[k] - o[k]) * triangle[2];
        matrix[row + 1] = (s[k] - o[k]) * triangle[1] + (t[k] - o[k]) * triangle[3];
        matrix[row + 2] = o[k] - (matrix[row] * c[0] + matrix[row + 1] * c[1]);
    }
    return bounded(matrix.data(), matrix.size(), 1e18);
}

struct TriangleBounds {
    Point low, high;
};

bool ordinary_magnitude(double value) {
    return value == 0 || std::abs(value) >= 1e-120;
}

bool integral(double value) {
    double whole;
    return std::modf(value, &whole) == 0;
}

bool triangle_bounds(const PiecewiseTriangle& t, TriangleBounds& box) {
    // Leave coefficients capable of producing underflow in the ordered scan.
    if (!std::all_of(t.begin(), t.end(), ordinary_magnitude)) return false;
    const auto scale = std::max({std::abs(t[0]), std::abs(t[1]), std::abs(t[2]), std::abs(t[3])});
    if (scale == 0) return false;
    const double a = t[0] / scale, b = t[1] / scale, c = t[2] / scale, d = t[3] / scale;
    const double det = a * d - b * c;
    if (std::abs(det) < 1. / 1024) return false;

    // Bound rounding in the coordinate differences, both dot products and
    // 1-u-v across the entire admitted query domain. The exact barycentric
    // coordinates of any accepted point then satisfy u,v >= -slack and
    // u+v <= 1+slack. Invert that expanded triangle, using an outward margin
    // for the normalized matrix inversion and for adding back the origin.
    constexpr auto eps = std::numeric_limits<double>::epsilon();
    const double magnitude = (query_limit + std::max(std::abs(t[4]), std::abs(t[5])))
        * (std::abs(t[0]) + std::abs(t[1]) + std::abs(t[2]) + std::abs(t[3]));
    const double slack = barycentric_tolerance + 32 * eps * (1 + magnitude);
    const double divisor = det * scale;
    const Point u{d / divisor, -c / divisor}, v{-b / divisor, a / divisor};
    for (std::size_t k = 0; k < 2; ++k) {
        const double radius = (std::abs(u[k]) + std::abs(v[k])) * (1 + 3 * slack);
        const double base = t[4 + k] - slack * (u[k] + v[k]);
        const double p = base + (1 + 3 * slack) * u[k], q = base + (1 + 3 * slack) * v[k];
        const double margin = 8192 * eps * (1 + std::abs(t[4 + k]) + radius);
        box.low[k] = std::min({base, p, q}) - margin;
        box.high[k] = std::max({base, p, q}) + margin;
    }
    return std::isfinite(box.low[0]) && std::isfinite(box.low[1])
        && std::isfinite(box.high[0]) && std::isfinite(box.high[1]);
}

class TriangleGrid {
public:
    struct Span {
        const std::uint16_t* data;
        std::size_t size;
        const std::uint16_t* begin() const { return data; }
        const std::uint16_t* end() const { return data + size; }
    };

    void build(const PiecewiseTriangle* triangles, std::size_t count) {
        if (count < 8 || std::fegetround() != FE_TONEAREST) return;
        std::array<TriangleBounds, max_simplices> bounds;
        std::array<bool, max_simplices> indexed;
        Point low{query_limit, query_limit}, high{-query_limit, -query_limit};
        bool has_bounds = false;
        std::fenv_t saved;
        if (std::feholdexcept(&saved) != 0) return;
        for (std::size_t i = 0; i < count; ++i) {
            auto& box = bounds[i];
            indexed[i] = triangle_bounds(triangles[i], box);
            if (!indexed[i]) continue;
            has_bounds = true;
            // On integer queries, these transforms use exact multiples of
            // 1/1024. Even 1-u-v stays within 53 bits in those units.
            exact_integer_queries_ &= std::abs(triangles[i][4]) <= query_limit
                && std::abs(triangles[i][5]) <= query_limit
                && integral(triangles[i][4]) && integral(triangles[i][5])
                && std::all_of(triangles[i].begin(), triangles[i].begin() + 4, [](double coefficient) {
                    return std::abs(coefficient) <= 1 && integral(coefficient * 1024);
                });
            for (std::size_t k = 0; k < 2; ++k) {
                box.low[k] = std::max(box.low[k], -query_limit);
                box.high[k] = std::min(box.high[k], query_limit);
            }
            if (box.low[0] > box.high[0] || box.low[1] > box.high[1]) continue;
            for (std::size_t k = 0; k < 2; ++k) {
                low[k] = std::min(low[k], box.low[k]);
                high[k] = std::max(high[k], box.high[k]);
            }
        }
        if (!has_bounds) {
            std::fesetenv(&saved);
            return;
        }
        while (side_ * side_ < count) ++side_;
        for (std::size_t k = 0; k < 2; ++k) {
            for (std::size_t i = 1; i < side_; ++i)
                splits_[k][i - 1] = low[k] + (high[k] - low[k]) * (double(i) / double(side_));
            inv_span_[k] = high[k] > low[k] ? double(side_) / (high[k] - low[k]) : 0.0;
        }
        std::fesetenv(&saved);
        low_ = low;
        high_ = high;
        const std::size_t cell_count = side_ * side_;
        std::array<std::uint32_t, 530> counts{};
        struct CellRect {
            std::uint8_t x0, x1, y0, y1;
            bool valid;
        };
        std::array<CellRect, max_simplices> rects{};
        for (std::size_t i = 0; i < count; ++i) {
            if (!indexed[i]) {
                fallback_.push_back(static_cast<std::uint16_t>(i));
                for (std::size_t c = 0; c < cell_count; ++c) ++counts[c];
                continue;
            }
            const auto& box = bounds[i];
            if (box.low[0] > box.high[0] || box.low[1] > box.high[1]) continue;
            const auto x0 = cell_axis_exact(box.low[0], 0), x1 = cell_axis_exact(box.high[0], 0);
            const auto y0 = cell_axis_exact(box.low[1], 1), y1 = cell_axis_exact(box.high[1], 1);
            rects[i] = {static_cast<std::uint8_t>(x0), static_cast<std::uint8_t>(x1),
                        static_cast<std::uint8_t>(y0), static_cast<std::uint8_t>(y1), true};
            for (auto y = y0; y <= y1; ++y)
                for (auto x = x0; x <= x1; ++x)
                    ++counts[y * side_ + x];
        }
        std::uint32_t total = 0;
        for (std::size_t c = 0; c < cell_count; ++c) {
            cell_offsets_[c] = total;
            total += counts[c];
        }
        cell_offsets_[cell_count] = total;
        cell_indices_.resize(total);
        std::array<std::uint32_t, 530> cursor = cell_offsets_;
        for (std::size_t i = 0; i < count; ++i) {
            const auto idx = static_cast<std::uint16_t>(i);
            if (!indexed[i]) {
                for (std::size_t c = 0; c < cell_count; ++c)
                    cell_indices_[cursor[c]++] = idx;
                continue;
            }
            const auto& rect = rects[i];
            if (!rect.valid) continue;
            for (std::size_t y = rect.y0; y <= rect.y1; ++y)
                for (std::size_t x = rect.x0; x <= rect.x1; ++x)
                    cell_indices_[cursor[y * side_ + x]++] = idx;
        }
        ready_ = true;
    }

    bool ready() const { return ready_; }

    bool exact_integer_query(double x, double y) const {
        return exact_integer_queries_ && integral(x) && integral(y);
    }

    Span candidates(double x, double y, bool allow_fp) const {
        if (x < low_[0] || x > high_[0] || y < low_[1] || y > high_[1])
            return {fallback_.data(), fallback_.size()};
        const std::size_t cx = allow_fp ? cell_axis_fast(x, 0) : cell_axis_exact(x, 0);
        const std::size_t cy = allow_fp ? cell_axis_fast(y, 1) : cell_axis_exact(y, 1);
        const std::size_t cell = cy * side_ + cx;
        const std::size_t start = cell_offsets_[cell];
        return {cell_indices_.data() + start, cell_offsets_[cell + 1] - start};
    }

private:
    std::size_t cell_axis_exact(double value, std::size_t axis) const {
        const auto begin = splits_[axis].begin();
        return std::size_t(std::upper_bound(begin, begin + side_ - 1, value) - begin);
    }

    std::size_t cell_axis_fast(double value, std::size_t axis) const {
        if (side_ <= 1) return 0;
        const std::size_t last = side_ - 1;
        const double scaled = (value - low_[axis]) * inv_span_[axis];
        std::size_t idx = scaled <= 0.0 ? 0 : (scaled >= double(last) ? last : static_cast<std::size_t>(scaled));
        const auto& splits = splits_[axis];
        while (idx < last && value >= splits[idx]) ++idx;
        while (idx > 0 && value < splits[idx - 1]) --idx;
        return idx;
    }

    // ceil(sqrt(max_simplices)) is 23.
    std::array<std::array<double, 23>, 2> splits_{};
    Point inv_span_{};
    std::size_t side_ = 1;
    bool exact_integer_queries_ = true;
    bool ready_ = false;
    Point low_{}, high_{};
    std::array<std::uint32_t, 530> cell_offsets_{};
    std::vector<std::uint16_t> cell_indices_;
    std::vector<std::uint16_t> fallback_;
};

} // namespace

bool piecewise_affine_fit(const double* src, const double* dst, std::size_t count,
                          PiecewiseAffineMesh& mesh) {
    if (!src || !dst || count < 3 || !bounded(src, 2 * count, 1e12)) return false;
    if (count > piecewise_affine_max_controls) {
        if (!bounded(dst, 2 * count, 1e12)) return false;
        const auto fast = slimcv::spatial::delaunay_2d_fast(src, count);
        if (fast.empty()) return false;
        PiecewiseAffineMesh candidate;
        candidate.triangles.resize(fast.size());
        candidate.matrices.resize(fast.size());
        candidate.simplices.resize(fast.size());
        for (std::size_t i = 0; i < fast.size(); ++i) {
            const PiecewiseSimplex tri{fast[i][0], fast[i][1], fast[i][2]};
            for (const auto index : tri) {
                if (index < 0 || static_cast<std::size_t>(index) >= count) return false;
            }
            if (!fit_triangle(src, dst, tri, candidate.triangles[i], candidate.matrices[i])) return false;
            candidate.simplices[i] = tri;
        }
        mesh = std::move(candidate);
        return true;
    }
    std::vector<PiecewiseSimplex> simplices;
    if (!triangulate(src, static_cast<Index>(count), simplices)) return false;
    return piecewise_affine_fit_mesh(src, dst, count, simplices.data(), simplices.size(), mesh);
}

bool piecewise_affine_fit_mesh(const double* src, const double* dst, std::size_t count,
                               const PiecewiseSimplex* simplices, std::size_t simplex_count,
                               PiecewiseAffineMesh& mesh) {
    if (!src || !dst || !simplices || count < 3 || count > piecewise_affine_max_controls ||
        !simplex_count || simplex_count > max_simplices ||
        !bounded(src, 2 * count, 1e12) || !bounded(dst, 2 * count, 1e12)) return false;
    PiecewiseAffineMesh candidate;
    candidate.triangles.resize(simplex_count);
    candidate.matrices.resize(simplex_count);
    for (std::size_t i = 0; i < simplex_count; ++i) {
        const auto& tri = simplices[i];
        for (const auto index : tri)
            if (index < 0 || static_cast<std::size_t>(index) >= count) return false;
        if (!fit_triangle(src, dst, tri, candidate.triangles[i], candidate.matrices[i])) return false;
    }
    candidate.simplices.assign(simplices, simplices + simplex_count);
    mesh = std::move(candidate);
    return true;
}

bool piecewise_affine_apply(const PiecewiseTriangle* triangles, const PiecewiseMatrix* matrices,
                            std::size_t simplex_count, const double* coords,
                            std::size_t rows, double* output) {
    if (!triangles || !matrices || !simplex_count ||
        rows > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / (2 * sizeof(double)) ||
        (rows && (!coords || !output))) return false;
    bool all_affine = true;
    for (std::size_t i = 0; i < simplex_count; ++i) {
        if (!bounded(triangles[i].data(), 6, 1e18) || !bounded(matrices[i].data(), 9, 1e18)) return false;
        const auto& m = matrices[i];
        if (m[6] != 0.0 || m[7] != 0.0 || m[8] != 1.0) all_affine = false;
    }
    if (!rows) return true;
    TriangleGrid grid;
    if (simplex_count <= max_simplices && rows >= simplex_count) grid.build(triangles, simplex_count);
    std::atomic<bool> supported{true};
    const auto workload = rows * std::min(simplex_count, std::size_t(16));
    detail::partition(rows, detail::active_workers(workload), [&](auto begin, auto end, auto) {
        const bool indexed = grid.ready() && std::fegetround() == FE_TONEAREST;
        // Skipping rejected triangles can skip their inexact operations. Run
        // the original scan until that sticky flag is already set.
        bool inexact = indexed && std::fetestexcept(FE_INEXACT);
        const auto* coord = coords + 2 * begin;
        auto* out = output + 2 * begin;
        for (auto row = begin; row < end; ++row, coord += 2, out += 2) {
            const double x = coord[0], y = coord[1];
            if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > query_limit || std::abs(y) > query_limit) {
                supported.store(false, std::memory_order_relaxed);
                return;
            }
            out[0] = out[1] = -1;
            const auto apply = [&](std::size_t index) {
                const auto& t = triangles[index];
                const double dx = x - t[4], dy = y - t[5];
                const double u = t[0] * dx + t[1] * dy, v = t[2] * dx + t[3] * dy;
                if (u < -barycentric_tolerance || v < -barycentric_tolerance
                    || 1 - u - v < -barycentric_tolerance) return false;
                const auto& m = matrices[index];
                if (all_affine) {
                    out[0] = (m[0] * x + m[1] * y) + m[2];
                    out[1] = (m[3] * x + m[4] * y) + m[5];
                } else {
                    double w = (m[6] * x + m[7] * y) + m[8];
                    if (w == 0) w = std::numeric_limits<double>::epsilon();
                    out[0] = ((m[0] * x + m[1] * y) + m[2]) / w;
                    out[1] = ((m[3] * x + m[4] * y) + m[5]) / w;
                }
                return true;
            };
            if (indexed && ((inexact && ordinary_magnitude(x) && ordinary_magnitude(y))
                            || grid.exact_integer_query(x, y))) {
                for (const auto index : grid.candidates(x, y, inexact))
                    if (apply(index)) break;
            } else {
                for (std::size_t index = 0; index < simplex_count; ++index)
                    if (apply(index)) break;
            }
            if (indexed && !inexact) inexact = std::fetestexcept(FE_INEXACT);
        }
    });
    return supported.load(std::memory_order_relaxed);
}

} // namespace slimcv
