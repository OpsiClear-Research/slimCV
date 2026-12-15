#include "slimcv/geom2d_ops.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slimcv::spatial {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kSqrt2 = 1.41421356237309504880168872420969808;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept {
    return {a.x + b.x, a.y + b.y};
}

inline Vec2 operator-(Vec2 a, Vec2 b) noexcept {
    return {a.x - b.x, a.y - b.y};
}

inline Vec2 operator*(double s, Vec2 a) noexcept {
    return {s * a.x, s * a.y};
}

inline double dot(Vec2 a, Vec2 b) noexcept {
    return a.x * b.x + a.y * b.y;
}

inline double cross(Vec2 a, Vec2 b) noexcept {
    return a.x * b.y - a.y * b.x;
}

inline double dist(Vec2 a, Vec2 b) noexcept {
    return std::hypot(a.x - b.x, a.y - b.y);
}

inline double orient_pts(Vec2 a, Vec2 b, Vec2 c) noexcept {
    const double pa[2]{a.x, a.y};
    const double pb[2]{b.x, b.y};
    const double pc[2]{c.x, c.y};
    return orient2d(pa, pb, pc);
}

std::vector<Vec2> read_and_validate_points(
    const double* points,
    std::size_t num_points,
    bool allow_empty,
    const char* name) {
    if (num_points == 0) {
        if (allow_empty) {
            return {};
        }
        throw std::invalid_argument(std::string(name) + " must be non-empty");
    }
    if (points == nullptr) {
        throw std::invalid_argument(std::string(name) + " pointer must not be null");
    }
    std::vector<Vec2> out(num_points);
    for (std::size_t i = 0; i < num_points; ++i) {
        const double x = points[2 * i + 0];
        const double y = points[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            throw std::invalid_argument(std::string(name) + " must contain only finite coordinates");
        }
        out[i] = {x, y};
    }
    return out;
}

double signed_area2(const std::vector<Vec2>& poly) noexcept {
    const std::size_t n = poly.size();
    if (n < 3) {
        return 0.0;
    }
    const Vec2 origin = poly[0];
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec2 p = poly[i] - origin;
        const Vec2 q = poly[(i + 1) % n] - origin;
        sum += cross(p, q);
    }
    return sum;
}

double polygon_scale(const std::vector<Vec2>& poly) noexcept {
    if (poly.empty()) {
        return 1.0;
    }
    double min_x = poly[0].x;
    double max_x = poly[0].x;
    double min_y = poly[0].y;
    double max_y = poly[0].y;
    for (const Vec2& p : poly) {
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
    }
    return std::max(1e-12, std::hypot(max_x - min_x, max_y - min_y));
}

std::vector<Vec2> dedup_consecutive(const std::vector<Vec2>& poly, double eps) {
    if (poly.empty()) {
        return {};
    }
    std::vector<Vec2> out;
    out.reserve(poly.size());
    for (const Vec2& p : poly) {
        if (out.empty() || dist(out.back(), p) > eps) {
            out.push_back(p);
        }
    }
    while (out.size() > 1 && dist(out.front(), out.back()) <= eps) {
        out.pop_back();
    }
    return out;
}

std::vector<Vec2> simplify_ring_collinear(const std::vector<Vec2>& ring, double snap_eps) {
    std::vector<Vec2> cur = dedup_consecutive(ring, snap_eps);
    bool changed = true;
    while (changed && cur.size() >= 3) {
        changed = false;
        std::vector<Vec2> next;
        next.reserve(cur.size());
        const std::size_t n = cur.size();
        for (std::size_t i = 0; i < n; ++i) {
            const Vec2& a = cur[(i + n - 1) % n];
            const Vec2& b = cur[i];
            const Vec2& c = cur[(i + 1) % n];
            const Vec2 ac = c - a;
            const double lac = std::hypot(ac.x, ac.y);
            if (lac <= snap_eps) {
                changed = true;
                continue;
            }
            const double perp = std::abs(orient_pts(a, c, b)) / lac;
            const double proj = dot(b - a, ac) / (lac * lac);
            if (perp <= snap_eps && proj >= -1e-9 && proj <= 1.0 + 1e-9) {
                changed = true;
                continue;
            }
            next.push_back(b);
        }
        cur.swap(next);
    }
    return cur;
}

// ---------- Minimum Area Bounding Rectangle helpers ----------

std::vector<Vec2> convex_hull_andrew(std::vector<Vec2> pts) {
    std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
        return a.x == b.x && a.y == b.y;
    }), pts.end());

    const std::size_t n = pts.size();
    if (n <= 2) {
        return pts;
    }

    std::vector<Vec2> lower;
    lower.reserve(n);
    for (const Vec2& p : pts) {
        while (lower.size() >= 2 && orient_pts(lower[lower.size() - 2], lower[lower.size() - 1], p) <= 0.0) {
            lower.pop_back();
        }
        lower.push_back(p);
    }

    std::vector<Vec2> upper;
    upper.reserve(n);
    for (std::size_t i = n; i-- > 0;) {
        const Vec2& p = pts[i];
        while (upper.size() >= 2 && orient_pts(upper[upper.size() - 2], upper[upper.size() - 1], p) <= 0.0) {
            upper.pop_back();
        }
        upper.push_back(p);
    }

    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}

void build_rect_from_axes(
    const std::vector<Vec2>& all_pts,
    Vec2 u,
    Vec2 v,
    MinAreaRectResult& out) {
    auto project_bounds = [&](Vec2 ax_u, Vec2 ax_v, double& min_u, double& max_u, double& min_v, double& max_v) {
        min_u = std::numeric_limits<double>::infinity();
        max_u = -std::numeric_limits<double>::infinity();
        min_v = std::numeric_limits<double>::infinity();
        max_v = -std::numeric_limits<double>::infinity();
        for (const Vec2& p : all_pts) {
            const double pu = dot(p, ax_u);
            const double pv = dot(p, ax_v);
            min_u = std::min(min_u, pu);
            max_u = std::max(max_u, pu);
            min_v = std::min(min_v, pv);
            max_v = std::max(max_v, pv);
        }
    };

    double min_u = 0.0, max_u = 0.0, min_v = 0.0, max_v = 0.0;
    project_bounds(u, v, min_u, max_u, min_v, max_v);
    double w = max_u - min_u;
    double h = max_v - min_v;

    if (w > h) {
        const Vec2 new_u = v;
        const Vec2 new_v = {-u.x, -u.y};
        u = new_u;
        v = new_v;
        project_bounds(u, v, min_u, max_u, min_v, max_v);
        w = max_u - min_u;
        h = max_v - min_v;
    }

    if (u.x < 0.0 || (u.x == 0.0 && u.y < 0.0)) {
        u = {-u.x, -u.y};
        v = {-v.x, -v.y};
        project_bounds(u, v, min_u, max_u, min_v, max_v);
        w = max_u - min_u;
        h = max_v - min_v;
    }

    // Deterministic tie-break for squares: prefer angle in [0, pi/2).
    if (std::abs(w - h) <= 1e-12 * std::max(1.0, h)) {
        double ang = std::atan2(u.y, u.x);
        if (ang < -1e-12 || ang >= 0.5 * kPi - 1e-12) {
            Vec2 cand_u = {-v.x, -v.y};
            Vec2 cand_v = u;
            if (cand_u.x < 0.0 || (cand_u.x == 0.0 && cand_u.y < 0.0)) {
                cand_u = {-cand_u.x, -cand_u.y};
                cand_v = {-cand_v.x, -cand_v.y};
            }
            const double cand_ang = std::atan2(cand_u.y, cand_u.x);
            if (cand_ang >= -1e-12 && cand_ang < 0.5 * kPi - 1e-12) {
                u = cand_u;
                v = cand_v;
                project_bounds(u, v, min_u, max_u, min_v, max_v);
                w = max_u - min_u;
                h = max_v - min_v;
            }
        }
    }

    const double cu = 0.5 * (min_u + max_u);
    const double cv = 0.5 * (min_v + max_v);
    const Vec2 center = cu * u + cv * v;

    const Vec2 c0 = min_u * u + min_v * v;
    const Vec2 c1 = max_u * u + min_v * v;
    const Vec2 c2 = max_u * u + max_v * v;
    const Vec2 c3 = min_u * u + max_v * v;

    out.center_x = center.x;
    out.center_y = center.y;
    out.width = w;
    out.height = h;
    out.angle_rad = std::atan2(u.y, u.x);
    if (std::abs(out.angle_rad) <= 1e-15) {
        out.angle_rad = 0.0;
    }
    out.corners = {c0.x, c0.y, c1.x, c1.y, c2.x, c2.y, c3.x, c3.y};
}

// ---------- Minimum Enclosing Circle helpers ----------

struct Circle {
    double cx = 0.0;
    double cy = 0.0;
    double r = 0.0;
};

inline bool point_in_circle(const Circle& c, Vec2 p) noexcept {
    const double tol = 1e-12 * std::max(1.0, c.r);
    return std::hypot(p.x - c.cx, p.y - c.cy) <= c.r + tol;
}

inline Circle circle_from_2(Vec2 a, Vec2 b) noexcept {
    return {0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * dist(a, b)};
}

Circle circle_from_3(Vec2 a, Vec2 b, Vec2 c) noexcept {
    const double bx = b.x - a.x;
    const double by = b.y - a.y;
    const double cx = c.x - a.x;
    const double cy = c.y - a.y;
    const double b2 = bx * bx + by * by;
    const double c2 = cx * cx + cy * cy;
    const double d = 2.0 * (bx * cy - by * cx);
    const double scale = std::max(b2, c2);

    if (std::abs(d) > 1e-14 * scale) {
        const double ux = (cy * b2 - by * c2) / d;
        const double uy = (bx * c2 - cx * b2) / d;
        if (std::isfinite(ux) && std::isfinite(uy)) {
            const Circle cand{a.x + ux, a.y + uy, std::hypot(ux, uy)};
            if (point_in_circle(cand, a) && point_in_circle(cand, b) && point_in_circle(cand, c)) {
                return cand;
            }
        }
    }

    const Circle cands[3] = {
        circle_from_2(a, b),
        circle_from_2(b, c),
        circle_from_2(a, c),
    };
    Circle best{0.0, 0.0, std::numeric_limits<double>::infinity()};
    for (const Circle& cand : cands) {
        if (point_in_circle(cand, a) && point_in_circle(cand, b) && point_in_circle(cand, c)) {
            if (cand.r < best.r) {
                best = cand;
            }
        }
    }
    if (std::isfinite(best.r)) {
        return best;
    }
    return cands[0];
}

// ---------- Sutherland-Hodgman helper ----------

Vec2 intersect_line_segment(Vec2 p, Vec2 q, Vec2 a, Vec2 b) noexcept {
    const double d1 = orient_pts(a, b, p);
    const double d2 = orient_pts(a, b, q);
    const double denom = d1 - d2;
    if (denom == 0.0) {
        return 0.5 * (p + q);
    }
    const double t = std::clamp(d1 / denom, 0.0, 1.0);
    return p + t * (q - p);
}

// ---------- Polygon Boolean helpers ----------

bool point_in_polygon_strict(Vec2 pt, const std::vector<Vec2>& poly) noexcept {
    bool inside = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2& pi = poly[i];
        const Vec2& pj = poly[j];
        if ((pi.y > pt.y) != (pj.y > pt.y)) {
            const double x_int = pj.x + (pt.y - pj.y) * (pi.x - pj.x) / (pi.y - pj.y);
            if (pt.x < x_int) {
                inside = !inside;
            }
        }
    }
    return inside;
}

class VertexPool {
public:
    explicit VertexPool(double snap_eps) : snap_eps_(snap_eps) {}

    std::size_t add_or_merge(Vec2 p) {
        std::size_t best_id = std::numeric_limits<std::size_t>::max();
        double best_d = snap_eps_;
        for (std::size_t i = 0; i < pts_.size(); ++i) {
            if (std::abs(pts_[i].x - p.x) <= snap_eps_ && std::abs(pts_[i].y - p.y) <= snap_eps_) {
                const double d = dist(pts_[i], p);
                if (d <= best_d) {
                    best_d = d;
                    best_id = i;
                }
            }
        }
        if (best_id != std::numeric_limits<std::size_t>::max()) {
            return best_id;
        }
        pts_.push_back(p);
        return pts_.size() - 1;
    }

    const Vec2& operator[](std::size_t i) const noexcept { return pts_[i]; }
    std::size_t size() const noexcept { return pts_.size(); }

private:
    double snap_eps_ = 1e-10;
    std::vector<Vec2> pts_;
};

using SegList = std::vector<std::pair<std::size_t, std::size_t>>;

void split_segments_at_pool_vertices(
    SegList& segs,
    const VertexPool& pool,
    double snap_eps) {
    SegList out;
    out.reserve(segs.size());
    std::vector<std::pair<double, std::size_t>> hits;

    for (const auto& [u, v] : segs) {
        if (u == v) {
            continue;
        }
        const Vec2 pu = pool[u];
        const Vec2 pv = pool[v];
        const Vec2 d = pv - pu;
        const double len = std::hypot(d.x, d.y);
        if (len <= snap_eps) {
            continue;
        }
        const double inv_len2 = 1.0 / (len * len);
        hits.clear();

        for (std::size_t w = 0; w < pool.size(); ++w) {
            if (w == u || w == v) {
                continue;
            }
            const Vec2 pw = pool[w];
            const double du = dist(pw, pu);
            const double dv = dist(pw, pv);
            if (du <= snap_eps || dv <= snap_eps) {
                continue;
            }
            const double t = dot(pw - pu, d) * inv_len2;
            if (t <= 0.0 || t >= 1.0) {
                continue;
            }
            const double perp = std::abs(cross(d, pw - pu)) / len;
            if (perp <= snap_eps) {
                hits.emplace_back(t, w);
            }
        }

        if (hits.empty()) {
            out.emplace_back(u, v);
        } else {
            std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            std::size_t prev = u;
            for (const auto& hit : hits) {
                const std::size_t w = hit.second;
                if (w != prev) {
                    out.emplace_back(prev, w);
                    prev = w;
                }
            }
            if (v != prev) {
                out.emplace_back(prev, v);
            }
        }
    }
    segs.swap(out);
}

enum class EdgeLoc {
    outside,
    inside,
    boundary_same,
    boundary_opposite,
};

bool has_directed_edge(const SegList& sorted_segs, std::size_t u, std::size_t v) noexcept {
    const std::pair<std::size_t, std::size_t> target{u, v};
    return std::binary_search(sorted_segs.begin(), sorted_segs.end(), target);
}

std::vector<EdgeLoc> classify_segments(
    const SegList& segs,
    const SegList& other_sorted,
    const std::vector<Vec2>& other_poly,
    const VertexPool& pool) {
    std::vector<EdgeLoc> loc(segs.size(), EdgeLoc::outside);
    for (std::size_t i = 0; i < segs.size(); ++i) {
        const std::size_t u = segs[i].first;
        const std::size_t v = segs[i].second;
        if (has_directed_edge(other_sorted, u, v)) {
            loc[i] = EdgeLoc::boundary_same;
        } else if (has_directed_edge(other_sorted, v, u)) {
            loc[i] = EdgeLoc::boundary_opposite;
        } else {
            const Vec2 mid = 0.5 * (pool[u] + pool[v]);
            loc[i] = point_in_polygon_strict(mid, other_poly) ? EdgeLoc::inside : EdgeLoc::outside;
        }
    }
    return loc;
}

double cw_turn_angle(Vec2 prev_pt, Vec2 curr_pt, Vec2 next_pt) noexcept {
    Vec2 ref = prev_pt - curr_pt;
    Vec2 dir = next_pt - curr_pt;
    const double r_len = std::hypot(ref.x, ref.y);
    const double d_len = std::hypot(dir.x, dir.y);
    if (r_len == 0.0 || d_len == 0.0) {
        return 2.0 * kPi;
    }
    ref = (1.0 / r_len) * ref;
    dir = (1.0 / d_len) * dir;
    const double ccw = std::atan2(cross(ref, dir), dot(ref, dir));
    double cw = -ccw;
    if (cw <= 0.0) {
        cw += 2.0 * kPi;
    }
    return cw;
}

// ---------- Skeleton pruning helpers ----------

constexpr int kDr[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
constexpr int kDc[8] = {0, 1, 1, 1, 0, -1, -1, -1};
constexpr double kStepLen[8] = {1.0, kSqrt2, 1.0, kSqrt2, 1.0, kSqrt2, 1.0, kSqrt2};

std::pair<int, int> neighbor_stats(
    const std::uint8_t* cur,
    std::size_t rows,
    std::size_t cols,
    std::size_t r,
    std::size_t c) noexcept {
    int mask[8]{};
    int deg = 0;
    for (int k = 0; k < 8; ++k) {
        const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + kDr[k];
        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + kDc[k];
        if (nr >= 0 && nr < static_cast<std::ptrdiff_t>(rows) &&
            nc >= 0 && nc < static_cast<std::ptrdiff_t>(cols)) {
            if (cur[static_cast<std::size_t>(nr) * cols + static_cast<std::size_t>(nc)] != 0) {
                mask[k] = 1;
                ++deg;
            }
        }
    }
    if (deg == 0) {
        return {0, 0};
    }
    if (deg == 8) {
        return {8, 1};
    }
    int c8 = 0;
    for (int k = 0; k < 8; ++k) {
        if (mask[k] == 0 && mask[(k + 1) % 8] == 1) {
            ++c8;
        }
    }
    return {deg, c8};
}

} // namespace

PolygonBooleanOp parse_polygon_boolean_op(std::string_view op) {
    if (op == "intersection") return PolygonBooleanOp::intersection;
    if (op == "union") return PolygonBooleanOp::union_op;
    if (op == "difference") return PolygonBooleanOp::difference;
    if (op == "xor") return PolygonBooleanOp::xor_op;
    throw std::invalid_argument("op must be one of 'intersection', 'union', 'difference', 'xor'");
}

MinAreaRectResult min_area_rect(const double* points, std::size_t num_points) {
    std::vector<Vec2> pts = read_and_validate_points(points, num_points, false, "points");
    std::vector<Vec2> hull = convex_hull_andrew(pts);

    MinAreaRectResult res;
    if (hull.size() == 1) {
        res.center_x = hull[0].x;
        res.center_y = hull[0].y;
        res.width = 0.0;
        res.height = 0.0;
        res.angle_rad = 0.0;
        for (std::size_t k = 0; k < 4; ++k) {
            res.corners[2 * k + 0] = hull[0].x;
            res.corners[2 * k + 1] = hull[0].y;
        }
        return res;
    }

    if (hull.size() == 2) {
        const Vec2 d = hull[1] - hull[0];
        const double len = std::hypot(d.x, d.y);
        if (len == 0.0) {
            res.center_x = hull[0].x;
            res.center_y = hull[0].y;
            for (std::size_t k = 0; k < 4; ++k) {
                res.corners[2 * k + 0] = hull[0].x;
                res.corners[2 * k + 1] = hull[0].y;
            }
            return res;
        }
        const Vec2 v = {d.x / len, d.y / len};
        const Vec2 u = {v.y, -v.x};
        build_rect_from_axes(pts, u, v, res);
        return res;
    }

    const std::size_t h = hull.size();
    auto find_argmax = [&](Vec2 dir) -> std::size_t {
        std::size_t best = 0;
        double best_v = dot(hull[0], dir);
        for (std::size_t k = 1; k < h; ++k) {
            const double val = dot(hull[k], dir);
            if (val >= best_v) {
                best_v = val;
                best = k;
            }
        }
        return best;
    };

    auto advance_max = [&](std::size_t& idx, Vec2 dir) {
        std::size_t steps = 0;
        double cur = dot(hull[idx], dir);
        while (steps < h) {
            const std::size_t nxt = (idx + 1) % h;
            const double val = dot(hull[nxt], dir);
            if (val >= cur) {
                idx = nxt;
                cur = val;
                ++steps;
            } else {
                break;
            }
        }
    };

    std::size_t idx_max_e = 0;
    std::size_t idx_max_n = 0;
    std::size_t idx_min_e = 0;

    double best_area = std::numeric_limits<double>::infinity();
    Vec2 best_u{1.0, 0.0};
    Vec2 best_v{0.0, 1.0};

    for (std::size_t i = 0; i < h; ++i) {
        const Vec2 edge = hull[(i + 1) % h] - hull[i];
        const double len = std::hypot(edge.x, edge.y);
        if (len == 0.0) {
            continue;
        }
        const Vec2 e = {edge.x / len, edge.y / len};
        const Vec2 n = {-e.y, e.x};
        const Vec2 neg_e = {-e.x, -e.y};

        if (i == 0) {
            idx_max_e = find_argmax(e);
            idx_max_n = find_argmax(n);
            idx_min_e = find_argmax(neg_e);
        } else {
            advance_max(idx_max_e, e);
            advance_max(idx_max_n, n);
            advance_max(idx_min_e, neg_e);
        }

        const double w_i = std::max(0.0, dot(hull[idx_max_e], e) - dot(hull[idx_min_e], e));
        const double h_i = std::max(0.0, dot(hull[idx_max_n], n) - dot(hull[i], n));
        const double area_i = w_i * h_i;
        if (area_i < best_area) {
            best_area = area_i;
            best_u = e;
            best_v = n;
        }
    }

    build_rect_from_axes(pts, best_u, best_v, res);
    return res;
}

MinEnclosingCircleResult min_enclosing_circle(const double* points, std::size_t num_points) {
    std::vector<Vec2> pts = read_and_validate_points(points, num_points, false, "points");
    const std::size_t n = pts.size();

    // Deterministic Fisher-Yates shuffle
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL);
    for (std::size_t i = n; i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(rng() % i);
        std::swap(pts[i - 1], pts[j]);
    }

    Circle c{pts[0].x, pts[0].y, 0.0};
    for (std::size_t i = 1; i < n; ++i) {
        if (!point_in_circle(c, pts[i])) {
            c = {pts[i].x, pts[i].y, 0.0};
            for (std::size_t j = 0; j < i; ++j) {
                if (!point_in_circle(c, pts[j])) {
                    c = circle_from_2(pts[i], pts[j]);
                    for (std::size_t k = 0; k < j; ++k) {
                        if (!point_in_circle(c, pts[k])) {
                            c = circle_from_3(pts[i], pts[j], pts[k]);
                        }
                    }
                }
            }
        }
    }

    double max_d = c.r;
    for (const Vec2& p : pts) {
        max_d = std::max(max_d, std::hypot(p.x - c.cx, p.y - c.cy));
    }

    return {c.cx, c.cy, max_d};
}

// FORMAL_PIN_START:POLYGON_CLIP_INVARIANTS
std::vector<double> clip_polygon_convex(
    const double* subject,
    std::size_t num_subject,
    const double* clip_polygon,
    std::size_t num_clip) {
    std::vector<Vec2> subj = read_and_validate_points(subject, num_subject, true, "subject");
    std::vector<Vec2> clip_raw = read_and_validate_points(clip_polygon, num_clip, true, "clip_polygon");

    if (clip_raw.size() < 3) {
        throw std::invalid_argument("clip_polygon must have at least 3 vertices");
    }

    const double c_scale = polygon_scale(clip_raw);
    const double c_eps = 1e-12 * c_scale;
    std::vector<Vec2> clip = dedup_consecutive(clip_raw, c_eps);
    if (clip.size() < 3) {
        throw std::invalid_argument("clip_polygon must have at least 3 distinct vertices");
    }

    double area2 = signed_area2(clip);
    if (std::abs(area2) <= 1e-12 * c_scale * c_scale) {
        throw std::invalid_argument("clip_polygon must have non-zero area");
    }
    if (area2 < 0.0) {
        std::reverse(clip.begin(), clip.end());
        area2 = -area2;
    }

    const std::size_t k = clip.size();
    for (std::size_t i = 0; i < k; ++i) {
        const Vec2& a = clip[i];
        const Vec2& b = clip[(i + 1) % k];
        const Vec2& c = clip[(i + 2) % k];
        const double l1 = dist(a, b);
        const double l2 = dist(b, c);
        if (orient_pts(a, b, c) < -1e-10 * l1 * l2) {
            throw std::invalid_argument("clip_polygon must be convex");
        }
    }

    if (subj.size() < 3) {
        return {};
    }
    const double s_scale = std::max(c_scale, polygon_scale(subj));
    const double v_eps = 1e-12 * s_scale;

    std::vector<Vec2> poly = dedup_consecutive(subj, v_eps);
    if (poly.size() < 3) {
        return {};
    }

    for (std::size_t i = 0; i < k; ++i) {
        const Vec2 a = clip[i];
        const Vec2 b = clip[(i + 1) % k];
        std::vector<Vec2> next;
        next.reserve(poly.size() + 2);
        const std::size_t m = poly.size();
        for (std::size_t j = 0; j < m; ++j) {
            const Vec2 prev = poly[(j + m - 1) % m];
            const Vec2 curr = poly[j];
            const bool in_prev = (orient_pts(a, b, prev) >= 0.0);
            const bool in_curr = (orient_pts(a, b, curr) >= 0.0);
            if (in_curr) {
                if (!in_prev) {
                    next.push_back(intersect_line_segment(prev, curr, a, b));
                }
                next.push_back(curr);
            } else if (in_prev) {
                next.push_back(intersect_line_segment(prev, curr, a, b));
            }
        }
        poly = dedup_consecutive(next, v_eps);
        if (poly.size() < 3) {
            return {};
        }
    }

    if (std::abs(signed_area2(poly)) <= 1e-12 * s_scale * s_scale) {
        return {};
    }

    std::vector<double> out(poly.size() * 2);
    for (std::size_t i = 0; i < poly.size(); ++i) {
        out[2 * i + 0] = poly[i].x;
        out[2 * i + 1] = poly[i].y;
    }
    return out;
}
// FORMAL_PIN_END:POLYGON_CLIP_INVARIANTS

std::vector<std::vector<double>> polygon_boolean(
    const double* poly_a_ptr,
    std::size_t num_a,
    const double* poly_b_ptr,
    std::size_t num_b,
    PolygonBooleanOp op) {
    std::vector<Vec2> raw_a = read_and_validate_points(poly_a_ptr, num_a, true, "poly_a");
    std::vector<Vec2> raw_b = read_and_validate_points(poly_b_ptr, num_b, true, "poly_b");

    if (raw_a.size() < 3 || raw_b.size() < 3) {
        throw std::invalid_argument("poly_a and poly_b must each have at least 3 vertices");
    }

    double min_x = raw_a[0].x, max_x = raw_a[0].x;
    double min_y = raw_a[0].y, max_y = raw_a[0].y;
    for (const Vec2& p : raw_a) {
        min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
    }
    for (const Vec2& p : raw_b) {
        min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
    }
    const double bbox_diag = std::max(1e-12, std::hypot(max_x - min_x, max_y - min_y));
    const double snap_eps = 1e-10 * bbox_diag;

    std::vector<Vec2> poly_a = simplify_ring_collinear(raw_a, snap_eps);
    std::vector<Vec2> poly_b = simplify_ring_collinear(raw_b, snap_eps);

    double area2_a = signed_area2(poly_a);
    double area2_b = signed_area2(poly_b);
    const double min_area2 = 1e-12 * bbox_diag * bbox_diag;
    if (poly_a.size() < 3 || std::abs(area2_a) <= min_area2) {
        throw std::invalid_argument("poly_a must be a non-degenerate polygon with non-zero area");
    }
    if (poly_b.size() < 3 || std::abs(area2_b) <= min_area2) {
        throw std::invalid_argument("poly_b must be a non-degenerate polygon with non-zero area");
    }
    if (area2_a < 0.0) {
        std::reverse(poly_a.begin(), poly_a.end());
    }
    if (area2_b < 0.0) {
        std::reverse(poly_b.begin(), poly_b.end());
    }

    const std::size_t na = poly_a.size();
    const std::size_t nb = poly_b.size();

    std::vector<std::vector<double>> splits_a(na, {0.0, 1.0});
    std::vector<std::vector<double>> splits_b(nb, {0.0, 1.0});

    for (std::size_t i = 0; i < na; ++i) {
        const Vec2 a0 = poly_a[i];
        const Vec2 a1 = poly_a[(i + 1) % na];
        const Vec2 da = a1 - a0;
        const double la = std::hypot(da.x, da.y);
        const double inv_la2 = 1.0 / (la * la);
        const double t_eps = snap_eps / la;

        const double ax_min = std::min(a0.x, a1.x) - snap_eps;
        const double ax_max = std::max(a0.x, a1.x) + snap_eps;
        const double ay_min = std::min(a0.y, a1.y) - snap_eps;
        const double ay_max = std::max(a0.y, a1.y) + snap_eps;

        for (std::size_t j = 0; j < nb; ++j) {
            const Vec2 b0 = poly_b[j];
            const Vec2 b1 = poly_b[(j + 1) % nb];
            if (std::max(b0.x, b1.x) < ax_min || std::min(b0.x, b1.x) > ax_max ||
                std::max(b0.y, b1.y) < ay_min || std::min(b0.y, b1.y) > ay_max) {
                continue;
            }

            const Vec2 db = b1 - b0;
            const double lb = std::hypot(db.x, db.y);
            const double inv_lb2 = 1.0 / (lb * lb);
            const double u_eps = snap_eps / lb;

            const double d_b0 = std::abs(orient_pts(a0, a1, b0)) / la;
            const double d_b1 = std::abs(orient_pts(a0, a1, b1)) / la;
            const double d_a0 = std::abs(orient_pts(b0, b1, a0)) / lb;
            const double d_a1 = std::abs(orient_pts(b0, b1, a1)) / lb;

            if (d_b0 <= snap_eps && d_b1 <= snap_eps) {
                const double t0 = dot(b0 - a0, da) * inv_la2;
                const double t1 = dot(b1 - a0, da) * inv_la2;
                if (t0 >= -t_eps && t0 <= 1.0 + t_eps) splits_a[i].push_back(std::clamp(t0, 0.0, 1.0));
                if (t1 >= -t_eps && t1 <= 1.0 + t_eps) splits_a[i].push_back(std::clamp(t1, 0.0, 1.0));

                const double u0 = dot(a0 - b0, db) * inv_lb2;
                const double u1 = dot(a1 - b0, db) * inv_lb2;
                if (u0 >= -u_eps && u0 <= 1.0 + u_eps) splits_b[j].push_back(std::clamp(u0, 0.0, 1.0));
                if (u1 >= -u_eps && u1 <= 1.0 + u_eps) splits_b[j].push_back(std::clamp(u1, 0.0, 1.0));
                continue;
            }

            bool endpoint_hit = false;
            if (d_b0 <= snap_eps) {
                const double t = dot(b0 - a0, da) * inv_la2;
                if (t >= -t_eps && t <= 1.0 + t_eps) {
                    splits_a[i].push_back(std::clamp(t, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_b1 <= snap_eps) {
                const double t = dot(b1 - a0, da) * inv_la2;
                if (t >= -t_eps && t <= 1.0 + t_eps) {
                    splits_a[i].push_back(std::clamp(t, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_a0 <= snap_eps) {
                const double u = dot(a0 - b0, db) * inv_lb2;
                if (u >= -u_eps && u <= 1.0 + u_eps) {
                    splits_b[j].push_back(std::clamp(u, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_a1 <= snap_eps) {
                const double u = dot(a1 - b0, db) * inv_lb2;
                if (u >= -u_eps && u <= 1.0 + u_eps) {
                    splits_b[j].push_back(std::clamp(u, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (endpoint_hit) {
                continue;
            }

            const double denom = cross(da, db);
            if (std::abs(denom) > 1e-14 * la * lb) {
                const Vec2 diff = b0 - a0;
                const double t = cross(diff, db) / denom;
                const double u = cross(diff, da) / denom;
                if (t >= -t_eps && t <= 1.0 + t_eps && u >= -u_eps && u <= 1.0 + u_eps) {
                    splits_a[i].push_back(std::clamp(t, 0.0, 1.0));
                    splits_b[j].push_back(std::clamp(u, 0.0, 1.0));
                }
            }
        }
    }

    VertexPool pool(snap_eps);
    std::vector<std::size_t> va_ids(na);
    std::vector<std::size_t> vb_ids(nb);
    for (std::size_t i = 0; i < na; ++i) {
        va_ids[i] = pool.add_or_merge(poly_a[i]);
    }
    for (std::size_t j = 0; j < nb; ++j) {
        vb_ids[j] = pool.add_or_merge(poly_b[j]);
    }

    SegList segs_a;
    segs_a.reserve(na * 2);
    for (std::size_t i = 0; i < na; ++i) {
        auto& ts = splits_a[i];
        std::sort(ts.begin(), ts.end());
        const Vec2 a0 = poly_a[i];
        const Vec2 da = poly_a[(i + 1) % na] - a0;
        std::size_t prev = va_ids[i];
        for (std::size_t k = 1; k + 1 < ts.size(); ++k) {
            const std::size_t wid = pool.add_or_merge(a0 + ts[k] * da);
            if (wid != prev) {
                segs_a.emplace_back(prev, wid);
                prev = wid;
            }
        }
        const std::size_t end_id = va_ids[(i + 1) % na];
        if (end_id != prev) {
            segs_a.emplace_back(prev, end_id);
        }
    }

    SegList segs_b;
    segs_b.reserve(nb * 2);
    for (std::size_t j = 0; j < nb; ++j) {
        auto& us = splits_b[j];
        std::sort(us.begin(), us.end());
        const Vec2 b0 = poly_b[j];
        const Vec2 db = poly_b[(j + 1) % nb] - b0;
        std::size_t prev = vb_ids[j];
        for (std::size_t k = 1; k + 1 < us.size(); ++k) {
            const std::size_t wid = pool.add_or_merge(b0 + us[k] * db);
            if (wid != prev) {
                segs_b.emplace_back(prev, wid);
                prev = wid;
            }
        }
        const std::size_t end_id = vb_ids[(j + 1) % nb];
        if (end_id != prev) {
            segs_b.emplace_back(prev, end_id);
        }
    }

    split_segments_at_pool_vertices(segs_a, pool, snap_eps);
    split_segments_at_pool_vertices(segs_b, pool, snap_eps);

    SegList sorted_a = segs_a;
    SegList sorted_b = segs_b;
    std::sort(sorted_a.begin(), sorted_a.end());
    std::sort(sorted_b.begin(), sorted_b.end());

    const auto loc_a = classify_segments(segs_a, sorted_b, poly_b, pool);
    const auto loc_b = classify_segments(segs_b, sorted_a, poly_a, pool);

    SegList selected;
    selected.reserve(segs_a.size() + segs_b.size());

    for (std::size_t i = 0; i < segs_a.size(); ++i) {
        const auto [u, v] = segs_a[i];
        switch (op) {
            case PolygonBooleanOp::intersection:
                if (loc_a[i] == EdgeLoc::inside || loc_a[i] == EdgeLoc::boundary_same) {
                    selected.emplace_back(u, v);
                }
                break;
            case PolygonBooleanOp::union_op:
                if (loc_a[i] == EdgeLoc::outside || loc_a[i] == EdgeLoc::boundary_same) {
                    selected.emplace_back(u, v);
                }
                break;
            case PolygonBooleanOp::difference:
                if (loc_a[i] == EdgeLoc::outside || loc_a[i] == EdgeLoc::boundary_opposite) {
                    selected.emplace_back(u, v);
                }
                break;
            case PolygonBooleanOp::xor_op:
                if (loc_a[i] == EdgeLoc::outside) {
                    selected.emplace_back(u, v);
                } else if (loc_a[i] == EdgeLoc::inside) {
                    selected.emplace_back(v, u);
                }
                break;
        }
    }

    for (std::size_t j = 0; j < segs_b.size(); ++j) {
        const auto [u, v] = segs_b[j];
        switch (op) {
            case PolygonBooleanOp::intersection:
                if (loc_b[j] == EdgeLoc::inside) {
                    selected.emplace_back(u, v);
                }
                break;
            case PolygonBooleanOp::union_op:
                if (loc_b[j] == EdgeLoc::outside) {
                    selected.emplace_back(u, v);
                }
                break;
            case PolygonBooleanOp::difference:
                if (loc_b[j] == EdgeLoc::inside) {
                    selected.emplace_back(v, u);
                }
                break;
            case PolygonBooleanOp::xor_op:
                if (loc_b[j] == EdgeLoc::outside) {
                    selected.emplace_back(u, v);
                } else if (loc_b[j] == EdgeLoc::inside) {
                    selected.emplace_back(v, u);
                }
                break;
        }
    }

    if (selected.empty()) {
        return {};
    }

    // Deduplicate and cancel opposite slits (u, v) and (v, u)
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());

    SegList filtered;
    filtered.reserve(selected.size());
    for (const auto& [u, v] : selected) {
        if (u != v && !std::binary_search(selected.begin(), selected.end(), std::make_pair(v, u))) {
            filtered.emplace_back(u, v);
        }
    }
    if (filtered.empty()) {
        return {};
    }

    const std::size_t nv = pool.size();
    std::vector<std::vector<std::size_t>> out_adj(nv);
    for (std::size_t e = 0; e < filtered.size(); ++e) {
        out_adj[filtered[e].first].push_back(e);
    }

    std::vector<std::uint8_t> used(filtered.size(), 0);
    std::vector<std::vector<Vec2>> raw_rings;

    for (std::size_t start_e = 0; start_e < filtered.size(); ++start_e) {
        if (used[start_e]) {
            continue;
        }
        std::vector<std::size_t> walk;
        walk.push_back(filtered[start_e].first);
        std::size_t curr = filtered[start_e].second;
        used[start_e] = 1;
        walk.push_back(curr);

        const std::size_t max_steps = filtered.size() + 2;
        for (std::size_t step = 0; step < max_steps; ++step) {
            if (walk.size() >= 2 && walk.back() == walk.front()) {
                walk.pop_back();
                if (walk.size() >= 3) {
                    std::vector<Vec2> ring;
                    ring.reserve(walk.size());
                    for (std::size_t vid : walk) {
                        ring.push_back(pool[vid]);
                    }
                    raw_rings.push_back(std::move(ring));
                }
                break;
            }

            // Check if curr closes an interior sub-cycle at index k > 0
            std::size_t repeat_idx = std::numeric_limits<std::size_t>::max();
            for (std::size_t k = 1; k + 1 < walk.size(); ++k) {
                if (walk[k] == curr) {
                    repeat_idx = k;
                    break;
                }
            }
            if (repeat_idx != std::numeric_limits<std::size_t>::max()) {
                if (walk.size() - 1 - repeat_idx >= 3) {
                    std::vector<Vec2> ring;
                    for (std::size_t k = repeat_idx; k + 1 < walk.size(); ++k) {
                        ring.push_back(pool[walk[k]]);
                    }
                    raw_rings.push_back(std::move(ring));
                }
                walk.resize(repeat_idx + 1);
            }

            const std::size_t prev = walk[walk.size() - 2];
            std::size_t best_e = std::numeric_limits<std::size_t>::max();
            double best_ang = std::numeric_limits<double>::infinity();
            for (std::size_t eid : out_adj[curr]) {
                if (used[eid]) {
                    continue;
                }
                const std::size_t nxt = filtered[eid].second;
                const double ang = cw_turn_angle(pool[prev], pool[curr], pool[nxt]);
                if (ang < best_ang) {
                    best_ang = ang;
                    best_e = eid;
                }
            }
            if (best_e == std::numeric_limits<std::size_t>::max()) {
                break;
            }
            used[best_e] = 1;
            curr = filtered[best_e].second;
            walk.push_back(curr);
        }
    }

    struct RingInfo {
        std::vector<Vec2> pts;
        double abs_area2 = 0.0;
    };
    std::vector<RingInfo> valid_rings;
    for (auto& rr : raw_rings) {
        std::vector<Vec2> simp = simplify_ring_collinear(rr, snap_eps);
        const double a2 = std::abs(signed_area2(simp));
        if (simp.size() >= 3 && a2 > min_area2) {
            // Canonicalize start vertex to lexicographically smallest (x, y)
            std::size_t min_idx = 0;
            for (std::size_t i = 1; i < simp.size(); ++i) {
                if (simp[i].x < simp[min_idx].x ||
                    (simp[i].x == simp[min_idx].x && simp[i].y < simp[min_idx].y)) {
                    min_idx = i;
                }
            }
            std::rotate(simp.begin(), simp.begin() + static_cast<std::ptrdiff_t>(min_idx), simp.end());
            valid_rings.push_back({std::move(simp), a2});
        }
    }

    std::sort(valid_rings.begin(), valid_rings.end(), [](const RingInfo& lhs, const RingInfo& rhs) {
        if (std::abs(lhs.abs_area2 - rhs.abs_area2) > 1e-12 * std::max(lhs.abs_area2, rhs.abs_area2)) {
            return lhs.abs_area2 > rhs.abs_area2;
        }
        if (lhs.pts[0].x != rhs.pts[0].x) {
            return lhs.pts[0].x < rhs.pts[0].x;
        }
        return lhs.pts[0].y < rhs.pts[0].y;
    });

    std::vector<std::vector<double>> result;
    result.reserve(valid_rings.size());
    for (const auto& ri : valid_rings) {
        std::vector<double> flat(ri.pts.size() * 2);
        for (std::size_t i = 0; i < ri.pts.size(); ++i) {
            flat[2 * i + 0] = ri.pts[i].x;
            flat[2 * i + 1] = ri.pts[i].y;
        }
        result.push_back(std::move(flat));
    }
    return result;
}

} // namespace slimcv::spatial

namespace slimcv {

void prune_skeleton_spurs_into(
    const std::uint8_t* skeleton,
    std::size_t rows,
    std::size_t cols,
    std::uint8_t* out,
    double min_length,
    bool preserve_cycles) {
    if (!std::isfinite(min_length) || min_length < 0.0) {
        throw std::invalid_argument("min_length must be finite and non-negative");
    }
    if (rows == 0 || cols == 0) {
        return;
    }
    if (skeleton == nullptr || out == nullptr) {
        throw std::invalid_argument("skeleton and out buffers must not be null");
    }

    const std::size_t n = rows * cols;
    std::vector<std::uint8_t> cur(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        cur[i] = skeleton[i] ? 1 : 0;
    }

    if (min_length == 0.0) {
        std::copy(cur.begin(), cur.end(), out);
        return;
    }

    std::vector<int> deg(n, 0);
    std::vector<std::uint8_t> to_remove(n, 0);
    std::vector<std::pair<std::size_t, double>> touched_junctions;
    std::vector<std::size_t> branch;

    while (true) {
        std::fill(deg.begin(), deg.end(), 0);
        std::fill(to_remove.begin(), to_remove.end(), 0);
        touched_junctions.clear();

        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t idx = r * cols + c;
                if (cur[idx] == 0) {
                    continue;
                }
                deg[idx] = spatial::neighbor_stats(cur.data(), rows, cols, r, c).first;
            }
        }

        bool any_removed = false;

        for (std::size_t idx = 0; idx < n; ++idx) {
            if (cur[idx] == 0) {
                continue;
            }
            if (deg[idx] == 0) {
                to_remove[idx] = 1;
                any_removed = true;
                continue;
            }
            if (deg[idx] != 1) {
                continue;
            }

            branch.clear();
            branch.push_back(idx);
            std::size_t prev = std::numeric_limits<std::size_t>::max();
            std::size_t curr = idx;
            double len = 0.0;

            while (true) {
                const std::size_t r = curr / cols;
                const std::size_t c = curr % cols;
                std::size_t nxt = std::numeric_limits<std::size_t>::max();
                double step_d = 0.0;
                for (int k = 0; k < 8; ++k) {
                    const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + spatial::kDr[k];
                    const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + spatial::kDc[k];
                    if (nr >= 0 && nr < static_cast<std::ptrdiff_t>(rows) &&
                        nc >= 0 && nc < static_cast<std::ptrdiff_t>(cols)) {
                        const std::size_t nidx = static_cast<std::size_t>(nr) * cols + static_cast<std::size_t>(nc);
                        if (cur[nidx] != 0 && nidx != prev) {
                            nxt = nidx;
                            step_d = spatial::kStepLen[k];
                            break;
                        }
                    }
                }
                if (nxt == std::numeric_limits<std::size_t>::max()) {
                    break;
                }

                len += step_d;
                if (deg[nxt] == 2) {
                    branch.push_back(nxt);
                    prev = curr;
                    curr = nxt;
                } else if (deg[nxt] == 1) {
                    branch.push_back(nxt);
                    if (len < min_length) {
                        for (std::size_t p : branch) {
                            to_remove[p] = 1;
                        }
                        any_removed = true;
                    }
                    break;
                } else {
                    // Check if nxt is a perpendicular stub pixel adjacent to a 4-connected wall junction q
                    bool stepped_to_wall = false;
                    const auto [nxt_deg, nxt_c8] = spatial::neighbor_stats(
                        cur.data(), rows, cols, nxt / cols, nxt % cols);
                    if (nxt_c8 == 2 && (nxt_deg == 3 || nxt_deg == 4)) {
                        const std::size_t nr0 = nxt / cols;
                        const std::size_t nc0 = nxt % cols;
                        for (int k = 0; k < 8; k += 2) {
                            const std::ptrdiff_t qr = static_cast<std::ptrdiff_t>(nr0) + spatial::kDr[k];
                            const std::ptrdiff_t qc = static_cast<std::ptrdiff_t>(nc0) + spatial::kDc[k];
                            if (qr < 0 || qr >= static_cast<std::ptrdiff_t>(rows) ||
                                qc < 0 || qc >= static_cast<std::ptrdiff_t>(cols)) {
                                continue;
                            }
                            const std::size_t qidx =
                                static_cast<std::size_t>(qr) * cols + static_cast<std::size_t>(qc);
                            if (cur[qidx] == 0 || qidx == curr) {
                                continue;
                            }
                            const int q_c8 = spatial::neighbor_stats(
                                cur.data(), rows, cols,
                                static_cast<std::size_t>(qr), static_cast<std::size_t>(qc)).second;
                            if (q_c8 < 3) {
                                continue;
                            }
                            // Verify every other neighbor of nxt is a perpendicular flank of q
                            const std::ptrdiff_t dr = spatial::kDr[k];
                            const std::ptrdiff_t dc = spatial::kDc[k];
                            bool clean_wall = true;
                            for (int m = 0; m < 8; ++m) {
                                const std::ptrdiff_t mr = static_cast<std::ptrdiff_t>(nr0) + spatial::kDr[m];
                                const std::ptrdiff_t mc = static_cast<std::ptrdiff_t>(nc0) + spatial::kDc[m];
                                if (mr < 0 || mr >= static_cast<std::ptrdiff_t>(rows) ||
                                    mc < 0 || mc >= static_cast<std::ptrdiff_t>(cols)) {
                                    continue;
                                }
                                const std::size_t midx =
                                    static_cast<std::size_t>(mr) * cols + static_cast<std::size_t>(mc);
                                if (cur[midx] == 0 || midx == curr || midx == qidx) {
                                    continue;
                                }
                                const bool is_flank1 = (mr == qr + dc && mc == qc + dr);
                                const bool is_flank2 = (mr == qr - dc && mc == qc - dr);
                                if (!is_flank1 && !is_flank2) {
                                    clean_wall = false;
                                    break;
                                }
                            }
                            if (clean_wall) {
                                branch.push_back(nxt);
                                len += 1.0;
                                if (len < min_length) {
                                    for (std::size_t p : branch) {
                                        to_remove[p] = 1;
                                    }
                                    any_removed = true;
                                    touched_junctions.emplace_back(qidx, len);
                                }
                                stepped_to_wall = true;
                                break;
                            }
                        }
                    }
                    if (!stepped_to_wall && len < min_length) {
                        for (std::size_t p : branch) {
                            to_remove[p] = 1;
                        }
                        any_removed = true;
                        touched_junctions.emplace_back(nxt, len);
                    }
                    break;
                }
            }
        }

        if (!any_removed) {
            break;
        }

        for (std::size_t i = 0; i < n; ++i) {
            if (to_remove[i] != 0) {
                cur[i] = 0;
            }
        }

        // Remove redundant corner stubs that were junction pixels (deg >= 3) before spur removal
        // and now have deg == 2 with 4-adjacent neighbors (C8 == 1) without breaking cycles.
        for (const auto& [jidx, branch_len] : touched_junctions) {
            if (cur[jidx] == 0) {
                continue;
            }
            const std::size_t r = jidx / cols;
            const std::size_t c = jidx % cols;
            const auto [d8, c8] = spatial::neighbor_stats(cur.data(), rows, cols, r, c);
            if (d8 == 2 && c8 == 1 && branch_len + 1.0 < min_length) {
                if (preserve_cycles) {
                    int n_high = 0;
                    for (int k = 0; k < 8; ++k) {
                        const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + spatial::kDr[k];
                        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + spatial::kDc[k];
                        if (nr >= 0 && nr < static_cast<std::ptrdiff_t>(rows) &&
                            nc >= 0 && nc < static_cast<std::ptrdiff_t>(cols)) {
                            const std::size_t nidx = static_cast<std::size_t>(nr) * cols + static_cast<std::size_t>(nc);
                            if (cur[nidx] != 0) {
                                const int nd = spatial::neighbor_stats(
                                    cur.data(), rows, cols, static_cast<std::size_t>(nr), static_cast<std::size_t>(nc)).first;
                                if (nd >= 3) {
                                    ++n_high;
                                }
                            }
                        }
                    }
                    if (n_high == 0) {
                        continue;
                    }
                }
                cur[jidx] = 0;
            }
        }
    }

    if (!preserve_cycles) {
        // Remove pure closed-loop components whose geodesic perimeter is strictly shorter than min_length.
        std::vector<std::uint8_t> visited(n, 0);
        std::vector<std::size_t> comp;
        std::vector<std::size_t> stack;

        for (std::size_t start = 0; start < n; ++start) {
            if (cur[start] == 0 || visited[start] != 0) {
                continue;
            }
            comp.clear();
            stack.clear();
            stack.push_back(start);
            visited[start] = 1;
            bool has_endpoint = false;

            while (!stack.empty()) {
                const std::size_t u = stack.back();
                stack.pop_back();
                comp.push_back(u);
                const std::size_t r = u / cols;
                const std::size_t c = u % cols;
                int u_deg = 0;
                for (int k = 0; k < 8; ++k) {
                    const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + spatial::kDr[k];
                    const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + spatial::kDc[k];
                    if (nr >= 0 && nr < static_cast<std::ptrdiff_t>(rows) &&
                        nc >= 0 && nc < static_cast<std::ptrdiff_t>(cols)) {
                        const std::size_t v = static_cast<std::size_t>(nr) * cols + static_cast<std::size_t>(nc);
                        if (cur[v] != 0) {
                            ++u_deg;
                            if (visited[v] == 0) {
                                visited[v] = 1;
                                stack.push_back(v);
                            }
                        }
                    }
                }
                if (u_deg <= 1) {
                    has_endpoint = true;
                }
            }

            if (!has_endpoint) {
                double edge_sum = 0.0;
                for (std::size_t u : comp) {
                    const std::size_t r = u / cols;
                    const std::size_t c = u % cols;
                    for (int k = 0; k < 8; ++k) {
                        const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + spatial::kDr[k];
                        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + spatial::kDc[k];
                        if (nr < 0 || nr >= static_cast<std::ptrdiff_t>(rows) ||
                            nc < 0 || nc >= static_cast<std::ptrdiff_t>(cols)) {
                            continue;
                        }
                        const std::size_t v = static_cast<std::size_t>(nr) * cols + static_cast<std::size_t>(nc);
                        if (cur[v] == 0 || v <= u) {
                            continue;
                        }
                        // Skip redundant diagonal chord across an occupied 4-connected corner
                        if (spatial::kDr[k] != 0 && spatial::kDc[k] != 0) {
                            const std::size_t p1 = r * cols + static_cast<std::size_t>(nc);
                            const std::size_t p2 = static_cast<std::size_t>(nr) * cols + c;
                            if (cur[p1] != 0 || cur[p2] != 0) {
                                continue;
                            }
                        }
                        edge_sum += spatial::kStepLen[k];
                    }
                }
                if (edge_sum < min_length) {
                    for (std::size_t u : comp) {
                        cur[u] = 0;
                    }
                }
            }
        }
    }

    std::copy(cur.begin(), cur.end(), out);
}

} // namespace slimcv
