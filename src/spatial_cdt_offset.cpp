#include "slimcv/warp_vectorize.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slimcv::spatial {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double dist(Vec2 a, Vec2 b) noexcept { return std::hypot(a.x - b.x, a.y - b.y); }

inline double orient_pts(Vec2 a, Vec2 b, Vec2 c) noexcept {
    const double pa[2]{a.x, a.y};
    const double pb[2]{b.x, b.y};
    const double pc[2]{c.x, c.y};
    return orient2d(pa, pb, pc);
}

inline double incircle_pts(Vec2 a, Vec2 b, Vec2 c, Vec2 d) noexcept {
    const double pa[2]{a.x, a.y};
    const double pb[2]{b.x, b.y};
    const double pc[2]{c.x, c.y};
    const double pd[2]{d.x, d.y};
    return incircle(pa, pb, pc, pd);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

// ============================================================================
// 4. Constrained Delaunay Triangulation Helpers
// ============================================================================

struct CdtTri {
    std::int64_t v[3] = {-1, -1, -1};
    std::int64_t n[3] = {-1, -1, -1}; // neighbor opposite v[k]
    bool c[3] = {false, false, false}; // constrained edge opposite v[k]
    bool alive = true;
};

inline int find_vertex_slot(const CdtTri& t, std::int64_t vert) noexcept {
    for (int k = 0; k < 3; ++k) {
        if (t.v[k] == vert) {
            return k;
        }
    }
    return -1;
}

inline int find_directed_edge_slot(const CdtTri& t, std::int64_t a, std::int64_t b) noexcept {
    for (int k = 0; k < 3; ++k) {
        if (t.v[(k + 1) % 3] == a && t.v[(k + 2) % 3] == b) {
            return k;
        }
    }
    return -1;
}

inline void replace_tri_neighbor(
    std::vector<CdtTri>& tris,
    std::int64_t target,
    std::int64_t old_n,
    std::int64_t new_n) noexcept {
    if (target < 0) {
        return;
    }
    CdtTri& t = tris[static_cast<std::size_t>(target)];
    for (int k = 0; k < 3; ++k) {
        if (t.n[k] == old_n) {
            t.n[k] = new_n;
            return;
        }
    }
}

struct CavityEdge {
    std::int64_t a = -1;
    std::int64_t b = -1;
    std::int64_t ext_tri = -1;
    bool constrained = false;
};

std::vector<std::array<std::int64_t, 3>> ear_clip_ccw(
    const std::vector<std::int64_t>& poly,
    const std::vector<Vec2>& pts) {
    const std::size_t m = poly.size();
    std::vector<std::array<std::int64_t, 3>> out;
    if (m < 3) {
        return out;
    }
    out.reserve(m - 2);
    if (m == 3) {
        out.push_back({poly[0], poly[1], poly[2]});
        return out;
    }

    std::vector<std::int64_t> rem = poly;
    auto is_valid_ear = [&](std::size_t idx, bool allow_zero_area) -> bool {
        const std::size_t k = rem.size();
        const std::int64_t a = rem[(idx + k - 1) % k];
        const std::int64_t b = rem[idx];
        const std::int64_t c = rem[(idx + 1) % k];
        const double o = orient_pts(pts[static_cast<std::size_t>(a)],
                                    pts[static_cast<std::size_t>(b)],
                                    pts[static_cast<std::size_t>(c)]);
        if (allow_zero_area ? (o < 0.0) : (o <= 0.0)) {
            return false;
        }
        const Vec2 pa = pts[static_cast<std::size_t>(a)];
        const Vec2 pb = pts[static_cast<std::size_t>(b)];
        const Vec2 pc = pts[static_cast<std::size_t>(c)];
        for (std::size_t j = 0; j < k; ++j) {
            const std::int64_t p = rem[j];
            if (p == a || p == b || p == c) {
                continue;
            }
            const Vec2 pp = pts[static_cast<std::size_t>(p)];
            if (orient_pts(pa, pb, pp) >= 0.0 &&
                orient_pts(pb, pc, pp) >= 0.0 &&
                orient_pts(pc, pa, pp) >= 0.0) {
                return false;
            }
        }
        return true;
    };

    while (rem.size() > 3) {
        bool clipped = false;
        for (std::size_t pass = 0; pass < 2 && !clipped; ++pass) {
            const bool allow_zero = (pass == 1);
            for (std::size_t i = 0; i < rem.size(); ++i) {
                if (is_valid_ear(i, allow_zero)) {
                    const std::size_t k = rem.size();
                    out.push_back({rem[(i + k - 1) % k], rem[i], rem[(i + 1) % k]});
                    rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(i));
                    clipped = true;
                    break;
                }
            }
        }
        if (!clipped) {
            throw std::runtime_error("Ear clipping failed on CDT cavity polygon");
        }
    }
    out.push_back({rem[0], rem[1], rem[2]});
    return out;
}

// ============================================================================
// 5. Polygon Offsetting Arrangement Helpers
// ============================================================================

struct AABB {
    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
};

AABB compute_aabb(const std::vector<Vec2>& poly) noexcept {
    AABB b{poly[0].x, poly[0].y, poly[0].x, poly[0].y};
    for (const Vec2& p : poly) {
        b.min_x = std::min(b.min_x, p.x);
        b.min_y = std::min(b.min_y, p.y);
        b.max_x = std::max(b.max_x, p.x);
        b.max_y = std::max(b.max_y, p.y);
    }
    return b;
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
            if (perp <= snap_eps && proj >= -1.0e-9 && proj <= 1.0 + 1.0e-9) {
                changed = true;
                continue;
            }
            next.push_back(b);
        }
        cur.swap(next);
    }
    return cur;
}

bool point_in_poly_winding(const std::vector<Vec2>& poly, Vec2 pt) noexcept {
    int winding = 0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec2& a = poly[i];
        const Vec2& b = poly[(i + 1) % n];
        if (a.y <= pt.y) {
            if (b.y > pt.y && orient_pts(a, b, pt) > 0.0) {
                ++winding;
            }
        } else {
            if (b.y <= pt.y && orient_pts(a, b, pt) < 0.0) {
                --winding;
            }
        }
    }
    return winding != 0;
}

class VertexPool {
public:
    explicit VertexPool(double eps) noexcept : eps_(eps) {}

    std::size_t add_or_merge(Vec2 p) {
        for (std::size_t i = 0; i < pts_.size(); ++i) {
            if (dist(pts_[i], p) <= eps_) {
                return i;
            }
        }
        pts_.push_back(p);
        return pts_.size() - 1;
    }

    const Vec2& operator[](std::size_t idx) const noexcept { return pts_[idx]; }
    std::size_t size() const noexcept { return pts_.size(); }

private:
    std::vector<Vec2> pts_;
    double eps_ = 0.0;
};

double point_to_segment_dist(Vec2 p, Vec2 a, Vec2 b) noexcept {
    const Vec2 ab = b - a;
    const double l2 = dot(ab, ab);
    if (l2 <= 1.0e-24) {
        return dist(p, a);
    }
    const double t = std::clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    return dist(p, a + t * ab);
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
    return (ccw <= 0.0) ? (-ccw) : (2.0 * kPi - ccw);
}

} // namespace

// ============================================================================
// 4. Constrained Delaunay Triangulation Implementation
// ============================================================================

std::vector<std::int64_t> constrained_delaunay(
    const double* points,
    std::size_t num_points,
    const std::int64_t* edges,
    std::size_t num_edges) {
    if (num_points < 3) {
        throw std::invalid_argument("constrained_delaunay requires at least 3 points");
    }
    if (points == nullptr) {
        throw std::invalid_argument("points pointer must not be null");
    }
    if (num_edges > 0 && edges == nullptr) {
        throw std::invalid_argument("edges pointer must not be null when num_edges > 0");
    }

    std::vector<Vec2> pts(num_points);
    for (std::size_t i = 0; i < num_points; ++i) {
        const double x = points[2 * i + 0];
        const double y = points[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            throw std::invalid_argument("constrained_delaunay points must be finite");
        }
        pts[i] = {x, y};
    }

    // Build initial exact-predicate unconstrained Delaunay triangulation
    Delaunay2D dt(points, num_points);
    const auto& init_simplices = dt.simplices();
    const auto& init_neighbors = dt.neighbors();
    const std::size_t num_tris = dt.num_simplices();

    if (num_edges == 0) {
        return init_simplices;
    }

    std::vector<CdtTri> tris(num_tris);
    std::vector<std::int64_t> vertex_tri(num_points, -1);
    for (std::size_t t = 0; t < num_tris; ++t) {
        for (int k = 0; k < 3; ++k) {
            const std::int64_t vid = init_simplices[t * 3 + static_cast<std::size_t>(k)];
            tris[t].v[k] = vid;
            tris[t].n[k] = init_neighbors[t * 3 + static_cast<std::size_t>(k)];
            tris[t].c[k] = false;
            vertex_tri[static_cast<std::size_t>(vid)] = static_cast<std::int64_t>(t);
        }
        tris[t].alive = true;
    }

    std::queue<std::pair<std::int64_t, std::int64_t>> edge_queue;
    for (std::size_t e = 0; e < num_edges; ++e) {
        const std::int64_t u = edges[2 * e + 0];
        const std::int64_t v = edges[2 * e + 1];
        if (u < 0 || v < 0 ||
            static_cast<std::size_t>(u) >= num_points ||
            static_cast<std::size_t>(v) >= num_points) {
            throw std::invalid_argument("constrained edge index out of range");
        }
        if (u == v) {
            continue;
        }
        if (vertex_tri[static_cast<std::size_t>(u)] < 0 ||
            vertex_tri[static_cast<std::size_t>(v)] < 0) {
            throw std::invalid_argument("constrained edge references duplicate point");
        }
        edge_queue.emplace(u, v);
    }

    auto collect_tris_around_vertex = [&](std::int64_t u) -> std::vector<std::int64_t> {
        std::vector<std::int64_t> ring;
        const std::int64_t start = vertex_tri[static_cast<std::size_t>(u)];
        if (start < 0) {
            return ring;
        }
        // Walk CCW around u
        std::int64_t cur = start;
        bool full_loop = false;
        while (cur >= 0) {
            ring.push_back(cur);
            const int ui = find_vertex_slot(tris[static_cast<std::size_t>(cur)], u);
            const std::int64_t nxt = tris[static_cast<std::size_t>(cur)].n[(ui + 1) % 3];
            if (nxt == start) {
                full_loop = true;
                break;
            }
            cur = nxt;
        }
        if (!full_loop) {
            // Walk CW from start to reach opposite boundary
            cur = start;
            while (true) {
                const int ui = find_vertex_slot(tris[static_cast<std::size_t>(cur)], u);
                const std::int64_t prv = tris[static_cast<std::size_t>(cur)].n[(ui + 2) % 3];
                if (prv < 0 || prv == start) {
                    break;
                }
                ring.push_back(prv);
                cur = prv;
            }
        }
        return ring;
    };

    auto mark_existing_edge = [&](std::int64_t u, std::int64_t v) -> bool {
        const auto around = collect_tris_around_vertex(u);
        for (std::int64_t ti : around) {
            const CdtTri& t = tris[static_cast<std::size_t>(ti)];
            const int slot_uv = find_directed_edge_slot(t, u, v);
            if (slot_uv >= 0) {
                tris[static_cast<std::size_t>(ti)].c[slot_uv] = true;
                const std::int64_t nb = tris[static_cast<std::size_t>(ti)].n[slot_uv];
                if (nb >= 0) {
                    const int nb_slot = find_directed_edge_slot(tris[static_cast<std::size_t>(nb)], v, u);
                    if (nb_slot >= 0) {
                        tris[static_cast<std::size_t>(nb)].c[nb_slot] = true;
                    }
                }
                return true;
            }
            const int slot_vu = find_directed_edge_slot(t, v, u);
            if (slot_vu >= 0) {
                tris[static_cast<std::size_t>(ti)].c[slot_vu] = true;
                const std::int64_t nb = tris[static_cast<std::size_t>(ti)].n[slot_vu];
                if (nb >= 0) {
                    const int nb_slot = find_directed_edge_slot(tris[static_cast<std::size_t>(nb)], u, v);
                    if (nb_slot >= 0) {
                        tris[static_cast<std::size_t>(nb)].c[nb_slot] = true;
                    }
                }
                return true;
            }
        }
        return false;
    };

    while (!edge_queue.empty()) {
        const auto [u, v] = edge_queue.front();
        edge_queue.pop();
        if (u == v) {
            continue;
        }
        if (mark_existing_edge(u, v)) {
            continue;
        }

        const Vec2 pu = pts[static_cast<std::size_t>(u)];
        const Vec2 pv = pts[static_cast<std::size_t>(v)];
        const Vec2 duv = pv - pu;

        // Locate starting triangle around u straddling ray u -> v
        std::int64_t t0 = -1;
        std::int64_t cur_a = -1;
        std::int64_t cur_b = -1;
        std::int64_t collinear_mid = -1;

        const auto around_u = collect_tris_around_vertex(u);
        for (std::int64_t ti : around_u) {
            const CdtTri& t = tris[static_cast<std::size_t>(ti)];
            const int ui = find_vertex_slot(t, u);
            const std::int64_t a = t.v[(ui + 1) % 3];
            const std::int64_t b = t.v[(ui + 2) % 3];
            const Vec2 pa = pts[static_cast<std::size_t>(a)];
            const Vec2 pb = pts[static_cast<std::size_t>(b)];

            const double oa = orient_pts(pu, pv, pa);
            const double ob = orient_pts(pu, pv, pb);
            if (oa == 0.0 && dot(pa - pu, duv) > 0.0 && dot(pa - pv, duv) < 0.0) {
                collinear_mid = a;
                break;
            }
            if (ob == 0.0 && dot(pb - pu, duv) > 0.0 && dot(pb - pv, duv) < 0.0) {
                collinear_mid = b;
                break;
            }
            if (oa < 0.0 && ob > 0.0) {
                t0 = ti;
                cur_a = a;
                cur_b = b;
                break;
            }
        }

        if (collinear_mid >= 0) {
            edge_queue.emplace(u, collinear_mid);
            edge_queue.emplace(collinear_mid, v);
            continue;
        }
        if (t0 < 0) {
            throw std::runtime_error("CDT failed to locate starting triangle for constraint edge");
        }

        // Walk intersected triangles from t0 to v
        std::vector<std::int64_t> intersected;
        intersected.push_back(t0);

        std::vector<std::int64_t> right_chain; // a_0, a_1, ..., a_last
        std::vector<CavityEdge> right_edges;   // (u, a_0), (a_0, a_1), ..., (a_last, v)
        std::vector<std::int64_t> left_chain_fwd; // b_0, b_1, ..., b_last
        std::vector<CavityEdge> left_edges_fwd;   // (b_0, u), (b_1, b_0), ..., (v, b_last)

        {
            const CdtTri& tri0 = tris[static_cast<std::size_t>(t0)];
            const int slot_ua = find_directed_edge_slot(tri0, u, cur_a);
            const int slot_bu = find_directed_edge_slot(tri0, cur_b, u);
            right_chain.push_back(cur_a);
            right_edges.push_back({u, cur_a, tri0.n[slot_ua], tri0.c[slot_ua]});
            left_chain_fwd.push_back(cur_b);
            left_edges_fwd.push_back({cur_b, u, tri0.n[slot_bu], tri0.c[slot_bu]});
        }

        std::int64_t cur_t = t0;
        std::int64_t split_mid = -1;
        const std::size_t max_walk = tris.size() + 4;
        bool reached_v = false;

        for (std::size_t step = 0; step < max_walk; ++step) {
            const CdtTri& ct = tris[static_cast<std::size_t>(cur_t)];
            const int exit_slot = find_directed_edge_slot(ct, cur_a, cur_b);
            if (exit_slot < 0) {
                throw std::runtime_error("CDT walk lost shared edge");
            }
            if (ct.c[exit_slot]) {
                throw std::invalid_argument("Constrained edges intersect");
            }
            const std::int64_t nxt = ct.n[exit_slot];
            if (nxt < 0) {
                throw std::runtime_error("CDT walk exited convex hull unexpectedly");
            }

            const CdtTri& nt = tris[static_cast<std::size_t>(nxt)];
            const int opp_slot = find_directed_edge_slot(nt, cur_b, cur_a);
            if (opp_slot < 0) {
                throw std::runtime_error("CDT neighbor adjacency corrupted");
            }
            const std::int64_t w = nt.v[opp_slot];
            intersected.push_back(nxt);

            if (w == v) {
                const int slot_av = find_directed_edge_slot(nt, cur_a, v);
                const int slot_vb = find_directed_edge_slot(nt, v, cur_b);
                right_edges.push_back({cur_a, v, nt.n[slot_av], nt.c[slot_av]});
                left_edges_fwd.push_back({v, cur_b, nt.n[slot_vb], nt.c[slot_vb]});
                reached_v = true;
                break;
            }

            const double ow = orient_pts(pu, pv, pts[static_cast<std::size_t>(w)]);
            if (ow == 0.0) {
                split_mid = w;
                break;
            }
            if (ow > 0.0) {
                // w is on LEFT of u -> v; (w, cur_b) is an outer boundary edge of Left cavity
                const int slot_wb = find_directed_edge_slot(nt, w, cur_b);
                left_chain_fwd.push_back(w);
                left_edges_fwd.push_back({w, cur_b, nt.n[slot_wb], nt.c[slot_wb]});
                cur_b = w;
                cur_t = nxt;
            } else {
                // w is on RIGHT of u -> v; (cur_a, w) is an outer boundary edge of Right cavity
                const int slot_aw = find_directed_edge_slot(nt, cur_a, w);
                right_chain.push_back(w);
                right_edges.push_back({cur_a, w, nt.n[slot_aw], nt.c[slot_aw]});
                cur_a = w;
                cur_t = nxt;
            }
        }

        if (split_mid >= 0) {
            edge_queue.emplace(u, split_mid);
            edge_queue.emplace(split_mid, v);
            continue;
        }
        if (!reached_v) {
            throw std::runtime_error("CDT walk did not reach target vertex");
        }

        // Build Left polygon CCW: [u, v, b_last, ..., b_0]
        std::vector<std::int64_t> poly_L;
        poly_L.reserve(2 + left_chain_fwd.size());
        poly_L.push_back(u);
        poly_L.push_back(v);
        for (std::size_t i = left_chain_fwd.size(); i-- > 0;) {
            poly_L.push_back(left_chain_fwd[i]);
        }

        // Build Right polygon CCW: [v, u, a_0, ..., a_last]
        std::vector<std::int64_t> poly_R;
        poly_R.reserve(2 + right_chain.size());
        poly_R.push_back(v);
        poly_R.push_back(u);
        for (std::int64_t a_id : right_chain) {
            poly_R.push_back(a_id);
        }

        const auto tris_L = ear_clip_ccw(poly_L, pts);
        const auto tris_R = ear_clip_ccw(poly_R, pts);
        if (tris_L.size() + tris_R.size() != intersected.size()) {
            throw std::runtime_error("CDT cavity triangle count mismatch");
        }

        // Collect all external edges of both cavities plus the new constrained edge (u, v)/(v, u)
        std::vector<CavityEdge> all_ext;
        all_ext.reserve(left_edges_fwd.size() + right_edges.size() + 2);
        for (const auto& ce : left_edges_fwd) {
            all_ext.push_back(ce);
        }
        for (const auto& ce : right_edges) {
            all_ext.push_back(ce);
        }

        // Reuse the intersected triangle slots for the new triangles
        const std::size_t n_L = tris_L.size();
        const std::size_t n_tot = intersected.size();
        for (std::size_t i = 0; i < n_tot; ++i) {
            const std::int64_t tid = intersected[i];
            CdtTri& t = tris[static_cast<std::size_t>(tid)];
            const auto& tv = (i < n_L) ? tris_L[i] : tris_R[i - n_L];
            t.v[0] = tv[0];
            t.v[1] = tv[1];
            t.v[2] = tv[2];
            t.n[0] = t.n[1] = t.n[2] = -1;
            t.c[0] = t.c[1] = t.c[2] = false;
            t.alive = true;
            for (int k = 0; k < 3; ++k) {
                vertex_tri[static_cast<std::size_t>(t.v[k])] = tid;
            }
        }

        // Wire external boundary edges and constrained edge (u, v)
        auto match_and_wire_ext = [&](std::int64_t tid, int k) {
            CdtTri& t = tris[static_cast<std::size_t>(tid)];
            const std::int64_t ea = t.v[(k + 1) % 3];
            const std::int64_t eb = t.v[(k + 2) % 3];
            for (const auto& ce : all_ext) {
                if (ce.a == ea && ce.b == eb) {
                    t.n[k] = ce.ext_tri;
                    t.c[k] = ce.constrained;
                    if (ce.ext_tri >= 0) {
                        CdtTri& ext = tris[static_cast<std::size_t>(ce.ext_tri)];
                        const int es = find_directed_edge_slot(ext, eb, ea);
                        if (es >= 0) {
                            ext.n[es] = tid;
                            ext.c[es] = ce.constrained;
                        }
                    }
                    return true;
                }
            }
            return false;
        };

        // Wire internal cavity edges (including constrained (u, v) between L and R)
        struct HalfEdgeRef {
            std::int64_t a;
            std::int64_t b;
            std::int64_t tid;
            int slot;
        };
        std::vector<HalfEdgeRef> internal_edges;
        internal_edges.reserve(3 * n_tot);

        for (std::size_t i = 0; i < n_tot; ++i) {
            const std::int64_t tid = intersected[i];
            for (int k = 0; k < 3; ++k) {
                if (!match_and_wire_ext(tid, k)) {
                    const CdtTri& t = tris[static_cast<std::size_t>(tid)];
                    internal_edges.push_back({t.v[(k + 1) % 3], t.v[(k + 2) % 3], tid, k});
                }
            }
        }

        std::vector<std::pair<std::int64_t, std::int64_t>> flip_queue;
        flip_queue.reserve(internal_edges.size());
        for (std::size_t i = 0; i < internal_edges.size(); ++i) {
            const auto& he = internal_edges[i];
            if (tris[static_cast<std::size_t>(he.tid)].n[he.slot] >= 0) {
                continue;
            }
            for (std::size_t j = i + 1; j < internal_edges.size(); ++j) {
                const auto& opp = internal_edges[j];
                if (opp.a == he.b && opp.b == he.a) {
                    const bool is_new_constraint =
                        ((he.a == u && he.b == v) || (he.a == v && he.b == u));
                    tris[static_cast<std::size_t>(he.tid)].n[he.slot] = opp.tid;
                    tris[static_cast<std::size_t>(opp.tid)].n[opp.slot] = he.tid;
                    tris[static_cast<std::size_t>(he.tid)].c[he.slot] = is_new_constraint;
                    tris[static_cast<std::size_t>(opp.tid)].c[opp.slot] = is_new_constraint;
                    if (!is_new_constraint) {
                        flip_queue.emplace_back(he.tid, he.slot);
                    }
                    break;
                }
            }
        }

        // Lawson edge flipping on interior edges of L and R using exact orient2d + incircle
        while (!flip_queue.empty()) {
            const auto [t1_id, s1] = flip_queue.back();
            flip_queue.pop_back();

            CdtTri& t1 = tris[static_cast<std::size_t>(t1_id)];
            if (!t1.alive || t1.c[s1]) {
                continue;
            }
            const std::int64_t t2_id = t1.n[s1];
            if (t2_id < 0) {
                continue;
            }
            // Only flip interior edges within the newly retriangulated cavity
            const bool t2_in_cavity =
                (std::find(intersected.begin(), intersected.end(), t2_id) != intersected.end());
            if (!t2_in_cavity) {
                continue;
            }

            const std::int64_t p = t1.v[s1];
            const std::int64_t a = t1.v[(s1 + 1) % 3];
            const std::int64_t b = t1.v[(s1 + 2) % 3];
            CdtTri& t2 = tris[static_cast<std::size_t>(t2_id)];
            const int s2 = find_directed_edge_slot(t2, b, a);
            if (s2 < 0 || t2.c[s2]) {
                continue;
            }
            const std::int64_t q = t2.v[s2];

            // Verify strict convexity of quad (p, a, q, b) before flipping
            const Vec2 pp = pts[static_cast<std::size_t>(p)];
            const Vec2 pa = pts[static_cast<std::size_t>(a)];
            const Vec2 pb = pts[static_cast<std::size_t>(b)];
            const Vec2 pq = pts[static_cast<std::size_t>(q)];
            if (orient_pts(pp, pa, pq) <= 0.0 || orient_pts(pp, pq, pb) <= 0.0) {
                continue;
            }
            if (incircle_pts(pp, pa, pb, pq) <= 0.0) {
                continue;
            }

            // Flip (a, b) -> (p, q):
            // new t1 = (p, a, q), new t2 = (p, q, b)
            const std::int64_t n_pa = t1.n[(s1 + 2) % 3];
            const std::int64_t n_bp = t1.n[(s1 + 1) % 3];
            const bool c_pa = t1.c[(s1 + 2) % 3];
            const bool c_bp = t1.c[(s1 + 1) % 3];

            const std::int64_t n_aq = t2.n[(s2 + 1) % 3];
            const std::int64_t n_qb = t2.n[(s2 + 2) % 3];
            const bool c_aq = t2.c[(s2 + 1) % 3];
            const bool c_qb = t2.c[(s2 + 2) % 3];

            t1.v[0] = p; t1.v[1] = a; t1.v[2] = q;
            t1.n[0] = n_aq; t1.n[1] = t2_id; t1.n[2] = n_pa;
            t1.c[0] = c_aq; t1.c[1] = false; t1.c[2] = c_pa;

            t2.v[0] = p; t2.v[1] = q; t2.v[2] = b;
            t2.n[0] = n_qb; t2.n[1] = n_bp; t2.n[2] = t1_id;
            t2.c[0] = c_qb; t2.c[1] = c_bp; t2.c[2] = false;

            replace_tri_neighbor(tris, n_aq, t2_id, t1_id);
            replace_tri_neighbor(tris, n_bp, t1_id, t2_id);

            vertex_tri[static_cast<std::size_t>(a)] = t1_id;
            vertex_tri[static_cast<std::size_t>(b)] = t2_id;
            vertex_tri[static_cast<std::size_t>(p)] = t1_id;
            vertex_tri[static_cast<std::size_t>(q)] = t2_id;

            flip_queue.emplace_back(t1_id, 0);
            flip_queue.emplace_back(t1_id, 2);
            flip_queue.emplace_back(t2_id, 0);
            flip_queue.emplace_back(t2_id, 1);
        }
    }

    std::vector<std::int64_t> out;
    out.reserve(tris.size() * 3);
    for (const auto& t : tris) {
        if (t.alive) {
            out.push_back(t.v[0]);
            out.push_back(t.v[1]);
            out.push_back(t.v[2]);
        }
    }
    return out;
}

// ============================================================================
// 5. Polygon Offsetting Implementation
// ============================================================================

OffsetJoinType parse_offset_join_type(std::string_view join_type) {
    const std::string key = to_lower_ascii(join_type);
    if (key == "miter") return OffsetJoinType::miter;
    if (key == "bevel") return OffsetJoinType::bevel;
    if (key == "round") return OffsetJoinType::round;
    throw std::invalid_argument("join_type must be 'miter', 'bevel', or 'round'");
}

std::vector<std::vector<double>> offset_polygon(
    const double* polygon,
    std::size_t num_vertices,
    double distance,
    OffsetJoinType join_type,
    double miter_limit,
    std::size_t arc_segments) {
    if (num_vertices < 3) {
        throw std::invalid_argument("polygon must have at least 3 vertices");
    }
    if (polygon == nullptr) {
        throw std::invalid_argument("polygon pointer must not be null");
    }
    if (!std::isfinite(distance)) {
        throw std::invalid_argument("distance must be finite");
    }
    if (!std::isfinite(miter_limit) || miter_limit <= 0.0) {
        throw std::invalid_argument("miter_limit must be finite and positive");
    }
    if (arc_segments < 1) {
        throw std::invalid_argument("arc_segments must be >= 1");
    }

    std::vector<Vec2> raw(num_vertices);
    double min_x = polygon[0], max_x = polygon[0];
    double min_y = polygon[1], max_y = polygon[1];
    for (std::size_t i = 0; i < num_vertices; ++i) {
        const double x = polygon[2 * i + 0];
        const double y = polygon[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            throw std::invalid_argument("polygon coordinates must be finite");
        }
        raw[i] = {x, y};
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
    }

    const double base_diag = std::max(1.0e-12, std::hypot(max_x - min_x, max_y - min_y));
    const double base_snap = 1.0e-10 * base_diag;
    std::vector<Vec2> poly = simplify_ring_collinear(raw, base_snap);

    double area2 = signed_area2(poly);
    const double min_area2_base = 1.0e-12 * base_diag * base_diag;
    if (poly.size() < 3 || std::abs(area2) <= min_area2_base) {
        throw std::invalid_argument("polygon must be non-degenerate with non-zero area");
    }
    if (area2 < 0.0) {
        std::reverse(poly.begin(), poly.end());
        area2 = -area2;
    }

    if (std::abs(distance) <= base_snap) {
        std::vector<double> flat(poly.size() * 2);
        for (std::size_t i = 0; i < poly.size(); ++i) {
            flat[2 * i + 0] = poly[i].x;
            flat[2 * i + 1] = poly[i].y;
        }
        return {std::move(flat)};
    }

    const bool outward = (distance > 0.0);
    const double r = std::abs(distance);
    const std::size_t n = poly.size();

    // Build CCW edge normals
    std::vector<Vec2> normals(n);
    std::vector<double> edge_lens(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec2 e = poly[(i + 1) % n] - poly[i];
        const double len = std::hypot(e.x, e.y);
        edge_lens[i] = len;
        normals[i] = {e.y / len, -e.x / len};
    }

    // Build boundary offset buffer polygons (all CCW): Edge strips + Vertex joins
    std::vector<std::vector<Vec2>> buf_polys;
    buf_polys.reserve(2 * n);

    for (std::size_t i = 0; i < n; ++i) {
        const Vec2 a = poly[i];
        const Vec2 b = poly[(i + 1) % n];
        const Vec2 off = distance * normals[i];
        if (outward) {
            buf_polys.push_back({a, b, b + off, a + off});
        } else {
            buf_polys.push_back({b, a, a + off, b + off});
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t prev_i = (i + n - 1) % n;
        const Vec2 e_prev = poly[i] - poly[prev_i];
        const Vec2 e_curr = poly[(i + 1) % n] - poly[i];
        const double cr = cross(e_prev, e_curr);
        const double scale_e = edge_lens[prev_i] * edge_lens[i];
        const bool need_join = outward ? (cr > 1.0e-12 * scale_e) : (cr < -1.0e-12 * scale_e);
        if (!need_join) {
            continue;
        }

        const Vec2 v = poly[i];
        const Vec2 u_start = outward ? normals[prev_i] : (-1.0 * normals[i]);
        const Vec2 u_end = outward ? normals[i] : (-1.0 * normals[prev_i]);
        const Vec2 q_start = v + r * u_start;
        const Vec2 q_end = v + r * u_end;

        const double dot_u = std::clamp(dot(u_start, u_end), -1.0, 1.0);
        const double cross_u = cross(u_start, u_end);
        double theta = std::atan2(cross_u, dot_u);
        if (theta <= 1.0e-12) {
            continue;
        }

        if (join_type == OffsetJoinType::bevel) {
            std::vector<Vec2> tri{v, q_start, q_end};
            if (signed_area2(tri) > 1.0e-14 * r * r) {
                buf_polys.push_back(std::move(tri));
            }
        } else if (join_type == OffsetJoinType::miter) {
            const double denom = 1.0 + dot_u;
            if (denom > 1.0e-12 && std::sqrt(2.0 / denom) <= miter_limit) {
                const Vec2 m = v + (r / denom) * (u_start + u_end);
                std::vector<Vec2> quad{v, q_start, m, q_end};
                if (signed_area2(quad) > 1.0e-14 * r * r) {
                    buf_polys.push_back(std::move(quad));
                }
            } else {
                std::vector<Vec2> tri{v, q_start, q_end};
                if (signed_area2(tri) > 1.0e-14 * r * r) {
                    buf_polys.push_back(std::move(tri));
                }
            }
        } else {
            // OffsetJoinType::round
            const std::size_t n_seg = std::max<std::size_t>(
                1,
                static_cast<std::size_t>(std::ceil(static_cast<double>(arc_segments) * theta / (0.5 * kPi))));
            std::vector<Vec2> fan;
            fan.reserve(n_seg + 2);
            fan.push_back(v);
            fan.push_back(q_start);
            for (std::size_t s = 1; s < n_seg; ++s) {
                const double ang = theta * (static_cast<double>(s) / static_cast<double>(n_seg));
                const double ca = std::cos(ang);
                const double sa = std::sin(ang);
                const Vec2 u_mid{ca * u_start.x - sa * u_start.y, sa * u_start.x + ca * u_start.y};
                fan.push_back(v + r * u_mid);
            }
            fan.push_back(q_end);
            if (signed_area2(fan) > 1.0e-14 * r * r) {
                buf_polys.push_back(std::move(fan));
            }
        }
    }

    // Collect all source polygons into a single planar arrangement
    std::vector<const std::vector<Vec2>*> all_polys;
    all_polys.reserve(1 + buf_polys.size());
    all_polys.push_back(&poly);
    for (const auto& bp : buf_polys) {
        all_polys.push_back(&bp);
    }

    std::vector<AABB> buf_aabbs(buf_polys.size());
    double g_min_x = min_x, g_max_x = max_x, g_min_y = min_y, g_max_y = max_y;
    for (std::size_t k = 0; k < buf_polys.size(); ++k) {
        buf_aabbs[k] = compute_aabb(buf_polys[k]);
        g_min_x = std::min(g_min_x, buf_aabbs[k].min_x);
        g_max_x = std::max(g_max_x, buf_aabbs[k].max_x);
        g_min_y = std::min(g_min_y, buf_aabbs[k].min_y);
        g_max_y = std::max(g_max_y, buf_aabbs[k].max_y);
    }
    const double global_diag = std::max(1.0e-12, std::hypot(g_max_x - g_min_x, g_max_y - g_min_y));
    const double snap_eps = std::min(1.0e-10 * global_diag, 1.0e-4 * r);
    const double min_area2 = 1.0e-12 * global_diag * global_diag;

    // Flatten raw segments from all polygons
    struct RawSeg {
        Vec2 a;
        Vec2 b;
        AABB box;
    };
    std::vector<RawSeg> raw_segs;
    for (const auto* pp : all_polys) {
        const std::size_t m = pp->size();
        for (std::size_t i = 0; i < m; ++i) {
            const Vec2 a = (*pp)[i];
            const Vec2 b = (*pp)[(i + 1) % m];
            if (dist(a, b) <= snap_eps) {
                continue;
            }
            raw_segs.push_back({
                a, b,
                {std::min(a.x, b.x) - snap_eps, std::min(a.y, b.y) - snap_eps,
                 std::max(a.x, b.x) + snap_eps, std::max(a.y, b.y) + snap_eps}
            });
        }
    }

    const std::size_t ns = raw_segs.size();
    std::vector<std::vector<double>> splits(ns, {0.0, 1.0});

    for (std::size_t i = 0; i < ns; ++i) {
        const Vec2 a0 = raw_segs[i].a;
        const Vec2 a1 = raw_segs[i].b;
        const Vec2 da = a1 - a0;
        const double la = std::hypot(da.x, da.y);
        const double inv_la2 = 1.0 / (la * la);
        const double t_eps = snap_eps / la;

        for (std::size_t j = i + 1; j < ns; ++j) {
            if (raw_segs[j].box.max_x < raw_segs[i].box.min_x ||
                raw_segs[j].box.min_x > raw_segs[i].box.max_x ||
                raw_segs[j].box.max_y < raw_segs[i].box.min_y ||
                raw_segs[j].box.min_y > raw_segs[i].box.max_y) {
                continue;
            }

            const Vec2 b0 = raw_segs[j].a;
            const Vec2 b1 = raw_segs[j].b;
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
                if (t0 >= -t_eps && t0 <= 1.0 + t_eps) splits[i].push_back(std::clamp(t0, 0.0, 1.0));
                if (t1 >= -t_eps && t1 <= 1.0 + t_eps) splits[i].push_back(std::clamp(t1, 0.0, 1.0));

                const double u0 = dot(a0 - b0, db) * inv_lb2;
                const double u1 = dot(a1 - b0, db) * inv_lb2;
                if (u0 >= -u_eps && u0 <= 1.0 + u_eps) splits[j].push_back(std::clamp(u0, 0.0, 1.0));
                if (u1 >= -u_eps && u1 <= 1.0 + u_eps) splits[j].push_back(std::clamp(u1, 0.0, 1.0));
                continue;
            }

            bool endpoint_hit = false;
            if (d_b0 <= snap_eps) {
                const double t = dot(b0 - a0, da) * inv_la2;
                if (t >= -t_eps && t <= 1.0 + t_eps) {
                    splits[i].push_back(std::clamp(t, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_b1 <= snap_eps) {
                const double t = dot(b1 - a0, da) * inv_la2;
                if (t >= -t_eps && t <= 1.0 + t_eps) {
                    splits[i].push_back(std::clamp(t, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_a0 <= snap_eps) {
                const double u = dot(a0 - b0, db) * inv_lb2;
                if (u >= -u_eps && u <= 1.0 + u_eps) {
                    splits[j].push_back(std::clamp(u, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (d_a1 <= snap_eps) {
                const double u = dot(a1 - b0, db) * inv_lb2;
                if (u >= -u_eps && u <= 1.0 + u_eps) {
                    splits[j].push_back(std::clamp(u, 0.0, 1.0));
                    endpoint_hit = true;
                }
            }
            if (endpoint_hit) {
                continue;
            }

            const double denom = cross(da, db);
            if (std::abs(denom) > 1.0e-14 * la * lb) {
                const Vec2 diff = b0 - a0;
                const double t = cross(diff, db) / denom;
                const double u = cross(diff, da) / denom;
                if (t >= -t_eps && t <= 1.0 + t_eps && u >= -u_eps && u <= 1.0 + u_eps) {
                    splits[i].push_back(std::clamp(t, 0.0, 1.0));
                    splits[j].push_back(std::clamp(u, 0.0, 1.0));
                }
            }
        }
    }

    VertexPool pool(snap_eps);
    std::vector<std::pair<std::size_t, std::size_t>> segs;
    segs.reserve(ns * 2);

    for (std::size_t i = 0; i < ns; ++i) {
        auto& ts = splits[i];
        std::sort(ts.begin(), ts.end());
        const Vec2 a0 = raw_segs[i].a;
        const Vec2 da = raw_segs[i].b - a0;
        std::size_t prev = pool.add_or_merge(a0);
        for (std::size_t k = 1; k + 1 < ts.size(); ++k) {
            const std::size_t wid = pool.add_or_merge(a0 + ts[k] * da);
            if (wid != prev) {
                segs.emplace_back(prev, wid);
                prev = wid;
            }
        }
        const std::size_t end_id = pool.add_or_merge(raw_segs[i].b);
        if (end_id != prev) {
            segs.emplace_back(prev, end_id);
        }
    }

    // Split any segment passing through an existing pool vertex
    {
        std::vector<std::pair<std::size_t, std::size_t>> split_out;
        split_out.reserve(segs.size());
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
            const double sx_min = std::min(pu.x, pv.x) - snap_eps;
            const double sx_max = std::max(pu.x, pv.x) + snap_eps;
            const double sy_min = std::min(pu.y, pv.y) - snap_eps;
            const double sy_max = std::max(pu.y, pv.y) + snap_eps;
            hits.clear();

            for (std::size_t w = 0; w < pool.size(); ++w) {
                if (w == u || w == v) {
                    continue;
                }
                const Vec2 pw = pool[w];
                if (pw.x < sx_min || pw.x > sx_max || pw.y < sy_min || pw.y > sy_max) {
                    continue;
                }
                if (dist(pw, pu) <= snap_eps || dist(pw, pv) <= snap_eps) {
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
                split_out.emplace_back(u, v);
            } else {
                std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
                    return a.first < b.first;
                });
                std::size_t prev = u;
                for (const auto& hit : hits) {
                    if (hit.second != prev) {
                        split_out.emplace_back(prev, hit.second);
                        prev = hit.second;
                    }
                }
                if (v != prev) {
                    split_out.emplace_back(prev, v);
                }
            }
        }
        segs.swap(split_out);
    }

    // Deduplicate undirected sub-segments
    for (auto& e : segs) {
        if (e.first > e.second) {
            std::swap(e.first, e.second);
        }
    }
    std::sort(segs.begin(), segs.end());
    segs.erase(std::unique(segs.begin(), segs.end()), segs.end());

    // Precompute AABBs of deduplicated segments for fast local clearance lookup
    std::vector<AABB> seg_boxes(segs.size());
    for (std::size_t i = 0; i < segs.size(); ++i) {
        const Vec2 pu = pool[segs[i].first];
        const Vec2 pv = pool[segs[i].second];
        seg_boxes[i] = {
            std::min(pu.x, pv.x), std::min(pu.y, pv.y),
            std::max(pu.x, pv.x), std::max(pu.y, pv.y)
        };
    }

    const AABB poly_box = compute_aabb(poly);
    auto point_in_result = [&](Vec2 pt) noexcept -> bool {
        bool in_p = false;
        if (pt.x >= poly_box.min_x && pt.x <= poly_box.max_x &&
            pt.y >= poly_box.min_y && pt.y <= poly_box.max_y) {
            in_p = point_in_poly_winding(poly, pt);
        }
        if (outward) {
            if (in_p) {
                return true;
            }
            for (std::size_t k = 0; k < buf_polys.size(); ++k) {
                const AABB& bx = buf_aabbs[k];
                if (pt.x >= bx.min_x && pt.x <= bx.max_x &&
                    pt.y >= bx.min_y && pt.y <= bx.max_y) {
                    if (point_in_poly_winding(buf_polys[k], pt)) {
                        return true;
                    }
                }
            }
            return false;
        }
        if (!in_p) {
            return false;
        }
        for (std::size_t k = 0; k < buf_polys.size(); ++k) {
            const AABB& bx = buf_aabbs[k];
            if (pt.x >= bx.min_x && pt.x <= bx.max_x &&
                pt.y >= bx.min_y && pt.y <= bx.max_y) {
                if (point_in_poly_winding(buf_polys[k], pt)) {
                    return false;
                }
            }
        }
        return true;
    };

    std::vector<std::pair<std::size_t, std::size_t>> selected;
    selected.reserve(segs.size());

    for (std::size_t i = 0; i < segs.size(); ++i) {
        const std::size_t u = segs[i].first;
        const std::size_t v = segs[i].second;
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

        const Vec2 mid = 0.5 * (pu + pv);
        const Vec2 nl{-d.y / len, d.x / len};

        // Find clearance around segment midpoint so probe points never cross another edge
        double clear = 0.25 * len;
        for (std::size_t j = 0; j < segs.size(); ++j) {
            if (j == i) {
                continue;
            }
            const AABB& sb = seg_boxes[j];
            if (sb.max_x < mid.x - clear || sb.min_x > mid.x + clear ||
                sb.max_y < mid.y - clear || sb.min_y > mid.y + clear) {
                continue;
            }
            const double dj = point_to_segment_dist(mid, pool[segs[j].first], pool[segs[j].second]);
            if (dj > snap_eps && dj < clear) {
                clear = dj;
            }
        }
        const double delta = std::max(1.0e-11 * global_diag, 0.25 * clear);
        const Vec2 pt_l = mid + delta * nl;
        const Vec2 pt_r = mid - delta * nl;

        const bool in_l = point_in_result(pt_l);
        const bool in_r = point_in_result(pt_r);
        if (in_l && !in_r) {
            selected.emplace_back(u, v);
        } else if (!in_l && in_r) {
            selected.emplace_back(v, u);
        }
    }

    if (selected.empty()) {
        return {};
    }

    const std::size_t nv = pool.size();
    std::vector<std::vector<std::size_t>> out_adj(nv);
    for (std::size_t e = 0; e < selected.size(); ++e) {
        out_adj[selected[e].first].push_back(e);
    }

    std::vector<std::uint8_t> used(selected.size(), 0);
    std::vector<std::vector<Vec2>> raw_rings;

    for (std::size_t start_e = 0; start_e < selected.size(); ++start_e) {
        if (used[start_e]) {
            continue;
        }
        std::vector<std::size_t> walk;
        walk.push_back(selected[start_e].first);
        std::size_t curr = selected[start_e].second;
        used[start_e] = 1;
        walk.push_back(curr);

        const std::size_t max_steps = selected.size() + 2;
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
                const std::size_t nxt = selected[eid].second;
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
            curr = selected[best_e].second;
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
        if (std::abs(lhs.abs_area2 - rhs.abs_area2) > 1.0e-12 * std::max(lhs.abs_area2, rhs.abs_area2)) {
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
