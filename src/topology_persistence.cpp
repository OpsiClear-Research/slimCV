#include "slimcv/topology_persistence.hpp"
#include "slimcv/euler_number.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

std::size_t checked_mul(std::size_t a, std::size_t b, const char* msg) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(msg);
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* msg) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(msg);
    }
    return a + b;
}

bool keep_pair(double birth, double death, double threshold) noexcept {
    if (!(death > birth)) {
        return false;
    }
    if (std::isinf(death)) {
        return true;
    }
    if (threshold <= 0.0) {
        return true;
    }
    return (death - birth) >= threshold;
}

struct DisjointSet {
    std::vector<std::uint32_t> parent;
    std::vector<std::uint32_t> rank;
    std::vector<std::uint32_t> rep;

    explicit DisjointSet(std::size_t n)
        : parent(n), rank(n, 0), rep(n) {
        std::iota(parent.begin(), parent.end(), std::uint32_t{0});
        std::iota(rep.begin(), rep.end(), std::uint32_t{0});
    }

    std::uint32_t find(std::uint32_t x) noexcept {
        std::uint32_t root = x;
        while (parent[root] != root) {
            root = parent[root];
        }
        while (parent[x] != root) {
            const std::uint32_t nxt = parent[x];
            parent[x] = root;
            x = nxt;
        }
        return root;
    }

    // Merge root_b into root_a keeping rep_keep as representative.
    void unite_roots(std::uint32_t root_a, std::uint32_t root_b, std::uint32_t rep_keep) noexcept {
        if (rank[root_a] < rank[root_b]) {
            parent[root_a] = root_b;
            rep[root_b] = rep_keep;
        } else if (rank[root_a] > rank[root_b]) {
            parent[root_b] = root_a;
            rep[root_a] = rep_keep;
        } else {
            parent[root_b] = root_a;
            ++rank[root_a];
            rep[root_a] = rep_keep;
        }
    }
};

void sort_pairs(std::vector<PersistencePair>& pairs) {
    std::sort(pairs.begin(), pairs.end(), [](const PersistencePair& a, const PersistencePair& b) {
        if (a.birth != b.birth) {
            return a.birth < b.birth;
        }
        return a.death < b.death;
    });
}

void xor_sorted(const std::vector<std::uint32_t>& a,
                const std::vector<std::uint32_t>& b,
                std::vector<std::uint32_t>& out) {
    out.clear();
    out.reserve(a.size() + b.size());
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) {
            out.push_back(a[i++]);
        } else if (b[j] < a[i]) {
            out.push_back(b[j++]);
        } else {
            ++i;
            ++j;
        }
    }
    while (i < a.size()) {
        out.push_back(a[i++]);
    }
    while (j < b.size()) {
        out.push_back(b[j++]);
    }
}

void run_persistent_homology_2d(
    const double* image,
    std::size_t rows,
    std::size_t cols,
    int resolved_max_dim,
    double threshold,
    std::vector<std::vector<PersistencePair>>& out) {

    const std::size_t n_pixels = checked_mul(rows, cols, "2D image extent overflows");
    const std::size_t v_rows = rows + 1;
    const std::size_t v_cols = cols + 1;
    const std::size_t n_verts = checked_mul(v_rows, v_cols, "2D vertex count overflows");
    const std::size_t n_hedges = checked_mul(v_rows, cols, "2D horizontal edge count overflows");
    const std::size_t n_vedges = checked_mul(rows, v_cols, "2D vertical edge count overflows");
    const std::size_t n_edges = checked_add(n_hedges, n_vedges, "2D edge count overflows");
    if (n_edges > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1) {
        throw std::overflow_error("2D cubical complex exceeds 32-bit cell index limit");
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> v_val(n_verts, inf);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double px = image[r * cols + c];
            const std::size_t v00 = r * v_cols + c;
            const std::size_t v01 = v00 + 1;
            const std::size_t v10 = v00 + v_cols;
            const std::size_t v11 = v10 + 1;
            v_val[v00] = std::min(v_val[v00], px);
            v_val[v01] = std::min(v_val[v01], px);
            v_val[v10] = std::min(v_val[v10], px);
            v_val[v11] = std::min(v_val[v11], px);
        }
    }

    struct Edge2D {
        double val = 0.0;
        std::uint64_t lex = 0;
        std::uint32_t u = 0;
        std::uint32_t v = 0;
        std::uint32_t s1 = 0;
        std::uint32_t s2 = 0;
    };

    const std::uint64_t doubled_w = static_cast<std::uint64_t>(2 * cols + 1);
    const std::uint32_t ext_sq = static_cast<std::uint32_t>(n_pixels);

    std::vector<Edge2D> edges;
    edges.reserve(n_edges);

    for (std::size_t r = 0; r <= rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const std::uint32_t u = static_cast<std::uint32_t>(r * v_cols + c);
            const std::uint32_t v = u + 1;
            const std::uint32_t s1 = (r > 0) ? static_cast<std::uint32_t>((r - 1) * cols + c) : ext_sq;
            const std::uint32_t s2 = (r < rows) ? static_cast<std::uint32_t>(r * cols + c) : ext_sq;
            double val = inf;
            if (r > 0) val = std::min(val, image[s1]);
            if (r < rows) val = std::min(val, image[s2]);
            const std::uint64_t lex = static_cast<std::uint64_t>(2 * r) * doubled_w + static_cast<std::uint64_t>(2 * c + 1);
            edges.push_back(Edge2D{val, lex, u, v, s1, s2});
        }
    }

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c <= cols; ++c) {
            const std::uint32_t u = static_cast<std::uint32_t>(r * v_cols + c);
            const std::uint32_t v = u + static_cast<std::uint32_t>(v_cols);
            const std::uint32_t s1 = (c > 0) ? static_cast<std::uint32_t>(r * cols + (c - 1)) : ext_sq;
            const std::uint32_t s2 = (c < cols) ? static_cast<std::uint32_t>(r * cols + c) : ext_sq;
            double val = inf;
            if (c > 0) val = std::min(val, image[s1]);
            if (c < cols) val = std::min(val, image[s2]);
            const std::uint64_t lex = static_cast<std::uint64_t>(2 * r + 1) * doubled_w + static_cast<std::uint64_t>(2 * c);
            edges.push_back(Edge2D{val, lex, u, v, s1, s2});
        }
    }

    std::sort(edges.begin(), edges.end(), [](const Edge2D& a, const Edge2D& b) {
        if (a.val != b.val) {
            return a.val < b.val;
        }
        return a.lex < b.lex;
    });

    // H_0 via Kruskal Union-Find
    DisjointSet uf0(n_verts);
    for (const auto& e : edges) {
        const std::uint32_t ru = uf0.find(e.u);
        const std::uint32_t rv = uf0.find(e.v);
        if (ru == rv) {
            continue;
        }
        const std::uint32_t rep_u = uf0.rep[ru];
        const std::uint32_t rep_v = uf0.rep[rv];
        const bool u_older = (v_val[rep_u] < v_val[rep_v]) ||
                             (v_val[rep_u] == v_val[rep_v] && rep_u < rep_v);
        const std::uint32_t keep_rep = u_older ? rep_u : rep_v;
        const std::uint32_t kill_rep = u_older ? rep_v : rep_u;
        uf0.unite_roots(ru, rv, keep_rep);
        if (keep_pair(v_val[kill_rep], e.val, threshold)) {
            out[0].push_back(PersistencePair{v_val[kill_rep], e.val});
        }
    }

    std::uint32_t global_min_rep = uf0.rep[uf0.find(0)];
    out[0].push_back(PersistencePair{v_val[global_min_rep], inf});
    sort_pairs(out[0]);

    if (resolved_max_dim < 1) {
        return;
    }

    // H_1 via dual Union-Find on squares in decreasing filtration order
    DisjointSet uf1(n_pixels + 1);
    for (std::size_t idx = edges.size(); idx-- > 0;) {
        const auto& e = edges[idx];
        const std::uint32_t r1 = uf1.find(e.s1);
        const std::uint32_t r2 = uf1.find(e.s2);
        if (r1 == r2) {
            continue;
        }
        const std::uint32_t rep1 = uf1.rep[r1];
        const std::uint32_t rep2 = uf1.rep[r2];

        auto older_in_dual = [&](std::uint32_t a, std::uint32_t b) {
            if (a == ext_sq) return true;
            if (b == ext_sq) return false;
            if (image[a] != image[b]) return image[a] > image[b];
            return a > b;
        };

        const bool one_older = older_in_dual(rep1, rep2);
        const std::uint32_t keep_rep = one_older ? rep1 : rep2;
        const std::uint32_t kill_rep = one_older ? rep2 : rep1;
        uf1.unite_roots(r1, r2, keep_rep);

        const double death = image[kill_rep];
        if (keep_pair(e.val, death, threshold)) {
            out[1].push_back(PersistencePair{e.val, death});
        }
    }
    sort_pairs(out[1]);
}

void run_persistent_homology_3d(
    const double* image,
    std::size_t depth,
    std::size_t rows,
    std::size_t cols,
    int resolved_max_dim,
    double threshold,
    std::vector<std::vector<PersistencePair>>& out) {

    const std::size_t plane = checked_mul(rows, cols, "3D plane extent overflows");
    const std::size_t n_cubes = checked_mul(depth, plane, "3D voxel count overflows");

    const std::size_t vd = depth + 1;
    const std::size_t vh = rows + 1;
    const std::size_t vw = cols + 1;
    const std::size_t v_plane = checked_mul(vh, vw, "3D vertex plane overflows");
    const std::size_t n_verts = checked_mul(vd, v_plane, "3D vertex count overflows");

    const std::size_t e0_count = checked_mul(vd, checked_mul(vh, cols, "3D E0 overflows"), "3D E0 overflows");
    const std::size_t e1_count = checked_mul(vd, checked_mul(rows, vw, "3D E1 overflows"), "3D E1 overflows");
    const std::size_t e2_count = checked_mul(depth, v_plane, "3D E2 overflows");
    const std::size_t n_edges = checked_add(e0_count, checked_add(e1_count, e2_count, "3D E overflows"), "3D E overflows");

    const std::size_t f0_count = checked_mul(vd, plane, "3D F0 overflows");
    const std::size_t f1_count = checked_mul(depth, checked_mul(vh, cols, "3D F1 overflows"), "3D F1 overflows");
    const std::size_t f2_count = checked_mul(depth, checked_mul(rows, vw, "3D F2 overflows"), "3D F2 overflows");
    const std::size_t n_faces = checked_add(f0_count, checked_add(f1_count, f2_count, "3D F overflows"), "3D F overflows");

    if (n_verts > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1 ||
        n_edges > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1 ||
        n_faces > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1) {
        throw std::overflow_error("3D cubical complex exceeds 32-bit cell index limit");
    }

    auto vid = [vh, vw](std::size_t z, std::size_t y, std::size_t x) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>((z * vh + y) * vw + x);
    };
    auto cid = [plane, cols](std::size_t z, std::size_t y, std::size_t x) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(z * plane + y * cols + x);
    };
    auto ex_id = [vh, cols](std::size_t z, std::size_t y, std::size_t x) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>((z * vh + y) * cols + x);
    };
    auto ey_id = [e0_count, rows, vw](std::size_t z, std::size_t y, std::size_t x) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(e0_count + (z * rows + y) * vw + x);
    };
    auto ez_id = [e0_count, e1_count, vh, vw](std::size_t z, std::size_t y, std::size_t x) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(e0_count + e1_count + (z * vh + y) * vw + x);
    };

    const std::uint64_t dw = static_cast<std::uint64_t>(2 * cols + 1);
    const std::uint64_t dh = static_cast<std::uint64_t>(2 * rows + 1);
    auto lex_id = [dh, dw](std::size_t cz, std::size_t cy, std::size_t cx) noexcept -> std::uint64_t {
        return (static_cast<std::uint64_t>(cz) * dh + static_cast<std::uint64_t>(cy)) * dw + static_cast<std::uint64_t>(cx);
    };

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> v_val(n_verts, inf);
    for (std::size_t z = 0; z < depth; ++z) {
        for (std::size_t y = 0; y < rows; ++y) {
            for (std::size_t x = 0; x < cols; ++x) {
                const double val = image[cid(z, y, x)];
                for (std::size_t dz = 0; dz <= 1; ++dz) {
                    for (std::size_t dy = 0; dy <= 1; ++dy) {
                        for (std::size_t dx = 0; dx <= 1; ++dx) {
                            const std::uint32_t v = vid(z + dz, y + dy, x + dx);
                            v_val[v] = std::min(v_val[v], val);
                        }
                    }
                }
            }
        }
    }

    std::vector<double> e_val(n_edges, inf);
    std::vector<std::uint64_t> e_lex(n_edges, 0);
    std::vector<std::uint32_t> e_u(n_edges, 0);
    std::vector<std::uint32_t> e_v(n_edges, 0);

    // X-edges
    for (std::size_t z = 0; z < vd; ++z) {
        for (std::size_t y = 0; y < vh; ++y) {
            for (std::size_t x = 0; x < cols; ++x) {
                const std::uint32_t id = ex_id(z, y, x);
                e_u[id] = vid(z, y, x);
                e_v[id] = vid(z, y, x + 1);
                e_lex[id] = lex_id(2 * z, 2 * y, 2 * x + 1);
                double mn = inf;
                for (std::size_t dz = 0; dz <= 1; ++dz) {
                    if (z < dz || z - dz >= depth) continue;
                    for (std::size_t dy = 0; dy <= 1; ++dy) {
                        if (y < dy || y - dy >= rows) continue;
                        mn = std::min(mn, image[cid(z - dz, y - dy, x)]);
                    }
                }
                e_val[id] = mn;
            }
        }
    }
    // Y-edges
    for (std::size_t z = 0; z < vd; ++z) {
        for (std::size_t y = 0; y < rows; ++y) {
            for (std::size_t x = 0; x < vw; ++x) {
                const std::uint32_t id = ey_id(z, y, x);
                e_u[id] = vid(z, y, x);
                e_v[id] = vid(z, y + 1, x);
                e_lex[id] = lex_id(2 * z, 2 * y + 1, 2 * x);
                double mn = inf;
                for (std::size_t dz = 0; dz <= 1; ++dz) {
                    if (z < dz || z - dz >= depth) continue;
                    for (std::size_t dx = 0; dx <= 1; ++dx) {
                        if (x < dx || x - dx >= cols) continue;
                        mn = std::min(mn, image[cid(z - dz, y, x - dx)]);
                    }
                }
                e_val[id] = mn;
            }
        }
    }
    // Z-edges
    for (std::size_t z = 0; z < depth; ++z) {
        for (std::size_t y = 0; y < vh; ++y) {
            for (std::size_t x = 0; x < vw; ++x) {
                const std::uint32_t id = ez_id(z, y, x);
                e_u[id] = vid(z, y, x);
                e_v[id] = vid(z + 1, y, x);
                e_lex[id] = lex_id(2 * z + 1, 2 * y, 2 * x);
                double mn = inf;
                for (std::size_t dy = 0; dy <= 1; ++dy) {
                    if (y < dy || y - dy >= rows) continue;
                    for (std::size_t dx = 0; dx <= 1; ++dx) {
                        if (x < dx || x - dx >= cols) continue;
                        mn = std::min(mn, image[cid(z, y - dy, x - dx)]);
                    }
                }
                e_val[id] = mn;
            }
        }
    }

    std::vector<std::uint32_t> e_order(n_edges);
    std::iota(e_order.begin(), e_order.end(), std::uint32_t{0});
    std::sort(e_order.begin(), e_order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (e_val[a] != e_val[b]) {
            return e_val[a] < e_val[b];
        }
        return e_lex[a] < e_lex[b];
    });

    std::vector<std::uint32_t> e_rank(n_edges);
    for (std::size_t r = 0; r < n_edges; ++r) {
        e_rank[e_order[r]] = static_cast<std::uint32_t>(r);
    }

    // Stage 1: H_0 via Kruskal Union-Find + classify positive edges
    std::vector<std::uint8_t> edge_is_pos(n_edges, 0);
    {
        DisjointSet uf0(n_verts);
        for (const std::uint32_t eid : e_order) {
            const std::uint32_t ru = uf0.find(e_u[eid]);
            const std::uint32_t rv = uf0.find(e_v[eid]);
            if (ru == rv) {
                edge_is_pos[eid] = 1;
                continue;
            }
            const std::uint32_t rep_u = uf0.rep[ru];
            const std::uint32_t rep_v = uf0.rep[rv];
            const bool u_older = (v_val[rep_u] < v_val[rep_v]) ||
                                 (v_val[rep_u] == v_val[rep_v] && rep_u < rep_v);
            const std::uint32_t keep_rep = u_older ? rep_u : rep_v;
            const std::uint32_t kill_rep = u_older ? rep_v : rep_u;
            uf0.unite_roots(ru, rv, keep_rep);
            if (keep_pair(v_val[kill_rep], e_val[eid], threshold)) {
                out[0].push_back(PersistencePair{v_val[kill_rep], e_val[eid]});
            }
        }
        const std::uint32_t global_min_rep = uf0.rep[uf0.find(0)];
        out[0].push_back(PersistencePair{v_val[global_min_rep], inf});
        sort_pairs(out[0]);
    }

    if (resolved_max_dim < 1) {
        return;
    }

    // Build faces (2-cells)
    struct Face3D {
        double val = 0.0;
        std::uint64_t lex = 0;
        std::uint32_t c1 = 0;
        std::uint32_t c2 = 0;
        std::array<std::uint32_t, 4> bdry{};
    };

    const std::uint32_t ext_cube = static_cast<std::uint32_t>(n_cubes);
    std::vector<Face3D> faces;
    faces.reserve(n_faces);

    // Type 0: XY-faces (normal Z)
    for (std::size_t z = 0; z < vd; ++z) {
        for (std::size_t y = 0; y < rows; ++y) {
            for (std::size_t x = 0; x < cols; ++x) {
                const std::uint32_t c1 = (z > 0) ? cid(z - 1, y, x) : ext_cube;
                const std::uint32_t c2 = (z < depth) ? cid(z, y, x) : ext_cube;
                double val = inf;
                if (z > 0) val = std::min(val, image[c1]);
                if (z < depth) val = std::min(val, image[c2]);
                faces.push_back(Face3D{
                    val,
                    lex_id(2 * z, 2 * y + 1, 2 * x + 1),
                    c1,
                    c2,
                    {ex_id(z, y, x), ex_id(z, y + 1, x), ey_id(z, y, x), ey_id(z, y, x + 1)}
                });
            }
        }
    }
    // Type 1: XZ-faces (normal Y)
    for (std::size_t z = 0; z < depth; ++z) {
        for (std::size_t y = 0; y < vh; ++y) {
            for (std::size_t x = 0; x < cols; ++x) {
                const std::uint32_t c1 = (y > 0) ? cid(z, y - 1, x) : ext_cube;
                const std::uint32_t c2 = (y < rows) ? cid(z, y, x) : ext_cube;
                double val = inf;
                if (y > 0) val = std::min(val, image[c1]);
                if (y < rows) val = std::min(val, image[c2]);
                faces.push_back(Face3D{
                    val,
                    lex_id(2 * z + 1, 2 * y, 2 * x + 1),
                    c1,
                    c2,
                    {ex_id(z, y, x), ex_id(z + 1, y, x), ez_id(z, y, x), ez_id(z, y, x + 1)}
                });
            }
        }
    }
    // Type 2: YZ-faces (normal X)
    for (std::size_t z = 0; z < depth; ++z) {
        for (std::size_t y = 0; y < rows; ++y) {
            for (std::size_t x = 0; x < vw; ++x) {
                const std::uint32_t c1 = (x > 0) ? cid(z, y, x - 1) : ext_cube;
                const std::uint32_t c2 = (x < cols) ? cid(z, y, x) : ext_cube;
                double val = inf;
                if (x > 0) val = std::min(val, image[c1]);
                if (x < cols) val = std::min(val, image[c2]);
                faces.push_back(Face3D{
                    val,
                    lex_id(2 * z + 1, 2 * y + 1, 2 * x),
                    c1,
                    c2,
                    {ey_id(z, y, x), ey_id(z + 1, y, x), ez_id(z, y, x), ez_id(z, y + 1, x)}
                });
            }
        }
    }

    std::vector<std::uint32_t> f_order(n_faces);
    std::iota(f_order.begin(), f_order.end(), std::uint32_t{0});
    std::sort(f_order.begin(), f_order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (faces[a].val != faces[b].val) {
            return faces[a].val < faces[b].val;
        }
        return faces[a].lex < faces[b].lex;
    });

    // Stage 2: H_2 via dual Union-Find on 3-cubes + clearing of 2-faces for H_1
    std::vector<std::uint8_t> face_is_dual_neg(n_faces, 0);
    {
        DisjointSet uf2(n_cubes + 1);
        auto older_in_dual = [&](std::uint32_t a, std::uint32_t b) {
            if (a == ext_cube) return true;
            if (b == ext_cube) return false;
            if (image[a] != image[b]) return image[a] > image[b];
            return a > b;
        };

        for (std::size_t idx = f_order.size(); idx-- > 0;) {
            const std::uint32_t fid = f_order[idx];
            const auto& f = faces[fid];
            const std::uint32_t r1 = uf2.find(f.c1);
            const std::uint32_t r2 = uf2.find(f.c2);
            if (r1 == r2) {
                continue;
            }
            face_is_dual_neg[fid] = 1;
            const std::uint32_t rep1 = uf2.rep[r1];
            const std::uint32_t rep2 = uf2.rep[r2];
            const bool one_older = older_in_dual(rep1, rep2);
            const std::uint32_t keep_rep = one_older ? rep1 : rep2;
            const std::uint32_t kill_rep = one_older ? rep2 : rep1;
            uf2.unite_roots(r1, r2, keep_rep);

            if (resolved_max_dim >= 2) {
                const double death = image[kill_rep];
                if (keep_pair(f.val, death, threshold)) {
                    out[2].push_back(PersistencePair{f.val, death});
                }
            }
        }
        if (resolved_max_dim >= 2) {
            sort_pairs(out[2]);
        }
    }

    // Stage 3: H_1 via apparent-pairs + clearing boundary-matrix reduction on d_2
    // Precompute earliest dual-positive cofacet rank per positive edge for O(1) apparent-pair detection.
    constexpr std::uint32_t kUnsetRank = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> min_cofacet_rank(n_edges, kUnsetRank);
    for (std::uint32_t fr = 0; fr < static_cast<std::uint32_t>(n_faces); ++fr) {
        const std::uint32_t fid = f_order[fr];
        if (face_is_dual_neg[fid]) {
            continue;
        }
        for (const std::uint32_t eid : faces[fid].bdry) {
            if (edge_is_pos[eid] && min_cofacet_rank[eid] == kUnsetRank) {
                min_cofacet_rank[eid] = fr;
            }
        }
    }

    std::vector<std::int32_t> pivot_owner(n_edges, -1);
    std::vector<std::vector<std::uint32_t>> reduced_cols;
    std::vector<std::uint32_t> col;
    std::vector<std::uint32_t> tmp;

    for (std::uint32_t fr = 0; fr < static_cast<std::uint32_t>(n_faces); ++fr) {
        const std::uint32_t fid = f_order[fr];
        if (face_is_dual_neg[fid]) {
            continue;
        }
        col.clear();
        for (const std::uint32_t eid : faces[fid].bdry) {
            if (edge_is_pos[eid]) {
                col.push_back(e_rank[eid]);
            }
        }
        if (col.empty()) {
            continue;
        }
        std::sort(col.begin(), col.end());

        // Apparent pair shortcut
        const std::uint32_t top_rank = col.back();
        const std::uint32_t top_eid = e_order[top_rank];
        if (min_cofacet_rank[top_eid] == fr && pivot_owner[top_rank] < 0) {
            pivot_owner[top_rank] = static_cast<std::int32_t>(reduced_cols.size());
            reduced_cols.push_back(col);
            if (keep_pair(e_val[top_eid], faces[fid].val, threshold)) {
                out[1].push_back(PersistencePair{e_val[top_eid], faces[fid].val});
            }
            continue;
        }

        // Standard clearing-reduced Z_2 column reduction
        while (!col.empty()) {
            const std::uint32_t low = col.back();
            const std::int32_t owner = pivot_owner[low];
            if (owner < 0) {
                break;
            }
            xor_sorted(col, reduced_cols[static_cast<std::size_t>(owner)], tmp);
            col.swap(tmp);
        }

        if (!col.empty()) {
            const std::uint32_t low_rank = col.back();
            const std::uint32_t low_eid = e_order[low_rank];
            pivot_owner[low_rank] = static_cast<std::int32_t>(reduced_cols.size());
            reduced_cols.push_back(col);
            if (keep_pair(e_val[low_eid], faces[fid].val, threshold)) {
                out[1].push_back(PersistencePair{e_val[low_eid], faces[fid].val});
            }
        }
    }
    sort_pairs(out[1]);
}

} // namespace

std::vector<std::vector<PersistencePair>> persistent_homology_cubical(
    const double* image,
    std::span<const std::size_t> shape,
    int max_dim,
    double persistence_threshold) {

    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument("persistent_homology requires a 2D or 3D image");
    }
    if (max_dim < -1 || max_dim > 16) {
        throw std::invalid_argument("max_dim must be None (-1) or an integer in [0, 16]");
    }
    if (!std::isfinite(persistence_threshold) || persistence_threshold < 0.0) {
        throw std::invalid_argument("persistence_threshold must be finite and non-negative");
    }

    const int resolved_max_dim = (max_dim < 0) ? static_cast<int>(shape.size()) - 1 : max_dim;
    std::vector<std::vector<PersistencePair>> result(static_cast<std::size_t>(resolved_max_dim) + 1);

    std::size_t total = 1;
    for (const std::size_t ext : shape) {
        if (ext == 0) {
            return result;
        }
        total = checked_mul(total, ext, "image element count overflows");
    }
    if (!image) {
        throw std::invalid_argument("persistent_homology requires a non-null image buffer");
    }
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("persistent_homology image must contain only finite values");
        }
    }

    if (shape.size() == 2) {
        run_persistent_homology_2d(image, shape[0], shape[1], resolved_max_dim, persistence_threshold, result);
    } else {
        run_persistent_homology_3d(image, shape[0], shape[1], shape[2], resolved_max_dim, persistence_threshold, result);
    }
    return result;
}

std::vector<std::int64_t> betti_numbers_binary(
    const std::uint8_t* binary_image,
    std::span<const std::size_t> shape) {

    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument("betti_numbers requires a 2D or 3D binary image");
    }
    const bool volume = (shape.size() == 3);
    for (const std::size_t ext : shape) {
        if (ext == 0) {
            return volume ? std::vector<std::int64_t>{0, 0, 0} : std::vector<std::int64_t>{0, 0};
        }
    }
    if (!binary_image) {
        throw std::invalid_argument("betti_numbers requires a non-null image buffer");
    }

    const std::size_t depth = volume ? shape[0] : 1;
    const std::size_t rows = volume ? shape[1] : shape[0];
    const std::size_t cols = volume ? shape[2] : shape[1];

    const std::size_t p_cols = checked_add(cols, 2, "padded cols overflow");
    const std::size_t p_rows = checked_add(rows, 2, "padded rows overflow");
    const std::size_t p_plane = checked_mul(p_rows, p_cols, "padded plane overflows");
    const std::size_t p_depth = volume ? checked_add(depth, 2, "padded depth overflow") : 1;
    const std::size_t p_total = checked_mul(p_depth, p_plane, "padded volume overflows");

    std::vector<std::uint8_t> padded(p_total, 0);
    for (std::size_t z = 0; z < depth; ++z) {
        const std::size_t dst_z = volume ? (z + 1) : 0;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* src_row = binary_image + (z * rows + r) * cols;
            std::uint8_t* dst_row = padded.data() + dst_z * p_plane + (r + 1) * p_cols + 1;
            for (std::size_t c = 0; c < cols; ++c) {
                dst_row[c] = src_row[c] ? std::uint8_t{1} : std::uint8_t{0};
            }
        }
    }

    const std::int64_t chi = slimcv::euler_number(
        EulerInput{padded.data(), p_depth, p_rows, p_cols},
        volume,
        0,
        slimcv::get_num_threads());

    std::vector<std::size_t> queue;
    std::int64_t b0 = 0;

    if (!volume) {
        const std::ptrdiff_t pitch = static_cast<std::ptrdiff_t>(p_cols);
        const std::array<std::ptrdiff_t, 8> offsets{
            -pitch - 1, -pitch, -pitch + 1,
            -1,                 +1,
            +pitch - 1, +pitch, +pitch + 1
        };
        for (std::size_t r = 1; r <= rows; ++r) {
            for (std::size_t c = 1; c <= cols; ++c) {
                const std::size_t start = r * p_cols + c;
                if (padded[start] != 1) {
                    continue;
                }
                ++b0;
                padded[start] = 2;
                queue.clear();
                queue.push_back(start);
                for (std::size_t head = 0; head < queue.size(); ++head) {
                    const std::size_t cur = queue[head];
                    for (const std::ptrdiff_t off : offsets) {
                        const std::size_t nxt = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cur) + off);
                        if (padded[nxt] == 1) {
                            padded[nxt] = 2;
                            queue.push_back(nxt);
                        }
                    }
                }
            }
        }
        const std::int64_t b1 = b0 - chi;
        return {b0, b1};
    }

    const std::ptrdiff_t pitch = static_cast<std::ptrdiff_t>(p_cols);
    const std::ptrdiff_t plane_s = static_cast<std::ptrdiff_t>(p_plane);
    std::array<std::ptrdiff_t, 26> offsets26{};
    std::size_t n26 = 0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dz != 0 || dy != 0 || dx != 0) {
                    offsets26[n26++] = dz * plane_s + dy * pitch + dx;
                }
            }
        }
    }

    // Count 26-connected foreground components (mark visited as 2 so 0 remains background).
    for (std::size_t z = 1; z <= depth; ++z) {
        for (std::size_t r = 1; r <= rows; ++r) {
            for (std::size_t c = 1; c <= cols; ++c) {
                const std::size_t start = z * p_plane + r * p_cols + c;
                if (padded[start] != 1) {
                    continue;
                }
                ++b0;
                padded[start] = 2;
                queue.clear();
                queue.push_back(start);
                for (std::size_t head = 0; head < queue.size(); ++head) {
                    const std::size_t cur = queue[head];
                    for (const std::ptrdiff_t off : offsets26) {
                        const std::size_t nxt = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(cur) + off);
                        if (padded[nxt] == 1) {
                            padded[nxt] = 2;
                            queue.push_back(nxt);
                        }
                    }
                }
            }
        }
    }

    // Flood-fill exterior 6-connected background starting from border voxel (0, 0, 0).
    auto flood_bg6 = [&](std::size_t start) {
        padded[start] = 3;
        queue.clear();
        queue.push_back(start);
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const std::size_t cur = queue[head];
            const std::size_t z = cur / p_plane;
            const std::size_t rem = cur % p_plane;
            const std::size_t y = rem / p_cols;
            const std::size_t x = rem % p_cols;
            if (z > 0 && padded[cur - p_plane] == 0) { padded[cur - p_plane] = 3; queue.push_back(cur - p_plane); }
            if (z + 1 < p_depth && padded[cur + p_plane] == 0) { padded[cur + p_plane] = 3; queue.push_back(cur + p_plane); }
            if (y > 0 && padded[cur - p_cols] == 0) { padded[cur - p_cols] = 3; queue.push_back(cur - p_cols); }
            if (y + 1 < p_rows && padded[cur + p_cols] == 0) { padded[cur + p_cols] = 3; queue.push_back(cur + p_cols); }
            if (x > 0 && padded[cur - 1] == 0) { padded[cur - 1] = 3; queue.push_back(cur - 1); }
            if (x + 1 < p_cols && padded[cur + 1] == 0) { padded[cur + 1] = 3; queue.push_back(cur + 1); }
        }
    };

    flood_bg6(0);

    std::int64_t b2 = 0;
    for (std::size_t z = 1; z <= depth; ++z) {
        for (std::size_t r = 1; r <= rows; ++r) {
            for (std::size_t c = 1; c <= cols; ++c) {
                const std::size_t idx = z * p_plane + r * p_cols + c;
                if (padded[idx] == 0) {
                    ++b2;
                    flood_bg6(idx);
                }
            }
        }
    }

    const std::int64_t b1 = b0 + b2 - chi;
    return {b0, b1, b2};
}

} // namespace slimcv
