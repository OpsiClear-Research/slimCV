#include "slimcv/vision3d_mesh_ops.hpp"

#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slimcv::vision3d {
namespace {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 operator*(double s, const Vec3& a) noexcept {
    return {s * a.x, s * a.y, s * a.z};
}

inline double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline double norm2(const Vec3& a) noexcept {
    return dot(a, a);
}

inline double norm(const Vec3& a) noexcept {
    return std::sqrt(norm2(a));
}

inline Vec3 normalize_safe(const Vec3& a) noexcept {
    const double l2 = norm2(a);
    if (l2 > 0.0) {
        const double inv = 1.0 / std::sqrt(l2);
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return {0.0, 0.0, 0.0};
}

inline std::uint64_t pack_edge(std::size_t a, std::size_t b) noexcept {
    if (a > b) std::swap(a, b);
    return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
}

inline std::uint64_t pack_dir_edge(std::size_t a, std::size_t b) noexcept {
    return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
}

void validate_mesh_inputs(
    const double* verts, std::size_t n_verts,
    const std::int64_t* faces, std::size_t n_faces) {
    if (n_verts > 0 && !verts) {
        throw std::invalid_argument("verts pointer must not be null");
    }
    if (n_faces > 0 && !faces) {
        throw std::invalid_argument("faces pointer must not be null");
    }
    for (std::size_t i = 0; i < n_verts * 3; ++i) {
        if (!std::isfinite(verts[i])) {
            throw std::invalid_argument("verts must contain finite coordinates");
        }
    }
    const auto nv = static_cast<std::int64_t>(n_verts);
    for (std::size_t i = 0; i < n_faces * 3; ++i) {
        if (faces[i] < 0 || faces[i] >= nv) {
            throw std::out_of_range("face vertex index out of range");
        }
    }
}

void compute_connected_components(
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    std::vector<std::size_t>& comp_id,
    std::size_t& n_comps) {
    std::vector<std::vector<std::size_t>> adj(n_verts);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto a = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto b = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto c = static_cast<std::size_t>(faces[f * 3 + 2]);
        if (a != b) { adj[a].push_back(b); adj[b].push_back(a); }
        if (b != c) { adj[b].push_back(c); adj[c].push_back(b); }
        if (c != a) { adj[c].push_back(a); adj[a].push_back(c); }
    }

    constexpr std::size_t kUnvisited = std::numeric_limits<std::size_t>::max();
    comp_id.assign(n_verts, kUnvisited);
    n_comps = 0;
    std::queue<std::size_t> q;
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (comp_id[v] != kUnvisited) continue;
        comp_id[v] = n_comps;
        q.push(v);
        while (!q.empty()) {
            const std::size_t u = q.front();
            q.pop();
            for (std::size_t w : adj[u]) {
                if (comp_id[w] == kUnvisited) {
                    comp_id[w] = n_comps;
                    q.push(w);
                }
            }
        }
        ++n_comps;
    }
}

// ---------- Heat Method Helpers ----------

struct TripletList {
    std::vector<std::int64_t> rows;
    std::vector<std::int64_t> cols;
    std::vector<double> vals;

    void add(std::size_t r, std::size_t c, double v) {
        rows.push_back(static_cast<std::int64_t>(r));
        cols.push_back(static_cast<std::int64_t>(c));
        vals.push_back(v);
    }
};

slimcv::sparse::CsrMatrix build_pinned_laplacian_csr(
    std::size_t n_verts,
    const TripletList& L_trips,
    const std::vector<std::uint8_t>& is_pinned,
    const std::vector<std::uint8_t>& is_isolated) {
    TripletList out;
    out.rows.reserve(L_trips.rows.size() + n_verts);
    out.cols.reserve(L_trips.cols.size() + n_verts);
    out.vals.reserve(L_trips.vals.size() + n_verts);

    for (std::size_t idx = 0; idx < L_trips.rows.size(); ++idx) {
        const auto r = static_cast<std::size_t>(L_trips.rows[idx]);
        const auto c = static_cast<std::size_t>(L_trips.cols[idx]);
        if (is_pinned[r] || is_pinned[c]) {
            continue;
        }
        out.add(r, c, L_trips.vals[idx]);
    }
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (is_pinned[v] || is_isolated[v]) {
            out.add(v, v, 1.0);
        }
    }
    return slimcv::sparse::build_csr_from_coo(
        n_verts, n_verts, out.rows, out.cols, out.vals);
}

std::vector<double> solve_spd_with_fallback(
    const slimcv::sparse::CsrMatrix& A,
    const std::vector<double>& rhs) {
    try {
        slimcv::sparse::SparseCholesky chol(A, true);
        return chol.solve(rhs);
    } catch (const std::exception&) {
        // Fallback: shift diagonal slightly and solve via Cholesky or Jacobi PCG.
        slimcv::sparse::CsrMatrix reg = A;
        double diag_sum = 0.0;
        for (std::size_t i = 0; i < reg.rows; ++i) {
            for (std::int64_t p = reg.indptr[i]; p < reg.indptr[i + 1]; ++p) {
                if (reg.indices[static_cast<std::size_t>(p)] == static_cast<std::int64_t>(i)) {
                    diag_sum += std::abs(reg.data[static_cast<std::size_t>(p)]);
                }
            }
        }
        const double eps = std::max(1e-12, 1e-10 * (diag_sum / std::max<std::size_t>(1, reg.rows)));
        for (std::size_t i = 0; i < reg.rows; ++i) {
            for (std::int64_t p = reg.indptr[i]; p < reg.indptr[i + 1]; ++p) {
                if (reg.indices[static_cast<std::size_t>(p)] == static_cast<std::int64_t>(i)) {
                    reg.data[static_cast<std::size_t>(p)] += eps;
                }
            }
        }
        try {
            slimcv::sparse::SparseCholesky chol(reg, true);
            return chol.solve(rhs);
        } catch (const std::exception&) {
            const auto res = slimcv::sparse::pcg_solve(
                reg, rhs, std::max<std::size_t>(1000, reg.rows * 4), 1e-10,
                slimcv::sparse::Preconditioner::jacobi);
            return res.x;
        }
    }
}

// ---------- Dynamic Mesh for Remeshing ----------

struct DynamicMesh {
    std::vector<Vec3> pos;
    std::vector<std::uint8_t> v_dead;
    std::vector<std::array<std::size_t, 3>> tri;
    std::vector<std::uint8_t> f_dead;
    std::vector<std::vector<std::size_t>> v_faces;

    DynamicMesh(
        const double* verts, std::size_t nv,
        const std::int64_t* faces, std::size_t nf) {
        pos.resize(nv);
        v_dead.assign(nv, 0);
        v_faces.resize(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            pos[i] = {verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
        }
        tri.resize(nf);
        f_dead.assign(nf, 0);
        for (std::size_t f = 0; f < nf; ++f) {
            const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
            const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
            const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
            tri[f] = {i0, i1, i2};
            v_faces[i0].push_back(f);
            v_faces[i1].push_back(f);
            v_faces[i2].push_back(f);
        }
    }

    void collect_edges(std::vector<std::pair<std::size_t, std::size_t>>& edges) const {
        edges.clear();
        std::vector<std::uint64_t> packed;
        packed.reserve(tri.size() * 3);
        for (std::size_t f = 0; f < tri.size(); ++f) {
            if (f_dead[f]) continue;
            const auto& t = tri[f];
            for (int k = 0; k < 3; ++k) {
                const std::size_t a = t[static_cast<std::size_t>(k)];
                const std::size_t b = t[static_cast<std::size_t>((k + 1) % 3)];
                if (a != b) packed.push_back(pack_edge(a, b));
            }
        }
        std::sort(packed.begin(), packed.end());
        packed.erase(std::unique(packed.begin(), packed.end()), packed.end());
        edges.reserve(packed.size());
        for (std::uint64_t key : packed) {
            edges.emplace_back(
                static_cast<std::size_t>(key >> 32),
                static_cast<std::size_t>(key & 0xffffffffULL));
        }
    }

    void get_edge_faces(std::size_t u, std::size_t v, std::vector<std::size_t>& out) const {
        out.clear();
        for (std::size_t f : v_faces[u]) {
            if (f_dead[f]) continue;
            const auto& t = tri[f];
            if ((t[0] == u || t[1] == u || t[2] == u) &&
                (t[0] == v || t[1] == v || t[2] == v)) {
                out.push_back(f);
            }
        }
    }

    void collect_neighbors(std::size_t v, std::vector<std::size_t>& nbrs) const {
        nbrs.clear();
        for (std::size_t f : v_faces[v]) {
            if (f_dead[f]) continue;
            for (std::size_t c : tri[f]) {
                if (c != v && !v_dead[c]) nbrs.push_back(c);
            }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }

    bool is_boundary_vertex(std::size_t v, std::vector<std::size_t>& bnd_nbrs) const {
        bnd_nbrs.clear();
        std::vector<std::size_t> nbrs;
        collect_neighbors(v, nbrs);
        std::vector<std::size_t> ef;
        for (std::size_t w : nbrs) {
            get_edge_faces(v, w, ef);
            if (ef.size() == 1) {
                bnd_nbrs.push_back(w);
            }
        }
        return !bnd_nbrs.empty();
    }

    bool is_boundary_corner(std::size_t v) const {
        std::vector<std::size_t> bnd_nbrs;
        if (!is_boundary_vertex(v, bnd_nbrs)) return false;
        if (bnd_nbrs.size() != 2) return true;
        const Vec3 d1 = normalize_safe(pos[bnd_nbrs[0]] - pos[v]);
        const Vec3 d2 = normalize_safe(pos[bnd_nbrs[1]] - pos[v]);
        return dot(d1, d2) > -0.85;
    }

    void clean_v_faces(std::size_t v) {
        auto& vf = v_faces[v];
        vf.erase(std::remove_if(vf.begin(), vf.end(),
                                [&](std::size_t f) { return f_dead[f] != 0; }),
                 vf.end());
        std::sort(vf.begin(), vf.end());
        vf.erase(std::unique(vf.begin(), vf.end()), vf.end());
    }

    bool split_edge(std::size_t u, std::size_t v) {
        if (v_dead[u] || v_dead[v]) return false;
        std::vector<std::size_t> ef;
        get_edge_faces(u, v, ef);
        if (ef.empty() || ef.size() > 2) return false;

        const std::size_t m = pos.size();
        pos.push_back(0.5 * (pos[u] + pos[v]));
        v_dead.push_back(0);
        v_faces.emplace_back();

        for (std::size_t f : ef) {
            const auto t = tri[f];
            int k_edge = -1;
            bool uv_dir = true;
            for (int k = 0; k < 3; ++k) {
                const std::size_t a = t[static_cast<std::size_t>(k)];
                const std::size_t b = t[static_cast<std::size_t>((k + 1) % 3)];
                if (a == u && b == v) { k_edge = k; uv_dir = true; break; }
                if (a == v && b == u) { k_edge = k; uv_dir = false; break; }
            }
            if (k_edge < 0) continue;
            const std::size_t first = uv_dir ? u : v;
            const std::size_t second = uv_dir ? v : u;
            const std::size_t w = t[static_cast<std::size_t>((k_edge + 2) % 3)];

            tri[f] = {first, m, w};
            const std::size_t f_new = tri.size();
            tri.push_back({m, second, w});
            f_dead.push_back(0);

            v_faces[m].push_back(f);
            v_faces[m].push_back(f_new);
            v_faces[w].push_back(f_new);
            auto& vf_sec = v_faces[second];
            vf_sec.erase(std::remove(vf_sec.begin(), vf_sec.end(), f), vf_sec.end());
            vf_sec.push_back(f_new);
        }
        return true;
    }

    bool collapse_edge(std::size_t u, std::size_t v, double max_len_after) {
        if (v_dead[u] || v_dead[v] || u == v) return false;
        std::vector<std::size_t> ef;
        get_edge_faces(u, v, ef);
        if (ef.empty() || ef.size() > 2) return false;

        std::vector<std::size_t> bnd_u, bnd_v;
        const bool is_bnd_u = is_boundary_vertex(u, bnd_u);
        const bool is_bnd_v = is_boundary_vertex(v, bnd_v);
        if (is_bnd_u && is_bnd_v && ef.size() != 1) {
            return false;  // Do not pinch two distinct boundary arcs together.
        }
        if (is_bnd_u && is_boundary_corner(u)) {
            if (is_bnd_v && is_boundary_corner(v)) return false;
        }

        // Choose kept vertex & target position.
        std::size_t keep = u;
        std::size_t drop = v;
        Vec3 new_pos = 0.5 * (pos[u] + pos[v]);
        if (is_bnd_u && !is_bnd_v) {
            keep = u;
            drop = v;
            new_pos = pos[u];
        } else if (is_bnd_v && !is_bnd_u) {
            keep = v;
            drop = u;
            new_pos = pos[v];
        } else if (is_bnd_u && is_bnd_v) {
            if (is_boundary_corner(u)) {
                keep = u; drop = v; new_pos = pos[u];
            } else if (is_boundary_corner(v)) {
                keep = v; drop = u; new_pos = pos[v];
            }
        }

        // Link condition: common neighbors must equal opposite vertices of shared faces.
        std::vector<std::size_t> nu, nv;
        collect_neighbors(keep, nu);
        collect_neighbors(drop, nv);

        std::vector<std::size_t> third_verts;
        for (std::size_t f : ef) {
            for (std::size_t c : tri[f]) {
                if (c != keep && c != drop) third_verts.push_back(c);
            }
        }
        std::sort(third_verts.begin(), third_verts.end());

        std::size_t iu = 0, iv = 0;
        while (iu < nu.size() && iv < nv.size()) {
            if (nu[iu] < nv[iv]) ++iu;
            else if (nv[iv] < nu[iu]) ++iv;
            else {
                if (!std::binary_search(third_verts.begin(), third_verts.end(), nu[iu])) {
                    return false;
                }
                ++iu;
                ++iv;
            }
        }

        // Prevent creating edges longer than max_len_after.
        const double max_l2 = max_len_after * max_len_after;
        for (std::size_t w : nu) {
            if (w != drop && norm2(new_pos - pos[w]) > max_l2) return false;
        }
        for (std::size_t w : nv) {
            if (w != keep && norm2(new_pos - pos[w]) > max_l2) return false;
        }

        // Check normal preservation on surviving incident faces.
        auto check_faces = [&](std::size_t vert) -> bool {
            for (std::size_t f : v_faces[vert]) {
                if (f_dead[f]) continue;
                const auto& t = tri[f];
                if ((t[0] == keep || t[1] == keep || t[2] == keep) &&
                    (t[0] == drop || t[1] == drop || t[2] == drop)) {
                    continue;
                }
                const Vec3& p0 = pos[t[0]];
                const Vec3& p1 = pos[t[1]];
                const Vec3& p2 = pos[t[2]];
                const Vec3 old_n = cross(p1 - p0, p2 - p0);
                const double old_l2 = norm2(old_n);
                if (!(old_l2 > 0.0)) continue;

                const Vec3 q0 = (t[0] == keep || t[0] == drop) ? new_pos : p0;
                const Vec3 q1 = (t[1] == keep || t[1] == drop) ? new_pos : p1;
                const Vec3 q2 = (t[2] == keep || t[2] == drop) ? new_pos : p2;
                const Vec3 new_n = cross(q1 - q0, q2 - q0);
                const double new_l2 = norm2(new_n);
                if (!(new_l2 > 1e-20 * old_l2) || dot(old_n, new_n) <= 0.0) {
                    return false;
                }
            }
            return true;
        };
        if (!check_faces(keep) || !check_faces(drop)) {
            return false;
        }

        // Execute collapse: drop -> keep.
        pos[keep] = new_pos;
        v_dead[drop] = 1;
        for (std::size_t f : ef) {
            f_dead[f] = 1;
        }
        for (std::size_t f : v_faces[drop]) {
            if (f_dead[f]) continue;
            auto& t = tri[f];
            for (int k = 0; k < 3; ++k) {
                if (t[static_cast<std::size_t>(k)] == drop) {
                    t[static_cast<std::size_t>(k)] = keep;
                }
            }
            if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
                f_dead[f] = 1;
            } else {
                v_faces[keep].push_back(f);
            }
        }
        v_faces[drop].clear();
        clean_v_faces(keep);
        for (std::size_t w : third_verts) {
            clean_v_faces(w);
        }
        return true;
    }

    bool flip_edge_for_valence(std::size_t u, std::size_t v) {
        if (v_dead[u] || v_dead[v]) return false;
        std::vector<std::size_t> ef;
        get_edge_faces(u, v, ef);
        if (ef.size() != 2) return false;

        // Orient f0 so (u -> v -> c) and f1 so (v -> u -> d).
        std::size_t f0 = ef[0];
        std::size_t f1 = ef[1];
        std::size_t c = 0, d = 0;
        bool f0_is_uv = false;
        {
            const auto& t0 = tri[f0];
            for (int k = 0; k < 3; ++k) {
                if (t0[static_cast<std::size_t>(k)] == u &&
                    t0[static_cast<std::size_t>((k + 1) % 3)] == v) {
                    f0_is_uv = true;
                    c = t0[static_cast<std::size_t>((k + 2) % 3)];
                    break;
                }
                if (t0[static_cast<std::size_t>(k)] == v &&
                    t0[static_cast<std::size_t>((k + 1) % 3)] == u) {
                    f0_is_uv = false;
                    d = t0[static_cast<std::size_t>((k + 2) % 3)];
                    break;
                }
            }
        }
        if (!f0_is_uv) {
            std::swap(f0, f1);
            const auto& t0 = tri[f0];
            bool found_uv = false;
            for (int k = 0; k < 3; ++k) {
                if (t0[static_cast<std::size_t>(k)] == u &&
                    t0[static_cast<std::size_t>((k + 1) % 3)] == v) {
                    c = t0[static_cast<std::size_t>((k + 2) % 3)];
                    found_uv = true;
                    break;
                }
            }
            if (!found_uv) return false;
        } else {
            const auto& t1 = tri[f1];
            bool found_vu = false;
            for (int k = 0; k < 3; ++k) {
                if (t1[static_cast<std::size_t>(k)] == v &&
                    t1[static_cast<std::size_t>((k + 1) % 3)] == u) {
                    d = t1[static_cast<std::size_t>((k + 2) % 3)];
                    found_vu = true;
                    break;
                }
            }
            if (!found_vu) return false;
        }
        if (c == d) return false;

        // Check (c, d) does not already exist.
        std::vector<std::size_t> cd_faces;
        get_edge_faces(c, d, cd_faces);
        if (!cd_faces.empty()) return false;

        // Valence error check.
        std::vector<std::size_t> nbrs, bnd_tmp;
        auto valence_and_target = [&](std::size_t x, int& val, int& tgt) {
            collect_neighbors(x, nbrs);
            val = static_cast<int>(nbrs.size());
            tgt = is_boundary_vertex(x, bnd_tmp) ? 4 : 6;
        };
        int vu = 0, tu = 6, vv = 0, tv = 6, vc = 0, tc = 6, vd = 0, td = 6;
        valence_and_target(u, vu, tu);
        valence_and_target(v, vv, tv);
        valence_and_target(c, vc, tc);
        valence_and_target(d, vd, td);
        if (vu <= 3 || vv <= 3) return false;

        const int err_before =
            (vu - tu) * (vu - tu) + (vv - tv) * (vv - tv) +
            (vc - tc) * (vc - tc) + (vd - td) * (vd - td);
        const int err_after =
            (vu - 1 - tu) * (vu - 1 - tu) + (vv - 1 - tv) * (vv - 1 - tv) +
            (vc + 1 - tc) * (vc + 1 - tc) + (vd + 1 - td) * (vd + 1 - td);
        if (err_after >= err_before) return false;

        // Normal & dihedral preservation check.
        const Vec3 old_n0 = cross(pos[v] - pos[u], pos[c] - pos[u]);
        const Vec3 old_n1 = cross(pos[u] - pos[v], pos[d] - pos[v]);
        const Vec3 new_n0 = cross(pos[d] - pos[u], pos[c] - pos[u]);
        const Vec3 new_n1 = cross(pos[c] - pos[v], pos[d] - pos[v]);
        const double ol2 = norm2(old_n0) + norm2(old_n1);
        if (!(norm2(new_n0) > 1e-20 * ol2) || !(norm2(new_n1) > 1e-20 * ol2)) {
            return false;
        }
        const Vec3 old_avg = normalize_safe(old_n0 + old_n1);
        const Vec3 un0 = normalize_safe(new_n0);
        const Vec3 un1 = normalize_safe(new_n1);
        if (dot(old_avg, un0) <= 0.1 || dot(old_avg, un1) <= 0.1 || dot(un0, un1) <= -0.2) {
            return false;
        }

        // Apply flip: f0 = (u, d, c), f1 = (v, c, d).
        tri[f0] = {u, d, c};
        tri[f1] = {v, c, d};
        v_faces[d].push_back(f0);
        v_faces[c].push_back(f1);
        auto& vfu = v_faces[u];
        vfu.erase(std::remove(vfu.begin(), vfu.end(), f1), vfu.end());
        auto& vfv = v_faces[v];
        vfv.erase(std::remove(vfv.begin(), vfv.end(), f0), vfv.end());
        return true;
    }

    MeshData to_mesh_data() const {
        MeshData out;
        std::vector<std::int64_t> remap(pos.size(), -1);
        for (std::size_t f = 0; f < tri.size(); ++f) {
            if (f_dead[f]) continue;
            for (int k = 0; k < 3; ++k) {
                const std::size_t vi = tri[f][static_cast<std::size_t>(k)];
                if (remap[vi] < 0) {
                    remap[vi] = static_cast<std::int64_t>(out.vertices.size() / 3);
                    out.vertices.push_back(pos[vi].x);
                    out.vertices.push_back(pos[vi].y);
                    out.vertices.push_back(pos[vi].z);
                }
                out.faces.push_back(remap[vi]);
            }
        }
        return out;
    }
};

// ---------- Liepa Hole Filling Helpers ----------

inline double dihedral_angle_safe(const Vec3& n1, const Vec3& n2) noexcept {
    if (!(norm2(n1) > 0.0) || !(norm2(n2) > 0.0)) {
        return 3.14159265358979323846;
    }
    return std::acos(std::clamp(dot(n1, n2), -1.0, 1.0));
}

}  // namespace

// ---------- 1. Heat Method Geodesic Distance ----------

std::vector<double> mesh_geodesic_distance(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const std::int64_t* source_vertices,
    std::size_t n_sources,
    double time_scale) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    if (n_sources == 0 || !source_vertices) {
        throw std::invalid_argument("source_vertices must be non-empty");
    }
    if (!std::isfinite(time_scale) || !(time_scale > 0.0)) {
        throw std::invalid_argument("time_scale must be positive and finite");
    }
    for (std::size_t i = 0; i < n_sources; ++i) {
        if (source_vertices[i] < 0 || source_vertices[i] >= static_cast<std::int64_t>(n_verts)) {
            throw std::out_of_range("source vertex index out of range");
        }
    }

    if (n_verts == 0) {
        return {};
    }

    std::vector<std::uint8_t> is_source(n_verts, 0);
    for (std::size_t i = 0; i < n_sources; ++i) {
        is_source[static_cast<std::size_t>(source_vertices[i])] = 1;
    }

    if (n_faces == 0) {
        std::vector<double> dist(n_verts, std::numeric_limits<double>::infinity());
        for (std::size_t v = 0; v < n_verts; ++v) {
            if (is_source[v]) dist[v] = 0.0;
        }
        return dist;
    }

    std::vector<Vec3> pos(n_verts);
    for (std::size_t i = 0; i < n_verts; ++i) {
        pos[i] = {verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
    }

    // Connected components & mean edge length h.
    std::vector<std::size_t> comp_id;
    std::size_t n_comps = 0;
    compute_connected_components(n_verts, faces, n_faces, comp_id, n_comps);

    std::vector<std::uint8_t> comp_has_source(n_comps, 0);
    std::vector<std::int64_t> comp_pin(n_comps, -1);
    for (std::size_t v = 0; v < n_verts; ++v) {
        const std::size_t c = comp_id[v];
        if (comp_pin[c] < 0) comp_pin[c] = static_cast<std::int64_t>(v);
        if (is_source[v]) {
            comp_has_source[c] = 1;
            comp_pin[c] = static_cast<std::int64_t>(v);
        }
    }

    std::vector<std::uint64_t> unique_edges;
    unique_edges.reserve(n_faces * 3);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        if (i0 != i1) unique_edges.push_back(pack_edge(i0, i1));
        if (i1 != i2) unique_edges.push_back(pack_edge(i1, i2));
        if (i2 != i0) unique_edges.push_back(pack_edge(i2, i0));
    }
    std::sort(unique_edges.begin(), unique_edges.end());
    unique_edges.erase(std::unique(unique_edges.begin(), unique_edges.end()), unique_edges.end());

    double edge_len_sum = 0.0;
    for (std::uint64_t key : unique_edges) {
        const auto a = static_cast<std::size_t>(key >> 32);
        const auto b = static_cast<std::size_t>(key & 0xffffffffULL);
        edge_len_sum += norm(pos[b] - pos[a]);
    }
    const double h = unique_edges.empty() ? 0.0 : (edge_len_sum / static_cast<double>(unique_edges.size()));
    if (!(h > 0.0)) {
        std::vector<double> dist(n_verts, std::numeric_limits<double>::infinity());
        for (std::size_t v = 0; v < n_verts; ++v) {
            if (is_source[v]) dist[v] = 0.0;
        }
        return dist;
    }
    const double t = time_scale * h * h;

    // Build cotangent Laplacian L and mixed Voronoi vertex mass M.
    std::vector<double> mass(n_verts, 0.0);
    TripletList L_trips;
    L_trips.rows.reserve(n_faces * 12);
    L_trips.cols.reserve(n_faces * 12);
    L_trips.vals.reserve(n_faces * 12);

    struct FaceGeom {
        std::size_t i = 0, j = 0, k = 0;
        Vec3 e_jk{}, e_ki{}, e_ij{};
        Vec3 unit_n{};
        double area2 = 0.0;
        bool valid = false;
    };
    std::vector<FaceGeom> fgeom(n_faces);

    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto j = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto k = static_cast<std::size_t>(faces[f * 3 + 2]);
        const Vec3 e_ij = pos[j] - pos[i];
        const Vec3 e_ik = pos[k] - pos[i];
        const Vec3 e_jk = pos[k] - pos[j];
        const Vec3 e_ki = pos[i] - pos[k];
        const Vec3 raw_n = cross(e_ij, e_ik);
        const double area2 = norm(raw_n);
        if (!(area2 > 1e-24)) {
            continue;
        }
        const double area = 0.5 * area2;
        const Vec3 unit_n = (1.0 / area2) * raw_n;
        fgeom[f] = {i, j, k, e_jk, e_ki, e_ij, unit_n, area2, true};

        const double d_i = dot(e_ij, e_ik);
        const double d_j = dot(-1.0 * e_ij, e_jk);
        const double d_k = dot(e_ik, e_jk);
        const double cot_i = d_i / area2;
        const double cot_j = d_j / area2;
        const double cot_k = d_k / area2;

        if (d_i < 0.0 || d_j < 0.0 || d_k < 0.0) {
            mass[i] += (d_i < 0.0) ? (0.5 * area) : (0.25 * area);
            mass[j] += (d_j < 0.0) ? (0.5 * area) : (0.25 * area);
            mass[k] += (d_k < 0.0) ? (0.5 * area) : (0.25 * area);
        } else {
            mass[i] += 0.125 * (norm2(e_ij) * cot_k + norm2(e_ik) * cot_j);
            mass[j] += 0.125 * (norm2(e_ij) * cot_k + norm2(e_jk) * cot_i);
            mass[k] += 0.125 * (norm2(e_ik) * cot_j + norm2(e_jk) * cot_i);
        }

        const double w_jk = 0.5 * cot_i;
        const double w_ki = 0.5 * cot_j;
        const double w_ij = 0.5 * cot_k;

        L_trips.add(j, j, w_jk); L_trips.add(k, k, w_jk);
        L_trips.add(j, k, -w_jk); L_trips.add(k, j, -w_jk);

        L_trips.add(k, k, w_ki); L_trips.add(i, i, w_ki);
        L_trips.add(k, i, -w_ki); L_trips.add(i, k, -w_ki);

        L_trips.add(i, i, w_ij); L_trips.add(j, j, w_ij);
        L_trips.add(i, j, -w_ij); L_trips.add(j, i, -w_ij);
    }

    std::vector<std::uint8_t> is_isolated(n_verts, 0);
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (!(mass[v] > 0.0)) {
            is_isolated[v] = 1;
            mass[v] = 1.0;
        }
    }

    // Step 1: Solve (M + t * L) u = delta_sources.
    TripletList heat_trips;
    heat_trips.rows.reserve(L_trips.rows.size() + n_verts);
    heat_trips.cols.reserve(L_trips.cols.size() + n_verts);
    heat_trips.vals.reserve(L_trips.vals.size() + n_verts);
    for (std::size_t idx = 0; idx < L_trips.rows.size(); ++idx) {
        heat_trips.add(
            static_cast<std::size_t>(L_trips.rows[idx]),
            static_cast<std::size_t>(L_trips.cols[idx]),
            t * L_trips.vals[idx]);
    }
    for (std::size_t v = 0; v < n_verts; ++v) {
        heat_trips.add(v, v, mass[v] + (is_isolated[v] ? t : 0.0));
    }
    const auto A_heat = slimcv::sparse::build_csr_from_coo(
        n_verts, n_verts, heat_trips.rows, heat_trips.cols, heat_trips.vals);

    std::vector<double> u0(n_verts, 0.0);
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (is_source[v]) u0[v] = 1.0;
    }
    const std::vector<double> u = solve_spd_with_fallback(A_heat, u0);

    // Step 2: Normalized gradient field X = -grad(u)/|grad(u)| and integrated divergence.
    std::vector<double> div_x(n_verts, 0.0);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto& fg = fgeom[f];
        if (!fg.valid) continue;
        const Vec3 grad_u = (1.0 / fg.area2) * (
            u[fg.i] * cross(fg.unit_n, fg.e_jk) +
            u[fg.j] * cross(fg.unit_n, fg.e_ki) +
            u[fg.k] * cross(fg.unit_n, fg.e_ij));
        const double gn = norm(grad_u);
        if (!(gn > 1e-30)) continue;
        const Vec3 X = (-1.0 / gn) * grad_u;
        div_x[fg.i] += 0.5 * dot(X, cross(fg.unit_n, fg.e_jk));
        div_x[fg.j] += 0.5 * dot(X, cross(fg.unit_n, fg.e_ki));
        div_x[fg.k] += 0.5 * dot(X, cross(fg.unit_n, fg.e_ij));
    }

    // Step 3: Solve L phi = div(X) with one pinned vertex per component.
    std::vector<std::uint8_t> is_pinned(n_verts, 0);
    for (std::size_t c = 0; c < n_comps; ++c) {
        if (comp_pin[c] >= 0) {
            is_pinned[static_cast<std::size_t>(comp_pin[c])] = 1;
            div_x[static_cast<std::size_t>(comp_pin[c])] = 0.0;
        }
    }
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (is_isolated[v]) div_x[v] = 0.0;
    }
    const auto L_pinned = build_pinned_laplacian_csr(n_verts, L_trips, is_pinned, is_isolated);
    std::vector<double> phi = solve_spd_with_fallback(L_pinned, div_x);

    // Shift each source-containing component so min_{s in comp} phi[s] == 0.
    std::vector<double> comp_min_src(n_comps, std::numeric_limits<double>::infinity());
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (is_source[v]) {
            const std::size_t c = comp_id[v];
            comp_min_src[c] = std::min(comp_min_src[c], phi[v]);
        }
    }
    for (std::size_t v = 0; v < n_verts; ++v) {
        const std::size_t c = comp_id[v];
        if (!comp_has_source[c]) {
            phi[v] = std::numeric_limits<double>::infinity();
        } else {
            phi[v] = std::max(0.0, phi[v] - comp_min_src[c]);
        }
    }
    return phi;
}

// ---------- 2. Botsch-Kobbelt Isotropic Remeshing ----------

MeshData mesh_remesh_isotropic(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    double target_edge_length,
    int iterations,
    bool project_to_surface) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    if (!std::isfinite(target_edge_length) || !(target_edge_length > 0.0)) {
        throw std::invalid_argument("target_edge_length must be positive and finite");
    }
    if (iterations < 0) {
        throw std::invalid_argument("iterations must be non-negative");
    }

    MeshData out;
    if (n_verts == 0 || n_faces == 0 || iterations == 0) {
        if (n_verts > 0) out.vertices.assign(verts, verts + n_verts * 3);
        if (n_faces > 0) out.faces.assign(faces, faces + n_faces * 3);
        return out;
    }

    std::unique_ptr<MeshBVH> orig_bvh;
    if (project_to_surface) {
        orig_bvh = std::make_unique<MeshBVH>(verts, n_verts, faces, n_faces);
    }

    DynamicMesh mesh(verts, n_verts, faces, n_faces);
    const double high = (4.0 / 3.0) * target_edge_length;
    const double low = (4.0 / 5.0) * target_edge_length;
    const double high2 = high * high;
    const double low2 = low * low;

    std::vector<std::pair<std::size_t, std::size_t>> edges;
    std::vector<std::size_t> nbrs, bnd_nbrs;

    for (int iter = 0; iter < iterations; ++iter) {
        // 1. Split edges longer than 4/3 * target_edge_length (two snapshot passes).
        for (int spass = 0; spass < 2; ++spass) {
            mesh.collect_edges(edges);
            std::vector<std::pair<double, std::pair<std::size_t, std::size_t>>> long_edges;
            for (const auto& e : edges) {
                const double l2 = norm2(mesh.pos[e.first] - mesh.pos[e.second]);
                if (l2 > high2) {
                    long_edges.push_back({l2, e});
                }
            }
            if (long_edges.empty()) break;
            std::sort(long_edges.begin(), long_edges.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& item : long_edges) {
                mesh.split_edge(item.second.first, item.second.second);
            }
        }

        // 2. Collapse edges shorter than 4/5 * target_edge_length.
        mesh.collect_edges(edges);
        std::vector<std::pair<double, std::pair<std::size_t, std::size_t>>> short_edges;
        for (const auto& e : edges) {
            const double l2 = norm2(mesh.pos[e.first] - mesh.pos[e.second]);
            if (l2 < low2) {
                short_edges.push_back({l2, e});
            }
        }
        std::sort(short_edges.begin(), short_edges.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& item : short_edges) {
            const std::size_t u = item.second.first;
            const std::size_t v = item.second.second;
            if (!mesh.v_dead[u] && !mesh.v_dead[v] &&
                norm2(mesh.pos[u] - mesh.pos[v]) < low2) {
                mesh.collapse_edge(u, v, high);
            }
        }

        // 3. Flip interior edges to equalize vertex valences toward 6 (4 on boundary).
        for (int fpass = 0; fpass < 2; ++fpass) {
            mesh.collect_edges(edges);
            bool any_flipped = false;
            for (const auto& e : edges) {
                if (mesh.flip_edge_for_valence(e.first, e.second)) {
                    any_flipped = true;
                }
            }
            if (!any_flipped) break;
        }

        // 4. Tangential relaxation smoothing (2 passes).
        const std::size_t nv_cur = mesh.pos.size();
        std::vector<Vec3> v_normals(nv_cur);
        std::vector<Vec3> next_pos(nv_cur);
        std::vector<std::uint8_t> is_bnd(nv_cur, 0);
        std::vector<std::uint8_t> is_corner(nv_cur, 0);
        for (std::size_t v = 0; v < nv_cur; ++v) {
            if (mesh.v_dead[v]) continue;
            if (mesh.is_boundary_vertex(v, bnd_nbrs)) {
                is_bnd[v] = 1;
                if (bnd_nbrs.size() != 2 || mesh.is_boundary_corner(v)) {
                    is_corner[v] = 1;
                }
            }
        }

        for (int sm = 0; sm < 2; ++sm) {
            std::fill(v_normals.begin(), v_normals.end(), Vec3{});
            for (std::size_t f = 0; f < mesh.tri.size(); ++f) {
                if (mesh.f_dead[f]) continue;
                const auto& t = mesh.tri[f];
                const Vec3 fn = cross(mesh.pos[t[1]] - mesh.pos[t[0]], mesh.pos[t[2]] - mesh.pos[t[0]]);
                v_normals[t[0]] = v_normals[t[0]] + fn;
                v_normals[t[1]] = v_normals[t[1]] + fn;
                v_normals[t[2]] = v_normals[t[2]] + fn;
            }
            for (std::size_t v = 0; v < nv_cur; ++v) {
                v_normals[v] = normalize_safe(v_normals[v]);
                next_pos[v] = mesh.pos[v];
            }

            for (std::size_t v = 0; v < nv_cur; ++v) {
                if (mesh.v_dead[v] || is_corner[v]) continue;
                if (is_bnd[v]) {
                    mesh.is_boundary_vertex(v, bnd_nbrs);
                    if (bnd_nbrs.size() == 2) {
                        const Vec3 tang = normalize_safe(mesh.pos[bnd_nbrs[1]] - mesh.pos[bnd_nbrs[0]]);
                        const Vec3 mid = 0.5 * (mesh.pos[bnd_nbrs[0]] + mesh.pos[bnd_nbrs[1]]);
                        const Vec3 disp = mid - mesh.pos[v];
                        next_pos[v] = mesh.pos[v] + 0.5 * dot(disp, tang) * tang;
                    }
                    continue;
                }
                mesh.collect_neighbors(v, nbrs);
                if (nbrs.empty()) continue;
                Vec3 centroid{};
                for (std::size_t w : nbrs) {
                    centroid = centroid + mesh.pos[w];
                }
                centroid = (1.0 / static_cast<double>(nbrs.size())) * centroid;
                const Vec3 disp = centroid - mesh.pos[v];
                const Vec3& n = v_normals[v];
                const Vec3 tan_disp = disp - dot(disp, n) * n;
                next_pos[v] = mesh.pos[v] + 0.5 * tan_disp;
            }

            for (std::size_t v = 0; v < nv_cur; ++v) {
                if (mesh.v_dead[v] || is_corner[v]) continue;
                bool ok = true;
                for (std::size_t f : mesh.v_faces[v]) {
                    if (mesh.f_dead[f]) continue;
                    const auto& t = mesh.tri[f];
                    const Vec3 old_n = cross(mesh.pos[t[1]] - mesh.pos[t[0]], mesh.pos[t[2]] - mesh.pos[t[0]]);
                    const Vec3 q0 = (t[0] == v) ? next_pos[v] : mesh.pos[t[0]];
                    const Vec3 q1 = (t[1] == v) ? next_pos[v] : mesh.pos[t[1]];
                    const Vec3 q2 = (t[2] == v) ? next_pos[v] : mesh.pos[t[2]];
                    const Vec3 new_n = cross(q1 - q0, q2 - q0);
                    if (dot(old_n, new_n) <= 0.0) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    mesh.pos[v] = next_pos[v];
                }
            }
        }

        // 5. Project interior vertices back onto the original surface via MeshBVH.
        if (orig_bvh) {
            std::vector<std::size_t> proj_indices;
            std::vector<double> queries;
            for (std::size_t v = 0; v < nv_cur; ++v) {
                if (mesh.v_dead[v] || is_bnd[v]) continue;
                proj_indices.push_back(v);
                queries.push_back(mesh.pos[v].x);
                queries.push_back(mesh.pos[v].y);
                queries.push_back(mesh.pos[v].z);
            }
            if (!proj_indices.empty()) {
                const auto cp = orig_bvh->closest_points(queries.data(), proj_indices.size());
                for (std::size_t idx = 0; idx < proj_indices.size(); ++idx) {
                    if (cp.tri_idx[idx] >= 0) {
                        const std::size_t v = proj_indices[idx];
                        mesh.pos[v] = {
                            cp.points[idx * 3 + 0],
                            cp.points[idx * 3 + 1],
                            cp.points[idx * 3 + 2],
                        };
                    }
                }
            }
        }
    }

    return mesh.to_mesh_data();
}

// ---------- 3. Liepa Minimum-Weight Hole Filling ----------

MeshData mesh_fill_holes(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    std::size_t max_boundary_edges) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);

    MeshData out;
    if (n_verts > 0) out.vertices.assign(verts, verts + n_verts * 3);
    if (n_faces > 0) out.faces.assign(faces, faces + n_faces * 3);
    if (n_verts == 0 || n_faces == 0 || max_boundary_edges < 3) {
        return out;
    }

    std::vector<Vec3> pos(n_verts);
    for (std::size_t i = 0; i < n_verts; ++i) {
        pos[i] = {verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
    }

    struct HalfEdgeInfo {
        std::size_t u = 0;
        std::size_t v = 0;
        Vec3 adj_face_normal{};
        bool used = false;
    };

    std::unordered_map<std::uint64_t, std::size_t> dir_edge_face;
    dir_edge_face.reserve(n_faces * 3);
    std::vector<Vec3> face_normals(n_faces);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        face_normals[f] = normalize_safe(cross(pos[i1] - pos[i0], pos[i2] - pos[i0]));
        const std::size_t tri3[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = tri3[static_cast<std::size_t>(k)];
            const std::size_t b = tri3[static_cast<std::size_t>((k + 1) % 3)];
            if (a != b) {
                dir_edge_face[pack_dir_edge(a, b)] = f;
            }
        }
    }

    std::vector<HalfEdgeInfo> bnd_edges;
    std::vector<std::vector<std::size_t>> out_bnd(n_verts);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const std::size_t tri3[3] = {
            static_cast<std::size_t>(faces[f * 3 + 0]),
            static_cast<std::size_t>(faces[f * 3 + 1]),
            static_cast<std::size_t>(faces[f * 3 + 2]),
        };
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = tri3[static_cast<std::size_t>(k)];
            const std::size_t b = tri3[static_cast<std::size_t>((k + 1) % 3)];
            if (a == b) continue;
            if (dir_edge_face.find(pack_dir_edge(b, a)) == dir_edge_face.end()) {
                const std::size_t eid = bnd_edges.size();
                bnd_edges.push_back({a, b, face_normals[f], false});
                out_bnd[a].push_back(eid);
            }
        }
    }

    // Extract closed boundary loops.
    struct BoundaryLoop {
        std::vector<std::size_t> verts;
        std::vector<Vec3> adj_normals;
    };
    std::vector<BoundaryLoop> loops;

    for (std::size_t start_eid = 0; start_eid < bnd_edges.size(); ++start_eid) {
        if (bnd_edges[start_eid].used) continue;

        BoundaryLoop loop;
        std::size_t cur_eid = start_eid;
        const std::size_t start_v = bnd_edges[start_eid].u;
        bool closed = false;

        for (std::size_t steps = 0; steps <= bnd_edges.size(); ++steps) {
            bnd_edges[cur_eid].used = true;
            loop.verts.push_back(bnd_edges[cur_eid].u);
            loop.adj_normals.push_back(bnd_edges[cur_eid].adj_face_normal);
            const std::size_t next_v = bnd_edges[cur_eid].v;
            if (next_v == start_v) {
                closed = true;
                break;
            }
            std::size_t next_eid = std::numeric_limits<std::size_t>::max();
            for (std::size_t cand : out_bnd[next_v]) {
                if (!bnd_edges[cand].used) {
                    next_eid = cand;
                    break;
                }
            }
            if (next_eid == std::numeric_limits<std::size_t>::max()) {
                break;
            }
            cur_eid = next_eid;
        }

        if (closed && loop.verts.size() >= 3 && loop.verts.size() <= max_boundary_edges) {
            loops.push_back(std::move(loop));
        }
    }

    // Fill each extracted boundary loop using Liepa's DP minimum-weight triangulation.
    for (const auto& loop : loops) {
        const std::size_t k = loop.verts.size();
        const std::size_t stride = k;
        std::vector<double> dp_ang(k * k, std::numeric_limits<double>::infinity());
        std::vector<double> dp_area(k * k, std::numeric_limits<double>::infinity());
        std::vector<std::size_t> dp_mid(k * k, 0);
        std::vector<Vec3> dp_nrm(k * k, Vec3{});

        for (std::size_t i = 0; i + 1 < k; ++i) {
            dp_ang[i * stride + (i + 1)] = 0.0;
            dp_area[i * stride + (i + 1)] = 0.0;
        }

        for (std::size_t len = 2; len < k; ++len) {
            for (std::size_t i = 0; i + len < k; ++i) {
                const std::size_t j = i + len;
                const Vec3& pi = pos[loop.verts[i]];
                const Vec3& pj = pos[loop.verts[j]];

                for (std::size_t m = i + 1; m < j; ++m) {
                    const Vec3& pm = pos[loop.verts[m]];
                    // Patch triangle orientation: (v_i, v_j, v_m)
                    const Vec3 raw = cross(pj - pi, pm - pi);
                    const double area2 = norm(raw);
                    const double area = 0.5 * area2;
                    const Vec3 n_t = (area2 > 1e-24) ? ((1.0 / area2) * raw) : Vec3{};

                    const Vec3& n_left = (m == i + 1)
                        ? loop.adj_normals[i]
                        : dp_nrm[i * stride + m];
                    const Vec3& n_right = (j == m + 1)
                        ? loop.adj_normals[m]
                        : dp_nrm[m * stride + j];

                    double max_ang = std::max(dp_ang[i * stride + m], dp_ang[m * stride + j]);
                    max_ang = std::max(max_ang, dihedral_angle_safe(n_t, n_left));
                    max_ang = std::max(max_ang, dihedral_angle_safe(n_t, n_right));
                    if (i == 0 && j == k - 1) {
                        max_ang = std::max(max_ang, dihedral_angle_safe(n_t, loop.adj_normals[k - 1]));
                    }
                    if (!(area2 > 1e-24)) {
                        max_ang += 10.0;
                    }
                    const double tot_area = dp_area[i * stride + m] + dp_area[m * stride + j] + area;

                    const double cur_ang = dp_ang[i * stride + j];
                    const double cur_area = dp_area[i * stride + j];
                    if (max_ang < cur_ang - 1e-9 ||
                        (std::abs(max_ang - cur_ang) <= 1e-9 && tot_area < cur_area)) {
                        dp_ang[i * stride + j] = max_ang;
                        dp_area[i * stride + j] = tot_area;
                        dp_mid[i * stride + j] = m;
                        dp_nrm[i * stride + j] = n_t;
                    }
                }
            }
        }

        // Reconstruct patch triangles.
        std::vector<std::array<std::size_t, 3>> patch_tris;
        patch_tris.reserve(k - 2);
        std::vector<std::pair<std::size_t, std::size_t>> stack;
        stack.emplace_back(0, k - 1);
        while (!stack.empty()) {
            const auto [i, j] = stack.back();
            stack.pop_back();
            if (j < i + 2) continue;
            const std::size_t m = dp_mid[i * stride + j];
            patch_tris.push_back({loop.verts[i], loop.verts[j], loop.verts[m]});
            if (m >= i + 2) stack.emplace_back(i, m);
            if (j >= m + 2) stack.emplace_back(m, j);
        }

        // Refine & fair interior patch vertices for larger holes (k >= 5).
        if (k >= 5 && !patch_tris.empty()) {
            double avg_bnd_len = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                avg_bnd_len += norm(pos[loop.verts[(i + 1) % k]] - pos[loop.verts[i]]);
            }
            avg_bnd_len /= static_cast<double>(k);
            const double split_thresh = 1.45 * avg_bnd_len;
            const double split_thresh2 = split_thresh * split_thresh;

            const std::size_t orig_nv = pos.size();
            std::vector<std::uint8_t> is_bnd_loop_vert(orig_nv, 0);
            for (std::size_t v : loop.verts) {
                is_bnd_loop_vert[v] = 1;
            }
            std::vector<std::uint8_t> is_patch_interior(orig_nv, 0);

            auto is_bnd_edge = [&](std::size_t a, std::size_t b) -> bool {
                const std::uint64_t key = pack_edge(a, b);
                for (std::size_t i = 0; i < k; ++i) {
                    if (pack_edge(loop.verts[i], loop.verts[(i + 1) % k]) == key) return true;
                }
                return false;
            };

            // Up to 2 refinement passes splitting interior patch edges > split_thresh.
            for (int rpass = 0; rpass < 2; ++rpass) {
                std::vector<std::uint64_t> cand_edges;
                for (const auto& t : patch_tris) {
                    for (int e = 0; e < 3; ++e) {
                        const std::size_t a = t[static_cast<std::size_t>(e)];
                        const std::size_t b = t[static_cast<std::size_t>((e + 1) % 3)];
                        if (!is_bnd_edge(a, b) && norm2(pos[b] - pos[a]) > split_thresh2) {
                            cand_edges.push_back(pack_edge(a, b));
                        }
                    }
                }
                if (cand_edges.empty()) break;
                std::sort(cand_edges.begin(), cand_edges.end());
                cand_edges.erase(std::unique(cand_edges.begin(), cand_edges.end()), cand_edges.end());

                for (std::uint64_t key : cand_edges) {
                    const auto u = static_cast<std::size_t>(key >> 32);
                    const auto v = static_cast<std::size_t>(key & 0xffffffffULL);
                    std::vector<std::size_t> ef;
                    for (std::size_t fi = 0; fi < patch_tris.size(); ++fi) {
                        const auto& t = patch_tris[fi];
                        if ((t[0] == u || t[1] == u || t[2] == u) &&
                            (t[0] == v || t[1] == v || t[2] == v)) {
                            ef.push_back(fi);
                        }
                    }
                    if (ef.size() != 2) continue;
                    const std::size_t m_idx = pos.size();
                    pos.push_back(0.5 * (pos[u] + pos[v]));
                    is_patch_interior.push_back(1);

                    for (std::size_t fi : ef) {
                        const auto t = patch_tris[fi];
                        int ke = -1;
                        bool uv_dir = true;
                        for (int e = 0; e < 3; ++e) {
                            const std::size_t a = t[static_cast<std::size_t>(e)];
                            const std::size_t b = t[static_cast<std::size_t>((e + 1) % 3)];
                            if (a == u && b == v) { ke = e; uv_dir = true; break; }
                            if (a == v && b == u) { ke = e; uv_dir = false; break; }
                        }
                        if (ke < 0) continue;
                        const std::size_t first = uv_dir ? u : v;
                        const std::size_t second = uv_dir ? v : u;
                        const std::size_t w = t[static_cast<std::size_t>((ke + 2) % 3)];
                        patch_tris[fi] = {first, m_idx, w};
                        patch_tris.push_back({m_idx, second, w});
                    }
                }
            }

            // Fair interior patch vertices via umbrella smoothing over patch + boundary vertices.
            const std::size_t total_nv = pos.size();
            if (total_nv > orig_nv) {
                std::vector<std::vector<std::size_t>> patch_adj(total_nv);
                for (const auto& t : patch_tris) {
                    patch_adj[t[0]].push_back(t[1]); patch_adj[t[0]].push_back(t[2]);
                    patch_adj[t[1]].push_back(t[0]); patch_adj[t[1]].push_back(t[2]);
                    patch_adj[t[2]].push_back(t[0]); patch_adj[t[2]].push_back(t[1]);
                }
                for (std::size_t v = orig_nv; v < total_nv; ++v) {
                    auto& nbrs = patch_adj[v];
                    std::sort(nbrs.begin(), nbrs.end());
                    nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
                }
                std::vector<Vec3> next_p = pos;
                for (int it = 0; it < 25; ++it) {
                    for (std::size_t v = orig_nv; v < total_nv; ++v) {
                        const auto& nbrs = patch_adj[v];
                        if (nbrs.empty()) continue;
                        Vec3 sum{};
                        for (std::size_t w : nbrs) sum = sum + pos[w];
                        next_p[v] = (1.0 / static_cast<double>(nbrs.size())) * sum;
                    }
                    for (std::size_t v = orig_nv; v < total_nv; ++v) {
                        pos[v] = next_p[v];
                    }
                }
                for (std::size_t v = orig_nv; v < total_nv; ++v) {
                    out.vertices.push_back(pos[v].x);
                    out.vertices.push_back(pos[v].y);
                    out.vertices.push_back(pos[v].z);
                }
            }
        }

        for (const auto& t : patch_tris) {
            out.faces.push_back(static_cast<std::int64_t>(t[0]));
            out.faces.push_back(static_cast<std::int64_t>(t[1]));
            out.faces.push_back(static_cast<std::int64_t>(t[2]));
        }
    }

    return out;
}

// ---------- 4. Least Squares Conformal Maps (LSCM) ----------

std::vector<double> mesh_parameterize_lscm(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    if (n_verts == 0) {
        return {};
    }
    if (n_faces == 0) {
        return std::vector<double>(n_verts * 2, 0.0);
    }

    std::vector<Vec3> pos(n_verts);
    for (std::size_t i = 0; i < n_verts; ++i) {
        pos[i] = {verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
    }

    std::vector<std::size_t> comp_id;
    std::size_t n_comps = 0;
    compute_connected_components(n_verts, faces, n_faces, comp_id, n_comps);

    // Detect boundary vertices.
    std::unordered_map<std::uint64_t, std::size_t> edge_count;
    edge_count.reserve(n_faces * 2);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const std::size_t tri3[3] = {
            static_cast<std::size_t>(faces[f * 3 + 0]),
            static_cast<std::size_t>(faces[f * 3 + 1]),
            static_cast<std::size_t>(faces[f * 3 + 2]),
        };
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = tri3[static_cast<std::size_t>(k)];
            const std::size_t b = tri3[static_cast<std::size_t>((k + 1) % 3)];
            if (a != b) edge_count[pack_edge(a, b)] += 1;
        }
    }
    std::vector<std::uint8_t> is_bnd_vert(n_verts, 0);
    for (const auto& kv : edge_count) {
        if (kv.second == 1) {
            is_bnd_vert[static_cast<std::size_t>(kv.first >> 32)] = 1;
            is_bnd_vert[static_cast<std::size_t>(kv.first & 0xffffffffULL)] = 1;
        }
    }

    std::vector<std::vector<std::size_t>> comp_bnd(n_comps);
    std::vector<std::vector<std::size_t>> comp_all(n_comps);
    for (std::size_t v = 0; v < n_verts; ++v) {
        const std::size_t c = comp_id[v];
        comp_all[c].push_back(v);
        if (is_bnd_vert[v]) comp_bnd[c].push_back(v);
    }

    std::vector<std::uint8_t> is_pinned_vert(n_verts, 0);
    std::vector<double> pin_u(n_verts, 0.0);
    std::vector<double> pin_v(n_verts, 0.0);

    for (std::size_t c = 0; c < n_comps; ++c) {
        const auto& cands = (comp_bnd[c].size() >= 2) ? comp_bnd[c] : comp_all[c];
        if (cands.empty()) continue;
        if (cands.size() == 1) {
            is_pinned_vert[cands[0]] = 1;
            pin_u[cands[0]] = 0.0;
            pin_v[cands[0]] = 0.0;
            continue;
        }
        std::size_t p0 = cands[0];
        std::size_t p1 = cands[1];
        if (cands.size() <= 512) {
            double best_d2 = -1.0;
            for (std::size_t a = 0; a < cands.size(); ++a) {
                for (std::size_t b = a + 1; b < cands.size(); ++b) {
                    const double d2 = norm2(pos[cands[b]] - pos[cands[a]]);
                    if (d2 > best_d2) {
                        best_d2 = d2;
                        p0 = cands[a];
                        p1 = cands[b];
                    }
                }
            }
        } else {
            double best_d2 = -1.0;
            for (std::size_t cand : cands) {
                const double d2 = norm2(pos[cand] - pos[cands[0]]);
                if (d2 > best_d2) { best_d2 = d2; p0 = cand; }
            }
            best_d2 = -1.0;
            for (std::size_t cand : cands) {
                const double d2 = norm2(pos[cand] - pos[p0]);
                if (d2 > best_d2) { best_d2 = d2; p1 = cand; }
            }
        }
        is_pinned_vert[p0] = 1;
        pin_u[p0] = 0.0;
        pin_v[p0] = 0.0;
        if (p1 != p0) {
            is_pinned_vert[p1] = 1;
            pin_u[p1] = 1.0;
            pin_v[p1] = 0.0;
        }
    }

    // Map free DOFs: 2 * v + 0 (u), 2 * v + 1 (v).
    std::vector<std::int64_t> dof_map(n_verts * 2, -1);
    std::size_t n_free = 0;
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (!is_pinned_vert[v]) {
            dof_map[v * 2 + 0] = static_cast<std::int64_t>(n_free++);
            dof_map[v * 2 + 1] = static_cast<std::int64_t>(n_free++);
        }
    }

    if (n_free == 0) {
        std::vector<double> uv(n_verts * 2, 0.0);
        for (std::size_t v = 0; v < n_verts; ++v) {
            uv[v * 2 + 0] = pin_u[v];
            uv[v * 2 + 1] = pin_v[v];
        }
        return uv;
    }

    TripletList H_trips;
    H_trips.rows.reserve(n_faces * 36 + n_free);
    H_trips.cols.reserve(n_faces * 36 + n_free);
    H_trips.vals.reserve(n_faces * 36 + n_free);
    std::vector<double> rhs(n_free, 0.0);
    std::vector<std::uint8_t> has_dof_weight(n_free, 0);

    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);

        const Vec3 e1 = pos[i1] - pos[i0];
        const double l1 = norm(e1);
        if (!(l1 > 1e-15)) continue;
        const Vec3 u_ax = (1.0 / l1) * e1;
        const Vec3 e2 = pos[i2] - pos[i0];
        const Vec3 n_t = normalize_safe(cross(u_ax, e2));
        if (!(norm2(n_t) > 0.0)) continue;
        const Vec3 v_ax = cross(n_t, u_ax);

        const double x0 = 0.0, y0 = 0.0;
        const double x1 = l1, y1 = 0.0;
        const double x2 = dot(e2, u_ax), y2 = dot(e2, v_ax);
        const double area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (!(std::abs(area2) > 1e-24)) continue;

        const double dx[3] = {x2 - x1, x0 - x2, x1 - x0};
        const double dy[3] = {y2 - y1, y0 - y2, y1 - y0};
        const double g1[6] = {-dy[0], -dx[0], -dy[1], -dx[1], -dy[2], -dx[2]};
        const double g2[6] = { dx[0], -dy[0],  dx[1], -dy[1],  dx[2], -dy[2]};
        const double w = 1.0 / (2.0 * std::abs(area2));

        const std::size_t v_idx[3] = {i0, i1, i2};
        const std::int64_t dofs[6] = {
            dof_map[v_idx[0] * 2 + 0], dof_map[v_idx[0] * 2 + 1],
            dof_map[v_idx[1] * 2 + 0], dof_map[v_idx[1] * 2 + 1],
            dof_map[v_idx[2] * 2 + 0], dof_map[v_idx[2] * 2 + 1],
        };
        const double pin_vals[6] = {
            pin_u[v_idx[0]], pin_v[v_idx[0]],
            pin_u[v_idx[1]], pin_v[v_idx[1]],
            pin_u[v_idx[2]], pin_v[v_idx[2]],
        };

        for (int a = 0; a < 6; ++a) {
            if (dofs[a] < 0) continue;
            const auto ra = static_cast<std::size_t>(dofs[a]);
            has_dof_weight[ra] = 1;
            for (int b = 0; b < 6; ++b) {
                const double val = w * (g1[a] * g1[b] + g2[a] * g2[b]);
                if (dofs[b] >= 0) {
                    H_trips.add(ra, static_cast<std::size_t>(dofs[b]), val);
                } else {
                    rhs[ra] -= val * pin_vals[b];
                }
            }
        }
    }

    for (std::size_t d = 0; d < n_free; ++d) {
        if (!has_dof_weight[d]) {
            H_trips.add(d, d, 1.0);
        }
    }

    const auto H_csr = slimcv::sparse::build_csr_from_coo(
        n_free, n_free, H_trips.rows, H_trips.cols, H_trips.vals);
    const std::vector<double> sol = solve_spd_with_fallback(H_csr, rhs);

    std::vector<double> uv(n_verts * 2, 0.0);
    for (std::size_t v = 0; v < n_verts; ++v) {
        if (is_pinned_vert[v]) {
            uv[v * 2 + 0] = pin_u[v];
            uv[v * 2 + 1] = pin_v[v];
        } else {
            uv[v * 2 + 0] = sol[static_cast<std::size_t>(dof_map[v * 2 + 0])];
            uv[v * 2 + 1] = sol[static_cast<std::size_t>(dof_map[v * 2 + 1])];
        }
    }
    return uv;
}

}  // namespace slimcv::vision3d
