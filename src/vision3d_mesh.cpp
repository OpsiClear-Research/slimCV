#include "slimcv/vision3d_mesh.hpp"

#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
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

inline Vec3 normalize_safe(const Vec3& a) noexcept {
    const double l2 = norm2(a);
    if (l2 > 0.0) {
        const double inv = 1.0 / std::sqrt(l2);
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return {0.0, 0.0, 0.0};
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

// ---------- SAH-Binned BVH ----------

struct AABB {
    double bmin[3] = {
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
    };
    double bmax[3] = {
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };

    void expand(const Vec3& p) noexcept {
        bmin[0] = std::min(bmin[0], p.x);
        bmin[1] = std::min(bmin[1], p.y);
        bmin[2] = std::min(bmin[2], p.z);
        bmax[0] = std::max(bmax[0], p.x);
        bmax[1] = std::max(bmax[1], p.y);
        bmax[2] = std::max(bmax[2], p.z);
    }

    void expand(const AABB& o) noexcept {
        for (int k = 0; k < 3; ++k) {
            bmin[k] = std::min(bmin[k], o.bmin[k]);
            bmax[k] = std::max(bmax[k], o.bmax[k]);
        }
    }

    double half_area() const noexcept {
        const double dx = std::max(0.0, bmax[0] - bmin[0]);
        const double dy = std::max(0.0, bmax[1] - bmin[1]);
        const double dz = std::max(0.0, bmax[2] - bmin[2]);
        return dx * dy + dy * dz + dz * dx;
    }
};

struct TriInfo {
    AABB box;
    double centroid[3]{};
    std::int64_t orig_idx = 0;
};

struct BVHNode {
    AABB box;
    std::uint32_t left_or_first = 0;
    std::uint32_t tri_count = 0;  // 0 => internal node; >0 => leaf
    std::uint32_t right_child = 0;
};

constexpr int kSahBins = 12;
constexpr std::size_t kMaxLeafTris = 4;

inline bool intersect_aabb(
    const AABB& box,
    const double origin[3],
    const double inv_dir[3],
    double t_max,
    double& t_near_out) noexcept {
    double tmin = 0.0;
    double tmax = t_max;
    for (int k = 0; k < 3; ++k) {
        const double t0 = (box.bmin[k] - origin[k]) * inv_dir[k];
        const double t1 = (box.bmax[k] - origin[k]) * inv_dir[k];
        const double lo = std::min(t0, t1);
        const double hi = std::max(t0, t1);
        tmin = std::max(tmin, lo);
        tmax = std::min(tmax, hi);
        if (tmax < tmin) {
            return false;
        }
    }
    t_near_out = tmin;
    return true;
}

inline bool intersect_triangle_mt(
    const Vec3& orig,
    const Vec3& dir,
    const Vec3& v0,
    const Vec3& v1,
    const Vec3& v2,
    double best_t,
    double& t_out,
    double& u_out,
    double& v_out) noexcept {
    const Vec3 e1 = v1 - v0;
    const Vec3 e2 = v2 - v0;
    const Vec3 pvec = cross(dir, e2);
    const double det = dot(e1, pvec);
    if (std::abs(det) < 1e-15) {
        return false;
    }
    const double inv_det = 1.0 / det;
    const Vec3 tvec = orig - v0;
    double u = dot(tvec, pvec) * inv_det;
    constexpr double kBaryEps = 1e-12;
    if (u < -kBaryEps || u > 1.0 + kBaryEps) {
        return false;
    }
    const Vec3 qvec = cross(tvec, e1);
    double v = dot(dir, qvec) * inv_det;
    if (v < -kBaryEps || u + v > 1.0 + kBaryEps) {
        return false;
    }
    const double t = dot(e2, qvec) * inv_det;
    if (t < 0.0 || t >= best_t) {
        return false;
    }
    u = std::clamp(u, 0.0, 1.0);
    v = std::clamp(v, 0.0, 1.0);
    if (u + v > 1.0) {
        const double inv_s = 1.0 / (u + v);
        u *= inv_s;
        v *= inv_s;
    }
    t_out = t;
    u_out = u;
    v_out = v;
    return true;
}

inline std::uint64_t pack_edge_u64(std::size_t a, std::size_t b) noexcept {
    if (a > b) std::swap(a, b);
    return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
}

inline double dist2_point_aabb(const AABB& box, const Vec3& p) noexcept {
    double d2 = 0.0;
    const double q[3] = {p.x, p.y, p.z};
    for (int k = 0; k < 3; ++k) {
        if (q[k] < box.bmin[k]) {
            const double d = box.bmin[k] - q[k];
            d2 += d * d;
        } else if (q[k] > box.bmax[k]) {
            const double d = q[k] - box.bmax[k];
            d2 += d * d;
        }
    }
    return d2;
}

inline Vec3 closest_point_triangle(
    const Vec3& p,
    const Vec3& a,
    const Vec3& b,
    const Vec3& c,
    double& w0,
    double& w1,
    double& w2) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;

    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        w0 = 1.0;
        w1 = 0.0;
        w2 = 0.0;
        return a;
    }

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        w0 = 0.0;
        w1 = 1.0;
        w2 = 0.0;
        return b;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double v = (denom > 0.0) ? (d1 / denom) : 0.0;
        w0 = 1.0 - v;
        w1 = v;
        w2 = 0.0;
        return a + v * ab;
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        w0 = 0.0;
        w1 = 0.0;
        w2 = 1.0;
        return c;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double w = (denom > 0.0) ? (d2 / denom) : 0.0;
        w0 = 1.0 - w;
        w1 = 0.0;
        w2 = w;
        return a + w * ac;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double t1 = d4 - d3;
        const double t2 = d5 - d6;
        const double denom = t1 + t2;
        const double w = (denom > 0.0) ? (t1 / denom) : 0.0;
        w0 = 0.0;
        w1 = 1.0 - w;
        w2 = w;
        return b + w * (c - b);
    }

    const double sum = va + vb + vc;
    if (!(sum > 0.0)) {
        const double da = norm2(p - a);
        const double db = norm2(p - b);
        const double dc = norm2(p - c);
        if (da <= db && da <= dc) {
            w0 = 1.0;
            w1 = 0.0;
            w2 = 0.0;
            return a;
        }
        if (db <= dc) {
            w0 = 0.0;
            w1 = 1.0;
            w2 = 0.0;
            return b;
        }
        w0 = 0.0;
        w1 = 0.0;
        w2 = 1.0;
        return c;
    }

    const double inv_sum = 1.0 / sum;
    const double v = vb * inv_sum;
    const double w = vc * inv_sum;
    w0 = std::max(0.0, 1.0 - v - w);
    w1 = v;
    w2 = w;
    return a + v * ab + w * ac;
}

}  // namespace

struct MeshBVH::Impl {
    std::vector<Vec3> verts;
    std::vector<std::int64_t> faces;  // original F * 3
    std::vector<TriInfo> tris;
    std::vector<BVHNode> nodes;

    mutable std::once_flag pseudonormals_once;
    mutable std::vector<Vec3> face_normals;
    mutable std::vector<Vec3> vert_pseudonormals;
    mutable std::vector<Vec3> face_edge_pseudonormals;  // F * 3: (v0,v1), (v1,v2), (v2,v0)

    void ensure_pseudonormals() const {
        std::call_once(pseudonormals_once, [this]() {
            const std::size_t nv = verts.size();
            const std::size_t nf = tris.size();
            face_normals.assign(nf, Vec3{});
            vert_pseudonormals.assign(nv, Vec3{});
            face_edge_pseudonormals.assign(nf * 3, Vec3{});
            if (nf == 0) {
                return;
            }

            std::unordered_map<std::uint64_t, Vec3> edge_sum;
            edge_sum.reserve(nf * 2);

            for (std::size_t f = 0; f < nf; ++f) {
                const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
                const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
                const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
                const Vec3& p0 = verts[i0];
                const Vec3& p1 = verts[i1];
                const Vec3& p2 = verts[i2];
                const Vec3 fn = normalize_safe(cross(p1 - p0, p2 - p0));
                face_normals[f] = fn;
                if (!(norm2(fn) > 0.0)) {
                    continue;
                }

                const Vec3 pts[3] = {p0, p1, p2};
                const std::size_t idx[3] = {i0, i1, i2};
                for (int k = 0; k < 3; ++k) {
                    const Vec3 ea = normalize_safe(pts[(k + 1) % 3] - pts[k]);
                    const Vec3 eb = normalize_safe(pts[(k + 2) % 3] - pts[k]);
                    const double sin_a = std::sqrt(norm2(cross(ea, eb)));
                    const double cos_a = dot(ea, eb);
                    const double angle = std::atan2(sin_a, cos_a);
                    vert_pseudonormals[idx[k]] = vert_pseudonormals[idx[k]] + angle * fn;

                    const std::size_t a = idx[k];
                    const std::size_t b = idx[(k + 1) % 3];
                    if (a != b) {
                        auto& acc = edge_sum[pack_edge_u64(a, b)];
                        acc = acc + fn;
                    }
                }
            }

            for (std::size_t v = 0; v < nv; ++v) {
                vert_pseudonormals[v] = normalize_safe(vert_pseudonormals[v]);
            }
            for (std::size_t f = 0; f < nf; ++f) {
                for (int k = 0; k < 3; ++k) {
                    const auto a = static_cast<std::size_t>(faces[f * 3 + static_cast<std::size_t>(k)]);
                    const auto b = static_cast<std::size_t>(faces[f * 3 + static_cast<std::size_t>((k + 1) % 3)]);
                    if (a == b) {
                        face_edge_pseudonormals[f * 3 + static_cast<std::size_t>(k)] = face_normals[f];
                    } else {
                        const auto it = edge_sum.find(pack_edge_u64(a, b));
                        const Vec3 en = (it != edge_sum.end()) ? normalize_safe(it->second) : face_normals[f];
                        face_edge_pseudonormals[f * 3 + static_cast<std::size_t>(k)] =
                            (norm2(en) > 0.0) ? en : face_normals[f];
                    }
                }
            }
        });
    }

    Impl(const double* v_ptr, std::size_t nv, const std::int64_t* f_ptr, std::size_t nf) {
        verts.resize(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            verts[i] = {v_ptr[i * 3 + 0], v_ptr[i * 3 + 1], v_ptr[i * 3 + 2]};
        }
        if (nf > 0) {
            faces.assign(f_ptr, f_ptr + nf * 3);
            tris.resize(nf);
            for (std::size_t i = 0; i < nf; ++i) {
                const Vec3& a = verts[static_cast<std::size_t>(faces[i * 3 + 0])];
                const Vec3& b = verts[static_cast<std::size_t>(faces[i * 3 + 1])];
                const Vec3& c = verts[static_cast<std::size_t>(faces[i * 3 + 2])];
                TriInfo info;
                info.box.expand(a);
                info.box.expand(b);
                info.box.expand(c);
                info.centroid[0] = (a.x + b.x + c.x) * (1.0 / 3.0);
                info.centroid[1] = (a.y + b.y + c.y) * (1.0 / 3.0);
                info.centroid[2] = (a.z + b.z + c.z) * (1.0 / 3.0);
                info.orig_idx = static_cast<std::int64_t>(i);
                tris[i] = info;
            }
            nodes.reserve(nf * 2);
            build_node(0, nf);
        }
    }

    std::uint32_t build_node(std::size_t begin, std::size_t end) {
        const auto node_idx = static_cast<std::uint32_t>(nodes.size());
        nodes.emplace_back();

        AABB node_box;
        AABB cent_box;
        for (std::size_t i = begin; i < end; ++i) {
            node_box.expand(tris[i].box);
            cent_box.expand(Vec3{tris[i].centroid[0], tris[i].centroid[1], tris[i].centroid[2]});
        }
        nodes[node_idx].box = node_box;

        const std::size_t count = end - begin;
        if (count <= kMaxLeafTris) {
            nodes[node_idx].left_or_first = static_cast<std::uint32_t>(begin);
            nodes[node_idx].tri_count = static_cast<std::uint32_t>(count);
            return node_idx;
        }

        // Binned SAH across all 3 axes.
        int best_axis = -1;
        int best_split = -1;
        double best_cost = static_cast<double>(count);  // leaf cost
        const double parent_area = std::max(1e-30, node_box.half_area());

        for (int axis = 0; axis < 3; ++axis) {
            const double c_min = cent_box.bmin[axis];
            const double c_max = cent_box.bmax[axis];
            const double extent = c_max - c_min;
            if (!(extent > 1e-14)) {
                continue;
            }
            const double scale = static_cast<double>(kSahBins) / extent;
            std::array<AABB, kSahBins> bin_box{};
            std::array<std::size_t, kSahBins> bin_count{};

            for (std::size_t i = begin; i < end; ++i) {
                int b = static_cast<int>((tris[i].centroid[axis] - c_min) * scale);
                b = std::clamp(b, 0, kSahBins - 1);
                bin_count[static_cast<std::size_t>(b)]++;
                bin_box[static_cast<std::size_t>(b)].expand(tris[i].box);
            }

            std::array<AABB, kSahBins - 1> left_box{};
            std::array<std::size_t, kSahBins - 1> left_cnt{};
            AABB acc_box;
            std::size_t acc_cnt = 0;
            for (int b = 0; b < kSahBins - 1; ++b) {
                acc_cnt += bin_count[static_cast<std::size_t>(b)];
                acc_box.expand(bin_box[static_cast<std::size_t>(b)]);
                left_cnt[static_cast<std::size_t>(b)] = acc_cnt;
                left_box[static_cast<std::size_t>(b)] = acc_box;
            }

            AABB right_acc_box;
            std::size_t right_acc_cnt = 0;
            for (int b = kSahBins - 2; b >= 0; --b) {
                right_acc_cnt += bin_count[static_cast<std::size_t>(b + 1)];
                right_acc_box.expand(bin_box[static_cast<std::size_t>(b + 1)]);
                const std::size_t lc = left_cnt[static_cast<std::size_t>(b)];
                if (lc == 0 || right_acc_cnt == 0) {
                    continue;
                }
                const double cost = 0.125 +
                    (static_cast<double>(lc) * left_box[static_cast<std::size_t>(b)].half_area() +
                     static_cast<double>(right_acc_cnt) * right_acc_box.half_area()) / parent_area;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = b;
                }
            }
        }

        std::size_t mid = begin;
        if (best_axis >= 0) {
            const double c_min = cent_box.bmin[best_axis];
            const double extent = cent_box.bmax[best_axis] - c_min;
            const double scale = static_cast<double>(kSahBins) / extent;
            auto it = std::partition(tris.begin() + static_cast<std::ptrdiff_t>(begin),
                                     tris.begin() + static_cast<std::ptrdiff_t>(end),
                                     [&](const TriInfo& info) {
                                         int b = static_cast<int>((info.centroid[best_axis] - c_min) * scale);
                                         b = std::clamp(b, 0, kSahBins - 1);
                                         return b <= best_split;
                                     });
            mid = static_cast<std::size_t>(it - tris.begin());
        }

        if (mid == begin || mid == end) {
            // Fallback median split along longest centroid axis if SAH found no valid split.
            int longest = 0;
            const double ex0 = cent_box.bmax[0] - cent_box.bmin[0];
            const double ex1 = cent_box.bmax[1] - cent_box.bmin[1];
            const double ex2 = cent_box.bmax[2] - cent_box.bmin[2];
            if (ex1 > ex0) longest = 1;
            if (ex2 > ((longest == 0) ? ex0 : ex1)) longest = 2;
            const double max_ext = (longest == 0) ? ex0 : ((longest == 1) ? ex1 : ex2);
            if (!(max_ext > 1e-14) && count <= 16) {
                nodes[node_idx].left_or_first = static_cast<std::uint32_t>(begin);
                nodes[node_idx].tri_count = static_cast<std::uint32_t>(count);
                return node_idx;
            }
            mid = begin + count / 2;
            std::nth_element(
                tris.begin() + static_cast<std::ptrdiff_t>(begin),
                tris.begin() + static_cast<std::ptrdiff_t>(mid),
                tris.begin() + static_cast<std::ptrdiff_t>(end),
                [longest](const TriInfo& a, const TriInfo& b) {
                    return a.centroid[longest] < b.centroid[longest];
                });
        }

        const std::uint32_t left = build_node(begin, mid);
        const std::uint32_t right = build_node(mid, end);
        nodes[node_idx].left_or_first = left;
        nodes[node_idx].right_child = right;
        nodes[node_idx].tri_count = 0;
        return node_idx;
    }
};

MeshBVH::MeshBVH(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    impl_ = std::make_unique<Impl>(verts, n_verts, faces, n_faces);
}

MeshBVH::~MeshBVH() = default;
MeshBVH::MeshBVH(MeshBVH&&) noexcept = default;
MeshBVH& MeshBVH::operator=(MeshBVH&&) noexcept = default;

std::size_t MeshBVH::num_vertices() const noexcept { return impl_->verts.size(); }
std::size_t MeshBVH::num_faces() const noexcept { return impl_->tris.size(); }

RayIntersectionResult MeshBVH::intersect_rays(
    const double* origins,
    const double* directions,
    std::size_t n_rays) const {
    if (n_rays > 0 && (!origins || !directions)) {
        throw std::invalid_argument("origins and directions pointers must not be null");
    }

    RayIntersectionResult res;
    res.hit.assign(n_rays, 0);
    res.t.assign(n_rays, std::numeric_limits<double>::infinity());
    res.tri_idx.assign(n_rays, -1);
    res.bary.assign(n_rays * 3, 0.0);

    if (n_rays == 0 || impl_->nodes.empty()) {
        return res;
    }

    const auto* nodes = impl_->nodes.data();
    const auto* tris = impl_->tris.data();
    const auto* verts = impl_->verts.data();
    const auto* faces = impl_->faces.data();

    const int workers = slimcv::detail::active_workers(n_rays * 64);
    slimcv::detail::partition(n_rays, workers, [&](std::size_t r0, std::size_t r1, std::size_t) {
        std::uint32_t stack[128];
        for (std::size_t ri = r0; ri < r1; ++ri) {
            const double o[3] = {origins[ri * 3 + 0], origins[ri * 3 + 1], origins[ri * 3 + 2]};
            const double d[3] = {directions[ri * 3 + 0], directions[ri * 3 + 1], directions[ri * 3 + 2]};
            if (!std::isfinite(o[0]) || !std::isfinite(o[1]) || !std::isfinite(o[2]) ||
                !std::isfinite(d[0]) || !std::isfinite(d[1]) || !std::isfinite(d[2])) {
                continue;
            }
            if (d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0) {
                continue;
            }
            const double inv_d[3] = {
                (d[0] != 0.0) ? (1.0 / d[0]) : std::copysign(1e300, d[0]),
                (d[1] != 0.0) ? (1.0 / d[1]) : std::copysign(1e300, d[1]),
                (d[2] != 0.0) ? (1.0 / d[2]) : std::copysign(1e300, d[2]),
            };
            const Vec3 orig{o[0], o[1], o[2]};
            const Vec3 dir{d[0], d[1], d[2]};

            double best_t = std::numeric_limits<double>::infinity();
            double best_u = 0.0;
            double best_v = 0.0;
            std::int64_t best_tri = -1;

            double root_t = 0.0;
            if (!intersect_aabb(nodes[0].box, o, inv_d, best_t, root_t)) {
                continue;
            }

            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                const BVHNode& node = nodes[stack[--sp]];
                if (node.tri_count > 0) {
                    const std::size_t start = node.left_or_first;
                    const std::size_t end = start + node.tri_count;
                    for (std::size_t ti = start; ti < end; ++ti) {
                        const std::int64_t fidx = tris[ti].orig_idx;
                        const std::size_t base = static_cast<std::size_t>(fidx) * 3;
                        const Vec3& v0 = verts[static_cast<std::size_t>(faces[base + 0])];
                        const Vec3& v1 = verts[static_cast<std::size_t>(faces[base + 1])];
                        const Vec3& v2 = verts[static_cast<std::size_t>(faces[base + 2])];
                        double t_cand = 0.0, u_cand = 0.0, v_cand = 0.0;
                        if (intersect_triangle_mt(orig, dir, v0, v1, v2, best_t, t_cand, u_cand, v_cand)) {
                            best_t = t_cand;
                            best_u = u_cand;
                            best_v = v_cand;
                            best_tri = fidx;
                        }
                    }
                } else {
                    const std::uint32_t lc = node.left_or_first;
                    const std::uint32_t rc = node.right_child;
                    double tl = 0.0, tr = 0.0;
                    const bool hl = intersect_aabb(nodes[lc].box, o, inv_d, best_t, tl);
                    const bool hr = intersect_aabb(nodes[rc].box, o, inv_d, best_t, tr);
                    if (hl && hr) {
                        if (tl < tr) {
                            stack[sp++] = rc;
                            stack[sp++] = lc;
                        } else {
                            stack[sp++] = lc;
                            stack[sp++] = rc;
                        }
                    } else if (hl) {
                        stack[sp++] = lc;
                    } else if (hr) {
                        stack[sp++] = rc;
                    }
                }
            }

            if (best_tri >= 0) {
                res.hit[ri] = 1;
                res.t[ri] = best_t;
                res.tri_idx[ri] = best_tri;
                res.bary[ri * 3 + 0] = std::max(0.0, 1.0 - best_u - best_v);
                res.bary[ri * 3 + 1] = best_u;
                res.bary[ri * 3 + 2] = best_v;
            }
        }
    });

    return res;
}

ClosestPointResult MeshBVH::closest_points(
    const double* queries,
    std::size_t n_queries) const {
    if (n_queries > 0 && !queries) {
        throw std::invalid_argument("queries pointer must not be null");
    }

    ClosestPointResult res;
    res.points.assign(n_queries * 3, 0.0);
    res.distances.assign(n_queries, std::numeric_limits<double>::infinity());
    res.tri_idx.assign(n_queries, -1);
    res.bary.assign(n_queries * 3, 0.0);

    if (n_queries == 0 || impl_->nodes.empty()) {
        return res;
    }

    const auto* nodes = impl_->nodes.data();
    const auto* tris = impl_->tris.data();
    const auto* verts = impl_->verts.data();
    const auto* faces = impl_->faces.data();

    const int workers = slimcv::detail::active_workers(n_queries * 64);
    slimcv::detail::partition(n_queries, workers, [&](std::size_t q0, std::size_t q1, std::size_t) {
        std::uint32_t stack[128];
        double box_d2_stack[128];
        for (std::size_t qi = q0; qi < q1; ++qi) {
            const Vec3 p{queries[qi * 3 + 0], queries[qi * 3 + 1], queries[qi * 3 + 2]};
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                continue;
            }

            double best_d2 = std::numeric_limits<double>::infinity();
            Vec3 best_pt{};
            std::int64_t best_tri = -1;
            double best_w0 = 0.0, best_w1 = 0.0, best_w2 = 0.0;

            int sp = 0;
            stack[sp] = 0;
            box_d2_stack[sp] = dist2_point_aabb(nodes[0].box, p);
            ++sp;

            while (sp > 0) {
                --sp;
                const double node_d2 = box_d2_stack[sp];
                if (node_d2 >= best_d2) {
                    continue;
                }
                const BVHNode& node = nodes[stack[sp]];
                if (node.tri_count > 0) {
                    const std::size_t start = node.left_or_first;
                    const std::size_t end = start + node.tri_count;
                    for (std::size_t ti = start; ti < end; ++ti) {
                        const std::int64_t fidx = tris[ti].orig_idx;
                        const std::size_t base = static_cast<std::size_t>(fidx) * 3;
                        const Vec3& v0 = verts[static_cast<std::size_t>(faces[base + 0])];
                        const Vec3& v1 = verts[static_cast<std::size_t>(faces[base + 1])];
                        const Vec3& v2 = verts[static_cast<std::size_t>(faces[base + 2])];
                        double w0 = 0.0, w1 = 0.0, w2 = 0.0;
                        const Vec3 cand = closest_point_triangle(p, v0, v1, v2, w0, w1, w2);
                        const double d2 = norm2(p - cand);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_pt = cand;
                            best_tri = fidx;
                            best_w0 = w0;
                            best_w1 = w1;
                            best_w2 = w2;
                        }
                    }
                } else {
                    const std::uint32_t lc = node.left_or_first;
                    const std::uint32_t rc = node.right_child;
                    const double dl = dist2_point_aabb(nodes[lc].box, p);
                    const double dr = dist2_point_aabb(nodes[rc].box, p);
                    const bool hl = dl < best_d2;
                    const bool hr = dr < best_d2;
                    if (hl && hr) {
                        if (dl < dr) {
                            stack[sp] = rc;
                            box_d2_stack[sp] = dr;
                            ++sp;
                            stack[sp] = lc;
                            box_d2_stack[sp] = dl;
                            ++sp;
                        } else {
                            stack[sp] = lc;
                            box_d2_stack[sp] = dl;
                            ++sp;
                            stack[sp] = rc;
                            box_d2_stack[sp] = dr;
                            ++sp;
                        }
                    } else if (hl) {
                        stack[sp] = lc;
                        box_d2_stack[sp] = dl;
                        ++sp;
                    } else if (hr) {
                        stack[sp] = rc;
                        box_d2_stack[sp] = dr;
                        ++sp;
                    }
                }
            }

            if (best_tri >= 0) {
                res.points[qi * 3 + 0] = best_pt.x;
                res.points[qi * 3 + 1] = best_pt.y;
                res.points[qi * 3 + 2] = best_pt.z;
                res.distances[qi] = std::sqrt(best_d2);
                res.tri_idx[qi] = best_tri;
                res.bary[qi * 3 + 0] = best_w0;
                res.bary[qi * 3 + 1] = best_w1;
                res.bary[qi * 3 + 2] = best_w2;
            }
        }
    });

    return res;
}

std::vector<double> MeshBVH::signed_distance(
    const double* queries,
    std::size_t n_queries) const {
    const ClosestPointResult cp = closest_points(queries, n_queries);
    std::vector<double> sdf = cp.distances;
    if (n_queries == 0 || impl_->nodes.empty()) {
        return sdf;
    }

    impl_->ensure_pseudonormals();
    const auto* faces = impl_->faces.data();
    const auto* face_normals = impl_->face_normals.data();
    const auto* vert_pn = impl_->vert_pseudonormals.data();
    const auto* edge_pn = impl_->face_edge_pseudonormals.data();

    constexpr double kBaryFeatureEps = 1e-11;
    const int workers = slimcv::detail::active_workers(n_queries * 16);
    slimcv::detail::partition(n_queries, workers, [&](std::size_t q0, std::size_t q1, std::size_t) {
        for (std::size_t qi = q0; qi < q1; ++qi) {
            const std::int64_t fidx = cp.tri_idx[qi];
            if (fidx < 0) {
                continue;
            }
            const double dist = cp.distances[qi];
            if (dist == 0.0) {
                sdf[qi] = 0.0;
                continue;
            }

            const std::size_t f = static_cast<std::size_t>(fidx);
            const double w0 = cp.bary[qi * 3 + 0];
            const double w1 = cp.bary[qi * 3 + 1];
            const double w2 = cp.bary[qi * 3 + 2];

            Vec3 n{};
            if (w0 >= 1.0 - kBaryFeatureEps) {
                n = vert_pn[static_cast<std::size_t>(faces[f * 3 + 0])];
            } else if (w1 >= 1.0 - kBaryFeatureEps) {
                n = vert_pn[static_cast<std::size_t>(faces[f * 3 + 1])];
            } else if (w2 >= 1.0 - kBaryFeatureEps) {
                n = vert_pn[static_cast<std::size_t>(faces[f * 3 + 2])];
            } else if (w2 <= kBaryFeatureEps) {
                n = edge_pn[f * 3 + 0];
            } else if (w0 <= kBaryFeatureEps) {
                n = edge_pn[f * 3 + 1];
            } else if (w1 <= kBaryFeatureEps) {
                n = edge_pn[f * 3 + 2];
            } else {
                n = face_normals[f];
            }

            if (!(norm2(n) > 0.0)) {
                n = face_normals[f];
            }

            const Vec3 diff{
                queries[qi * 3 + 0] - cp.points[qi * 3 + 0],
                queries[qi * 3 + 1] - cp.points[qi * 3 + 1],
                queries[qi * 3 + 2] - cp.points[qi * 3 + 2],
            };
            const double s = dot(diff, n);
            sdf[qi] = (s >= 0.0) ? dist : -dist;
        }
    });

    return sdf;
}

// ---------- Mesh Volume & Normals ----------

double mesh_volume(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    double sum6 = 0.0;
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        const Vec3 v0{verts[i0 * 3 + 0], verts[i0 * 3 + 1], verts[i0 * 3 + 2]};
        const Vec3 v1{verts[i1 * 3 + 0], verts[i1 * 3 + 1], verts[i1 * 3 + 2]};
        const Vec3 v2{verts[i2 * 3 + 0], verts[i2 * 3 + 1], verts[i2 * 3 + 2]};
        sum6 += dot(v0, cross(v1, v2));
    }
    return sum6 / 6.0;
}

MeshNormalsResult mesh_normals(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    MeshNormalsResult res;
    res.vertex_normals.assign(n_verts * 3, 0.0);
    res.face_normals.assign(n_faces * 3, 0.0);

    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        const Vec3 v0{verts[i0 * 3 + 0], verts[i0 * 3 + 1], verts[i0 * 3 + 2]};
        const Vec3 v1{verts[i1 * 3 + 0], verts[i1 * 3 + 1], verts[i1 * 3 + 2]};
        const Vec3 v2{verts[i2 * 3 + 0], verts[i2 * 3 + 1], verts[i2 * 3 + 2]};
        const Vec3 raw = cross(v1 - v0, v2 - v0);
        const Vec3 unit = normalize_safe(raw);
        res.face_normals[f * 3 + 0] = unit.x;
        res.face_normals[f * 3 + 1] = unit.y;
        res.face_normals[f * 3 + 2] = unit.z;

        const std::size_t idx3[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            res.vertex_normals[idx3[k] * 3 + 0] += raw.x;
            res.vertex_normals[idx3[k] * 3 + 1] += raw.y;
            res.vertex_normals[idx3[k] * 3 + 2] += raw.z;
        }
    }

    for (std::size_t i = 0; i < n_verts; ++i) {
        const Vec3 vn = normalize_safe({
            res.vertex_normals[i * 3 + 0],
            res.vertex_normals[i * 3 + 1],
            res.vertex_normals[i * 3 + 2],
        });
        res.vertex_normals[i * 3 + 0] = vn.x;
        res.vertex_normals[i * 3 + 1] = vn.y;
        res.vertex_normals[i * 3 + 2] = vn.z;
    }
    return res;
}

// ---------- Garland-Heckbert QEM Decimation ----------

namespace {

struct Quadric {
    // Symmetric 4x4 packed as:
    // 0:00, 1:01, 2:02, 3:03, 4:11, 5:12, 6:13, 7:22, 8:23, 9:33
    double q[10]{};

    void add_plane(double a, double b, double c, double d, double weight) noexcept {
        q[0] += weight * a * a;
        q[1] += weight * a * b;
        q[2] += weight * a * c;
        q[3] += weight * a * d;
        q[4] += weight * b * b;
        q[5] += weight * b * c;
        q[6] += weight * b * d;
        q[7] += weight * c * c;
        q[8] += weight * c * d;
        q[9] += weight * d * d;
    }

    Quadric operator+(const Quadric& o) const noexcept {
        Quadric r;
        for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
        return r;
    }

    Quadric& operator+=(const Quadric& o) noexcept {
        for (int i = 0; i < 10; ++i) q[i] += o.q[i];
        return *this;
    }

    double eval(const Vec3& v) const noexcept {
        const double x = v.x, y = v.y, z = v.z;
        return q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
             + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
             + q[7] * z * z + 2.0 * q[8] * z
             + q[9];
    }
};

bool solve_3x3_sym(const Quadric& Q, Vec3& out) noexcept {
    double a[3][4] = {
        {Q.q[0], Q.q[1], Q.q[2], -Q.q[3]},
        {Q.q[1], Q.q[4], Q.q[5], -Q.q[6]},
        {Q.q[2], Q.q[5], Q.q[7], -Q.q[8]},
    };
    const double scale = std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]);
    if (!(scale > 1e-18)) {
        return false;
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::abs(a[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double val = std::abs(a[r][col]);
            if (val > best) {
                best = val;
                piv = r;
            }
        }
        if (!(best > 1e-12 * scale)) {
            return false;
        }
        if (piv != col) {
            for (int c = 0; c < 4; ++c) std::swap(a[col][c], a[piv][c]);
        }
        const double inv = 1.0 / a[col][col];
        for (int c = col; c < 4; ++c) a[col][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = col; c < 4; ++c) a[r][c] -= f * a[col][c];
        }
    }
    if (!std::isfinite(a[0][3]) || !std::isfinite(a[1][3]) || !std::isfinite(a[2][3])) {
        return false;
    }
    out = {a[0][3], a[1][3], a[2][3]};
    return true;
}

void compute_optimal_collapse(
    const Quadric& qu, const Quadric& qv,
    const Vec3& pu, const Vec3& pv,
    Vec3& out_pos, double& out_err) noexcept {
    const Quadric qsum = qu + qv;
    Vec3 opt;
    if (solve_3x3_sym(qsum, opt)) {
        out_pos = opt;
        out_err = std::max(0.0, qsum.eval(opt));
        return;
    }
    const Vec3 mid = 0.5 * (pu + pv);
    const double eu = std::max(0.0, qsum.eval(pu));
    const double ev = std::max(0.0, qsum.eval(pv));
    const double em = std::max(0.0, qsum.eval(mid));
    if (em <= eu && em <= ev) {
        out_pos = mid;
        out_err = em;
    } else if (eu <= ev) {
        out_pos = pu;
        out_err = eu;
    } else {
        out_pos = pv;
        out_err = ev;
    }
}

struct EdgeHeapItem {
    double cost = 0.0;
    std::size_t u = 0;
    std::size_t v = 0;
    std::uint32_t ver_u = 0;
    std::uint32_t ver_v = 0;

    bool operator>(const EdgeHeapItem& o) const noexcept {
        return cost > o.cost;
    }
};

}  // namespace

MeshData mesh_decimate_qem(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    std::size_t target_faces,
    double boundary_weight) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    if (!std::isfinite(boundary_weight) || boundary_weight < 0.0) {
        throw std::invalid_argument("boundary_weight must be non-negative and finite");
    }

    MeshData out;
    if (n_verts == 0 || n_faces == 0 || target_faces >= n_faces) {
        if (n_verts > 0) out.vertices.assign(verts, verts + n_verts * 3);
        if (n_faces > 0) out.faces.assign(faces, faces + n_faces * 3);
        return out;
    }

    std::vector<Vec3> pos(n_verts);
    for (std::size_t i = 0; i < n_verts; ++i) {
        pos[i] = {verts[i * 3 + 0], verts[i * 3 + 1], verts[i * 3 + 2]};
    }

    std::vector<std::array<std::size_t, 3>> tri(n_faces);
    std::vector<std::vector<std::size_t>> vert_faces(n_verts);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        tri[f] = {i0, i1, i2};
        vert_faces[i0].push_back(f);
        vert_faces[i1].push_back(f);
        vert_faces[i2].push_back(f);
    }

    // Build initial quadrics and detect boundary edges.
    std::vector<Quadric> quadrics(n_verts);
    struct EdgeInfo {
        std::size_t count = 0;
        std::size_t face = 0;
    };
    std::unordered_map<std::uint64_t, EdgeInfo> edge_map;
    edge_map.reserve(n_faces * 2);

    std::vector<Vec3> face_unit_n(n_faces);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const std::size_t i0 = tri[f][0];
        const std::size_t i1 = tri[f][1];
        const std::size_t i2 = tri[f][2];
        const Vec3 raw = cross(pos[i1] - pos[i0], pos[i2] - pos[i0]);
        const double l2 = norm2(raw);
        if (l2 > 0.0) {
            const double area2 = std::sqrt(l2);
            const double inv = 1.0 / area2;
            const Vec3 n{raw.x * inv, raw.y * inv, raw.z * inv};
            face_unit_n[f] = n;
            const double d = -dot(n, pos[i0]);
            const double w = 0.5 * area2;
            quadrics[i0].add_plane(n.x, n.y, n.z, d, w);
            quadrics[i1].add_plane(n.x, n.y, n.z, d, w);
            quadrics[i2].add_plane(n.x, n.y, n.z, d, w);
        }
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = tri[f][static_cast<std::size_t>(k)];
            const std::size_t b = tri[f][static_cast<std::size_t>((k + 1) % 3)];
            if (a == b) continue;
            auto& info = edge_map[pack_edge_u64(a, b)];
            info.count += 1;
            info.face = f;
        }
    }

    if (boundary_weight > 0.0) {
        for (const auto& kv : edge_map) {
            if (kv.second.count != 1) continue;
            const auto a = static_cast<std::size_t>(kv.first >> 32);
            const auto b = static_cast<std::size_t>(kv.first & 0xffffffffULL);
            const Vec3 e = pos[b] - pos[a];
            const double elen2 = norm2(e);
            if (!(elen2 > 0.0)) continue;
            const Vec3& fn = face_unit_n[kv.second.face];
            const Vec3 bn = normalize_safe(cross(fn, e));
            if (norm2(bn) > 0.0) {
                const double bd = -dot(bn, pos[a]);
                const double bw = boundary_weight * elen2;
                quadrics[a].add_plane(bn.x, bn.y, bn.z, bd, bw);
                quadrics[b].add_plane(bn.x, bn.y, bn.z, bd, bw);
            }
        }
    }

    std::vector<std::uint8_t> vert_dead(n_verts, 0);
    std::vector<std::uint8_t> face_dead(n_faces, 0);
    std::vector<std::uint32_t> vert_ver(n_verts, 0);
    std::size_t live_faces = n_faces;

    std::priority_queue<EdgeHeapItem, std::vector<EdgeHeapItem>, std::greater<EdgeHeapItem>> heap;
    for (const auto& kv : edge_map) {
        const auto a = static_cast<std::size_t>(kv.first >> 32);
        const auto b = static_cast<std::size_t>(kv.first & 0xffffffffULL);
        Vec3 opt;
        double err = 0.0;
        compute_optimal_collapse(quadrics[a], quadrics[b], pos[a], pos[b], opt, err);
        heap.push({err, a, b, 0u, 0u});
    }

    auto collect_neighbors = [&](std::size_t v, std::vector<std::size_t>& nbrs) {
        nbrs.clear();
        for (std::size_t f : vert_faces[v]) {
            if (face_dead[f]) continue;
            for (std::size_t c : tri[f]) {
                if (c != v && !vert_dead[c]) {
                    nbrs.push_back(c);
                }
            }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    };

    auto check_collapse_valid = [&](std::size_t u, std::size_t v, const Vec3& new_pos,
                                    std::vector<std::size_t>& nu, std::vector<std::size_t>& nv) -> bool {
        // Link condition: every common neighbor w must belong to a shared face (u, v, w).
        collect_neighbors(u, nu);
        collect_neighbors(v, nv);
        std::size_t shared_faces = 0;
        std::vector<std::size_t> third_verts;
        for (std::size_t f : vert_faces[u]) {
            if (face_dead[f]) continue;
            const auto& t = tri[f];
            if ((t[0] == v || t[1] == v || t[2] == v)) {
                ++shared_faces;
                for (std::size_t c : t) {
                    if (c != u && c != v) third_verts.push_back(c);
                }
            }
        }
        if (shared_faces == 0 || shared_faces > 2) {
            return false;
        }
        std::sort(third_verts.begin(), third_verts.end());

        std::size_t iu = 0, iv = 0;
        while (iu < nu.size() && iv < nv.size()) {
            if (nu[iu] < nv[iv]) {
                ++iu;
            } else if (nv[iv] < nu[iu]) {
                ++iv;
            } else {
                const std::size_t w = nu[iu];
                if (!std::binary_search(third_verts.begin(), third_verts.end(), w)) {
                    return false;
                }
                ++iu;
                ++iv;
            }
        }

        // Normal-flip check on surviving incident faces of u and v.
        auto check_faces_of = [&](std::size_t vert) -> bool {
            for (std::size_t f : vert_faces[vert]) {
                if (face_dead[f]) continue;
                const auto& t = tri[f];
                if ((t[0] == u || t[1] == u || t[2] == u) &&
                    (t[0] == v || t[1] == v || t[2] == v)) {
                    continue;
                }
                const Vec3& p0 = pos[t[0]];
                const Vec3& p1 = pos[t[1]];
                const Vec3& p2 = pos[t[2]];
                const Vec3 old_n = cross(p1 - p0, p2 - p0);
                const double old_l2 = norm2(old_n);
                if (!(old_l2 > 0.0)) continue;

                const Vec3 q0 = (t[0] == u || t[0] == v) ? new_pos : p0;
                const Vec3 q1 = (t[1] == u || t[1] == v) ? new_pos : p1;
                const Vec3 q2 = (t[2] == u || t[2] == v) ? new_pos : p2;
                const Vec3 new_n = cross(q1 - q0, q2 - q0);
                const double new_l2 = norm2(new_n);
                if (!(new_l2 > 1e-24 * old_l2)) {
                    return false;
                }
                if (dot(old_n, new_n) <= 0.0) {
                    return false;
                }
            }
            return true;
        };

        return check_faces_of(u) && check_faces_of(v);
    };

    std::vector<std::size_t> nu_buf, nv_buf, u_nbrs;
    while (live_faces > target_faces && !heap.empty()) {
        const EdgeHeapItem item = heap.top();
        heap.pop();

        const std::size_t u = item.u;
        const std::size_t v = item.v;
        if (vert_dead[u] || vert_dead[v] ||
            item.ver_u != vert_ver[u] || item.ver_v != vert_ver[v]) {
            continue;
        }

        Vec3 opt;
        double err = 0.0;
        compute_optimal_collapse(quadrics[u], quadrics[v], pos[u], pos[v], opt, err);

        if (!check_collapse_valid(u, v, opt, nu_buf, nv_buf)) {
            // Try midpoint fallback if optimal position caused foldover.
            const Vec3 mid = 0.5 * (pos[u] + pos[v]);
            if (!check_collapse_valid(u, v, mid, nu_buf, nv_buf)) {
                continue;
            }
            opt = mid;
        }

        // Collapse v into u.
        pos[u] = opt;
        quadrics[u] += quadrics[v];
        vert_dead[v] = 1;
        ++vert_ver[u];

        for (std::size_t f : vert_faces[u]) {
            if (face_dead[f]) continue;
            const auto& t = tri[f];
            if (t[0] == v || t[1] == v || t[2] == v) {
                face_dead[f] = 1;
                --live_faces;
            }
        }
        for (std::size_t f : vert_faces[v]) {
            if (face_dead[f]) continue;
            auto& t = tri[f];
            for (int k = 0; k < 3; ++k) {
                if (t[static_cast<std::size_t>(k)] == v) {
                    t[static_cast<std::size_t>(k)] = u;
                }
            }
            if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
                face_dead[f] = 1;
                --live_faces;
            } else {
                vert_faces[u].push_back(f);
            }
        }
        vert_faces[v].clear();

        // Compact vert_faces[u] and deduplicate.
        {
            auto& vf = vert_faces[u];
            vf.erase(std::remove_if(vf.begin(), vf.end(),
                                    [&](std::size_t f) { return face_dead[f] != 0; }),
                     vf.end());
            std::sort(vf.begin(), vf.end());
            vf.erase(std::unique(vf.begin(), vf.end()), vf.end());
        }

        collect_neighbors(u, u_nbrs);
        for (std::size_t w : u_nbrs) {
            Vec3 w_opt;
            double w_err = 0.0;
            compute_optimal_collapse(quadrics[u], quadrics[w], pos[u], pos[w], w_opt, w_err);
            heap.push({w_err, std::min(u, w), std::max(u, w),
                       (u < w) ? vert_ver[u] : vert_ver[w],
                       (u < w) ? vert_ver[w] : vert_ver[u]});
        }
    }

    // Compact surviving vertices and faces.
    std::vector<std::int64_t> remap(n_verts, -1);
    for (std::size_t f = 0; f < n_faces; ++f) {
        if (face_dead[f]) continue;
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

// ---------- Taubin Smoothing ----------

std::vector<double> mesh_smooth_taubin(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    int iterations,
    double lam,
    double mu) {
    validate_mesh_inputs(verts, n_verts, faces, n_faces);
    if (iterations < 0) {
        throw std::invalid_argument("iterations must be non-negative");
    }
    if (!std::isfinite(lam) || !std::isfinite(mu)) {
        throw std::invalid_argument("lam and mu must be finite");
    }

    std::vector<double> cur(verts, verts + n_verts * 3);
    if (n_verts == 0 || n_faces == 0 || iterations == 0) {
        return cur;
    }

    std::vector<std::vector<std::size_t>> adj(n_verts);
    for (std::size_t f = 0; f < n_faces; ++f) {
        const auto i0 = static_cast<std::size_t>(faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(faces[f * 3 + 2]);
        if (i0 != i1) { adj[i0].push_back(i1); adj[i1].push_back(i0); }
        if (i1 != i2) { adj[i1].push_back(i2); adj[i2].push_back(i1); }
        if (i2 != i0) { adj[i2].push_back(i0); adj[i0].push_back(i2); }
    }
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }

    std::vector<double> next(n_verts * 3);
    auto step_pass = [&](double factor) {
        for (std::size_t i = 0; i < n_verts; ++i) {
            const auto& nbrs = adj[i];
            const double px = cur[i * 3 + 0];
            const double py = cur[i * 3 + 1];
            const double pz = cur[i * 3 + 2];
            if (nbrs.empty()) {
                next[i * 3 + 0] = px;
                next[i * 3 + 1] = py;
                next[i * 3 + 2] = pz;
                continue;
            }
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (std::size_t j : nbrs) {
                sx += cur[j * 3 + 0] - px;
                sy += cur[j * 3 + 1] - py;
                sz += cur[j * 3 + 2] - pz;
            }
            const double scale = factor / static_cast<double>(nbrs.size());
            next[i * 3 + 0] = px + scale * sx;
            next[i * 3 + 1] = py + scale * sy;
            next[i * 3 + 2] = pz + scale * sz;
        }
        cur.swap(next);
    };

    for (int it = 0; it < iterations; ++it) {
        step_pass(lam);
        step_pass(mu);
    }
    return cur;
}

}  // namespace slimcv::vision3d
