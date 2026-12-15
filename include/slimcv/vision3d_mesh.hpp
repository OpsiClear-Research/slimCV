#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace slimcv::vision3d {

struct RayIntersectionResult {
    std::vector<std::uint8_t> hit;      // N (0 or 1)
    std::vector<double> t;              // N (+inf on miss)
    std::vector<std::int64_t> tri_idx;  // N (-1 on miss)
    std::vector<double> bary;           // N * 3 row-major ((1-u-v, u, v), zeros on miss)
};

struct ClosestPointResult {
    std::vector<double> points;         // N * 3 row-major
    std::vector<double> distances;      // N (+inf if mesh has no faces)
    std::vector<std::int64_t> tri_idx;  // N (-1 if mesh has no faces)
    std::vector<double> bary;           // N * 3 row-major ((w0, w1, w2))
};

struct MeshNormalsResult {
    std::vector<double> vertex_normals;  // n_verts * 3 row-major
    std::vector<double> face_normals;    // n_faces * 3 row-major
};

struct MeshData {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
};

// SAH-binned 3D triangle mesh BVH with Möller-Trumbore ray-triangle intersection.
class MeshBVH {
public:
    MeshBVH(
        const double* verts,
        std::size_t n_verts,
        const std::int64_t* faces,
        std::size_t n_faces);
    ~MeshBVH();

    MeshBVH(MeshBVH&&) noexcept;
    MeshBVH& operator=(MeshBVH&&) noexcept;
    MeshBVH(const MeshBVH&) = delete;
    MeshBVH& operator=(const MeshBVH&) = delete;

    RayIntersectionResult intersect_rays(
        const double* origins,
        const double* directions,
        std::size_t n_rays) const;

    ClosestPointResult closest_points(
        const double* queries,
        std::size_t n_queries) const;

    std::vector<double> signed_distance(
        const double* queries,
        std::size_t n_queries) const;

    std::size_t num_vertices() const noexcept;
    std::size_t num_faces() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Signed tetrahedral divergence volume: (1/6) * sum_f v0 . (v1 x v2).
double mesh_volume(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces);

// Area-weighted vertex normals and unit face normals.
MeshNormalsResult mesh_normals(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces);

// Garland-Heckbert Quadric Error Metric (QEM) iterative edge-collapse decimation.
MeshData mesh_decimate_qem(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    std::size_t target_faces,
    double boundary_weight = 10.0);

// Taubin (lambda | mu) shrinkage-free Laplacian smoothing.
std::vector<double> mesh_smooth_taubin(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    int iterations = 10,
    double lam = 0.5,
    double mu = -0.53);

}  // namespace slimcv::vision3d
