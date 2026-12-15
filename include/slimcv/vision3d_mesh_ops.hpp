#pragma once

#include "slimcv/vision3d_mesh.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::vision3d {

// Crane, Weischedel, Wardetzky Heat Method for single- or multi-source geodesic distances.
std::vector<double> mesh_geodesic_distance(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const std::int64_t* source_vertices,
    std::size_t n_sources,
    double time_scale = 1.0);

// Botsch-Kobbelt incremental isotropic remeshing (split, collapse, flip, tangential smooth, project).
MeshData mesh_remesh_isotropic(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    double target_edge_length,
    int iterations = 5,
    bool project_to_surface = true);

// Liepa minimum-weight (dihedral + area) DP hole triangulation with smooth interior fairing.
MeshData mesh_fill_holes(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    std::size_t max_boundary_edges = 64);

// Levy et al. Least Squares Conformal Maps (LSCM) UV parameterization (returns V * 2 row-major).
std::vector<double> mesh_parameterize_lscm(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces);

}  // namespace slimcv::vision3d
