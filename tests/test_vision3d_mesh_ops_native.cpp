#include "slimcv/runtime.hpp"
#include "slimcv/vision3d_mesh.hpp"
#include "slimcv/vision3d_mesh_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_mesh_ops_native failed: " + msg);
    }
}

void check_close(double a, double b, double tol, const std::string& msg) {
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            "test_vision3d_mesh_ops_native failed: " + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) +
            ", diff=" + std::to_string(std::abs(a - b)) + ")");
    }
}

struct SimpleMesh {
    std::vector<double> verts;
    std::vector<std::int64_t> faces;
};

SimpleMesh make_unit_cube() {
    SimpleMesh m;
    m.verts = {
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        1.0, 0.0, 1.0,
        1.0, 1.0, 1.0,
        0.0, 1.0, 1.0,
    };
    m.faces = {
        0, 2, 1, 0, 3, 2,  // z=0 (-Z)
        4, 5, 6, 4, 6, 7,  // z=1 (+Z)
        0, 1, 5, 0, 5, 4,  // y=0 (-Y)
        2, 3, 7, 2, 7, 6,  // y=1 (+Y)
        0, 4, 7, 0, 7, 3,  // x=0 (-X)
        1, 2, 6, 1, 6, 5,  // x=1 (+X)
    };
    return m;
}

SimpleMesh make_icosphere(int subdivisions, double radius) {
    const double t = (1.0 + std::sqrt(5.0)) * 0.5;
    std::vector<double> verts = {
        -1,  t,  0,   1,  t,  0,  -1, -t,  0,   1, -t,  0,
         0, -1,  t,   0,  1,  t,   0, -1, -t,   0,  1, -t,
         t,  0, -1,   t,  0,  1,  -t,  0, -1,  -t,  0,  1,
    };
    for (std::size_t i = 0; i < verts.size(); i += 3) {
        const double l = std::sqrt(verts[i] * verts[i] + verts[i + 1] * verts[i + 1] + verts[i + 2] * verts[i + 2]);
        verts[i] /= l;
        verts[i + 1] /= l;
        verts[i + 2] /= l;
    }
    std::vector<std::int64_t> faces = {
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
    };

    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> mid_cache;
        auto get_mid = [&](std::int64_t a, std::int64_t b) -> std::int64_t {
            if (a > b) std::swap(a, b);
            auto key = std::make_pair(a, b);
            auto it = mid_cache.find(key);
            if (it != mid_cache.end()) return it->second;
            const double mx = 0.5 * (verts[static_cast<std::size_t>(a) * 3 + 0] + verts[static_cast<std::size_t>(b) * 3 + 0]);
            const double my = 0.5 * (verts[static_cast<std::size_t>(a) * 3 + 1] + verts[static_cast<std::size_t>(b) * 3 + 1]);
            const double mz = 0.5 * (verts[static_cast<std::size_t>(a) * 3 + 2] + verts[static_cast<std::size_t>(b) * 3 + 2]);
            const double l = std::sqrt(mx * mx + my * my + mz * mz);
            const auto idx = static_cast<std::int64_t>(verts.size() / 3);
            verts.push_back(mx / l);
            verts.push_back(my / l);
            verts.push_back(mz / l);
            mid_cache[key] = idx;
            return idx;
        };
        std::vector<std::int64_t> next_faces;
        next_faces.reserve(faces.size() * 4);
        for (std::size_t f = 0; f < faces.size(); f += 3) {
            const std::int64_t v0 = faces[f + 0];
            const std::int64_t v1 = faces[f + 1];
            const std::int64_t v2 = faces[f + 2];
            const std::int64_t a = get_mid(v0, v1);
            const std::int64_t b = get_mid(v1, v2);
            const std::int64_t c = get_mid(v2, v0);
            next_faces.insert(next_faces.end(), {v0, a, c, v1, b, a, v2, c, b, a, b, c});
        }
        faces.swap(next_faces);
    }
    for (double& v : verts) v *= radius;
    return {std::move(verts), std::move(faces)};
}

SimpleMesh make_planar_grid(int nx, int ny, double lx, double ly) {
    SimpleMesh m;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            m.verts.push_back(lx * static_cast<double>(x) / static_cast<double>(nx - 1));
            m.verts.push_back(ly * static_cast<double>(y) / static_cast<double>(ny - 1));
            m.verts.push_back(0.0);
        }
    }
    for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
            const std::int64_t i0 = y * nx + x;
            const std::int64_t i1 = i0 + 1;
            const std::int64_t i2 = i0 + nx;
            const std::int64_t i3 = i2 + 1;
            m.faces.insert(m.faces.end(), {i0, i1, i3, i0, i3, i2});
        }
    }
    return m;
}

std::size_t count_boundary_edges(std::size_t /*nv*/, const std::vector<std::int64_t>& faces) {
    std::map<std::pair<std::int64_t, std::int64_t>, int> ec;
    for (std::size_t f = 0; f < faces.size(); f += 3) {
        for (int k = 0; k < 3; ++k) {
            std::int64_t a = faces[f + static_cast<std::size_t>(k)];
            std::int64_t b = faces[f + static_cast<std::size_t>((k + 1) % 3)];
            if (a > b) std::swap(a, b);
            ec[{a, b}] += 1;
        }
    }
    std::size_t bnd = 0;
    for (const auto& kv : ec) {
        if (kv.second == 1) ++bnd;
    }
    return bnd;
}

void test_bvh_closest_points_and_sdf() {
    const auto cube = make_unit_cube();
    v3d::MeshBVH cube_bvh(cube.verts.data(), 8, cube.faces.data(), 12);

    // Queries covering interior, on-surface, face-outside, edge-outside, vertex-outside.
    const std::vector<double> queries = {
        0.5, 0.5, 0.5,      // deep inside -> -0.5
        0.2, 0.3, 0.05,     // inside near -Z face -> -0.05
        0.0, 0.5, 0.5,      // on face -> 0.0
        1.5, 0.5, 0.5,      // outside +X face -> +0.5
        1.3, 1.4, 0.5,      // closest to edge (1,1,z) -> +0.5
        -0.3, -0.4, -0.0,   // closest to edge (0,0,z) -> +0.5
        2.0, 3.0, 3.0,      // closest to vertex (1,1,1) -> sqrt(1 + 4 + 4) = +3.0
        0.95, 0.95, 0.95,   // inside near corner -> -0.05
    };
    const std::vector<double> expected_sdf = {
        -0.5, -0.05, 0.0, 0.5, 0.5, 0.5, 3.0, -0.05,
    };

    slimcv::set_num_threads(1);
    const auto cp1 = cube_bvh.closest_points(queries.data(), 8);
    const auto sdf1 = cube_bvh.signed_distance(queries.data(), 8);
#ifdef _OPENMP
    slimcv::set_num_threads(4);
    const auto cp4 = cube_bvh.closest_points(queries.data(), 8);
    const auto sdf4 = cube_bvh.signed_distance(queries.data(), 8);
    slimcv::set_num_threads(1);
#else
    const auto& cp4 = cp1;
    const auto& sdf4 = sdf1;
#endif

    for (std::size_t i = 0; i < 8; ++i) {
        check_close(cp1.distances[i], std::abs(expected_sdf[i]), 1e-12, "cube closest dist");
        check_close(sdf1[i], expected_sdf[i], 1e-12, "cube sdf");
        check_close(sdf4[i], sdf1[i], 1e-14, "cube sdf thread parity");
        check_close(cp4.distances[i], cp1.distances[i], 1e-14, "cube cp thread parity");
        check_close(cp1.bary[i * 3 + 0] + cp1.bary[i * 3 + 1] + cp1.bary[i * 3 + 2], 1.0, 1e-12, "bary sum");
    }

    // Check closest point coordinates for vertex and edge queries.
    check_close(cp1.points[6 * 3 + 0], 1.0, 1e-12, "vertex cp x");
    check_close(cp1.points[6 * 3 + 1], 1.0, 1e-12, "vertex cp y");
    check_close(cp1.points[6 * 3 + 2], 1.0, 1e-12, "vertex cp z");

    // Sphere SDF test
    const auto sphere = make_icosphere(3, 1.5);
    v3d::MeshBVH sph_bvh(
        sphere.verts.data(), sphere.verts.size() / 3,
        sphere.faces.data(), sphere.faces.size() / 3);
    const std::vector<double> sq = {
        0.0, 0.0, 0.0,      // inside -> ~ -1.5
        0.5, -0.4, 0.3,     // inside -> < 0
        2.0, 0.0, 0.0,      // outside -> ~ +0.5
        -1.2, 1.3, -1.4,    // outside -> > 0
    };
    const auto ssdf = sph_bvh.signed_distance(sq.data(), 4);
    check(ssdf[0] < -1.45 && ssdf[0] > -1.55, "sphere center sdf");
    check(ssdf[1] < 0.0, "sphere interior sdf < 0");
    check_close(ssdf[2], 0.5, 0.02, "sphere exterior sdf");
    check(ssdf[3] > 0.0, "sphere exterior sdf > 0");
}

void test_geodesic_heat_method() {
    // 1. Planar grid [0,1]^2 (15x15) from center vertex (7,7).
    const auto grid = make_planar_grid(15, 15, 1.0, 1.0);
    const std::size_t nv = grid.verts.size() / 3;
    const std::size_t nf = grid.faces.size() / 3;
    const std::int64_t src = 7 * 15 + 7;
    const auto dist = v3d::mesh_geodesic_distance(
        grid.verts.data(), nv, grid.faces.data(), nf, &src, 1, 1.0);
    check(dist.size() == nv, "geodesic size");
    check_close(dist[static_cast<std::size_t>(src)], 0.0, 1e-12, "source geodesic == 0");

    double max_err = 0.0;
    for (std::size_t v = 0; v < nv; ++v) {
        const double dx = grid.verts[v * 3 + 0] - 0.5;
        const double dy = grid.verts[v * 3 + 1] - 0.5;
        const double exact = std::sqrt(dx * dx + dy * dy);
        max_err = std::max(max_err, std::abs(dist[v] - exact));
    }
    check(max_err < 0.06, "planar heat geodesic close to Euclidean");

    // 2. Unit icosphere great-circle distance.
    const auto sph = make_icosphere(3, 1.0);
    const std::size_t snv = sph.verts.size() / 3;
    const std::size_t snf = sph.faces.size() / 3;
    const std::int64_t s_src = 0;
    const auto sdist = v3d::mesh_geodesic_distance(
        sph.verts.data(), snv, sph.faces.data(), snf, &s_src, 1, 1.0);
    check_close(sdist[0], 0.0, 1e-12, "sphere source == 0");

    double mean_err = 0.0;
    const double sx = sph.verts[0], sy = sph.verts[1], sz = sph.verts[2];
    for (std::size_t v = 0; v < snv; ++v) {
        const double dp = std::clamp(
            sx * sph.verts[v * 3 + 0] + sy * sph.verts[v * 3 + 1] + sz * sph.verts[v * 3 + 2],
            -1.0, 1.0);
        const double exact = std::acos(dp);
        mean_err += std::abs(sdist[v] - exact);
    }
    mean_err /= static_cast<double>(snv);
    check(mean_err < 0.05, "sphere heat geodesic close to great-circle distance");
}

void test_remesh_isotropic() {
    const auto sph = make_icosphere(1, 1.0);
    const double target_L = 0.25;
    const auto remeshed = v3d::mesh_remesh_isotropic(
        sph.verts.data(), sph.verts.size() / 3,
        sph.faces.data(), sph.faces.size() / 3,
        target_L, 5, true);

    const std::size_t nv = remeshed.vertices.size() / 3;
    const std::size_t nf = remeshed.faces.size() / 3;
    check(nv > sph.verts.size() / 3 && nf > sph.faces.size() / 3, "remesh refined coarse sphere");
    check(count_boundary_edges(nv, remeshed.faces) == 0, "remeshed sphere remains closed");

    // Remeshed vertices lie directly on the original piecewise-linear surface.
    v3d::MeshBVH orig_bvh(
        sph.verts.data(), sph.verts.size() / 3,
        sph.faces.data(), sph.faces.size() / 3);
    const auto cp = orig_bvh.closest_points(remeshed.vertices.data(), nv);
    double max_surf_err = 0.0;
    for (double d : cp.distances) {
        max_surf_err = std::max(max_surf_err, d);
    }
    check(max_surf_err < 1e-10, "remeshed vertices stay on original mesh surface");

    // On a finer sphere (subdivisions=2), vertices also stay close to unit radius.
    const auto sph2 = make_icosphere(2, 1.0);
    const auto remeshed2 = v3d::mesh_remesh_isotropic(
        sph2.verts.data(), sph2.verts.size() / 3,
        sph2.faces.data(), sph2.faces.size() / 3,
        0.18, 5, true);
    const std::size_t nv2 = remeshed2.vertices.size() / 3;
    double mean_r_err = 0.0;
    for (std::size_t v = 0; v < nv2; ++v) {
        const double x = remeshed2.vertices[v * 3 + 0];
        const double y = remeshed2.vertices[v * 3 + 1];
        const double z = remeshed2.vertices[v * 3 + 2];
        mean_r_err += std::abs(std::sqrt(x * x + y * y + z * z) - 1.0);
    }
    mean_r_err /= static_cast<double>(nv2);
    check(mean_r_err < 0.02, "remeshed vertices stay close to unit sphere");

    double edge_sum = 0.0;
    std::size_t edge_cnt = 0;
    std::size_t in_band = 0;
    for (std::size_t f = 0; f < nf; ++f) {
        for (int k = 0; k < 3; ++k) {
            const auto a = static_cast<std::size_t>(remeshed.faces[f * 3 + static_cast<std::size_t>(k)]);
            const auto b = static_cast<std::size_t>(remeshed.faces[f * 3 + static_cast<std::size_t>((k + 1) % 3)]);
            const double dx = remeshed.vertices[b * 3 + 0] - remeshed.vertices[a * 3 + 0];
            const double dy = remeshed.vertices[b * 3 + 1] - remeshed.vertices[a * 3 + 1];
            const double dz = remeshed.vertices[b * 3 + 2] - remeshed.vertices[a * 3 + 2];
            const double el = std::sqrt(dx * dx + dy * dy + dz * dz);
            edge_sum += el;
            ++edge_cnt;
            if (el >= 0.65 * target_L && el <= 1.5 * target_L) {
                ++in_band;
            }
        }
    }
    const double mean_e = edge_sum / static_cast<double>(edge_cnt);
    check(mean_e > 0.75 * target_L && mean_e < 1.3 * target_L, "mean edge length converges near target");
    check(static_cast<double>(in_band) / static_cast<double>(edge_cnt) > 0.85, "edge lengths uniform");
}

void test_fill_holes() {
    // 1. Punctured unit cube (remove 2 faces forming a 4-edge hole).
    auto cube = make_unit_cube();
    std::vector<std::int64_t> punctured_faces(cube.faces.begin() + 6, cube.faces.end());  // drop z=0 face (2 tris)
    check(count_boundary_edges(8, punctured_faces) == 4, "punctured cube has 4 boundary edges");

    const auto filled_cube = v3d::mesh_fill_holes(
        cube.verts.data(), 8, punctured_faces.data(), punctured_faces.size() / 3, 64);
    check(count_boundary_edges(filled_cube.vertices.size() / 3, filled_cube.faces) == 0,
          "filled cube is watertight");
    const double vol = v3d::mesh_volume(
        filled_cube.vertices.data(), filled_cube.vertices.size() / 3,
        filled_cube.faces.data(), filled_cube.faces.size() / 3);
    check_close(vol, 1.0, 1e-10, "filled cube preserves exact volume");

    // 2. Punctured icosphere (remove 1-ring of vertex 0 -> 5- or 6-edge boundary loop).
    const auto sph = make_icosphere(2, 1.0);
    std::vector<std::int64_t> sph_hole_faces;
    for (std::size_t f = 0; f < sph.faces.size(); f += 3) {
        if (sph.faces[f] == 0 || sph.faces[f + 1] == 0 || sph.faces[f + 2] == 0) continue;
        sph_hole_faces.push_back(sph.faces[f + 0]);
        sph_hole_faces.push_back(sph.faces[f + 1]);
        sph_hole_faces.push_back(sph.faces[f + 2]);
    }
    const std::size_t bnd_before = count_boundary_edges(sph.verts.size() / 3, sph_hole_faces);
    check(bnd_before >= 5, "punctured sphere has >= 5 boundary edges");

    // max_boundary_edges = 4 should leave hole open.
    const auto unfilled = v3d::mesh_fill_holes(
        sph.verts.data(), sph.verts.size() / 3,
        sph_hole_faces.data(), sph_hole_faces.size() / 3, 4);
    check(count_boundary_edges(unfilled.vertices.size() / 3, unfilled.faces) == bnd_before,
          "max_boundary_edges respects threshold");

    const auto filled_sph = v3d::mesh_fill_holes(
        sph.verts.data(), sph.verts.size() / 3,
        sph_hole_faces.data(), sph_hole_faces.size() / 3, 64);
    check(count_boundary_edges(filled_sph.vertices.size() / 3, filled_sph.faces) == 0,
          "filled sphere is watertight");
}

void test_parameterize_lscm() {
    // 1. Tilted 3D planar grid (conformal map must preserve triangle angles with near-zero distortion).
    auto grid = make_planar_grid(6, 5, 2.0, 1.5);
    const std::size_t nv = grid.verts.size() / 3;
    const std::size_t nf = grid.faces.size() / 3;
    // Rotate in 3D: (x, y, 0) -> (0.8*x - 0.6*0, 0.6*x, y) + translation
    for (std::size_t v = 0; v < nv; ++v) {
        const double x = grid.verts[v * 3 + 0];
        const double y = grid.verts[v * 3 + 1];
        grid.verts[v * 3 + 0] = 0.8 * x + 1.0;
        grid.verts[v * 3 + 1] = 0.6 * x - 2.0;
        grid.verts[v * 3 + 2] = y + 0.5;
    }

    const auto uv = v3d::mesh_parameterize_lscm(grid.verts.data(), nv, grid.faces.data(), nf);
    check(uv.size() == nv * 2, "lscm uv size");

    // Check triangle angle preservation in UV vs 3D.
    double max_cos_diff = 0.0;
    for (std::size_t f = 0; f < nf; ++f) {
        const auto i0 = static_cast<std::size_t>(grid.faces[f * 3 + 0]);
        const auto i1 = static_cast<std::size_t>(grid.faces[f * 3 + 1]);
        const auto i2 = static_cast<std::size_t>(grid.faces[f * 3 + 2]);
        const std::size_t idx[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = idx[k];
            const std::size_t b = idx[(k + 1) % 3];
            const std::size_t c = idx[(k + 2) % 3];
            const double p_ab[3] = {
                grid.verts[b * 3 + 0] - grid.verts[a * 3 + 0],
                grid.verts[b * 3 + 1] - grid.verts[a * 3 + 1],
                grid.verts[b * 3 + 2] - grid.verts[a * 3 + 2],
            };
            const double p_ac[3] = {
                grid.verts[c * 3 + 0] - grid.verts[a * 3 + 0],
                grid.verts[c * 3 + 1] - grid.verts[a * 3 + 1],
                grid.verts[c * 3 + 2] - grid.verts[a * 3 + 2],
            };
            const double cos3 =
                (p_ab[0] * p_ac[0] + p_ab[1] * p_ac[1] + p_ab[2] * p_ac[2]) /
                (std::sqrt(p_ab[0]*p_ab[0] + p_ab[1]*p_ab[1] + p_ab[2]*p_ab[2]) *
                 std::sqrt(p_ac[0]*p_ac[0] + p_ac[1]*p_ac[1] + p_ac[2]*p_ac[2]));

            const double u_ab[2] = {uv[b * 2 + 0] - uv[a * 2 + 0], uv[b * 2 + 1] - uv[a * 2 + 1]};
            const double u_ac[2] = {uv[c * 2 + 0] - uv[a * 2 + 0], uv[c * 2 + 1] - uv[a * 2 + 1]};
            const double cos2 =
                (u_ab[0] * u_ac[0] + u_ab[1] * u_ac[1]) /
                (std::sqrt(u_ab[0]*u_ab[0] + u_ab[1]*u_ab[1]) *
                 std::sqrt(u_ac[0]*u_ac[0] + u_ac[1]*u_ac[1]));
            max_cos_diff = std::max(max_cos_diff, std::abs(cos3 - cos2));
        }
    }
    check(max_cos_diff < 1e-10, "lscm preserves planar angles exactly");

    // 2. Open hemisphere (z > -0.1 of icosphere(2)).
    const auto sph = make_icosphere(2, 1.0);
    std::vector<double> h_verts;
    std::vector<std::int64_t> h_faces;
    std::vector<std::int64_t> remap(sph.verts.size() / 3, -1);
    for (std::size_t f = 0; f < sph.faces.size(); f += 3) {
        const auto i0 = static_cast<std::size_t>(sph.faces[f + 0]);
        const auto i1 = static_cast<std::size_t>(sph.faces[f + 1]);
        const auto i2 = static_cast<std::size_t>(sph.faces[f + 2]);
        const double zc = (sph.verts[i0 * 3 + 2] + sph.verts[i1 * 3 + 2] + sph.verts[i2 * 3 + 2]) / 3.0;
        if (zc > 0.0) {
            const std::size_t tri3[3] = {i0, i1, i2};
            for (int k = 0; k < 3; ++k) {
                if (remap[tri3[k]] < 0) {
                    remap[tri3[k]] = static_cast<std::int64_t>(h_verts.size() / 3);
                    h_verts.push_back(sph.verts[tri3[k] * 3 + 0]);
                    h_verts.push_back(sph.verts[tri3[k] * 3 + 1]);
                    h_verts.push_back(sph.verts[tri3[k] * 3 + 2]);
                }
                h_faces.push_back(remap[tri3[k]]);
            }
        }
    }
    const std::size_t hnv = h_verts.size() / 3;
    const std::size_t hnf = h_faces.size() / 3;
    const auto huv = v3d::mesh_parameterize_lscm(h_verts.data(), hnv, h_faces.data(), hnf);
    check(huv.size() == hnv * 2, "hemisphere lscm size");
    for (double val : huv) {
        check(std::isfinite(val), "hemisphere lscm finite");
    }
    int pos_area_tris = 0;
    for (std::size_t f = 0; f < hnf; ++f) {
        const auto a = static_cast<std::size_t>(h_faces[f * 3 + 0]);
        const auto b = static_cast<std::size_t>(h_faces[f * 3 + 1]);
        const auto c = static_cast<std::size_t>(h_faces[f * 3 + 2]);
        const double det =
            (huv[b * 2 + 0] - huv[a * 2 + 0]) * (huv[c * 2 + 1] - huv[a * 2 + 1]) -
            (huv[c * 2 + 0] - huv[a * 2 + 0]) * (huv[b * 2 + 1] - huv[a * 2 + 1]);
        if (det > 0.0) ++pos_area_tris;
    }
    check(static_cast<std::size_t>(pos_area_tris) == hnf, "hemisphere lscm has zero inverted UV triangles");
}

}  // namespace

int main() {
    try {
        std::cout << "Running test_bvh_closest_points_and_sdf...\n" << std::flush;
        test_bvh_closest_points_and_sdf();
        std::cout << "Running test_geodesic_heat_method...\n" << std::flush;
        test_geodesic_heat_method();
        std::cout << "Running test_remesh_isotropic...\n" << std::flush;
        test_remesh_isotropic();
        std::cout << "Running test_fill_holes...\n" << std::flush;
        test_fill_holes();
        std::cout << "Running test_parameterize_lscm...\n" << std::flush;
        test_parameterize_lscm();
        std::cout << "test_vision3d_mesh_ops_native: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
