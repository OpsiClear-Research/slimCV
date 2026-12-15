#include "slimcv/runtime.hpp"
#include "slimcv/vision3d_io.hpp"
#include "slimcv/vision3d_mesh.hpp"
#include "slimcv/vision3d_tsdf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_mesh_native failed: " + msg);
    }
}

void check_close(double a, double b, double tol, const std::string& msg) {
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            "test_vision3d_mesh_native failed: " + msg +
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

void test_volume_and_normals() {
    const auto cube = make_unit_cube();
    const double vol = v3d::mesh_volume(cube.verts.data(), 8, cube.faces.data(), 12);
    check_close(vol, 1.0, 1e-12, "unit cube volume");

    const auto nrm = v3d::mesh_normals(cube.verts.data(), 8, cube.faces.data(), 12);
    check(nrm.face_normals.size() == 12 * 3, "cube face normals size");
    check(nrm.vertex_normals.size() == 8 * 3, "cube vertex normals size");
    for (std::size_t i = 0; i < 12; ++i) {
        const double l = std::sqrt(
            nrm.face_normals[i * 3 + 0] * nrm.face_normals[i * 3 + 0] +
            nrm.face_normals[i * 3 + 1] * nrm.face_normals[i * 3 + 1] +
            nrm.face_normals[i * 3 + 2] * nrm.face_normals[i * 3 + 2]);
        check_close(l, 1.0, 1e-12, "cube face normal unit");
    }
    check_close(nrm.face_normals[2], -1.0, 1e-12, "cube -Z face normal");
    check_close(nrm.face_normals[2 * 3 + 2], 1.0, 1e-12, "cube +Z face normal");

    const auto sphere = make_icosphere(3, 1.5);
    const double sv = v3d::mesh_volume(sphere.verts.data(), sphere.verts.size() / 3,
                                       sphere.faces.data(), sphere.faces.size() / 3);
    const double expected_sv = (4.0 / 3.0) * 3.14159265358979323846 * 1.5 * 1.5 * 1.5;
    check(std::abs(sv - expected_sv) / expected_sv < 0.02, "icosphere volume accuracy");
}

void test_mesh_bvh() {
    const auto sphere = make_icosphere(2, 1.0);
    const std::size_t nv = sphere.verts.size() / 3;
    const std::size_t nf = sphere.faces.size() / 3;
    v3d::MeshBVH bvh(sphere.verts.data(), nv, sphere.faces.data(), nf);
    check(bvh.num_vertices() == nv && bvh.num_faces() == nf, "bvh counts");

    // Cast rays from z = -3 toward origin (+Z), plus one off-axis miss ray.
    const std::vector<double> origins = {
        0.0, 0.0, -3.0,
        0.3, -0.2, -3.0,
        2.5, 2.5, -3.0,
        0.0, 0.0, 0.0,
    };
    const std::vector<double> dirs = {
        0.0, 0.0, 1.0,
        0.0, 0.0, 2.0,   // non-unit direction!
        0.0, 0.0, 1.0,
        1.0, 0.0, 0.0,
    };

    slimcv::set_num_threads(1);
    const auto r1 = bvh.intersect_rays(origins.data(), dirs.data(), 4);
#ifdef _OPENMP
    // Exceed the parallel work threshold and leave an uneven final partition.
    constexpr std::size_t ray_count = 4099;
    std::vector<double> many_origins(3 * ray_count), many_dirs(3 * ray_count);
    for (std::size_t i = 0; i < 3 * ray_count; ++i) {
        many_origins[i] = origins[i % origins.size()];
        many_dirs[i] = dirs[i % dirs.size()];
    }
    slimcv::set_num_threads(4);
    const auto r4 = bvh.intersect_rays(many_origins.data(), many_dirs.data(), ray_count);
    slimcv::set_num_threads(1);
    for (std::size_t i = 0; i < ray_count; ++i) {
        const auto j = i % 4;
        check(r1.hit[j] == r4.hit[i] && r1.tri_idx[j] == r4.tri_idx[i], "bvh thread parity");
        if (r1.hit[j]) check_close(r1.t[j], r4.t[i], 1e-14, "bvh thread parity t");
    }
#endif

    check(r1.hit[0] == 1 && r1.hit[1] == 1 && r1.hit[2] == 0 && r1.hit[3] == 1, "bvh hit pattern");
    check(r1.tri_idx[2] == -1, "bvh miss tri_idx == -1");
    check(std::isinf(r1.t[2]), "bvh miss t == inf");
    check_close(r1.t[0], 2.0, 0.05, "bvh ray 0 front surface t");
    check_close(r1.t[1] * 2.0, 3.0 - std::sqrt(1.0 - 0.09 - 0.04), 0.05, "bvh ray 1 unnormalized dir t");

    for (std::size_t i = 0; i < 4; ++i) {
        if (r1.hit[i]) {
            const auto fi = static_cast<std::size_t>(r1.tri_idx[i]);
            const double w0 = r1.bary[i * 3 + 0];
            const double w1 = r1.bary[i * 3 + 1];
            const double w2 = r1.bary[i * 3 + 2];
            check_close(w0 + w1 + w2, 1.0, 1e-12, "bvh bary sum == 1");
            for (int d = 0; d < 3; ++d) {
                const double p_ray = origins[i * 3 + d] + r1.t[i] * dirs[i * 3 + d];
                const double p_bary =
                    w0 * sphere.verts[static_cast<std::size_t>(sphere.faces[fi * 3 + 0]) * 3 + d] +
                    w1 * sphere.verts[static_cast<std::size_t>(sphere.faces[fi * 3 + 1]) * 3 + d] +
                    w2 * sphere.verts[static_cast<std::size_t>(sphere.faces[fi * 3 + 2]) * 3 + d];
                check_close(p_ray, p_bary, 1e-12, "bvh barycentric reconstruction");
            }
        }
    }
}

void test_decimate_and_smooth() {
    const auto sphere = make_icosphere(2, 1.0);
    const std::size_t nv = sphere.verts.size() / 3;
    const std::size_t nf = sphere.faces.size() / 3;  // 320 faces
    const double vol_orig = v3d::mesh_volume(sphere.verts.data(), nv, sphere.faces.data(), nf);

    const auto dec = v3d::mesh_decimate_qem(sphere.verts.data(), nv, sphere.faces.data(), nf, 80, 10.0);
    const std::size_t dec_nv = dec.vertices.size() / 3;
    const std::size_t dec_nf = dec.faces.size() / 3;
    check(dec_nf == 80, "qem decimate reached target_faces == 80");
    const double vol_dec = v3d::mesh_volume(dec.vertices.data(), dec_nv, dec.faces.data(), dec_nf);
    check(std::abs(vol_dec - vol_orig) / vol_orig < 0.15, "qem decimate preserves volume");

    // Open planar grid boundary preservation test.
    std::vector<double> g_verts;
    std::vector<std::int64_t> g_faces;
    const int n = 5;
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            g_verts.push_back(static_cast<double>(x));
            g_verts.push_back(static_cast<double>(y));
            g_verts.push_back(0.0);
        }
    }
    for (int y = 0; y < n - 1; ++y) {
        for (int x = 0; x < n - 1; ++x) {
            const std::int64_t i0 = y * n + x;
            const std::int64_t i1 = i0 + 1;
            const std::int64_t i2 = i0 + n;
            const std::int64_t i3 = i2 + 1;
            g_faces.insert(g_faces.end(), {i0, i1, i3, i0, i3, i2});
        }
    }
    const auto g_dec = v3d::mesh_decimate_qem(g_verts.data(), g_verts.size() / 3,
                                              g_faces.data(), g_faces.size() / 3, 12, 10.0);
    check(g_dec.faces.size() / 3 == 12, "planar grid decimate target");
    for (std::size_t i = 0; i < g_dec.vertices.size(); i += 3) {
        check_close(g_dec.vertices[i + 2], 0.0, 1e-10, "planar grid z stays 0");
    }

    // Taubin smoothing on noisy sphere preserves volume while reducing radial noise.
    std::vector<double> noisy = sphere.verts;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-0.08, 0.08);
    double var_before = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        const double dr = u(rng);
        noisy[i * 3 + 0] *= (1.0 + dr);
        noisy[i * 3 + 1] *= (1.0 + dr);
        noisy[i * 3 + 2] *= (1.0 + dr);
        const double r = std::sqrt(
            noisy[i * 3 + 0] * noisy[i * 3 + 0] +
            noisy[i * 3 + 1] * noisy[i * 3 + 1] +
            noisy[i * 3 + 2] * noisy[i * 3 + 2]);
        var_before += (r - 1.0) * (r - 1.0);
    }
    const auto smoothed = v3d::mesh_smooth_taubin(noisy.data(), nv, sphere.faces.data(), nf, 15, 0.5, -0.53);
    double var_after = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        const double r = std::sqrt(
            smoothed[i * 3 + 0] * smoothed[i * 3 + 0] +
            smoothed[i * 3 + 1] * smoothed[i * 3 + 1] +
            smoothed[i * 3 + 2] * smoothed[i * 3 + 2]);
        var_after += (r - 1.0) * (r - 1.0);
    }
    check(var_after < 0.25 * var_before, "taubin smoothing reduces radial noise");
    const double vol_smooth = v3d::mesh_volume(smoothed.data(), nv, sphere.faces.data(), nf);
    check(std::abs(vol_smooth - vol_orig) / vol_orig < 0.05, "taubin smoothing avoids shrinkage");
}

void test_tsdf_volume() {
    v3d::TSDFVolume tsdf(0.02, 0.06, 8);
    check(tsdf.num_blocks() == 0, "initial tsdf num_blocks == 0");

    const std::size_t h = 64, w = 64;
    const double K[9] = {
        60.0, 0.0, 32.0,
        0.0, 60.0, 32.0,
        0.0, 0.0, 1.0,
    };
    const double pose_id[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    // Depth plane at z = 1.5 meters, uniform green RGB [0.1, 0.8, 0.2].
    std::vector<double> depth(h * w, 1.5);
    std::vector<double> rgb(h * w * 3);
    for (std::size_t i = 0; i < h * w; ++i) {
        rgb[i * 3 + 0] = 0.1;
        rgb[i * 3 + 1] = 0.8;
        rgb[i * 3 + 2] = 0.2;
    }

    tsdf.integrate(depth.data(), h, w, K, pose_id, rgb.data(), 1.0, 5.0);
    // Integrate a second frame shifted along X to test pose transformation + multi-frame fusion.
    const double pose_shift[16] = {
        1, 0, 0, 0.1,
        0, 1, 0, 0.0,
        0, 0, 1, 0.0,
        0, 0, 0, 1,
    };
    tsdf.integrate(depth.data(), h, w, K, pose_shift, rgb.data(), 1.0, 5.0);

    check(tsdf.num_blocks() > 0, "tsdf allocated blocks");
    const auto mesh = tsdf.extract_mesh();
    check(mesh.has_color, "tsdf mesh has_color");
    check(!mesh.vertices.empty() && !mesh.faces.empty(), "tsdf extracted non-empty mesh");
    check(mesh.normals.size() == mesh.vertices.size(), "tsdf normals size");
    check(mesh.colors.size() == mesh.vertices.size(), "tsdf colors size");

    double mean_z = 0.0;
    const std::size_t nv = mesh.vertices.size() / 3;
    for (std::size_t i = 0; i < nv; ++i) {
        mean_z += mesh.vertices[i * 3 + 2];
        check_close(mesh.colors[i * 3 + 0], 0.1, 1e-5, "tsdf color r");
        check_close(mesh.colors[i * 3 + 1], 0.8, 1e-5, "tsdf color g");
        check_close(mesh.colors[i * 3 + 2], 0.2, 1e-5, "tsdf color b");
    }
    mean_z /= static_cast<double>(nv);
    check_close(mean_z, 1.5, 0.01, "tsdf extracted plane z == 1.5");

    // Check normal points toward camera (-Z).
    double mean_nz = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        mean_nz += mesh.normals[i * 3 + 2];
    }
    mean_nz /= static_cast<double>(nv);
    check(mean_nz < -0.9, "tsdf plane normal points toward camera (-Z)");

    const auto pcd = tsdf.extract_point_cloud();
    check(pcd.size() == mesh.vertices.size(), "tsdf point cloud matches mesh vertices");
}

void test_ply_and_obj_io() {
    const auto cube = make_unit_cube();
    const std::size_t nv = cube.verts.size() / 3;
    const std::size_t nf = cube.faces.size() / 3;
    const auto nrms = v3d::mesh_normals(cube.verts.data(), nv, cube.faces.data(), nf);
    std::vector<double> colors(nv * 3);
    for (std::size_t i = 0; i < nv; ++i) {
        colors[i * 3 + 0] = static_cast<double>(i) / 7.0;
        colors[i * 3 + 1] = 0.5;
        colors[i * 3 + 2] = 1.0 - static_cast<double>(i) / 7.0;
    }

    // Binary PLY roundtrip
    const auto bin_ply = v3d::write_ply_bytes(
        cube.verts.data(), nv, cube.faces.data(), nf,
        nrms.vertex_normals.data(), colors.data(), false, true);
    const auto r_bin = v3d::read_ply_bytes(bin_ply.data(), bin_ply.size());
    check(r_bin.vertices.size() == nv * 3 && r_bin.faces.size() == nf * 3, "bin ply counts");
    check(r_bin.has_normals && r_bin.has_colors, "bin ply flags");
    for (std::size_t i = 0; i < nv * 3; ++i) {
        check_close(r_bin.vertices[i], cube.verts[i], 1e-6, "bin ply vert");
        check_close(r_bin.normals[i], nrms.vertex_normals[i], 1e-6, "bin ply nrm");
        check_close(r_bin.colors[i], colors[i], 1e-6, "bin ply clr");
    }
    check(r_bin.faces == cube.faces, "bin ply faces");

    // ASCII PLY roundtrip with uint8 colors
    std::vector<double> colors_u8(nv * 3, 255.0);
    const auto asc_ply = v3d::write_ply_bytes(
        cube.verts.data(), nv, cube.faces.data(), nf,
        nullptr, colors_u8.data(), true, false);
    const auto r_asc = v3d::read_ply_bytes(asc_ply.data(), asc_ply.size());
    check(!r_asc.has_normals && r_asc.has_colors, "asc ply flags");
    check_close(r_asc.colors[0], 1.0, 1e-12, "asc ply uchar color scaled to [0,1]");

    // OBJ roundtrip
    const std::string obj = v3d::write_obj_str(
        cube.verts.data(), nv, cube.faces.data(), nf, nrms.vertex_normals.data());
    const auto r_obj = v3d::read_obj_str(obj);
    check(r_obj.has_normals, "obj has_normals");
    check(r_obj.vertices.size() == nv * 3 && r_obj.faces == cube.faces, "obj verts/faces");
    for (std::size_t i = 0; i < nv * 3; ++i) {
        check_close(r_obj.normals[i], nrms.vertex_normals[i], 1e-6, "obj normal");
    }

    // Quad + negative indices OBJ test
    const std::string quad_obj =
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f -4 -3 -2 -1\n";
    const auto r_quad = v3d::read_obj_str(quad_obj);
    check(!r_quad.has_normals, "quad obj no normals");
    check(r_quad.faces.size() == 6, "quad obj fan-triangulated to 2 tris");
    check(r_quad.faces[0] == 0 && r_quad.faces[1] == 1 && r_quad.faces[2] == 2, "quad tri 0");
    check(r_quad.faces[3] == 0 && r_quad.faces[4] == 2 && r_quad.faces[5] == 3, "quad tri 1");
}

}  // namespace

int main() {
    try {
        std::cout << "Running test_volume_and_normals...\n" << std::flush;
        test_volume_and_normals();
        std::cout << "Running test_mesh_bvh...\n" << std::flush;
        test_mesh_bvh();
        std::cout << "Running test_decimate_and_smooth...\n" << std::flush;
        test_decimate_and_smooth();
        std::cout << "Running test_tsdf_volume...\n" << std::flush;
        test_tsdf_volume();
        std::cout << "Running test_ply_and_obj_io...\n" << std::flush;
        test_ply_and_obj_io();
        std::cout << "test_vision3d_mesh_native: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
