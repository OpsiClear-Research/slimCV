#include "slimcv/vision3d_mesh.hpp"
#include "slimcv/vision3d_recon.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

constexpr double kPi = 3.14159265358979323846;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_recon_native failed: " + msg);
    }
}

template <class Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "expected std::invalid_argument for: " + msg);
}

void make_fibonacci_sphere(
    std::size_t n_pts,
    double radius,
    std::vector<double>& pts,
    std::vector<double>& nrms) {
    pts.resize(n_pts * 3);
    nrms.resize(n_pts * 3);
    const double golden_angle = kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double y = 1.0 - (2.0 * static_cast<double>(i) + 1.0) / static_cast<double>(n_pts);
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = golden_angle * static_cast<double>(i);
        const double nx = std::cos(theta) * r;
        const double ny = y;
        const double nz = std::sin(theta) * r;
        nrms[i * 3 + 0] = nx;
        nrms[i * 3 + 1] = ny;
        nrms[i * 3 + 2] = nz;
        pts[i * 3 + 0] = radius * nx;
        pts[i * 3 + 1] = radius * ny;
        pts[i * 3 + 2] = radius * nz;
    }
}

void make_torus_cloud(
    std::size_t nu,
    std::size_t nv,
    double major_r,
    double minor_r,
    std::vector<double>& pts,
    std::vector<double>& nrms) {
    pts.clear();
    nrms.clear();
    pts.reserve(nu * nv * 3);
    nrms.reserve(nu * nv * 3);
    for (std::size_t i = 0; i < nu; ++i) {
        const double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(nu);
        const double cu = std::cos(u);
        const double su = std::sin(u);
        for (std::size_t j = 0; j < nv; ++j) {
            const double v = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(nv);
            const double cv = std::cos(v);
            const double sv = std::sin(v);
            const double nx = cu * cv;
            const double ny = su * cv;
            const double nz = sv;
            const double px = (major_r + minor_r * cv) * cu;
            const double py = (major_r + minor_r * cv) * su;
            const double pz = minor_r * sv;
            pts.push_back(px);
            pts.push_back(py);
            pts.push_back(pz);
            nrms.push_back(nx);
            nrms.push_back(ny);
            nrms.push_back(nz);
        }
    }
}

void test_poisson_sphere_and_torus() {
    std::vector<double> pts;
    std::vector<double> nrms;
    make_fibonacci_sphere(2000, 1.0, pts, nrms);

    const auto mesh = v3d::poisson_surface_reconstruction(pts.data(), 2000, nrms.data(), 5, 4.0, 1.15);
    const std::size_t nv = mesh.vertices.size() / 3;
    const std::size_t nf = mesh.faces.size() / 3;
    check(nv > 100, "poisson sphere vertex count");
    check(nf > 100, "poisson sphere face count");
    check(mesh.densities.size() == nv, "poisson sphere densities length");

    double mean_r = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        const double x = mesh.vertices[i * 3 + 0];
        const double y = mesh.vertices[i * 3 + 1];
        const double z = mesh.vertices[i * 3 + 2];
        check(std::isfinite(x) && std::isfinite(y) && std::isfinite(z), "poisson sphere vertex finite");
        check(std::isfinite(mesh.densities[i]) && mesh.densities[i] >= 0.0, "poisson density non-negative");
        mean_r += std::sqrt(x * x + y * y + z * z);
    }
    mean_r /= static_cast<double>(nv);
    check(std::abs(mean_r - 1.0) < 0.05, "poisson sphere mean radius");

    const double vol = v3d::mesh_volume(mesh.vertices.data(), nv, mesh.faces.data(), nf);
    const double expected_vol = (4.0 / 3.0) * kPi;
    check(vol > 0.0 && std::abs(vol - expected_vol) / expected_vol < 0.12, "poisson sphere enclosed volume");

    // Test depth=8 sparse refinement branch
    const auto mesh8 = v3d::poisson_surface_reconstruction(pts.data(), 2000, nrms.data(), 8, 4.0, 1.15);
    const std::size_t nv8 = mesh8.vertices.size() / 3;
    const std::size_t nf8 = mesh8.faces.size() / 3;
    check(nv8 > 500 && nf8 > 500, "poisson depth=8 mesh non-empty");
    double mean_r8 = 0.0;
    for (std::size_t i = 0; i < nv8; ++i) {
        const double x = mesh8.vertices[i * 3 + 0];
        const double y = mesh8.vertices[i * 3 + 1];
        const double z = mesh8.vertices[i * 3 + 2];
        mean_r8 += std::sqrt(x * x + y * y + z * z);
    }
    mean_r8 /= static_cast<double>(nv8);
    check(std::abs(mean_r8 - 1.0) < 0.03, "poisson depth=8 sphere radius");

    // Torus test
    std::vector<double> t_pts;
    std::vector<double> t_nrms;
    make_torus_cloud(60, 30, 1.0, 0.35, t_pts, t_nrms);
    const auto t_mesh = v3d::poisson_surface_reconstruction(
        t_pts.data(), t_pts.size() / 3, t_nrms.data(), 5, 4.0, 1.15);
    const std::size_t t_nv = t_mesh.vertices.size() / 3;
    const std::size_t t_nf = t_mesh.faces.size() / 3;
    check(t_nv > 100 && t_nf > 100, "poisson torus mesh non-empty");
    const double t_vol = v3d::mesh_volume(t_mesh.vertices.data(), t_nv, t_mesh.faces.data(), t_nf);
    const double expected_t_vol = 2.0 * kPi * kPi * 1.0 * 0.35 * 0.35;
    check(t_vol > 0.0 && std::abs(t_vol - expected_t_vol) / expected_t_vol < 0.2, "poisson torus volume");

    // Invalid inputs
    check_throws([&]() {
        v3d::poisson_surface_reconstruction(pts.data(), 0, nrms.data(), 5, 4.0, 1.1);
    }, "poisson empty points");
    check_throws([&]() {
        v3d::poisson_surface_reconstruction(pts.data(), 2000, nrms.data(), 1, 4.0, 1.1);
    }, "poisson depth < 2");
    check_throws([&]() {
        v3d::poisson_surface_reconstruction(pts.data(), 2000, nrms.data(), 10, 4.0, 1.1);
    }, "poisson depth > 9");
    check_throws([&]() {
        v3d::poisson_surface_reconstruction(pts.data(), 2000, nrms.data(), 5, 4.0, 1.0);
    }, "poisson scale <= 1.0");
    std::vector<double> bad_nrms = nrms;
    bad_nrms[0] = 0.0;
    bad_nrms[1] = 0.0;
    bad_nrms[2] = 0.0;
    check_throws([&]() {
        v3d::poisson_surface_reconstruction(pts.data(), 2000, bad_nrms.data(), 5, 4.0, 1.1);
    }, "poisson zero normal");
}

void test_ball_pivoting_sphere() {
    std::vector<double> pts;
    std::vector<double> nrms;
    make_fibonacci_sphere(350, 1.0, pts, nrms);

    const std::vector<double> radii = {0.16, 0.25, 0.45};
    const auto mesh = v3d::ball_pivoting_mesh(
        pts.data(), 350, nrms.data(), radii.data(), radii.size());

    const std::size_t nv = mesh.vertices.size() / 3;
    const std::size_t nf = mesh.faces.size() / 3;
    check(nv == 350, "BPA keeps input vertices");
    check(nf > 400, "BPA sphere produces substantial triangles");

    // Verify manifoldness (<= 2 faces per edge) and no duplicate faces, plus outward orientation
    std::map<std::pair<std::int64_t, std::int64_t>, int> edge_counts;
    std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> tri_set;
    for (std::size_t f = 0; f < nf; ++f) {
        const std::int64_t i0 = mesh.faces[f * 3 + 0];
        const std::int64_t i1 = mesh.faces[f * 3 + 1];
        const std::int64_t i2 = mesh.faces[f * 3 + 2];
        check(i0 >= 0 && i0 < static_cast<std::int64_t>(nv), "BPA face idx 0 valid");
        check(i1 >= 0 && i1 < static_cast<std::int64_t>(nv), "BPA face idx 1 valid");
        check(i2 >= 0 && i2 < static_cast<std::int64_t>(nv), "BPA face idx 2 valid");
        check(i0 != i1 && i1 != i2 && i2 != i0, "BPA non-degenerate face");

        std::array<std::int64_t, 3> sorted = {i0, i1, i2};
        std::sort(sorted.begin(), sorted.end());
        const auto key = std::make_tuple(sorted[0], sorted[1], sorted[2]);
        check(tri_set.insert(key).second, "BPA no duplicate faces");

        const std::int64_t e[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (int k = 0; k < 3; ++k) {
            const auto ek = std::make_pair(std::min(e[k][0], e[k][1]), std::max(e[k][0], e[k][1]));
            edge_counts[ek] += 1;
            check(edge_counts[ek] <= 2, "BPA manifold edge count <= 2");
        }

        // Check outward orientation
        const auto p = [&](std::int64_t idx, int c) {
            return mesh.vertices[static_cast<std::size_t>(idx) * 3 + static_cast<std::size_t>(c)];
        };
        const double e1x = p(i1, 0) - p(i0, 0), e1y = p(i1, 1) - p(i0, 1), e1z = p(i1, 2) - p(i0, 2);
        const double e2x = p(i2, 0) - p(i0, 0), e2y = p(i2, 1) - p(i0, 1), e2z = p(i2, 2) - p(i0, 2);
        const double fnx = e1y * e2z - e1z * e2y;
        const double fny = e1z * e2x - e1x * e2z;
        const double fnz = e1x * e2y - e1y * e2x;
        const double cx = (p(i0, 0) + p(i1, 0) + p(i2, 0)) / 3.0;
        const double cy = (p(i0, 1) + p(i1, 1) + p(i2, 1)) / 3.0;
        const double cz = (p(i0, 2) + p(i1, 2) + p(i2, 2)) / 3.0;
        check(fnx * cx + fny * cy + fnz * cz > 0.0, "BPA face normal points outward");
    }

    const double vol = v3d::mesh_volume(mesh.vertices.data(), nv, mesh.faces.data(), nf);
    const double expected_vol = (4.0 / 3.0) * kPi;
    check(vol > 0.0 && std::abs(vol - expected_vol) / expected_vol < 0.15, "BPA sphere volume");

    // Invalid inputs
    const double bad_r = -0.1;
    check_throws([&]() {
        v3d::ball_pivoting_mesh(pts.data(), 350, nrms.data(), &bad_r, 1);
    }, "BPA negative radius");
    check_throws([&]() {
        v3d::ball_pivoting_mesh(pts.data(), 350, nrms.data(), radii.data(), 0);
    }, "BPA empty radii");
}

double synthetic_texture(double x, double y) {
    return 0.5 + 0.25 * std::sin(11.0 * x + 5.0 * y) + 0.2 * std::cos(17.0 * y - 7.0 * x);
}

void test_patchmatch_mvs() {
    const std::size_t h = 48;
    const std::size_t w = 64;
    const std::size_t m = 3;

    // 3 calibrated cameras looking down +Z with small baselines along X and Y
    const double fx = 60.0;
    const double fy = 60.0;
    const double cx = 31.5;
    const double cy = 23.5;

    std::vector<double> intrinsics(m * 9, 0.0);
    std::vector<double> poses(m * 16, 0.0);
    const double cam_offsets[3][2] = {{0.0, 0.0}, {0.25, 0.0}, {-0.2, 0.15}};

    for (std::size_t i = 0; i < m; ++i) {
        intrinsics[i * 9 + 0] = fx;
        intrinsics[i * 9 + 4] = fy;
        intrinsics[i * 9 + 2] = cx;
        intrinsics[i * 9 + 5] = cy;
        intrinsics[i * 9 + 8] = 1.0;

        poses[i * 16 + 0] = 1.0;
        poses[i * 16 + 5] = 1.0;
        poses[i * 16 + 10] = 1.0;
        poses[i * 16 + 15] = 1.0;
        poses[i * 16 + 3] = cam_offsets[i][0];
        poses[i * 16 + 7] = cam_offsets[i][1];
    }

    // Scene: slanted plane n_w . X_w = -2.0 with n_w = normalize(0.15, -0.1, -1.0)
    // plus a foreground box region in [-0.4, 0.4]^2 at Z_w = 1.5
    const double nx = 0.15, ny = -0.1, nz = -1.0;
    const double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    const double ux = nx / nlen, uy = ny / nlen, uz = nz / nlen;
    const double plane_d = 2.2 * uz;  // plane passing through (0, 0, 2.2) with normal (ux, uy, uz)

    std::vector<std::vector<double>> imgs(m, std::vector<double>(h * w, 0.0));
    std::vector<double> gt_depth_ref(h * w, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        const double ox = cam_offsets[i][0];
        const double oy = cam_offsets[i][1];
        for (std::size_t v = 0; v < h; ++v) {
            for (std::size_t u = 0; u < w; ++u) {
                const double rx = (static_cast<double>(u) - cx) / fx;
                const double ry = (static_cast<double>(v) - cy) / fy;
                // Ray in world: (ox, oy, 0) + z * (rx, ry, 1)
                // Plane: ux * (ox + z*rx) + uy * (oy + z*ry) + uz * z = plane_d
                const double z_bg = (plane_d - ux * ox - uy * oy) / (ux * rx + uy * ry + uz);
                double z = z_bg;
                double wx = ox + z * rx;
                double wy = oy + z * ry;

                // Foreground box face at Z = 1.5
                const double z_box = 1.5;
                const double bx = ox + z_box * rx;
                const double by = oy + z_box * ry;
                if (std::abs(bx) <= 0.35 && std::abs(by) <= 0.25) {
                    z = z_box;
                    wx = bx;
                    wy = by;
                }
                imgs[i][v * w + u] = synthetic_texture(wx, wy);
                if (i == 0) {
                    gt_depth_ref[v * w + u] = z;
                }
            }
        }
    }

    std::vector<v3d::MvsImageView> views(m);
    for (std::size_t i = 0; i < m; ++i) {
        views[i] = {imgs[i].data(), h, w};
    }

    const auto res_no_geo = v3d::patchmatch_mvs(
        views, intrinsics.data(), poses.data(), 1.0, 3.5, 0, 3, 3, false);
    check(res_no_geo.height == h && res_no_geo.width == w, "MVS output dimensions");
    check(res_no_geo.depth.size() == h * w, "MVS depth size");
    check(res_no_geo.normals.size() == h * w * 3, "MVS normals size");
    check(res_no_geo.confidence.size() == h * w, "MVS confidence size");

    const auto res_geo = v3d::patchmatch_mvs(
        views, intrinsics.data(), poses.data(), 1.0, 3.5, 0, 3, 3, true);

    std::vector<double> errs;
    double mean_conf = 0.0;
    std::size_t box_cnt = 0;
    double box_normal_dot = 0.0;

    for (std::size_t v = 6; v + 6 < h; ++v) {
        for (std::size_t u = 6; u + 6 < w; ++u) {
            const std::size_t idx = v * w + u;
            check(std::isfinite(res_geo.depth[idx]), "MVS depth finite");
            check(res_geo.confidence[idx] >= 0.0 && res_geo.confidence[idx] <= 1.0, "MVS confidence range");
            const double nx_e = res_geo.normals[idx * 3 + 0];
            const double ny_e = res_geo.normals[idx * 3 + 1];
            const double nz_e = res_geo.normals[idx * 3 + 2];
            const double nlen_e = std::sqrt(nx_e * nx_e + ny_e * ny_e + nz_e * nz_e);
            check(std::abs(nlen_e - 1.0) < 1e-6, "MVS normal unit length");

            errs.push_back(std::abs(res_geo.depth[idx] - gt_depth_ref[idx]));
            mean_conf += res_geo.confidence[idx];

            if (gt_depth_ref[idx] < 1.6 && res_geo.confidence[idx] > 0.5) {
                box_normal_dot += -nz_e;
                ++box_cnt;
            }
        }
    }
    std::sort(errs.begin(), errs.end());
    const double median_err = errs[errs.size() / 2];
    mean_conf /= static_cast<double>(errs.size());
    check(median_err < 0.05, "MVS median depth error < 0.05");
    check(mean_conf > 0.5, "MVS mean interior confidence > 0.5");
    check(box_cnt > 10 && (box_normal_dot / static_cast<double>(box_cnt)) > 0.85, "MVS box normal accuracy");

    // Invalid inputs
    std::vector<v3d::MvsImageView> single_view = {views[0]};
    check_throws([&]() {
        v3d::patchmatch_mvs(single_view, intrinsics.data(), poses.data(), 1.0, 3.5);
    }, "MVS < 2 views");
    check_throws([&]() {
        v3d::patchmatch_mvs(views, intrinsics.data(), poses.data(), 3.0, 1.0);
    }, "MVS depth_min >= depth_max");
    check_throws([&]() {
        v3d::patchmatch_mvs(views, intrinsics.data(), poses.data(), 1.0, 3.5, 5);
    }, "MVS ref_index out of range");
    check_throws([&]() {
        v3d::patchmatch_mvs(views, intrinsics.data(), poses.data(), 1.0, 3.5, 0, 0, 3);
    }, "MVS window_radius < 1");
}

}  // namespace

int main() {
    try {
        test_poisson_sphere_and_torus();
        test_ball_pivoting_sphere();
        test_patchmatch_mvs();
        std::cout << "test_vision3d_recon_native passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
