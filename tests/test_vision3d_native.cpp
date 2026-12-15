#include "slimcv/lie.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/vision3d.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_native failed: " + msg);
    }
}

void check_close(double a, double b, double tol, const std::string& msg) {
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            "test_vision3d_native failed: " + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) +
            ", diff=" + std::to_string(std::abs(a - b)) + ")");
    }
}

void make_fibonacci_sphere(std::size_t n, double radius, const double center[3],
                           std::vector<double>& pts, std::vector<double>& gt_normals) {
    pts.resize(n * 3);
    gt_normals.resize(n * 3);
    const double golden_angle = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < n; ++i) {
        const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(n);
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = golden_angle * static_cast<double>(i);
        const double nx = std::cos(theta) * r;
        const double ny = y;
        const double nz = std::sin(theta) * r;
        gt_normals[i * 3 + 0] = nx;
        gt_normals[i * 3 + 1] = ny;
        gt_normals[i * 3 + 2] = nz;
        pts[i * 3 + 0] = center[0] + radius * nx;
        pts[i * 3 + 1] = center[1] + radius * ny;
        pts[i * 3 + 2] = center[2] + radius * nz;
    }
}

void test_voxel_downsample() {
    // 2 voxels: (0,0,0) has 3 points, (1,0,0) has 2 points (voxel_size = 1.0)
    const std::vector<double> pts = {
        0.1, 0.2, 0.3,
        0.5, 0.6, 0.7,
        0.9, 0.4, 0.2,
        1.2, 0.1, 0.9,
        1.8, 0.3, 0.5,
    };
    const std::vector<double> nrms = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
    };
    const std::vector<double> clrs = {
        10.0, 20.0, 30.0,
        20.0, 40.0, 60.0,
        30.0, 60.0, 90.0,
        100.0, 200.0, 50.0,
        200.0, 100.0, 150.0,
    };

    const auto res = v3d::voxel_downsample(pts.data(), 5, 1.0, nrms.data(), clrs.data(), 3);
    check(res.count == 2, "voxel_downsample expected 2 voxels");
    check(res.points.size() == 6, "voxel_downsample points size");
    check(res.normals.size() == 6, "voxel_downsample normals size");
    check(res.colors.size() == 6, "voxel_downsample colors size");

    check_close(res.points[0], 0.5, 1e-12, "voxel 0 cx");
    check_close(res.points[1], 0.4, 1e-12, "voxel 0 cy");
    check_close(res.points[2], 0.4, 1e-12, "voxel 0 cz");

    const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
    check_close(res.normals[0], inv_sqrt3, 1e-12, "voxel 0 nx");
    check_close(res.normals[1], inv_sqrt3, 1e-12, "voxel 0 ny");
    check_close(res.normals[2], inv_sqrt3, 1e-12, "voxel 0 nz");

    check_close(res.colors[0], 20.0, 1e-12, "voxel 0 r");
    check_close(res.colors[1], 40.0, 1e-12, "voxel 0 g");
    check_close(res.colors[2], 60.0, 1e-12, "voxel 0 b");

    check_close(res.points[3], 1.5, 1e-12, "voxel 1 cx");
    check_close(res.points[4], 0.2, 1e-12, "voxel 1 cy");
    check_close(res.points[5], 0.7, 1e-12, "voxel 1 cz");

    // Large cloud OpenMP parity + >21-bit coordinate fallback check.
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> u(0.0, 5.0);
    const std::size_t n_big = 10000;
    std::vector<double> big(n_big * 3);
    for (double& v : big) v = u(rng);

    slimcv::set_num_threads(1);
    const auto r1 = v3d::voxel_downsample(big.data(), n_big, 0.25);
    slimcv::set_num_threads(4);
    const auto r4 = v3d::voxel_downsample(big.data(), n_big, 0.25);
    slimcv::set_num_threads(1);

    check(r1.count == r4.count, "voxel_downsample thread parity count");
    for (std::size_t i = 0; i < r1.points.size(); ++i) {
        check_close(r1.points[i], r4.points[i], 1e-14, "voxel_downsample thread parity values");
    }

    // Coordinates beyond 2^21 voxels.
    const std::vector<double> far_pts = {
        1e8, 0.0, 0.0,
        1e8 + 0.2, 0.1, 0.1,
        -1e8, 5.0, 2.0,
    };
    const auto r_far = v3d::voxel_downsample(far_pts.data(), 3, 1.0);
    check(r_far.count == 2, "far voxel fallback count");
}

void test_outlier_removal() {
    // 5x5x2 dense grid (50 points) spaced by 0.02 + 2 distant outliers
    std::vector<double> pts;
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                pts.push_back(ix * 0.02);
                pts.push_back(iy * 0.02);
                pts.push_back(iz * 0.02);
            }
        }
    }
    pts.push_back(5.0); pts.push_back(5.0); pts.push_back(5.0);
    pts.push_back(-4.0); pts.push_back(3.0); pts.push_back(2.0);

    const auto stat_res = v3d::remove_statistical_outliers(pts.data(), 52, 8, 1.5);
    check(stat_res.indices.size() == 50, "statistical outlier removal count");
    for (std::size_t i = 0; i < 50; ++i) {
        check(stat_res.indices[i] == static_cast<std::int64_t>(i), "stat inlier indices");
    }

    const auto rad_res = v3d::remove_radius_outliers(pts.data(), 52, 4, 0.045);
    check(rad_res.indices.size() == 50, "radius outlier removal count");
    for (std::size_t i = 0; i < 50; ++i) {
        check(rad_res.indices[i] == static_cast<std::int64_t>(i), "radius inlier indices");
    }
}

void test_estimate_normals_sphere() {
    const std::size_t n = 2500;
    const double center[3] = {10.0, -5.0, 2.0};
    std::vector<double> pts, gt;
    make_fibonacci_sphere(n, 2.0, center, pts, gt);

    const auto normals = v3d::estimate_normals(pts.data(), n, -1.0, 12, true, 15);
    check(normals.size() == n * 3, "estimate_normals output size");

    double mean_angle_err_1 = 0.0;
    double max_angle_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double* nm = normals.data() + i * 3;
        const double norm = std::sqrt(nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2]);
        check_close(norm, 1.0, 1e-12, "unit normal length");
        const double dot = nm[0] * gt[i * 3 + 0] + nm[1] * gt[i * 3 + 1] + nm[2] * gt[i * 3 + 2];
        check(dot > 0.0, "consistent outward orientation on sphere");
        const double angle = std::acos(std::clamp(dot, -1.0, 1.0));
        mean_angle_err_1 += angle;
        max_angle_err = std::max(max_angle_err, angle);
    }
    mean_angle_err_1 /= static_cast<double>(n);
    std::cout << "  sphere(2500): mean=" << mean_angle_err_1 << ", max=" << max_angle_err << "\n";
    check(mean_angle_err_1 < 1.5e-2, "sphere mean normal accuracy");
    check(max_angle_err < 4e-2, "sphere max normal accuracy");

    // Dense sphere for < 1e-3 rad accuracy check with hybrid radius + max_nn
    const std::size_t n_dense = 40000;
    std::vector<double> pts_d, gt_d;
    make_fibonacci_sphere(n_dense, 1.0, center, pts_d, gt_d);
    const auto normals_d = v3d::estimate_normals(pts_d.data(), n_dense, 0.04, 64, true, 15);
    double mean_angle_err = 0.0;
    double max_angle_d = 0.0;
    for (std::size_t i = 0; i < n_dense; ++i) {
        const double* nm = normals_d.data() + i * 3;
        const double dot = nm[0] * gt_d[i * 3 + 0] + nm[1] * gt_d[i * 3 + 1] + nm[2] * gt_d[i * 3 + 2];
        check(dot > 0.0, "consistent outward orientation on dense sphere");
        const double ang = std::acos(std::clamp(dot, -1.0, 1.0));
        mean_angle_err += ang;
        max_angle_d = std::max(max_angle_d, ang);
    }
    mean_angle_err /= static_cast<double>(n_dense);
    std::cout << "  sphere(40000): mean=" << mean_angle_err << ", max=" << max_angle_d << "\n";
    check(mean_angle_err < 1e-3, "dense sphere mean normal accuracy < 1e-3 rad");
    check(max_angle_d < 5e-3, "dense sphere max normal accuracy");
}

double max_transform_diff(const double* A, const double* B) {
    double m = 0.0;
    for (int i = 0; i < 16; ++i) {
        m = std::max(m, std::abs(A[i] - B[i]));
    }
    return m;
}

void test_icp_point_to_point() {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    const std::size_t n = 400;
    std::vector<double> src(n * 3);
    for (double& v : src) v = u(rng);

    const double xi_true[6] = {0.12, -0.08, 0.15, 0.14, -0.11, 0.18};
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt(n * 3);
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt.data());

    const auto res = v3d::icp_point_to_point(
        src.data(), n, tgt.data(), n,
        nullptr, 1.0, 100, 1e-12, v3d::RobustLossKind::linear, 1.0);

    check(res.converged, "icp_point_to_point converged");
    check_close(res.fitness, 1.0, 1e-12, "icp_point_to_point fitness");
    check(res.inlier_rmse < 1e-10, "icp_point_to_point rmse");
    check(max_transform_diff(res.transformation, T_true) < 1e-9,
          "icp_point_to_point rigid recovery < 1e-9");
}

void test_icp_point_to_plane_and_robust() {
    // Non-symmetric curved surface (sphere + undulating paraboloid patches)
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> u(-1.5, 1.5);
    const std::size_t n = 600;
    std::vector<double> src(n * 3);
    std::vector<double> src_nrm(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = u(rng);
        const double y = u(rng);
        const double z = 0.35 * x * x - 0.25 * y * y + 0.15 * std::sin(2.0 * x) * std::cos(y);
        const double dz_dx = 0.70 * x + 0.30 * std::cos(2.0 * x) * std::cos(y);
        const double dz_dy = -0.50 * y - 0.15 * std::sin(2.0 * x) * std::sin(y);
        double nx = -dz_dx, ny = -dz_dy, nz = 1.0;
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        src[i * 3 + 0] = x;
        src[i * 3 + 1] = y;
        src[i * 3 + 2] = z;
        src_nrm[i * 3 + 0] = nx / len;
        src_nrm[i * 3 + 1] = ny / len;
        src_nrm[i * 3 + 2] = nz / len;
    }

    const double xi_true[6] = {0.09, -0.07, 0.11, 0.08, -0.10, 0.12};
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt(n * 3);
    std::vector<double> tgt_nrm(n * 3);
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt.data());
    for (std::size_t i = 0; i < n; ++i) {
        const double* nm = src_nrm.data() + i * 3;
        tgt_nrm[i * 3 + 0] = T_true[0] * nm[0] + T_true[1] * nm[1] + T_true[2] * nm[2];
        tgt_nrm[i * 3 + 1] = T_true[4] * nm[0] + T_true[5] * nm[1] + T_true[6] * nm[2];
        tgt_nrm[i * 3 + 2] = T_true[8] * nm[0] + T_true[9] * nm[1] + T_true[10] * nm[2];
    }

    // 1) Noise-free exact recovery
    const auto res_clean = v3d::icp_point_to_plane(
        src.data(), n, tgt.data(), n, tgt_nrm.data(),
        nullptr, 1.0, 60, 1e-12, v3d::RobustLossKind::linear, 1.0);
    check(res_clean.converged, "icp_point_to_plane clean converged");
    check_close(res_clean.fitness, 1.0, 1e-12, "icp_point_to_plane clean fitness");
    check(res_clean.inlier_rmse < 1e-10, "icp_point_to_plane clean rmse");
    check(max_transform_diff(res_clean.transformation, T_true) < 1e-9,
          "icp_point_to_plane clean recovery < 1e-9");

    // 2) Corrupt ~14% of source points along z (within max_correspondence_distance)
    // so corrupted points match target neighbors at ~0.20 distance and pull linear ICP.
    std::vector<double> src_corrupt = src;
    for (std::size_t i = 0; i < n; i += 7) {
        src_corrupt[i * 3 + 2] += 0.20;
    }

    const auto res_linear = v3d::icp_point_to_plane(
        src_corrupt.data(), n, tgt.data(), n, tgt_nrm.data(),
        nullptr, 0.8, 80, 1e-10, v3d::RobustLossKind::linear, 1.0);

    const auto res_huber = v3d::icp_point_to_plane(
        src_corrupt.data(), n, tgt.data(), n, tgt_nrm.data(),
        nullptr, 0.8, 80, 1e-10, v3d::RobustLossKind::huber, 0.02);

    const auto res_tukey = v3d::icp_point_to_plane(
        src_corrupt.data(), n, tgt.data(), n, tgt_nrm.data(),
        res_huber.transformation, 0.8, 80, 1e-10, v3d::RobustLossKind::tukey, 0.08);

    const double err_linear = max_transform_diff(res_linear.transformation, T_true);
    const double err_huber = max_transform_diff(res_huber.transformation, T_true);
    const double err_tukey = max_transform_diff(res_tukey.transformation, T_true);
    std::cout << "  p2pl outlier err: linear=" << err_linear
              << ", huber=" << err_huber << ", tukey=" << err_tukey << "\n";

    check(res_huber.converged, "icp_point_to_plane huber converged");
    check(res_tukey.converged, "icp_point_to_plane tukey converged");
    check(err_huber < 0.5 * err_linear, "huber loss strongly outperforms linear loss under outliers");
    check(err_tukey < 1e-4, "icp_point_to_plane tukey robust recovery");
    check(err_tukey < 0.1 * err_linear, "tukey loss strongly outperforms linear loss under outliers");
}

}  // namespace

int main() {
    try {
        std::cout << "Running test_voxel_downsample...\n" << std::flush;
        test_voxel_downsample();
        std::cout << "Running test_outlier_removal...\n" << std::flush;
        test_outlier_removal();
        std::cout << "Running test_estimate_normals_sphere...\n" << std::flush;
        test_estimate_normals_sphere();
        std::cout << "Running test_icp_point_to_point...\n" << std::flush;
        test_icp_point_to_point();
        std::cout << "Running test_icp_point_to_plane_and_robust...\n" << std::flush;
        test_icp_point_to_plane_and_robust();
        std::cout << "test_vision3d_native: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
