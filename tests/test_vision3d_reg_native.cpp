#include "slimcv/lie.hpp"
#include "slimcv/vision3d.hpp"
#include "slimcv/vision3d_reg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace v3d = slimcv::vision3d;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("test_vision3d_reg_native failed: " + msg);
    }
}

void check_close(double a, double b, double tol, const std::string& msg) {
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            "test_vision3d_reg_native failed: " + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) +
            ", diff=" + std::to_string(std::abs(a - b)) + ")");
    }
}

double max_transform_diff(const double* A, const double* B) {
    double m = 0.0;
    for (int i = 0; i < 16; ++i) {
        m = std::max(m, std::abs(A[i] - B[i]));
    }
    return m;
}

double rotation_angle_deg(const double* A, const double* B) {
    // trace(R_A^T * R_B) = 1 + 2 cos(theta)
    double tr = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tr += A[r * 4 + c] * B[r * 4 + c];
        }
    }
    const double cos_theta = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    return std::acos(cos_theta) * (180.0 / 3.14159265358979323846);
}

double translation_err(const double* A, const double* B) {
    const double dx = A[3] - B[3];
    const double dy = A[7] - B[7];
    const double dz = A[11] - B[11];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void make_asymmetric_surface(
    std::size_t nx,
    std::size_t ny,
    std::vector<double>& pts,
    std::vector<double>& nrms) {
    const std::size_t n = nx * ny;
    pts.resize(n * 3);
    nrms.resize(n * 3);
    for (std::size_t ix = 0; ix < nx; ++ix) {
        const double x = -1.5 + 3.0 * (static_cast<double>(ix) / static_cast<double>(nx - 1));
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double y = -1.5 + 3.0 * (static_cast<double>(iy) / static_cast<double>(ny - 1));
            const double z =
                0.40 * std::sin(2.1 * x + 0.3) * std::cos(1.7 * y) +
                0.25 * x * x - 0.18 * y * y + 0.12 * x * y + 0.15 * std::exp(-(x - 0.5) * (x - 0.5) - (y + 0.4) * (y + 0.4));
            const double dz_dx =
                0.40 * 2.1 * std::cos(2.1 * x + 0.3) * std::cos(1.7 * y) +
                0.50 * x + 0.12 * y -
                0.30 * (x - 0.5) * std::exp(-(x - 0.5) * (x - 0.5) - (y + 0.4) * (y + 0.4));
            const double dz_dy =
                -0.40 * 1.7 * std::sin(2.1 * x + 0.3) * std::sin(1.7 * y) -
                0.36 * y + 0.12 * x -
                0.30 * (y + 0.4) * std::exp(-(x - 0.5) * (x - 0.5) - (y + 0.4) * (y + 0.4));
            double nnx = -dz_dx;
            double nny = -dz_dy;
            double nnz = 1.0;
            const double len = std::sqrt(nnx * nnx + nny * nny + nnz * nnz);
            const std::size_t idx = ix * ny + iy;
            pts[idx * 3 + 0] = x;
            pts[idx * 3 + 1] = y;
            pts[idx * 3 + 2] = z;
            nrms[idx * 3 + 0] = nnx / len;
            nrms[idx * 3 + 1] = nny / len;
            nrms[idx * 3 + 2] = nnz / len;
        }
    }
}

void rotate_normals(const double* T, const double* src_nrm, std::size_t n, std::vector<double>& out) {
    out.resize(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        const double* nm = src_nrm + i * 3;
        out[i * 3 + 0] = T[0] * nm[0] + T[1] * nm[1] + T[2] * nm[2];
        out[i * 3 + 1] = T[4] * nm[0] + T[5] * nm[1] + T[6] * nm[2];
        out[i * 3 + 2] = T[8] * nm[0] + T[9] * nm[1] + T[10] * nm[2];
    }
}

void test_fpfh_invariance_and_small_clouds() {
    // Empty and tiny cloud checks
    const auto empty = v3d::compute_fpfh(nullptr, nullptr, 0, 0.1, 10);
    check(empty.empty(), "empty compute_fpfh");

    const std::vector<double> tiny_pts = {0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05, 0.0};
    const std::vector<double> tiny_nrm = {0.0, 0.0, 1.0, 0.0, 0.1, 0.995, 0.1, 0.0, 0.995};
    const auto tiny_f = v3d::compute_fpfh(tiny_pts.data(), tiny_nrm.data(), 3, 0.2, 10);
    check(tiny_f.size() == 3 * 33, "tiny fpfh size");
    for (double v : tiny_f) {
        check(std::isfinite(v) && v >= 0.0 && v <= 1.0, "tiny fpfh bounds");
    }

    // SE(3) invariance on asymmetric 25x25 surface under ~110 deg rotation
    std::vector<double> src, src_nrm;
    make_asymmetric_surface(25, 25, src, src_nrm);
    const std::size_t n = src.size() / 3;

    const double xi_true[6] = {1.8, -1.2, 0.9, 0.85, -1.10, 1.30};  // ~109 deg rotation
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt(n * 3), tgt_nrm;
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt.data());
    rotate_normals(T_true, src_nrm.data(), n, tgt_nrm);

    const auto f_src = v3d::compute_fpfh(src.data(), src_nrm.data(), n, 0.35, 64);
    const auto f_tgt = v3d::compute_fpfh(tgt.data(), tgt_nrm.data(), n, 0.35, 64);
    check(f_src.size() == n * 33 && f_tgt.size() == n * 33, "fpfh shape");

    double max_diff = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (std::size_t b = 0; b < 33; ++b) {
            const double a = f_src[i * 33 + b];
            const double c = f_tgt[i * 33 + b];
            check(std::isfinite(a) && a >= 0.0 && a <= 1.0, "fpfh value bounds");
            row_sum += a;
            max_diff = std::max(max_diff, std::abs(a - c));
        }
        check_close(row_sum, 1.0, 1e-9, "fpfh L1 row normalization");
    }
    std::cout << "  FPFH SE(3) invariance max diff: " << max_diff << "\n";
    check(max_diff < 1e-9, "FPFH exact SE(3) invariance");
}

void test_global_ransac_large_rotation() {
    std::vector<double> src, src_nrm;
    make_asymmetric_surface(24, 24, src, src_nrm);
    const std::size_t n = src.size() / 3;

    // ~105 degree rotation + large translation
    const double xi_true[6] = {2.1, -1.5, 0.75, 0.75, -0.95, 1.35};
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt_ordered(n * 3), tgt_nrm_ordered;
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt_ordered.data());
    rotate_normals(T_true, src_nrm.data(), n, tgt_nrm_ordered);

    // Shuffle target points so RANSAC cannot rely on point ordering
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(2026);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<double> tgt(n * 3), tgt_nrm(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j = perm[i];
        for (int k = 0; k < 3; ++k) {
            tgt[i * 3 + k] = tgt_ordered[j * 3 + k];
            tgt_nrm[i * 3 + k] = tgt_nrm_ordered[j * 3 + k];
        }
    }

    const auto f_src = v3d::compute_fpfh(src.data(), src_nrm.data(), n, 0.35, 64);
    const auto f_tgt = v3d::compute_fpfh(tgt.data(), tgt_nrm.data(), n, 0.35, 64);

    const auto res = v3d::register_global_ransac(
        src.data(), n, tgt.data(), n,
        f_src.data(), f_tgt.data(), 33,
        0.04, 3, 4000, true, 42);

    const double rot_err = rotation_angle_deg(res.transformation, T_true);
    const double trans_err = translation_err(res.transformation, T_true);
    std::cout << "  RANSAC (~105 deg): rot_err=" << rot_err << " deg, trans_err=" << trans_err
              << ", fitness=" << res.fitness << ", rmse=" << res.inlier_rmse
              << ", corrs=" << res.correspondence_count << "\n";

    check(res.converged, "RANSAC converged");
    check(res.fitness > 0.99, "RANSAC fitness > 0.99");
    check(res.correspondence_count == n, "RANSAC correspondence_count");
    check(res.inlier_rmse < 1e-6, "RANSAC inlier_rmse");
    check(rot_err < 1e-3, "RANSAC rotation error < 1e-3 deg");
    check(trans_err < 1e-4, "RANSAC translation error < 1e-4");

    // Verify implicit conversion to IcpResult
    const v3d::IcpResult icp_view = res;
    check(icp_view.converged == res.converged, "RegistrationResult -> IcpResult conversion");
}

void test_colored_icp_tangent_color_lock() {
    // Flat plane z=0 has NO geometric constraint on (x, y, yaw),
    // so only tangent-plane color gradient locks the full 6-DOF pose!
    const std::size_t nx = 32;
    const std::size_t ny = 32;
    const std::size_t n = nx * ny;
    std::vector<double> src(n * 3);
    std::vector<double> src_nrm(n * 3);
    std::vector<double> src_clr(n * 3);

    for (std::size_t ix = 0; ix < nx; ++ix) {
        const double x = -1.2 + 2.4 * (static_cast<double>(ix) / static_cast<double>(nx - 1));
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double y = -1.2 + 2.4 * (static_cast<double>(iy) / static_cast<double>(ny - 1));
            const std::size_t idx = ix * ny + iy;
            src[idx * 3 + 0] = x;
            src[idx * 3 + 1] = y;
            src[idx * 3 + 2] = 0.0;
            src_nrm[idx * 3 + 0] = 0.0;
            src_nrm[idx * 3 + 1] = 0.0;
            src_nrm[idx * 3 + 2] = 1.0;

            const double r = 0.5 + 0.45 * std::sin(1.8 * x + 0.4 * y);
            const double g = 0.5 + 0.45 * std::cos(1.5 * y - 0.3 * x);
            const double b = 0.5 + 0.35 * std::sin(1.2 * x - 1.4 * y);
            src_clr[idx * 3 + 0] = r;
            src_clr[idx * 3 + 1] = g;
            src_clr[idx * 3 + 2] = b;
        }
    }

    const double xi_true[6] = {0.06, -0.05, 0.04, 0.04, -0.03, 0.08};
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt(n * 3), tgt_nrm;
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt.data());
    rotate_normals(T_true, src_nrm.data(), n, tgt_nrm);

    const auto res_color = v3d::colored_icp(
        src.data(), n, tgt.data(), n,
        src_clr.data(), 3, src_clr.data(), 3,
        0.18, nullptr, 0.90, 80, 1e-8, 1e-8,
        src_nrm.data(), tgt_nrm.data());

    const auto res_geom_only = v3d::colored_icp(
        src.data(), n, tgt.data(), n,
        src_clr.data(), 3, src_clr.data(), 3,
        0.18, nullptr, 1.0, 50, 1e-8, 1e-8,
        src_nrm.data(), tgt_nrm.data());

    const double err_color = max_transform_diff(res_color.transformation, T_true);
    const double err_geom = max_transform_diff(res_geom_only.transformation, T_true);
    std::cout << "  Colored ICP plane lock: err_color=" << err_color
              << ", err_geom_only=" << err_geom << ", fitness=" << res_color.fitness << "\n";

    check(res_color.converged, "colored_icp converged");
    check(res_color.fitness > 0.90, "colored_icp fitness");
    check(err_color < 2e-3, "colored_icp full 6-DOF recovery on flat plane");
    check(err_color < 0.1 * err_geom, "colored_icp beats geometry-only on flat textured plane");
}

void test_ndt_voxel_lock() {
    // Build a 3D non-symmetric corner + undulating relief point cloud so all 6 DOFs are constrained
    std::vector<double> src;
    auto add_patch = [&](int axis, double cval) {
        for (int i = 0; i < 20; ++i) {
            const double u = 0.05 + 1.9 * (static_cast<double>(i) / 19.0);
            for (int j = 0; j < 20; ++j) {
                const double v = 0.05 + 1.9 * (static_cast<double>(j) / 19.0);
                double p[3] = {0.0, 0.0, 0.0};
                if (axis == 0) {
                    p[0] = cval + 0.06 * std::sin(2.5 * u);
                    p[1] = u;
                    p[2] = v;
                } else if (axis == 1) {
                    p[0] = u;
                    p[1] = cval + 0.06 * std::cos(2.5 * v);
                    p[2] = v;
                } else {
                    p[0] = u;
                    p[1] = v;
                    p[2] = cval + 0.06 * std::sin(2.0 * u) * std::cos(2.0 * v);
                }
                src.push_back(p[0]);
                src.push_back(p[1]);
                src.push_back(p[2]);
            }
        }
    };
    add_patch(0, 0.0);
    add_patch(1, 0.0);
    add_patch(2, 0.0);

    const std::size_t n = src.size() / 3;
    const double xi_true[6] = {0.14, -0.11, 0.12, 0.10, -0.09, 0.14};
    double T_true[16];
    slimcv::lie::se3_exp(xi_true, T_true);

    std::vector<double> tgt(n * 3);
    slimcv::lie::se3_transform_points(T_true, src.data(), n, tgt.data());

    const auto res = v3d::register_ndt(
        src.data(), n, tgt.data(), n,
        0.45, nullptr, 50, 0.1, 0.55, 1e-6);

    const double rot_err = rotation_angle_deg(res.transformation, T_true);
    const double trans_err = translation_err(res.transformation, T_true);
    std::cout << "  NDT corner lock: rot_err=" << rot_err << " deg, trans_err=" << trans_err
              << ", fitness=" << res.fitness << ", rmse=" << res.inlier_rmse
              << ", iters=" << res.iterations << "\n";

    check(res.converged, "NDT converged");
    check(res.fitness > 0.95, "NDT fitness > 0.95");
    check(rot_err < 0.5, "NDT rotation error < 0.5 deg");
    check(trans_err < 1e-2, "NDT translation error < 1e-2");
}

void test_validation() {
    const double pts[9] = {0.0};
    bool threw = false;
    try {
        (void)v3d::compute_fpfh(pts, pts, 3, 0.0, 10);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "compute_fpfh invalid radius");

    threw = false;
    try {
        (void)v3d::register_ndt(pts, 3, pts, 3, 0.5, nullptr, 10, 0.1, 1.0, 1e-6);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "register_ndt invalid outlier_ratio");
}

}  // namespace

int main() {
    try {
        std::cout << "Running test_fpfh_invariance_and_small_clouds...\n";
        test_fpfh_invariance_and_small_clouds();
        std::cout << "Running test_global_ransac_large_rotation...\n";
        test_global_ransac_large_rotation();
        std::cout << "Running test_colored_icp_tangent_color_lock...\n";
        test_colored_icp_tangent_color_lock();
        std::cout << "Running test_ndt_voxel_lock...\n";
        test_ndt_voxel_lock();
        std::cout << "Running test_validation...\n";
        test_validation();
        std::cout << "test_vision3d_reg_native: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
