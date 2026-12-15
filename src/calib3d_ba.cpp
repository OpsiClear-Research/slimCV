#include "slimcv/calib3d_ba.hpp"

#include "execution.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::calib3d {
namespace {

bool all_finite(const double* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

double dot_vec(const double* a, const double* b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm_inf_vec(const double* a, std::size_t n) noexcept {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(a[i]));
    }
    return m;
}

bool invert_spd_3x3(const double* V, double* V_inv) noexcept {
    const double a = V[0], b = V[1], c = V[2];
    const double d = V[4], e = V[5], f = V[8];

    const double c00 = d * f - e * e;
    const double c01 = c * e - b * f;
    const double c02 = b * e - c * d;
    const double c11 = a * f - c * c;
    const double c12 = b * c - a * e;
    const double c22 = a * d - b * b;

    const double det = a * c00 + b * c01 + c * c02;
    const double scale = std::max({std::abs(a), std::abs(d), std::abs(f), 1.0});
    if (det > 1e-24 * scale * scale * scale && std::isfinite(det)) {
        const double inv_det = 1.0 / det;
        V_inv[0] = c00 * inv_det;
        V_inv[1] = c01 * inv_det;
        V_inv[2] = c02 * inv_det;
        V_inv[3] = V_inv[1];
        V_inv[4] = c11 * inv_det;
        V_inv[5] = c12 * inv_det;
        V_inv[6] = V_inv[2];
        V_inv[7] = V_inv[5];
        V_inv[8] = c22 * inv_det;
        return all_finite(V_inv, 9);
    }

    double M[9];
    for (int i = 0; i < 9; ++i) {
        M[i] = V[i];
    }
    for (int i = 0; i < 3; ++i) {
        M[i * 4] += 1e-9 * scale;
    }
    double L[9]{};
    if (!slimcv::linalg::cholesky(M, 3, L, false)) {
        return false;
    }
    double eye[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    if (!slimcv::linalg::cholesky_solve(L, 3, eye, 3, V_inv)) {
        return false;
    }
    return all_finite(V_inv, 9);
}

void unpack_pinhole_dist(std::span<const double> dist, double d[8]) noexcept {
    for (int i = 0; i < 8; ++i) {
        d[i] = (static_cast<std::size_t>(i) < dist.size()) ? dist[static_cast<std::size_t>(i)] : 0.0;
    }
}

void unpack_fisheye_dist(std::span<const double> dist, double d[4]) noexcept {
    for (int i = 0; i < 4; ++i) {
        d[i] = (static_cast<std::size_t>(i) < dist.size()) ? dist[static_cast<std::size_t>(i)] : 0.0;
    }
}

void distort_pinhole(double x, double y, const double d[8], double& xd, double& yd, double* J_xy) noexcept {
    const double x2 = x * x;
    const double y2 = y * y;
    const double xy = x * y;
    const double r2 = x2 + y2;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;

    const double k1 = d[0], k2 = d[1], p1 = d[2], p2 = d[3];
    const double k3 = d[4], k4 = d[5], k5 = d[6], k6 = d[7];

    const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
    const double inv_den = (std::abs(den) > 1e-15) ? (1.0 / den) : 1.0;
    const double c_rad = num * inv_den;

    const double dx_tan = 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2);
    const double dy_tan = p1 * (r2 + 2.0 * y2) + 2.0 * p2 * xy;

    xd = x * c_rad + dx_tan;
    yd = y * c_rad + dy_tan;

    if (J_xy != nullptr) {
        const double dnum_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
        const double dden_dr2 = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4;
        const double dc_dr2 = (dnum_dr2 * den - num * dden_dr2) * (inv_den * inv_den);
        const double dc_dx = 2.0 * x * dc_dr2;
        const double dc_dy = 2.0 * y * dc_dr2;

        J_xy[0] = c_rad + x * dc_dx + 2.0 * p1 * y + 6.0 * p2 * x;
        J_xy[1] = x * dc_dy + 2.0 * p1 * x + 2.0 * p2 * y;
        J_xy[2] = y * dc_dx + 2.0 * p1 * x + 2.0 * p2 * y;
        J_xy[3] = c_rad + y * dc_dy + 6.0 * p1 * y + 2.0 * p2 * x;
    }
}

// Projects 3D world point `Xw` using rotation `R`, translation `t`, camera `K`,
// distortion `dist`, and `model`. Optionally computes analytical Jacobians wrt:
// - `J_Xc` (2x3): d(u,v)/d(X_cam)
// - `J_shared` (2 * d_shared): [fx, fy, cx, cy] (if opt_intr) followed by dist[0..d_dist-1] (if opt_dist)
bool project_obs_analytic(
    const double Xw[3],
    const double R[9],
    const double t[3],
    const double K[9],
    const double* dp,
    const double* df,
    std::size_t d_dist,
    DistortionModel model,
    bool require_positive_z,
    bool opt_intr,
    bool opt_dist,
    double& u_out,
    double& v_out,
    double Xc_out[3],
    double* J_Xc,
    double* J_shared) noexcept {
    const double X = R[0] * Xw[0] + R[1] * Xw[1] + R[2] * Xw[2] + t[0];
    const double Y = R[3] * Xw[0] + R[4] * Xw[1] + R[5] * Xw[2] + t[1];
    const double Z = R[6] * Xw[0] + R[7] * Xw[1] + R[8] * Xw[2] + t[2];

    if (!std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z)) {
        return false;
    }

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];

    double xd = 0.0, yd = 0.0;
    double dxd_dXc[3]{}, dyd_dXc[3]{};
    double dxd_ddist[8]{}, dyd_ddist[8]{};
    const bool need_jac = (J_Xc != nullptr || J_shared != nullptr);

    if (model == DistortionModel::pinhole) {
        if (require_positive_z ? !(Z > 1e-9) : (std::abs(Z) < 1e-12)) {
            return false;
        }
        const double inv_Z = 1.0 / Z;
        const double xp = X * inv_Z;
        const double yp = Y * inv_Z;
        double J_buf[4]{};
        distort_pinhole(xp, yp, dp, xd, yd, need_jac ? J_buf : nullptr);

        if (need_jac) {
            const double dxp_dX = inv_Z;
            const double dxp_dZ = -xp * inv_Z;
            const double dyp_dY = inv_Z;
            const double dyp_dZ = -yp * inv_Z;
            dxd_dXc[0] = J_buf[0] * dxp_dX;
            dxd_dXc[1] = J_buf[1] * dyp_dY;
            dxd_dXc[2] = J_buf[0] * dxp_dZ + J_buf[1] * dyp_dZ;

            dyd_dXc[0] = J_buf[2] * dxp_dX;
            dyd_dXc[1] = J_buf[3] * dyp_dY;
            dyd_dXc[2] = J_buf[2] * dxp_dZ + J_buf[3] * dyp_dZ;

            if (opt_dist && d_dist > 0) {
                const double x2 = xp * xp, y2 = yp * yp, xy = xp * yp;
                const double r2 = x2 + y2, r4 = r2 * r2, r6 = r4 * r2;
                const double num = 1.0 + dp[0] * r2 + dp[1] * r4 + dp[4] * r6;
                const double den = 1.0 + dp[5] * r2 + dp[6] * r4 + dp[7] * r6;
                const double inv_den = (std::abs(den) > 1e-15) ? (1.0 / den) : 1.0;
                const double num_inv_den2 = num * inv_den * inv_den;

                dxd_ddist[0] = xp * r2 * inv_den;
                dxd_ddist[1] = xp * r4 * inv_den;
                dxd_ddist[2] = 2.0 * xy;
                dxd_ddist[3] = r2 + 2.0 * x2;
                dxd_ddist[4] = xp * r6 * inv_den;
                dxd_ddist[5] = -xp * r2 * num_inv_den2;
                dxd_ddist[6] = -xp * r4 * num_inv_den2;
                dxd_ddist[7] = -xp * r6 * num_inv_den2;

                dyd_ddist[0] = yp * r2 * inv_den;
                dyd_ddist[1] = yp * r4 * inv_den;
                dyd_ddist[2] = r2 + 2.0 * y2;
                dyd_ddist[3] = 2.0 * xy;
                dyd_ddist[4] = yp * r6 * inv_den;
                dyd_ddist[5] = -yp * r2 * num_inv_den2;
                dyd_ddist[6] = -yp * r4 * num_inv_den2;
                dyd_ddist[7] = -yp * r6 * num_inv_den2;
            }
        }
    } else {
        const double rc = std::hypot(X, Y);
        const double r3d = std::hypot(rc, Z);
        if (r3d < 1e-12) {
            return false;
        }
        if (require_positive_z && Z <= 0.0 && rc < 1e-9) {
            return false;
        }
        const double theta = std::atan2(rc, Z);
        const double t2 = theta * theta;
        const double t3 = t2 * theta;
        const double t4 = t2 * t2;
        const double t5 = t4 * theta;
        const double t6 = t4 * t2;
        const double t7 = t6 * theta;
        const double t8 = t4 * t4;
        const double t9 = t8 * theta;
        const double theta_d = theta + df[0] * t3 + df[1] * t5 + df[2] * t7 + df[3] * t9;

        if (rc > 1e-12) {
            const double scale = theta_d / rc;
            xd = scale * X;
            yd = scale * Y;
            if (need_jac) {
                const double dtd_dt = 1.0 + 3.0 * df[0] * t2 + 5.0 * df[1] * t4 + 7.0 * df[2] * t6 + 9.0 * df[3] * t8;
                const double r2_3d = rc * rc + Z * Z;
                const double inv_r2_3d = 1.0 / r2_3d;
                const double dt_dX = (Z * X) / (rc * r2_3d);
                const double dt_dY = (Z * Y) / (rc * r2_3d);
                const double dt_dZ = -rc * inv_r2_3d;

                const double inv_rc = 1.0 / rc;
                const double inv_rc2 = inv_rc * inv_rc;
                const double dscale_dX = (dtd_dt * dt_dX) * inv_rc - theta_d * X * (inv_rc2 * inv_rc);
                const double dscale_dY = (dtd_dt * dt_dY) * inv_rc - theta_d * Y * (inv_rc2 * inv_rc);
                const double dscale_dZ = (dtd_dt * dt_dZ) * inv_rc;

                dxd_dXc[0] = scale + X * dscale_dX;
                dxd_dXc[1] = X * dscale_dY;
                dxd_dXc[2] = X * dscale_dZ;
                dyd_dXc[0] = Y * dscale_dX;
                dyd_dXc[1] = scale + Y * dscale_dY;
                dyd_dXc[2] = Y * dscale_dZ;

                if (opt_dist && d_dist > 0) {
                    dxd_ddist[0] = (t3 * inv_rc) * X;
                    dxd_ddist[1] = (t5 * inv_rc) * X;
                    dxd_ddist[2] = (t7 * inv_rc) * X;
                    dxd_ddist[3] = (t9 * inv_rc) * X;
                    dyd_ddist[0] = (t3 * inv_rc) * Y;
                    dyd_ddist[1] = (t5 * inv_rc) * Y;
                    dyd_ddist[2] = (t7 * inv_rc) * Y;
                    dyd_ddist[3] = (t9 * inv_rc) * Y;
                }
            }
        } else {
            const double Z_safe = (std::abs(Z) > 1e-12) ? Z : std::copysign(1e-12, Z == 0.0 ? 1.0 : Z);
            const double inv_Z = 1.0 / Z_safe;
            xd = X * inv_Z;
            yd = Y * inv_Z;
            if (need_jac) {
                dxd_dXc[0] = inv_Z; dxd_dXc[1] = 0.0;   dxd_dXc[2] = -xd * inv_Z;
                dyd_dXc[0] = 0.0;   dyd_dXc[1] = inv_Z; dyd_dXc[2] = -yd * inv_Z;
            }
        }
    }

    u_out = fx * xd + skew * yd + cx;
    v_out = fy * yd + cy;
    if (!std::isfinite(u_out) || !std::isfinite(v_out)) {
        return false;
    }
    Xc_out[0] = X;
    Xc_out[1] = Y;
    Xc_out[2] = Z;

    if (J_Xc != nullptr) {
        J_Xc[0] = fx * dxd_dXc[0] + skew * dyd_dXc[0];
        J_Xc[1] = fx * dxd_dXc[1] + skew * dyd_dXc[1];
        J_Xc[2] = fx * dxd_dXc[2] + skew * dyd_dXc[2];
        J_Xc[3] = fy * dyd_dXc[0];
        J_Xc[4] = fy * dyd_dXc[1];
        J_Xc[5] = fy * dyd_dXc[2];
    }

    if (J_shared != nullptr) {
        const std::size_t d_intr = opt_intr ? 4 : 0;
        const std::size_t d_shared = d_intr + (opt_dist ? d_dist : 0);
        double* row_u = J_shared;
        double* row_v = J_shared + d_shared;
        std::size_t off = 0;
        if (opt_intr) {
            row_u[0] = xd;  row_u[1] = 0.0; row_u[2] = 1.0; row_u[3] = 0.0;
            row_v[0] = 0.0; row_v[1] = yd;  row_v[2] = 0.0; row_v[3] = 1.0;
            off = 4;
        }
        if (opt_dist) {
            for (std::size_t k = 0; k < d_dist; ++k) {
                if (k < 8) {
                    row_u[off + k] = fx * dxd_ddist[k] + skew * dyd_ddist[k];
                    row_v[off + k] = fy * dyd_ddist[k];
                } else {
                    row_u[off + k] = 0.0;
                    row_v[off + k] = 0.0;
                }
            }
        }
    }
    return true;
}

bool solve_schur_system(
    const std::vector<double>& S,
    const std::vector<double>& rhs,
    std::size_t dim,
    std::vector<double>& dc) {
    if (dim == 0) {
        return true;
    }
    std::vector<double> L(dim * dim);
    if (slimcv::linalg::cholesky(S.data(), dim, L.data(), false)) {
        if (slimcv::linalg::cholesky_solve(L.data(), dim, rhs.data(), 1, dc.data()) &&
            all_finite(dc.data(), dim)) {
            return true;
        }
    }
    std::vector<double> D(dim * dim);
    std::vector<std::size_t> perm(dim);
    if (slimcv::linalg::ldlt(S.data(), dim, L.data(), D.data(), perm.data())) {
        if (slimcv::linalg::ldlt_solve(L.data(), D.data(), perm.data(), dim, rhs.data(), 1, dc.data()) &&
            all_finite(dc.data(), dim)) {
            return true;
        }
    }
    if (slimcv::linalg::solve(S.data(), dim, rhs.data(), 1, dc.data()) &&
        all_finite(dc.data(), dim)) {
        return true;
    }
    return false;
}

}  // namespace

BundleAdjustResult bundle_adjust(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_rvecs,
    const double* init_tvecs,
    const double init_K[9],
    std::span<const double> init_dist_coeffs,
    const double* init_points_3d,
    std::size_t n_obs,
    const int* obs_cam_idx,
    const int* obs_pt_idx,
    const double* obs_uv,
    const BundleAdjustOptions& opts) {
    if (n_cams > 0 && (!init_rvecs || !init_tvecs)) {
        throw std::invalid_argument("init_rvecs and init_tvecs must not be null");
    }
    if (n_points > 0 && !init_points_3d) {
        throw std::invalid_argument("init_points_3d must not be null");
    }
    if (!init_K) {
        throw std::invalid_argument("init_K must not be null");
    }
    if (n_obs > 0 && (!obs_cam_idx || !obs_pt_idx || !obs_uv)) {
        throw std::invalid_argument("observation arrays must not be null");
    }
    if (opts.fixed_cams < 0) {
        throw std::invalid_argument("fixed_cams must be non-negative");
    }
    if (!(opts.f_scale > 0.0) || !std::isfinite(opts.f_scale)) {
        throw std::invalid_argument("f_scale must be positive and finite");
    }
    if (!(opts.init_lambda > 0.0) || !std::isfinite(opts.init_lambda)) {
        throw std::invalid_argument("init_lambda must be positive and finite");
    }
    if (n_cams > 0 && (!all_finite(init_rvecs, n_cams * 3) || !all_finite(init_tvecs, n_cams * 3))) {
        throw std::invalid_argument("init_rvecs and init_tvecs must be finite");
    }
    if (n_points > 0 && !all_finite(init_points_3d, n_points * 3)) {
        throw std::invalid_argument("init_points_3d must be finite");
    }
    if (!all_finite(init_K, 9) || init_K[0] <= 0.0 || init_K[4] <= 0.0) {
        throw std::invalid_argument("invalid camera intrinsics K");
    }
    const std::size_t max_dist_model = (opts.model == DistortionModel::pinhole) ? 8 : 4;
    if (!init_dist_coeffs.empty() && !all_finite(init_dist_coeffs.data(), init_dist_coeffs.size())) {
        throw std::invalid_argument("init_dist_coeffs must be finite");
    }
    for (std::size_t k = 0; k < n_obs; ++k) {
        const int c = obs_cam_idx[k];
        const int p = obs_pt_idx[k];
        if (c < 0 || static_cast<std::size_t>(c) >= n_cams) {
            throw std::out_of_range("obs_cam_idx out of range");
        }
        if (p < 0 || static_cast<std::size_t>(p) >= n_points) {
            throw std::out_of_range("obs_pt_idx out of range");
        }
        if (!std::isfinite(obs_uv[2 * k]) || !std::isfinite(obs_uv[2 * k + 1])) {
            throw std::invalid_argument("obs_uv must be finite");
        }
    }

    BundleAdjustResult result;
    result.rvecs.assign(init_rvecs, init_rvecs + n_cams * 3);
    result.tvecs.assign(init_tvecs, init_tvecs + n_cams * 3);
    std::copy_n(init_K, 9, result.K.begin());
    result.dist_coeffs.assign(init_dist_coeffs.begin(), init_dist_coeffs.end());
    result.points_3d.assign(init_points_3d, init_points_3d + n_points * 3);

    if (n_obs == 0 || n_points == 0 || n_cams == 0) {
        result.converged = true;
        return result;
    }

    const std::size_t fixed_cams = static_cast<std::size_t>(
        std::min<int>(opts.fixed_cams, static_cast<int>(n_cams)));
    const std::size_t free_cams = n_cams - fixed_cams;

    const std::size_t active_dist = std::min(result.dist_coeffs.size(), max_dist_model);
    const std::size_t d_intr = opts.optimize_intrinsics ? 4 : 0;
    const std::size_t d_dist = opts.optimize_distortion ? active_dist : 0;
    const std::size_t d_shared = d_intr + d_dist;
    const std::size_t cam_pose_dim = free_cams * 6;
    const std::size_t cam_dim = cam_pose_dim + d_shared;

    // Group observations by point index in CSR format for parallel Schur elimination.
    std::vector<std::size_t> pt_counts(n_points, 0);
    for (std::size_t k = 0; k < n_obs; ++k) {
        pt_counts[static_cast<std::size_t>(obs_pt_idx[k])] += 1;
    }
    std::vector<std::size_t> pt_offsets(n_points + 1, 0);
    for (std::size_t p = 0; p < n_points; ++p) {
        pt_offsets[p + 1] = pt_offsets[p] + pt_counts[p];
    }
    std::vector<std::size_t> pt_obs(n_obs);
    std::vector<std::size_t> cursor = pt_offsets;
    for (std::size_t k = 0; k < n_obs; ++k) {
        const auto p = static_cast<std::size_t>(obs_pt_idx[k]);
        pt_obs[cursor[p]++] = k;
    }
    for (std::size_t p = 0; p < n_points; ++p) {
        std::sort(pt_obs.begin() + static_cast<std::ptrdiff_t>(pt_offsets[p]),
                  pt_obs.begin() + static_cast<std::ptrdiff_t>(pt_offsets[p + 1]),
                  [&](std::size_t a, std::size_t b) {
                      return obs_cam_idx[a] < obs_cam_idx[b];
                  });
    }

    auto eval_state = [&](const std::vector<double>& rvecs,
                          const std::vector<double>& tvecs,
                          const std::array<double, 9>& K,
                          const std::vector<double>& dist,
                          const std::vector<double>& pts,
                          bool require_positive_z,
                          double& out_cost,
                          double& out_rmse) -> bool {
        if (K[0] <= 1e-6 || K[4] <= 1e-6 || !all_finite(K.data(), 9)) {
            return false;
        }
        std::vector<double> R_all(n_cams * 9);
        for (std::size_t c = 0; c < n_cams; ++c) {
            slimcv::lie::so3_exp(rvecs.data() + c * 3, R_all.data() + c * 9);
        }
        double dp[8]{}, df[4]{};
        if (opts.model == DistortionModel::pinhole) {
            unpack_pinhole_dist(dist, dp);
        } else {
            unpack_fisheye_dist(dist, df);
        }

        double cost_sum = 0.0;
        double sq_sum = 0.0;
        const double s2 = opts.f_scale * opts.f_scale;
        for (std::size_t k = 0; k < n_obs; ++k) {
            const auto c = static_cast<std::size_t>(obs_cam_idx[k]);
            const auto p = static_cast<std::size_t>(obs_pt_idx[k]);
            double u = 0.0, v = 0.0, Xc[3]{};
            if (!project_obs_analytic(
                    pts.data() + p * 3,
                    R_all.data() + c * 9,
                    tvecs.data() + c * 3,
                    K.data(),
                    dp,
                    df,
                    d_dist,
                    opts.model,
                    require_positive_z,
                    false,
                    false,
                    u,
                    v,
                    Xc,
                    nullptr,
                    nullptr)) {
                return false;
            }
            const double eu = u - obs_uv[2 * k];
            const double ev = v - obs_uv[2 * k + 1];
            const double r2 = eu * eu + ev * ev;
            sq_sum += r2;
            if (opts.loss == slimcv::optimize::RobustLoss::trivial) {
                cost_sum += 0.5 * r2;
            } else {
                cost_sum += 0.5 * s2 * slimcv::optimize::robust_rho(r2, opts.loss, opts.f_scale);
            }
        }
        if (!std::isfinite(cost_sum) || !std::isfinite(sq_sum)) {
            return false;
        }
        out_cost = cost_sum;
        out_rmse = std::sqrt(sq_sum / static_cast<double>(n_obs));
        return true;
    };

    double cost = 0.0;
    double rmse = 0.0;
    if (!eval_state(result.rvecs, result.tvecs, result.K, result.dist_coeffs, result.points_3d,
                    false, cost, rmse)) {
        throw std::runtime_error("Initial bundle adjustment state has degenerate camera projection");
    }
    result.initial_rmse = rmse;
    result.final_rmse = rmse;

    if (opts.max_iters == 0) {
        return result;
    }

    bool all_initial_z_pos = true;
    {
        std::vector<double> R_all(n_cams * 9);
        for (std::size_t c = 0; c < n_cams; ++c) {
            slimcv::lie::so3_exp(result.rvecs.data() + c * 3, R_all.data() + c * 9);
        }
        for (std::size_t k = 0; k < n_obs; ++k) {
            const auto c = static_cast<std::size_t>(obs_cam_idx[k]);
            const auto p = static_cast<std::size_t>(obs_pt_idx[k]);
            const double* R = R_all.data() + c * 9;
            const double* t = result.tvecs.data() + c * 3;
            const double* X = result.points_3d.data() + p * 3;
            const double Zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
            if (!(Zc > 0.0)) {
                all_initial_z_pos = false;
                break;
            }
        }
    }

    const int threads = slimcv::get_num_threads();
    const int workers = std::min<int>(threads, static_cast<int>(std::max<std::size_t>(1, n_points)));
    const bool use_parallel_schur = (workers > 1 && cam_dim <= 300);

    // Block entry for W_p coupling between point p and a global parameter block (either 6-DOF cam or d_shared).
    struct PointGlobalBlock {
        std::size_t offset = 0;
        std::size_t rows = 0;
        std::vector<double> W; // rows * 3 row-major
    };

    std::vector<double> R_cams(n_cams * 9);
    std::vector<double> Vp_all(n_points * 9);
    std::vector<double> V_inv_all(n_points * 9);
    std::vector<double> V_inv_gp_all(n_points * 3);
    std::vector<double> gp_all(n_points * 3);
    std::vector<double> Dp_all(n_points * 3);
    std::vector<std::vector<PointGlobalBlock>> pt_W_blocks(n_points);

    std::vector<double> U(cam_dim * cam_dim);
    std::vector<double> S(cam_dim * cam_dim);
    std::vector<double> rhs(cam_dim);
    std::vector<double> gc_all(cam_dim);
    std::vector<double> Dc_all(cam_dim);
    std::vector<double> dc(cam_dim);
    std::vector<double> dp_pts(n_points * 3);

    std::vector<double> rvecs_cand(n_cams * 3);
    std::vector<double> tvecs_cand(n_cams * 3);
    std::array<double, 9> K_cand{};
    std::vector<double> dist_cand(result.dist_coeffs.size());
    std::vector<double> pts_cand(n_points * 3);

    double lambda = opts.init_lambda;
    double nu = 2.0;

    for (std::size_t iter = 0; iter < opts.max_iters; ++iter) {
        for (std::size_t c = 0; c < n_cams; ++c) {
            slimcv::lie::so3_exp(result.rvecs.data() + c * 3, R_cams.data() + c * 9);
        }

        double dp_unpacked[8]{}, df_unpacked[4]{};
        if (opts.model == DistortionModel::pinhole) {
            unpack_pinhole_dist(result.dist_coeffs, dp_unpacked);
        } else {
            unpack_fisheye_dist(result.dist_coeffs, df_unpacked);
        }

        const std::size_t n_threads = static_cast<std::size_t>(workers);
        std::vector<std::vector<double>> U_local(n_threads, std::vector<double>(cam_dim * cam_dim, 0.0));
        std::vector<std::vector<double>> gc_local(n_threads, std::vector<double>(cam_dim, 0.0));

        detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t tid) {
            double* U_t = U_local[tid].data();
            double* gc_t = gc_local[tid].data();
            std::vector<double> J_shared_buf(2 * std::max<std::size_t>(1, d_shared), 0.0);
            std::vector<double> W_shared_buf(d_shared * 3, 0.0);

            for (std::size_t p = begin; p < end; ++p) {
                const std::size_t obs_begin = pt_offsets[p];
                const std::size_t obs_end = pt_offsets[p + 1];

                double Vp[9]{};
                double gp[3]{};
                auto& w_blocks = pt_W_blocks[p];
                w_blocks.clear();
                if (d_shared > 0) {
                    std::fill(W_shared_buf.begin(), W_shared_buf.end(), 0.0);
                }

                const double* X = result.points_3d.data() + p * 3;
                std::size_t prev_cf = std::numeric_limits<std::size_t>::max();

                for (std::size_t idx = obs_begin; idx < obs_end; ++idx) {
                    const std::size_t k = pt_obs[idx];
                    const auto c = static_cast<std::size_t>(obs_cam_idx[k]);
                    const double* R = R_cams.data() + c * 9;
                    const double* t = result.tvecs.data() + c * 3;

                    double u = 0.0, v = 0.0, Xc[3]{}, J_Xc[6]{};
                    const bool ok = project_obs_analytic(
                        X, R, t, result.K.data(), dp_unpacked, df_unpacked, d_dist, opts.model,
                        false, opts.optimize_intrinsics, opts.optimize_distortion,
                        u, v, Xc, J_Xc, (d_shared > 0) ? J_shared_buf.data() : nullptr);
                    if (!ok) {
                        continue;
                    }

                    const double eu = u - obs_uv[2 * k];
                    const double ev = v - obs_uv[2 * k + 1];
                    const double r2 = eu * eu + ev * ev;
                    const double w = slimcv::optimize::robust_weight(r2, opts.loss, opts.f_scale);
                    if (w == 0.0) {
                        continue;
                    }

                    // J_pt (2 x 3) = J_Xc * R
                    double Jp[6];
                    for (int col = 0; col < 3; ++col) {
                        Jp[col]     = J_Xc[0] * R[col] + J_Xc[1] * R[3 + col] + J_Xc[2] * R[6 + col];
                        Jp[3 + col] = J_Xc[3] * R[col] + J_Xc[4] * R[3 + col] + J_Xc[5] * R[6 + col];
                    }

                    for (int a = 0; a < 3; ++a) {
                        gp[a] += w * (Jp[a] * eu + Jp[3 + a] * ev);
                        for (int b = 0; b < 3; ++b) {
                            Vp[a * 3 + b] += w * (Jp[a] * Jp[b] + Jp[3 + a] * Jp[3 + b]);
                        }
                    }

                    const bool is_free_cam = (c >= fixed_cams);
                    double J_cam[12]{};
                    if (is_free_cam) {
                        // Left SE(3) perturbation xi = [rho(3), omega(3)]:
                        // d(Xc)/d(rho) = I_3, d(Xc)/d(omega) = -[Xc]_x
                        const double X0 = Xc[0], Y0 = Xc[1], Z0 = Xc[2];
                        for (int r = 0; r < 2; ++r) {
                            const double j0 = J_Xc[3 * r + 0];
                            const double j1 = J_Xc[3 * r + 1];
                            const double j2 = J_Xc[3 * r + 2];
                            double* row = J_cam + r * 6;
                            row[0] = j0;
                            row[1] = j1;
                            row[2] = j2;
                            row[3] = -j1 * Z0 + j2 * Y0;
                            row[4] =  j0 * Z0 - j2 * X0;
                            row[5] = -j0 * Y0 + j1 * X0;
                        }

                        const std::size_t cf = c - fixed_cams;
                        const std::size_t cam_off = cf * 6;
                        for (int a = 0; a < 6; ++a) {
                            gc_t[cam_off + static_cast<std::size_t>(a)] +=
                                w * (J_cam[a] * eu + J_cam[6 + a] * ev);
                            for (int b = 0; b < 6; ++b) {
                                U_t[(cam_off + static_cast<std::size_t>(a)) * cam_dim +
                                    (cam_off + static_cast<std::size_t>(b))] +=
                                    w * (J_cam[a] * J_cam[b] + J_cam[6 + a] * J_cam[6 + b]);
                            }
                        }

                        if (cf != prev_cf) {
                            w_blocks.push_back(PointGlobalBlock{cam_off, 6, std::vector<double>(18, 0.0)});
                            prev_cf = cf;
                        }
                        auto& Wb = w_blocks.back().W;
                        for (int a = 0; a < 6; ++a) {
                            for (int b = 0; b < 3; ++b) {
                                Wb[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(b)] +=
                                    w * (J_cam[a] * Jp[b] + J_cam[6 + a] * Jp[3 + b]);
                            }
                        }
                    }

                    if (d_shared > 0) {
                        const double* Js_u = J_shared_buf.data();
                        const double* Js_v = J_shared_buf.data() + d_shared;
                        for (std::size_t a = 0; a < d_shared; ++a) {
                            const std::size_t row = cam_pose_dim + a;
                            gc_t[row] += w * (Js_u[a] * eu + Js_v[a] * ev);
                            for (std::size_t b = 0; b < d_shared; ++b) {
                                U_t[row * cam_dim + (cam_pose_dim + b)] +=
                                    w * (Js_u[a] * Js_u[b] + Js_v[a] * Js_v[b]);
                            }
                            for (int b = 0; b < 3; ++b) {
                                W_shared_buf[a * 3 + static_cast<std::size_t>(b)] +=
                                    w * (Js_u[a] * Jp[b] + Js_v[a] * Jp[3 + b]);
                            }
                        }
                        if (is_free_cam) {
                            const std::size_t cam_off = (c - fixed_cams) * 6;
                            for (int a = 0; a < 6; ++a) {
                                const std::size_t r = cam_off + static_cast<std::size_t>(a);
                                for (std::size_t b = 0; b < d_shared; ++b) {
                                    const std::size_t col = cam_pose_dim + b;
                                    const double val = w * (J_cam[a] * Js_u[b] + J_cam[6 + a] * Js_v[b]);
                                    U_t[r * cam_dim + col] += val;
                                    U_t[col * cam_dim + r] += val;
                                }
                            }
                        }
                    }
                }

                if (d_shared > 0) {
                    bool any_nonzero = false;
                    for (double v : W_shared_buf) {
                        if (v != 0.0) {
                            any_nonzero = true;
                            break;
                        }
                    }
                    if (any_nonzero) {
                        w_blocks.push_back(PointGlobalBlock{cam_pose_dim, d_shared, W_shared_buf});
                    }
                }

                for (int i = 0; i < 9; ++i) {
                    Vp_all[p * 9 + static_cast<std::size_t>(i)] = Vp[i];
                }
                for (int a = 0; a < 3; ++a) {
                    gp_all[p * 3 + static_cast<std::size_t>(a)] = gp[a];
                    Dp_all[p * 3 + static_cast<std::size_t>(a)] = std::max(Vp[a * 3 + a], 1e-6);
                }
            }
        });

        if (cam_dim > 0) {
            std::fill(U.begin(), U.end(), 0.0);
            std::fill(gc_all.begin(), gc_all.end(), 0.0);
            for (std::size_t t = 0; t < n_threads; ++t) {
                for (std::size_t i = 0; i < cam_dim * cam_dim; ++i) {
                    U[i] += U_local[t][i];
                }
                for (std::size_t i = 0; i < cam_dim; ++i) {
                    gc_all[i] += gc_local[t][i];
                }
            }
            for (std::size_t i = 0; i < cam_dim; ++i) {
                Dc_all[i] = std::max(U[i * cam_dim + i], 1e-6);
            }
        }

        const double gnorm = std::max(
            cam_dim > 0 ? norm_inf_vec(gc_all.data(), cam_dim) : 0.0,
            norm_inf_vec(gp_all.data(), n_points * 3));
        if (gnorm <= opts.gtol) {
            result.converged = true;
            break;
        }

        bool accepted = false;
        while (lambda <= 1e16) {
            std::atomic<bool> inv_ok{true};
            detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                for (std::size_t p = begin; p < end; ++p) {
                    double Vp_damped[9];
                    for (int i = 0; i < 9; ++i) {
                        Vp_damped[i] = Vp_all[p * 9 + static_cast<std::size_t>(i)];
                    }
                    for (int a = 0; a < 3; ++a) {
                        Vp_damped[a * 3 + a] += lambda * Dp_all[p * 3 + static_cast<std::size_t>(a)];
                    }
                    double* V_inv = V_inv_all.data() + p * 9;
                    if (!invert_spd_3x3(Vp_damped, V_inv)) {
                        inv_ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                    const double* gp = gp_all.data() + p * 3;
                    double* V_inv_gp = V_inv_gp_all.data() + p * 3;
                    for (int a = 0; a < 3; ++a) {
                        V_inv_gp[a] = V_inv[a * 3 + 0] * gp[0] +
                                      V_inv[a * 3 + 1] * gp[1] +
                                      V_inv[a * 3 + 2] * gp[2];
                    }
                }
            });

            if (!inv_ok.load(std::memory_order_relaxed)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            if (cam_dim > 0) {
                std::fill(S.begin(), S.end(), 0.0);
                std::fill(rhs.begin(), rhs.end(), 0.0);

                auto accum_point_schur = [&](std::size_t p, double* S_dst, double* rhs_dst) {
                    const auto& w_blocks = pt_W_blocks[p];
                    if (w_blocks.empty()) {
                        return;
                    }
                    const double* V_inv = V_inv_all.data() + p * 9;
                    const double* V_inv_gp = V_inv_gp_all.data() + p * 3;

                    for (std::size_t a_idx = 0; a_idx < w_blocks.size(); ++a_idx) {
                        const auto& ba = w_blocks[a_idx];
                        double* rhs_a = rhs_dst + ba.offset;
                        for (std::size_t i = 0; i < ba.rows; ++i) {
                            rhs_a[i] += ba.W[i * 3 + 0] * V_inv_gp[0] +
                                        ba.W[i * 3 + 1] * V_inv_gp[1] +
                                        ba.W[i * 3 + 2] * V_inv_gp[2];
                        }

                        std::vector<double> WVinv(ba.rows * 3);
                        for (std::size_t i = 0; i < ba.rows; ++i) {
                            for (std::size_t j = 0; j < 3; ++j) {
                                WVinv[i * 3 + j] =
                                    ba.W[i * 3 + 0] * V_inv[0 * 3 + j] +
                                    ba.W[i * 3 + 1] * V_inv[1 * 3 + j] +
                                    ba.W[i * 3 + 2] * V_inv[2 * 3 + j];
                            }
                        }

                        for (std::size_t b_idx = a_idx; b_idx < w_blocks.size(); ++b_idx) {
                            const auto& bb = w_blocks[b_idx];
                            for (std::size_t i = 0; i < ba.rows; ++i) {
                                const std::size_t row = ba.offset + i;
                                for (std::size_t j = 0; j < bb.rows; ++j) {
                                    const std::size_t col = bb.offset + j;
                                    const double val =
                                        WVinv[i * 3 + 0] * bb.W[j * 3 + 0] +
                                        WVinv[i * 3 + 1] * bb.W[j * 3 + 1] +
                                        WVinv[i * 3 + 2] * bb.W[j * 3 + 2];
                                    S_dst[row * cam_dim + col] -= val;
                                    if (a_idx != b_idx) {
                                        S_dst[col * cam_dim + row] -= val;
                                    }
                                }
                            }
                        }
                    }
                };

                if (use_parallel_schur) {
                    std::vector<std::vector<double>> S_local(n_threads, std::vector<double>(cam_dim * cam_dim, 0.0));
                    std::vector<std::vector<double>> rhs_local(n_threads, std::vector<double>(cam_dim, 0.0));
                    detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t tid) {
                        for (std::size_t p = begin; p < end; ++p) {
                            accum_point_schur(p, S_local[tid].data(), rhs_local[tid].data());
                        }
                    });
                    for (std::size_t t = 0; t < n_threads; ++t) {
                        for (std::size_t i = 0; i < cam_dim * cam_dim; ++i) {
                            S[i] += S_local[t][i];
                        }
                        for (std::size_t i = 0; i < cam_dim; ++i) {
                            rhs[i] += rhs_local[t][i];
                        }
                    }
                } else {
                    for (std::size_t p = 0; p < n_points; ++p) {
                        accum_point_schur(p, S.data(), rhs.data());
                    }
                }

                for (std::size_t i = 0; i < cam_dim * cam_dim; ++i) {
                    S[i] += U[i];
                }
                for (std::size_t i = 0; i < cam_dim; ++i) {
                    rhs[i] -= gc_all[i];
                    S[i * cam_dim + i] += lambda * Dc_all[i];
                }

                if (!solve_schur_system(S, rhs, cam_dim, dc)) {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }
            }

            // Back-substitute dp_p = -V^-1 g_p - V^-1 W^T dc
            detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                for (std::size_t p = begin; p < end; ++p) {
                    double wt_dc[3]{};
                    for (const auto& blk : pt_W_blocks[p]) {
                        const double* dc_blk = dc.data() + blk.offset;
                        for (int j = 0; j < 3; ++j) {
                            double sum = 0.0;
                            for (std::size_t i = 0; i < blk.rows; ++i) {
                                sum += blk.W[i * 3 + static_cast<std::size_t>(j)] * dc_blk[i];
                            }
                            wt_dc[j] += sum;
                        }
                    }
                    const double* V_inv = V_inv_all.data() + p * 9;
                    const double* V_inv_gp = V_inv_gp_all.data() + p * 3;
                    double* dp_p = dp_pts.data() + p * 3;
                    for (int a = 0; a < 3; ++a) {
                        dp_p[a] = -V_inv_gp[a] - (V_inv[a * 3 + 0] * wt_dc[0] +
                                                  V_inv[a * 3 + 1] * wt_dc[1] +
                                                  V_inv[a * 3 + 2] * wt_dc[2]);
                    }
                }
            });

            // Candidate state update using SE(3) exponential retraction for camera extrinsics.
            for (std::size_t c = 0; c < n_cams; ++c) {
                if (c < fixed_cams) {
                    for (int i = 0; i < 3; ++i) {
                        rvecs_cand[c * 3 + static_cast<std::size_t>(i)] =
                            result.rvecs[c * 3 + static_cast<std::size_t>(i)];
                        tvecs_cand[c * 3 + static_cast<std::size_t>(i)] =
                            result.tvecs[c * 3 + static_cast<std::size_t>(i)];
                    }
                } else {
                    const std::size_t cf = c - fixed_cams;
                    const double* xi = dc.data() + cf * 6;
                    double dT[16]{};
                    slimcv::lie::se3_exp(xi, dT);

                    const double* R_c = R_cams.data() + c * 9;
                    const double* t_c = result.tvecs.data() + c * 3;
                    const double T_c[16] = {
                        R_c[0], R_c[1], R_c[2], t_c[0],
                        R_c[3], R_c[4], R_c[5], t_c[1],
                        R_c[6], R_c[7], R_c[8], t_c[2],
                        0.0,    0.0,    0.0,    1.0
                    };
                    double T_new[16]{};
                    slimcv::lie::se3_compose(dT, T_c, T_new);

                    const double R_new[9] = {
                        T_new[0], T_new[1], T_new[2],
                        T_new[4], T_new[5], T_new[6],
                        T_new[8], T_new[9], T_new[10]
                    };
                    slimcv::lie::so3_log(R_new, rvecs_cand.data() + c * 3);
                    tvecs_cand[c * 3 + 0] = T_new[3];
                    tvecs_cand[c * 3 + 1] = T_new[7];
                    tvecs_cand[c * 3 + 2] = T_new[11];
                }
            }

            K_cand = result.K;
            if (opts.optimize_intrinsics) {
                K_cand[0] += dc[cam_pose_dim + 0];
                K_cand[4] += dc[cam_pose_dim + 1];
                K_cand[2] += dc[cam_pose_dim + 2];
                K_cand[5] += dc[cam_pose_dim + 3];
            }

            dist_cand = result.dist_coeffs;
            if (opts.optimize_distortion) {
                for (std::size_t k = 0; k < d_dist; ++k) {
                    dist_cand[k] += dc[cam_pose_dim + d_intr + k];
                }
            }

            for (std::size_t i = 0; i < n_points * 3; ++i) {
                pts_cand[i] = result.points_3d[i] + dp_pts[i];
            }

            const double step_norm = std::sqrt(
                (cam_dim > 0 ? dot_vec(dc.data(), dc.data(), cam_dim) : 0.0) +
                dot_vec(dp_pts.data(), dp_pts.data(), n_points * 3));
            const double state_norm = std::sqrt(
                dot_vec(result.rvecs.data(), result.rvecs.data(), n_cams * 3) +
                dot_vec(result.tvecs.data(), result.tvecs.data(), n_cams * 3) +
                dot_vec(result.points_3d.data(), result.points_3d.data(), n_points * 3));

            double cost_cand = 0.0;
            double rmse_cand = 0.0;
            if (!eval_state(rvecs_cand, tvecs_cand, K_cand, dist_cand, pts_cand,
                            all_initial_z_pos, cost_cand, rmse_cand)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            const double actual_red = cost - cost_cand;
            double pred_red = 0.0;
            for (std::size_t i = 0; i < cam_dim; ++i) {
                pred_red += 0.5 * dc[i] * (lambda * Dc_all[i] * dc[i] - gc_all[i]);
            }
            for (std::size_t i = 0; i < n_points * 3; ++i) {
                pred_red += 0.5 * dp_pts[i] * (lambda * Dp_all[i] * dp_pts[i] - gp_all[i]);
            }
            if (!(pred_red > 0.0)) {
                const double g_dot_d =
                    (cam_dim > 0 ? dot_vec(gc_all.data(), dc.data(), cam_dim) : 0.0) +
                    dot_vec(gp_all.data(), dp_pts.data(), n_points * 3);
                pred_red = std::max(1e-30, -g_dot_d);
            }

            if (actual_red > 0.0) {
                const double rho = actual_red / pred_red;
                result.rvecs.swap(rvecs_cand);
                result.tvecs.swap(tvecs_cand);
                result.K = K_cand;
                result.dist_coeffs.swap(dist_cand);
                result.points_3d.swap(pts_cand);
                cost = cost_cand;
                rmse = rmse_cand;
                result.final_rmse = rmse;
                result.iterations += 1;

                const double t_val = 2.0 * rho - 1.0;
                lambda = std::max(1e-15, lambda * std::max(1.0 / 3.0, 1.0 - t_val * t_val * t_val));
                nu = 2.0;
                accepted = true;

                if ((actual_red <= opts.ftol * std::max(1e-12, cost) && rho > 0.25 &&
                     pred_red <= opts.ftol * std::max(1e-12, cost)) ||
                    (step_norm <= opts.xtol * (opts.xtol + state_norm) && rho > 0.1)) {
                    result.converged = true;
                }
                break;
            }

            lambda *= nu;
            nu *= 2.0;
        }

        if (result.converged || !accepted) {
            break;
        }
    }

    return result;
}

}  // namespace slimcv::calib3d
