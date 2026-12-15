#include "slimcv/calib3d.hpp"
#include "slimcv/linalg.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::calib3d {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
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

inline void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
}

// Evaluates distorted normalized coordinates (xd, yd) from undistorted normalized (x, y)
// and optionally the 2x2 Jacobian d(xd, yd) / d(x, y) (row-major 4 doubles).
void distort_pinhole(double x, double y, const double d[8], double& xd, double& yd, double* J_xy = nullptr) noexcept {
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

void undistort_pinhole_point(double xd_target, double yd_target, const double d[8],
                             int max_iters, double tol, double& x_out, double& y_out) noexcept {
    bool all_zero = true;
    for (int i = 0; i < 8; ++i) {
        if (d[i] != 0.0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        x_out = xd_target;
        y_out = yd_target;
        return;
    }

    double x = xd_target;
    double y = yd_target;
    const double tol_sq = tol * tol;

    for (int iter = 0; iter < max_iters; ++iter) {
        double xd = 0.0, yd = 0.0;
        double J[4]{};
        distort_pinhole(x, y, d, xd, yd, J);
        const double ex = xd - xd_target;
        const double ey = yd - yd_target;
        if (ex * ex + ey * ey <= tol_sq) break;

        const double det = J[0] * J[3] - J[1] * J[2];
        double dx = 0.0, dy = 0.0;
        if (std::abs(det) > 1e-15) {
            const double inv_det = 1.0 / det;
            dx = -(J[3] * ex - J[1] * ey) * inv_det;
            dy = -(-J[2] * ex + J[0] * ey) * inv_det;
        } else {
            // Fixed-point fallback if Jacobian is nearly singular
            const double r2 = x * x + y * y;
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const double c_rad = (1.0 + d[0] * r2 + d[1] * r4 + d[4] * r6) /
                                 (1.0 + d[5] * r2 + d[6] * r4 + d[7] * r6);
            const double xy = x * y;
            const double dx_tan = 2.0 * d[2] * xy + d[3] * (r2 + 2.0 * x * x);
            const double dy_tan = d[2] * (r2 + 2.0 * y * y) + 2.0 * d[3] * xy;
            const double inv_c = (std::abs(c_rad) > 1e-12) ? (1.0 / c_rad) : 1.0;
            dx = (xd_target - dx_tan) * inv_c - x;
            dy = (yd_target - dy_tan) * inv_c - y;
        }
        x += dx;
        y += dy;
        if (dx * dx + dy * dy <= tol_sq) break;
    }
    x_out = x;
    y_out = y;
}

void undistort_fisheye_point(double xd_target, double yd_target, const double k[4],
                             int max_iters, double tol, double& x_out, double& y_out) noexcept {
    const double rd = std::hypot(xd_target, yd_target);
    if (rd < 1e-12) {
        x_out = xd_target;
        y_out = yd_target;
        return;
    }

    double theta = rd;
    for (int iter = 0; iter < max_iters; ++iter) {
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double f = theta * (1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8) - rd;
        if (std::abs(f) <= tol) break;
        const double df = 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
        if (std::abs(df) <= 1e-15) break;
        const double step = f / df;
        theta -= step;
        if (std::abs(step) <= tol) break;
    }

    // Clamp theta away from pi/2 singularity for normalized projection
    const double cos_t = std::cos(theta);
    const double sin_t = std::sin(theta);
    if (std::abs(cos_t) < 1e-12) {
        const double scale = (sin_t >= 0.0 ? 1e12 : -1e12) / rd;
        x_out = xd_target * scale;
        y_out = yd_target * scale;
        return;
    }
    const double ru = sin_t / cos_t;
    const double scale = ru / rd;
    x_out = xd_target * scale;
    y_out = yd_target * scale;
}

// Hartley 2D isotropic normalization for planar calibration homography estimation.
bool hartley_norm_2d(const double* pts, std::size_t stride, std::size_t n, double T[9], double T_inv[9]) {
    if (n == 0) return false;
    double cx = 0.0, cy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = pts[i * stride];
        const double y = pts[i * stride + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        cx += x;
        cy += y;
    }
    cx /= static_cast<double>(n);
    cy /= static_cast<double>(n);

    double rms_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = pts[i * stride] - cx;
        const double dy = pts[i * stride + 1] - cy;
        rms_sq += dx * dx + dy * dy;
    }
    const double scale = std::sqrt(rms_sq / (2.0 * static_cast<double>(n)));
    if (!(scale > 1e-12) || !std::isfinite(scale)) return false;
    const double inv_s = 1.0 / scale;
    T[0] = inv_s; T[1] = 0.0;   T[2] = -cx * inv_s;
    T[3] = 0.0;   T[4] = inv_s; T[5] = -cy * inv_s;
    T[6] = 0.0;   T[7] = 0.0;   T[8] = 1.0;

    T_inv[0] = scale; T_inv[1] = 0.0;   T_inv[2] = cx;
    T_inv[3] = 0.0;   T_inv[4] = scale; T_inv[5] = cy;
    T_inv[6] = 0.0;   T_inv[7] = 0.0;   T_inv[8] = 1.0;
    return true;
}

// Planar homography from 3D (X, Y, *) to 2D (u, v) via normalized DLT + 10-step LM polish.
bool estimate_planar_homography(const double* obj_pts, const double* img_pts, std::size_t n, double H_out[9]) {
    if (n < 4) return false;
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_norm_2d(obj_pts, 3, n, T1, T1_inv)) return false;
    if (!hartley_norm_2d(img_pts, 2, n, T2, T2_inv)) return false;

    std::vector<double> A(2 * n * 9, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = T1[0] * obj_pts[3 * i] + T1[2];
        const double y = T1[4] * obj_pts[3 * i + 1] + T1[5];
        const double u = T2[0] * img_pts[2 * i] + T2[2];
        const double v = T2[4] * img_pts[2 * i + 1] + T2[5];

        double* r0 = A.data() + (2 * i) * 9;
        r0[3] = -x; r0[4] = -y; r0[5] = -1.0;
        r0[6] = v * x; r0[7] = v * y; r0[8] = v;

        double* r1 = A.data() + (2 * i + 1) * 9;
        r1[0] = x; r1[1] = y; r1[2] = 1.0;
        r1[6] = -u * x; r1[7] = -u * y; r1[8] = -u;
    }

    // The 8x9 four-corner system needs full Vt: a thin SVD omits its null vector.
    const std::size_t rows = 2 * n;
    std::vector<double> u_mat(rows * std::min(rows, std::size_t{9}));
    double s_vec[9], vt_mat[9 * 9];
    if (!slimcv::linalg::svd(A.data(), rows, 9, u_mat.data(), s_vec, vt_mat, rows < 9)) {
        return false;
    }
    const double cutoff = s_vec[0] * std::numeric_limits<double>::epsilon() * std::max(rows, std::size_t{9});
    if (!(s_vec[7] > cutoff)) return false;  // Fewer than eight independent constraints.

    const double* h_hat = vt_mat + 8 * 9;
    double tmp[9];
    mat3_mul(h_hat, T1, tmp);
    mat3_mul(T2_inv, tmp, H_out);

    // Normalize H_out[8] = 1 when possible, then polish with a few LM steps on forward reprojection error
    double norm_sq = 0.0;
    for (int i = 0; i < 9; ++i) norm_sq += H_out[i] * H_out[i];
    const double norm = std::sqrt(norm_sq);
    if (!(norm > 1e-15)) return false;

    if (std::abs(H_out[8]) > 1e-10 * norm) {
        const double inv_h8 = 1.0 / H_out[8];
        for (int i = 0; i < 8; ++i) H_out[i] *= inv_h8;
        H_out[8] = 1.0;

        double h[8];
        for (int i = 0; i < 8; ++i) h[i] = H_out[i];
        auto eval_err = [&](const double p[8]) -> double {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double x = obj_pts[3 * i], y = obj_pts[3 * i + 1];
                const double u = img_pts[2 * i], v = img_pts[2 * i + 1];
                const double z = p[6] * x + p[7] * y + 1.0;
                if (std::abs(z) <= 1e-9) return std::numeric_limits<double>::infinity();
                const double dx = (p[0] * x + p[1] * y + p[2]) / z - u;
                const double dy = (p[3] * x + p[4] * y + p[5]) / z - v;
                s += dx * dx + dy * dy;
            }
            return s;
        };
        double cur_err = eval_err(h);
        double lambda = 1e-3;
        for (int iter = 0; iter < 10 && std::isfinite(cur_err); ++iter) {
            double JtJ[64]{};
            double Jtr[8]{};
            for (std::size_t i = 0; i < n; ++i) {
                const double x = obj_pts[3 * i], y = obj_pts[3 * i + 1];
                const double u = img_pts[2 * i], v = img_pts[2 * i + 1];
                const double X = h[0] * x + h[1] * y + h[2];
                const double Y = h[3] * x + h[4] * y + h[5];
                const double Z = h[6] * x + h[7] * y + 1.0;
                if (std::abs(Z) <= 1e-9) continue;
                const double invZ = 1.0 / Z;
                const double invZ2 = invZ * invZ;
                const double rx = X * invZ - u;
                const double ry = Y * invZ - v;
                const double jx[8] = {x * invZ, y * invZ, invZ, 0.0, 0.0, 0.0, -x * X * invZ2, -y * X * invZ2};
                const double jy[8] = {0.0, 0.0, 0.0, x * invZ, y * invZ, invZ, -x * Y * invZ2, -y * Y * invZ2};
                for (int r = 0; r < 8; ++r) {
                    Jtr[r] -= jx[r] * rx + jy[r] * ry;
                    for (int c = r; c < 8; ++c) {
                        JtJ[r * 8 + c] += jx[r] * jx[c] + jy[r] * jy[c];
                    }
                }
            }
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < r; ++c) JtJ[r * 8 + c] = JtJ[c * 8 + r];
                JtJ[r * 8 + r] += lambda * std::max(1e-6, JtJ[r * 8 + r]);
            }
            double delta[8];
            if (!slimcv::linalg::solve(JtJ, 8, Jtr, 1, delta)) {
                lambda *= 10.0;
                continue;
            }
            double cand[8];
            double step_sq = 0.0;
            for (int r = 0; r < 8; ++r) {
                cand[r] = h[r] + delta[r];
                step_sq += delta[r] * delta[r];
            }
            const double new_err = eval_err(cand);
            if (new_err < cur_err) {
                for (int r = 0; r < 8; ++r) h[r] = cand[r];
                cur_err = new_err;
                lambda = std::max(lambda * 0.3, 1e-9);
                if (step_sq <= 1e-22) break;
            } else {
                lambda *= 5.0;
            }
        }
        for (int i = 0; i < 8; ++i) H_out[i] = h[i];
        H_out[8] = 1.0;
    } else {
        const double inv = 1.0 / norm;
        for (int i = 0; i < 9; ++i) H_out[i] *= inv;
    }
    return true;
}

void zhang_v_row(const double H[9], int p, int q, double v[6]) noexcept {
    const double hp0 = H[0 * 3 + p], hp1 = H[1 * 3 + p], hp2 = H[2 * 3 + p];
    const double hq0 = H[0 * 3 + q], hq1 = H[1 * 3 + q], hq2 = H[2 * 3 + q];
    v[0] = hp0 * hq0;
    v[1] = hp0 * hq1 + hp1 * hq0;
    v[2] = hp1 * hq1;
    v[3] = hp2 * hq0 + hp0 * hq2;
    v[4] = hp2 * hq1 + hp1 * hq2;
    v[5] = hp2 * hq2;
}

bool extract_intrinsics_zhang(
    const std::vector<std::array<double, 9>>& homographies,
    bool fix_skew,
    double K_out[9]) {
    const std::size_t m = homographies.size();
    const std::size_t cols = fix_skew ? 5 : 6;
    if (2 * m < cols) return false;

    std::vector<double> V(2 * m * cols, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        double v12[6], v11[6], v22[6];
        zhang_v_row(homographies[k].data(), 0, 1, v12);
        zhang_v_row(homographies[k].data(), 0, 0, v11);
        zhang_v_row(homographies[k].data(), 1, 1, v22);

        double* r0 = V.data() + (2 * k) * cols;
        double* r1 = V.data() + (2 * k + 1) * cols;
        if (fix_skew) {
            r0[0] = v12[0]; r0[1] = v12[2]; r0[2] = v12[3]; r0[3] = v12[4]; r0[4] = v12[5];
            r1[0] = v11[0] - v22[0];
            r1[1] = v11[2] - v22[2];
            r1[2] = v11[3] - v22[3];
            r1[3] = v11[4] - v22[4];
            r1[4] = v11[5] - v22[5];
        } else {
            for (std::size_t c = 0; c < 6; ++c) {
                r0[c] = v12[c];
                r1[c] = v11[c] - v22[c];
            }
        }
    }

    std::vector<double> u_mat(2 * m * cols);
    std::vector<double> s_vec(cols);
    std::vector<double> vt_mat(cols * cols);
    if (!slimcv::linalg::svd(V.data(), 2 * m, cols, u_mat.data(), s_vec.data(), vt_mat.data(), false)) {
        return false;
    }

    const double* b_raw = vt_mat.data() + (cols - 1) * cols;
    double B[6]{};
    if (fix_skew) {
        B[0] = b_raw[0]; B[1] = 0.0; B[2] = b_raw[1];
        B[3] = b_raw[2]; B[4] = b_raw[3]; B[5] = b_raw[4];
    } else {
        for (int i = 0; i < 6; ++i) B[i] = b_raw[i];
    }
    if (B[0] < 0.0) {
        for (int i = 0; i < 6; ++i) B[i] = -B[i];
    }

    const double B11 = B[0], B12 = B[1], B22 = B[2], B13 = B[3], B23 = B[4], B33 = B[5];
    const double denom = B11 * B22 - B12 * B12;
    if (!(B11 > 1e-18) || !(denom > 1e-18)) return false;

    const double v0 = (B12 * B13 - B11 * B23) / denom;
    const double lambda = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11;
    if (!(lambda > 1e-18)) return false;

    const double fx = std::sqrt(lambda / B11);
    const double fy = std::sqrt(lambda * B11 / denom);
    const double skew = fix_skew ? 0.0 : (-B12 * fx * fx * fy / lambda);
    const double cx = skew * v0 / fy - B13 * fx * fx / lambda;

    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(v0) ||
        !(fx > 1.0) || !(fy > 1.0)) {
        return false;
    }

    K_out[0] = fx;  K_out[1] = skew; K_out[2] = cx;
    K_out[3] = 0.0; K_out[4] = fy;   K_out[5] = v0;
    K_out[6] = 0.0; K_out[7] = 0.0;  K_out[8] = 1.0;
    return true;
}

bool extract_intrinsics_bouguet(
    const std::vector<std::array<double, 9>>& homographies,
    std::span<const double* const> image_points_views,
    std::span<const std::size_t> point_counts,
    const CalibrateOptions& opts,
    double K_out[9]) {
    double cx = 0.0, cy = 0.0;
    if (opts.image_width > 0 && opts.image_height > 0) {
        cx = 0.5 * static_cast<double>(opts.image_width - 1);
        cy = 0.5 * static_cast<double>(opts.image_height - 1);
    } else {
        std::size_t total = 0;
        for (std::size_t v = 0; v < image_points_views.size(); ++v) {
            for (std::size_t i = 0; i < point_counts[v]; ++i) {
                cx += image_points_views[v][2 * i];
                cy += image_points_views[v][2 * i + 1];
                ++total;
            }
        }
        if (total == 0) return false;
        cx /= static_cast<double>(total);
        cy /= static_cast<double>(total);
    }

    const std::size_t m = homographies.size();
    std::vector<double> A(2 * m * 2, 0.0);
    std::vector<double> b(2 * m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        const double* H = homographies[k].data();
        // Centered homography: h_row0 - cx*h_row2, h_row1 - cy*h_row2
        const double h1[3] = {H[0] - cx * H[6], H[3] - cy * H[6], H[6]};
        const double h2[3] = {H[1] - cx * H[7], H[4] - cy * H[7], H[7]};
        A[2 * (2 * k) + 0] = h1[0] * h2[0];
        A[2 * (2 * k) + 1] = h1[1] * h2[1];
        b[2 * k] = -h1[2] * h2[2];

        A[2 * (2 * k + 1) + 0] = h1[0] * h1[0] - h2[0] * h2[0];
        A[2 * (2 * k + 1) + 1] = h1[1] * h1[1] - h2[1] * h2[1];
        b[2 * k + 1] = -(h1[2] * h1[2] - h2[2] * h2[2]);
    }
    double sol[2]{};
    if (!slimcv::linalg::lstsq(A.data(), 2 * m, 2, b.data(), 1, sol) ||
        !(sol[0] > 0.0) || !(sol[1] > 0.0)) {
        const double f_guess = std::max(500.0, std::max(cx, cy) * 1.5);
        K_out[0] = f_guess; K_out[1] = 0.0;     K_out[2] = cx;
        K_out[3] = 0.0;     K_out[4] = f_guess; K_out[5] = cy;
        K_out[6] = 0.0;     K_out[7] = 0.0;     K_out[8] = 1.0;
        return true;
    }
    const double fx = 1.0 / std::sqrt(sol[0]);
    const double fy = 1.0 / std::sqrt(sol[1]);
    K_out[0] = fx;  K_out[1] = 0.0; K_out[2] = cx;
    K_out[3] = 0.0; K_out[4] = fy;  K_out[5] = cy;
    K_out[6] = 0.0; K_out[7] = 0.0; K_out[8] = 1.0;
    return std::isfinite(fx) && std::isfinite(fy);
}

bool extrinsics_from_homography(const double K_inv[9], const double H[9],
                                double rvec[3], double tvec[3]) {
    const double h1[3] = {H[0], H[3], H[6]};
    const double h2[3] = {H[1], H[4], H[7]};
    const double h3[3] = {H[2], H[5], H[8]};

    double r1[3], r2[3], t[3];
    for (int i = 0; i < 3; ++i) {
        r1[i] = K_inv[3 * i] * h1[0] + K_inv[3 * i + 1] * h1[1] + K_inv[3 * i + 2] * h1[2];
        r2[i] = K_inv[3 * i] * h2[0] + K_inv[3 * i + 1] * h2[1] + K_inv[3 * i + 2] * h2[2];
        t[i]  = K_inv[3 * i] * h3[0] + K_inv[3 * i + 1] * h3[1] + K_inv[3 * i + 2] * h3[2];
    }
    const double n1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
    const double n2 = std::sqrt(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]);
    if (!(n1 > 1e-12) || !(n2 > 1e-12)) return false;

    double lambda = 0.5 * (1.0 / n1 + 1.0 / n2);
    if (t[2] * lambda < 0.0) lambda = -lambda;
    for (int i = 0; i < 3; ++i) {
        r1[i] *= lambda;
        r2[i] *= lambda;
        t[i]  *= lambda;
    }
    const double r3[3] = {
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0]
    };
    const double Q[9] = {
        r1[0], r2[0], r3[0],
        r1[1], r2[1], r3[1],
        r1[2], r2[2], r3[2]
    };
    double U[9], S[3], Vt[9];
    if (!slimcv::linalg::svd(Q, 3, 3, U, S, Vt, true)) return false;
    double R[9];
    mat3_mul(U, Vt, R);
    double det_r = 0.0;
    slimcv::linalg::det(R, 3, det_r);
    if (det_r < 0.0) {
        U[2] = -U[2]; U[5] = -U[5]; U[8] = -U[8];
        mat3_mul(U, Vt, R);
    }
    slimcv::lie::so3_log(R, rvec);
    tvec[0] = t[0]; tvec[1] = t[1]; tvec[2] = t[2];
    return true;
}

}  // namespace

DistortionModel parse_distortion_model(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "pinhole" || key == "brown_conrady" || key == "brown-conrady" || key == "radtan") {
        return DistortionModel::pinhole;
    }
    if (key == "fisheye" || key == "kannala_brandt" || key == "kannala-brandt") {
        return DistortionModel::fisheye;
    }
    throw std::invalid_argument("Unsupported distortion model: '" + name + "'");
}

bool project_points(
    const double* pts3d,
    std::size_t n,
    const double R[9],
    const double t[3],
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts2d_out,
    double* jac_out,
    const double* rvec_for_jac) {
    if (!R || !t || !K) return false;
    if (n == 0) return true;
    if (!pts3d || !pts2d_out) return false;
    if (jac_out && !rvec_for_jac) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(skew)) {
        return false;
    }

    double dp[8]{};
    double df[4]{};
    if (model == DistortionModel::pinhole) {
        unpack_pinhole_dist(dist, dp);
    } else {
        unpack_fisheye_dist(dist, df);
    }

    const std::size_t n_dist = dist.size();
    const std::size_t jac_cols = 10 + n_dist;

    double J_l[9]{};
    if (jac_out) {
        slimcv::lie::so3_left_jacobian(rvec_for_jac, J_l);
    }

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n, (n >= 2048 ? threads : 1), [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double Xw = pts3d[3 * i + 0];
            const double Yw = pts3d[3 * i + 1];
            const double Zw = pts3d[3 * i + 2];

            const double rx = R[0] * Xw + R[1] * Yw + R[2] * Zw;
            const double ry = R[3] * Xw + R[4] * Yw + R[5] * Zw;
            const double rz = R[6] * Xw + R[7] * Yw + R[8] * Zw;

            const double X = rx + t[0];
            const double Y = ry + t[1];
            const double Z = rz + t[2];

            double xd = 0.0, yd = 0.0;
            double dxd_dXc[3]{}, dyd_dXc[3]{};
            double dxd_ddist[8]{}, dyd_ddist[8]{};

            if (model == DistortionModel::pinhole) {
                const double Z_safe = (std::abs(Z) > 1e-12) ? Z : std::copysign(1e-12, Z == 0.0 ? 1.0 : Z);
                const double inv_Z = 1.0 / Z_safe;
                const double xp = X * inv_Z;
                const double yp = Y * inv_Z;
                double J_buf[4]{};
                distort_pinhole(xp, yp, dp, xd, yd, jac_out ? J_buf : nullptr);

                if (jac_out) {
                    // d(xp, yp)/d(X, Y, Z)
                    const double dxp_dX = inv_Z, dxp_dZ = -xp * inv_Z;
                    const double dyp_dY = inv_Z, dyp_dZ = -yp * inv_Z;
                    dxd_dXc[0] = J_buf[0] * dxp_dX;
                    dxd_dXc[1] = J_buf[1] * dyp_dY;
                    dxd_dXc[2] = J_buf[0] * dxp_dZ + J_buf[1] * dyp_dZ;

                    dyd_dXc[0] = J_buf[2] * dxp_dX;
                    dyd_dXc[1] = J_buf[3] * dyp_dY;
                    dyd_dXc[2] = J_buf[2] * dxp_dZ + J_buf[3] * dyp_dZ;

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
            } else {
                // Kannala-Brandt fisheye
                const double rc = std::hypot(X, Y);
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
                    if (jac_out) {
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

                        dxd_ddist[0] = (t3 * inv_rc) * X;
                        dxd_ddist[1] = (t5 * inv_rc) * X;
                        dxd_ddist[2] = (t7 * inv_rc) * X;
                        dxd_ddist[3] = (t9 * inv_rc) * X;
                        dyd_ddist[0] = (t3 * inv_rc) * Y;
                        dyd_ddist[1] = (t5 * inv_rc) * Y;
                        dyd_ddist[2] = (t7 * inv_rc) * Y;
                        dyd_ddist[3] = (t9 * inv_rc) * Y;
                    }
                } else {
                    const double Z_safe = (std::abs(Z) > 1e-12) ? Z : std::copysign(1e-12, Z == 0.0 ? 1.0 : Z);
                    const double inv_Z = 1.0 / Z_safe;
                    xd = X * inv_Z;
                    yd = Y * inv_Z;
                    if (jac_out) {
                        dxd_dXc[0] = inv_Z; dxd_dXc[1] = 0.0;   dxd_dXc[2] = -xd * inv_Z;
                        dyd_dXc[0] = 0.0;   dyd_dXc[1] = inv_Z; dyd_dXc[2] = -yd * inv_Z;
                    }
                }
            }

            pts2d_out[2 * i + 0] = fx * xd + skew * yd + cx;
            pts2d_out[2 * i + 1] = fy * yd + cy;

            if (jac_out) {
                const double du_dXc[3] = {
                    fx * dxd_dXc[0] + skew * dyd_dXc[0],
                    fx * dxd_dXc[1] + skew * dyd_dXc[1],
                    fx * dxd_dXc[2] + skew * dyd_dXc[2]
                };
                const double dv_dXc[3] = {
                    fy * dyd_dXc[0],
                    fy * dyd_dXc[1],
                    fy * dyd_dXc[2]
                };

                // d(R*Xw)/d(rvec) = -[rx, ry, rz]_x * J_l
                const double neg_rx_hat[9] = {
                     0.0,  rz, -ry,
                    -rz,  0.0,  rx,
                     ry, -rx,  0.0
                };
                double dXc_dw[9];
                mat3_mul(neg_rx_hat, J_l, dXc_dw);

                double* row_u = jac_out + (2 * i) * jac_cols;
                double* row_v = jac_out + (2 * i + 1) * jac_cols;

                for (int c = 0; c < 3; ++c) {
                    row_u[c] = du_dXc[0] * dXc_dw[c] + du_dXc[1] * dXc_dw[3 + c] + du_dXc[2] * dXc_dw[6 + c];
                    row_v[c] = dv_dXc[0] * dXc_dw[c] + dv_dXc[1] * dXc_dw[3 + c] + dv_dXc[2] * dXc_dw[6 + c];
                    row_u[3 + c] = du_dXc[c];
                    row_v[3 + c] = dv_dXc[c];
                }
                // [fx, fy, cx, cy]
                row_u[6] = xd;  row_u[7] = 0.0; row_u[8] = 1.0; row_u[9] = 0.0;
                row_v[6] = 0.0; row_v[7] = yd;  row_v[8] = 0.0; row_v[9] = 1.0;

                for (std::size_t k = 0; k < n_dist; ++k) {
                    if (k < 8) {
                        row_u[10 + k] = fx * dxd_ddist[k] + skew * dyd_ddist[k];
                        row_v[10 + k] = fy * dyd_ddist[k];
                    } else {
                        row_u[10 + k] = 0.0;
                        row_v[10 + k] = 0.0;
                    }
                }
            }
        }
    });
    return true;
}

bool project_points_rvec(
    const double* pts3d,
    std::size_t n,
    const double rvec[3],
    const double t[3],
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts2d_out,
    double* jac_out) {
    if (!rvec) return false;
    double R[9];
    slimcv::lie::so3_exp(rvec, R);
    return project_points(pts3d, n, R, t, K, dist, model, pts2d_out, jac_out, rvec);
}

bool undistort_points(
    const double* pts2d,
    std::size_t n,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double* pts_out,
    const double* R_rect,
    const double* P_new,
    int max_iters,
    double tol) {
    if (!K) return false;
    if (n == 0) return true;
    if (!pts2d || !pts_out) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    if (std::abs(fx) <= 1e-15 || std::abs(fy) <= 1e-15 || !std::isfinite(fx) || !std::isfinite(fy)) {
        return false;
    }

    double dp[8]{}, df[4]{};
    if (model == DistortionModel::pinhole) {
        unpack_pinhole_dist(dist, dp);
    } else {
        unpack_fisheye_dist(dist, df);
    }

    double PR[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    bool has_PR = false;
    if (R_rect != nullptr && P_new != nullptr) {
        mat3_mul(P_new, R_rect, PR);
        has_PR = true;
    } else if (R_rect != nullptr) {
        std::copy_n(R_rect, 9, PR);
        has_PR = true;
    } else if (P_new != nullptr) {
        std::copy_n(P_new, 9, PR);
        has_PR = true;
    }

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n, (n >= 2048 ? threads : 1), [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double u = pts2d[2 * i + 0];
            const double v = pts2d[2 * i + 1];
            const double yd = (v - cy) / fy;
            const double xd = (u - cx - skew * yd) / fx;

            double x = xd, y = yd;
            if (model == DistortionModel::pinhole) {
                undistort_pinhole_point(xd, yd, dp, max_iters, tol, x, y);
            } else {
                undistort_fisheye_point(xd, yd, df, max_iters, tol, x, y);
            }

            if (has_PR) {
                const double px = PR[0] * x + PR[1] * y + PR[2];
                const double py = PR[3] * x + PR[4] * y + PR[5];
                const double pz = PR[6] * x + PR[7] * y + PR[8];
                const double inv_pz = (std::abs(pz) > 1e-15) ? (1.0 / pz) : 1.0;
                pts_out[2 * i + 0] = px * inv_pz;
                pts_out[2 * i + 1] = py * inv_pz;
            } else {
                pts_out[2 * i + 0] = x;
                pts_out[2 * i + 1] = y;
            }
        }
    });
    return true;
}

template <typename MapT>
bool init_undistort_rectify_map_impl(
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* R_rect,
    const double* P_new,
    std::size_t height,
    std::size_t width,
    MapT* map_y_out,
    MapT* map_x_out) {
    if (!K) return false;
    if (height == 0 || width == 0) return true;
    if (!map_y_out || !map_x_out) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    const double* P_eff = P_new ? P_new : K;
    double PR[9];
    if (R_rect != nullptr) {
        mat3_mul(P_eff, R_rect, PR);
    } else {
        std::copy_n(P_eff, 9, PR);
    }

    double iR[9];
    if (!slimcv::linalg::inv(PR, 3, iR)) {
        return false;
    }

    double dp[8]{}, df[4]{};
    if (model == DistortionModel::pinhole) {
        unpack_pinhole_dist(dist, dp);
    } else {
        unpack_fisheye_dist(dist, df);
    }

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(height, (height * width >= 4096 ? threads : 1),
        [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
            for (std::size_t v = r_begin; v < r_end; ++v) {
                const double vd = static_cast<double>(v);
                const double x0 = iR[1] * vd + iR[2];
                const double y0 = iR[4] * vd + iR[5];
                const double z0 = iR[7] * vd + iR[8];
                MapT* my_row = map_y_out + v * width;
                MapT* mx_row = map_x_out + v * width;

                for (std::size_t u = 0; u < width; ++u) {
                    const double ud = static_cast<double>(u);
                    const double X = iR[0] * ud + x0;
                    const double Y = iR[3] * ud + y0;
                    const double Z = iR[6] * ud + z0;

                    double xd = 0.0, yd = 0.0;
                    if (model == DistortionModel::pinhole) {
                        const double inv_Z = (std::abs(Z) > 1e-12) ? (1.0 / Z) : 1e12;
                        distort_pinhole(X * inv_Z, Y * inv_Z, dp, xd, yd);
                    } else {
                        const double rc = std::hypot(X, Y);
                        if (rc > 1e-12) {
                            const double theta = std::atan2(rc, Z);
                            const double t2 = theta * theta;
                            const double t4 = t2 * t2;
                            const double theta_d = theta * (1.0 + df[0] * t2 + df[1] * t4 +
                                                            df[2] * t4 * t2 + df[3] * t4 * t4);
                            const double scale = theta_d / rc;
                            xd = scale * X;
                            yd = scale * Y;
                        } else {
                            const double inv_Z = (std::abs(Z) > 1e-12) ? (1.0 / Z) : 1e12;
                            xd = X * inv_Z;
                            yd = Y * inv_Z;
                        }
                    }

                    mx_row[u] = static_cast<MapT>(fx * xd + skew * yd + cx);
                    my_row[u] = static_cast<MapT>(fy * yd + cy);
                }
            }
        });
    return true;
}

bool init_undistort_rectify_map(
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* R_rect,
    const double* P_new,
    std::size_t height,
    std::size_t width,
    double* map_y_out,
    double* map_x_out) {
    return init_undistort_rectify_map_impl<double>(
        K, dist, model, R_rect, P_new, height, width, map_y_out, map_x_out);
}

bool init_undistort_rectify_map_f32(
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* R_rect,
    const double* P_new,
    std::size_t height,
    std::size_t width,
    float* map_y_out,
    float* map_x_out) {
    return init_undistort_rectify_map_impl<float>(
        K, dist, model, R_rect, P_new, height, width, map_y_out, map_x_out);
}

bool undistort_image(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* new_K,
    const RemapOptions& remap_opts) {
    if (!src || !dst || !K || height == 0 || width == 0 || channels == 0) return false;
    std::vector<double> map_y(height * width);
    std::vector<double> map_x(height * width);
    if (!init_undistort_rectify_map(K, dist, model, nullptr, new_K, height, width,
                                    map_y.data(), map_x.data())) {
        return false;
    }
    return slimcv::remap_2d_into(
        src, map_y.data(), map_x.data(), dst,
        pixel_type, PixelType::float64, pixel_type,
        height, width, channels, height, width, remap_opts);
}

namespace {

// A measurement depends only on the shared camera and its own six pose
// parameters. Accumulate just those blocks, in the original u, v residual order.
struct CameraNormalEquations {
    std::vector<double> H, g, diagonal;

    explicit CameraNormalEquations(std::size_t n) : H(n * n), g(n), diagonal(n) {}

    void add_point(std::size_t shared, std::size_t pose, const double* pu, const double* pv,
                   const double* cu, const double* cv, double ru, double rv, bool gradient_only) {
        const std::size_t n = g.size();
        auto add_column = [&](std::size_t j, double u, double v, std::size_t first_pose_col) {
            g[j] = (g[j] + u * ru) + v * rv;
            if (gradient_only) return;
            double* row = H.data() + j * n;
            for (std::size_t k = j; k < shared; ++k) {
                row[k] = (row[k] + u * cu[k]) + v * cv[k];
            }
            for (std::size_t k = first_pose_col; k < 6; ++k) {
                row[pose + k] = (row[pose + k] + u * pu[k]) + v * pv[k];
            }
        };
        for (std::size_t k = 0; k < shared; ++k) add_column(k, cu[k], cv[k], 0);
        for (std::size_t k = 0; k < 6; ++k) add_column(pose + k, pu[k], pv[k], k);
    }

    // Retain the undamped normal matrix in the upper triangle for retries
    // and predicted reduction. Factor into the unused strict lower triangle,
    // keeping the camera-first Cholesky and substitution order of dense LM.
    bool solve(double lambda, double* step) {
        const std::size_t n = g.size();
        for (std::size_t i = 0; i < n; ++i) {
            double* row = H.data() + i * n;
            double d = row[i] + lambda * std::max(row[i], 1e-6);
            double rhs = -g[i];
            for (std::size_t j = 0; j < i; ++j) {
                const double* prev = H.data() + j * n;
                double s = prev[i];
                for (std::size_t k = 0; k < j; ++k) s -= row[k] * prev[k];
                row[j] = s / diagonal[j];
                d -= row[j] * row[j];
                rhs -= row[j] * step[j];
            }
            if (!(d > 0.0) || !std::isfinite(d)) return false;
            diagonal[i] = std::sqrt(d);
            step[i] = rhs / diagonal[i];
        }
        for (std::size_t i = n; i-- > 0;) {
            double rhs = step[i];
            for (std::size_t k = i + 1; k < n; ++k) rhs -= H[k * n + i] * step[k];
            step[i] = rhs / diagonal[i];
            if (!std::isfinite(step[i])) return false;
        }
        return true;
    }

    double predicted_reduction(const double* step) const {
        const std::size_t n = g.size();
        double gs = 0.0, sHs = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            double row_dot = 0.0;
            for (std::size_t k = 0; k < j; ++k) row_dot += H[k * n + j] * step[k];
            for (std::size_t k = j; k < n; ++k) row_dot += H[j * n + k] * step[k];
            sHs += step[j] * row_dot;
            gs += g[j] * step[j];
        }
        const double predicted = -gs - 0.5 * sHs;
        return predicted > 0.0 ? predicted : std::max(1e-30, -gs);
    }
};

// Unbounded, unit-weight Nielsen LM. A trial writes compact per-view
// Jacobians once; on acceptance they are already available for the next step.
// On rejection the old normal equations suffice for a new damping value.
bool refine_camera(std::span<const double* const> object_views,
                   std::span<const double* const> image_views,
                   std::span<const std::size_t> counts, std::size_t total_pts,
                   const CalibrateOptions& opts, std::size_t n_dist,
                   std::vector<double>& x, double& cost) {
    const std::size_t n_intr = opts.fix_skew ? 4 : 5;
    const std::size_t shared = n_intr + n_dist;
    const std::size_t cols = 10 + n_dist;
    const std::size_t n = x.size();
    auto finite = [](const std::vector<double>& values) {
        return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
    };
    if (!finite(x)) throw std::invalid_argument("x0 must be finite");

    std::vector<double> residuals(2 * total_pts), jac(2 * total_pts * cols);
    std::vector<double> du_skew(opts.fix_skew ? 0 : total_pts);
    auto evaluate = [&](const double* p, double& value) {
        const double K[9] = {p[0], opts.fix_skew ? 0.0 : p[4], p[2],
                             0.0, p[1], p[3], 0.0, 0.0, 1.0};
        const std::span<const double> dist(p + n_intr, n_dist);
        value = 0.0;
        std::size_t row = 0;
        for (std::size_t v = 0; v < counts.size(); ++v) {
            const double* pose = p + shared + 6 * v;
            double* r = residuals.data() + row;
            if (!project_points_rvec(object_views[v], counts[v], pose, pose + 3, K, dist,
                                     opts.model, r, jac.data() + row * cols)) return false;
            if (!opts.fix_skew) {
                for (std::size_t i = 0; i < counts[v]; ++i) {
                    du_skew[row / 2 + i] = std::abs(p[1]) > 1e-12 ? (r[2 * i + 1] - p[3]) / p[1] : 0.0;
                }
            }
            for (std::size_t i = 0; i < 2 * counts[v]; ++i) {
                r[i] -= image_views[v][i];
                if (!std::isfinite(r[i])) return false;
                value += 0.5 * (r[i] * r[i]);
            }
            row += 2 * counts[v];
        }
        return true;
    };
    if (!evaluate(x.data(), cost) || !finite(jac) || !finite(du_skew)) {
        throw std::runtime_error("Non-finite residual or Jacobian at initial point");
    }
    if (opts.max_iters == 0) return false;

    CameraNormalEquations eq(n);
    std::vector<double> candidate(n), step(n);
    constexpr double tol = 1e-12;
    double lambda = 1e-3;
    for (std::size_t iter = 0;; ++iter) {
        // As in dense LM, a final accepted step gets a gradient convergence
        // check even if it exhausted the iteration budget.
        const bool final = iter == opts.max_iters || (iter && (!finite(jac) || !finite(du_skew)));
        if (iter) {
            std::fill(eq.g.begin(), eq.g.end(), 0.0);
            if (!final) std::fill(eq.H.begin(), eq.H.end(), 0.0);
        }
        std::size_t row = 0;
        for (std::size_t v = 0; v < counts.size(); ++v) {
            for (std::size_t i = 0; i < counts[v]; ++i, row += 2) {
                const double* pu = jac.data() + row * cols;
                const double* pv = pu + cols;
                // project_points packs [pose, fx, fy, cx, cy, distortion].
                const double* cu = pu + 6;
                const double* cv = pv + 6;
                double su[5 + 8], sv[5 + 8];
                if (!opts.fix_skew) {
                    std::copy_n(cu, 4, su);
                    std::copy_n(cv, 4, sv);
                    su[4] = du_skew[row / 2];
                    sv[4] = 0.0;
                    std::copy_n(cu + 4, n_dist, su + 5);
                    std::copy_n(cv + 4, n_dist, sv + 5);
                    cu = su;
                    cv = sv;
                }
                eq.add_point(shared, shared + 6 * v, pu, pv, cu, cv, residuals[row], residuals[row + 1], final);
            }
        }
        double gnorm = 0.0;
        for (double g : eq.g) gnorm = std::max(gnorm, std::abs(g));
        if (gnorm <= tol) return true;
        if (final) return false;

        double x_sq = 0.0;
        for (double p : x) x_sq += p * p;
        const double step_tol = tol * (tol + std::sqrt(x_sq));
        bool accepted = false;
        for (double nu = 2.0; lambda <= 1e16; lambda *= nu, nu *= 2.0) {
            if (!eq.solve(lambda, step.data())) continue;
            double step_sq = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                candidate[j] = x[j] + step[j];
                step[j] = candidate[j] - x[j];
                step_sq += step[j] * step[j];
            }
            const double step_norm = std::sqrt(step_sq);
            if (step_norm <= step_tol * 1e-3 && gnorm <= tol * 100.0) return true;

            double new_cost;
            if (!evaluate(candidate.data(), new_cost) || !std::isfinite(new_cost)) continue;
            const double actual = cost - new_cost;
            if (!(actual > 0.0)) continue;
            const double predicted = eq.predicted_reduction(step.data());
            const double rho = actual / predicted;
            x.swap(candidate);
            cost = new_cost;
            const double t = 2.0 * rho - 1.0;
            lambda = std::max(1e-15, lambda * std::max(1.0 / 3.0, 1.0 - t * t * t));
            const double cost_tol = tol * std::max(1e-12, cost);
            if ((actual <= cost_tol && rho > 0.25 && predicted <= cost_tol) ||
                (step_norm <= step_tol && rho > 0.1)) return true;
            accepted = true;
            break;
        }
        if (!accepted) return false;
    }
}

}  // namespace

CalibrateResult calibrate_camera(
    std::span<const double* const> object_points_views,
    std::span<const double* const> image_points_views,
    std::span<const std::size_t> point_counts,
    const CalibrateOptions& opts) {
    CalibrateResult out;
    const std::size_t n_views = object_points_views.size();
    if (n_views < 2 || image_points_views.size() != n_views || point_counts.size() != n_views) {
        return out;
    }

    std::size_t total_pts = 0;
    std::vector<std::array<double, 9>> homographies(n_views);
    for (std::size_t v = 0; v < n_views; ++v) {
        if (!object_points_views[v] || !image_points_views[v] || point_counts[v] < 4) {
            return out;
        }
        if (!estimate_planar_homography(object_points_views[v], image_points_views[v],
                                        point_counts[v], homographies[v].data())) {
            return out;
        }
        total_pts += point_counts[v];
    }

    double K[9]{};
    if (!extract_intrinsics_zhang(homographies, opts.fix_skew, K)) {
        if (!extract_intrinsics_bouguet(homographies, image_points_views, point_counts, opts, K)) {
            return out;
        }
    }

    double K_inv[9]{};
    if (!slimcv::linalg::inv(K, 3, K_inv)) return out;

    const std::size_t max_dist = (opts.model == DistortionModel::pinhole) ? 8 : 4;
    const std::size_t n_dist = std::min(opts.n_dist, max_dist);
    const std::size_t n_intr = opts.fix_skew ? 4 : 5;
    const std::size_t shared = n_intr + n_dist;
    std::vector<double> x(shared + 6 * n_views);
    x[0] = K[0];
    x[1] = K[4];
    x[2] = K[2];
    x[3] = K[5];
    if (!opts.fix_skew) x[4] = K[1];
    for (std::size_t v = 0; v < n_views; ++v) {
        double* pose = x.data() + shared + 6 * v;
        if (!extrinsics_from_homography(K_inv, homographies[v].data(), pose, pose + 3)) return out;
    }

    // Initial linear [k1, k2] estimate for pinhole when n_dist >= 2
    if (opts.model == DistortionModel::pinhole && n_dist >= 2) {
        std::vector<double> D_mat(2 * total_pts * 2, 0.0);
        std::vector<double> d_rhs(2 * total_pts, 0.0);
        std::size_t row = 0;
        const double cx = K[2], cy = K[5];
        for (std::size_t v = 0; v < n_views; ++v) {
            const double* pose = x.data() + shared + 6 * v;
            double* proj = d_rhs.data() + row;
            project_points_rvec(object_points_views[v], point_counts[v], pose, pose + 3, K, {},
                                DistortionModel::pinhole, proj);
            for (std::size_t i = 0; i < point_counts[v]; ++i) {
                const double u_hat = proj[2 * i + 0];
                const double v_hat = proj[2 * i + 1];
                const double du_c = u_hat - cx;
                const double dv_c = v_hat - cy;
                const double x_n = du_c / K[0];
                const double y_n = dv_c / K[4];
                const double r2 = x_n * x_n + y_n * y_n;
                const double r4 = r2 * r2;
                D_mat[2 * row + 0] = du_c * r2;
                D_mat[2 * row + 1] = du_c * r4;
                d_rhs[row] = image_points_views[v][2 * i + 0] - u_hat;
                ++row;
                D_mat[2 * row + 0] = dv_c * r2;
                D_mat[2 * row + 1] = dv_c * r4;
                d_rhs[row] = image_points_views[v][2 * i + 1] - v_hat;
                ++row;
            }
        }
        double k12[2]{};
        if (slimcv::linalg::lstsq(D_mat.data(), 2 * total_pts, 2, d_rhs.data(), 1, k12) &&
            std::isfinite(k12[0]) && std::isfinite(k12[1])) {
            x[n_intr] = std::clamp(k12[0], -2.0, 2.0);
            x[n_intr + 1] = std::clamp(k12[1], -2.0, 2.0);
        }
    }

    double cost;
    const bool converged = refine_camera(object_points_views, image_points_views, point_counts,
                                         total_pts, opts, n_dist, x, cost);
    const double* xf = x.data();
    const double skew_f = opts.fix_skew ? 0.0 : xf[4];
    out.camera_matrix = {
        xf[0], skew_f, xf[2],
        0.0,   xf[1],  xf[3],
        0.0,   0.0,    1.0
    };
    out.dist_coeffs.assign(xf + n_intr, xf + n_intr + n_dist);
    out.rvecs.resize(n_views);
    out.tvecs.resize(n_views);
    for (std::size_t v = 0; v < n_views; ++v) {
        const std::size_t off = shared + 6 * v;
        out.rvecs[v] = {xf[off + 0], xf[off + 1], xf[off + 2]};
        out.tvecs[v] = {xf[off + 3], xf[off + 4], xf[off + 5]};
    }
    out.rms = std::sqrt((2.0 * cost) / static_cast<double>(total_pts));
    out.converged = converged || out.rms < 1e-6;
    return out;
}

}  // namespace slimcv::calib3d
