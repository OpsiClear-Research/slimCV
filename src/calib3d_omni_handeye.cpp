#include "slimcv/calib3d_slam.hpp"

#include "execution.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/optimize.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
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

bool all_finite(const double* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    double out[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[3 * r + c] =
                A[3 * r + 0] * B[0 + c] +
                A[3 * r + 1] * B[3 + c] +
                A[3 * r + 2] * B[6 + c];
        }
    }
    std::copy_n(out, 9, C);
}

void unpack_pinhole_dist(std::span<const double> dist, double d[8]) noexcept {
    for (int i = 0; i < 8; ++i) {
        d[i] = (static_cast<std::size_t>(i) < dist.size()) ? dist[static_cast<std::size_t>(i)] : 0.0;
    }
}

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
            const double r2 = x * x + y * y;
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const double num = 1.0 + d[0] * r2 + d[1] * r4 + d[4] * r6;
            const double den = 1.0 + d[5] * r2 + d[6] * r4 + d[7] * r6;
            const double c_rad = (std::abs(num) > 1e-12) ? (den / num) : 1.0;
            dx = (xd_target * c_rad) - x;
            dy = (yd_target * c_rad) - y;
        }
        x += dx;
        y += dy;
        if (dx * dx + dy * dy <= tol_sq) break;
    }
    x_out = x;
    y_out = y;
}

void quat_mul(const double a[4], const double b[4], double out[4]) noexcept {
    out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    out[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    out[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    out[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

void quat_conj(const double q[4], double out[4]) noexcept {
    out[0] = q[0];
    out[1] = -q[1];
    out[2] = -q[2];
    out[3] = -q[3];
}

void se3_pose_inv(const double R[9], const double t[3], double R_inv[9], double t_inv[3]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_inv[3 * r + c] = R[3 * c + r];
        }
    }
    for (int r = 0; r < 3; ++r) {
        t_inv[r] = -(R_inv[3 * r + 0] * t[0] + R_inv[3 * r + 1] * t[1] + R_inv[3 * r + 2] * t[2]);
    }
}

void se3_pose_compose(
    const double R1[9], const double t1[3],
    const double R2[9], const double t2[3],
    double R_out[9], double t_out[3]) noexcept {
    mat3_mul(R1, R2, R_out);
    for (int r = 0; r < 3; ++r) {
        t_out[r] = R1[3 * r + 0] * t2[0] + R1[3 * r + 1] * t2[1] + R1[3 * r + 2] * t2[2] + t1[r];
    }
}

// Compute homography H mapping src (X, Y) -> dst (x, y) via normalized DLT.
bool estimate_homography_dlt(
    const double* src_xy,
    const double* dst_xy,
    std::size_t n,
    double H_out[9]) {
    if (n < 4) return false;

    double sx_mean = 0.0, sy_mean = 0.0, dx_mean = 0.0, dy_mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sx_mean += src_xy[2 * i + 0];
        sy_mean += src_xy[2 * i + 1];
        dx_mean += dst_xy[2 * i + 0];
        dy_mean += dst_xy[2 * i + 1];
    }
    sx_mean /= static_cast<double>(n);
    sy_mean /= static_cast<double>(n);
    dx_mean /= static_cast<double>(n);
    dy_mean /= static_cast<double>(n);

    double s_dist = 0.0, d_dist = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s_dist += std::hypot(src_xy[2 * i + 0] - sx_mean, src_xy[2 * i + 1] - sy_mean);
        d_dist += std::hypot(dst_xy[2 * i + 0] - dx_mean, dst_xy[2 * i + 1] - dy_mean);
    }
    if (s_dist <= 1e-12 || d_dist <= 1e-12) return false;
    const double s_scale = (std::sqrt(2.0) * static_cast<double>(n)) / s_dist;
    const double d_scale = (std::sqrt(2.0) * static_cast<double>(n)) / d_dist;

    const double Ts[9] = {
        s_scale, 0.0, -s_scale * sx_mean,
        0.0, s_scale, -s_scale * sy_mean,
        0.0, 0.0, 1.0
    };
    const double Td_inv[9] = {
        1.0 / d_scale, 0.0, dx_mean,
        0.0, 1.0 / d_scale, dy_mean,
        0.0, 0.0, 1.0
    };

    std::vector<double> A(2 * n * 9, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double X = s_scale * (src_xy[2 * i + 0] - sx_mean);
        const double Y = s_scale * (src_xy[2 * i + 1] - sy_mean);
        const double x = d_scale * (dst_xy[2 * i + 0] - dx_mean);
        const double y = d_scale * (dst_xy[2 * i + 1] - dy_mean);

        double* r0 = A.data() + (2 * i + 0) * 9;
        r0[0] = -X; r0[1] = -Y; r0[2] = -1.0;
        r0[6] = x * X; r0[7] = x * Y; r0[8] = x;

        double* r1 = A.data() + (2 * i + 1) * 9;
        r1[3] = -X; r1[4] = -Y; r1[5] = -1.0;
        r1[6] = y * X; r1[7] = y * Y; r1[8] = y;
    }

    // Solve nullspace of A via SVD of A
    double S[9]{}, Vt[81]{};
    const std::size_t m = 2 * n;
    std::vector<double> U_full(m * m);
    if (!slimcv::linalg::svd(A.data(), m, 9, U_full.data(), S, Vt, true)) {
        return false;
    }
    // Last row of Vt (row 8) is the right singular vector for smallest singular value
    double H_norm[9]{};
    for (int k = 0; k < 9; ++k) {
        H_norm[k] = Vt[8 * 9 + k];
    }

    double tmp[9]{};
    mat3_mul(Td_inv, H_norm, tmp);
    mat3_mul(tmp, Ts, H_out);
    if (std::abs(H_out[8]) > 1e-12) {
        const double inv_h8 = 1.0 / H_out[8];
        for (int k = 0; k < 9; ++k) H_out[k] *= inv_h8;
    }
    return all_finite(H_out, 9);
}

double sample_bilinear(const double* img, std::size_t h, std::size_t w, double x, double y) noexcept {
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const double fx = xc - static_cast<double>(x0);
    const double fy = yc - static_cast<double>(y0);

    const double v00 = img[y0 * w + x0];
    const double v10 = img[y0 * w + x1];
    const double v01 = img[y1 * w + x0];
    const double v11 = img[y1 * w + x1];
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) +
           fy * ((1.0 - fx) * v01 + fx * v11);
}

// Foerstner / Shi-Tomasi gradient-orthogonality subpixel corner refinement in (x, y).
void refine_corner_foerstner(
    const double* img,
    std::size_t h,
    std::size_t w,
    double& x_io,
    double& y_io,
    int win_radius) noexcept {
    if (win_radius <= 0 || h < 5 || w < 5) return;
    if (x_io < 1.0 || x_io > static_cast<double>(w - 2) ||
        y_io < 1.0 || y_io > static_cast<double>(h - 2)) {
        return;
    }

    const double x_init = x_io;
    const double y_init = y_io;
    const double max_shift = std::max(1.5, 0.85 * static_cast<double>(win_radius));
    const double sigma = std::max(1.0, 0.5 * static_cast<double>(win_radius));
    const double inv_2sig2 = 0.5 / (sigma * sigma);

    double cx = x_io;
    double cy = y_io;

    for (int iter = 0; iter < 15; ++iter) {
        double a00 = 0.0, a01 = 0.0, a11 = 0.0;
        double b0 = 0.0, b1 = 0.0;

        for (int dy = -win_radius; dy <= win_radius; ++dy) {
            for (int dx = -win_radius; dx <= win_radius; ++dx) {
                const double px = cx + static_cast<double>(dx);
                const double py = cy + static_cast<double>(dy);
                if (px < 1.0 || px > static_cast<double>(w - 2) ||
                    py < 1.0 || py > static_cast<double>(h - 2)) {
                    continue;
                }
                const double ix = 0.5 * (sample_bilinear(img, h, w, px + 1.0, py) -
                                         sample_bilinear(img, h, w, px - 1.0, py));
                const double iy = 0.5 * (sample_bilinear(img, h, w, px, py + 1.0) -
                                         sample_bilinear(img, h, w, px, py - 1.0));
                const double weight = std::exp(-static_cast<double>(dx * dx + dy * dy) * inv_2sig2);
                const double gxx = weight * ix * ix;
                const double gxy = weight * ix * iy;
                const double gyy = weight * iy * iy;
                a00 += gxx;
                a01 += gxy;
                a11 += gyy;
                b0 += gxx * px + gxy * py;
                b1 += gxy * px + gyy * py;
            }
        }

        const double trace = a00 + a11;
        const double det = a00 * a11 - a01 * a01;
        const double disc = std::sqrt(std::max(0.0, (a00 - a11) * (a00 - a11) + 4.0 * a01 * a01));
        const double lambda_min = 0.5 * (trace - disc);
        if (!(trace > 1e-12) || !(det > 1e-18) || lambda_min <= 0.02 * trace) {
            break;
        }

        const double nx = (a11 * b0 - a01 * b1) / det;
        const double ny = (-a01 * b0 + a00 * b1) / det;
        if (!std::isfinite(nx) || !std::isfinite(ny)) break;

        if (std::hypot(nx - x_init, ny - y_init) > max_shift) {
            break;
        }
        const double step = std::hypot(nx - cx, ny - cy);
        cx = nx;
        cy = ny;
        if (step < 1e-4) break;
    }

    x_io = cx;
    y_io = cy;
}

}  // namespace

// ---------------------------------------------------------------------------
// 2. Mei Unified Omnidirectional Camera Model
// ---------------------------------------------------------------------------

bool project_points_omni(
    const double* pts3d,
    std::size_t n,
    const double R[9],
    const double t[3],
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts2d_out,
    double* jac_out,
    const double* rvec_for_jac) {
    if (!R || !t || !K || !std::isfinite(xi)) return false;
    if (n == 0) return true;
    if (!pts3d || !pts2d_out) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    double d[8]{};
    unpack_pinhole_dist(dist, d);
    const std::size_t n_dist = dist.size();
    const std::size_t jac_cols = 11 + n_dist;

    double J_l[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const bool want_jac = (jac_out != nullptr && rvec_for_jac != nullptr);
    if (want_jac) {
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

            const double Xc = rx + t[0];
            const double Yc = ry + t[1];
            const double Zc = rz + t[2];

            const double r_3d = std::sqrt(Xc * Xc + Yc * Yc + Zc * Zc);
            const double inv_r3d = (r_3d > 1e-15) ? (1.0 / r_3d) : 0.0;
            const double xs = Xc * inv_r3d;
            const double ys = Yc * inv_r3d;
            const double zs = Zc * inv_r3d;

            const double denom = zs + xi;
            const double inv_denom = (std::abs(denom) > 1e-12)
                ? (1.0 / denom)
                : ((denom >= 0.0) ? 1e12 : -1e12);
            const double xu = xs * inv_denom;
            const double yu = ys * inv_denom;

            double xd = 0.0, yd = 0.0;
            double J_dist[4]{};
            distort_pinhole(xu, yu, d, xd, yd, want_jac ? J_dist : nullptr);

            pts2d_out[2 * i + 0] = fx * xd + skew * yd + cx;
            pts2d_out[2 * i + 1] = fy * yd + cy;

            if (want_jac) {
                // d(u, v) / d(xu, yu) = [[fx, skew], [0, fy]] * J_dist
                const double du_dxu = fx * J_dist[0] + skew * J_dist[2];
                const double du_dyu = fx * J_dist[1] + skew * J_dist[3];
                const double dv_dxu = fy * J_dist[2];
                const double dv_dyu = fy * J_dist[3];

                // d(xu, yu) / d(xs, ys, zs)
                const double dxu_dxs = inv_denom;
                const double dxu_dzs = -xs * inv_denom * inv_denom;
                const double dyu_dys = inv_denom;
                const double dyu_dzs = -ys * inv_denom * inv_denom;

                const double du_dxs = du_dxu * dxu_dxs;
                const double du_dys = du_dyu * dyu_dys;
                const double du_dzs = du_dxu * dxu_dzs + du_dyu * dyu_dzs;

                const double dv_dxs = dv_dxu * dxu_dxs;
                const double dv_dys = dv_dyu * dyu_dys;
                const double dv_dzs = dv_dxu * dxu_dzs + dv_dyu * dyu_dzs;

                // d(xs, ys, zs) / d(Xc, Yc, Zc) = (I - Xs * Xs^T) / r_3d
                const double dXs[9] = {
                    (1.0 - xs * xs) * inv_r3d, (-xs * ys) * inv_r3d,       (-xs * zs) * inv_r3d,
                    (-ys * xs) * inv_r3d,       (1.0 - ys * ys) * inv_r3d, (-ys * zs) * inv_r3d,
                    (-zs * xs) * inv_r3d,       (-zs * ys) * inv_r3d,       (1.0 - zs * zs) * inv_r3d
                };

                const double du_dXc[3] = {
                    du_dxs * dXs[0] + du_dys * dXs[3] + du_dzs * dXs[6],
                    du_dxs * dXs[1] + du_dys * dXs[4] + du_dzs * dXs[7],
                    du_dxs * dXs[2] + du_dys * dXs[5] + du_dzs * dXs[8]
                };
                const double dv_dXc[3] = {
                    dv_dxs * dXs[0] + dv_dys * dXs[3] + dv_dzs * dXs[6],
                    dv_dxs * dXs[1] + dv_dys * dXs[4] + dv_dzs * dXs[7],
                    dv_dxs * dXs[2] + dv_dys * dXs[5] + dv_dzs * dXs[8]
                };

                const double neg_rx_hat[9] = {
                     0.0,  rz,  -ry,
                    -rz,   0.0,  rx,
                     ry,  -rx,   0.0
                };
                double dXc_dw[9]{};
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

                // xi: d(xu, yu)/dxi = [-xu * inv_denom, -yu * inv_denom]
                const double dxu_dxi = -xu * inv_denom;
                const double dyu_dxi = -yu * inv_denom;
                row_u[10] = du_dxu * dxu_dxi + du_dyu * dyu_dxi;
                row_v[10] = dv_dxu * dxu_dxi + dv_dyu * dyu_dxi;

                // distortion [k1, k2, p1, p2, k3, k4, k5, k6]
                const double r2 = xu * xu + yu * yu;
                const double r4 = r2 * r2;
                const double r6 = r4 * r2;
                const double num = 1.0 + d[0] * r2 + d[1] * r4 + d[4] * r6;
                const double den = 1.0 + d[5] * r2 + d[6] * r4 + d[7] * r6;
                const double inv_den = (std::abs(den) > 1e-15) ? (1.0 / den) : 1.0;
                const double c_rad = num * inv_den;

                double dxd_dd[8]{}, dyd_dd[8]{};
                dxd_dd[0] = xu * r2 * inv_den; dyd_dd[0] = yu * r2 * inv_den;
                dxd_dd[1] = xu * r4 * inv_den; dyd_dd[1] = yu * r4 * inv_den;
                dxd_dd[2] = 2.0 * xu * yu;     dyd_dd[2] = r2 + 2.0 * yu * yu;
                dxd_dd[3] = r2 + 2.0 * xu * xu; dyd_dd[3] = 2.0 * xu * yu;
                dxd_dd[4] = xu * r6 * inv_den; dyd_dd[4] = yu * r6 * inv_den;
                dxd_dd[5] = -xu * c_rad * r2 * inv_den; dyd_dd[5] = -yu * c_rad * r2 * inv_den;
                dxd_dd[6] = -xu * c_rad * r4 * inv_den; dyd_dd[6] = -yu * c_rad * r4 * inv_den;
                dxd_dd[7] = -xu * c_rad * r6 * inv_den; dyd_dd[7] = -yu * c_rad * r6 * inv_den;

                for (std::size_t k = 0; k < n_dist; ++k) {
                    if (k < 8) {
                        row_u[11 + k] = fx * dxd_dd[k] + skew * dyd_dd[k];
                        row_v[11 + k] = fy * dyd_dd[k];
                    } else {
                        row_u[11 + k] = 0.0;
                        row_v[11 + k] = 0.0;
                    }
                }
            }
        }
    });
    return true;
}

bool project_points_omni_rvec(
    const double* pts3d,
    std::size_t n,
    const double rvec[3],
    const double t[3],
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts2d_out,
    double* jac_out) {
    if (!rvec) return false;
    double R[9]{};
    slimcv::lie::so3_exp(rvec, R);
    return project_points_omni(pts3d, n, R, t, K, xi, dist, pts2d_out, jac_out, rvec);
}

bool undistort_points_omni(
    const double* pts2d,
    std::size_t n,
    const double K[9],
    double xi,
    std::span<const double> dist,
    double* pts_out,
    int max_iters,
    double tol) {
    if (!K || !std::isfinite(xi)) return false;
    if (n == 0) return true;
    if (!pts2d || !pts_out) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    if (std::abs(fx) <= 1e-15 || std::abs(fy) <= 1e-15 || !std::isfinite(fx) || !std::isfinite(fy)) {
        return false;
    }

    double d[8]{};
    unpack_pinhole_dist(dist, d);

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n, (n >= 2048 ? threads : 1), [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double u = pts2d[2 * i + 0];
            const double v = pts2d[2 * i + 1];
            const double yd = (v - cy) / fy;
            const double xd = (u - cx - skew * yd) / fx;

            double xu = xd, yu = yd;
            undistort_pinhole_point(xd, yd, d, max_iters, tol, xu, yu);

            // Lift (xu, yu) back onto unit sphere Xs:
            // zs = (-xi * r^2 + sqrt(1 + (1 - xi^2) * r^2)) / (1 + r^2)
            const double r2 = xu * xu + yu * yu;
            const double disc = std::max(0.0, 1.0 + (1.0 - xi * xi) * r2);
            const double zs = (-xi * r2 + std::sqrt(disc)) / (1.0 + r2);
            const double denom = zs + xi;
            const double xs = xu * denom;
            const double ys = yu * denom;

            const double inv_zs = (std::abs(zs) > 1e-12) ? (1.0 / zs) : ((zs >= 0.0) ? 1e12 : -1e12);
            pts_out[2 * i + 0] = xs * inv_zs;
            pts_out[2 * i + 1] = ys * inv_zs;
        }
    });
    return true;
}

CalibrateOmniResult calibrate_camera_omni(
    std::span<const double* const> object_points_views,
    std::span<const double* const> image_points_views,
    std::span<const std::size_t> point_counts,
    const CalibrateOmniOptions& opts) {
    CalibrateOmniResult out;
    const std::size_t n_views = object_points_views.size();
    if (n_views < 2 || image_points_views.size() != n_views || point_counts.size() != n_views) {
        return out;
    }

    std::size_t total_pts = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        if (!object_points_views[v] || !image_points_views[v] || point_counts[v] < 4) {
            return out;
        }
        total_pts += point_counts[v];
    }

    const double w_img = (opts.image_width > 0) ? static_cast<double>(opts.image_width) : 640.0;
    const double h_img = (opts.image_height > 0) ? static_cast<double>(opts.image_height) : 480.0;
    const double xi0 = std::clamp(std::isfinite(opts.init_xi) ? opts.init_xi : 1.0, 0.0, 5.0);

    // Build candidate initial K matrices
    std::vector<std::array<double, 9>> K_cands;
    if (opts.init_K != nullptr) {
        std::array<double, 9> Kc{};
        std::copy_n(opts.init_K, 9, Kc.data());
        K_cands.push_back(Kc);
    } else {
        const double max_dim = std::max(w_img, h_img);
        const double cx0 = 0.5 * w_img;
        const double cy0 = 0.5 * h_img;
        for (double s : {0.2, 0.35, 0.55, 0.85, 1.25, 1.8, 2.5}) {
            const double f = s * max_dim * (1.0 + xi0);
            K_cands.push_back({f, 0.0, cx0, 0.0, f, cy0, 0.0, 0.0, 1.0});
        }
    }

    const double eye3[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::array<double, 9> best_K = K_cands[0];
    std::vector<std::array<double, 3>> best_rvecs(n_views), best_tvecs(n_views);
    double best_init_err = std::numeric_limits<double>::infinity();

    for (const auto& Kc : K_cands) {
        std::vector<std::array<double, 3>> rvs(n_views), tvs(n_views);
        double sq_sum = 0.0;
        bool ok = true;
        for (std::size_t v = 0; v < n_views; ++v) {
            const std::size_t nv = point_counts[v];
            std::vector<double> norm_pts(2 * nv);
            if (!undistort_points_omni(image_points_views[v], nv, Kc.data(), xi0, {}, norm_pts.data())) {
                ok = false;
                break;
            }
            const PnpResult pnp = solve_pnp_sqpnp(
                object_points_views[v], norm_pts.data(), nv, eye3, {}, DistortionModel::pinhole);
            if (!pnp.success) {
                ok = false;
                break;
            }
            rvs[v] = pnp.rvec;
            tvs[v] = pnp.tvec;

            std::vector<double> proj(2 * nv);
            project_points_omni_rvec(
                object_points_views[v], nv, rvs[v].data(), tvs[v].data(), Kc.data(), xi0, {}, proj.data());
            for (std::size_t i = 0; i < 2 * nv; ++i) {
                const double e = proj[i] - image_points_views[v][i];
                sq_sum += e * e;
            }
        }
        if (ok && std::isfinite(sq_sum) && sq_sum < best_init_err) {
            best_init_err = sq_sum;
            best_K = Kc;
            best_rvecs = std::move(rvs);
            best_tvecs = std::move(tvs);
        }
    }

    if (!std::isfinite(best_init_err)) {
        // Fallback pose initialization with identity rotation and positive Z translation
        best_K = K_cands[0];
        for (std::size_t v = 0; v < n_views; ++v) {
            best_rvecs[v] = {0.0, 0.0, 0.0};
            best_tvecs[v] = {0.0, 0.0, 1.0};
        }
    }

    // Joint LM optimization: params = [fx, fy, cx, cy, xi, k1, k2, p1, p2, rvecs(3*V), tvecs(3*V)]
    constexpr std::size_t n_intr = 5; // fx, fy, cx, cy, xi
    constexpr std::size_t n_dist = 4; // k1, k2, p1, p2
    const std::size_t n_params = n_intr + n_dist + 6 * n_views;
    const std::size_t m_res = 2 * total_pts;

    std::vector<double> x0(n_params, 0.0);
    x0[0] = best_K[0];
    x0[1] = best_K[4];
    x0[2] = best_K[2];
    x0[3] = best_K[5];
    x0[4] = xi0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const std::size_t off = n_intr + n_dist + 6 * v;
        x0[off + 0] = best_rvecs[v][0]; x0[off + 1] = best_rvecs[v][1]; x0[off + 2] = best_rvecs[v][2];
        x0[off + 3] = best_tvecs[v][0]; x0[off + 4] = best_tvecs[v][1]; x0[off + 5] = best_tvecs[v][2];
    }

    std::vector<double> lb(n_params, -1e9);
    std::vector<double> ub(n_params, 1e9);
    lb[0] = 1.0; lb[1] = 1.0;
    lb[2] = -w_img; ub[2] = 2.0 * w_img;
    lb[3] = -h_img; ub[3] = 2.0 * h_img;
    lb[4] = 0.0; ub[4] = 5.0;
    lb[5] = -10.0; ub[5] = 10.0;
    lb[6] = -10.0; ub[6] = 10.0;
    lb[7] = -2.0;  ub[7] = 2.0;
    lb[8] = -2.0;  ub[8] = 2.0;

    // Stage 1: optimize [fx, fy, cx, cy, rvecs, tvecs] with xi = xi0 and dist = 0 fixed
    // so xi does not absorb radial distortion before distortion parameters are unlocked.
    {
        constexpr std::size_t s1_intr = 4;
        const std::size_t s1_params = s1_intr + 6 * n_views;
        std::vector<double> x1(s1_params);
        std::vector<double> lb1(s1_params, -1e9), ub1(s1_params, 1e9);
        for (std::size_t k = 0; k < s1_intr; ++k) {
            x1[k] = x0[k];
            lb1[k] = lb[k];
            ub1[k] = ub[k];
        }
        for (std::size_t k = 0; k < 6 * n_views; ++k) {
            x1[s1_intr + k] = x0[n_intr + n_dist + k];
        }

        const std::size_t local_cols = 11;
        auto fn1 = [&](const double* x, double* residuals, double* jacobian) {
            const double K_cur[9] = {x[0], 0.0, x[2], 0.0, x[1], x[3], 0.0, 0.0, 1.0};
            if (jacobian) std::fill_n(jacobian, m_res * s1_params, 0.0);

            std::size_t pt_off = 0;
            std::vector<double> proj_buf, jac_buf;
            for (std::size_t v = 0; v < n_views; ++v) {
                const std::size_t nv = point_counts[v];
                const std::size_t pose_off = s1_intr + 6 * v;
                proj_buf.resize(2 * nv);
                double* j_loc = nullptr;
                if (jacobian) {
                    jac_buf.resize(2 * nv * local_cols);
                    j_loc = jac_buf.data();
                }
                project_points_omni_rvec(
                    object_points_views[v], nv, x + pose_off, x + pose_off + 3,
                    K_cur, xi0, {}, proj_buf.data(), j_loc);

                const double* obs = image_points_views[v];
                for (std::size_t i = 0; i < nv; ++i) {
                    const std::size_t ru = 2 * (pt_off + i);
                    const std::size_t rv = ru + 1;
                    residuals[ru] = proj_buf[2 * i + 0] - obs[2 * i + 0];
                    residuals[rv] = proj_buf[2 * i + 1] - obs[2 * i + 1];
                    if (jacobian) {
                        const double* lu = j_loc + (2 * i) * local_cols;
                        const double* lv = j_loc + (2 * i + 1) * local_cols;
                        double* gu = jacobian + ru * s1_params;
                        double* gv = jacobian + rv * s1_params;
                        for (int k = 0; k < 4; ++k) {
                            gu[k] = lu[6 + k];
                            gv[k] = lv[6 + k];
                        }
                        for (int k = 0; k < 6; ++k) {
                            gu[pose_off + k] = lu[k];
                            gv[pose_off + k] = lv[k];
                        }
                    }
                }
                pt_off += nv;
            }
        };

        slimcv::optimize::LmOptions lm1;
        lm1.max_iters = std::max<std::size_t>(15, opts.max_iters / 2);
        lm1.ftol = 1e-10;
        lm1.xtol = 1e-10;
        lm1.gtol = 1e-10;
        lm1.init_lambda = 1e-4;
        const auto res1 = slimcv::optimize::levenberg_marquardt(
            m_res, s1_params, x1.data(), fn1, lb1.data(), ub1.data(), lm1, true);
        for (std::size_t k = 0; k < s1_intr; ++k) x0[k] = res1.x[k];
        for (std::size_t k = 0; k < 6 * n_views; ++k) x0[n_intr + n_dist + k] = res1.x[s1_intr + k];
    }

    // Stage 2: joint refinement including xi and distortion [k1, k2, p1, p2]
    const std::size_t local_cols = 11 + n_dist;
    auto fn2 = [&](const double* x, double* residuals, double* jacobian) {
        const double K_cur[9] = {x[0], 0.0, x[2], 0.0, x[1], x[3], 0.0, 0.0, 1.0};
        const double xi_cur = x[4];
        std::span<const double> dist_cur(x + n_intr, n_dist);
        if (jacobian) std::fill_n(jacobian, m_res * n_params, 0.0);

        std::size_t pt_off = 0;
        std::vector<double> proj_buf, jac_buf;
        for (std::size_t v = 0; v < n_views; ++v) {
            const std::size_t nv = point_counts[v];
            const std::size_t pose_off = n_intr + n_dist + 6 * v;
            proj_buf.resize(2 * nv);
            double* j_loc = nullptr;
            if (jacobian) {
                jac_buf.resize(2 * nv * local_cols);
                j_loc = jac_buf.data();
            }
            project_points_omni_rvec(
                object_points_views[v], nv, x + pose_off, x + pose_off + 3,
                K_cur, xi_cur, dist_cur, proj_buf.data(), j_loc);

            const double* obs = image_points_views[v];
            for (std::size_t i = 0; i < nv; ++i) {
                const std::size_t ru = 2 * (pt_off + i);
                const std::size_t rv = ru + 1;
                residuals[ru] = proj_buf[2 * i + 0] - obs[2 * i + 0];
                residuals[rv] = proj_buf[2 * i + 1] - obs[2 * i + 1];
                if (jacobian) {
                    const double* lu = j_loc + (2 * i) * local_cols;
                    const double* lv = j_loc + (2 * i + 1) * local_cols;
                    double* gu = jacobian + ru * n_params;
                    double* gv = jacobian + rv * n_params;
                    for (int k = 0; k < 5; ++k) {
                        gu[k] = lu[6 + k];
                        gv[k] = lv[6 + k];
                    }
                    for (std::size_t k = 0; k < n_dist; ++k) {
                        gu[n_intr + k] = lu[11 + k];
                        gv[n_intr + k] = lv[11 + k];
                    }
                    for (std::size_t k = 0; k < 6; ++k) {
                        gu[pose_off + k] = lu[k];
                        gv[pose_off + k] = lv[k];
                    }
                }
            }
            pt_off += nv;
        }
    };

    slimcv::optimize::LmOptions lm2;
    lm2.max_iters = opts.max_iters;
    lm2.ftol = 1e-10;
    lm2.xtol = 1e-10;
    lm2.gtol = 1e-10;
    lm2.init_lambda = 1e-6;
    const auto res2 = slimcv::optimize::levenberg_marquardt(
        m_res, n_params, x0.data(), fn2, lb.data(), ub.data(), lm2, true);

    const double* xf = res2.x.data();
    out.K = {xf[0], 0.0, xf[2], 0.0, xf[1], xf[3], 0.0, 0.0, 1.0};
    out.xi = xf[4];
    out.dist_coeffs.assign(xf + n_intr, xf + n_intr + n_dist);
    out.rvecs.resize(n_views);
    out.tvecs.resize(n_views);
    for (std::size_t v = 0; v < n_views; ++v) {
        const std::size_t off = n_intr + n_dist + 6 * v;
        out.rvecs[v] = {xf[off + 0], xf[off + 1], xf[off + 2]};
        out.tvecs[v] = {xf[off + 3], xf[off + 4], xf[off + 5]};
    }
    out.rmse = std::sqrt((2.0 * res2.cost) / static_cast<double>(total_pts));
    out.converged = res2.converged || out.rmse < 1e-6;
    return out;
}

// ---------------------------------------------------------------------------
// 3. Hand-Eye Calibration (Tsai-Lenz & Daniilidis)
// ---------------------------------------------------------------------------

HandEyeMethod parse_hand_eye_method(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "tsai" || key == "tsai_lenz") return HandEyeMethod::tsai;
    if (key == "daniilidis") return HandEyeMethod::daniilidis;
    throw std::invalid_argument("Unsupported hand-eye method: '" + name + "' (expected 'tsai' or 'daniilidis')");
}

HandEyeResult calibrate_hand_eye(
    std::size_t n_poses,
    const double* R_gripper2base,
    const double* t_gripper2base,
    const double* R_target2cam,
    const double* t_target2cam,
    HandEyeMethod method) {
    if (n_poses < 3) {
        throw std::invalid_argument("calibrate_hand_eye: at least 3 poses are required");
    }
    if (!R_gripper2base || !t_gripper2base || !R_target2cam || !t_target2cam) {
        throw std::invalid_argument("calibrate_hand_eye: null input pointer");
    }
    if (!all_finite(R_gripper2base, n_poses * 9) ||
        !all_finite(t_gripper2base, n_poses * 3) ||
        !all_finite(R_target2cam, n_poses * 9) ||
        !all_finite(t_target2cam, n_poses * 3)) {
        throw std::invalid_argument("calibrate_hand_eye: inputs contain non-finite values");
    }

    // Generate relative motion pairs A_k * X = X * B_k:
    // A = T_g2b[j]^-1 * T_g2b[i], B = T_t2c[j] * T_t2c[i]^-1.
    struct MotionPair {
        double RA[9]{};
        double tA[3]{};
        double RB[9]{};
        double tB[3]{};
    };
    std::vector<MotionPair> pairs;
    const std::size_t stride = (n_poses <= 60) ? 1 : std::max<std::size_t>(1, n_poses / 40);
    for (std::size_t i = 0; i < n_poses; i += stride) {
        for (std::size_t j = i + 1; j < n_poses; j += stride) {
            const double* Rgi = R_gripper2base + 9 * i;
            const double* tgi = t_gripper2base + 3 * i;
            const double* Rgj = R_gripper2base + 9 * j;
            const double* tgj = t_gripper2base + 3 * j;

            const double* Rci = R_target2cam + 9 * i;
            const double* tci = t_target2cam + 3 * i;
            const double* Rcj = R_target2cam + 9 * j;
            const double* tcj = t_target2cam + 3 * j;

            double Rgj_inv[9]{}, tgj_inv[3]{};
            se3_pose_inv(Rgj, tgj, Rgj_inv, tgj_inv);

            double Rci_inv[9]{}, tci_inv[3]{};
            se3_pose_inv(Rci, tci, Rci_inv, tci_inv);

            MotionPair mp;
            se3_pose_compose(Rgj_inv, tgj_inv, Rgi, tgi, mp.RA, mp.tA);
            se3_pose_compose(Rcj, tcj, Rci_inv, tci_inv, mp.RB, mp.tB);
            pairs.push_back(mp);
        }
    }

    HandEyeResult out;
    if (pairs.empty()) return out;

    if (method == HandEyeMethod::tsai) {
        // Tsai-Lenz: [v_A + v_B]_x * p_X = v_B - v_A, where v = sin(theta/2) * u, p_X = tan(theta_X/2) * u_X
        std::vector<double> M_rot;
        std::vector<double> rhs_rot;
        for (const auto& mp : pairs) {
            double rA[3]{}, rB[3]{};
            slimcv::lie::so3_log(mp.RA, rA);
            slimcv::lie::so3_log(mp.RB, rB);
            const double thA = std::sqrt(rA[0] * rA[0] + rA[1] * rA[1] + rA[2] * rA[2]);
            const double thB = std::sqrt(rB[0] * rB[0] + rB[1] * rB[1] + rB[2] * rB[2]);
            if (thA < 1e-6 || thB < 1e-6) continue;

            const double sA = std::sin(0.5 * thA) / thA;
            const double sB = std::sin(0.5 * thB) / thB;
            const double vA[3] = {sA * rA[0], sA * rA[1], sA * rA[2]};
            const double vB[3] = {sB * rB[0], sB * rB[1], sB * rB[2]};
            const double sum[3] = {vA[0] + vB[0], vA[1] + vB[1], vA[2] + vB[2]};
            double skew[9]{};
            slimcv::lie::so3_hat(sum, skew);
            for (int k = 0; k < 9; ++k) M_rot.push_back(skew[k]);
            rhs_rot.push_back(vB[0] - vA[0]);
            rhs_rot.push_back(vB[1] - vA[1]);
            rhs_rot.push_back(vB[2] - vA[2]);
        }

        const std::size_t n_rot_eq = rhs_rot.size();
        if (n_rot_eq < 6) {
            throw std::runtime_error("calibrate_hand_eye (tsai): insufficient rotational motion");
        }

        double pX[3]{};
        if (!slimcv::linalg::lstsq(M_rot.data(), n_rot_eq, 3, rhs_rot.data(), 1, pX) ||
            !all_finite(pX, 3)) {
            throw std::runtime_error("calibrate_hand_eye (tsai): rotation least-squares failed");
        }

        const double p_sq = pX[0] * pX[0] + pX[1] * pX[1] + pX[2] * pX[2];
        const double wX = 1.0 / std::sqrt(1.0 + p_sq);
        const double qX[4] = {wX, wX * pX[0], wX * pX[1], wX * pX[2]};
        slimcv::lie::quat_to_rot(qX, out.R.data());

        // Solve (RA_k - I) * t_X = R_X * tB_k - tA_k
        const std::size_t m_pairs = pairs.size();
        std::vector<double> A_tr(3 * m_pairs * 3, 0.0);
        std::vector<double> b_tr(3 * m_pairs, 0.0);
        for (std::size_t k = 0; k < m_pairs; ++k) {
            const auto& mp = pairs[k];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    A_tr[(3 * k + r) * 3 + c] = mp.RA[3 * r + c] - ((r == c) ? 1.0 : 0.0);
                }
                const double rxtb = out.R[3 * r + 0] * mp.tB[0] +
                                    out.R[3 * r + 1] * mp.tB[1] +
                                    out.R[3 * r + 2] * mp.tB[2];
                b_tr[3 * k + r] = rxtb - mp.tA[r];
            }
        }
        if (!slimcv::linalg::lstsq(A_tr.data(), 3 * m_pairs, 3, b_tr.data(), 1, out.t.data()) ||
            !all_finite(out.t.data(), 3)) {
            throw std::runtime_error("calibrate_hand_eye (tsai): translation least-squares failed");
        }
        out.success = true;
        return out;
    }

    // Daniilidis (1999) dual quaternion SVD
    const std::size_t m_pairs = pairs.size();
    std::vector<double> T_mat(6 * m_pairs * 8, 0.0);
    for (std::size_t k = 0; k < m_pairs; ++k) {
        const auto& mp = pairs[k];
        double qA[4]{}, qB[4]{};
        slimcv::lie::rot_to_quat(mp.RA, qA);
        slimcv::lie::rot_to_quat(mp.RB, qB);

        const double tAq[4] = {0.0, mp.tA[0], mp.tA[1], mp.tA[2]};
        const double tBq[4] = {0.0, mp.tB[0], mp.tB[1], mp.tB[2]};
        double qpA[4]{}, qpB[4]{};
        quat_mul(tAq, qA, qpA);
        quat_mul(tBq, qB, qpB);
        for (int i = 0; i < 4; ++i) {
            qpA[i] *= 0.5;
            qpB[i] *= 0.5;
        }

        const double* a = qA + 1;
        const double* b = qB + 1;
        const double* ap = qpA + 1;
        const double* bp = qpB + 1;

        const double a_sub_b[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        const double a_add_b[3] = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
        const double ap_sub_bp[3] = {ap[0] - bp[0], ap[1] - bp[1], ap[2] - bp[2]};
        const double ap_add_bp[3] = {ap[0] + bp[0], ap[1] + bp[1], ap[2] + bp[2]};

        double skew_ab[9]{}, skew_apbp[9]{};
        slimcv::lie::so3_hat(a_add_b, skew_ab);
        slimcv::lie::so3_hat(ap_add_bp, skew_apbp);

        for (int r = 0; r < 3; ++r) {
            double* row_top = T_mat.data() + (6 * k + r) * 8;
            row_top[0] = a_sub_b[r];
            row_top[1] = skew_ab[3 * r + 0];
            row_top[2] = skew_ab[3 * r + 1];
            row_top[3] = skew_ab[3 * r + 2];

            double* row_bot = T_mat.data() + (6 * k + 3 + r) * 8;
            row_bot[0] = ap_sub_bp[r];
            row_bot[1] = skew_apbp[3 * r + 0];
            row_bot[2] = skew_apbp[3 * r + 1];
            row_bot[3] = skew_apbp[3 * r + 2];
            row_bot[4] = a_sub_b[r];
            row_bot[5] = skew_ab[3 * r + 0];
            row_bot[6] = skew_ab[3 * r + 1];
            row_bot[7] = skew_ab[3 * r + 2];
        }
    }

    const std::size_t rows = 6 * m_pairs;
    std::vector<double> U(rows * 8);
    double S[8]{}, Vt[64]{};
    if (!slimcv::linalg::svd(T_mat.data(), rows, 8, U.data(), S, Vt, false)) {
        throw std::runtime_error("calibrate_hand_eye (daniilidis): SVD failed");
    }

    // Last two rows of Vt: v7 (row 6) and v8 (row 7)
    const double* u1 = Vt + 6 * 8;
    const double* v1 = Vt + 6 * 8 + 4;
    const double* u2 = Vt + 7 * 8;
    const double* v2 = Vt + 7 * 8 + 4;

    auto dot4 = [](const double a[4], const double b[4]) noexcept {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    };

    const double u1u1 = dot4(u1, u1), u1u2 = dot4(u1, u2), u2u2 = dot4(u2, u2);
    const double u1v1 = dot4(u1, v1), u2v2 = dot4(u2, v2);
    const double u1v2_u2v1 = dot4(u1, v2) + dot4(u2, v1);

    double alpha = 0.0, beta = 0.0;
    auto eval_candidate = [&](double a, double b, double& norm_u_sq) -> bool {
        const double nu2 = a * a * u1u1 + 2.0 * a * b * u1u2 + b * b * u2u2;
        if (nu2 <= 1e-18 || !std::isfinite(nu2)) return false;
        norm_u_sq = nu2;
        return true;
    };

    if (std::abs(u1v1) >= std::abs(u2v2) && std::abs(u1v1) > 1e-14) {
        // a_q * s^2 + b_q * s + c_q = 0, s = alpha / beta
        const double disc = u1v2_u2v1 * u1v2_u2v1 - 4.0 * u1v1 * u2v2;
        if (disc < -1e-9) {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): degenerate dual quaternion system");
        }
        const double sd = std::sqrt(std::max(0.0, disc));
        const double s_cands[2] = {
            (-u1v2_u2v1 + sd) / (2.0 * u1v1),
            (-u1v2_u2v1 - sd) / (2.0 * u1v1)
        };
        double best_nu = -1.0;
        double best_s = 0.0;
        for (double s : s_cands) {
            double nu = 0.0;
            if (eval_candidate(s, 1.0, nu) && nu > best_nu) {
                best_nu = nu;
                best_s = s;
            }
        }
        if (best_nu <= 0.0) {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): failed to normalize quaternion");
        }
        beta = 1.0 / std::sqrt(best_nu);
        alpha = best_s * beta;
    } else if (std::abs(u2v2) > 1e-14) {
        // c_q * s^2 + b_q * s + a_q = 0, s = beta / alpha
        const double disc = u1v2_u2v1 * u1v2_u2v1 - 4.0 * u1v1 * u2v2;
        if (disc < -1e-9) {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): degenerate dual quaternion system");
        }
        const double sd = std::sqrt(std::max(0.0, disc));
        const double s_cands[2] = {
            (-u1v2_u2v1 + sd) / (2.0 * u2v2),
            (-u1v2_u2v1 - sd) / (2.0 * u2v2)
        };
        double best_nu = -1.0;
        double best_s = 0.0;
        for (double s : s_cands) {
            double nu = 0.0;
            if (eval_candidate(1.0, s, nu) && nu > best_nu) {
                best_nu = nu;
                best_s = s;
            }
        }
        if (best_nu <= 0.0) {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): failed to normalize quaternion");
        }
        alpha = 1.0 / std::sqrt(best_nu);
        beta = best_s * alpha;
    } else if (std::abs(u1v2_u2v1) > 1e-14) {
        // Linear equation u1v2_u2v1 * alpha * beta = 0 -> alpha=0 or beta=0
        double nu1 = 0.0, nu2 = 0.0;
        const bool ok1 = eval_candidate(1.0, 0.0, nu1);
        const bool ok2 = eval_candidate(0.0, 1.0, nu2);
        if (ok1 && (!ok2 || nu1 >= nu2)) {
            alpha = 1.0 / std::sqrt(nu1);
            beta = 0.0;
        } else if (ok2) {
            alpha = 0.0;
            beta = 1.0 / std::sqrt(nu2);
        } else {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): null rotation part");
        }
    } else {
        double nu1 = 0.0, nu2 = 0.0;
        if (eval_candidate(1.0, 0.0, nu1)) {
            alpha = 1.0 / std::sqrt(nu1);
        } else if (eval_candidate(0.0, 1.0, nu2)) {
            beta = 1.0 / std::sqrt(nu2);
        } else {
            throw std::runtime_error("calibrate_hand_eye (daniilidis): degenerate rotation motions");
        }
    }

    double qX[4]{}, qpX[4]{};
    for (int i = 0; i < 4; ++i) {
        qX[i] = alpha * u1[i] + beta * u2[i];
        qpX[i] = alpha * v1[i] + beta * v2[i];
    }
    if (qX[0] < 0.0) {
        for (int i = 0; i < 4; ++i) {
            qX[i] = -qX[i];
            qpX[i] = -qpX[i];
        }
    }

    slimcv::lie::quat_to_rot(qX, out.R.data());
    double qX_conj[4]{}, tq[4]{};
    quat_conj(qX, qX_conj);
    quat_mul(qpX, qX_conj, tq);
    out.t[0] = 2.0 * tq[1];
    out.t[1] = 2.0 * tq[2];
    out.t[2] = 2.0 * tq[3];
    out.success = all_finite(out.R.data(), 9) && all_finite(out.t.data(), 3);
    return out;
}

// ---------------------------------------------------------------------------
// 4. ChArUco Board Detection & Pose Estimation
// ---------------------------------------------------------------------------

CharucoCornersResult detect_charuco_corners(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t n_markers,
    const double* marker_corners,
    const int* marker_ids,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    int subpix_win) {
    if (!image) {
        throw std::invalid_argument("detect_charuco_corners: null image pointer");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("detect_charuco_corners: empty image");
    }
    if (squares_x < 2 || squares_y < 2) {
        throw std::invalid_argument("detect_charuco_corners: squares_x and squares_y must be >= 2");
    }
    if (!std::isfinite(square_length) || square_length <= 0.0 ||
        !std::isfinite(marker_length) || marker_length <= 0.0 || marker_length >= square_length) {
        throw std::invalid_argument("detect_charuco_corners: invalid square_length or marker_length");
    }
    if (subpix_win < 0) {
        throw std::invalid_argument("detect_charuco_corners: subpix_win must be non-negative");
    }

    CharucoCornersResult out;
    if (n_markers == 0 || !marker_corners || !marker_ids) {
        return out;
    }

    // Map marker_id -> (row_sq, col_sq) using OpenCV standard: (r + c) % 2 == 1
    std::vector<std::pair<int, int>> marker_sq;
    std::vector<std::vector<int>> sq_to_marker_id(
        static_cast<std::size_t>(squares_y),
        std::vector<int>(static_cast<std::size_t>(squares_x), -1));
    for (int r = 0; r < squares_y; ++r) {
        for (int c = 0; c < squares_x; ++c) {
            if ((r + c) % 2 == 1) {
                const int mid = static_cast<int>(marker_sq.size());
                sq_to_marker_id[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] = mid;
                marker_sq.emplace_back(r, c);
            }
        }
    }
    const int total_markers = static_cast<int>(marker_sq.size());

    // Auto-detect (x, y) vs (row, col) ordering from marker quad orientation:
    // In front-facing (x, y) pixels, (TR - TL) x (BL - TL) > 0; in (row, col) it is < 0.
    double signed_area_sum = 0.0;
    for (std::size_t m = 0; m < n_markers; ++m) {
        if (marker_ids[m] < 0 || marker_ids[m] >= total_markers) continue;
        const double* c = marker_corners + 8 * m;
        const double dx1 = c[2] - c[0], dy1 = c[3] - c[1];
        const double dx2 = c[6] - c[0], dy2 = c[7] - c[1];
        signed_area_sum += dx1 * dy2 - dy1 * dx2;
    }
    const bool swap_rc_to_xy = (signed_area_sum < 0.0);

    const double margin = 0.5 * (square_length - marker_length);

    struct MarkerInfo {
        std::array<double, 8> img_xy{};
        std::array<double, 8> board_xy{};
        std::array<double, 9> H{};
        bool has_H = false;
    };
    std::map<int, MarkerInfo> detected;
    std::vector<double> all_board_xy;
    std::vector<double> all_img_xy;

    for (std::size_t m = 0; m < n_markers; ++m) {
        const int id = marker_ids[m];
        if (id < 0 || id >= total_markers) continue;
        const double* raw = marker_corners + 8 * m;
        if (!all_finite(raw, 8)) continue;

        MarkerInfo info;
        for (int k = 0; k < 4; ++k) {
            const double c0 = raw[2 * k + 0];
            const double c1 = raw[2 * k + 1];
            info.img_xy[2 * k + 0] = swap_rc_to_xy ? c1 : c0;
            info.img_xy[2 * k + 1] = swap_rc_to_xy ? c0 : c1;
        }

        const auto [rsq, csq] = marker_sq[static_cast<std::size_t>(id)];
        const double x0 = static_cast<double>(csq) * square_length + margin;
        const double y0 = static_cast<double>(rsq) * square_length + margin;
        const double x1 = x0 + marker_length;
        const double y1 = y0 + marker_length;

        info.board_xy = {x0, y0, x1, y0, x1, y1, x0, y1};
        info.has_H = estimate_homography_dlt(info.board_xy.data(), info.img_xy.data(), 4, info.H.data());

        all_board_xy.insert(all_board_xy.end(), info.board_xy.begin(), info.board_xy.end());
        all_img_xy.insert(all_img_xy.end(), info.img_xy.begin(), info.img_xy.end());
        detected[id] = info;
    }

    if (detected.empty()) {
        return out;
    }

    double H_global[9]{};
    const bool has_global_H = estimate_homography_dlt(
        all_board_xy.data(), all_img_xy.data(), all_board_xy.size() / 2, H_global);

    auto project_by_H = [](const double H[9], double X, double Y, double& x_out, double& y_out) noexcept {
        const double w = H[6] * X + H[7] * Y + H[8];
        if (std::abs(w) <= 1e-12) return false;
        x_out = (H[0] * X + H[1] * Y + H[2]) / w;
        y_out = (H[3] * X + H[4] * Y + H[5]) / w;
        return std::isfinite(x_out) && std::isfinite(y_out);
    };

    const int n_cx = squares_x - 1;
    const int n_cy = squares_y - 1;
    for (int cy = 0; cy < n_cy; ++cy) {
        for (int cx = 0; cx < n_cx; ++cx) {
            const int cid = cy * n_cx + cx;
            // Four squares around inner corner (cx, cy): (cy, cx), (cy, cx+1), (cy+1, cx), (cy+1, cx+1)
            const int adj_ids[4] = {
                sq_to_marker_id[static_cast<std::size_t>(cy)][static_cast<std::size_t>(cx)],
                sq_to_marker_id[static_cast<std::size_t>(cy)][static_cast<std::size_t>(cx + 1)],
                sq_to_marker_id[static_cast<std::size_t>(cy + 1)][static_cast<std::size_t>(cx)],
                sq_to_marker_id[static_cast<std::size_t>(cy + 1)][static_cast<std::size_t>(cx + 1)]
            };

            const double Xc = static_cast<double>(cx + 1) * square_length;
            const double Yc = static_cast<double>(cy + 1) * square_length;

            double x_sum = 0.0, y_sum = 0.0;
            int votes = 0;
            for (int mid : adj_ids) {
                if (mid < 0) continue;
                auto it = detected.find(mid);
                if (it == detected.end()) continue;
                double xp = 0.0, yp = 0.0;
                if (it->second.has_H && project_by_H(it->second.H.data(), Xc, Yc, xp, yp)) {
                    x_sum += xp;
                    y_sum += yp;
                    ++votes;
                } else if (has_global_H && project_by_H(H_global, Xc, Yc, xp, yp)) {
                    x_sum += xp;
                    y_sum += yp;
                    ++votes;
                }
            }

            if (votes == 0) continue;

            double px = x_sum / static_cast<double>(votes);
            double py = y_sum / static_cast<double>(votes);

            if (px < -0.5 || px > static_cast<double>(width) - 0.5 ||
                py < -0.5 || py > static_cast<double>(height) - 0.5) {
                continue;
            }

            if (subpix_win > 0) {
                refine_corner_foerstner(image, height, width, px, py, subpix_win);
            }

            out.corners.push_back(px);
            out.corners.push_back(py);
            out.ids.push_back(cid);
        }
    }

    return out;
}

CharucoPoseResult estimate_pose_charuco_board(
    std::size_t n_corners,
    const double* charuco_corners,
    const int* charuco_ids,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    const double K[9],
    std::span<const double> dist) {
    if (squares_x < 2 || squares_y < 2) {
        throw std::invalid_argument("estimate_pose_charuco_board: squares_x and squares_y must be >= 2");
    }
    if (!std::isfinite(square_length) || square_length <= 0.0 ||
        !std::isfinite(marker_length) || marker_length <= 0.0 || marker_length >= square_length) {
        throw std::invalid_argument("estimate_pose_charuco_board: invalid square_length or marker_length");
    }
    if (!K || !all_finite(K, 9)) {
        throw std::invalid_argument("estimate_pose_charuco_board: invalid K matrix");
    }

    CharucoPoseResult out;
    out.inliers.assign(n_corners, 0);
    if (n_corners < 4 || !charuco_corners || !charuco_ids) {
        return out;
    }

    const int n_cx = squares_x - 1;
    const int n_cy = squares_y - 1;
    const int max_id = n_cx * n_cy;

    std::vector<double> obj_pts;
    std::vector<double> img_pts;
    std::vector<std::size_t> orig_idx;
    obj_pts.reserve(3 * n_corners);
    img_pts.reserve(2 * n_corners);
    orig_idx.reserve(n_corners);

    for (std::size_t i = 0; i < n_corners; ++i) {
        const int cid = charuco_ids[i];
        if (cid < 0 || cid >= max_id) continue;
        const double u = charuco_corners[2 * i + 0];
        const double v = charuco_corners[2 * i + 1];
        if (!std::isfinite(u) || !std::isfinite(v)) continue;

        const int cy = cid / n_cx;
        const int cx = cid % n_cx;
        obj_pts.push_back(static_cast<double>(cx + 1) * square_length);
        obj_pts.push_back(static_cast<double>(cy + 1) * square_length);
        obj_pts.push_back(0.0);
        img_pts.push_back(u);
        img_pts.push_back(v);
        orig_idx.push_back(i);
    }

    const std::size_t m = orig_idx.size();
    if (m < 4) return out;

    PnpResult pnp = solve_pnp_sqpnp(
        obj_pts.data(), img_pts.data(), m, K, dist, DistortionModel::pinhole);
    if (!pnp.success) return out;

    // Check if there are gross outliers; if so and m >= 5, also try P3P RANSAC
    std::vector<double> proj(2 * m);
    project_points_rvec(
        obj_pts.data(), m, pnp.rvec.data(), pnp.tvec.data(), K, dist, DistortionModel::pinhole, proj.data());
    std::size_t sq_inliers = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const double e = std::hypot(proj[2 * i + 0] - img_pts[2 * i + 0],
                                    proj[2 * i + 1] - img_pts[2 * i + 1]);
        if (e < 4.0) ++sq_inliers;
    }

    double pose_x[6] = {
        pnp.rvec[0], pnp.rvec[1], pnp.rvec[2],
        pnp.tvec[0], pnp.tvec[1], pnp.tvec[2]
    };

    if (m >= 5 && sq_inliers < m) {
        UsacOptions uopt;
        uopt.threshold = 3.0;
        uopt.max_iterations = 500;
        const PnpResult p3p = solve_pnp_p3p(
            obj_pts.data(), img_pts.data(), m, K, dist, DistortionModel::pinhole, true, uopt);
        if (p3p.success && p3p.inlier_count > sq_inliers) {
            pose_x[0] = p3p.rvec[0]; pose_x[1] = p3p.rvec[1]; pose_x[2] = p3p.rvec[2];
            pose_x[3] = p3p.tvec[0]; pose_x[4] = p3p.tvec[1]; pose_x[5] = p3p.tvec[2];
        }
    }

    // Robust Huber LM refinement on all valid points
    const std::size_t local_cols = 10 + dist.size();
    auto lm_pose = [&](const std::vector<std::size_t>& active_idx, slimcv::optimize::RobustLoss loss_type) {
        const std::size_t na = active_idx.size();
        std::vector<double> sub_obj(3 * na), sub_img(2 * na);
        for (std::size_t k = 0; k < na; ++k) {
            const std::size_t idx = active_idx[k];
            sub_obj[3 * k + 0] = obj_pts[3 * idx + 0];
            sub_obj[3 * k + 1] = obj_pts[3 * idx + 1];
            sub_obj[3 * k + 2] = obj_pts[3 * idx + 2];
            sub_img[2 * k + 0] = img_pts[2 * idx + 0];
            sub_img[2 * k + 1] = img_pts[2 * idx + 1];
        }

        auto fn = [&](const double* x, double* res, double* jac) {
            std::vector<double> pb(2 * na), jb;
            double* jptr = nullptr;
            if (jac) {
                jb.resize(2 * na * local_cols);
                jptr = jb.data();
            }
            project_points_rvec(
                sub_obj.data(), na, x, x + 3, K, dist, DistortionModel::pinhole, pb.data(), jptr);
            for (std::size_t k = 0; k < na; ++k) {
                res[2 * k + 0] = pb[2 * k + 0] - sub_img[2 * k + 0];
                res[2 * k + 1] = pb[2 * k + 1] - sub_img[2 * k + 1];
                if (jac) {
                    const double* lu = jptr + (2 * k + 0) * local_cols;
                    const double* lv = jptr + (2 * k + 1) * local_cols;
                    for (int c = 0; c < 6; ++c) {
                        jac[(2 * k + 0) * 6 + c] = lu[c];
                        jac[(2 * k + 1) * 6 + c] = lv[c];
                    }
                }
            }
        };

        slimcv::optimize::LmOptions lopt;
        lopt.max_iters = 30;
        lopt.ftol = 1e-12;
        lopt.xtol = 1e-12;
        lopt.gtol = 1e-12;
        lopt.loss = loss_type;
        lopt.loss_scale = 2.0;
        const auto lres = slimcv::optimize::levenberg_marquardt(
            2 * na, 6, pose_x, fn, nullptr, nullptr, lopt, true);
        if (all_finite(lres.x.data(), 6)) {
            std::copy_n(lres.x.data(), 6, pose_x);
        }
    };

    std::vector<std::size_t> all_idx(m);
    for (std::size_t i = 0; i < m; ++i) all_idx[i] = i;
    lm_pose(all_idx, slimcv::optimize::RobustLoss::huber);

    // Determine inliers and do final unweighted polish on inliers
    project_points_rvec(
        obj_pts.data(), m, pose_x, pose_x + 3, K, dist, DistortionModel::pinhole, proj.data());
    std::vector<std::size_t> inlier_sub_idx;
    for (std::size_t i = 0; i < m; ++i) {
        const double e = std::hypot(proj[2 * i + 0] - img_pts[2 * i + 0],
                                    proj[2 * i + 1] - img_pts[2 * i + 1]);
        if (e < 4.0) {
            inlier_sub_idx.push_back(i);
        }
    }
    if (inlier_sub_idx.size() >= 4) {
        lm_pose(inlier_sub_idx, slimcv::optimize::RobustLoss::trivial);
    }

    // Final cheirality & inlier mask check
    double R[9]{};
    slimcv::lie::so3_exp(pose_x, R);
    project_points_rvec(
        obj_pts.data(), m, pose_x, pose_x + 3, K, dist, DistortionModel::pinhole, proj.data());

    std::size_t n_inliers = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const double Zc = R[6] * obj_pts[3 * i + 0] +
                          R[7] * obj_pts[3 * i + 1] +
                          R[8] * obj_pts[3 * i + 2] + pose_x[5];
        const double e = std::hypot(proj[2 * i + 0] - img_pts[2 * i + 0],
                                    proj[2 * i + 1] - img_pts[2 * i + 1]);
        if (Zc > 0.0 && e < 4.0) {
            out.inliers[orig_idx[i]] = 1;
            ++n_inliers;
        }
    }

    if (n_inliers >= 4 && all_finite(pose_x, 6)) {
        out.success = true;
        out.rvec = {pose_x[0], pose_x[1], pose_x[2]};
        out.tvec = {pose_x[3], pose_x[4], pose_x[5]};
    }
    return out;
}

}  // namespace slimcv::calib3d
