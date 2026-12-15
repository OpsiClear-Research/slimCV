#include "slimcv/lie.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace slimcv::lie {
namespace {

inline void mat3_mul_vec3(const double* M, const double* v, double* out) noexcept {
    const double x = v[0], y = v[1], z = v[2];
    out[0] = M[0] * x + M[1] * y + M[2] * z;
    out[1] = M[3] * x + M[4] * y + M[5] * z;
    out[2] = M[6] * x + M[7] * y + M[8] * z;
}

inline void so3_hat_sq(const double* w, double* W2) noexcept {
    const double wx = w[0], wy = w[1], wz = w[2];
    const double xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const double xy = wx * wy, xz = wx * wz, yz = wy * wz;
    W2[0] = -(yy + zz); W2[1] = xy;         W2[2] = xz;
    W2[3] = xy;         W2[4] = -(xx + zz); W2[5] = yz;
    W2[6] = xz;         W2[7] = yz;         W2[8] = -(xx + yy);
}

inline void extract_R_t(const double* T, double* R, double* t) noexcept {
    R[0] = T[0]; R[1] = T[1]; R[2] = T[2];  t[0] = T[3];
    R[3] = T[4]; R[4] = T[5]; R[5] = T[6];  t[1] = T[7];
    R[6] = T[8]; R[7] = T[9]; R[8] = T[10]; t[2] = T[11];
}

inline void pack_R_t(const double* R, const double* t, double* T) noexcept {
    T[0] = R[0]; T[1] = R[1]; T[2] = R[2];   T[3] = t[0];
    T[4] = R[3]; T[5] = R[4]; T[6] = R[5];   T[7] = t[1];
    T[8] = R[6]; T[9] = R[7]; T[10] = R[8];  T[11] = t[2];
    T[12] = 0.0; T[13] = 0.0; T[14] = 0.0;   T[15] = 1.0;
}

}  // namespace

void so3_hat(const double* w, double* W) {
    const double wx = w[0], wy = w[1], wz = w[2];
    W[0] = 0.0;  W[1] = -wz;  W[2] = wy;
    W[3] = wz;   W[4] = 0.0;  W[5] = -wx;
    W[6] = -wy;  W[7] = wx;   W[8] = 0.0;
}

void so3_hat(std::span<const double, 3> w, std::span<double, 9> W) {
    so3_hat(w.data(), W.data());
}

void so3_vee(const double* W, double* w) {
    w[0] = 0.5 * (W[7] - W[5]);
    w[1] = 0.5 * (W[2] - W[6]);
    w[2] = 0.5 * (W[3] - W[1]);
}

void so3_vee(std::span<const double, 9> W, std::span<double, 3> w) {
    so3_vee(W.data(), w.data());
}

// FORMAL_PIN_START:LIE_SMALL_ANGLE
void so3_exp(const double* w, double* R) {
    const double wx = w[0], wy = w[1], wz = w[2];
    const double theta2 = wx * wx + wy * wy + wz * wz;
    const double theta = std::sqrt(theta2);

    double a = 0.0, b = 0.0;
    if (theta < 1e-4) {
        const double theta4 = theta2 * theta2;
        a = 1.0 - theta2 / 6.0 + theta4 / 120.0;
        b = 0.5 - theta2 / 24.0 + theta4 / 720.0;
    } else {
        a = std::sin(theta) / theta;
        b = (1.0 - std::cos(theta)) / theta2;
    }

    double W[9], W2[9];
    so3_hat(w, W);
    so3_hat_sq(w, W2);
    for (int i = 0; i < 9; ++i) {
        R[i] = a * W[i] + b * W2[i];
    }
    R[0] += 1.0;
    R[4] += 1.0;
    R[8] += 1.0;
}

void so3_exp(std::span<const double, 3> w, std::span<double, 9> R) {
    so3_exp(w.data(), R.data());
}

void so3_exp(const float* w, float* R) {
    double wd[3] = {w[0], w[1], w[2]};
    double Rd[9];
    so3_exp(wd, Rd);
    for (int i = 0; i < 9; ++i) R[i] = static_cast<float>(Rd[i]);
}

void so3_log(const double* R, double* w) {
    const double vx = 0.5 * (R[7] - R[5]);
    const double vy = 0.5 * (R[2] - R[6]);
    const double vz = 0.5 * (R[3] - R[1]);
    const double sin_theta = std::sqrt(vx * vx + vy * vy + vz * vz);
    const double cos_theta = std::clamp(0.5 * (R[0] + R[4] + R[8] - 1.0), -1.0, 1.0);
    const double theta = std::atan2(sin_theta, cos_theta);

    if (cos_theta > 0.0 && theta < 1e-4) {
        const double theta2 = theta * theta;
        const double factor = 1.0 + theta2 / 6.0 + (7.0 * theta2 * theta2) / 360.0;
        w[0] = factor * vx;
        w[1] = factor * vy;
        w[2] = factor * vz;
        return;
    }

    if (cos_theta < -0.99) {
        // Eigenvector branch near theta = pi using symmetric M = 0.5*(R + R^T) - cos(theta)*I.
        const double m00 = R[0] - cos_theta;
        const double m11 = R[4] - cos_theta;
        const double m22 = R[8] - cos_theta;
        const double m01 = 0.5 * (R[1] + R[3]);
        const double m02 = 0.5 * (R[2] + R[6]);
        const double m12 = 0.5 * (R[5] + R[7]);

        double u[3];
        if (m00 >= m11 && m00 >= m22) {
            u[0] = m00; u[1] = m01; u[2] = m02;
        } else if (m11 >= m00 && m11 >= m22) {
            u[0] = m01; u[1] = m11; u[2] = m12;
        } else {
            u[0] = m02; u[1] = m12; u[2] = m22;
        }
        const double norm = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        if (norm > 0.0) {
            u[0] /= norm; u[1] /= norm; u[2] /= norm;
        } else {
            u[0] = 1.0; u[1] = 0.0; u[2] = 0.0;
        }
        const double dot = u[0] * vx + u[1] * vy + u[2] * vz;
        if (dot < 0.0) {
            u[0] = -u[0]; u[1] = -u[1]; u[2] = -u[2];
        }
        w[0] = theta * u[0];
        w[1] = theta * u[1];
        w[2] = theta * u[2];
        return;
    }

    const double factor = theta / sin_theta;
    w[0] = factor * vx;
    w[1] = factor * vy;
    w[2] = factor * vz;
}

void so3_log(std::span<const double, 9> R, std::span<double, 3> w) {
    so3_log(R.data(), w.data());
}

void so3_log(const float* R, float* w) {
    double Rd[9];
    for (int i = 0; i < 9; ++i) Rd[i] = R[i];
    double wd[3];
    so3_log(Rd, wd);
    w[0] = static_cast<float>(wd[0]);
    w[1] = static_cast<float>(wd[1]);
    w[2] = static_cast<float>(wd[2]);
}

void so3_left_jacobian(const double* w, double* J_l) {
    const double theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double theta = std::sqrt(theta2);
    double c1 = 0.0, c2 = 0.0;
    if (theta < 1e-4) {
        const double theta4 = theta2 * theta2;
        c1 = 0.5 - theta2 / 24.0 + theta4 / 720.0;
        c2 = 1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0;
    } else {
        c1 = (1.0 - std::cos(theta)) / theta2;
        c2 = (theta - std::sin(theta)) / (theta2 * theta);
    }
    double W[9], W2[9];
    so3_hat(w, W);
    so3_hat_sq(w, W2);
    for (int i = 0; i < 9; ++i) J_l[i] = c1 * W[i] + c2 * W2[i];
    J_l[0] += 1.0;
    J_l[4] += 1.0;
    J_l[8] += 1.0;
}

void so3_left_jacobian(std::span<const double, 3> w, std::span<double, 9> J_l) {
    so3_left_jacobian(w.data(), J_l.data());
}

void so3_left_jacobian(const float* w, float* J_l) {
    double wd[3] = {w[0], w[1], w[2]};
    double Jd[9];
    so3_left_jacobian(wd, Jd);
    for (int i = 0; i < 9; ++i) J_l[i] = static_cast<float>(Jd[i]);
}

void so3_left_jacobian_inv(const double* w, double* J_l_inv) {
    const double theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double theta = std::sqrt(theta2);
    double c2 = 0.0;
    if (theta < 1e-4) {
        c2 = 1.0 / 12.0 + theta2 / 720.0 + (theta2 * theta2) / 30240.0;
    } else {
        const double half_theta = 0.5 * theta;
        c2 = 1.0 / theta2 - std::cos(half_theta) / (2.0 * theta * std::sin(half_theta));
    }
    double W[9], W2[9];
    so3_hat(w, W);
    so3_hat_sq(w, W2);
    for (int i = 0; i < 9; ++i) J_l_inv[i] = -0.5 * W[i] + c2 * W2[i];
    J_l_inv[0] += 1.0;
    J_l_inv[4] += 1.0;
    J_l_inv[8] += 1.0;
}
// FORMAL_PIN_END:LIE_SMALL_ANGLE

void so3_left_jacobian_inv(std::span<const double, 3> w, std::span<double, 9> J_l_inv) {
    so3_left_jacobian_inv(w.data(), J_l_inv.data());
}

void so3_left_jacobian_inv(const float* w, float* J_l_inv) {
    double wd[3] = {w[0], w[1], w[2]};
    double Jd[9];
    so3_left_jacobian_inv(wd, Jd);
    for (int i = 0; i < 9; ++i) J_l_inv[i] = static_cast<float>(Jd[i]);
}

void so3_right_jacobian(const double* w, double* J_r) {
    const double neg_w[3] = {-w[0], -w[1], -w[2]};
    so3_left_jacobian(neg_w, J_r);
}

void so3_right_jacobian(std::span<const double, 3> w, std::span<double, 9> J_r) {
    so3_right_jacobian(w.data(), J_r.data());
}

void so3_right_jacobian_inv(const double* w, double* J_r_inv) {
    const double neg_w[3] = {-w[0], -w[1], -w[2]};
    so3_left_jacobian_inv(neg_w, J_r_inv);
}

void so3_right_jacobian_inv(std::span<const double, 3> w, std::span<double, 9> J_r_inv) {
    so3_right_jacobian_inv(w.data(), J_r_inv.data());
}

// ---------------- SE(3) ----------------

void se3_hat(const double* xi, double* Xi) {
    double W[9];
    so3_hat(xi + 3, W);
    Xi[0] = W[0]; Xi[1] = W[1]; Xi[2] = W[2];  Xi[3] = xi[0];
    Xi[4] = W[3]; Xi[5] = W[4]; Xi[6] = W[5];  Xi[7] = xi[1];
    Xi[8] = W[6]; Xi[9] = W[7]; Xi[10] = W[8]; Xi[11] = xi[2];
    Xi[12] = 0.0; Xi[13] = 0.0; Xi[14] = 0.0;  Xi[15] = 0.0;
}

void se3_vee(const double* Xi, double* xi) {
    double W[9] = {Xi[0], Xi[1], Xi[2], Xi[4], Xi[5], Xi[6], Xi[8], Xi[9], Xi[10]};
    xi[0] = Xi[3];
    xi[1] = Xi[7];
    xi[2] = Xi[11];
    so3_vee(W, xi + 3);
}

void se3_exp(const double* xi, double* T) {
    double R[9], J_l[9], t[3];
    so3_exp(xi + 3, R);
    so3_left_jacobian(xi + 3, J_l);
    mat3_mul_vec3(J_l, xi, t);
    pack_R_t(R, t, T);
}

void se3_exp(std::span<const double, 6> xi, std::span<double, 16> T) {
    se3_exp(xi.data(), T.data());
}

void se3_exp(const float* xi, float* T) {
    double xid[6] = {xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]};
    double Td[16];
    se3_exp(xid, Td);
    for (int i = 0; i < 16; ++i) T[i] = static_cast<float>(Td[i]);
}

void se3_log(const double* T, double* xi) {
    double R[9], t[3], w[3], J_l_inv[9], rho[3];
    extract_R_t(T, R, t);
    so3_log(R, w);
    so3_left_jacobian_inv(w, J_l_inv);
    mat3_mul_vec3(J_l_inv, t, rho);
    xi[0] = rho[0]; xi[1] = rho[1]; xi[2] = rho[2];
    xi[3] = w[0];   xi[4] = w[1];   xi[5] = w[2];
}

void se3_log(std::span<const double, 16> T, std::span<double, 6> xi) {
    se3_log(T.data(), xi.data());
}

void se3_log(const float* T, float* xi) {
    double Td[16];
    for (int i = 0; i < 16; ++i) Td[i] = T[i];
    double xid[6];
    se3_log(Td, xid);
    for (int i = 0; i < 6; ++i) xi[i] = static_cast<float>(xid[i]);
}

void se3_inverse(const double* T, double* T_inv) {
    double R[9], t[3], Rt[9], t_inv[3];
    extract_R_t(T, R, t);
    Rt[0] = R[0]; Rt[1] = R[3]; Rt[2] = R[6];
    Rt[3] = R[1]; Rt[4] = R[4]; Rt[5] = R[7];
    Rt[6] = R[2]; Rt[7] = R[5]; Rt[8] = R[8];
    mat3_mul_vec3(Rt, t, t_inv);
    t_inv[0] = -t_inv[0];
    t_inv[1] = -t_inv[1];
    t_inv[2] = -t_inv[2];
    pack_R_t(Rt, t_inv, T_inv);
}

void se3_inverse(std::span<const double, 16> T, std::span<double, 16> T_inv) {
    se3_inverse(T.data(), T_inv.data());
}

void se3_inverse(const float* T, float* T_inv) {
    double Td[16], Tinv_d[16];
    for (int i = 0; i < 16; ++i) Td[i] = T[i];
    se3_inverse(Td, Tinv_d);
    for (int i = 0; i < 16; ++i) T_inv[i] = static_cast<float>(Tinv_d[i]);
}

void se3_compose(const double* A, const double* B, double* C) {
    double tmp[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            tmp[i * 4 + j] = A[i * 4 + 0] * B[0 * 4 + j] +
                             A[i * 4 + 1] * B[1 * 4 + j] +
                             A[i * 4 + 2] * B[2 * 4 + j] +
                             A[i * 4 + 3] * B[3 * 4 + j];
        }
    }
    std::copy_n(tmp, 16, C);
}

void se3_compose(std::span<const double, 16> A, std::span<const double, 16> B, std::span<double, 16> C) {
    se3_compose(A.data(), B.data(), C.data());
}

void se3_compose(const float* A, const float* B, float* C) {
    double Ad[16], Bd[16], Cd[16];
    for (int i = 0; i < 16; ++i) {
        Ad[i] = A[i];
        Bd[i] = B[i];
    }
    se3_compose(Ad, Bd, Cd);
    for (int i = 0; i < 16; ++i) C[i] = static_cast<float>(Cd[i]);
}

void se3_adjoint(const double* T, double* Ad) {
    double R[9], t[3], t_hat[9], tR[9];
    extract_R_t(T, R, t);
    so3_hat(t, t_hat);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            tR[i * 3 + j] = t_hat[i * 3 + 0] * R[0 * 3 + j] +
                            t_hat[i * 3 + 1] * R[1 * 3 + j] +
                            t_hat[i * 3 + 2] * R[2 * 3 + j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Ad[i * 6 + j] = R[i * 3 + j];
            Ad[i * 6 + (j + 3)] = tR[i * 3 + j];
            Ad[(i + 3) * 6 + j] = 0.0;
            Ad[(i + 3) * 6 + (j + 3)] = R[i * 3 + j];
        }
    }
}

void se3_adjoint(std::span<const double, 16> T, std::span<double, 36> Ad) {
    se3_adjoint(T.data(), Ad.data());
}

void se3_transform_points(const double* T, const double* points, std::size_t n_points, double* out_points) {
    if (n_points == 0) return;
    double R[9], t[3];
    extract_R_t(T, R, t);
    const auto workers = detail::active_workers(n_points * 3);
    detail::partition(n_points, workers, [=](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double x = points[i * 3 + 0];
            const double y = points[i * 3 + 1];
            const double z = points[i * 3 + 2];
            out_points[i * 3 + 0] = R[0] * x + R[1] * y + R[2] * z + t[0];
            out_points[i * 3 + 1] = R[3] * x + R[4] * y + R[5] * z + t[1];
            out_points[i * 3 + 2] = R[6] * x + R[7] * y + R[8] * z + t[2];
        }
    });
}

void se3_transform_points(std::span<const double, 16> T, std::span<const double> points, std::span<double> out_points) {
    const std::size_t n_points = std::min(points.size(), out_points.size()) / 3;
    se3_transform_points(T.data(), points.data(), n_points, out_points.data());
}

void se3_transform_points(const float* T, const float* points, std::size_t n_points, float* out_points) {
    if (n_points == 0) return;
    double R[9], t[3];
    R[0] = T[0]; R[1] = T[1]; R[2] = T[2];  t[0] = T[3];
    R[3] = T[4]; R[4] = T[5]; R[5] = T[6];  t[1] = T[7];
    R[6] = T[8]; R[7] = T[9]; R[8] = T[10]; t[2] = T[11];
    const auto workers = detail::active_workers(n_points * 3);
    detail::partition(n_points, workers, [=](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double x = points[i * 3 + 0];
            const double y = points[i * 3 + 1];
            const double z = points[i * 3 + 2];
            out_points[i * 3 + 0] = static_cast<float>(R[0] * x + R[1] * y + R[2] * z + t[0]);
            out_points[i * 3 + 1] = static_cast<float>(R[3] * x + R[4] * y + R[5] * z + t[1]);
            out_points[i * 3 + 2] = static_cast<float>(R[6] * x + R[7] * y + R[8] * z + t[2]);
        }
    });
}

// ---------------- Quaternions [w, x, y, z] ----------------

void quat_to_rot(const double* q, double* R) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n == 0.0 || !std::isfinite(n)) {
        R[0] = 1.0; R[1] = 0.0; R[2] = 0.0;
        R[3] = 0.0; R[4] = 1.0; R[5] = 0.0;
        R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;
        return;
    }
    const double inv_n = 1.0 / n;
    const double w = q[0] * inv_n;
    const double x = q[1] * inv_n;
    const double y = q[2] * inv_n;
    const double z = q[3] * inv_n;

    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;

    R[0] = 1.0 - 2.0 * (yy + zz);
    R[1] = 2.0 * (xy - wz);
    R[2] = 2.0 * (xz + wy);
    R[3] = 2.0 * (xy + wz);
    R[4] = 1.0 - 2.0 * (xx + zz);
    R[5] = 2.0 * (yz - wx);
    R[6] = 2.0 * (xz - wy);
    R[7] = 2.0 * (yz + wx);
    R[8] = 1.0 - 2.0 * (xx + yy);
}

void quat_to_rot(std::span<const double, 4> q, std::span<double, 9> R) {
    quat_to_rot(q.data(), R.data());
}

void quat_to_rot(const float* q, float* R) {
    double qd[4] = {q[0], q[1], q[2], q[3]};
    double Rd[9];
    quat_to_rot(qd, Rd);
    for (int i = 0; i < 9; ++i) R[i] = static_cast<float>(Rd[i]);
}

void rot_to_quat(const double* R, double* q) {
    const double tr = R[0] + R[4] + R[8];
    double w = 0.0, x = 0.0, y = 0.0, z = 0.0;
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(tr + 1.0);
        w = 0.25 * s;
        x = (R[7] - R[5]) / s;
        y = (R[2] - R[6]) / s;
        z = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = 2.0 * std::sqrt(1.0 + R[0] - R[4] - R[8]);
        w = (R[7] - R[5]) / s;
        x = 0.25 * s;
        y = (R[1] + R[3]) / s;
        z = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = 2.0 * std::sqrt(1.0 + R[4] - R[0] - R[8]);
        w = (R[2] - R[6]) / s;
        x = (R[1] + R[3]) / s;
        y = 0.25 * s;
        z = (R[5] + R[7]) / s;
    } else {
        const double s = 2.0 * std::sqrt(1.0 + R[8] - R[0] - R[4]);
        w = (R[3] - R[1]) / s;
        x = (R[2] + R[6]) / s;
        y = (R[5] + R[7]) / s;
        z = 0.25 * s;
    }
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n > 0.0) {
        const double inv_n = 1.0 / n;
        w *= inv_n; x *= inv_n; y *= inv_n; z *= inv_n;
    } else {
        w = 1.0; x = 0.0; y = 0.0; z = 0.0;
    }
    if (w < 0.0) {
        w = -w; x = -x; y = -y; z = -z;
    }
    q[0] = w; q[1] = x; q[2] = y; q[3] = z;
}

void rot_to_quat(std::span<const double, 9> R, std::span<double, 4> q) {
    rot_to_quat(R.data(), q.data());
}

void rot_to_quat(const float* R, float* q) {
    double Rd[9], qd[4];
    for (int i = 0; i < 9; ++i) Rd[i] = R[i];
    rot_to_quat(Rd, qd);
    for (int i = 0; i < 4; ++i) q[i] = static_cast<float>(qd[i]);
}

void quat_slerp(const double* q0, const double* q1, double t, double* q_out) {
    const double n0 = std::sqrt(q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + q0[3] * q0[3]);
    const double n1 = std::sqrt(q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2] + q1[3] * q1[3]);
    double a[4] = {1.0, 0.0, 0.0, 0.0};
    double b[4] = {1.0, 0.0, 0.0, 0.0};
    if (n0 > 0.0) {
        const double inv = 1.0 / n0;
        for (int i = 0; i < 4; ++i) a[i] = q0[i] * inv;
    }
    if (n1 > 0.0) {
        const double inv = 1.0 / n1;
        for (int i = 0; i < 4; ++i) b[i] = q1[i] * inv;
    }

    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0) {
        for (int i = 0; i < 4; ++i) b[i] = -b[i];
        dot = -dot;
    }
    dot = std::clamp(dot, -1.0, 1.0);

    double res[4];
    if (dot > 1.0 - 1e-8) {
        const double s0 = 1.0 - t;
        const double s1 = t;
        for (int i = 0; i < 4; ++i) res[i] = s0 * a[i] + s1 * b[i];
    } else {
        const double theta_0 = std::acos(dot);
        const double theta = theta_0 * t;
        const double sin_theta_0 = std::sin(theta_0);
        const double s0 = std::sin(theta_0 - theta) / sin_theta_0;
        const double s1 = std::sin(theta) / sin_theta_0;
        for (int i = 0; i < 4; ++i) res[i] = s0 * a[i] + s1 * b[i];
    }

    const double nr = std::sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2] + res[3] * res[3]);
    if (nr > 0.0) {
        const double inv = 1.0 / nr;
        for (int i = 0; i < 4; ++i) q_out[i] = res[i] * inv;
    } else {
        q_out[0] = 1.0; q_out[1] = 0.0; q_out[2] = 0.0; q_out[3] = 0.0;
    }
}

void quat_slerp(std::span<const double, 4> q0, std::span<const double, 4> q1, double t, std::span<double, 4> q_out) {
    quat_slerp(q0.data(), q1.data(), t, q_out.data());
}

void quat_slerp(const float* q0, const float* q1, float t, float* q_out) {
    double a[4] = {q0[0], q0[1], q0[2], q0[3]};
    double b[4] = {q1[0], q1[1], q1[2], q1[3]};
    double out[4];
    quat_slerp(a, b, static_cast<double>(t), out);
    for (int i = 0; i < 4; ++i) q_out[i] = static_cast<float>(out[i]);
}

}  // namespace slimcv::lie
