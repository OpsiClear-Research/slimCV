#pragma once

#include <cstddef>
#include <span>

namespace slimcv::lie {

// 3D Lie groups SO(3) and SE(3) and unit quaternions.
//
// Conventions:
// - Matrices (3x3, 4x4, 6x6) and point arrays (N x 3) are contiguous row-major.
// - SE(3) twist vector `xi` is 6D with translation part first and rotation part second:
//     xi = [vx, vy, vz, wx, wy, wz] = [rho(3), omega(3)]
//   matching Sophus/GTSAM convention.
// - Quaternions are scalar-first: q = [w, x, y, z].

// SO(3) hat operator: 3-vector w -> 3x3 skew-symmetric matrix W = [w]_x.
void so3_hat(const double* w, double* W);
void so3_hat(std::span<const double, 3> w, std::span<double, 9> W);

// SO(3) vee operator: 3x3 skew-symmetric matrix W -> 3-vector w (using 0.5 * (W - W^T)).
void so3_vee(const double* W, double* w);
void so3_vee(std::span<const double, 9> W, std::span<double, 3> w);

// SO(3) exponential map: axis-angle vector w (3) -> rotation matrix R (3x3).
// Uses 4th-order Taylor series for ||w|| < 1e-4.
void so3_exp(const double* w, double* R);
void so3_exp(std::span<const double, 3> w, std::span<double, 9> R);
void so3_exp(const float* w, float* R);

// SO(3) logarithm map: rotation matrix R (3x3) -> axis-angle vector w (3), ||w|| in [0, pi].
// Handles small angles via Taylor expansion and theta -> pi via the symmetric diagonal branch.
void so3_log(const double* R, double* w);
void so3_log(std::span<const double, 9> R, std::span<double, 3> w);
void so3_log(const float* R, float* w);

// SO(3) left Jacobian J_l(w) (3x3) and its inverse J_l(w)^(-1) (3x3).
void so3_left_jacobian(const double* w, double* J_l);
void so3_left_jacobian(std::span<const double, 3> w, std::span<double, 9> J_l);
void so3_left_jacobian(const float* w, float* J_l);

void so3_left_jacobian_inv(const double* w, double* J_l_inv);
void so3_left_jacobian_inv(std::span<const double, 3> w, std::span<double, 9> J_l_inv);
void so3_left_jacobian_inv(const float* w, float* J_l_inv);

// SO(3) right Jacobian J_r(w) = J_l(-w) and its inverse J_r(w)^(-1) = J_l(-w)^(-1).
void so3_right_jacobian(const double* w, double* J_r);
void so3_right_jacobian(std::span<const double, 3> w, std::span<double, 9> J_r);

void so3_right_jacobian_inv(const double* w, double* J_r_inv);
void so3_right_jacobian_inv(std::span<const double, 3> w, std::span<double, 9> J_r_inv);

// SE(3) hat/vee operators: xi = [v(3), w(3)] <-> 4x4 matrix [[w_x, v], [0, 0]].
void se3_hat(const double* xi, double* Xi);
void se3_vee(const double* Xi, double* xi);

// SE(3) exponential map: twist xi = [v(3), w(3)] -> 4x4 rigid transform T.
void se3_exp(const double* xi, double* T);
void se3_exp(std::span<const double, 6> xi, std::span<double, 16> T);
void se3_exp(const float* xi, float* T);

// SE(3) logarithm map: 4x4 rigid transform T -> twist xi = [v(3), w(3)].
void se3_log(const double* T, double* xi);
void se3_log(std::span<const double, 16> T, std::span<double, 6> xi);
void se3_log(const float* T, float* xi);

// SE(3) inverse: T_inv = [[R^T, -R^T t], [0, 1]]. Aliasing-safe.
void se3_inverse(const double* T, double* T_inv);
void se3_inverse(std::span<const double, 16> T, std::span<double, 16> T_inv);
void se3_inverse(const float* T, float* T_inv);

// SE(3) composition: C = A * B (4x4). Aliasing-safe.
void se3_compose(const double* A, const double* B, double* C);
void se3_compose(std::span<const double, 16> A, std::span<const double, 16> B, std::span<double, 16> C);
void se3_compose(const float* A, const float* B, float* C);

// SE(3) 6x6 Adjoint matrix Ad_T = [[R, [t]_x R], [0, R]] for xi = [v(3), w(3)].
void se3_adjoint(const double* T, double* Ad);
void se3_adjoint(std::span<const double, 16> T, std::span<double, 36> Ad);

// Transform `n_points` 3D points (n_points x 3, row-major): p_out = R * p + t. Aliasing-safe.
void se3_transform_points(const double* T, const double* points, std::size_t n_points, double* out_points);
void se3_transform_points(std::span<const double, 16> T, std::span<const double> points, std::span<double> out_points);
void se3_transform_points(const float* T, const float* points, std::size_t n_points, float* out_points);

// Unit quaternion q = [w, x, y, z] -> 3x3 rotation matrix R (normalizes q).
void quat_to_rot(const double* q, double* R);
void quat_to_rot(std::span<const double, 4> q, std::span<double, 9> R);
void quat_to_rot(const float* q, float* R);

// 3x3 rotation matrix R -> unit quaternion q = [w, x, y, z] with w >= 0 via Shepperd's method.
void rot_to_quat(const double* R, double* q);
void rot_to_quat(std::span<const double, 9> R, std::span<double, 4> q);
void rot_to_quat(const float* R, float* q);

// Spherical linear interpolation between q0 and q1 at parameter t in [0, 1].
// Normalizes inputs, enforces shortest-arc (dot >= 0), and uses nlerp for small angles.
void quat_slerp(const double* q0, const double* q1, double t, double* q_out);
void quat_slerp(std::span<const double, 4> q0, std::span<const double, 4> q1, double t, std::span<double, 4> q_out);
void quat_slerp(const float* q0, const float* q1, float t, float* q_out);

}  // namespace slimcv::lie
