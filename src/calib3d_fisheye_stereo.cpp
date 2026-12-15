#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/optimize.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace slimcv::calib3d {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r + 0] * B[0 + c] +
                         A[3 * r + 1] * B[3 + c] +
                         A[3 * r + 2] * B[6 + c];
        }
    }
}

inline void mat3_mul_vec(const double A[9], const double v[3], double out[3]) noexcept {
    out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

void unpack_fisheye_4(std::span<const double> D, double k[4]) noexcept {
    for (int i = 0; i < 4; ++i) {
        k[i] = (static_cast<std::size_t>(i) < D.size()) ? D[static_cast<std::size_t>(i)] : 0.0;
    }
}

bool all_finite(const double* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

// Robust Newton + damped backtracking inversion of Kannala-Brandt theta_d(theta).
void invert_fisheye_point(
    double xd_target,
    double yd_target,
    const double k[4],
    int max_iters,
    double tol,
    double& x_out,
    double& y_out) noexcept {
    const double rd = std::hypot(xd_target, yd_target);
    if (rd < 1e-12) {
        x_out = xd_target;
        y_out = yd_target;
        return;
    }

    const double theta_max = 0.5 * kPi - 1e-7;
    double theta = std::min(rd, 1.4);

    auto eval_f_df = [&](double th, double& f, double& df) noexcept {
        const double t2 = th * th;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double poly = 1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8;
        f = th * poly - rd;
        df = 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
    };

    for (int iter = 0; iter < max_iters; ++iter) {
        double f = 0.0, df = 0.0;
        eval_f_df(theta, f, df);
        if (std::abs(f) <= tol) break;

        // Clamp derivative away from zero/negative to guarantee safe Newton descent
        const double df_clamped = (df >= 1e-4) ? df : 1e-4;
        double step = std::clamp(f / df_clamped, -0.4, 0.4);
        double next_theta = std::clamp(theta - step, 0.0, theta_max);

        double f_next = 0.0, df_next = 0.0;
        eval_f_df(next_theta, f_next, df_next);
        if (std::abs(f_next) > std::abs(f)) {
            // Backtrack / damped step
            for (int bt = 0; bt < 4; ++bt) {
                step *= 0.5;
                next_theta = std::clamp(theta - step, 0.0, theta_max);
                eval_f_df(next_theta, f_next, df_next);
                if (std::abs(f_next) <= std::abs(f)) break;
            }
        }
        const double delta = std::abs(next_theta - theta);
        theta = next_theta;
        if (delta <= tol) break;
    }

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

bool estimate_planar_homography(const double* obj_pts, const double* img_pts, std::size_t n, double H_out[9]) {
    if (n < 4) return false;
    double T1[9]{}, T1_inv[9]{}, T2[9]{}, T2_inv[9]{};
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

    std::vector<double> u_mat(2 * n * 9);
    std::vector<double> s_vec(9);
    std::vector<double> vt_mat(9 * 9);
    if (!slimcv::linalg::svd(A.data(), 2 * n, 9, u_mat.data(), s_vec.data(), vt_mat.data(), false)) {
        return false;
    }

    const double* h_hat = vt_mat.data() + 8 * 9;
    double tmp[9]{};
    mat3_mul(h_hat, T1, tmp);
    mat3_mul(T2_inv, tmp, H_out);

    double norm_sq = 0.0;
    for (int i = 0; i < 9; ++i) norm_sq += H_out[i] * H_out[i];
    const double norm = std::sqrt(norm_sq);
    if (!(norm > 1e-15)) return false;
    const double s = (std::abs(H_out[8]) > 1e-12) ? (1.0 / H_out[8]) : (1.0 / norm);
    for (int i = 0; i < 9; ++i) H_out[i] *= s;
    return true;
}

void zhang_v_row(const double H[9], int i, int j, double v[6]) noexcept {
    const double hi0 = H[0 * 3 + i], hi1 = H[1 * 3 + i], hi2 = H[2 * 3 + i];
    const double hj0 = H[0 * 3 + j], hj1 = H[1 * 3 + j], hj2 = H[2 * 3 + j];
    v[0] = hi0 * hj0;
    v[1] = hi0 * hj1 + hi1 * hj0;
    v[2] = hi1 * hj1;
    v[3] = hi2 * hj0 + hi0 * hj2;
    v[4] = hi2 * hj1 + hi1 * hj2;
    v[5] = hi2 * hj2;
}

bool extract_intrinsics_zhang_noskew(const std::vector<std::array<double, 9>>& homographies, double K_out[9]) {
    const std::size_t m = homographies.size();
    if (m < 2) return false;

    std::vector<double> V(2 * m * 5, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        const double* H = homographies[k].data();
        double v12[6]{}, v11[6]{}, v22[6]{};
        zhang_v_row(H, 0, 1, v12);
        zhang_v_row(H, 0, 0, v11);
        zhang_v_row(H, 1, 1, v22);

        double* r0 = V.data() + (2 * k) * 5;
        r0[0] = v12[0]; r0[1] = v12[2]; r0[2] = v12[3]; r0[3] = v12[4]; r0[4] = v12[5];

        double* r1 = V.data() + (2 * k + 1) * 5;
        r1[0] = v11[0] - v22[0];
        r1[1] = v11[2] - v22[2];
        r1[2] = v11[3] - v22[3];
        r1[3] = v11[4] - v22[4];
        r1[4] = v11[5] - v22[5];
    }

    std::vector<double> u_mat(2 * m * 5);
    std::vector<double> s_vec(5);
    std::vector<double> vt_mat(5 * 5);
    if (!slimcv::linalg::svd(V.data(), 2 * m, 5, u_mat.data(), s_vec.data(), vt_mat.data(), false)) {
        return false;
    }
    const double* b5 = vt_mat.data() + 4 * 5;
    double B11 = b5[0], B22 = b5[1], B13 = b5[2], B23 = b5[3], B33 = b5[4];
    if (B11 < 0.0 && B22 < 0.0) {
        B11 = -B11; B22 = -B22; B13 = -B13; B23 = -B23; B33 = -B33;
    }
    if (!(B11 > 1e-15) || !(B22 > 1e-15)) return false;

    const double cy = -B23 / B22;
    const double cx = -B13 / B11;
    const double lam = B33 - (B13 * B13) / B11 - (B23 * B23) / B22;
    if (!(lam > 1e-15)) return false;

    const double fx = std::sqrt(lam / B11);
    const double fy = std::sqrt(lam / B22);
    if (!std::isfinite(fx) || !std::isfinite(fy) || !(fx > 1.0) || !(fy > 1.0)) {
        return false;
    }
    K_out[0] = fx;  K_out[1] = 0.0; K_out[2] = cx;
    K_out[3] = 0.0; K_out[4] = fy;  K_out[5] = cy;
    K_out[6] = 0.0; K_out[7] = 0.0; K_out[8] = 1.0;
    return true;
}

bool extrinsics_from_homography(
    const double K_inv[9],
    const double H[9],
    double rvec[3],
    double tvec[3]) {
    const double h1[3] = {H[0], H[3], H[6]};
    const double h2[3] = {H[1], H[4], H[7]};
    const double h3[3] = {H[2], H[5], H[8]};

    double r1[3]{}, r2[3]{}, t[3]{};
    mat3_mul_vec(K_inv, h1, r1);
    mat3_mul_vec(K_inv, h2, r2);
    mat3_mul_vec(K_inv, h3, t);

    const double n1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
    const double n2 = std::sqrt(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]);
    if (!(n1 > 1e-12) || !(n2 > 1e-12)) return false;

    double lambda = 0.5 * (1.0 / n1 + 1.0 / n2);
    if (t[2] * lambda < 0.0) lambda = -lambda;
    for (int i = 0; i < 3; ++i) {
        r1[i] *= lambda;
        r2[i] *= lambda;
        t[i] *= lambda;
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
    double U[9]{}, S[3]{}, Vt[9]{};
    if (!slimcv::linalg::svd(Q, 3, 3, U, S, Vt, true)) return false;
    double R[9]{};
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

bool is_planar_points(std::span<const double* const> obj_views, std::span<const std::size_t> counts) noexcept {
    for (std::size_t v = 0; v < obj_views.size(); ++v) {
        const double* p = obj_views[v];
        const double z0 = p[2];
        for (std::size_t i = 1; i < counts[v]; ++i) {
            if (std::abs(p[3 * i + 2] - z0) > 1e-4) return false;
        }
    }
    return true;
}

void polish_single_view_pose(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    double rvec[3],
    double tvec[3]) {
    double x0[6] = {rvec[0], rvec[1], rvec[2], tvec[0], tvec[1], tvec[2]};
    const std::size_t j_cols = 10 + dist.size();
    std::vector<double> proj(2 * n), j_local(2 * n * j_cols);

    auto fn = [&](const double* x, double* res, double* jac) {
        project_points_rvec(obj_pts, n, x, x + 3, K, dist, model, proj.data(), jac ? j_local.data() : nullptr);
        for (std::size_t i = 0; i < n; ++i) {
            res[2 * i + 0] = proj[2 * i + 0] - img_pts[2 * i + 0];
            res[2 * i + 1] = proj[2 * i + 1] - img_pts[2 * i + 1];
            if (jac) {
                for (int c = 0; c < 6; ++c) {
                    jac[(2 * i + 0) * 6 + c] = j_local[(2 * i + 0) * j_cols + c];
                    jac[(2 * i + 1) * 6 + c] = j_local[(2 * i + 1) * j_cols + c];
                }
            }
        }
    };

    slimcv::optimize::LmOptions lm_opts;
    lm_opts.max_iters = 25;
    lm_opts.ftol = 1e-12;
    lm_opts.xtol = 1e-12;
    lm_opts.gtol = 1e-12;
    const auto res = slimcv::optimize::levenberg_marquardt(2 * n, 6, x0, fn, nullptr, nullptr, lm_opts, true);
    for (int k = 0; k < 3; ++k) {
        rvec[k] = res.x[k];
        tvec[k] = res.x[3 + k];
    }
}

double compute_stereo_reproj_sq(
    std::span<const double* const> obj_views,
    std::span<const double* const> img1_views,
    std::span<const double* const> img2_views,
    std::span<const std::size_t> counts,
    const double K1[9],
    std::span<const double> D1,
    const double K2[9],
    std::span<const double> D2,
    const double R_rel[9],
    const double T_rel[3],
    const std::vector<std::array<double, 3>>& r1_list,
    const std::vector<std::array<double, 3>>& t1_list) {
    double sq_sum = 0.0;
    std::vector<double> proj1, proj2;
    for (std::size_t v = 0; v < obj_views.size(); ++v) {
        const std::size_t nv = counts[v];
        proj1.resize(2 * nv);
        proj2.resize(2 * nv);
        double R1[9]{}, R2[9]{}, t2[3]{}, R1t[3]{};
        slimcv::lie::so3_exp(r1_list[v].data(), R1);
        mat3_mul(R_rel, R1, R2);
        mat3_mul_vec(R_rel, t1_list[v].data(), R1t);
        t2[0] = R1t[0] + T_rel[0];
        t2[1] = R1t[1] + T_rel[1];
        t2[2] = R1t[2] + T_rel[2];

        project_points(obj_views[v], nv, R1, t1_list[v].data(), K1, D1, DistortionModel::pinhole, proj1.data());
        project_points(obj_views[v], nv, R2, t2, K2, D2, DistortionModel::pinhole, proj2.data());
        for (std::size_t i = 0; i < 2 * nv; ++i) {
            const double e1 = proj1[i] - img1_views[v][i];
            const double e2 = proj2[i] - img2_views[v][i];
            sq_sum += e1 * e1 + e2 * e2;
        }
    }
    return sq_sum;
}

}  // namespace

bool project_points_fisheye(
    const double* object_points,
    std::size_t n,
    const double rvec[3],
    const double tvec[3],
    const double K[9],
    std::span<const double> D,
    double* pts2d_out,
    double* jac_out) {
    if (D.size() > 4) return false;
    return project_points_rvec(
        object_points, n, rvec, tvec, K, D, DistortionModel::fisheye, pts2d_out, jac_out);
}

bool project_points_fisheye_R(
    const double* object_points,
    std::size_t n,
    const double R[9],
    const double tvec[3],
    const double K[9],
    std::span<const double> D,
    double* pts2d_out,
    double* jac_out,
    const double* rvec_for_jac) {
    if (D.size() > 4) return false;
    return project_points(
        object_points, n, R, tvec, K, D, DistortionModel::fisheye, pts2d_out, jac_out, rvec_for_jac);
}

bool undistort_points_fisheye(
    const double* distorted,
    std::size_t n,
    const double K[9],
    std::span<const double> D,
    double* pts_out,
    const double* R,
    const double* P,
    int max_iters,
    double tol) {
    if (!K || max_iters <= 0 || !(tol > 0.0) || !std::isfinite(tol) || D.size() > 4) {
        return false;
    }
    if (n == 0) return true;
    if (!distorted || !pts_out) return false;

    const double fx = K[0], skew = K[1], cx = K[2];
    const double fy = K[4], cy = K[5];
    if (std::abs(fx) <= 1e-15 || std::abs(fy) <= 1e-15 ||
        !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    double k[4]{};
    unpack_fisheye_4(D, k);

    double PR[9] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    bool has_PR = false;
    if (R != nullptr && P != nullptr) {
        mat3_mul(P, R, PR);
        has_PR = true;
    } else if (R != nullptr) {
        std::copy_n(R, 9, PR);
        has_PR = true;
    } else if (P != nullptr) {
        std::copy_n(P, 9, PR);
        has_PR = true;
    }

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n, (n >= 2048 ? threads : 1), [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double u = distorted[2 * i + 0];
            const double v = distorted[2 * i + 1];
            const double yd = (v - cy) / fy;
            const double xd = (u - cx - skew * yd) / fx;

            double x = xd, y = yd;
            invert_fisheye_point(xd, yd, k, max_iters, tol, x, y);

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

CalibrateResult calibrate_camera_fisheye(
    std::span<const double* const> object_points_list,
    std::span<const double* const> image_points_list,
    std::span<const std::size_t> point_counts,
    std::size_t image_width,
    std::size_t image_height,
    std::span<const double> D_init,
    int flags,
    const double* K_init,
    std::size_t max_iters) {
    CalibrateResult out;
    const std::size_t n_views = object_points_list.size();
    if (n_views < 2 || image_points_list.size() != n_views || point_counts.size() != n_views) {
        return out;
    }

    std::size_t total_pts = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        if (!object_points_list[v] || !image_points_list[v] || point_counts[v] < 4) {
            return out;
        }
        total_pts += point_counts[v];
    }

    const double w_d = (image_width > 0) ? static_cast<double>(image_width) : 640.0;
    const double h_d = (image_height > 0) ? static_cast<double>(image_height) : 480.0;
    const double max_dim = std::max(w_d, h_d);

    double K[9] = {
        0.75 * max_dim, 0.0, 0.5 * w_d,
        0.0, 0.75 * max_dim, 0.5 * h_d,
        0.0, 0.0, 1.0
    };
    double d4[4]{};
    unpack_fisheye_4(D_init, d4);

    if (K_init != nullptr && (flags & kFisheyeCalibUseIntrinsicGuess) != 0) {
        std::copy_n(K_init, 9, K);
    }

    std::vector<std::array<double, 3>> rvecs(n_views);
    std::vector<std::array<double, 3>> tvecs(n_views);

    const bool planar = is_planar_points(object_points_list, point_counts);
    bool init_ok = false;

    if (planar) {
        std::vector<std::array<double, 9>> homographies(n_views);
        bool hom_ok = true;
        std::vector<double> undist_buf;
        for (std::size_t v = 0; v < n_views; ++v) {
            const double* pts_for_h = image_points_list[v];
            if (!D_init.empty()) {
                // Undistort to rectified pixels using provisional K and D_init to improve homography init
                undist_buf.resize(2 * point_counts[v]);
                if (undistort_points_fisheye(image_points_list[v], point_counts[v], K, D_init,
                                             undist_buf.data(), nullptr, K, 15, 1e-10)) {
                    pts_for_h = undist_buf.data();
                }
            }
            if (!estimate_planar_homography(object_points_list[v], pts_for_h, point_counts[v],
                                            homographies[v].data())) {
                hom_ok = false;
                break;
            }
        }
        if (hom_ok) {
            if ((flags & kFisheyeCalibUseIntrinsicGuess) == 0 || K_init == nullptr) {
                double K_zhang[9]{};
                if (extract_intrinsics_zhang_noskew(homographies, K_zhang) &&
                    K_zhang[0] > 0.1 * max_dim && K_zhang[0] < 5.0 * max_dim &&
                    K_zhang[4] > 0.1 * max_dim && K_zhang[4] < 5.0 * max_dim) {
                    std::copy_n(K_zhang, 9, K);
                    if (image_width > 0 && image_height > 0 &&
                        (K[2] < 0.1 * w_d || K[2] > 0.9 * w_d || K[5] < 0.1 * h_d || K[5] > 0.9 * h_d)) {
                        K[2] = 0.5 * w_d;
                        K[5] = 0.5 * h_d;
                    }
                }
            }
            double K_inv[9]{};
            if (slimcv::linalg::inv(K, 3, K_inv)) {
                init_ok = true;
                for (std::size_t v = 0; v < n_views; ++v) {
                    if (!extrinsics_from_homography(K_inv, homographies[v].data(),
                                                    rvecs[v].data(), tvecs[v].data())) {
                        init_ok = false;
                        break;
                    }
                }
            }
        }
    }

    if (!init_ok) {
        for (std::size_t v = 0; v < n_views; ++v) {
            const auto pnp = solve_pnp_sqpnp(
                object_points_list[v], image_points_list[v], point_counts[v], K,
                std::span<const double>(d4, 4), DistortionModel::fisheye);
            if (!pnp.success) {
                return out;
            }
            rvecs[v] = pnp.rvec;
            tvecs[v] = pnp.tvec;
        }
    }

    // Helper to run LM over a configurable parameter subset:
    // Parameters layout:
    //   [fx, (fy if !fix_aspect), (cx, cy if !fix_pp), (k1..k4 for unfixed), rvecs(3V), tvecs(3V)]
    auto run_fisheye_lm = [&](bool opt_pp, bool opt_aspect,
                              const std::array<bool, 4>& opt_k,
                              std::size_t iters, double init_lambda) {
        const double aspect_ratio = (std::abs(K[0]) > 1e-12) ? (K[4] / K[0]) : 1.0;

        std::vector<int> k_indices;
        for (int i = 0; i < 4; ++i) {
            if (opt_k[static_cast<std::size_t>(i)]) k_indices.push_back(i);
        }

        const std::size_t idx_fx = 0;
        std::size_t cur = 1;
        const std::size_t idx_fy = opt_aspect ? cur++ : 0;
        const std::size_t idx_cx = opt_pp ? cur++ : 0;
        const std::size_t idx_cy = opt_pp ? cur++ : 0;
        const std::size_t idx_k_start = cur;
        cur += k_indices.size();
        const std::size_t idx_poses = cur;
        const std::size_t n_params = idx_poses + 6 * n_views;
        const std::size_t m_res = 2 * total_pts;

        std::vector<double> x0(n_params, 0.0);
        x0[idx_fx] = K[0];
        if (opt_aspect) x0[idx_fy] = K[4];
        if (opt_pp) {
            x0[idx_cx] = K[2];
            x0[idx_cy] = K[5];
        }
        for (std::size_t i = 0; i < k_indices.size(); ++i) {
            x0[idx_k_start + i] = d4[k_indices[i]];
        }
        for (std::size_t v = 0; v < n_views; ++v) {
            const std::size_t off = idx_poses + 6 * v;
            x0[off + 0] = rvecs[v][0]; x0[off + 1] = rvecs[v][1]; x0[off + 2] = rvecs[v][2];
            x0[off + 3] = tvecs[v][0]; x0[off + 4] = tvecs[v][1]; x0[off + 5] = tvecs[v][2];
        }

        const std::size_t local_jac_cols = 14; // 10 + 4 fisheye coeffs
        auto lm_fn = [&](const double* x, double* residuals, double* jacobian) {
            const double fx = x[idx_fx];
            const double fy = opt_aspect ? x[idx_fy] : (fx * aspect_ratio);
            const double cx = opt_pp ? x[idx_cx] : K[2];
            const double cy = opt_pp ? x[idx_cy] : K[5];
            const double K_cur[9] = {
                fx, 0.0, cx,
                0.0, fy, cy,
                0.0, 0.0, 1.0
            };
            double d_cur[4] = {d4[0], d4[1], d4[2], d4[3]};
            for (std::size_t i = 0; i < k_indices.size(); ++i) {
                d_cur[k_indices[i]] = x[idx_k_start + i];
            }
            const std::span<const double> d_span(d_cur, 4);

            if (jacobian) {
                std::fill_n(jacobian, m_res * n_params, 0.0);
            }

            std::size_t pt_offset = 0;
            std::vector<double> proj_buf;
            std::vector<double> jac_buf;
            for (std::size_t v = 0; v < n_views; ++v) {
                const std::size_t nv = point_counts[v];
                const std::size_t pose_off = idx_poses + 6 * v;
                const double* rv = x + pose_off;
                const double* tv = x + pose_off + 3;

                proj_buf.resize(2 * nv);
                double* j_local = nullptr;
                if (jacobian) {
                    jac_buf.resize(2 * nv * local_jac_cols);
                    j_local = jac_buf.data();
                }
                project_points_rvec(object_points_list[v], nv, rv, tv, K_cur, d_span,
                                    DistortionModel::fisheye, proj_buf.data(), j_local);

                const double* obs = image_points_list[v];
                for (std::size_t i = 0; i < nv; ++i) {
                    const std::size_t ru = 2 * (pt_offset + i);
                    const std::size_t rv_idx = ru + 1;
                    residuals[ru] = proj_buf[2 * i + 0] - obs[2 * i + 0];
                    residuals[rv_idx] = proj_buf[2 * i + 1] - obs[2 * i + 1];

                    if (jacobian) {
                        const double* lu = j_local + (2 * i) * local_jac_cols;
                        const double* lv = j_local + (2 * i + 1) * local_jac_cols;
                        double* gu = jacobian + ru * n_params;
                        double* gv = jacobian + rv_idx * n_params;

                        if (opt_aspect) {
                            gu[idx_fx] = lu[6]; gu[idx_fy] = lu[7];
                            gv[idx_fx] = lv[6]; gv[idx_fy] = lv[7];
                        } else {
                            gu[idx_fx] = lu[6] + aspect_ratio * lu[7];
                            gv[idx_fx] = lv[6] + aspect_ratio * lv[7];
                        }
                        if (opt_pp) {
                            gu[idx_cx] = lu[8]; gu[idx_cy] = lu[9];
                            gv[idx_cx] = lv[8]; gv[idx_cy] = lv[9];
                        }
                        for (std::size_t ki = 0; ki < k_indices.size(); ++ki) {
                            const int k_id = k_indices[ki];
                            gu[idx_k_start + ki] = lu[10 + k_id];
                            gv[idx_k_start + ki] = lv[10 + k_id];
                        }
                        for (std::size_t p = 0; p < 6; ++p) {
                            gu[pose_off + p] = lu[p];
                            gv[pose_off + p] = lv[p];
                        }
                    }
                }
                pt_offset += nv;
            }
        };

        slimcv::optimize::LmOptions lm_opts;
        lm_opts.max_iters = iters;
        lm_opts.ftol = 1e-12;
        lm_opts.xtol = 1e-12;
        lm_opts.gtol = 1e-12;
        lm_opts.init_lambda = init_lambda;
        lm_opts.loss = slimcv::optimize::RobustLoss::trivial;

        const auto lm_res = slimcv::optimize::levenberg_marquardt(
            m_res, n_params, x0.data(), lm_fn, nullptr, nullptr, lm_opts, true);

        const double* xf = lm_res.x.data();
        K[0] = xf[idx_fx];
        K[4] = opt_aspect ? xf[idx_fy] : (xf[idx_fx] * aspect_ratio);
        if (opt_pp) {
            K[2] = xf[idx_cx];
            K[5] = xf[idx_cy];
        }
        for (std::size_t i = 0; i < k_indices.size(); ++i) {
            d4[k_indices[i]] = xf[idx_k_start + i];
        }
        for (std::size_t v = 0; v < n_views; ++v) {
            const std::size_t off = idx_poses + 6 * v;
            rvecs[v] = {xf[off + 0], xf[off + 1], xf[off + 2]};
            tvecs[v] = {xf[off + 3], xf[off + 4], xf[off + 5]};
        }
        return lm_res;
    };

    const bool opt_pp = (flags & kFisheyeCalibFixPrincipalPoint) == 0;
    const bool opt_aspect = (flags & kFisheyeCalibFixAspectRatio) == 0;
    const std::array<bool, 4> opt_k_full = {
        (flags & kFisheyeCalibFixK1) == 0,
        (flags & kFisheyeCalibFixK2) == 0,
        (flags & kFisheyeCalibFixK3) == 0,
        (flags & kFisheyeCalibFixK4) == 0,
    };

    // Stage 1: stabilized warm-up over focal length, k1, k2, and poses (with cx, cy fixed)
    const std::array<bool, 4> opt_k_stage1 = {opt_k_full[0], opt_k_full[1], false, false};
    run_fisheye_lm(false, opt_aspect, opt_k_stage1, std::min<std::size_t>(30, max_iters), 1e-2);

    // Stage 2: full joint LM over [fx, fy, cx, cy, k1..k4, rvecs, tvecs]
    const auto lm_final = run_fisheye_lm(opt_pp, opt_aspect, opt_k_full, max_iters, 1e-3);

    out.camera_matrix = {
        K[0], 0.0, K[2],
        0.0,  K[4], K[5],
        0.0,  0.0, 1.0
    };
    out.dist_coeffs.assign(d4, d4 + 4);
    out.rvecs = std::move(rvecs);
    out.tvecs = std::move(tvecs);
    out.rms = std::sqrt((2.0 * lm_final.cost) / static_cast<double>(total_pts));
    out.converged = lm_final.converged || out.rms < 1e-6;
    return out;
}

CalibrateStereoResult calibrate_stereo(
    std::span<const double* const> object_points_list,
    std::span<const double* const> image_points_1,
    std::span<const double* const> image_points_2,
    std::span<const std::size_t> point_counts,
    const double K1_in[9],
    std::span<const double> D1_in,
    const double K2_in[9],
    std::span<const double> D2_in,
    std::size_t image_width,
    std::size_t image_height,
    bool fix_intrinsics,
    std::size_t max_iters) {
    CalibrateStereoResult out;
    const std::size_t n_views = object_points_list.size();
    if (n_views < 1 || image_points_1.size() != n_views ||
        image_points_2.size() != n_views || point_counts.size() != n_views ||
        !K1_in || !K2_in) {
        return out;
    }
    if (!all_finite(K1_in, 9) || !all_finite(K2_in, 9) ||
        K1_in[0] <= 0.0 || K1_in[4] <= 0.0 || K2_in[0] <= 0.0 || K2_in[4] <= 0.0) {
        return out;
    }
    (void)image_width;
    (void)image_height;

    std::size_t total_pts = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        if (!object_points_list[v] || !image_points_1[v] || !image_points_2[v] || point_counts[v] < 4) {
            return out;
        }
        total_pts += point_counts[v];
    }

    std::array<double, 9> K1{}, K2{};
    std::copy_n(K1_in, 9, K1.data());
    std::copy_n(K2_in, 9, K2.data());

    const std::size_t nd1 = D1_in.empty() ? (fix_intrinsics ? 0 : 4) : std::min<std::size_t>(D1_in.size(), 8);
    const std::size_t nd2 = D2_in.empty() ? (fix_intrinsics ? 0 : 4) : std::min<std::size_t>(D2_in.size(), 8);
    std::vector<double> D1(nd1, 0.0), D2(nd2, 0.0);
    for (std::size_t i = 0; i < std::min(nd1, D1_in.size()); ++i) D1[i] = D1_in[i];
    for (std::size_t i = 0; i < std::min(nd2, D2_in.size()); ++i) D2[i] = D2_in[i];

    // Solve per-view PnP for cam1 and cam2
    std::vector<std::array<double, 3>> r1_list(n_views), t1_list(n_views);
    std::vector<std::array<double, 3>> r2_list(n_views), t2_list(n_views);
    std::vector<std::array<double, 9>> R_rel_cands(n_views);
    std::vector<std::array<double, 3>> T_rel_cands(n_views);

    for (std::size_t v = 0; v < n_views; ++v) {
        auto pnp1 = solve_pnp_sqpnp(object_points_list[v], image_points_1[v], point_counts[v],
                                    K1.data(), D1, DistortionModel::pinhole);
        auto pnp2 = solve_pnp_sqpnp(object_points_list[v], image_points_2[v], point_counts[v],
                                    K2.data(), D2, DistortionModel::pinhole);
        if (!pnp1.success || !pnp2.success) {
            return out;
        }
        polish_single_view_pose(object_points_list[v], image_points_1[v], point_counts[v],
                                K1.data(), D1, DistortionModel::pinhole, pnp1.rvec.data(), pnp1.tvec.data());
        polish_single_view_pose(object_points_list[v], image_points_2[v], point_counts[v],
                                K2.data(), D2, DistortionModel::pinhole, pnp2.rvec.data(), pnp2.tvec.data());
        r1_list[v] = pnp1.rvec;
        t1_list[v] = pnp1.tvec;
        r2_list[v] = pnp2.rvec;
        t2_list[v] = pnp2.tvec;

        double R1[9]{}, R2[9]{};
        slimcv::lie::so3_exp(r1_list[v].data(), R1);
        slimcv::lie::so3_exp(r2_list[v].data(), R2);
        // R_rel = R2 * R1^T, T_rel = t2 - R_rel * t1
        double R1_T[9] = {
            R1[0], R1[3], R1[6],
            R1[1], R1[4], R1[7],
            R1[2], R1[5], R1[8]
        };
        mat3_mul(R2, R1_T, R_rel_cands[v].data());
        double Rt1[3]{};
        mat3_mul_vec(R_rel_cands[v].data(), t1_list[v].data(), Rt1);
        T_rel_cands[v] = {
            t2_list[v][0] - Rt1[0],
            t2_list[v][1] - Rt1[1],
            t2_list[v][2] - Rt1[2]
        };
    }

    // Pick initial (R_rel, T_rel) minimizing total stereo reprojection error across all views
    std::size_t best_v = 0;
    double best_sq = std::numeric_limits<double>::infinity();
    for (std::size_t v = 0; v < n_views; ++v) {
        const double sq = compute_stereo_reproj_sq(
            object_points_list, image_points_1, image_points_2, point_counts,
            K1.data(), D1, K2.data(), D2,
            R_rel_cands[v].data(), T_rel_cands[v].data(), r1_list, t1_list);
        if (sq < best_sq) {
            best_sq = sq;
            best_v = v;
        }
    }

    double r_rel_init[3]{};
    slimcv::lie::so3_log(R_rel_cands[best_v].data(), r_rel_init);
    const std::array<double, 3> T_rel_init = T_rel_cands[best_v];

    // Parameter vector layout:
    // If !fix_intrinsics:
    //   [fx1, fy1, cx1, cy1, D1(nd1), fx2, fy2, cx2, cy2, D2(nd2), r_rel(3), t_rel(3), (r1_v, t1_v)_{v}]
    // If fix_intrinsics:
    //   [r_rel(3), t_rel(3), (r1_v, t1_v)_{v}]
    const std::size_t off_intr1 = 0;
    const std::size_t n_intr1 = fix_intrinsics ? 0 : (4 + nd1);
    const std::size_t off_intr2 = n_intr1;
    const std::size_t n_intr2 = fix_intrinsics ? 0 : (4 + nd2);
    const std::size_t off_rel = n_intr1 + n_intr2;
    const std::size_t off_poses = off_rel + 6;
    const std::size_t n_params = off_poses + 6 * n_views;
    const std::size_t m_res = 4 * total_pts;

    std::vector<double> x0(n_params, 0.0);
    if (!fix_intrinsics) {
        x0[off_intr1 + 0] = K1[0]; x0[off_intr1 + 1] = K1[4];
        x0[off_intr1 + 2] = K1[2]; x0[off_intr1 + 3] = K1[5];
        for (std::size_t i = 0; i < nd1; ++i) x0[off_intr1 + 4 + i] = D1[i];

        x0[off_intr2 + 0] = K2[0]; x0[off_intr2 + 1] = K2[4];
        x0[off_intr2 + 2] = K2[2]; x0[off_intr2 + 3] = K2[5];
        for (std::size_t i = 0; i < nd2; ++i) x0[off_intr2 + 4 + i] = D2[i];
    }
    x0[off_rel + 0] = r_rel_init[0]; x0[off_rel + 1] = r_rel_init[1]; x0[off_rel + 2] = r_rel_init[2];
    x0[off_rel + 3] = T_rel_init[0]; x0[off_rel + 4] = T_rel_init[1]; x0[off_rel + 5] = T_rel_init[2];
    for (std::size_t v = 0; v < n_views; ++v) {
        const std::size_t po = off_poses + 6 * v;
        x0[po + 0] = r1_list[v][0]; x0[po + 1] = r1_list[v][1]; x0[po + 2] = r1_list[v][2];
        x0[po + 3] = t1_list[v][0]; x0[po + 4] = t1_list[v][1]; x0[po + 5] = t1_list[v][2];
    }

    auto stereo_lm_fn = [&](const double* x, double* residuals, double* jacobian) {
        double K1_cur[9]{}, K2_cur[9]{};
        std::copy_n(K1.data(), 9, K1_cur);
        std::copy_n(K2.data(), 9, K2_cur);
        std::span<const double> d1_cur = D1;
        std::span<const double> d2_cur = D2;
        if (!fix_intrinsics) {
            K1_cur[0] = x[off_intr1 + 0]; K1_cur[4] = x[off_intr1 + 1];
            K1_cur[2] = x[off_intr1 + 2]; K1_cur[5] = x[off_intr1 + 3];
            d1_cur = std::span<const double>(x + off_intr1 + 4, nd1);

            K2_cur[0] = x[off_intr2 + 0]; K2_cur[4] = x[off_intr2 + 1];
            K2_cur[2] = x[off_intr2 + 2]; K2_cur[5] = x[off_intr2 + 3];
            d2_cur = std::span<const double>(x + off_intr2 + 4, nd2);
        }

        const double* r_rel = x + off_rel;
        const double* t_rel = x + off_rel + 3;
        double R_rel[9]{}, Jl_rel[9]{};
        slimcv::lie::so3_exp(r_rel, R_rel);
        if (jacobian) {
            slimcv::lie::so3_left_jacobian(r_rel, Jl_rel);
            std::fill_n(jacobian, m_res * n_params, 0.0);
        }

        const std::size_t jc1 = 10 + nd1;
        const std::size_t jc2 = 10 + nd2;
        std::vector<double> proj1, proj2, j1_buf, j2_buf;
        std::size_t pt_offset = 0;

        for (std::size_t v = 0; v < n_views; ++v) {
            const std::size_t nv = point_counts[v];
            const std::size_t po = off_poses + 6 * v;
            const double* r1 = x + po;
            const double* t1 = x + po + 3;
            double R1[9]{}, Jl_1[9]{}, R2[9]{}, r2[3]{}, t2[3]{}, Rrel_t1[3]{};
            slimcv::lie::so3_exp(r1, R1);
            mat3_mul(R_rel, R1, R2);
            slimcv::lie::so3_log(R2, r2);
            mat3_mul_vec(R_rel, t1, Rrel_t1);
            t2[0] = Rrel_t1[0] + t_rel[0];
            t2[1] = Rrel_t1[1] + t_rel[1];
            t2[2] = Rrel_t1[2] + t_rel[2];

            proj1.resize(2 * nv);
            proj2.resize(2 * nv);
            double* j1_ptr = nullptr;
            double* j2_ptr = nullptr;
            if (jacobian) {
                slimcv::lie::so3_left_jacobian(r1, Jl_1);
                j1_buf.resize(2 * nv * jc1);
                j2_buf.resize(2 * nv * jc2);
                j1_ptr = j1_buf.data();
                j2_ptr = j2_buf.data();
            }

            project_points(object_points_list[v], nv, R1, t1, K1_cur, d1_cur,
                           DistortionModel::pinhole, proj1.data(), j1_ptr, r1);
            project_points(object_points_list[v], nv, R2, t2, K2_cur, d2_cur,
                           DistortionModel::pinhole, proj2.data(), j2_ptr, r2);

            const double* obs1 = image_points_1[v];
            const double* obs2 = image_points_2[v];
            const double* obj = object_points_list[v];

            for (std::size_t i = 0; i < nv; ++i) {
                const std::size_t r1_u = 4 * (pt_offset + i) + 0;
                const std::size_t r1_v = 4 * (pt_offset + i) + 1;
                const std::size_t r2_u = 4 * (pt_offset + i) + 2;
                const std::size_t r2_v = 4 * (pt_offset + i) + 3;

                residuals[r1_u] = proj1[2 * i + 0] - obs1[2 * i + 0];
                residuals[r1_v] = proj1[2 * i + 1] - obs1[2 * i + 1];
                residuals[r2_u] = proj2[2 * i + 0] - obs2[2 * i + 0];
                residuals[r2_v] = proj2[2 * i + 1] - obs2[2 * i + 1];

                if (jacobian) {
                    // Camera 1 row
                    const double* lu1 = j1_ptr + (2 * i + 0) * jc1;
                    const double* lv1 = j1_ptr + (2 * i + 1) * jc1;
                    double* gu1 = jacobian + r1_u * n_params;
                    double* gv1 = jacobian + r1_v * n_params;

                    if (!fix_intrinsics) {
                        for (std::size_t k = 0; k < 4 + nd1; ++k) {
                            gu1[off_intr1 + k] = lu1[6 + k];
                            gv1[off_intr1 + k] = lv1[6 + k];
                        }
                    }
                    for (std::size_t k = 0; k < 6; ++k) {
                        gu1[po + k] = lu1[k];
                        gv1[po + k] = lv1[k];
                    }

                    // Camera 2 row: Xc2 = R_rel * (R1 * Xw + t1) + t_rel
                    const double* lu2 = j2_ptr + (2 * i + 0) * jc2;
                    const double* lv2 = j2_ptr + (2 * i + 1) * jc2;
                    double* gu2 = jacobian + r2_u * n_params;
                    double* gv2 = jacobian + r2_v * n_params;

                    if (!fix_intrinsics) {
                        for (std::size_t k = 0; k < 4 + nd2; ++k) {
                            gu2[off_intr2 + k] = lu2[6 + k];
                            gv2[off_intr2 + k] = lv2[6 + k];
                        }
                    }

                    // duv2 / dXc2 is columns 3..5 of lu2, lv2 (since dXc2 / dt2 = I_3)
                    const double du2_dXc[3] = {lu2[3], lu2[4], lu2[5]};
                    const double dv2_dXc[3] = {lv2[3], lv2[4], lv2[5]};

                    // dXc2 / dt_rel = I_3
                    gu2[off_rel + 3] = du2_dXc[0];
                    gu2[off_rel + 4] = du2_dXc[1];
                    gu2[off_rel + 5] = du2_dXc[2];
                    gv2[off_rel + 3] = dv2_dXc[0];
                    gv2[off_rel + 4] = dv2_dXc[1];
                    gv2[off_rel + 5] = dv2_dXc[2];

                    // X_rot1 = R1 * Xw
                    const double Xw[3] = {obj[3 * i + 0], obj[3 * i + 1], obj[3 * i + 2]};
                    double X_rot1[3]{};
                    mat3_mul_vec(R1, Xw, X_rot1);
                    const double X_cam1[3] = {X_rot1[0] + t1[0], X_rot1[1] + t1[1], X_rot1[2] + t1[2]};
                    double Rrel_Xcam1[3]{};
                    mat3_mul_vec(R_rel, X_cam1, Rrel_Xcam1);

                    // dXc2 / dr_rel = -[R_rel * X_cam1]_x * Jl(r_rel)
                    const double neg_rx_rel[9] = {
                         0.0,            Rrel_Xcam1[2], -Rrel_Xcam1[1],
                        -Rrel_Xcam1[2],  0.0,            Rrel_Xcam1[0],
                         Rrel_Xcam1[1], -Rrel_Xcam1[0],  0.0
                    };
                    double dXc2_drrel[9]{};
                    mat3_mul(neg_rx_rel, Jl_rel, dXc2_drrel);
                    for (int c = 0; c < 3; ++c) {
                        gu2[off_rel + c] = du2_dXc[0] * dXc2_drrel[c] +
                                           du2_dXc[1] * dXc2_drrel[3 + c] +
                                           du2_dXc[2] * dXc2_drrel[6 + c];
                        gv2[off_rel + c] = dv2_dXc[0] * dXc2_drrel[c] +
                                           dv2_dXc[1] * dXc2_drrel[3 + c] +
                                           dv2_dXc[2] * dXc2_drrel[6 + c];
                    }

                    // dXc2 / dt1 = R_rel
                    for (int c = 0; c < 3; ++c) {
                        gu2[po + 3 + c] = du2_dXc[0] * R_rel[c] +
                                          du2_dXc[1] * R_rel[3 + c] +
                                          du2_dXc[2] * R_rel[6 + c];
                        gv2[po + 3 + c] = dv2_dXc[0] * R_rel[c] +
                                          dv2_dXc[1] * R_rel[3 + c] +
                                          dv2_dXc[2] * R_rel[6 + c];
                    }

                    // dXc2 / dr1 = R_rel * (-[R1 * Xw]_x * Jl(r1))
                    const double neg_rx1[9] = {
                         0.0,        X_rot1[2], -X_rot1[1],
                        -X_rot1[2],  0.0,        X_rot1[0],
                         X_rot1[1], -X_rot1[0],  0.0
                    };
                    double dXc1_dr1[9]{}, dXc2_dr1[9]{};
                    mat3_mul(neg_rx1, Jl_1, dXc1_dr1);
                    mat3_mul(R_rel, dXc1_dr1, dXc2_dr1);
                    for (int c = 0; c < 3; ++c) {
                        gu2[po + c] = du2_dXc[0] * dXc2_dr1[c] +
                                      du2_dXc[1] * dXc2_dr1[3 + c] +
                                      du2_dXc[2] * dXc2_dr1[6 + c];
                        gv2[po + c] = dv2_dXc[0] * dXc2_dr1[c] +
                                      dv2_dXc[1] * dXc2_dr1[3 + c] +
                                      dv2_dXc[2] * dXc2_dr1[6 + c];
                    }
                }
            }
            pt_offset += nv;
        }
    };

    slimcv::optimize::LmOptions lm_opts;
    lm_opts.max_iters = max_iters;
    lm_opts.ftol = 1e-12;
    lm_opts.xtol = 1e-12;
    lm_opts.gtol = 1e-12;
    lm_opts.init_lambda = 1e-3;
    lm_opts.loss = slimcv::optimize::RobustLoss::trivial;

    const auto lm_res = slimcv::optimize::levenberg_marquardt(
        m_res, n_params, x0.data(), stereo_lm_fn, nullptr, nullptr, lm_opts, true);

    const double* xf = lm_res.x.data();
    out.K1 = K1;
    out.K2 = K2;
    out.D1 = D1;
    out.D2 = D2;
    if (!fix_intrinsics) {
        out.K1[0] = xf[off_intr1 + 0]; out.K1[4] = xf[off_intr1 + 1];
        out.K1[2] = xf[off_intr1 + 2]; out.K1[5] = xf[off_intr1 + 3];
        for (std::size_t i = 0; i < nd1; ++i) out.D1[i] = xf[off_intr1 + 4 + i];

        out.K2[0] = xf[off_intr2 + 0]; out.K2[4] = xf[off_intr2 + 1];
        out.K2[2] = xf[off_intr2 + 2]; out.K2[5] = xf[off_intr2 + 3];
        for (std::size_t i = 0; i < nd2; ++i) out.D2[i] = xf[off_intr2 + 4 + i];
    }

    slimcv::lie::so3_exp(xf + off_rel, out.R.data());
    out.T = {xf[off_rel + 3], xf[off_rel + 4], xf[off_rel + 5]};

    // Essential matrix E = [T]_x * R
    const double Tx[9] = {
         0.0,       -out.T[2],  out.T[1],
         out.T[2],   0.0,      -out.T[0],
        -out.T[1],   out.T[0],  0.0
    };
    mat3_mul(Tx, out.R.data(), out.E.data());

    // Fundamental matrix F = K2^-T * E * K1^-1
    double K1_inv[9]{}, K2_inv[9]{};
    if (slimcv::linalg::inv(out.K1.data(), 3, K1_inv) &&
        slimcv::linalg::inv(out.K2.data(), 3, K2_inv)) {
        const double K2_inv_T[9] = {
            K2_inv[0], K2_inv[3], K2_inv[6],
            K2_inv[1], K2_inv[4], K2_inv[7],
            K2_inv[2], K2_inv[5], K2_inv[8]
        };
        double tmp[9]{};
        mat3_mul(out.E.data(), K1_inv, tmp);
        mat3_mul(K2_inv_T, tmp, out.F.data());
    }

    out.rms = std::sqrt((2.0 * lm_res.cost) / static_cast<double>(2 * total_pts));
    out.converged = lm_res.converged || out.rms < 1e-6;
    return out;
}

}  // namespace slimcv::calib3d
