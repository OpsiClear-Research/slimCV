#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/optimize.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::calib3d {
namespace {

inline void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r + 0] * B[0 + c] +
                         A[3 * r + 1] * B[3 + c] +
                         A[3 * r + 2] * B[6 + c];
        }
    }
}

inline void mat3_mul_T_left(const double A[9], const double B[9], double C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[0 * 3 + r] * B[0 + c] +
                         A[1 * 3 + r] * B[3 + c] +
                         A[2 * 3 + r] * B[6 + c];
        }
    }
}

inline void mat3_mul_vec(const double A[9], const double v[3], double out[3]) noexcept {
    out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

inline void mat3_T_mul_vec(const double A[9], const double v[3], double out[3]) noexcept {
    out[0] = A[0] * v[0] + A[3] * v[1] + A[6] * v[2];
    out[1] = A[1] * v[0] + A[4] * v[1] + A[7] * v[2];
    out[2] = A[2] * v[0] + A[5] * v[1] + A[8] * v[2];
}

inline void mat4_mul(const double A[16], const double B[16], double C[16]) noexcept {
    double out[16]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[4 * r + c] =
                A[4 * r + 0] * B[0 + c] +
                A[4 * r + 1] * B[4 + c] +
                A[4 * r + 2] * B[8 + c] +
                A[4 * r + 3] * B[12 + c];
        }
    }
    std::copy_n(out, 16, C);
}

inline bool is_valid_depth(double d, double min_d, double max_d) noexcept {
    return std::isfinite(d) && d >= min_d && d <= max_d;
}

struct PyramidLevel {
    std::size_t h = 0;
    std::size_t w = 0;
    std::array<double, 9> K{};
    std::vector<double> gray0;
    std::vector<double> depth0;
    std::vector<double> gray1;
    std::vector<double> depth1;
};

void compute_image_gradients(
    const double* img,
    std::size_t h,
    std::size_t w,
    std::vector<double>& gx,
    std::vector<double>& gy) {
    gx.assign(h * w, 0.0);
    gy.assign(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const double inv_dy = (yp > ym) ? (1.0 / static_cast<double>(yp - ym)) : 0.0;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < w) ? (x + 1) : (w - 1);
            const double inv_dx = (xp > xm) ? (1.0 / static_cast<double>(xp - xm)) : 0.0;
            gx[y * w + x] = (img[y * w + xp] - img[y * w + xm]) * inv_dx;
            gy[y * w + x] = (img[yp * w + x] - img[ym * w + x]) * inv_dy;
        }
    }
}

void compute_depth_gradients(
    const double* depth,
    std::size_t h,
    std::size_t w,
    double min_d,
    double max_d,
    std::vector<double>& gx,
    std::vector<double>& gy) {
    gx.assign(h * w, 0.0);
    gy.assign(h * w, 0.0);
    for (std::size_t y = 1; y + 1 < h; ++y) {
        for (std::size_t x = 1; x + 1 < w; ++x) {
            const double dc = depth[y * w + x];
            if (!is_valid_depth(dc, min_d, max_d)) continue;
            const double dl = depth[y * w + (x - 1)];
            const double dr = depth[y * w + (x + 1)];
            if (is_valid_depth(dl, min_d, max_d) && is_valid_depth(dr, min_d, max_d) &&
                std::abs(dr - dl) < 0.25) {
                gx[y * w + x] = 0.5 * (dr - dl);
            }
            const double du = depth[(y - 1) * w + x];
            const double dd = depth[(y + 1) * w + x];
            if (is_valid_depth(du, min_d, max_d) && is_valid_depth(dd, min_d, max_d) &&
                std::abs(dd - du) < 0.25) {
                gy[y * w + x] = 0.5 * (dd - du);
            }
        }
    }
}

inline double sample_bilinear(const double* img, std::size_t w, double x, double y) noexcept {
    const std::size_t ix = static_cast<std::size_t>(x);
    const std::size_t iy = static_cast<std::size_t>(y);
    const double fx = x - static_cast<double>(ix);
    const double fy = y - static_cast<double>(iy);
    const double* r0 = img + iy * w + ix;
    const double* r1 = r0 + w;
    const double v0 = r0[0] + fx * (r0[1] - r0[0]);
    const double v1 = r1[0] + fx * (r1[1] - r1[0]);
    return v0 + fy * (v1 - v0);
}

inline bool sample_depth_bilinear(
    const double* depth,
    std::size_t w,
    double x,
    double y,
    double min_d,
    double max_d,
    double& out_d) noexcept {
    const std::size_t ix = static_cast<std::size_t>(x);
    const std::size_t iy = static_cast<std::size_t>(y);
    const double fx = x - static_cast<double>(ix);
    const double fy = y - static_cast<double>(iy);
    const double* r0 = depth + iy * w + ix;
    const double* r1 = r0 + w;
    const double d00 = r0[0], d01 = r0[1], d10 = r1[0], d11 = r1[1];
    if (!is_valid_depth(d00, min_d, max_d) || !is_valid_depth(d01, min_d, max_d) ||
        !is_valid_depth(d10, min_d, max_d) || !is_valid_depth(d11, min_d, max_d)) {
        return false;
    }
    const double d_min = std::min({d00, d01, d10, d11});
    const double d_max = std::max({d00, d01, d10, d11});
    if (d_max - d_min > 0.25) {
        return false;
    }
    const double v0 = d00 + fx * (d01 - d00);
    const double v1 = d10 + fx * (d11 - d10);
    out_d = v0 + fy * (v1 - v0);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// ImuPreintegrator
// ---------------------------------------------------------------------------

ImuPreintegrator::ImuPreintegrator(
    double gyro_noise,
    double accel_noise,
    double bias_walk_gyro,
    double bias_walk_accel,
    const double bias_gyro[3],
    const double bias_accel[3],
    const double gravity[3])
    : gyro_noise_(gyro_noise),
      accel_noise_(accel_noise),
      bias_walk_gyro_(bias_walk_gyro),
      bias_walk_accel_(bias_walk_accel) {
    if (gyro_noise_ < 0.0 || accel_noise_ < 0.0 ||
        bias_walk_gyro_ < 0.0 || bias_walk_accel_ < 0.0 ||
        !std::isfinite(gyro_noise_) || !std::isfinite(accel_noise_) ||
        !std::isfinite(bias_walk_gyro_) || !std::isfinite(bias_walk_accel_)) {
        throw std::invalid_argument("ImuPreintegrator: noise parameters must be non-negative and finite");
    }
    if (gravity != nullptr) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(gravity[i])) {
                throw std::invalid_argument("ImuPreintegrator: gravity must be finite");
            }
            g_[static_cast<std::size_t>(i)] = gravity[i];
        }
    }
    reset(bias_gyro, bias_accel);
}

void ImuPreintegrator::reset(const double* bias_gyro, const double* bias_accel) {
    if (bias_gyro != nullptr) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(bias_gyro[i])) {
                throw std::invalid_argument("ImuPreintegrator: bias_gyro must be finite");
            }
            bg_[static_cast<std::size_t>(i)] = bias_gyro[i];
        }
    }
    if (bias_accel != nullptr) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(bias_accel[i])) {
                throw std::invalid_argument("ImuPreintegrator: bias_accel must be finite");
            }
            ba_[static_cast<std::size_t>(i)] = bias_accel[i];
        }
    }
    delta_R_ = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    delta_p_ = {0.0, 0.0, 0.0};
    delta_v_ = {0.0, 0.0, 0.0};
    dt_sum_ = 0.0;
    cov_.fill(0.0);
    dR_dbg_.fill(0.0);
    dv_dba_.fill(0.0);
    dv_dbg_.fill(0.0);
    dp_dba_.fill(0.0);
    dp_dbg_.fill(0.0);
}

void ImuPreintegrator::integrate(const double gyro[3], const double accel[3], double dt) {
    if (!gyro || !accel) {
        throw std::invalid_argument("ImuPreintegrator::integrate: null measurement pointer");
    }
    if (!(dt > 0.0) || !std::isfinite(dt)) {
        throw std::invalid_argument("ImuPreintegrator::integrate: dt must be positive and finite");
    }
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(gyro[i]) || !std::isfinite(accel[i])) {
            throw std::invalid_argument("ImuPreintegrator::integrate: non-finite IMU measurement");
        }
    }

    const double w[3] = {gyro[0] - bg_[0], gyro[1] - bg_[1], gyro[2] - bg_[2]};
    const double a[3] = {accel[0] - ba_[0], accel[1] - ba_[1], accel[2] - ba_[2]};
    const double theta[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
    const double dt2 = dt * dt;

    double dR_step[9]{}, Jr[9]{};
    slimcv::lie::so3_exp(theta, dR_step);
    slimcv::lie::so3_right_jacobian(theta, Jr);

    // a_hat = [a]_x
    double a_hat[9]{};
    slimcv::lie::so3_hat(a, a_hat);
    double dR_ahat[9]{};
    mat3_mul(delta_R_.data(), a_hat, dR_ahat);

    // 1. Covariance propagation: P_{k+1} = F * P_k * F^T + G * Q * G^T
    // State order: [dphi(3), dv(3), dp(3)]
    double F[81]{};
    for (int i = 0; i < 9; ++i) F[i * 9 + i] = 1.0;

    // F00 = dR_step^T
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F[r * 9 + c] = dR_step[c * 3 + r];
        }
    }
    // F10 = -delta_R * [a]_x * dt
    // F20 = -0.5 * delta_R * [a]_x * dt^2
    // F21 = I_3 * dt
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F[(3 + r) * 9 + c] = -dR_ahat[3 * r + c] * dt;
            F[(6 + r) * 9 + c] = -0.5 * dR_ahat[3 * r + c] * dt2;
        }
        F[(6 + r) * 9 + (3 + r)] = dt;
    }

    double FP[81]{};
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            double s = 0.0;
            for (int k = 0; k < 9; ++k) {
                s += F[r * 9 + k] * cov_[k * 9 + c];
            }
            FP[r * 9 + c] = s;
        }
    }

    double P_next[81]{};
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            double s = 0.0;
            for (int k = 0; k < 9; ++k) {
                s += FP[r * 9 + k] * F[c * 9 + k];
            }
            P_next[r * 9 + c] = s;
        }
    }

    // Add G * Q * G^T where Q = diag(gyro_noise^2 / dt * I_3, accel_noise^2 / dt * I_3)
    const double q_g = gyro_noise_ * gyro_noise_ * dt;
    const double q_a_vv = accel_noise_ * accel_noise_ * dt;
    const double q_a_vp = 0.5 * accel_noise_ * accel_noise_ * dt2;
    const double q_a_pp = 0.25 * accel_noise_ * accel_noise_ * dt2 * dt;

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double jrt = Jr[3 * r + 0] * Jr[3 * c + 0] +
                               Jr[3 * r + 1] * Jr[3 * c + 1] +
                               Jr[3 * r + 2] * Jr[3 * c + 2];
            P_next[r * 9 + c] += q_g * jrt;
        }
        P_next[(3 + r) * 9 + (3 + r)] += q_a_vv;
        P_next[(3 + r) * 9 + (6 + r)] += q_a_vp;
        P_next[(6 + r) * 9 + (3 + r)] += q_a_vp;
        P_next[(6 + r) * 9 + (6 + r)] += q_a_pp;
    }

    // Enforce exact symmetry
    for (int r = 0; r < 9; ++r) {
        cov_[r * 9 + r] = P_next[r * 9 + r];
        for (int c = r + 1; c < 9; ++c) {
            const double avg = 0.5 * (P_next[r * 9 + c] + P_next[c * 9 + r]);
            cov_[r * 9 + c] = avg;
            cov_[c * 9 + r] = avg;
        }
    }

    // 2. First-order bias Jacobians update (using current delta_R_ before step update)
    double dR_ahat_dRdbg[9]{};
    mat3_mul(dR_ahat, dR_dbg_.data(), dR_ahat_dRdbg);

    for (int i = 0; i < 9; ++i) {
        dp_dbg_[i] += dv_dbg_[i] * dt - 0.5 * dR_ahat_dRdbg[i] * dt2;
        dp_dba_[i] += dv_dba_[i] * dt - 0.5 * delta_R_[i] * dt2;
        dv_dbg_[i] -= dR_ahat_dRdbg[i] * dt;
        dv_dba_[i] -= delta_R_[i] * dt;
    }

    double next_dR_dbg[9]{};
    mat3_mul_T_left(dR_step, dR_dbg_.data(), next_dR_dbg);
    for (int i = 0; i < 9; ++i) {
        dR_dbg_[i] = next_dR_dbg[i] - Jr[i] * dt;
    }

    // 3. State propagation
    double dR_a[3]{};
    mat3_mul_vec(delta_R_.data(), a, dR_a);
    for (int i = 0; i < 3; ++i) {
        delta_p_[i] += delta_v_[i] * dt + 0.5 * dR_a[i] * dt2;
        delta_v_[i] += dR_a[i] * dt;
    }

    double next_R[9]{};
    mat3_mul(delta_R_.data(), dR_step, next_R);
    double q[4]{};
    slimcv::lie::rot_to_quat(next_R, q);
    slimcv::lie::quat_to_rot(q, delta_R_.data());
    dt_sum_ += dt;
}

void ImuPreintegrator::integrate_batch(
    const double* gyros,
    const double* accels,
    const double* dts,
    std::size_t count) {
    if (count == 0) return;
    if (!gyros || !accels || !dts) {
        throw std::invalid_argument("ImuPreintegrator::integrate_batch: null buffer");
    }
    for (std::size_t i = 0; i < count; ++i) {
        integrate(gyros + 3 * i, accels + 3 * i, dts[i]);
    }
}

ImuState ImuPreintegrator::predict(
    const double R_i[9],
    const double p_i[3],
    const double v_i[3],
    const double* dbg,
    const double* dba) const {
    if (!R_i || !p_i || !v_i) {
        throw std::invalid_argument("ImuPreintegrator::predict: null input pointer");
    }
    double dbg_v[3]{0.0, 0.0, 0.0};
    double dba_v[3]{0.0, 0.0, 0.0};
    if (dbg) std::copy_n(dbg, 3, dbg_v);
    if (dba) std::copy_n(dba, 3, dba_v);

    double phi[3]{}, exp_phi[9]{}, dR_corr[9]{};
    mat3_mul_vec(dR_dbg_.data(), dbg_v, phi);
    slimcv::lie::so3_exp(phi, exp_phi);
    mat3_mul(delta_R_.data(), exp_phi, dR_corr);

    double dv_dbg_corr[3]{}, dv_dba_corr[3]{};
    double dp_dbg_corr[3]{}, dp_dba_corr[3]{};
    mat3_mul_vec(dv_dbg_.data(), dbg_v, dv_dbg_corr);
    mat3_mul_vec(dv_dba_.data(), dba_v, dv_dba_corr);
    mat3_mul_vec(dp_dbg_.data(), dbg_v, dp_dbg_corr);
    mat3_mul_vec(dp_dba_.data(), dba_v, dp_dba_corr);

    double dv_corr[3]{}, dp_corr[3]{};
    for (int k = 0; k < 3; ++k) {
        dv_corr[k] = delta_v_[k] + dv_dbg_corr[k] + dv_dba_corr[k];
        dp_corr[k] = delta_p_[k] + dp_dbg_corr[k] + dp_dba_corr[k];
    }

    ImuState out;
    mat3_mul(R_i, dR_corr, out.R.data());

    double Ri_dv[3]{}, Ri_dp[3]{};
    mat3_mul_vec(R_i, dv_corr, Ri_dv);
    mat3_mul_vec(R_i, dp_corr, Ri_dp);

    const double dt = dt_sum_;
    const double half_dt2 = 0.5 * dt * dt;
    for (int k = 0; k < 3; ++k) {
        out.v[k] = v_i[k] + g_[k] * dt + Ri_dv[k];
        out.p[k] = p_i[k] + v_i[k] * dt + half_dt2 * g_[k] + Ri_dp[k];
    }
    return out;
}

std::array<double, 9> ImuPreintegrator::residual(
    const double R_i[9],
    const double p_i[3],
    const double v_i[3],
    const double R_j[9],
    const double p_j[3],
    const double v_j[3],
    const double* dbg,
    const double* dba) const {
    if (!R_i || !p_i || !v_i || !R_j || !p_j || !v_j) {
        throw std::invalid_argument("ImuPreintegrator::residual: null input pointer");
    }
    double dbg_v[3]{0.0, 0.0, 0.0};
    double dba_v[3]{0.0, 0.0, 0.0};
    if (dbg) std::copy_n(dbg, 3, dbg_v);
    if (dba) std::copy_n(dba, 3, dba_v);

    double phi[3]{}, exp_phi[9]{}, dR_corr[9]{};
    mat3_mul_vec(dR_dbg_.data(), dbg_v, phi);
    slimcv::lie::so3_exp(phi, exp_phi);
    mat3_mul(delta_R_.data(), exp_phi, dR_corr);

    double dv_dbg_corr[3]{}, dv_dba_corr[3]{};
    double dp_dbg_corr[3]{}, dp_dba_corr[3]{};
    mat3_mul_vec(dv_dbg_.data(), dbg_v, dv_dbg_corr);
    mat3_mul_vec(dv_dba_.data(), dba_v, dv_dba_corr);
    mat3_mul_vec(dp_dbg_.data(), dbg_v, dp_dbg_corr);
    mat3_mul_vec(dp_dba_.data(), dba_v, dp_dba_corr);

    double dv_corr[3]{}, dp_corr[3]{};
    for (int k = 0; k < 3; ++k) {
        dv_corr[k] = delta_v_[k] + dv_dbg_corr[k] + dv_dba_corr[k];
        dp_corr[k] = delta_p_[k] + dp_dbg_corr[k] + dp_dba_corr[k];
    }

    // r_R = log(dR_corr^T * R_i^T * R_j)
    double RiT_Rj[9]{}, err_R[9]{};
    mat3_mul_T_left(R_i, R_j, RiT_Rj);
    mat3_mul_T_left(dR_corr, RiT_Rj, err_R);
    double r_R[3]{};
    slimcv::lie::so3_log(err_R, r_R);

    const double dt = dt_sum_;
    const double half_dt2 = 0.5 * dt * dt;
    double dv_world[3]{}, dp_world[3]{};
    for (int k = 0; k < 3; ++k) {
        dv_world[k] = v_j[k] - v_i[k] - g_[k] * dt;
        dp_world[k] = p_j[k] - p_i[k] - v_i[k] * dt - half_dt2 * g_[k];
    }
    double r_v[3]{}, r_p[3]{};
    mat3_T_mul_vec(R_i, dv_world, r_v);
    mat3_T_mul_vec(R_i, dp_world, r_p);

    std::array<double, 9> res{};
    for (int k = 0; k < 3; ++k) {
        res[k] = r_R[k];
        res[3 + k] = r_v[k] - dv_corr[k];
        res[6 + k] = r_p[k] - dp_corr[k];
    }
    return res;
}

ImuJacobians ImuPreintegrator::jacobians() const noexcept {
    ImuJacobians j;
    j.dR_dbg = dR_dbg_;
    j.dv_dba = dv_dba_;
    j.dv_dbg = dv_dbg_;
    j.dp_dba = dp_dba_;
    j.dp_dbg = dp_dbg_;
    return j;
}

// ---------------------------------------------------------------------------
// Direct Coarse-to-Fine SE(3) RGB-D Alignment
// ---------------------------------------------------------------------------

DirectAlignResult direct_align_se3(
    const double* gray0,
    const double* depth0,
    const double* gray1,
    const double* depth1,
    std::size_t height,
    std::size_t width,
    const double K[9],
    const double* init_T,
    std::size_t max_iters,
    double min_depth,
    double max_depth) {
    if (!gray0 || !depth0 || !gray1 || !depth1 || !K) {
        throw std::invalid_argument("direct_align_se3: null input buffer");
    }
    if (height < 4 || width < 4) {
        throw std::invalid_argument("direct_align_se3: image dimensions must be at least 4x4");
    }
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(K[i])) {
            throw std::invalid_argument("direct_align_se3: K contains non-finite values");
        }
    }
    if (!(K[0] > 0.0) || !(K[4] > 0.0)) {
        throw std::invalid_argument("direct_align_se3: K focal lengths must be positive");
    }
    if (!std::isfinite(min_depth) || !std::isfinite(max_depth) ||
        min_depth <= 0.0 || max_depth <= min_depth) {
        throw std::invalid_argument("direct_align_se3: invalid depth bounds");
    }

    double T_cur[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    if (init_T != nullptr) {
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(init_T[i])) {
                throw std::invalid_argument("direct_align_se3: init_T contains non-finite values");
            }
            T_cur[i] = init_T[i];
        }
    }

    // Build up to 3-level pyramid (level 0 = full resolution)
    std::vector<PyramidLevel> pyr;
    pyr.reserve(3);
    {
        PyramidLevel lvl0;
        lvl0.h = height;
        lvl0.w = width;
        std::copy_n(K, 9, lvl0.K.data());
        lvl0.gray0.assign(gray0, gray0 + height * width);
        lvl0.depth0.assign(depth0, depth0 + height * width);
        lvl0.gray1.assign(gray1, gray1 + height * width);
        lvl0.depth1.assign(depth1, depth1 + height * width);
        pyr.push_back(std::move(lvl0));
    }

    for (int l = 1; l < 3; ++l) {
        const auto& prev = pyr.back();
        const std::size_t nh = prev.h / 2;
        const std::size_t nw = prev.w / 2;
        if (nh < 16 || nw < 16) break;

        PyramidLevel nxt;
        nxt.h = nh;
        nxt.w = nw;
        nxt.K = {
            0.5 * prev.K[0], 0.0, 0.5 * (prev.K[2] + 0.5) - 0.5,
            0.0, 0.5 * prev.K[4], 0.5 * (prev.K[5] + 0.5) - 0.5,
            0.0, 0.0, 1.0
        };
        nxt.gray0.resize(nh * nw);
        nxt.depth0.resize(nh * nw);
        nxt.gray1.resize(nh * nw);
        nxt.depth1.resize(nh * nw);

        auto downsample_depth_block = [&](const double* d_src, std::size_t r, std::size_t c) -> double {
            const double vals[4] = {
                d_src[(2 * r + 0) * prev.w + (2 * c + 0)],
                d_src[(2 * r + 0) * prev.w + (2 * c + 1)],
                d_src[(2 * r + 1) * prev.w + (2 * c + 0)],
                d_src[(2 * r + 1) * prev.w + (2 * c + 1)]
            };
            double min_v = std::numeric_limits<double>::infinity();
            int valid_cnt = 0;
            for (double v : vals) {
                if (is_valid_depth(v, min_depth, max_depth)) {
                    min_v = std::min(min_v, v);
                    ++valid_cnt;
                }
            }
            if (valid_cnt == 0) return 0.0;
            double sum = 0.0;
            int kept = 0;
            const double tol = 0.1 * min_v + 0.02;
            for (double v : vals) {
                if (is_valid_depth(v, min_depth, max_depth) && (v - min_v) <= tol) {
                    sum += v;
                    ++kept;
                }
            }
            return (kept > 0) ? (sum / static_cast<double>(kept)) : 0.0;
        };

        for (std::size_t r = 0; r < nh; ++r) {
            for (std::size_t c = 0; c < nw; ++c) {
                const std::size_t i00 = (2 * r + 0) * prev.w + (2 * c + 0);
                const std::size_t i01 = i00 + 1;
                const std::size_t i10 = (2 * r + 1) * prev.w + (2 * c + 0);
                const std::size_t i11 = i10 + 1;
                nxt.gray0[r * nw + c] = 0.25 * (prev.gray0[i00] + prev.gray0[i01] +
                                                prev.gray0[i10] + prev.gray0[i11]);
                nxt.gray1[r * nw + c] = 0.25 * (prev.gray1[i00] + prev.gray1[i01] +
                                                prev.gray1[i10] + prev.gray1[i11]);
                nxt.depth0[r * nw + c] = downsample_depth_block(prev.depth0.data(), r, c);
                nxt.depth1[r * nw + c] = downsample_depth_block(prev.depth1.data(), r, c);
            }
        }
        pyr.push_back(std::move(nxt));
    }

    struct SourceSample {
        double p0[3];
        double i0;
    };

    constexpr double kSigmaI = 0.03;
    constexpr double kHuberI = 0.08;
    constexpr double kSigmaZ = 0.025;
    constexpr double kHuberZ = 0.08;
    constexpr double kInvVarI = 1.0 / (kSigmaI * kSigmaI);
    constexpr double kInvVarZ = 1.0 / (kSigmaZ * kSigmaZ);

    std::vector<double> gx1, gy1, gxd1, gyd1;
    std::vector<SourceSample> samples;

    for (std::size_t lvl_idx = pyr.size(); lvl_idx-- > 0;) {
        const auto& lvl = pyr[lvl_idx];
        const double fx = lvl.K[0], fy = lvl.K[4], cx = lvl.K[2], cy = lvl.K[5];
        const double inv_fx = 1.0 / fx;
        const double inv_fy = 1.0 / fy;

        compute_image_gradients(lvl.gray1.data(), lvl.h, lvl.w, gx1, gy1);
        compute_depth_gradients(lvl.depth1.data(), lvl.h, lvl.w, min_depth, max_depth, gxd1, gyd1);

        samples.clear();
        samples.reserve(lvl.h * lvl.w);
        for (std::size_t y = 1; y + 1 < lvl.h; ++y) {
            for (std::size_t x = 1; x + 1 < lvl.w; ++x) {
                const double d0 = lvl.depth0[y * lvl.w + x];
                const double i0 = lvl.gray0[y * lvl.w + x];
                if (!is_valid_depth(d0, min_depth, max_depth) || !std::isfinite(i0)) continue;
                SourceSample s;
                s.p0[0] = d0 * (static_cast<double>(x) - cx) * inv_fx;
                s.p0[1] = d0 * (static_cast<double>(y) - cy) * inv_fy;
                s.p0[2] = d0;
                s.i0 = i0;
                samples.push_back(s);
            }
        }
        if (samples.size() < 6) continue;

        const double max_u = static_cast<double>(lvl.w) - 2.0;
        const double max_v = static_cast<double>(lvl.h) - 2.0;

        auto eval_cost_and_system = [&](const double T[16], bool build_system,
                                        double H_out[36], double b_out[6],
                                        double& total_cost, std::size_t& valid_cnt) {
            if (build_system) {
                std::fill_n(H_out, 36, 0.0);
                std::fill_n(b_out, 6, 0.0);
            }
            total_cost = 0.0;
            valid_cnt = 0;

            const double R[9] = {
                T[0], T[1], T[2],
                T[4], T[5], T[6],
                T[8], T[9], T[10]
            };
            const double t[3] = {T[3], T[7], T[11]};

            const int threads = slimcv::get_num_threads();
            const int n_thr = (samples.size() >= 4096) ? std::max(1, threads) : 1;
            std::vector<double> thr_H(static_cast<std::size_t>(n_thr) * 36, 0.0);
            std::vector<double> thr_b(static_cast<std::size_t>(n_thr) * 6, 0.0);
            std::vector<double> thr_cost(static_cast<std::size_t>(n_thr), 0.0);
            std::vector<std::size_t> thr_cnt(static_cast<std::size_t>(n_thr), 0);

            slimcv::detail::partition(samples.size(), n_thr,
                [&](std::size_t begin, std::size_t end, std::size_t tid) {
                    double* lH = thr_H.data() + tid * 36;
                    double* lb = thr_b.data() + tid * 6;
                    double lcost = 0.0;
                    std::size_t lcnt = 0;

                    for (std::size_t idx = begin; idx < end; ++idx) {
                        const auto& s = samples[idx];
                        const double X = R[0] * s.p0[0] + R[1] * s.p0[1] + R[2] * s.p0[2] + t[0];
                        const double Y = R[3] * s.p0[0] + R[4] * s.p0[1] + R[5] * s.p0[2] + t[1];
                        const double Z = R[6] * s.p0[0] + R[7] * s.p0[1] + R[8] * s.p0[2] + t[2];
                        if (!(Z >= min_depth)) continue;

                        const double inv_Z = 1.0 / Z;
                        const double inv_Z2 = inv_Z * inv_Z;
                        const double u1 = fx * X * inv_Z + cx;
                        const double v1 = fy * Y * inv_Z + cy;
                        if (!(u1 >= 1.0 && u1 < max_u && v1 >= 1.0 && v1 < max_v)) continue;

                        const double i1 = sample_bilinear(lvl.gray1.data(), lvl.w, u1, v1);
                        if (!std::isfinite(i1)) continue;
                        const double r_I = i1 - s.i0;
                        const double r_I2 = r_I * r_I;

                        double d1 = 0.0;
                        const bool has_d1 = sample_depth_bilinear(
                            lvl.depth1.data(), lvl.w, u1, v1, min_depth, max_depth, d1);

                        const double rho_I = slimcv::optimize::robust_rho(
                            r_I2, slimcv::optimize::RobustLoss::huber, kHuberI);
                        lcost += 0.5 * kHuberI * kHuberI * kInvVarI * rho_I;
                        ++lcnt;

                        double r_Z = 0.0;
                        double w_Z = 0.0;
                        if (has_d1) {
                            r_Z = d1 - Z;
                            const double r_Z2 = r_Z * r_Z;
                            const double rho_Z = slimcv::optimize::robust_rho(
                                r_Z2, slimcv::optimize::RobustLoss::huber, kHuberZ);
                            lcost += 0.5 * kHuberZ * kHuberZ * kInvVarZ * rho_Z;
                            w_Z = kInvVarZ * slimcv::optimize::robust_weight(
                                r_Z2, slimcv::optimize::RobustLoss::huber, kHuberZ);
                        }

                        if (!build_system) continue;

                        const double w_I = kInvVarI * slimcv::optimize::robust_weight(
                            r_I2, slimcv::optimize::RobustLoss::huber, kHuberI);

                        const double ix = sample_bilinear(gx1.data(), lvl.w, u1, v1);
                        const double iy = sample_bilinear(gy1.data(), lvl.w, u1, v1);

                        // J_proj (2 x 6) for xi = [rho(3), omega(3)], p1' = exp(xi) * p1
                        const double ju[6] = {
                            fx * inv_Z,
                            0.0,
                            -fx * X * inv_Z2,
                            -fx * X * Y * inv_Z2,
                            fx * (1.0 + X * X * inv_Z2),
                            -fx * Y * inv_Z
                        };
                        const double jv[6] = {
                            0.0,
                            fy * inv_Z,
                            -fy * Y * inv_Z2,
                            -fy * (1.0 + Y * Y * inv_Z2),
                            fy * X * Y * inv_Z2,
                            fy * X * inv_Z
                        };

                        double JI[6]{};
                        for (int c = 0; c < 6; ++c) {
                            JI[c] = ix * ju[c] + iy * jv[c];
                        }
                        for (int r = 0; r < 6; ++r) {
                            const double wr = w_I * JI[r];
                            lb[r] -= wr * r_I;
                            for (int c = r; c < 6; ++c) {
                                lH[r * 6 + c] += wr * JI[c];
                            }
                        }

                        if (has_d1 && w_Z > 0.0) {
                            const double dx = sample_bilinear(gxd1.data(), lvl.w, u1, v1);
                            const double dy = sample_bilinear(gyd1.data(), lvl.w, u1, v1);
                            // dZ / dxi = [0, 0, 1, Y, -X, 0]
                            const double dZ_dxi[6] = {0.0, 0.0, 1.0, Y, -X, 0.0};
                            double JZ[6]{};
                            for (int c = 0; c < 6; ++c) {
                                JZ[c] = dx * ju[c] + dy * jv[c] - dZ_dxi[c];
                            }
                            for (int r = 0; r < 6; ++r) {
                                const double wr = w_Z * JZ[r];
                                lb[r] -= wr * r_Z;
                                for (int c = r; c < 6; ++c) {
                                    lH[r * 6 + c] += wr * JZ[c];
                                }
                            }
                        }
                    }

                    thr_cost[tid] = lcost;
                    thr_cnt[tid] = lcnt;
                });

            for (int tid = 0; tid < n_thr; ++tid) {
                total_cost += thr_cost[static_cast<std::size_t>(tid)];
                valid_cnt += thr_cnt[static_cast<std::size_t>(tid)];
                if (build_system) {
                    const double* lH = thr_H.data() + static_cast<std::size_t>(tid) * 36;
                    const double* lb = thr_b.data() + static_cast<std::size_t>(tid) * 6;
                    for (int i = 0; i < 6; ++i) b_out[i] += lb[i];
                    for (int r = 0; r < 6; ++r) {
                        for (int c = r; c < 6; ++c) {
                            H_out[r * 6 + c] += lH[r * 6 + c];
                        }
                    }
                }
            }
            if (build_system) {
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < r; ++c) {
                        H_out[r * 6 + c] = H_out[c * 6 + r];
                    }
                }
            }
        };

        double lambda = 1e-4;
        double H[36]{}, b[6]{};
        double cur_cost = 0.0;
        std::size_t cur_cnt = 0;
        eval_cost_and_system(T_cur, true, H, b, cur_cost, cur_cnt);
        if (cur_cnt < 6) continue;

        for (std::size_t it = 0; it < max_iters; ++it) {
            bool step_accepted = false;
            for (int lm_try = 0; lm_try < 6; ++lm_try) {
                double H_damp[36]{};
                std::copy_n(H, 36, H_damp);
                for (int i = 0; i < 6; ++i) {
                    H_damp[i * 6 + i] += lambda * std::max(H[i * 6 + i], 1.0);
                }

                double dxi[6]{};
                if (!slimcv::linalg::solve(H_damp, 6, b, 1, dxi)) {
                    lambda *= 10.0;
                    continue;
                }

                double dxi_norm = 0.0;
                for (int i = 0; i < 6; ++i) dxi_norm += dxi[i] * dxi[i];
                dxi_norm = std::sqrt(dxi_norm);
                if (dxi_norm < 1e-8) {
                    step_accepted = true;
                    break;
                }

                double dT[16]{}, T_cand[16]{};
                slimcv::lie::se3_exp(dxi, dT);
                mat4_mul(dT, T_cur, T_cand);

                double cand_cost = 0.0;
                std::size_t cand_cnt = 0;
                eval_cost_and_system(T_cand, false, nullptr, nullptr, cand_cost, cand_cnt);

                // Compare normalized mean cost if valid pixel count changed slightly
                const double mean_cur = cur_cost / static_cast<double>(std::max<std::size_t>(cur_cnt, 1));
                const double mean_cand = cand_cost / static_cast<double>(std::max<std::size_t>(cand_cnt, 1));
                if (cand_cnt >= 6 && (cand_cost <= cur_cost || mean_cand <= mean_cur)) {
                    std::copy_n(T_cand, 16, T_cur);
                    lambda = std::max(1e-7, lambda * 0.3);
                    eval_cost_and_system(T_cur, true, H, b, cur_cost, cur_cnt);
                    step_accepted = true;
                    if (dxi_norm < 1e-6) {
                        it = max_iters; // break outer loop
                    }
                    break;
                }
                lambda *= 5.0;
            }
            if (!step_accepted) break;
        }
    }

    // Re-orthogonalize final rotation matrix via quaternion roundtrip
    {
        const double R_raw[9] = {
            T_cur[0], T_cur[1], T_cur[2],
            T_cur[4], T_cur[5], T_cur[6],
            T_cur[8], T_cur[9], T_cur[10]
        };
        double q[4]{}, R_orth[9]{};
        slimcv::lie::rot_to_quat(R_raw, q);
        slimcv::lie::quat_to_rot(q, R_orth);
        T_cur[0] = R_orth[0]; T_cur[1] = R_orth[1]; T_cur[2]  = R_orth[2];
        T_cur[4] = R_orth[3]; T_cur[5] = R_orth[4]; T_cur[6]  = R_orth[5];
        T_cur[8] = R_orth[6]; T_cur[9] = R_orth[7]; T_cur[10] = R_orth[8];
        T_cur[12] = 0.0; T_cur[13] = 0.0; T_cur[14] = 0.0; T_cur[15] = 1.0;
    }

    // Compute final photometric RMSE and valid_pixels at level 0
    const auto& lvl0 = pyr[0];
    const double fx = lvl0.K[0], fy = lvl0.K[4], cx = lvl0.K[2], cy = lvl0.K[5];
    const double inv_fx = 1.0 / fx, inv_fy = 1.0 / fy;
    const double max_u = static_cast<double>(lvl0.w) - 2.0;
    const double max_v = static_cast<double>(lvl0.h) - 2.0;
    double sq_sum = 0.0;
    std::int64_t valid_cnt = 0;

    for (std::size_t y = 1; y + 1 < lvl0.h; ++y) {
        for (std::size_t x = 1; x + 1 < lvl0.w; ++x) {
            const double d0 = lvl0.depth0[y * lvl0.w + x];
            const double i0 = lvl0.gray0[y * lvl0.w + x];
            if (!is_valid_depth(d0, min_depth, max_depth) || !std::isfinite(i0)) continue;

            const double p0x = d0 * (static_cast<double>(x) - cx) * inv_fx;
            const double p0y = d0 * (static_cast<double>(y) - cy) * inv_fy;
            const double p0z = d0;

            const double X = T_cur[0] * p0x + T_cur[1] * p0y + T_cur[2]  * p0z + T_cur[3];
            const double Y = T_cur[4] * p0x + T_cur[5] * p0y + T_cur[6]  * p0z + T_cur[7];
            const double Z = T_cur[8] * p0x + T_cur[9] * p0y + T_cur[10] * p0z + T_cur[11];
            if (!(Z >= min_depth)) continue;

            const double u1 = fx * (X / Z) + cx;
            const double v1 = fy * (Y / Z) + cy;
            if (!(u1 >= 1.0 && u1 < max_u && v1 >= 1.0 && v1 < max_v)) continue;

            const double i1 = sample_bilinear(lvl0.gray1.data(), lvl0.w, u1, v1);
            if (!std::isfinite(i1)) continue;
            const double diff = i1 - i0;
            sq_sum += diff * diff;
            ++valid_cnt;
        }
    }

    DirectAlignResult res;
    std::copy_n(T_cur, 16, res.T_01.data());
    res.valid_pixels = valid_cnt;
    res.rmse = (valid_cnt > 0) ? std::sqrt(sq_sum / static_cast<double>(valid_cnt)) : 0.0;
    return res;
}

}  // namespace slimcv::calib3d
