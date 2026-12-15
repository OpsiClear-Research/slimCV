#include "slimcv/vision3d.hpp"

#include "execution.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/spatial_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::vision3d {

RobustLossKind parse_robust_loss(const std::string& name) {
    if (name == "linear" || name == "l2") return RobustLossKind::linear;
    if (name == "huber") return RobustLossKind::huber;
    if (name == "tukey" || name == "biweight") return RobustLossKind::tukey;
    if (name == "cauchy") return RobustLossKind::cauchy;
    if (name == "soft_l1") return RobustLossKind::soft_l1;
    throw std::invalid_argument("Unsupported robust_loss: " + name);
}

namespace {

inline bool is_finite_vec3(const double* v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline double irls_weight(double abs_r, RobustLossKind kind, double scale) noexcept {
    switch (kind) {
        case RobustLossKind::linear:
            return 1.0;
        case RobustLossKind::huber:
            return (abs_r <= scale) ? 1.0 : (scale / abs_r);
        case RobustLossKind::tukey: {
            if (abs_r >= scale) return 0.0;
            const double u = abs_r / scale;
            const double t = 1.0 - u * u;
            return t * t;
        }
        case RobustLossKind::cauchy: {
            const double u = abs_r / scale;
            return 1.0 / (1.0 + u * u);
        }
        case RobustLossKind::soft_l1: {
            const double u = abs_r / scale;
            return 1.0 / std::sqrt(1.0 + u * u);
        }
    }
    return 1.0;
}

inline void set_identity4(double* T) noexcept {
    for (int i = 0; i < 16; ++i) T[i] = 0.0;
    T[0] = T[5] = T[10] = T[15] = 1.0;
}

inline void init_transform_matrix(const double* init_transform, double* T) {
    if (!init_transform) {
        set_identity4(T);
        return;
    }
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(init_transform[i])) {
            throw std::invalid_argument("init_transform contains non-finite values");
        }
        T[i] = init_transform[i];
    }
}

inline double det3(const double* M) noexcept {
    return M[0] * (M[4] * M[8] - M[5] * M[7]) -
           M[1] * (M[3] * M[8] - M[5] * M[6]) +
           M[2] * (M[3] * M[7] - M[4] * M[6]);
}

inline void mul3(const double* A, const double* B, double* C) noexcept {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] =
                A[i * 3 + 0] * B[0 * 3 + j] +
                A[i * 3 + 1] * B[1 * 3 + j] +
                A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

void evaluate_correspondences(
    const slimcv::spatial::KDTree& target_tree,
    const double* transformed_source,
    std::size_t n_source,
    double max_correspondence_distance,
    double& out_fitness,
    double& out_inlier_rmse) {
    out_fitness = 0.0;
    out_inlier_rmse = 0.0;
    if (n_source == 0 || target_tree.size() == 0) return;

    const auto knn = target_tree.query_knn(transformed_source, n_source, 1);
    std::size_t inlier_cnt = 0;
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < n_source; ++i) {
        const double* p = transformed_source + i * 3;
        if (!is_finite_vec3(p)) continue;
        const std::int64_t idx = knn.indices[i];
        const double d = knn.distances[i];
        if (idx >= 0 && std::isfinite(d) && d <= max_correspondence_distance) {
            ++inlier_cnt;
            sq_sum += d * d;
        }
    }
    if (inlier_cnt > 0) {
        out_fitness = static_cast<double>(inlier_cnt) / static_cast<double>(n_source);
        out_inlier_rmse = std::sqrt(sq_sum / static_cast<double>(inlier_cnt));
    }
}

bool solve_6x6_spd(const double* A, const double* b, double* xi) {
    double L[36];
    if (slimcv::linalg::cholesky(A, 6, L, false) &&
        slimcv::linalg::cholesky_solve(L, 6, b, 1, xi)) {
        return true;
    }

    double max_diag = 1.0;
    for (int i = 0; i < 6; ++i) {
        max_diag = std::max(max_diag, std::abs(A[i * 6 + i]));
    }
    const double scales[3] = {1e-9, 1e-6, 1e-3};
    double A_reg[36];
    for (double s : scales) {
        std::memcpy(A_reg, A, sizeof(A_reg));
        const double lambda = s * max_diag;
        for (int i = 0; i < 6; ++i) {
            A_reg[i * 6 + i] += lambda;
        }
        if (slimcv::linalg::cholesky(A_reg, 6, L, false) &&
            slimcv::linalg::cholesky_solve(L, 6, b, 1, xi)) {
            return true;
        }
    }
    return slimcv::linalg::solve(A_reg, 6, b, 1, xi);
}

void validate_icp_params(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    double max_correspondence_distance,
    double tolerance,
    double robust_scale) {
    if (n_source > 0 && source == nullptr) {
        throw std::invalid_argument("source pointer must not be null when n_source > 0");
    }
    if (n_target > 0 && target == nullptr) {
        throw std::invalid_argument("target pointer must not be null when n_target > 0");
    }
    if (!(max_correspondence_distance > 0.0) || !std::isfinite(max_correspondence_distance)) {
        throw std::invalid_argument("max_correspondence_distance must be positive and finite");
    }
    if (tolerance < 0.0 || !std::isfinite(tolerance)) {
        throw std::invalid_argument("tolerance must be finite and >= 0");
    }
    if (!(robust_scale > 0.0) || !std::isfinite(robust_scale)) {
        throw std::invalid_argument("robust_scale must be positive and finite");
    }
}

}  // namespace

IcpResult icp_point_to_point(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* init_transform,
    double max_correspondence_distance,
    std::size_t max_iters,
    double tolerance,
    RobustLossKind robust_loss,
    double robust_scale) {
    validate_icp_params(
        source, n_source, target, n_target,
        max_correspondence_distance, tolerance, robust_scale);

    IcpResult result;
    init_transform_matrix(init_transform, result.transformation);
    if (n_source == 0 || n_target == 0) {
        return result;
    }

    std::vector<double> valid_tgt;
    valid_tgt.reserve(n_target * 3);
    bool all_tgt_finite = true;
    for (std::size_t i = 0; i < n_target; ++i) {
        if (!is_finite_vec3(target + i * 3)) {
            all_tgt_finite = false;
            break;
        }
    }
    const double* tgt_ptr = target;
    std::size_t n_tgt = n_target;
    if (!all_tgt_finite) {
        for (std::size_t i = 0; i < n_target; ++i) {
            const double* q = target + i * 3;
            if (is_finite_vec3(q)) {
                valid_tgt.push_back(q[0]);
                valid_tgt.push_back(q[1]);
                valid_tgt.push_back(q[2]);
            }
        }
        tgt_ptr = valid_tgt.data();
        n_tgt = valid_tgt.size() / 3;
    }
    if (n_tgt == 0) return result;

    slimcv::spatial::KDTree target_tree(tgt_ptr, n_tgt, 3, slimcv::spatial::DistanceKind::l2);
    std::vector<double> src_t(n_source * 3);
    slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());

    double prev_rmse = std::numeric_limits<double>::infinity();
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        const auto knn = target_tree.query_knn(src_t.data(), n_source, 1);

        double sum_w = 0.0;
        double mu_p[3] = {0.0, 0.0, 0.0};
        double mu_q[3] = {0.0, 0.0, 0.0};
        double sq_sum = 0.0;
        std::size_t inlier_cnt = 0;

        for (std::size_t i = 0; i < n_source; ++i) {
            const double* p = src_t.data() + i * 3;
            if (!is_finite_vec3(p)) continue;
            const std::int64_t idx = knn.indices[i];
            const double d = knn.distances[i];
            if (idx < 0 || !std::isfinite(d) || d > max_correspondence_distance) continue;
            ++inlier_cnt;
            sq_sum += d * d;
            const double w = irls_weight(d, robust_loss, robust_scale);
            if (!(w > 0.0)) continue;
            const double* q = tgt_ptr + static_cast<std::size_t>(idx) * 3;
            sum_w += w;
            mu_p[0] += w * p[0];
            mu_p[1] += w * p[1];
            mu_p[2] += w * p[2];
            mu_q[0] += w * q[0];
            mu_q[1] += w * q[1];
            mu_q[2] += w * q[2];
        }

        if (inlier_cnt < 3 || !(sum_w > 0.0)) {
            break;
        }
        const double curr_rmse = std::sqrt(sq_sum / static_cast<double>(inlier_cnt));
        const double inv_w = 1.0 / sum_w;
        mu_p[0] *= inv_w; mu_p[1] *= inv_w; mu_p[2] *= inv_w;
        mu_q[0] *= inv_w; mu_q[1] *= inv_w; mu_q[2] *= inv_w;

        double H[9] = {0.0};
        for (std::size_t i = 0; i < n_source; ++i) {
            const double* p = src_t.data() + i * 3;
            if (!is_finite_vec3(p)) continue;
            const std::int64_t idx = knn.indices[i];
            const double d = knn.distances[i];
            if (idx < 0 || !std::isfinite(d) || d > max_correspondence_distance) continue;
            const double w = irls_weight(d, robust_loss, robust_scale);
            if (!(w > 0.0)) continue;
            const double* q = tgt_ptr + static_cast<std::size_t>(idx) * 3;
            const double px = p[0] - mu_p[0];
            const double py = p[1] - mu_p[1];
            const double pz = p[2] - mu_p[2];
            const double qx = q[0] - mu_q[0];
            const double qy = q[1] - mu_q[1];
            const double qz = q[2] - mu_q[2];
            H[0] += w * qx * px; H[1] += w * qx * py; H[2] += w * qx * pz;
            H[3] += w * qy * px; H[4] += w * qy * py; H[5] += w * qy * pz;
            H[6] += w * qz * px; H[7] += w * qz * py; H[8] += w * qz * pz;
        }

        double U[9], S[3], Vt[9];
        if (!slimcv::linalg::svd(H, 3, 3, U, S, Vt, true)) {
            break;
        }

        double UVt[9];
        mul3(U, Vt, UVt);
        const double sign = (det3(UVt) < 0.0) ? -1.0 : 1.0;
        double U_corr[9] = {
            U[0], U[1], U[2] * sign,
            U[3], U[4], U[5] * sign,
            U[6], U[7], U[8] * sign
        };
        double R_delta[9];
        mul3(U_corr, Vt, R_delta);

        const double t_delta[3] = {
            mu_q[0] - (R_delta[0] * mu_p[0] + R_delta[1] * mu_p[1] + R_delta[2] * mu_p[2]),
            mu_q[1] - (R_delta[3] * mu_p[0] + R_delta[4] * mu_p[1] + R_delta[5] * mu_p[2]),
            mu_q[2] - (R_delta[6] * mu_p[0] + R_delta[7] * mu_p[1] + R_delta[8] * mu_p[2]),
        };

        const double T_delta[16] = {
            R_delta[0], R_delta[1], R_delta[2], t_delta[0],
            R_delta[3], R_delta[4], R_delta[5], t_delta[1],
            R_delta[6], R_delta[7], R_delta[8], t_delta[2],
            0.0,        0.0,        0.0,        1.0
        };

        double xi_delta[6] = {0.0};
        slimcv::lie::se3_log(T_delta, xi_delta);
        double step_sq = 0.0;
        for (double v : xi_delta) step_sq += v * v;
        const double step_norm = std::sqrt(step_sq);

        double T_next[16];
        slimcv::lie::se3_compose(T_delta, result.transformation, T_next);
        std::memcpy(result.transformation, T_next, sizeof(T_next));
        slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());

        result.iterations = iter + 1;
        const bool rmse_settled = (iter == 0)
            ? (step_norm <= tolerance)
            : (std::abs(prev_rmse - curr_rmse) <= tolerance);
        if (step_norm <= tolerance && rmse_settled) {
            result.converged = true;
            break;
        }
        prev_rmse = curr_rmse;
    }

    evaluate_correspondences(
        target_tree, src_t.data(), n_source,
        max_correspondence_distance, result.fitness, result.inlier_rmse);
    return result;
}

IcpResult icp_point_to_plane(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* target_normals,
    const double* init_transform,
    double max_correspondence_distance,
    std::size_t max_iters,
    double tolerance,
    RobustLossKind robust_loss,
    double robust_scale) {
    validate_icp_params(
        source, n_source, target, n_target,
        max_correspondence_distance, tolerance, robust_scale);
    if (n_target > 0 && target_normals == nullptr) {
        throw std::invalid_argument("target_normals pointer must not be null when n_target > 0");
    }

    IcpResult result;
    init_transform_matrix(init_transform, result.transformation);
    if (n_source == 0 || n_target == 0) {
        return result;
    }

    std::vector<double> valid_tgt;
    std::vector<double> valid_nrm;
    valid_tgt.reserve(n_target * 3);
    valid_nrm.reserve(n_target * 3);
    for (std::size_t i = 0; i < n_target; ++i) {
        const double* q = target + i * 3;
        const double* nm = target_normals + i * 3;
        if (!is_finite_vec3(q) || !is_finite_vec3(nm)) continue;
        const double len = std::sqrt(nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2]);
        if (!(len > 1e-12)) continue;
        const double inv_len = 1.0 / len;
        valid_tgt.push_back(q[0]);
        valid_tgt.push_back(q[1]);
        valid_tgt.push_back(q[2]);
        valid_nrm.push_back(nm[0] * inv_len);
        valid_nrm.push_back(nm[1] * inv_len);
        valid_nrm.push_back(nm[2] * inv_len);
    }
    const std::size_t n_tgt = valid_tgt.size() / 3;
    if (n_tgt == 0) return result;

    const double* tgt_ptr = valid_tgt.data();
    const double* nrm_ptr = valid_nrm.data();
    slimcv::spatial::KDTree target_tree(tgt_ptr, n_tgt, 3, slimcv::spatial::DistanceKind::l2);

    std::vector<double> src_t(n_source * 3);
    slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());

    double prev_rmse = std::numeric_limits<double>::infinity();
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        const auto knn = target_tree.query_knn(src_t.data(), n_source, 1);

        double A[36] = {0.0};
        double b[6] = {0.0};
        double sum_w = 0.0;
        double sq_sum = 0.0;
        std::size_t inlier_cnt = 0;

        for (std::size_t i = 0; i < n_source; ++i) {
            const double* p = src_t.data() + i * 3;
            if (!is_finite_vec3(p)) continue;
            const std::int64_t idx = knn.indices[i];
            const double d = knn.distances[i];
            if (idx < 0 || !std::isfinite(d) || d > max_correspondence_distance) continue;
            ++inlier_cnt;
            sq_sum += d * d;

            const std::size_t uidx = static_cast<std::size_t>(idx);
            const double* q = tgt_ptr + uidx * 3;
            const double* n = nrm_ptr + uidx * 3;

            const double dx = p[0] - q[0];
            const double dy = p[1] - q[1];
            const double dz = p[2] - q[2];
            const double r = n[0] * dx + n[1] * dy + n[2] * dz;
            const double w = irls_weight(std::abs(r), robust_loss, robust_scale);
            if (!(w > 0.0)) continue;

            sum_w += w;
            const double J[6] = {
                n[0],
                n[1],
                n[2],
                p[1] * n[2] - p[2] * n[1],
                p[2] * n[0] - p[0] * n[2],
                p[0] * n[1] - p[1] * n[0]
            };

            const double wr = w * r;
            for (int r_idx = 0; r_idx < 6; ++r_idx) {
                b[r_idx] -= wr * J[r_idx];
                const double wJr = w * J[r_idx];
                for (int c_idx = r_idx; c_idx < 6; ++c_idx) {
                    A[r_idx * 6 + c_idx] += wJr * J[c_idx];
                }
            }
        }

        if (inlier_cnt < 3 || !(sum_w > 0.0)) {
            break;
        }
        const double curr_rmse = std::sqrt(sq_sum / static_cast<double>(inlier_cnt));
        for (int r_idx = 0; r_idx < 6; ++r_idx) {
            for (int c_idx = 0; c_idx < r_idx; ++c_idx) {
                A[r_idx * 6 + c_idx] = A[c_idx * 6 + r_idx];
            }
        }

        double xi[6] = {0.0};
        if (!solve_6x6_spd(A, b, xi)) {
            break;
        }

        double step_sq = 0.0;
        for (double v : xi) step_sq += v * v;
        const double step_norm = std::sqrt(step_sq);

        double T_delta[16];
        slimcv::lie::se3_exp(xi, T_delta);
        double T_next[16];
        slimcv::lie::se3_compose(T_delta, result.transformation, T_next);
        std::memcpy(result.transformation, T_next, sizeof(T_next));
        slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());

        result.iterations = iter + 1;
        const bool rmse_settled = (iter == 0)
            ? (step_norm <= tolerance)
            : (std::abs(prev_rmse - curr_rmse) <= tolerance);
        if (step_norm <= tolerance && rmse_settled) {
            result.converged = true;
            break;
        }
        prev_rmse = curr_rmse;
    }

    evaluate_correspondences(
        target_tree, src_t.data(), n_source,
        max_correspondence_distance, result.fitness, result.inlier_rmse);
    return result;
}

}  // namespace slimcv::vision3d
