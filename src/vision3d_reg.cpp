#include "slimcv/vision3d_reg.hpp"

#include "execution.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/spatial_index.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::vision3d {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool is_finite_vec3(const double* v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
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

inline void transform_point(const double* T, const double* p, double* out) noexcept {
    out[0] = T[0] * p[0] + T[1] * p[1] + T[2] * p[2] + T[3];
    out[1] = T[4] * p[0] + T[5] * p[1] + T[6] * p[2] + T[7];
    out[2] = T[8] * p[0] + T[9] * p[1] + T[10] * p[2] + T[11];
}

inline double dist3_sq(const double* a, const double* b) noexcept {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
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

void evaluate_correspondences(
    const slimcv::spatial::KDTree& target_tree,
    const double* transformed_source,
    std::size_t n_source,
    double max_correspondence_distance,
    double& out_fitness,
    double& out_inlier_rmse,
    std::size_t& out_count) {
    out_fitness = 0.0;
    out_inlier_rmse = 0.0;
    out_count = 0;
    if (n_source == 0 || target_tree.size() == 0) return;

    const auto knn = target_tree.query_knn(transformed_source, n_source, 1);
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < n_source; ++i) {
        const double* p = transformed_source + i * 3;
        if (!is_finite_vec3(p)) continue;
        const std::int64_t idx = knn.indices[i];
        const double d = knn.distances[i];
        if (idx >= 0 && std::isfinite(d) && d <= max_correspondence_distance) {
            ++out_count;
            sq_sum += d * d;
        }
    }
    if (out_count > 0) {
        out_fitness = static_cast<double>(out_count) / static_cast<double>(n_source);
        out_inlier_rmse = std::sqrt(sq_sum / static_cast<double>(out_count));
    }
}

bool kabsch_rigid_svd(
    const double* src_pts,
    const double* tgt_pts,
    const std::size_t* src_idx,
    const std::size_t* tgt_idx,
    const double* weights,
    std::size_t count,
    double* T_out) {
    if (count < 3) return false;

    double sum_w = 0.0;
    double mu_p[3] = {0.0, 0.0, 0.0};
    double mu_q[3] = {0.0, 0.0, 0.0};

    for (std::size_t k = 0; k < count; ++k) {
        const double w = weights ? weights[k] : 1.0;
        if (!(w > 0.0) || !std::isfinite(w)) continue;
        const double* p = src_pts + (src_idx ? src_idx[k] : k) * 3;
        const double* q = tgt_pts + (tgt_idx ? tgt_idx[k] : k) * 3;
        sum_w += w;
        mu_p[0] += w * p[0];
        mu_p[1] += w * p[1];
        mu_p[2] += w * p[2];
        mu_q[0] += w * q[0];
        mu_q[1] += w * q[1];
        mu_q[2] += w * q[2];
    }
    if (!(sum_w > 0.0)) return false;

    const double inv_w = 1.0 / sum_w;
    mu_p[0] *= inv_w; mu_p[1] *= inv_w; mu_p[2] *= inv_w;
    mu_q[0] *= inv_w; mu_q[1] *= inv_w; mu_q[2] *= inv_w;

    double H[9] = {0.0};
    for (std::size_t k = 0; k < count; ++k) {
        const double w = weights ? weights[k] : 1.0;
        if (!(w > 0.0) || !std::isfinite(w)) continue;
        const double* p = src_pts + (src_idx ? src_idx[k] : k) * 3;
        const double* q = tgt_pts + (tgt_idx ? tgt_idx[k] : k) * 3;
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
        return false;
    }

    double UVt[9];
    mul3(U, Vt, UVt);
    const double sign = (det3(UVt) < 0.0) ? -1.0 : 1.0;
    const double U_corr[9] = {
        U[0], U[1], U[2] * sign,
        U[3], U[4], U[5] * sign,
        U[6], U[7], U[8] * sign
    };
    double R[9];
    mul3(U_corr, Vt, R);

    T_out[0] = R[0]; T_out[1] = R[1]; T_out[2] = R[2];
    T_out[3] = mu_q[0] - (R[0] * mu_p[0] + R[1] * mu_p[1] + R[2] * mu_p[2]);
    T_out[4] = R[3]; T_out[5] = R[4]; T_out[6] = R[5];
    T_out[7] = mu_q[1] - (R[3] * mu_p[0] + R[4] * mu_p[1] + R[5] * mu_p[2]);
    T_out[8] = R[6]; T_out[9] = R[7]; T_out[10] = R[8];
    T_out[11] = mu_q[2] - (R[6] * mu_p[0] + R[7] * mu_p[1] + R[8] * mu_p[2]);
    T_out[12] = 0.0; T_out[13] = 0.0; T_out[14] = 0.0; T_out[15] = 1.0;
    return true;
}

inline bool compute_darboux_pair_features(
    const double* p1, const double* n1,
    const double* p2, const double* n2,
    double& alpha, double& phi, double& theta) noexcept {
    double dx = p2[0] - p1[0];
    double dy = p2[1] - p1[1];
    double dz = p2[2] - p1[2];
    const double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!(norm > 1e-12)) return false;

    const double inv_norm = 1.0 / norm;
    dx *= inv_norm;
    dy *= inv_norm;
    dz *= inv_norm;

    const double dot1 = n1[0] * dx + n1[1] * dy + n1[2] * dz;
    const double dot2 = -(n2[0] * dx + n2[1] * dy + n2[2] * dz);

    const double* u = nullptr;
    const double* nt = nullptr;
    double dir[3];
    if (dot1 >= dot2) {
        u = n1;
        nt = n2;
        dir[0] = dx; dir[1] = dy; dir[2] = dz;
    } else {
        u = n2;
        nt = n1;
        dir[0] = -dx; dir[1] = -dy; dir[2] = -dz;
    }

    // v = normalize(u x dir)
    double vx = u[1] * dir[2] - u[2] * dir[1];
    double vy = u[2] * dir[0] - u[0] * dir[2];
    double vz = u[0] * dir[1] - u[1] * dir[0];
    const double v_norm = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (!(v_norm > 1e-12)) return false;
    const double inv_v = 1.0 / v_norm;
    vx *= inv_v; vy *= inv_v; vz *= inv_v;

    // w = u x v
    const double wx = u[1] * vz - u[2] * vy;
    const double wy = u[2] * vx - u[0] * vz;
    const double wz = u[0] * vy - u[1] * vx;

    alpha = std::clamp(vx * nt[0] + vy * nt[1] + vz * nt[2], -1.0, 1.0);
    phi = std::clamp(u[0] * dir[0] + u[1] * dir[1] + u[2] * dir[2], -1.0, 1.0);
    theta = std::atan2(wx * nt[0] + wy * nt[1] + wz * nt[2],
                       u[0] * nt[0] + u[1] * nt[1] + u[2] * nt[2]);
    return true;
}

struct Correspondence {
    std::size_t src = 0;
    std::size_t tgt = 0;
    double feat_dist = 0.0;
};

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t voxel_hash64(std::int64_t ix, std::int64_t iy, std::int64_t iz) noexcept {
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(ix));
    h = splitmix64(h ^ static_cast<std::uint64_t>(iy));
    h = splitmix64(h ^ static_cast<std::uint64_t>(iz));
    return h;
}

struct NdtVoxel {
    std::int64_t ix = 0;
    std::int64_t iy = 0;
    std::int64_t iz = 0;
    std::uint64_t hash = 0;
    std::size_t count = 0;
    double mean[3] = {0.0, 0.0, 0.0};
    double cov_sum[6] = {0.0};  // xx, xy, xz, yy, yz, zz
    double inv_cov[9] = {0.0};
    bool valid = false;
};

struct VoxelHashEntry {
    std::int64_t ix = 0;
    std::int64_t iy = 0;
    std::int64_t iz = 0;
    std::uint64_t hash = 0;
    std::size_t voxel_idx = std::numeric_limits<std::size_t>::max();
};

inline std::size_t lookup_voxel(
    const std::vector<VoxelHashEntry>& table,
    std::size_t mask,
    std::int64_t ix,
    std::int64_t iy,
    std::int64_t iz) noexcept {
    constexpr std::size_t kEmpty = std::numeric_limits<std::size_t>::max();
    const std::uint64_t h = voxel_hash64(ix, iy, iz);
    std::size_t slot = static_cast<std::size_t>(h) & mask;
    while (true) {
        const VoxelHashEntry& e = table[slot];
        if (e.voxel_idx == kEmpty) return kEmpty;
        if (e.hash == h && e.ix == ix && e.iy == iy && e.iz == iz) return e.voxel_idx;
        slot = (slot + 1) & mask;
    }
}

void evaluate_ndt_objective(
    const double* src_pts,
    std::size_t n_source,
    const double* T,
    double resolution,
    double d1,
    double d2,
    const std::vector<NdtVoxel>& voxels,
    const std::vector<VoxelHashEntry>& table,
    std::size_t mask,
    bool compute_derivs,
    double& out_cost,
    double* out_grad,
    double* out_hess) {
    out_cost = 0.0;
    if (compute_derivs) {
        for (int i = 0; i < 6; ++i) out_grad[i] = 0.0;
        for (int i = 0; i < 36; ++i) out_hess[i] = 0.0;
    }
    if (n_source == 0 || voxels.empty()) return;

    const double inv_res = 1.0 / resolution;
    constexpr std::size_t kEmpty = std::numeric_limits<std::size_t>::max();

    for (std::size_t i = 0; i < n_source; ++i) {
        const double* p = src_pts + i * 3;
        if (!is_finite_vec3(p)) continue;

        double pt[3];
        transform_point(T, p, pt);

        const std::int64_t cx = static_cast<std::int64_t>(std::floor(pt[0] * inv_res));
        const std::int64_t cy = static_cast<std::int64_t>(std::floor(pt[1] * inv_res));
        const std::int64_t cz = static_cast<std::int64_t>(std::floor(pt[2] * inv_res));

        for (std::int64_t dx = -1; dx <= 1; ++dx) {
            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    const std::size_t vid = lookup_voxel(table, mask, cx + dx, cy + dy, cz + dz);
                    if (vid == kEmpty) continue;
                    const NdtVoxel& vox = voxels[vid];
                    if (!vox.valid) continue;

                    const double x[3] = {
                        pt[0] - vox.mean[0],
                        pt[1] - vox.mean[1],
                        pt[2] - vox.mean[2]
                    };
                    const double* B = vox.inv_cov;
                    const double Bx[3] = {
                        B[0] * x[0] + B[1] * x[1] + B[2] * x[2],
                        B[3] * x[0] + B[4] * x[1] + B[5] * x[2],
                        B[6] * x[0] + B[7] * x[1] + B[8] * x[2]
                    };
                    const double quad = x[0] * Bx[0] + x[1] * Bx[1] + x[2] * Bx[2];
                    const double exponent = -0.5 * d2 * quad;
                    if (exponent < -45.0) continue;

                    const double e_val = std::exp(exponent);
                    // Minimize f(x) = d1 * exp(-0.5 * d2 * x^T B x), where d1 < 0.
                    out_cost += d1 * e_val;

                    if (compute_derivs) {
                        const double c = -d1 * d2 * e_val;  // > 0
                        const double gx[3] = {c * Bx[0], c * Bx[1], c * Bx[2]};

                        // J = [I_3, -[pt]_x], so J_col_j for j=0..5:
                        const double J[6][3] = {
                            {1.0,    0.0,    0.0},
                            {0.0,    1.0,    0.0},
                            {0.0,    0.0,    1.0},
                            {0.0,   -pt[2],  pt[1]},
                            {pt[2],  0.0,   -pt[0]},
                            {-pt[1], pt[0],  0.0}
                        };

                        for (int r = 0; r < 6; ++r) {
                            out_grad[r] += J[r][0] * gx[0] + J[r][1] * gx[1] + J[r][2] * gx[2];
                        }

                        // H_x = c * (B - d2 * Bx * Bx^T)
                        double Hx[9];
                        for (int a = 0; a < 3; ++a) {
                            for (int b = 0; b < 3; ++b) {
                                Hx[a * 3 + b] = c * (B[a * 3 + b] - d2 * Bx[a] * Bx[b]);
                            }
                        }

                        double HxJ[6][3];
                        for (int col = 0; col < 6; ++col) {
                            for (int a = 0; a < 3; ++a) {
                                HxJ[col][a] = Hx[a * 3 + 0] * J[col][0] +
                                              Hx[a * 3 + 1] * J[col][1] +
                                              Hx[a * 3 + 2] * J[col][2];
                            }
                        }

                        for (int r = 0; r < 6; ++r) {
                            for (int col = r; col < 6; ++col) {
                                const double val = J[r][0] * HxJ[col][0] +
                                                   J[r][1] * HxJ[col][1] +
                                                   J[r][2] * HxJ[col][2];
                                out_hess[r * 6 + col] += val;
                            }
                        }

                        // Second-order SE(3) point-motion contribution:
                        // g_x . (d^2 pt / dxi_r dxi_c)
                        // For (omega_a, rho_b) and (rho_b, omega_a): 0.5 * gx . (e_a x e_b)
                        out_hess[0 * 6 + 4] += -0.5 * gx[2];
                        out_hess[0 * 6 + 5] +=  0.5 * gx[1];
                        out_hess[1 * 6 + 3] +=  0.5 * gx[2];
                        out_hess[1 * 6 + 5] += -0.5 * gx[0];
                        out_hess[2 * 6 + 3] += -0.5 * gx[1];
                        out_hess[2 * 6 + 4] +=  0.5 * gx[0];

                        // For (omega_a, omega_b): 0.5 * (pt_a * gx_b + pt_b * gx_a) - delta_ab * (gx . pt)
                        const double g_dot_p = gx[0] * pt[0] + gx[1] * pt[1] + gx[2] * pt[2];
                        for (int a = 0; a < 3; ++a) {
                            for (int b = a; b < 3; ++b) {
                                double term = 0.5 * (pt[a] * gx[b] + pt[b] * gx[a]);
                                if (a == b) term -= g_dot_p;
                                out_hess[(3 + a) * 6 + (3 + b)] += term;
                            }
                        }
                    }
                }
            }
        }
    }

    if (compute_derivs) {
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < r; ++c) {
                out_hess[r * 6 + c] = out_hess[c * 6 + r];
            }
        }
    }
}

bool solve_ndt_newton_cholesky(const double* H, const double* g, double* delta) {
    // Symmetrize H and compute eigendecomposition so indefinite directions
    // are strictly regularized to positive curvature (Modified Newton-Cholesky).
    double evals[6] = {0.0};
    double evecs[36] = {0.0};
    if (!slimcv::linalg::eigh(H, 6, evals, evecs, true)) {
        return false;
    }

    const double max_ev = evals[5];
    const double min_floor = std::max(1e-6, 1e-4 * std::max(1.0, max_ev));

    double H_spd[36] = {0.0};
    for (int r = 0; r < 6; ++r) {
        for (int c = r; c < 6; ++c) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) {
                const double ev = std::max(evals[k], min_floor);
                s += evecs[r * 6 + k] * ev * evecs[c * 6 + k];
            }
            H_spd[r * 6 + c] = s;
            H_spd[c * 6 + r] = s;
        }
    }

    double neg_g[6];
    for (int i = 0; i < 6; ++i) neg_g[i] = -g[i];
    return solve_6x6_spd(H_spd, neg_g, delta);
}

}  // namespace

std::vector<double> compute_fpfh(
    const double* points,
    const double* normals,
    std::size_t n_points,
    double radius,
    std::size_t max_nn) {
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument("radius must be positive and finite");
    }
    if (max_nn == 0) {
        throw std::invalid_argument("max_nn must be >= 1");
    }
    if (n_points > 0 && (points == nullptr || normals == nullptr)) {
        throw std::invalid_argument("points and normals must not be null when n_points > 0");
    }

    std::vector<double> fpfh(n_points * 33, 0.0);
    if (n_points == 0) return fpfh;

    // Collect points with finite coordinates and non-zero finite unit normals.
    std::vector<double> valid_pts;
    std::vector<double> valid_nrms;
    std::vector<std::size_t> orig_indices;
    valid_pts.reserve(n_points * 3);
    valid_nrms.reserve(n_points * 3);
    orig_indices.reserve(n_points);

    for (std::size_t i = 0; i < n_points; ++i) {
        const double* p = points + i * 3;
        const double* n = normals + i * 3;
        if (!is_finite_vec3(p) || !is_finite_vec3(n)) continue;
        const double n_len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(n_len > 1e-12)) continue;
        const double inv_n = 1.0 / n_len;
        valid_pts.push_back(p[0]);
        valid_pts.push_back(p[1]);
        valid_pts.push_back(p[2]);
        valid_nrms.push_back(n[0] * inv_n);
        valid_nrms.push_back(n[1] * inv_n);
        valid_nrms.push_back(n[2] * inv_n);
        orig_indices.push_back(i);
    }

    const std::size_t n_valid = orig_indices.size();
    if (n_valid < 2) return fpfh;

    slimcv::spatial::KDTree tree(valid_pts.data(), n_valid, 3, slimcv::spatial::DistanceKind::l2);
    const auto rad_res = tree.query_radius(valid_pts.data(), n_valid, radius);

    // Build capped neighbor lists (sorted up to max_nn nearest excluding self/coincident).
    std::vector<std::vector<std::pair<std::size_t, double>>> nbrs(n_valid);
    std::vector<double> spfh(n_valid * 33, 0.0);

    const int workers1 = detail::active_workers(n_valid * 64);
    detail::partition(n_valid, workers1, [&](std::size_t begin, std::size_t end, std::size_t) {
        std::vector<std::pair<double, std::size_t>> cand;
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t off = rad_res.offsets[i];
            const std::size_t end_off = rad_res.offsets[i + 1];
            cand.clear();
            cand.reserve(end_off - off);
            for (std::size_t k = off; k < end_off; ++k) {
                const std::int64_t j_raw = rad_res.indices[k];
                if (j_raw < 0) continue;
                const std::size_t j = static_cast<std::size_t>(j_raw);
                if (j == i) continue;
                const double d = rad_res.distances[k];
                if (d > 1e-12 && std::isfinite(d)) {
                    cand.emplace_back(d, j);
                }
            }
            if (cand.size() > max_nn) {
                std::partial_sort(
                    cand.begin(),
                    cand.begin() + static_cast<std::ptrdiff_t>(max_nn),
                    cand.end(),
                    [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                    });
                cand.resize(max_nn);
            }

            nbrs[i].reserve(cand.size());
            double* hist = spfh.data() + i * 33;
            const double* pi = valid_pts.data() + i * 3;
            const double* ni = valid_nrms.data() + i * 3;

            for (const auto& item : cand) {
                const double dist = item.first;
                const std::size_t j = item.second;
                nbrs[i].emplace_back(j, dist);

                double alpha = 0.0;
                double phi = 0.0;
                double theta = 0.0;
                if (!compute_darboux_pair_features(
                        pi, ni,
                        valid_pts.data() + j * 3,
                        valid_nrms.data() + j * 3,
                        alpha, phi, theta)) {
                    continue;
                }
                const int b0 = std::clamp(static_cast<int>(std::floor(11.0 * (alpha + 1.0) * 0.5)), 0, 10);
                const int b1 = std::clamp(static_cast<int>(std::floor(11.0 * (phi + 1.0) * 0.5)), 0, 10);
                const int b2 = std::clamp(
                    static_cast<int>(std::floor(11.0 * (theta + kPi) / (2.0 * kPi))), 0, 10);
                hist[b0] += 1.0;
                hist[11 + b1] += 1.0;
                hist[22 + b2] += 1.0;
            }

            // Normalize each 11-bin SPFH sub-histogram to sum to 1.0.
            for (int sub = 0; sub < 3; ++sub) {
                double sum = 0.0;
                for (int b = 0; b < 11; ++b) sum += hist[sub * 11 + b];
                if (sum > 0.0) {
                    const double inv_s = 1.0 / sum;
                    for (int b = 0; b < 11; ++b) hist[sub * 11 + b] *= inv_s;
                }
            }
        }
    });

    // Pass 2: FPFH(i) = SPFH(i) + sum_{j in N(i)} (w_ij / sum w) * SPFH(j),
    // normalized so each 11-bin sub-histogram sums to 1/3 (L1 row sum = 1.0).
    const int workers2 = detail::active_workers(n_valid * 64);
    detail::partition(n_valid, workers2, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            if (nbrs[i].empty()) continue;
            double* out = fpfh.data() + orig_indices[i] * 33;
            const double* sp_i = spfh.data() + i * 33;

            double sum_w = 0.0;
            double acc[33] = {0.0};
            for (const auto& nb_pair : nbrs[i]) {
                const std::size_t j = nb_pair.first;
                const double w = 1.0 / nb_pair.second;
                sum_w += w;
                const double* sp_j = spfh.data() + j * 33;
                for (int b = 0; b < 33; ++b) {
                    acc[b] += w * sp_j[b];
                }
            }

            if (sum_w > 0.0) {
                const double inv_w = 1.0 / sum_w;
                for (int b = 0; b < 33; ++b) {
                    out[b] = sp_i[b] + inv_w * acc[b];
                }
            } else {
                std::memcpy(out, sp_i, 33 * sizeof(double));
            }

            for (int sub = 0; sub < 3; ++sub) {
                double s = 0.0;
                for (int b = 0; b < 11; ++b) s += out[sub * 11 + b];
                if (s > 0.0) {
                    const double scale = 1.0 / (3.0 * s);
                    for (int b = 0; b < 11; ++b) out[sub * 11 + b] *= scale;
                }
            }
        }
    });

    return fpfh;
}

RegistrationResult register_global_ransac(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* source_fpfh,
    const double* target_fpfh,
    std::size_t feature_dim,
    double distance_threshold,
    std::size_t ransac_n,
    std::size_t max_iterations,
    bool mutual_filter,
    std::uint64_t seed) {
    if (n_source > 0 && (source == nullptr || source_fpfh == nullptr)) {
        throw std::invalid_argument("source and source_fpfh must not be null when n_source > 0");
    }
    if (n_target > 0 && (target == nullptr || target_fpfh == nullptr)) {
        throw std::invalid_argument("target and target_fpfh must not be null when n_target > 0");
    }
    if (feature_dim == 0) {
        throw std::invalid_argument("feature_dim must be >= 1");
    }
    if (!(distance_threshold > 0.0) || !std::isfinite(distance_threshold)) {
        throw std::invalid_argument("distance_threshold must be positive and finite");
    }
    if (ransac_n < 3) {
        throw std::invalid_argument("ransac_n must be >= 3");
    }

    RegistrationResult result;
    if (n_source < ransac_n || n_target < ransac_n || max_iterations == 0) {
        return result;
    }

    // Collect valid source/target indices (finite points and finite descriptors).
    auto row_finite = [](const double* ptr, std::size_t len) -> bool {
        for (std::size_t i = 0; i < len; ++i) {
            if (!std::isfinite(ptr[i])) return false;
        }
        return true;
    };

    std::vector<std::size_t> valid_src_idx;
    std::vector<double> valid_src_pts;
    std::vector<double> valid_src_feat;
    valid_src_idx.reserve(n_source);
    valid_src_pts.reserve(n_source * 3);
    valid_src_feat.reserve(n_source * feature_dim);
    for (std::size_t i = 0; i < n_source; ++i) {
        const double* p = source + i * 3;
        const double* f = source_fpfh + i * feature_dim;
        if (is_finite_vec3(p) && row_finite(f, feature_dim)) {
            valid_src_idx.push_back(i);
            valid_src_pts.insert(valid_src_pts.end(), p, p + 3);
            valid_src_feat.insert(valid_src_feat.end(), f, f + feature_dim);
        }
    }

    std::vector<std::size_t> valid_tgt_idx;
    std::vector<double> valid_tgt_pts;
    std::vector<double> valid_tgt_feat;
    valid_tgt_idx.reserve(n_target);
    valid_tgt_pts.reserve(n_target * 3);
    valid_tgt_feat.reserve(n_target * feature_dim);
    for (std::size_t i = 0; i < n_target; ++i) {
        const double* p = target + i * 3;
        const double* f = target_fpfh + i * feature_dim;
        if (is_finite_vec3(p) && row_finite(f, feature_dim)) {
            valid_tgt_idx.push_back(i);
            valid_tgt_pts.insert(valid_tgt_pts.end(), p, p + 3);
            valid_tgt_feat.insert(valid_tgt_feat.end(), f, f + feature_dim);
        }
    }

    const std::size_t ns = valid_src_idx.size();
    const std::size_t nt = valid_tgt_idx.size();
    if (ns < ransac_n || nt < ransac_n) {
        return result;
    }

    // 1. FPFH 1-NN matching (+ optional mutual reciprocity filter).
    slimcv::spatial::KnnMatchResult fwd;
    if (ns * nt <= 16000000ULL) {
        fwd = slimcv::spatial::knn_match_bruteforce(
            valid_src_feat.data(), ns, valid_tgt_feat.data(), nt, feature_dim, 1,
            slimcv::spatial::DistanceKind::l2);
    } else {
        slimcv::spatial::KDTree feat_tgt_tree(
            valid_tgt_feat.data(), nt, feature_dim, slimcv::spatial::DistanceKind::l2);
        fwd = feat_tgt_tree.query_knn(valid_src_feat.data(), ns, 1);
    }

    std::vector<Correspondence> corrs;
    if (mutual_filter) {
        slimcv::spatial::KnnMatchResult bwd;
        if (ns * nt <= 16000000ULL) {
            bwd = slimcv::spatial::knn_match_bruteforce(
                valid_tgt_feat.data(), nt, valid_src_feat.data(), ns, feature_dim, 1,
                slimcv::spatial::DistanceKind::l2);
        } else {
            slimcv::spatial::KDTree feat_src_tree(
                valid_src_feat.data(), ns, feature_dim, slimcv::spatial::DistanceKind::l2);
            bwd = feat_src_tree.query_knn(valid_tgt_feat.data(), nt, 1);
        }
        corrs.reserve(std::min(ns, nt));
        for (std::size_t i = 0; i < ns; ++i) {
            const std::int64_t j = fwd.indices[i];
            if (j < 0) continue;
            const std::size_t uj = static_cast<std::size_t>(j);
            if (bwd.indices[uj] == static_cast<std::int64_t>(i)) {
                corrs.push_back({i, uj, fwd.distances[i]});
            }
        }
    } else {
        corrs.reserve(ns);
        for (std::size_t i = 0; i < ns; ++i) {
            const std::int64_t j = fwd.indices[i];
            if (j >= 0) {
                corrs.push_back({i, static_cast<std::size_t>(j), fwd.distances[i]});
            }
        }
    }

    if (corrs.size() < ransac_n) {
        return result;
    }

    std::sort(corrs.begin(), corrs.end(), [](const Correspondence& a, const Correspondence& b) {
        if (a.feat_dist != b.feat_dist) return a.feat_dist < b.feat_dist;
        return (a.src != b.src) ? (a.src < b.src) : (a.tgt < b.tgt);
    });

    // 2. Pairwise tuple consistency pruning on top correspondences.
    constexpr double kSimRatioPrune = 0.85;
    constexpr double kSimRatioRansac = 0.90;
    const double max_edge_diff = 2.0 * distance_threshold;

    std::vector<Correspondence> pool = corrs;
    if (corrs.size() > ransac_n) {
        const std::size_t m = std::min<std::size_t>(corrs.size(), 1024);
        std::vector<std::size_t> compat(m, 0);
        for (std::size_t a = 0; a < m; ++a) {
            const double* pa = valid_src_pts.data() + corrs[a].src * 3;
            const double* qa = valid_tgt_pts.data() + corrs[a].tgt * 3;
            for (std::size_t b = a + 1; b < m; ++b) {
                const double* pb = valid_src_pts.data() + corrs[b].src * 3;
                const double* qb = valid_tgt_pts.data() + corrs[b].tgt * 3;
                const double ds = std::sqrt(dist3_sq(pa, pb));
                const double dt = std::sqrt(dist3_sq(qa, qb));
                if (ds <= 1e-6 || dt <= 1e-6) continue;
                const double dmin = std::min(ds, dt);
                const double dmax = std::max(ds, dt);
                if (dmin >= kSimRatioPrune * dmax && std::abs(ds - dt) <= max_edge_diff) {
                    ++compat[a];
                    ++compat[b];
                }
            }
        }
        std::vector<Correspondence> pruned;
        pruned.reserve(m);
        for (std::size_t a = 0; a < m; ++a) {
            if (compat[a] >= ransac_n - 1) {
                pruned.push_back(corrs[a]);
            }
        }
        if (pruned.size() >= std::max<std::size_t>(ransac_n * 2, 12) ||
            (pruned.size() >= ransac_n && corrs.size() <= 1024)) {
            pool = std::move(pruned);
        }
    }

    slimcv::spatial::KDTree target_tree(
        valid_tgt_pts.data(), nt, 3, slimcv::spatial::DistanceKind::l2);

    // 3. RANSAC Kabsch hypothesis generation + geometric scoring.
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> sample_pos(ransac_n);
    std::vector<std::size_t> sample_src(ransac_n);
    std::vector<std::size_t> sample_tgt(ransac_n);
    std::vector<double> src_t(ns * 3);

    double T_best[16];
    set_identity4(T_best);
    std::size_t best_inliers = 0;
    double best_rmse = std::numeric_limits<double>::infinity();
    std::size_t best_corr_inliers = 0;
    bool found_hypothesis = false;

    const double pre_thr_sq = (1.5 * distance_threshold) * (1.5 * distance_threshold);
    const std::size_t pool_n = pool.size();

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        // Sample `ransac_n` distinct indices from `pool`.
        for (std::size_t k = 0; k < ransac_n; ++k) {
            std::uniform_int_distribution<std::size_t> dist(0, pool_n - 1);
            std::size_t idx = 0;
            for (int attempt = 0; attempt < 16; ++attempt) {
                idx = dist(rng);
                bool dup = false;
                for (std::size_t prev = 0; prev < k; ++prev) {
                    if (sample_pos[prev] == idx ||
                        pool[sample_pos[prev]].src == pool[idx].src ||
                        pool[sample_pos[prev]].tgt == pool[idx].tgt) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
            }
            sample_pos[k] = idx;
            sample_src[k] = pool[idx].src;
            sample_tgt[k] = pool[idx].tgt;
        }

        // Edge-length ratio & tuple consistency check.
        bool geom_ok = true;
        for (std::size_t a = 0; a < ransac_n && geom_ok; ++a) {
            const double* pa = valid_src_pts.data() + sample_src[a] * 3;
            const double* qa = valid_tgt_pts.data() + sample_tgt[a] * 3;
            for (std::size_t b = a + 1; b < ransac_n; ++b) {
                const double* pb = valid_src_pts.data() + sample_src[b] * 3;
                const double* qb = valid_tgt_pts.data() + sample_tgt[b] * 3;
                const double ds = std::sqrt(dist3_sq(pa, pb));
                const double dt = std::sqrt(dist3_sq(qa, qb));
                if (ds <= 1e-6 || dt <= 1e-6) {
                    geom_ok = false;
                    break;
                }
                const double dmin = std::min(ds, dt);
                const double dmax = std::max(ds, dt);
                if (dmin < kSimRatioRansac * dmax || std::abs(ds - dt) > max_edge_diff) {
                    geom_ok = false;
                    break;
                }
            }
        }
        if (!geom_ok) continue;

        if (ransac_n == 3) {
            const double* p0 = valid_src_pts.data() + sample_src[0] * 3;
            const double* p1 = valid_src_pts.data() + sample_src[1] * 3;
            const double* p2 = valid_src_pts.data() + sample_src[2] * 3;
            const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const double cx = e1[1] * e2[2] - e1[2] * e2[1];
            const double cy = e1[2] * e2[0] - e1[0] * e2[2];
            const double cz = e1[0] * e2[1] - e1[1] * e2[0];
            if (cx * cx + cy * cy + cz * cz <= 1e-18) continue;
        }

        double T_cand[16];
        if (!kabsch_rigid_svd(
                valid_src_pts.data(), valid_tgt_pts.data(),
                sample_src.data(), sample_tgt.data(), nullptr, ransac_n, T_cand)) {
            continue;
        }

        // Fast correspondence-set pre-scoring before KDTree full cloud evaluation.
        std::size_t corr_inliers = 0;
        const std::size_t check_m = std::min<std::size_t>(corrs.size(), 512);
        for (std::size_t c = 0; c < check_m; ++c) {
            double pt[3];
            transform_point(T_cand, valid_src_pts.data() + corrs[c].src * 3, pt);
            if (dist3_sq(pt, valid_tgt_pts.data() + corrs[c].tgt * 3) <= pre_thr_sq) {
                ++corr_inliers;
            }
        }
        if (found_hypothesis && corr_inliers * 2 < best_corr_inliers && best_corr_inliers > ransac_n) {
            continue;
        }

        slimcv::lie::se3_transform_points(T_cand, valid_src_pts.data(), ns, src_t.data());
        double cand_fit = 0.0;
        double cand_rmse = 0.0;
        std::size_t cand_inliers = 0;
        evaluate_correspondences(
            target_tree, src_t.data(), ns, distance_threshold,
            cand_fit, cand_rmse, cand_inliers);

        if (cand_inliers > 0 &&
            (!found_hypothesis ||
             cand_inliers > best_inliers ||
             (cand_inliers == best_inliers && cand_rmse < best_rmse))) {
            std::memcpy(T_best, T_cand, sizeof(T_best));
            best_inliers = cand_inliers;
            best_rmse = cand_rmse;
            best_corr_inliers = std::max(best_corr_inliers, corr_inliers);
            found_hypothesis = true;

            if (cand_inliers == ns && cand_rmse < 1e-6 * distance_threshold) {
                result.iterations = iter + 1;
                break;
            }
        }
        result.iterations = iter + 1;
    }

    if (!found_hypothesis) {
        return result;
    }

    // 4. Refine best hypothesis via Truncated Least Squares (TLS).
    double T_ref[16];
    std::memcpy(T_ref, T_best, sizeof(T_ref));
    std::vector<std::size_t> ref_src;
    std::vector<std::size_t> ref_tgt;
    std::vector<double> ref_w;
    ref_src.reserve(ns);
    ref_tgt.reserve(ns);
    ref_w.reserve(ns);

    constexpr int kTlsIters = 20;
    for (int it = 0; it < kTlsIters; ++it) {
        slimcv::lie::se3_transform_points(T_ref, valid_src_pts.data(), ns, src_t.data());
        const auto knn = target_tree.query_knn(src_t.data(), ns, 1);

        const double tau = (it < 6)
            ? distance_threshold * (1.5 - 0.5 * (static_cast<double>(it) / 6.0))
            : distance_threshold;
        const double tau_sq = tau * tau;
        const bool use_tukey = (it < 10);

        ref_src.clear();
        ref_tgt.clear();
        ref_w.clear();
        for (std::size_t i = 0; i < ns; ++i) {
            const std::int64_t j = knn.indices[i];
            const double d = knn.distances[i];
            if (j < 0 || !std::isfinite(d) || d > tau) continue;
            double w = 1.0;
            if (use_tukey) {
                const double u = (d * d) / std::max(tau_sq, 1e-24);
                const double t = 1.0 - u;
                w = t * t;
            }
            if (w > 0.0) {
                ref_src.push_back(i);
                ref_tgt.push_back(static_cast<std::size_t>(j));
                ref_w.push_back(w);
            }
        }
        if (ref_src.size() < 3) break;

        double T_next[16];
        if (!kabsch_rigid_svd(
                valid_src_pts.data(), valid_tgt_pts.data(),
                ref_src.data(), ref_tgt.data(), ref_w.data(), ref_src.size(), T_next)) {
            break;
        }

        // Measure step norm using relative transform T_next * inv(T_ref).
        double T_ref_inv[16];
        slimcv::lie::se3_inverse(T_ref, T_ref_inv);
        double T_delta[16];
        slimcv::lie::se3_compose(T_next, T_ref_inv, T_delta);
        double xi_delta[6] = {0.0};
        slimcv::lie::se3_log(T_delta, xi_delta);
        double step_sq = 0.0;
        for (double v : xi_delta) step_sq += v * v;
        std::memcpy(T_ref, T_next, sizeof(T_ref));
        if (it >= 10 && std::sqrt(step_sq) <= 1e-9) {
            break;
        }
    }

    // Evaluate refined transform and accept if at least as good as RANSAC best.
    slimcv::lie::se3_transform_points(T_ref, valid_src_pts.data(), ns, src_t.data());
    double ref_fit = 0.0;
    double ref_rmse = 0.0;
    std::size_t ref_inliers = 0;
    evaluate_correspondences(
        target_tree, src_t.data(), ns, distance_threshold,
        ref_fit, ref_rmse, ref_inliers);

    const double* T_final = T_best;
    if (ref_inliers > best_inliers ||
        (ref_inliers == best_inliers && ref_rmse <= best_rmse)) {
        T_final = T_ref;
    }

    // Re-evaluate final transform against ALL input source points for exact fitness.
    std::vector<double> all_src_t(n_source * 3);
    slimcv::lie::se3_transform_points(T_final, source, n_source, all_src_t.data());
    evaluate_correspondences(
        target_tree, all_src_t.data(), n_source, distance_threshold,
        result.fitness, result.inlier_rmse, result.correspondence_count);
    std::memcpy(result.transformation, T_final, sizeof(result.transformation));
    result.converged = (result.correspondence_count >= ransac_n && result.fitness > 0.0);
    return result;
}

RegistrationResult colored_icp(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    const double* source_colors, std::size_t source_color_dim,
    const double* target_colors, std::size_t target_color_dim,
    double max_correspondence_distance,
    const double* init_transform,
    double lambda_geometric,
    std::size_t max_iterations,
    double relative_fitness,
    double relative_rmse,
    const double* source_normals,
    const double* target_normals) {
    if (n_source > 0 && (source == nullptr || source_colors == nullptr)) {
        throw std::invalid_argument("source and source_colors must not be null when n_source > 0");
    }
    if (n_target > 0 && (target == nullptr || target_colors == nullptr)) {
        throw std::invalid_argument("target and target_colors must not be null when n_target > 0");
    }
    if (source_color_dim == 0 || target_color_dim == 0) {
        throw std::invalid_argument("color_dim must be >= 1");
    }
    if (!(max_correspondence_distance > 0.0) || !std::isfinite(max_correspondence_distance)) {
        throw std::invalid_argument("max_correspondence_distance must be positive and finite");
    }
    if (!std::isfinite(lambda_geometric) || lambda_geometric < 0.0 || lambda_geometric > 1.0) {
        throw std::invalid_argument("lambda_geometric must be finite and in [0, 1]");
    }
    if (relative_fitness < 0.0 || !std::isfinite(relative_fitness)) {
        throw std::invalid_argument("relative_fitness must be finite and >= 0");
    }
    if (relative_rmse < 0.0 || !std::isfinite(relative_rmse)) {
        throw std::invalid_argument("relative_rmse must be finite and >= 0");
    }

    RegistrationResult result;
    init_transform_matrix(init_transform, result.transformation);
    if (n_source == 0 || n_target == 0) {
        return result;
    }

    auto extract_intensity = [](const double* c, std::size_t dim, double& out) -> bool {
        double sum = 0.0;
        for (std::size_t k = 0; k < dim; ++k) {
            if (!std::isfinite(c[k])) return false;
            sum += c[k];
        }
        out = sum / static_cast<double>(dim);
        return true;
    };

    std::vector<double> est_tgt_normals;
    const double* tgt_nrm_raw = target_normals;
    if (tgt_nrm_raw == nullptr) {
        est_tgt_normals = estimate_normals(
            target, n_target, max_correspondence_distance * 2.0, 30, false);
        // Fallback to kNN for sparse regions where radius search had <3 points.
        bool any_zero = false;
        for (std::size_t i = 0; i < n_target; ++i) {
            const double* nm = est_tgt_normals.data() + i * 3;
            if (nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2] < 1e-12) {
                any_zero = true;
                break;
            }
        }
        if (any_zero) {
            const auto knn_nrms = estimate_normals(target, n_target, -1.0, 20, false);
            for (std::size_t i = 0; i < n_target; ++i) {
                double* nm = est_tgt_normals.data() + i * 3;
                if (nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2] < 1e-12) {
                    nm[0] = knn_nrms[i * 3 + 0];
                    nm[1] = knn_nrms[i * 3 + 1];
                    nm[2] = knn_nrms[i * 3 + 2];
                }
            }
        }
        tgt_nrm_raw = est_tgt_normals.data();
    }

    std::vector<double> valid_tgt;
    std::vector<double> valid_tgt_nrm;
    std::vector<double> valid_tgt_int;
    valid_tgt.reserve(n_target * 3);
    valid_tgt_nrm.reserve(n_target * 3);
    valid_tgt_int.reserve(n_target);

    for (std::size_t i = 0; i < n_target; ++i) {
        const double* q = target + i * 3;
        const double* nm = tgt_nrm_raw + i * 3;
        double intensity = 0.0;
        if (!is_finite_vec3(q) || !is_finite_vec3(nm) ||
            !extract_intensity(target_colors + i * target_color_dim, target_color_dim, intensity)) {
            continue;
        }
        const double len = std::sqrt(nm[0] * nm[0] + nm[1] * nm[1] + nm[2] * nm[2]);
        if (!(len > 1e-12)) continue;
        const double inv_len = 1.0 / len;
        valid_tgt.push_back(q[0]);
        valid_tgt.push_back(q[1]);
        valid_tgt.push_back(q[2]);
        valid_tgt_nrm.push_back(nm[0] * inv_len);
        valid_tgt_nrm.push_back(nm[1] * inv_len);
        valid_tgt_nrm.push_back(nm[2] * inv_len);
        valid_tgt_int.push_back(intensity);
    }

    const std::size_t n_tgt = valid_tgt_int.size();
    if (n_tgt == 0) return result;

    slimcv::spatial::KDTree target_tree(
        valid_tgt.data(), n_tgt, 3, slimcv::spatial::DistanceKind::l2);

    // Precompute tangent-plane color gradient d_q (with d_q . n_q = 0) at each target point.
    std::vector<double> color_grads(n_tgt * 3, 0.0);
    const double grad_radius = max_correspondence_distance * 2.0;
    const auto rad_nbrs = target_tree.query_radius(valid_tgt.data(), n_tgt, grad_radius);
    const std::size_t k_fallback = std::min<std::size_t>(16, n_tgt);
    const auto knn_nbrs = target_tree.query_knn(valid_tgt.data(), n_tgt, k_fallback);

    const int workers = detail::active_workers(n_tgt * 64);
    detail::partition(n_tgt, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double* q = valid_tgt.data() + i * 3;
            const double* n = valid_tgt_nrm.data() + i * 3;
            const double iq = valid_tgt_int[i];

            double A[9] = {0.0};
            double b[3] = {0.0};
            std::size_t used = 0;

            auto accum_neighbor = [&](std::size_t j) {
                if (j == i) return;
                const double* qk = valid_tgt.data() + j * 3;
                const double dx = qk[0] - q[0];
                const double dy = qk[1] - q[1];
                const double dz = qk[2] - q[2];
                const double proj = dx * n[0] + dy * n[1] + dz * n[2];
                const double u[3] = {dx - proj * n[0], dy - proj * n[1], dz - proj * n[2]};
                const double dc = valid_tgt_int[j] - iq;
                for (int r = 0; r < 3; ++r) {
                    b[r] += u[r] * dc;
                    for (int c = 0; c < 3; ++c) {
                        A[r * 3 + c] += u[r] * u[c];
                    }
                }
                ++used;
            };

            const std::size_t r_off = rad_nbrs.offsets[i];
            const std::size_t r_end = rad_nbrs.offsets[i + 1];
            for (std::size_t k = r_off; k < r_end; ++k) {
                const std::int64_t j = rad_nbrs.indices[k];
                if (j >= 0) accum_neighbor(static_cast<std::size_t>(j));
            }
            if (used < 4) {
                std::memset(A, 0, sizeof(A));
                std::memset(b, 0, sizeof(b));
                used = 0;
                for (std::size_t k = 0; k < k_fallback; ++k) {
                    const std::int64_t j = knn_nbrs.indices[i * k_fallback + k];
                    if (j >= 0) accum_neighbor(static_cast<std::size_t>(j));
                }
            }
            if (used < 2) continue;

            const double trace = A[0] + A[4] + A[8];
            const double n_scale = std::max(trace, 1.0);
            const double eps = 1e-5 * trace + 1e-12;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    A[r * 3 + c] += n_scale * n[r] * n[c];
                }
                A[r * 3 + r] += eps;
            }

            double dq[3] = {0.0, 0.0, 0.0};
            if (slimcv::linalg::solve(A, 3, b, 1, dq)) {
                const double d_dot_n = dq[0] * n[0] + dq[1] * n[1] + dq[2] * n[2];
                color_grads[i * 3 + 0] = dq[0] - d_dot_n * n[0];
                color_grads[i * 3 + 1] = dq[1] - d_dot_n * n[1];
                color_grads[i * 3 + 2] = dq[2] - d_dot_n * n[2];
            }
        }
    });

    // Extract source intensities & optional unit source normals.
    std::vector<double> src_int(n_source, 0.0);
    std::vector<std::uint8_t> src_valid(n_source, 0);
    for (std::size_t i = 0; i < n_source; ++i) {
        if (is_finite_vec3(source + i * 3) &&
            extract_intensity(source_colors + i * source_color_dim, source_color_dim, src_int[i])) {
            src_valid[i] = 1;
        }
    }

    std::vector<double> src_t(n_source * 3);
    slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());

    const double w_geom = lambda_geometric;
    const double w_color = 1.0 - lambda_geometric;
    double prev_fitness = -1.0;
    double prev_geom_rmse = std::numeric_limits<double>::infinity();
    double prev_obj_rmse = std::numeric_limits<double>::infinity();

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        const auto knn = target_tree.query_knn(src_t.data(), n_source, 1);

        double H[36] = {0.0};
        double g[6] = {0.0};
        std::size_t inlier_cnt = 0;
        double geom_sq_sum = 0.0;
        double obj_sum = 0.0;

        for (std::size_t i = 0; i < n_source; ++i) {
            if (!src_valid[i]) continue;
            const double* p = src_t.data() + i * 3;
            const std::int64_t idx = knn.indices[i];
            const double d = knn.distances[i];
            if (idx < 0 || !std::isfinite(d) || d > max_correspondence_distance) continue;

            const std::size_t uidx = static_cast<std::size_t>(idx);
            const double* q = valid_tgt.data() + uidx * 3;
            const double* n = valid_tgt_nrm.data() + uidx * 3;

            if (source_normals != nullptr) {
                const double* np = source_normals + i * 3;
                if (is_finite_vec3(np)) {
                    const double rnx = result.transformation[0] * np[0] +
                                       result.transformation[1] * np[1] +
                                       result.transformation[2] * np[2];
                    const double rny = result.transformation[4] * np[0] +
                                       result.transformation[5] * np[1] +
                                       result.transformation[6] * np[2];
                    const double rnz = result.transformation[8] * np[0] +
                                       result.transformation[9] * np[1] +
                                       result.transformation[10] * np[2];
                    const double rn_len = std::sqrt(rnx * rnx + rny * rny + rnz * rnz);
                    if (rn_len > 1e-12 &&
                        std::abs((rnx * n[0] + rny * n[1] + rnz * n[2]) / rn_len) < 0.1) {
                        continue;
                    }
                }
            }

            const double* dq = color_grads.data() + uidx * 3;
            const double dx = p[0] - q[0];
            const double dy = p[1] - q[1];
            const double dz = p[2] - q[2];

            // Geometric residual: r_G = n_q . (p' - q)
            const double r_g = n[0] * dx + n[1] * dy + n[2] * dz;
            const double J_g[6] = {
                n[0],
                n[1],
                n[2],
                p[1] * n[2] - p[2] * n[1],
                p[2] * n[0] - p[0] * n[2],
                p[0] * n[1] - p[1] * n[0]
            };

            // Photometric residual: r_C = C_q + d_q . (p' - q) - I_p
            const double r_c = (valid_tgt_int[uidx] + dq[0] * dx + dq[1] * dy + dq[2] * dz) - src_int[i];
            const double J_c[6] = {
                dq[0],
                dq[1],
                dq[2],
                p[1] * dq[2] - p[2] * dq[1],
                p[2] * dq[0] - p[0] * dq[2],
                p[0] * dq[1] - p[1] * dq[0]
            };

            ++inlier_cnt;
            geom_sq_sum += d * d;
            obj_sum += w_geom * (r_g * r_g) + w_color * (r_c * r_c);

            for (int r = 0; r < 6; ++r) {
                g[r] -= w_geom * r_g * J_g[r] + w_color * r_c * J_c[r];
                for (int c = r; c < 6; ++c) {
                    H[r * 6 + c] += w_geom * J_g[r] * J_g[c] + w_color * J_c[r] * J_c[c];
                }
            }
        }

        if (inlier_cnt < 3) break;

        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < r; ++c) {
                H[r * 6 + c] = H[c * 6 + r];
            }
        }

        double xi[6] = {0.0};
        if (!solve_6x6_spd(H, g, xi)) {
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
        const double curr_fitness = static_cast<double>(inlier_cnt) / static_cast<double>(n_source);
        const double curr_geom_rmse = std::sqrt(geom_sq_sum / static_cast<double>(inlier_cnt));
        const double curr_obj_rmse = std::sqrt(obj_sum / static_cast<double>(inlier_cnt));

        if (step_norm <= 1e-10 ||
            (iter > 0 &&
             std::abs(curr_fitness - prev_fitness) <= relative_fitness &&
             std::abs(curr_geom_rmse - prev_geom_rmse) <= relative_rmse &&
             std::abs(curr_obj_rmse - prev_obj_rmse) <= relative_rmse)) {
            result.converged = true;
            break;
        }

        prev_fitness = curr_fitness;
        prev_geom_rmse = curr_geom_rmse;
        prev_obj_rmse = curr_obj_rmse;
    }

    evaluate_correspondences(
        target_tree, src_t.data(), n_source, max_correspondence_distance,
        result.fitness, result.inlier_rmse, result.correspondence_count);
    return result;
}

RegistrationResult register_ndt(
    const double* source, std::size_t n_source,
    const double* target, std::size_t n_target,
    double resolution,
    const double* init_transform,
    std::size_t max_iterations,
    double step_size,
    double outlier_ratio,
    double relative_eps) {
    if (n_source > 0 && source == nullptr) {
        throw std::invalid_argument("source must not be null when n_source > 0");
    }
    if (n_target > 0 && target == nullptr) {
        throw std::invalid_argument("target must not be null when n_target > 0");
    }
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
        throw std::invalid_argument("resolution must be positive and finite");
    }
    if (!(step_size > 0.0) || !std::isfinite(step_size)) {
        throw std::invalid_argument("step_size must be positive and finite");
    }
    if (!std::isfinite(outlier_ratio) || outlier_ratio <= 0.0 || outlier_ratio >= 1.0) {
        throw std::invalid_argument("outlier_ratio must be finite and in (0, 1)");
    }
    if (relative_eps < 0.0 || !std::isfinite(relative_eps)) {
        throw std::invalid_argument("relative_eps must be finite and >= 0");
    }

    RegistrationResult result;
    init_transform_matrix(init_transform, result.transformation);
    if (n_source == 0 || n_target == 0) {
        return result;
    }

    // Collect finite target points.
    std::vector<double> valid_tgt;
    valid_tgt.reserve(n_target * 3);
    for (std::size_t i = 0; i < n_target; ++i) {
        const double* q = target + i * 3;
        if (is_finite_vec3(q)) {
            valid_tgt.push_back(q[0]);
            valid_tgt.push_back(q[1]);
            valid_tgt.push_back(q[2]);
        }
    }
    const std::size_t n_tgt = valid_tgt.size() / 3;
    if (n_tgt < 3) return result;

    // 1. Voxelize target points and accumulate per-voxel mean & second-moment sums.
    const double inv_res = 1.0 / resolution;
    const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16, n_tgt * 2));
    const std::size_t mask = cap - 1;
    std::vector<VoxelHashEntry> table(cap);
    std::vector<NdtVoxel> voxels;
    voxels.reserve(std::min<std::size_t>(n_tgt, 1024));
    constexpr std::size_t kEmpty = std::numeric_limits<std::size_t>::max();

    for (std::size_t i = 0; i < n_tgt; ++i) {
        const double* q = valid_tgt.data() + i * 3;
        const std::int64_t ix = static_cast<std::int64_t>(std::floor(q[0] * inv_res));
        const std::int64_t iy = static_cast<std::int64_t>(std::floor(q[1] * inv_res));
        const std::int64_t iz = static_cast<std::int64_t>(std::floor(q[2] * inv_res));
        const std::uint64_t h = voxel_hash64(ix, iy, iz);
        std::size_t slot = static_cast<std::size_t>(h) & mask;

        std::size_t vid = kEmpty;
        while (true) {
            VoxelHashEntry& e = table[slot];
            if (e.voxel_idx == kEmpty) {
                vid = voxels.size();
                e.ix = ix; e.iy = iy; e.iz = iz; e.hash = h; e.voxel_idx = vid;
                voxels.emplace_back();
                voxels.back().ix = ix;
                voxels.back().iy = iy;
                voxels.back().iz = iz;
                voxels.back().hash = h;
                break;
            }
            if (e.hash == h && e.ix == ix && e.iy == iy && e.iz == iz) {
                vid = e.voxel_idx;
                break;
            }
            slot = (slot + 1) & mask;
        }

        NdtVoxel& vox = voxels[vid];
        vox.count += 1;
        vox.mean[0] += q[0];
        vox.mean[1] += q[1];
        vox.mean[2] += q[2];
        vox.cov_sum[0] += q[0] * q[0];
        vox.cov_sum[1] += q[0] * q[1];
        vox.cov_sum[2] += q[0] * q[2];
        vox.cov_sum[3] += q[1] * q[1];
        vox.cov_sum[4] += q[1] * q[2];
        vox.cov_sum[5] += q[2] * q[2];
    }

    auto finalize_voxels = [&](std::size_t min_pts) -> std::size_t {
        std::size_t n_valid_vox = 0;
        const double min_var = 1e-6 * resolution * resolution;
        for (NdtVoxel& vox : voxels) {
            vox.valid = false;
            if (vox.count < min_pts) continue;
            const double fn = static_cast<double>(vox.count);
            const double inv_n = 1.0 / fn;
            const double mx = vox.mean[0] * inv_n;
            const double my = vox.mean[1] * inv_n;
            const double mz = vox.mean[2] * inv_n;
            vox.mean[0] = mx;
            vox.mean[1] = my;
            vox.mean[2] = mz;

            const double denom = 1.0 / static_cast<double>(vox.count - 1);
            const double cov[9] = {
                (vox.cov_sum[0] - fn * mx * mx) * denom,
                (vox.cov_sum[1] - fn * mx * my) * denom,
                (vox.cov_sum[2] - fn * mx * mz) * denom,
                (vox.cov_sum[1] - fn * mx * my) * denom,
                (vox.cov_sum[3] - fn * my * my) * denom,
                (vox.cov_sum[4] - fn * my * mz) * denom,
                (vox.cov_sum[2] - fn * mx * mz) * denom,
                (vox.cov_sum[4] - fn * my * mz) * denom,
                (vox.cov_sum[5] - fn * mz * mz) * denom
            };

            double evals[3] = {0.0};
            double evecs[9] = {0.0};
            if (!slimcv::linalg::eigh(cov, 3, evals, evecs, true)) continue;
            const double max_ev = std::max(evals[2], min_var);
            const double ev_floor = std::max(0.001 * max_ev, min_var);

            for (int r = 0; r < 3; ++r) {
                for (int c = r; c < 3; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        const double lam = std::max(evals[k], ev_floor);
                        s += evecs[r * 3 + k] * (1.0 / lam) * evecs[c * 3 + k];
                    }
                    vox.inv_cov[r * 3 + c] = s;
                    vox.inv_cov[c * 3 + r] = s;
                }
            }
            vox.valid = true;
            ++n_valid_vox;
        }
        return n_valid_vox;
    };

    std::size_t n_valid_vox = finalize_voxels(4);
    if (n_valid_vox == 0) {
        // Restore sums for second attempt with min_pts=3 if cloud is very sparse.
        // Since mean was scaled in-place only for count >= 4, counts == 3 are untouched.
        n_valid_vox = finalize_voxels(3);
    }

    slimcv::spatial::KDTree target_tree(
        valid_tgt.data(), n_tgt, 3, slimcv::spatial::DistanceKind::l2);

    if (n_valid_vox == 0) {
        std::vector<double> src_t(n_source * 3);
        slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());
        evaluate_correspondences(
            target_tree, src_t.data(), n_source, resolution,
            result.fitness, result.inlier_rmse, result.correspondence_count);
        return result;
    }

    // 2. Magnusson mixture model constants.
    const double c1 = 10.0 * (1.0 - outlier_ratio);
    const double c2 = outlier_ratio / (resolution * resolution * resolution);
    const double d3 = -std::log(c2);
    const double d1 = -std::log(c1 + c2) - d3;
    const double gauss_mid = -std::log(c1 * std::exp(-0.5) + c2) - d3;
    const double d2 = -2.0 * std::log(gauss_mid / d1);

    // 3. Modified Newton-Cholesky optimization with Armijo backtracking line search.
    double grad[6] = {0.0};
    double hess[36] = {0.0};
    double cost_curr = 0.0;

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        evaluate_ndt_objective(
            source, n_source, result.transformation, resolution, d1, d2,
            voxels, table, mask, true, cost_curr, grad, hess);

        double grad_sq = 0.0;
        for (double v : grad) grad_sq += v * v;
        if (!(grad_sq > 0.0)) {
            if (cost_curr < 0.0) result.converged = true;
            break;
        }

        double delta[6] = {0.0};
        if (!solve_ndt_newton_cholesky(hess, grad, delta)) {
            break;
        }

        double dir_sq = 0.0;
        for (double v : delta) dir_sq += v * v;
        const double dir_norm = std::sqrt(dir_sq);
        if (dir_norm <= 1e-12) {
            result.converged = true;
            break;
        }

        double slope = 0.0;
        for (int k = 0; k < 6; ++k) slope += grad[k] * delta[k];
        if (slope >= 0.0) {
            // Safeguard fallback to negative gradient if numerical cancellation occurred.
            for (int k = 0; k < 6; ++k) delta[k] = -grad[k];
            slope = -grad_sq;
        }

        double alpha = std::min(1.0, step_size / std::max(dir_norm, 1e-12));
        bool accepted = false;
        double T_accepted[16];
        double cost_accepted = cost_curr;

        for (int ls = 0; ls < 16; ++ls) {
            double xi_step[6];
            for (int k = 0; k < 6; ++k) xi_step[k] = alpha * delta[k];

            double T_delta[16];
            slimcv::lie::se3_exp(xi_step, T_delta);
            double T_try[16];
            slimcv::lie::se3_compose(T_delta, result.transformation, T_try);

            double cost_try = 0.0;
            evaluate_ndt_objective(
                source, n_source, T_try, resolution, d1, d2,
                voxels, table, mask, false, cost_try, nullptr, nullptr);

            if (cost_try <= cost_curr + 1e-4 * alpha * slope ||
                (ls == 15 && cost_try < cost_curr)) {
                std::memcpy(T_accepted, T_try, sizeof(T_accepted));
                cost_accepted = cost_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        if (!accepted) break;

        std::memcpy(result.transformation, T_accepted, sizeof(result.transformation));
        result.iterations = iter + 1;

        const double actual_step = alpha * dir_norm;
        const double rel_cost = std::abs(cost_curr - cost_accepted) /
                                std::max(1.0, std::abs(cost_curr));
        if (actual_step <= relative_eps ||
            (rel_cost <= relative_eps && actual_step <= 10.0 * relative_eps)) {
            result.converged = true;
            break;
        }
    }

    std::vector<double> src_t(n_source * 3);
    slimcv::lie::se3_transform_points(result.transformation, source, n_source, src_t.data());
    evaluate_correspondences(
        target_tree, src_t.data(), n_source, resolution,
        result.fitness, result.inlier_rmse, result.correspondence_count);
    return result;
}

}  // namespace slimcv::vision3d
