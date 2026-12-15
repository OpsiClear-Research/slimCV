#include "slimcv/calib3d_slam.hpp"

#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

bool all_finite(const double* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

void mat4_mul(const double A[16], const double B[16], double C[16]) noexcept {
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

void project_to_so3(const double M[9], double R[9]) {
    // Fast check if already orthogonal with det +1
    double rtr[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            rtr[3 * r + c] = M[0 * 3 + r] * M[0 * 3 + c] +
                             M[1 * 3 + r] * M[1 * 3 + c] +
                             M[2 * 3 + r] * M[2 * 3 + c];
        }
    }
    double ortho_err = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double target = (r == c) ? 1.0 : 0.0;
            ortho_err = std::max(ortho_err, std::abs(rtr[3 * r + c] - target));
        }
    }
    double det3 = 0.0;
    if (!slimcv::linalg::det(M, 3, det3) || !(det3 > 0.0) || !std::isfinite(det3)) {
        throw std::invalid_argument("pose rotation block must have positive finite determinant");
    }
    if (ortho_err < 1e-11) {
        std::copy_n(M, 9, R);
        return;
    }

    double U[9]{}, S[3]{}, Vt[9]{};
    if (!slimcv::linalg::svd(M, 3, 3, U, S, Vt, true)) {
        throw std::runtime_error("SVD failed while projecting rotation matrix to SO(3)");
    }
    mat3_mul(U, Vt, R);
    double det_r = 0.0;
    slimcv::linalg::det(R, 3, det_r);
    if (det_r < 0.0) {
        for (int r = 0; r < 3; ++r) {
            U[3 * r + 2] = -U[3 * r + 2];
        }
        mat3_mul(U, Vt, R);
    }
}

struct Sim3Pose {
    double R[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double t[3]{0.0, 0.0, 0.0};
    double s = 1.0;

    void to_mat4(double T[16]) const noexcept {
        T[0] = s * R[0]; T[1] = s * R[1]; T[2]  = s * R[2]; T[3]  = t[0];
        T[4] = s * R[3]; T[5] = s * R[4]; T[6]  = s * R[5]; T[7]  = t[1];
        T[8] = s * R[6]; T[9] = s * R[7]; T[10] = s * R[8]; T[11] = t[2];
        T[12] = 0.0;     T[13] = 0.0;     T[14] = 0.0;      T[15] = 1.0;
    }

    static Sim3Pose from_mat4(const double T[16], bool allow_scale) {
        if (!all_finite(T, 16)) {
            throw std::invalid_argument("pose matrix contains non-finite values");
        }
        double M[9] = {
            T[0], T[1], T[2],
            T[4], T[5], T[6],
            T[8], T[9], T[10]
        };
        double det3 = 0.0;
        if (!slimcv::linalg::det(M, 3, det3) || !(det3 > 0.0) || !std::isfinite(det3)) {
            throw std::invalid_argument("pose upper-left 3x3 must have positive finite determinant");
        }
        Sim3Pose out;
        out.s = allow_scale ? std::cbrt(det3) : 1.0;
        if (allow_scale) {
            const double inv_s = 1.0 / out.s;
            for (double& v : M) {
                v *= inv_s;
            }
        }
        project_to_so3(M, out.R);
        out.t[0] = T[3];
        out.t[1] = T[7];
        out.t[2] = T[11];
        return out;
    }
};

// Compute I_k(a) = int_0^1 u^k * exp(a * u) du for k = 0..6.
void compute_exp_moments(double a, double I[7]) noexcept {
    if (std::abs(a) < 0.25) {
        for (int k = 0; k <= 6; ++k) {
            double sum = 0.0;
            double a_pow = 1.0;
            double fact = 1.0;
            for (int m = 0; m <= 14; ++m) {
                sum += a_pow / (fact * static_cast<double>(m + k + 1));
                a_pow *= a;
                fact *= static_cast<double>(m + 1);
            }
            I[k] = sum;
        }
    } else {
        const double ea = std::exp(a);
        const double inv_a = 1.0 / a;
        I[0] = (ea - 1.0) * inv_a;
        for (int k = 1; k <= 6; ++k) {
            I[k] = (ea - static_cast<double>(k) * I[k - 1]) * inv_a;
        }
    }
}

void build_sim3_W(const double omega[3], double sigma, double W[9]) noexcept {
    const double theta_sq = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    const double theta = std::sqrt(theta_sq);
    const double s = std::exp(sigma);

    double A = 1.0;
    double B = 0.5;
    double C = 1.0 / 6.0;

    if (theta < 1e-3) {
        double I[7]{};
        compute_exp_moments(sigma, I);
        A = I[0];
        B = I[1] - (theta_sq / 6.0) * I[3] + (theta_sq * theta_sq / 120.0) * I[5];
        C = 0.5 * I[2] - (theta_sq / 24.0) * I[4] + (theta_sq * theta_sq / 720.0) * I[6];
    } else {
        const double a = sigma;
        const double b = theta;
        const double sin_b = std::sin(b);
        const double cos_b = std::cos(b);
        const double denom = a * a + b * b;

        if (std::abs(a) < 1e-4) {
            double I0 = 0.0;
            double a_pow = 1.0;
            double fact = 1.0;
            for (int m = 0; m <= 8; ++m) {
                I0 += a_pow / (fact * static_cast<double>(m + 1));
                a_pow *= a;
                fact *= static_cast<double>(m + 1);
            }
            A = I0;
        } else {
            A = (s - 1.0) / a;
        }
        B = (s * (a * (sin_b / b) - cos_b) + 1.0) / denom;
        const double int_cos = (s * (a * cos_b + b * sin_b) - a) / denom;
        C = (A - int_cos) / theta_sq;
    }

    double Om[9]{};
    slimcv::lie::so3_hat(omega, Om);
    double Om2[9]{};
    mat3_mul(Om, Om, Om2);

    for (int i = 0; i < 9; ++i) {
        W[i] = B * Om[i] + C * Om2[i];
    }
    W[0] += A;
    W[4] += A;
    W[8] += A;
}

void pose_inverse(const double T[16], double T_inv[16], bool is_sim3) {
    if (!is_sim3) {
        slimcv::lie::se3_inverse(T, T_inv);
        return;
    }
    const Sim3Pose p = Sim3Pose::from_mat4(T, true);
    const double inv_s = 1.0 / p.s;
    // R_inv = (1/s) * R^T, t_inv = -(1/s) * R^T * t
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            T_inv[4 * r + c] = inv_s * p.R[3 * c + r];
        }
        T_inv[4 * r + 3] = -(T_inv[4 * r + 0] * p.t[0] +
                             T_inv[4 * r + 1] * p.t[1] +
                             T_inv[4 * r + 2] * p.t[2]);
    }
    T_inv[12] = 0.0; T_inv[13] = 0.0; T_inv[14] = 0.0; T_inv[15] = 1.0;
}

void pose_exp(const double* xi, double T[16], bool is_sim3) {
    if (!is_sim3) {
        slimcv::lie::se3_exp(xi, T);
    } else {
        sim3_exp(xi, T);
    }
}

void pose_log(const double T[16], double* xi, bool is_sim3) {
    if (!is_sim3) {
        slimcv::lie::se3_log(T, xi);
    } else {
        sim3_log(T, xi);
    }
}

void reorthogonalize_pose(double T[16], bool is_sim3) {
    const Sim3Pose p = Sim3Pose::from_mat4(T, is_sim3);
    p.to_mat4(T);
}

struct EdgeData {
    int i = 0;
    int j = 0;
    double Z_inv[16]{};
    double L_T[49]{}; // upper-triangular d x d factor such that L_T^T * L_T = Info
};

}  // namespace

PoseGraphMode parse_pose_graph_mode(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "se3") return PoseGraphMode::se3;
    if (key == "sim3") return PoseGraphMode::sim3;
    throw std::invalid_argument("Unsupported pose graph mode: '" + name + "' (expected 'se3' or 'sim3')");
}

void sim3_exp(const double xi[7], double T[16]) {
    if (!xi || !T) {
        throw std::invalid_argument("sim3_exp: null pointer");
    }
    const double* rho = xi;
    const double* omega = xi + 3;
    const double sigma = xi[6];
    if (!all_finite(xi, 7)) {
        throw std::invalid_argument("sim3_exp: non-finite input");
    }

    double R[9]{};
    slimcv::lie::so3_exp(omega, R);
    const double s = std::exp(sigma);

    double W[9]{};
    build_sim3_W(omega, sigma, W);

    double t[3]{};
    for (int r = 0; r < 3; ++r) {
        t[r] = W[3 * r + 0] * rho[0] + W[3 * r + 1] * rho[1] + W[3 * r + 2] * rho[2];
    }

    T[0] = s * R[0]; T[1] = s * R[1]; T[2]  = s * R[2]; T[3]  = t[0];
    T[4] = s * R[3]; T[5] = s * R[4]; T[6]  = s * R[5]; T[7]  = t[1];
    T[8] = s * R[6]; T[9] = s * R[7]; T[10] = s * R[8]; T[11] = t[2];
    T[12] = 0.0;     T[13] = 0.0;     T[14] = 0.0;      T[15] = 1.0;
}

void sim3_log(const double T[16], double xi[7]) {
    if (!T || !xi) {
        throw std::invalid_argument("sim3_log: null pointer");
    }
    const Sim3Pose p = Sim3Pose::from_mat4(T, true);
    const double sigma = std::log(p.s);
    double omega[3]{};
    slimcv::lie::so3_log(p.R, omega);

    double W[9]{};
    build_sim3_W(omega, sigma, W);

    double rho[3]{};
    if (!slimcv::linalg::solve(W, 3, p.t, 1, rho)) {
        throw std::runtime_error("sim3_log: failed to invert Sim(3) translation Jacobian W");
    }
    xi[0] = rho[0];
    xi[1] = rho[1];
    xi[2] = rho[2];
    xi[3] = omega[0];
    xi[4] = omega[1];
    xi[5] = omega[2];
    xi[6] = sigma;
}

PoseGraphResult optimize_pose_graph(
    std::size_t n_nodes,
    const double* init_poses,
    std::size_t n_edges,
    const int* edges,
    const double* relative_poses,
    const double* information,
    const PoseGraphOptions& opts) {
    if (n_nodes == 0) {
        throw std::invalid_argument("optimize_pose_graph: n_nodes must be positive");
    }
    if (!init_poses) {
        throw std::invalid_argument("optimize_pose_graph: null init_poses");
    }
    if (n_edges > 0 && (!edges || !relative_poses)) {
        throw std::invalid_argument("optimize_pose_graph: null edges or relative_poses");
    }
    if (!std::isfinite(opts.f_scale) || opts.f_scale <= 0.0) {
        throw std::invalid_argument("optimize_pose_graph: f_scale must be positive and finite");
    }
    if (!std::isfinite(opts.tol) || opts.tol < 0.0) {
        throw std::invalid_argument("optimize_pose_graph: tol must be non-negative and finite");
    }

    const bool is_sim3 = (opts.mode == PoseGraphMode::sim3);
    const std::size_t dof = is_sim3 ? 7 : 6;

    // Validate and canonicalize initial poses
    std::vector<double> poses(n_nodes * 16);
    for (std::size_t k = 0; k < n_nodes; ++k) {
        const Sim3Pose p = Sim3Pose::from_mat4(init_poses + k * 16, is_sim3);
        p.to_mat4(poses.data() + k * 16);
    }

    // Fixed-node map
    std::vector<bool> is_fixed(n_nodes, false);
    if (opts.fixed_nodes.empty()) {
        if (opts.fix_first_if_empty) {
            is_fixed[0] = true;
        }
    } else {
        for (int idx : opts.fixed_nodes) {
            if (idx < 0 || static_cast<std::size_t>(idx) >= n_nodes) {
                throw std::invalid_argument("optimize_pose_graph: fixed_nodes index out of bounds");
            }
            is_fixed[static_cast<std::size_t>(idx)] = true;
        }
    }

    std::vector<int> free_map(n_nodes, -1);
    std::vector<std::size_t> free_nodes;
    for (std::size_t k = 0; k < n_nodes; ++k) {
        if (!is_fixed[k]) {
            free_map[k] = static_cast<int>(free_nodes.size());
            free_nodes.push_back(k);
        }
    }
    const std::size_t n_free = free_nodes.size();
    const std::size_t dim = n_free * dof;

    // Precompute edge inverses and Cholesky factors of information matrices
    std::vector<EdgeData> edge_data(n_edges);
    for (std::size_t e = 0; e < n_edges; ++e) {
        const int u = edges[2 * e + 0];
        const int v = edges[2 * e + 1];
        if (u < 0 || static_cast<std::size_t>(u) >= n_nodes ||
            v < 0 || static_cast<std::size_t>(v) >= n_nodes) {
            throw std::invalid_argument("optimize_pose_graph: edge node index out of bounds");
        }
        EdgeData& ed = edge_data[e];
        ed.i = u;
        ed.j = v;

        // Validate Z_ij and store Z_ij^-1
        const Sim3Pose z = Sim3Pose::from_mat4(relative_poses + e * 16, is_sim3);
        double z_mat[16]{};
        z.to_mat4(z_mat);
        pose_inverse(z_mat, ed.Z_inv, is_sim3);

        if (information == nullptr) {
            for (std::size_t r = 0; r < dof; ++r) {
                for (std::size_t c = 0; c < dof; ++c) {
                    ed.L_T[r * dof + c] = (r == c) ? 1.0 : 0.0;
                }
            }
        } else {
            const double* info_e = information + e * dof * dof;
            if (!all_finite(info_e, dof * dof)) {
                throw std::invalid_argument("optimize_pose_graph: information matrix contains non-finite values");
            }
            // Symmetrize and Cholesky-factorize Info = L * L^T, then store L^T
            std::vector<double> sym(dof * dof, 0.0);
            for (std::size_t r = 0; r < dof; ++r) {
                for (std::size_t c = 0; c < dof; ++c) {
                    sym[r * dof + c] = 0.5 * (info_e[r * dof + c] + info_e[c * dof + r]);
                }
            }
            std::vector<double> L(dof * dof, 0.0);
            if (!slimcv::linalg::cholesky(sym.data(), dof, L.data(), false)) {
                throw std::invalid_argument("optimize_pose_graph: information matrix must be symmetric positive definite");
            }
            for (std::size_t r = 0; r < dof; ++r) {
                for (std::size_t c = 0; c < dof; ++c) {
                    ed.L_T[r * dof + c] = L[c * dof + r];
                }
            }
        }
    }

    auto eval_cost_and_system = [&](
        const std::vector<double>& cur_poses,
        bool build_system,
        std::vector<std::int64_t>& coo_r,
        std::vector<std::int64_t>& coo_c,
        std::vector<double>& coo_v,
        std::vector<double>& g_vec,
        std::vector<double>& diag_H) -> double {

        double total_cost = 0.0;
        if (build_system) {
            coo_r.clear();
            coo_c.clear();
            coo_v.clear();
            g_vec.assign(dim, 0.0);
            diag_H.assign(dim, 0.0);
        }

        const double eps = 1e-7;
        const double inv_2eps = 0.5 / eps;

        for (std::size_t e = 0; e < n_edges; ++e) {
            const EdgeData& ed = edge_data[e];
            const double* Ti = cur_poses.data() + static_cast<std::size_t>(ed.i) * 16;
            const double* Tj = cur_poses.data() + static_cast<std::size_t>(ed.j) * 16;

            double Ti_inv[16]{};
            pose_inverse(Ti, Ti_inv, is_sim3);

            double T_rel[16]{};
            mat4_mul(Ti_inv, Tj, T_rel);

            double E0[16]{};
            mat4_mul(ed.Z_inv, T_rel, E0);

            double r0[7]{};
            pose_log(E0, r0, is_sim3);

            double ew[7]{};
            double r_sq = 0.0;
            for (std::size_t a = 0; a < dof; ++a) {
                double s = 0.0;
                for (std::size_t b = 0; b < dof; ++b) {
                    s += ed.L_T[a * dof + b] * r0[b];
                }
                ew[a] = s;
                r_sq += s * s;
            }

            total_cost += 0.5 * opts.f_scale * opts.f_scale *
                          slimcv::optimize::robust_rho(r_sq, opts.loss, opts.f_scale);

            if (!build_system) {
                continue;
            }

            const int bi = free_map[static_cast<std::size_t>(ed.i)];
            const int bj = free_map[static_cast<std::size_t>(ed.j)];
            if (bi < 0 && bj < 0) {
                continue;
            }

            const double w_e = slimcv::optimize::robust_weight(r_sq, opts.loss, opts.f_scale);
            if (!(w_e > 0.0)) {
                continue;
            }

            // Compute weighted Jacobians Jw_i (dof x dof) and Jw_j (dof x dof)
            // using central finite differences on local tangent perturbation T * exp(delta).
            double Jw_i[49]{};
            double Jw_j[49]{};

            if (bi >= 0) {
                for (std::size_t k = 0; k < dof; ++k) {
                    double xi_p[7]{};
                    xi_p[k] = eps;
                    double exp_p[16]{}, exp_m[16]{};
                    pose_exp(xi_p, exp_p, is_sim3);
                    pose_inverse(exp_p, exp_m, is_sim3); // exp(-eps * e_k)

                    double Ti_p[16]{}, Ti_m[16]{}, Ti_p_inv[16]{}, Ti_m_inv[16]{};
                    mat4_mul(Ti, exp_p, Ti_p);
                    mat4_mul(Ti, exp_m, Ti_m);
                    pose_inverse(Ti_p, Ti_p_inv, is_sim3);
                    pose_inverse(Ti_m, Ti_m_inv, is_sim3);

                    double rel_p[16]{}, rel_m[16]{}, Ep[16]{}, Em[16]{};
                    mat4_mul(Ti_p_inv, Tj, rel_p);
                    mat4_mul(Ti_m_inv, Tj, rel_m);
                    mat4_mul(ed.Z_inv, rel_p, Ep);
                    mat4_mul(ed.Z_inv, rel_m, Em);

                    double rp[7]{}, rm[7]{};
                    pose_log(Ep, rp, is_sim3);
                    pose_log(Em, rm, is_sim3);

                    double dr[7]{};
                    for (std::size_t b = 0; b < dof; ++b) {
                        dr[b] = (rp[b] - rm[b]) * inv_2eps;
                    }
                    for (std::size_t a = 0; a < dof; ++a) {
                        double s = 0.0;
                        for (std::size_t b = 0; b < dof; ++b) {
                            s += ed.L_T[a * dof + b] * dr[b];
                        }
                        Jw_i[a * dof + k] = s;
                    }
                }
            }

            if (bj >= 0) {
                for (std::size_t k = 0; k < dof; ++k) {
                    double xi_p[7]{};
                    xi_p[k] = eps;
                    double exp_p[16]{}, exp_m[16]{};
                    pose_exp(xi_p, exp_p, is_sim3);
                    pose_inverse(exp_p, exp_m, is_sim3);

                    double Ep[16]{}, Em[16]{};
                    mat4_mul(E0, exp_p, Ep);
                    mat4_mul(E0, exp_m, Em);

                    double rp[7]{}, rm[7]{};
                    pose_log(Ep, rp, is_sim3);
                    pose_log(Em, rm, is_sim3);

                    double dr[7]{};
                    for (std::size_t b = 0; b < dof; ++b) {
                        dr[b] = (rp[b] - rm[b]) * inv_2eps;
                    }
                    for (std::size_t a = 0; a < dof; ++a) {
                        double s = 0.0;
                        for (std::size_t b = 0; b < dof; ++b) {
                            s += ed.L_T[a * dof + b] * dr[b];
                        }
                        Jw_j[a * dof + k] = s;
                    }
                }
            }

            auto emit_block = [&](int r_blk, int c_blk, const double* A_mat, const double* B_mat) {
                const std::int64_t r0_idx = static_cast<std::int64_t>(r_blk) * static_cast<std::int64_t>(dof);
                const std::int64_t c0_idx = static_cast<std::int64_t>(c_blk) * static_cast<std::int64_t>(dof);
                for (std::size_t r = 0; r < dof; ++r) {
                    for (std::size_t c = 0; c < dof; ++c) {
                        double val = 0.0;
                        for (std::size_t a = 0; a < dof; ++a) {
                            val += A_mat[a * dof + r] * B_mat[a * dof + c];
                        }
                        val *= w_e;
                        if (val != 0.0) {
                            coo_r.push_back(r0_idx + static_cast<std::int64_t>(r));
                            coo_c.push_back(c0_idx + static_cast<std::int64_t>(c));
                            coo_v.push_back(val);
                            if (r_blk == c_blk && r == c) {
                                diag_H[static_cast<std::size_t>(r0_idx) + r] += val;
                            }
                        }
                    }
                }
            };

            auto accum_grad = [&](int blk, const double* Jw) {
                const std::size_t base = static_cast<std::size_t>(blk) * dof;
                for (std::size_t r = 0; r < dof; ++r) {
                    double s = 0.0;
                    for (std::size_t a = 0; a < dof; ++a) {
                        s += Jw[a * dof + r] * ew[a];
                    }
                    g_vec[base + r] += w_e * s;
                }
            };

            if (bi >= 0 && bj >= 0 && bi == bj) {
                double Jw_sum[49]{};
                for (std::size_t idx = 0; idx < dof * dof; ++idx) {
                    Jw_sum[idx] = Jw_i[idx] + Jw_j[idx];
                }
                emit_block(bi, bi, Jw_sum, Jw_sum);
                accum_grad(bi, Jw_sum);
            } else {
                if (bi >= 0) {
                    emit_block(bi, bi, Jw_i, Jw_i);
                    accum_grad(bi, Jw_i);
                }
                if (bj >= 0) {
                    emit_block(bj, bj, Jw_j, Jw_j);
                    accum_grad(bj, Jw_j);
                }
                if (bi >= 0 && bj >= 0) {
                    emit_block(bi, bj, Jw_i, Jw_j);
                    emit_block(bj, bi, Jw_j, Jw_i);
                }
            }
        }
        return total_cost;
    };

    std::vector<std::int64_t> coo_r, coo_c;
    std::vector<double> coo_v, g_vec, diag_H;

    double cur_cost = eval_cost_and_system(poses, dim > 0, coo_r, coo_c, coo_v, g_vec, diag_H);
    const double initial_cost = cur_cost;

    PoseGraphResult result;
    result.initial_cost = initial_cost;

    if (dim == 0 || n_edges == 0) {
        result.poses = std::move(poses);
        result.scales.resize(n_nodes);
        for (std::size_t k = 0; k < n_nodes; ++k) {
            result.scales[k] = Sim3Pose::from_mat4(result.poses.data() + k * 16, is_sim3).s;
        }
        result.final_cost = cur_cost;
        result.iterations = 0;
        result.converged = true;
        return result;
    }

    auto norm_inf = [](const std::vector<double>& v) noexcept {
        double m = 0.0;
        for (double x : v) {
            m = std::max(m, std::abs(x));
        }
        return m;
    };

    double lambda = opts.init_lambda;
    double nu = 2.0;
    bool converged = (norm_inf(g_vec) <= opts.tol);
    std::size_t iters_done = 0;

    std::vector<double> rhs(dim);
    std::vector<double> cand_poses(poses.size());

    for (std::size_t iter = 0; iter < opts.max_iters && !converged; ++iter) {
        iters_done = iter + 1;
        bool step_accepted = false;

        for (int trial = 0; trial < 12; ++trial) {
            std::vector<std::int64_t> tr_r = coo_r;
            std::vector<std::int64_t> tr_c = coo_c;
            std::vector<double> tr_v = coo_v;
            std::vector<double> damp_diag(dim);
            for (std::size_t k = 0; k < dim; ++k) {
                const double dval = lambda * std::max(diag_H[k], 1.0) + 1e-12;
                damp_diag[k] = dval;
                tr_r.push_back(static_cast<std::int64_t>(k));
                tr_c.push_back(static_cast<std::int64_t>(k));
                tr_v.push_back(dval);
                rhs[k] = -g_vec[k];
            }

            const slimcv::sparse::CsrMatrix H_damped =
                slimcv::sparse::build_csr_from_coo(dim, dim, tr_r, tr_c, tr_v);

            std::vector<double> delta;
            bool solved = false;
            try {
                slimcv::sparse::SparseCholesky chol(H_damped, true);
                delta = chol.solve(rhs);
                solved = all_finite(delta.data(), delta.size());
            } catch (const std::exception&) {
                solved = false;
            }
            if (!solved) {
                const auto cg_res = slimcv::sparse::pcg_solve(
                    H_damped, rhs, std::max<std::size_t>(200, 4 * dim), 1e-10,
                    slimcv::sparse::Preconditioner::jacobi);
                delta = cg_res.x;
                solved = all_finite(delta.data(), delta.size());
            }

            if (!solved) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            const double delta_max = norm_inf(delta);
            if (delta_max <= opts.tol) {
                converged = true;
                step_accepted = true;
                break;
            }

            // Update candidate poses on manifold
            cand_poses = poses;
            for (std::size_t f = 0; f < n_free; ++f) {
                const std::size_t node_idx = free_nodes[f];
                double d_mat[16]{};
                pose_exp(delta.data() + f * dof, d_mat, is_sim3);
                double* T_node = cand_poses.data() + node_idx * 16;
                double T_new[16]{};
                mat4_mul(T_node, d_mat, T_new);
                reorthogonalize_pose(T_new, is_sim3);
                std::copy_n(T_new, 16, T_node);
            }

            std::vector<std::int64_t> dummy_r, dummy_c;
            std::vector<double> dummy_v, dummy_g, dummy_d;
            const double cand_cost = eval_cost_and_system(
                cand_poses, false, dummy_r, dummy_c, dummy_v, dummy_g, dummy_d);

            double pred_red = 0.0;
            for (std::size_t k = 0; k < dim; ++k) {
                pred_red += 0.5 * delta[k] * (damp_diag[k] * delta[k] - g_vec[k]);
            }

            if (cand_cost < cur_cost && std::isfinite(cand_cost) && pred_red > 0.0) {
                const double prev_cost = cur_cost;
                poses.swap(cand_poses);
                cur_cost = eval_cost_and_system(poses, true, coo_r, coo_c, coo_v, g_vec, diag_H);

                const double rho_gain = (prev_cost - cand_cost) / pred_red;
                const double t_factor = 2.0 * rho_gain - 1.0;
                lambda *= std::max(1.0 / 3.0, 1.0 - t_factor * t_factor * t_factor);
                lambda = std::max(lambda, 1e-12);
                nu = 2.0;

                if (norm_inf(g_vec) <= opts.tol ||
                    std::abs(prev_cost - cur_cost) <= opts.tol * (1.0 + prev_cost)) {
                    converged = true;
                }
                step_accepted = true;
                break;
            } else {
                lambda *= nu;
                nu *= 2.0;
                if (lambda > 1e16) {
                    break;
                }
            }
        }

        if (!step_accepted || lambda > 1e16) {
            break;
        }
    }

    result.poses = std::move(poses);
    result.scales.resize(n_nodes);
    for (std::size_t k = 0; k < n_nodes; ++k) {
        result.scales[k] = Sim3Pose::from_mat4(result.poses.data() + k * 16, is_sim3).s;
    }
    result.final_cost = cur_cost;
    result.iterations = iters_done;
    result.converged = converged || (cur_cost <= 1e-12);
    return result;
}

}  // namespace slimcv::calib3d
