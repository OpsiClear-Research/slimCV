#include "slimcv/stitch_panorama.hpp"

#include "execution.hpp"
#include "slimcv/akaze.hpp"
#include "slimcv/ecc.hpp"
#include "slimcv/hdr_enhance.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/maxflow.hpp"
#include "slimcv/optimize.hpp"
#include "slimcv/phase_cross_correlation.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/usac.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
}

inline void mat3_vec(const double A[9], const double v[3], double out[3]) noexcept {
    out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

inline void mat3_transpose(const double A[9], double At[9]) noexcept {
    At[0] = A[0]; At[1] = A[3]; At[2] = A[6];
    At[3] = A[1]; At[4] = A[4]; At[5] = A[7];
    At[6] = A[2]; At[7] = A[5]; At[8] = A[8];
}

struct ImageFeatures {
    std::vector<double> xy; // 2 * n: (x, y) = (col, row)
    std::vector<std::uint64_t> desc_words; // n * words_per_desc
    std::size_t count = 0;
    std::size_t words_per_desc = 0;
};

ImageFeatures extract_akaze_features(const double* gray_norm, std::size_t h, std::size_t w) {
    AkazeOptions opt;
    opt.threshold = 0.0005;
    opt.n_octaves = 4;
    opt.n_sublevels = 4;
    AkazeResult res = akaze_detect_and_compute(gray_norm, h, w, PixelType::float64, opt);
    if (res.count < 32) {
        opt.threshold = 0.00005;
        res = akaze_detect_and_compute(gray_norm, h, w, PixelType::float64, opt);
    }

    const std::size_t n = std::min<std::size_t>(res.count, 800);
    const std::size_t dbytes = res.descriptor_bytes;
    const std::size_t words = (dbytes + 7) / 8;

    ImageFeatures feat;
    feat.count = n;
    feat.words_per_desc = words;
    feat.xy.resize(2 * n);
    feat.desc_words.assign(n * words, 0ULL);

    for (std::size_t i = 0; i < n; ++i) {
        // AKAZE keypoints are stored as (row, col); convert to (x, y).
        feat.xy[2 * i + 0] = res.keypoints[2 * i + 1];
        feat.xy[2 * i + 1] = res.keypoints[2 * i + 0];
        if (dbytes > 0) {
            std::memcpy(feat.desc_words.data() + i * words,
                        res.descriptors.data() + i * dbytes,
                        dbytes);
        }
    }
    return feat;
}

inline unsigned hamming_dist_words(const std::uint64_t* a, const std::uint64_t* b, std::size_t words) noexcept {
    unsigned dist = 0;
    for (std::size_t k = 0; k < words; ++k) {
        dist += static_cast<unsigned>(std::popcount(a[k] ^ b[k]));
    }
    return dist;
}

std::vector<std::pair<std::size_t, std::size_t>> match_features(
    const ImageFeatures& f1, const ImageFeatures& f2, double ratio_thresh, bool cross_check) {
    std::vector<std::pair<std::size_t, std::size_t>> matches;
    if (f1.count < 2 || f2.count < 2 || f1.words_per_desc == 0 || f1.words_per_desc != f2.words_per_desc) {
        return matches;
    }
    const std::size_t words = f1.words_per_desc;
    const unsigned max_dist = static_cast<unsigned>(words * 64 * 0.40);

    std::vector<std::intptr_t> best_1to2(f1.count, -1);
    for (std::size_t i = 0; i < f1.count; ++i) {
        const std::uint64_t* d1 = f1.desc_words.data() + i * words;
        unsigned best_d = std::numeric_limits<unsigned>::max();
        unsigned sec_d = std::numeric_limits<unsigned>::max();
        std::size_t best_j = 0;
        for (std::size_t j = 0; j < f2.count; ++j) {
            const unsigned d = hamming_dist_words(d1, f2.desc_words.data() + j * words, words);
            if (d < best_d) {
                sec_d = best_d;
                best_d = d;
                best_j = j;
            } else if (d < sec_d) {
                sec_d = d;
            }
        }
        if (best_d <= max_dist &&
            static_cast<double>(best_d) <= ratio_thresh * static_cast<double>(sec_d)) {
            best_1to2[i] = static_cast<std::intptr_t>(best_j);
        }
    }

    if (!cross_check) {
        for (std::size_t i = 0; i < f1.count; ++i) {
            if (best_1to2[i] >= 0) {
                matches.emplace_back(i, static_cast<std::size_t>(best_1to2[i]));
            }
        }
        return matches;
    }

    std::vector<std::intptr_t> best_2to1(f2.count, -1);
    for (std::size_t j = 0; j < f2.count; ++j) {
        const std::uint64_t* d2 = f2.desc_words.data() + j * words;
        unsigned best_d = std::numeric_limits<unsigned>::max();
        std::size_t best_i = 0;
        for (std::size_t i = 0; i < f1.count; ++i) {
            const unsigned d = hamming_dist_words(d2, f1.desc_words.data() + i * words, words);
            if (d < best_d) {
                best_d = d;
                best_i = i;
            }
        }
        best_2to1[j] = static_cast<std::intptr_t>(best_i);
    }

    for (std::size_t i = 0; i < f1.count; ++i) {
        const std::intptr_t j = best_1to2[i];
        if (j >= 0 && best_2to1[static_cast<std::size_t>(j)] == static_cast<std::intptr_t>(i)) {
            matches.emplace_back(i, static_cast<std::size_t>(j));
        }
    }
    return matches;
}

bool is_homography_reasonable(const double H[9], std::size_t h_src, std::size_t w_src,
                              std::size_t h_dst, std::size_t w_dst) noexcept {
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(H[i])) {
            return false;
        }
    }
    double det_h = 0.0;
    if (!slimcv::linalg::det(H, 3, det_h) || std::abs(det_h) < 1e-9) {
        return false;
    }
    const double cx[4] = {0.0, static_cast<double>(w_src - 1), static_cast<double>(w_src - 1), 0.0};
    const double cy[4] = {0.0, 0.0, static_cast<double>(h_src - 1), static_cast<double>(h_src - 1)};
    double tx[4]{}, ty[4]{};
    const double max_coord = 8.0 * static_cast<double>(std::max({h_src, w_src, h_dst, w_dst}));
    for (int k = 0; k < 4; ++k) {
        const double z = H[6] * cx[k] + H[7] * cy[k] + H[8];
        if (std::abs(z) < 1e-6) {
            return false;
        }
        tx[k] = (H[0] * cx[k] + H[1] * cy[k] + H[2]) / z;
        ty[k] = (H[3] * cx[k] + H[4] * cy[k] + H[5]) / z;
        if (!std::isfinite(tx[k]) || !std::isfinite(ty[k]) ||
            std::abs(tx[k]) > max_coord || std::abs(ty[k]) > max_coord) {
            return false;
        }
    }
    // Check signed area preservation (orientation consistency)
    double area = 0.0;
    for (int k = 0; k < 4; ++k) {
        const int nk = (k + 1) & 3;
        area += tx[k] * ty[nk] - tx[nk] * ty[k];
    }
    if (area <= 1.0) {
        return false;
    }
    return true;
}

double compute_homography_ncc(
    const double* tmpl, std::size_t th, std::size_t tw,
    const double* in_img, std::size_t ih, std::size_t iw,
    const double H[9]) noexcept {
    // Evaluate zero-mean normalized cross-correlation over a subsampled grid.
    const std::size_t step_y = std::max<std::size_t>(1, th / 48);
    const std::size_t step_x = std::max<std::size_t>(1, tw / 48);
    std::vector<double> a, b;
    a.reserve(2500);
    b.reserve(2500);
    for (std::size_t y = 0; y < th; y += step_y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < tw; x += step_x) {
            const double xd = static_cast<double>(x);
            const double z = H[6] * xd + H[7] * yd + H[8];
            if (std::abs(z) < 1e-6) continue;
            const double xp = (H[0] * xd + H[1] * yd + H[2]) / z;
            const double yp = (H[3] * xd + H[4] * yd + H[5]) / z;
            if (xp < 0.0 || xp > static_cast<double>(iw - 1) ||
                yp < 0.0 || yp > static_cast<double>(ih - 1)) {
                continue;
            }
            const std::size_t x0 = static_cast<std::size_t>(xp);
            const std::size_t y0 = static_cast<std::size_t>(yp);
            const std::size_t x1 = std::min(x0 + 1, iw - 1);
            const std::size_t y1 = std::min(y0 + 1, ih - 1);
            const double fx = xp - static_cast<double>(x0);
            const double fy = yp - static_cast<double>(y0);
            const double v =
                (1.0 - fy) * ((1.0 - fx) * in_img[y0 * iw + x0] + fx * in_img[y0 * iw + x1]) +
                fy * ((1.0 - fx) * in_img[y1 * iw + x0] + fx * in_img[y1 * iw + x1]);
            a.push_back(tmpl[y * tw + x]);
            b.push_back(v);
        }
    }
    if (a.size() < 25) return -1.0;
    double ma = 0.0, mb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= static_cast<double>(a.size());
    mb /= static_cast<double>(b.size());
    double num = 0.0, da = 0.0, db = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = a[i] - ma;
        const double vb = b[i] - mb;
        num += va * vb;
        da += va * va;
        db += vb * vb;
    }
    const double den = std::sqrt(da * db);
    return (den > 1e-12) ? (num / den) : -1.0;
}

struct PairwiseAlignment {
    std::size_t i = 0;
    std::size_t j = 0;
    std::array<double, 9> H_ij{}; // maps image i -> image j
    std::array<double, 9> R_ji{}; // rotation mapping camera i ray -> camera j ray
    std::vector<double> pts_i;    // 2 * m
    std::vector<double> pts_j;    // 2 * m
    double weight = 0.0;
    bool valid = false;
};

void project_to_so3(const double M[9], double R_out[9]) {
    double det_m = 0.0;
    if (!slimcv::linalg::det(M, 3, det_m) || std::abs(det_m) < 1e-12) {
        R_out[0] = 1.0; R_out[1] = 0.0; R_out[2] = 0.0;
        R_out[3] = 0.0; R_out[4] = 1.0; R_out[5] = 0.0;
        R_out[6] = 0.0; R_out[7] = 0.0; R_out[8] = 1.0;
        return;
    }
    const double scale = std::cbrt(det_m);
    double Ms[9];
    for (int i = 0; i < 9; ++i) {
        Ms[i] = M[i] / scale;
    }
    double U[9], S[3], Vt[9];
    if (!slimcv::linalg::svd(Ms, 3, 3, U, S, Vt, true)) {
        R_out[0] = 1.0; R_out[1] = 0.0; R_out[2] = 0.0;
        R_out[3] = 0.0; R_out[4] = 1.0; R_out[5] = 0.0;
        R_out[6] = 0.0; R_out[7] = 0.0; R_out[8] = 1.0;
        return;
    }
    mat3_mul(U, Vt, R_out);
    double det_r = 0.0;
    slimcv::linalg::det(R_out, 3, det_r);
    if (det_r < 0.0) {
        U[2] = -U[2]; U[5] = -U[5]; U[8] = -U[8];
        mat3_mul(U, Vt, R_out);
    }
}

void extract_relative_rotation(
    const double H_ij[9],
    double f,
    double cx_i, double cy_i,
    double cx_j, double cy_j,
    double R_ji[9]) {
    // R_ji ~ K_j^{-1} * H_ij * K_i
    const double inv_f = 1.0 / f;
    const double K_i[9] = {f, 0.0, cx_i, 0.0, f, cy_i, 0.0, 0.0, 1.0};
    const double K_j_inv[9] = {inv_f, 0.0, -cx_j * inv_f, 0.0, inv_f, -cy_j * inv_f, 0.0, 0.0, 1.0};
    double tmp[9], M[9];
    mat3_mul(H_ij, K_i, tmp);
    mat3_mul(K_j_inv, tmp, M);
    project_to_so3(M, R_ji);
}

void run_rotation_ba(
    std::size_t n_cams,
    std::size_t ref_cam,
    double focal,
    const std::vector<double>& cx,
    const std::vector<double>& cy,
    const std::vector<PairwiseAlignment>& pairs,
    std::vector<std::array<double, 9>>& R_cams) {
    if (n_cams <= 1 || pairs.empty()) {
        return;
    }
    const std::size_t free_cams = n_cams - 1;
    const std::size_t dim = free_cams * 3;
    auto cam_slot = [ref_cam](std::size_t c) -> std::size_t {
        return (c < ref_cam) ? c : (c - 1);
    };

    // Precompute unit rays in camera frames for every correspondence.
    struct RayPairObs {
        std::size_t ci = 0;
        std::size_t cj = 0;
        std::array<double, 3> ray_i{};
        double uj = 0.0;
        double vj = 0.0;
    };
    std::vector<RayPairObs> obs_list;
    for (const auto& pr : pairs) {
        if (!pr.valid) continue;
        const std::size_t m = pr.pts_i.size() / 2;
        for (std::size_t k = 0; k < m; ++k) {
            const double xi = (pr.pts_i[2 * k + 0] - cx[pr.i]) / focal;
            const double yi = (pr.pts_i[2 * k + 1] - cy[pr.i]) / focal;
            const double ni = std::sqrt(xi * xi + yi * yi + 1.0);
            const double xj = (pr.pts_j[2 * k + 0] - cx[pr.j]) / focal;
            const double yj = (pr.pts_j[2 * k + 1] - cy[pr.j]) / focal;
            const double nj = std::sqrt(xj * xj + yj * yj + 1.0);
            obs_list.push_back({pr.i, pr.j, {xi / ni, yi / ni, 1.0 / ni},
                                pr.pts_j[2 * k + 0], pr.pts_j[2 * k + 1]});
            obs_list.push_back({pr.j, pr.i, {xj / nj, yj / nj, 1.0 / nj},
                                pr.pts_i[2 * k + 0], pr.pts_i[2 * k + 1]});
        }
    }
    if (obs_list.empty()) {
        return;
    }

    constexpr double kHuberScale = 2.0;
    auto eval_cost = [&](const std::vector<std::array<double, 9>>& Rs, double& cost_out) -> bool {
        double s = 0.0;
        const double s2 = kHuberScale * kHuberScale;
        for (const auto& ob : obs_list) {
            double RiT[9], R_ji[9], r[3];
            mat3_transpose(Rs[ob.ci].data(), RiT);
            mat3_mul(Rs[ob.cj].data(), RiT, R_ji);
            mat3_vec(R_ji, ob.ray_i.data(), r);
            if (!(r[2] > 1e-6)) {
                return false;
            }
            const double eu = focal * (r[0] / r[2]) + cx[ob.cj] - ob.uj;
            const double ev = focal * (r[1] / r[2]) + cy[ob.cj] - ob.vj;
            const double r2 = eu * eu + ev * ev;
            s += 0.5 * s2 * slimcv::optimize::robust_rho(r2, slimcv::optimize::RobustLoss::huber, kHuberScale);
        }
        cost_out = s;
        return std::isfinite(cost_out);
    };

    double cost = 0.0;
    if (!eval_cost(R_cams, cost)) {
        return;
    }

    double lambda = 1e-3;
    std::vector<double> H_mat(dim * dim);
    std::vector<double> g_vec(dim);
    std::vector<double> delta(dim);
    std::vector<std::array<double, 9>> R_cand(n_cams);

    for (int iter = 0; iter < 30; ++iter) {
        std::fill(H_mat.begin(), H_mat.end(), 0.0);
        std::fill(g_vec.begin(), g_vec.end(), 0.0);

        for (const auto& ob : obs_list) {
            double RiT[9], R_ji[9], r[3];
            mat3_transpose(R_cams[ob.ci].data(), RiT);
            mat3_mul(R_cams[ob.cj].data(), RiT, R_ji);
            mat3_vec(R_ji, ob.ray_i.data(), r);
            if (!(r[2] > 1e-6)) continue;

            const double inv_z = 1.0 / r[2];
            const double inv_z2 = inv_z * inv_z;
            const double eu = focal * (r[0] * inv_z) + cx[ob.cj] - ob.uj;
            const double ev = focal * (r[1] * inv_z) + cy[ob.cj] - ob.vj;
            const double r2 = eu * eu + ev * ev;
            const double w = slimcv::optimize::robust_weight(r2, slimcv::optimize::RobustLoss::huber, kHuberScale);
            if (w <= 0.0) continue;

            const double j_proj[6] = {
                focal * inv_z, 0.0, -focal * r[0] * inv_z2,
                0.0, focal * inv_z, -focal * r[1] * inv_z2
            };

            // r_x_R = [r]_x * R_ji (dr / dw_i)
            const double r_hat[9] = {
                 0.0, -r[2],  r[1],
                 r[2],  0.0, -r[0],
                -r[1],  r[0],  0.0
            };
            double dr_dwi[9];
            mat3_mul(r_hat, R_ji, dr_dwi);
            // dr / dw_j = -[r]_x
            const double dr_dwj[9] = {
                 0.0,  r[2], -r[1],
                -r[2],  0.0,  r[0],
                 r[1], -r[0],  0.0
            };

            double Ji[6]{}, Jj[6]{};
            for (int c = 0; c < 3; ++c) {
                Ji[c]     = j_proj[0] * dr_dwi[c] + j_proj[1] * dr_dwi[3 + c] + j_proj[2] * dr_dwi[6 + c];
                Ji[3 + c] = j_proj[3] * dr_dwi[c] + j_proj[4] * dr_dwi[3 + c] + j_proj[5] * dr_dwi[6 + c];
                Jj[c]     = j_proj[0] * dr_dwj[c] + j_proj[1] * dr_dwj[3 + c] + j_proj[2] * dr_dwj[6 + c];
                Jj[3 + c] = j_proj[3] * dr_dwj[c] + j_proj[4] * dr_dwj[3 + c] + j_proj[5] * dr_dwj[6 + c];
            }

            const bool free_i = (ob.ci != ref_cam);
            const bool free_j = (ob.cj != ref_cam);
            if (free_i) {
                const std::size_t si = cam_slot(ob.ci) * 3;
                for (int a = 0; a < 3; ++a) {
                    g_vec[si + a] += w * (Ji[a] * eu + Ji[3 + a] * ev);
                    for (int b = 0; b < 3; ++b) {
                        H_mat[(si + a) * dim + (si + b)] += w * (Ji[a] * Ji[b] + Ji[3 + a] * Ji[3 + b]);
                    }
                }
            }
            if (free_j) {
                const std::size_t sj = cam_slot(ob.cj) * 3;
                for (int a = 0; a < 3; ++a) {
                    g_vec[sj + a] += w * (Jj[a] * eu + Jj[3 + a] * ev);
                    for (int b = 0; b < 3; ++b) {
                        H_mat[(sj + a) * dim + (sj + b)] += w * (Jj[a] * Jj[b] + Jj[3 + a] * Jj[3 + b]);
                    }
                }
            }
            if (free_i && free_j) {
                const std::size_t si = cam_slot(ob.ci) * 3;
                const std::size_t sj = cam_slot(ob.cj) * 3;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double v = w * (Ji[a] * Jj[b] + Ji[3 + a] * Jj[3 + b]);
                        H_mat[(si + a) * dim + (sj + b)] += v;
                        H_mat[(sj + b) * dim + (si + a)] += v;
                    }
                }
            }
        }

        double max_g = 0.0;
        for (double v : g_vec) {
            max_g = std::max(max_g, std::abs(v));
        }
        if (max_g <= 1e-8) {
            break;
        }

        bool accepted = false;
        for (int attempt = 0; attempt < 8 && lambda <= 1e12; ++attempt) {
            std::vector<double> A = H_mat;
            std::vector<double> rhs(dim);
            for (std::size_t k = 0; k < dim; ++k) {
                A[k * dim + k] += lambda * std::max(A[k * dim + k], 1e-6);
                rhs[k] = -g_vec[k];
            }
            if (!slimcv::linalg::solve(A.data(), dim, rhs.data(), 1, delta.data())) {
                lambda *= 10.0;
                continue;
            }
            double step_sq = 0.0;
            for (double d : delta) {
                step_sq += d * d;
            }
            for (std::size_t c = 0; c < n_cams; ++c) {
                if (c == ref_cam) {
                    R_cand[c] = R_cams[c];
                } else {
                    const std::size_t sc = cam_slot(c) * 3;
                    double dR[9];
                    slimcv::lie::so3_exp(delta.data() + sc, dR);
                    mat3_mul(dR, R_cams[c].data(), R_cand[c].data());
                }
            }
            double cost_cand = 0.0;
            if (eval_cost(R_cand, cost_cand) && cost_cand < cost) {
                R_cams.swap(R_cand);
                const bool small_step = (step_sq <= 1e-16) || ((cost - cost_cand) <= 1e-9 * std::max(1.0, cost));
                cost = cost_cand;
                lambda = std::max(1e-9, lambda * 0.3);
                accepted = true;
                if (small_step) {
                    return;
                }
                break;
            }
            lambda *= 5.0;
        }
        if (!accepted) {
            break;
        }
    }
}

bool project_point_to_canvas(
    double x, double y,
    double f, double cx_i, double cy_i,
    const double R_iT[9],
    const double H_iref[9],
    PanoramaProjection proj,
    double& out_x, double& out_y) noexcept {
    if (proj == PanoramaProjection::planar) {
        const double z = H_iref[6] * x + H_iref[7] * y + H_iref[8];
        if (z <= 1e-6) {
            return false;
        }
        out_x = (H_iref[0] * x + H_iref[1] * y + H_iref[2]) / z;
        out_y = (H_iref[3] * x + H_iref[4] * y + H_iref[5]) / z;
        return std::isfinite(out_x) && std::isfinite(out_y);
    }
    const double ray_i[3] = {x - cx_i, y - cy_i, f};
    double ray_w[3];
    mat3_vec(R_iT, ray_i, ray_w);
    if (proj == PanoramaProjection::cylindrical) {
        const double hyp = std::hypot(ray_w[0], ray_w[2]);
        if (hyp < 1e-9) {
            return false;
        }
        const double theta = std::atan2(ray_w[0], ray_w[2]);
        const double h = ray_w[1] / hyp;
        out_x = f * theta;
        out_y = f * h;
        return std::isfinite(out_x) && std::isfinite(out_y);
    }
    const double n = std::sqrt(ray_w[0] * ray_w[0] + ray_w[1] * ray_w[1] + ray_w[2] * ray_w[2]);
    if (n < 1e-9) {
        return false;
    }
    const double ux = ray_w[0] / n;
    const double uy = std::clamp(ray_w[1] / n, -1.0, 1.0);
    const double uz = ray_w[2] / n;
    out_x = f * std::atan2(ux, uz);
    out_y = f * std::asin(uy);
    return std::isfinite(out_x) && std::isfinite(out_y);
}

void build_canvas_inverse_map(
    std::size_t out_h, std::size_t out_w,
    double min_x, double min_y,
    std::size_t src_h, std::size_t src_w,
    double f, double cx_i, double cy_i,
    const double R_i[9],
    const double H_ref_to_i[9],
    PanoramaProjection proj,
    std::vector<double>& map_y,
    std::vector<double>& map_x,
    std::vector<std::uint8_t>& valid) {
    const std::size_t n = out_h * out_w;
    map_y.resize(n);
    map_x.resize(n);
    valid.assign(n, 0);

    const double max_sx = static_cast<double>(src_w - 1);
    const double max_sy = static_cast<double>(src_h - 1);
    const double inv_f = 1.0 / f;

    const int workers = std::min<int>(slimcv::get_num_threads(), static_cast<int>(std::max<std::size_t>(1, out_h)));
    detail::partition(out_h, workers, [&](std::size_t y_beg, std::size_t y_end, std::size_t) {
        for (std::size_t y = y_beg; y < y_end; ++y) {
            const double Y = static_cast<double>(y) + min_y;
            for (std::size_t x = 0; x < out_w; ++x) {
                const double X = static_cast<double>(x) + min_x;
                const std::size_t idx = y * out_w + x;

                double sx = -1e9;
                double sy = -1e9;
                bool ok = false;

                if (proj == PanoramaProjection::planar) {
                    const double z = H_ref_to_i[6] * X + H_ref_to_i[7] * Y + H_ref_to_i[8];
                    if (z > 1e-6) {
                        sx = (H_ref_to_i[0] * X + H_ref_to_i[1] * Y + H_ref_to_i[2]) / z;
                        sy = (H_ref_to_i[3] * X + H_ref_to_i[4] * Y + H_ref_to_i[5]) / z;
                        ok = std::isfinite(sx) && std::isfinite(sy) &&
                             sx >= 0.0 && sx <= max_sx && sy >= 0.0 && sy <= max_sy;
                    }
                } else if (proj == PanoramaProjection::cylindrical) {
                    const double theta = X * inv_f;
                    const double h = Y * inv_f;
                    const double rw[3] = {std::sin(theta), h, std::cos(theta)};
                    double ri[3];
                    mat3_vec(R_i, rw, ri);
                    if (ri[2] > 1e-6) {
                        sx = f * (ri[0] / ri[2]) + cx_i;
                        sy = f * (ri[1] / ri[2]) + cy_i;
                        ok = std::isfinite(sx) && std::isfinite(sy) &&
                             sx >= 0.0 && sx <= max_sx && sy >= 0.0 && sy <= max_sy;
                    }
                } else {
                    const double theta = X * inv_f;
                    const double phi = Y * inv_f;
                    const double cos_p = std::cos(phi);
                    if (cos_p > 1e-6) {
                        const double rw[3] = {cos_p * std::sin(theta), std::sin(phi), cos_p * std::cos(theta)};
                        double ri[3];
                        mat3_vec(R_i, rw, ri);
                        if (ri[2] > 1e-6) {
                            sx = f * (ri[0] / ri[2]) + cx_i;
                            sy = f * (ri[1] / ri[2]) + cy_i;
                            ok = std::isfinite(sx) && std::isfinite(sy) &&
                                 sx >= 0.0 && sx <= max_sx && sy >= 0.0 && sy <= max_sy;
                        }
                    }
                }

                if (ok) {
                    map_x[idx] = sx;
                    map_y[idx] = sy;
                    valid[idx] = 1;
                } else {
                    map_x[idx] = -1e9;
                    map_y[idx] = -1e9;
                }
            }
        }
    });
}

void compute_gain_compensation(
    std::vector<std::vector<double>>& warped,
    const std::vector<std::vector<std::uint8_t>>& valids,
    std::size_t n_pix,
    std::size_t channels,
    double range_scale) {
    const std::size_t N = warped.size();
    if (N < 2) return;

    const double inv_scale = 1.0 / std::max(range_scale, 1e-6);
    const double sigma_n = 0.04; // ~10 / 255 in normalized [0, 1] scale
    const double sigma_g = 0.1;
    const double inv_sn2 = 1.0 / (sigma_n * sigma_n);
    const double inv_sg2 = 1.0 / (sigma_g * sigma_g);

    std::vector<double> A(N * N, 0.0);
    std::vector<double> b(N, 0.0);
    for (std::size_t k = 0; k < N; ++k) {
        A[k * N + k] = 1e-6;
        b[k] = 1e-6;
    }

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i + 1; j < N; ++j) {
            std::size_t count = 0;
            double sum_i = 0.0;
            double sum_j = 0.0;
            const double* pi = warped[i].data();
            const double* pj = warped[j].data();
            const std::uint8_t* vi = valids[i].data();
            const std::uint8_t* vj = valids[j].data();

            for (std::size_t p = 0; p < n_pix; ++p) {
                if (vi[p] && vj[p]) {
                    double mi = 0.0, mj = 0.0;
                    for (std::size_t c = 0; c < channels; ++c) {
                        mi += pi[p * channels + c];
                        mj += pj[p * channels + c];
                    }
                    sum_i += (mi / static_cast<double>(channels)) * inv_scale;
                    sum_j += (mj / static_cast<double>(channels)) * inv_scale;
                    ++count;
                }
            }
            if (count < 16) continue;

            const double mean_i = sum_i / static_cast<double>(count);
            const double mean_j = sum_j / static_cast<double>(count);
            const double n_d = static_cast<double>(count);

            const double w_n = n_d * inv_sn2;
            const double w_g = n_d * inv_sg2;
            A[i * N + i] += w_n * mean_i * mean_i + w_g;
            A[j * N + j] += w_n * mean_j * mean_j + w_g;
            A[i * N + j] -= w_n * mean_i * mean_j;
            A[j * N + i] -= w_n * mean_i * mean_j;
            b[i] += w_g;
            b[j] += w_g;
        }
    }

    std::vector<double> gains(N, 1.0);
    if (slimcv::linalg::solve(A.data(), N, b.data(), 1, gains.data())) {
        for (std::size_t i = 0; i < N; ++i) {
            if (!std::isfinite(gains[i])) {
                gains[i] = 1.0;
            }
            const double g = std::clamp(gains[i], 0.25, 4.0);
            if (std::abs(g - 1.0) > 1e-12) {
                for (std::size_t p = 0; p < n_pix; ++p) {
                    if (valids[i][p]) {
                        for (std::size_t c = 0; c < channels; ++c) {
                            warped[i][p * channels + c] *= g;
                        }
                    }
                }
            }
        }
    }
}

void compute_seam_mask(
    const double* comp_img,
    const std::uint8_t* comp_valid,
    const double* next_img,
    const std::uint8_t* next_valid,
    std::size_t h,
    std::size_t w,
    std::size_t channels,
    double range_scale,
    PanoramaSeamMethod method,
    std::vector<double>& mask_out) {
    const std::size_t n_pix = h * w;
    mask_out.assign(n_pix, 0.0);

    std::size_t oy0 = h, oy1 = 0, ox0 = w, ox1 = 0;
    std::size_t overlap_count = 0;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t p = y * w + x;
            if (comp_valid[p] && next_valid[p]) {
                oy0 = std::min(oy0, y);
                oy1 = std::max(oy1, y + 1);
                ox0 = std::min(ox0, x);
                ox1 = std::max(ox1, x + 1);
                ++overlap_count;
            } else if (next_valid[p]) {
                mask_out[p] = 1.0;
            }
        }
    }

    if (overlap_count == 0) {
        return;
    }

    if (method == PanoramaSeamMethod::voronoi) {
        double cx1 = 0.0, cy1 = 0.0, c1 = 0.0;
        double cx2 = 0.0, cy2 = 0.0, c2 = 0.0;
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t p = y * w + x;
                if (comp_valid[p] && !next_valid[p]) {
                    cx1 += static_cast<double>(x);
                    cy1 += static_cast<double>(y);
                    c1 += 1.0;
                } else if (next_valid[p] && !comp_valid[p]) {
                    cx2 += static_cast<double>(x);
                    cy2 += static_cast<double>(y);
                    c2 += 1.0;
                }
            }
        }
        if (c1 > 0.0 && c2 > 0.0) {
            cx1 /= c1; cy1 /= c1;
            cx2 /= c2; cy2 /= c2;
        } else {
            cx1 = static_cast<double>(ox0);
            cy1 = 0.5 * static_cast<double>(oy0 + oy1);
            cx2 = static_cast<double>(ox1);
            cy2 = cy1;
        }
        for (std::size_t y = oy0; y < oy1; ++y) {
            for (std::size_t x = ox0; x < ox1; ++x) {
                const std::size_t p = y * w + x;
                if (comp_valid[p] && next_valid[p]) {
                    const double d1 = (x - cx1) * (x - cx1) + (y - cy1) * (y - cy1);
                    const double d2 = (x - cx2) * (x - cx2) + (y - cy2) * (y - cy2);
                    mask_out[p] = (d2 < d1) ? 1.0 : 0.0;
                }
            }
        }
        return;
    }

    // Boykov-Kolmogorov min-cut seam on padded overlap bounding box.
    const std::size_t gy0 = (oy0 > 0) ? (oy0 - 1) : 0;
    const std::size_t gy1 = std::min(h, oy1 + 1);
    const std::size_t gx0 = (ox0 > 0) ? (ox0 - 1) : 0;
    const std::size_t gx1 = std::min(w, ox1 + 1);
    const std::size_t gh = gy1 - gy0;
    const std::size_t gw = gx1 - gx0;
    const std::size_t gn = gh * gw;

    constexpr double kInfCap = 1e9;
    constexpr double kBorderBias = 1e4;
    const double inv_scale = 1.0 / std::max(range_scale, 1e-6);

    std::vector<double> source_caps(gn, 0.0);
    std::vector<double> sink_caps(gn, 0.0);
    bool has_comp_only = false;
    bool has_next_only = false;

    auto pix_diff = [&](std::size_t p) -> double {
        double s = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            const double d = (comp_img[p * channels + c] - next_img[p * channels + c]) * inv_scale;
            s += d * d;
        }
        return std::sqrt(s / static_cast<double>(channels));
    };

    for (std::size_t ly = 0; ly < gh; ++ly) {
        const std::size_t y = gy0 + ly;
        for (std::size_t lx = 0; lx < gw; ++lx) {
            const std::size_t x = gx0 + lx;
            const std::size_t p = y * w + x;
            const std::size_t gp = ly * gw + lx;
            if (comp_valid[p] && !next_valid[p]) {
                source_caps[gp] = kInfCap;
                has_comp_only = true;
            } else if (next_valid[p] && !comp_valid[p]) {
                sink_caps[gp] = kInfCap;
                has_next_only = true;
            }
        }
    }

    if (!has_comp_only || !has_next_only) {
        for (std::size_t ly = 0; ly < gh; ++ly) {
            const std::size_t y = gy0 + ly;
            if (!has_comp_only) {
                const std::size_t p = y * w + gx0;
                if (comp_valid[p]) source_caps[ly * gw] = kInfCap;
            }
            if (!has_next_only) {
                const std::size_t p = y * w + (gx1 - 1);
                if (next_valid[p]) sink_caps[ly * gw + (gw - 1)] = kInfCap;
            }
        }
    }

    std::vector<double> right_caps(gh * (gw > 0 ? gw - 1 : 0), 0.0);
    std::vector<double> down_caps((gh > 0 ? gh - 1 : 0) * gw, 0.0);

    auto edge_cost = [&](std::size_t p, std::size_t q) -> double {
        const bool bp = comp_valid[p] && next_valid[p];
        const bool bq = comp_valid[q] && next_valid[q];
        if (bp && bq) {
            double grad_sq = 0.0;
            for (std::size_t c = 0; c < channels; ++c) {
                const double gc = (comp_img[p * channels + c] - comp_img[q * channels + c]) * inv_scale;
                const double gn_v = (next_img[p * channels + c] - next_img[q * channels + c]) * inv_scale;
                const double gd = gc - gn_v;
                grad_sq += gd * gd;
            }
            return pix_diff(p) + pix_diff(q) + 0.1 * std::sqrt(grad_sq / static_cast<double>(channels)) + 1e-4;
        }
        if ((comp_valid[p] || next_valid[p]) && (comp_valid[q] || next_valid[q])) {
            return kBorderBias;
        }
        return 0.0;
    };

    for (std::size_t ly = 0; ly < gh; ++ly) {
        const std::size_t y = gy0 + ly;
        for (std::size_t lx = 0; lx + 1 < gw; ++lx) {
            const std::size_t x = gx0 + lx;
            right_caps[ly * (gw - 1) + lx] = edge_cost(y * w + x, y * w + x + 1);
        }
    }
    for (std::size_t ly = 0; ly + 1 < gh; ++ly) {
        const std::size_t y = gy0 + ly;
        for (std::size_t lx = 0; lx < gw; ++lx) {
            const std::size_t x = gx0 + lx;
            down_caps[ly * gw + lx] = edge_cost(y * w + x, (y + 1) * w + x);
        }
    }

    const auto mf = slimcv::maxflow::maxflow_grid_2d(
        gh, gw,
        source_caps.data(), sink_caps.data(),
        right_caps.data(), down_caps.data(),
        nullptr, nullptr,
        true, true);

    for (std::size_t ly = 0; ly < gh; ++ly) {
        const std::size_t y = gy0 + ly;
        for (std::size_t lx = 0; lx < gw; ++lx) {
            const std::size_t x = gx0 + lx;
            const std::size_t p = y * w + x;
            if (comp_valid[p] && next_valid[p]) {
                mask_out[p] = (mf.labels[ly * gw + lx] != 0) ? 1.0 : 0.0;
            }
        }
    }
}

}  // namespace

PanoramaProjection parse_panorama_projection(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "cylindrical") return PanoramaProjection::cylindrical;
    if (key == "spherical") return PanoramaProjection::spherical;
    if (key == "planar" || key == "perspective") return PanoramaProjection::planar;
    throw std::invalid_argument("Unsupported panorama projection: '" + name + "'");
}

PanoramaSeamMethod parse_panorama_seam_method(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "graphcut" || key == "graph_cut" || key == "mincut") return PanoramaSeamMethod::graphcut;
    if (key == "voronoi" || key == "none") return PanoramaSeamMethod::voronoi;
    throw std::invalid_argument("Unsupported seam method: '" + name + "'");
}

bool cylindrical_warp_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double focal_length,
    double cx,
    double cy,
    const RemapOptions& remap_opts) {
    if (!src || !dst || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (!std::isfinite(focal_length) || focal_length <= 0.0 ||
        !std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    const std::size_t n = height * width;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    const double inv_f = 1.0 / focal_length;

    const int workers = std::min<int>(slimcv::get_num_threads(), static_cast<int>(std::max<std::size_t>(1, height)));
    detail::partition(height, workers, [&](std::size_t y_beg, std::size_t y_end, std::size_t) {
        for (std::size_t y = y_beg; y < y_end; ++y) {
            const double h_val = (static_cast<double>(y) - cy) * inv_f;
            for (std::size_t x = 0; x < width; ++x) {
                const double theta = (static_cast<double>(x) - cx) * inv_f;
                const double cos_t = std::cos(theta);
                const std::size_t idx = y * width + x;
                if (cos_t > 1e-6) {
                    map_x[idx] = focal_length * std::tan(theta) + cx;
                    map_y[idx] = focal_length * (h_val / cos_t) + cy;
                } else {
                    map_x[idx] = -1e9;
                    map_y[idx] = -1e9;
                }
            }
        }
    });

    return remap_2d_into(
        src, map_y.data(), map_x.data(), dst,
        pixel_type, PixelType::float64, pixel_type,
        height, width, channels, height, width, remap_opts);
}

bool spherical_warp_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double focal_length,
    double cx,
    double cy,
    const RemapOptions& remap_opts) {
    if (!src || !dst || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (!std::isfinite(focal_length) || focal_length <= 0.0 ||
        !std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    const std::size_t n = height * width;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    const double inv_f = 1.0 / focal_length;

    const int workers = std::min<int>(slimcv::get_num_threads(), static_cast<int>(std::max<std::size_t>(1, height)));
    detail::partition(height, workers, [&](std::size_t y_beg, std::size_t y_end, std::size_t) {
        for (std::size_t y = y_beg; y < y_end; ++y) {
            const double phi = (static_cast<double>(y) - cy) * inv_f;
            const double cos_p = std::cos(phi);
            const double tan_p = (cos_p > 1e-6) ? std::tan(phi) : 0.0;
            for (std::size_t x = 0; x < width; ++x) {
                const double theta = (static_cast<double>(x) - cx) * inv_f;
                const double cos_t = std::cos(theta);
                const std::size_t idx = y * width + x;
                if (cos_p > 1e-6 && cos_t > 1e-6) {
                    map_x[idx] = focal_length * std::tan(theta) + cx;
                    map_y[idx] = focal_length * (tan_p / cos_t) + cy;
                } else {
                    map_x[idx] = -1e9;
                    map_y[idx] = -1e9;
                }
            }
        }
    });

    return remap_2d_into(
        src, map_y.data(), map_x.data(), dst,
        pixel_type, PixelType::float64, pixel_type,
        height, width, channels, height, width, remap_opts);
}

StitchPanoramaResult stitch_panorama(
    std::span<const StitchImageView> images,
    const StitchPanoramaOptions& opts) {
    if (images.empty()) {
        throw std::invalid_argument("stitch_panorama requires at least 1 image");
    }
    if (opts.blend_levels < 1) {
        throw std::invalid_argument("blend_levels must be at least 1");
    }
    if (!std::isfinite(opts.focal_length)) {
        throw std::invalid_argument("focal_length must be finite");
    }

    const std::size_t N = images.size();
    const std::size_t channels = images[0].channels;
    if (channels == 0) {
        throw std::invalid_argument("image channels must be >= 1");
    }

    std::size_t max_dim = 0;
    double global_min = std::numeric_limits<double>::infinity();
    double global_max = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < N; ++i) {
        const auto& im = images[i];
        if (!im.data || im.height == 0 || im.width == 0 || im.channels != channels) {
            throw std::invalid_argument("all images must be non-empty with identical channel count");
        }
        max_dim = std::max({max_dim, im.height, im.width});
        const std::size_t total = im.height * im.width * channels;
        for (std::size_t k = 0; k < total; ++k) {
            const double v = im.data[k];
            if (!std::isfinite(v)) {
                throw std::invalid_argument("input images must contain only finite values");
            }
            if (v < global_min) global_min = v;
            if (v > global_max) global_max = v;
        }
    }

    const double focal = (opts.focal_length > 0.0) ? opts.focal_length : static_cast<double>(max_dim);
    const double range_scale = std::max(global_max - global_min, (global_max > 1.5 ? 255.0 : 1.0));

    if (N == 1) {
        StitchPanoramaResult out;
        out.height = images[0].height;
        out.width = images[0].width;
        out.channels = channels;
        out.image.resize(out.height * out.width * channels);
        const double cx0 = 0.5 * static_cast<double>(out.width - 1);
        const double cy0 = 0.5 * static_cast<double>(out.height - 1);
        RemapOptions ro;
        ro.order = RemapOrder::linear;
        ro.border = GaussianBorder::constant;
        ro.cval = 0.0;
        if (opts.projection == PanoramaProjection::cylindrical) {
            out.success = cylindrical_warp_into(
                images[0].data, out.image.data(), PixelType::float64,
                out.height, out.width, channels, focal, cx0, cy0, ro);
        } else if (opts.projection == PanoramaProjection::spherical) {
            out.success = spherical_warp_into(
                images[0].data, out.image.data(), PixelType::float64,
                out.height, out.width, channels, focal, cx0, cy0, ro);
        } else {
            std::copy_n(images[0].data, out.image.size(), out.image.data());
            out.success = true;
        }
        return out;
    }

    std::vector<double> cx(N), cy(N);
    std::vector<std::vector<double>> gray_feat(N);
    std::vector<ImageFeatures> feats(N);

    for (std::size_t i = 0; i < N; ++i) {
        const auto& im = images[i];
        cx[i] = 0.5 * static_cast<double>(im.width - 1);
        cy[i] = 0.5 * static_cast<double>(im.height - 1);

        const std::size_t np = im.height * im.width;
        gray_feat[i].resize(np);
        double gmin = std::numeric_limits<double>::infinity();
        double gmax = -std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < np; ++p) {
            double g = 0.0;
            if (channels >= 3) {
                g = 0.299 * im.data[p * channels + 0] +
                    0.587 * im.data[p * channels + 1] +
                    0.114 * im.data[p * channels + 2];
            } else {
                g = im.data[p * channels];
            }
            gray_feat[i][p] = g;
            if (g < gmin) gmin = g;
            if (g > gmax) gmax = g;
        }
        const double inv_g = (gmax > gmin + 1e-12) ? (1.0 / (gmax - gmin)) : 0.0;
        for (std::size_t p = 0; p < np; ++p) {
            gray_feat[i][p] = (gray_feat[i][p] - gmin) * inv_g;
        }

        feats[i] = extract_akaze_features(gray_feat[i].data(), im.height, im.width);
    }

    // Estimate pairwise alignments (AKAZE + USAC + ECC refinement).
    std::vector<PairwiseAlignment> pairs;
    UsacOptions usac_opt;
    usac_opt.sampler = UsacSampler::prosac;
    usac_opt.score = UsacScore::magsac_pp;
    usac_opt.threshold = 3.0;
    usac_opt.max_iterations = 2000;
    usac_opt.seed = 42;

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i + 1; j < N; ++j) {
            auto matches = match_features(feats[i], feats[j], 0.80, true);
            if (matches.size() < 6) {
                auto relaxed = match_features(feats[i], feats[j], 0.85, false);
                if (relaxed.size() > matches.size()) {
                    matches = std::move(relaxed);
                }
            }

            PairwiseAlignment pa;
            pa.i = i;
            pa.j = j;

            if (matches.size() >= 6) {
                const std::size_t m = matches.size();
                std::vector<double> src_pts(2 * m), dst_pts(2 * m);
                for (std::size_t k = 0; k < m; ++k) {
                    const std::size_t i_idx = matches[k].first;
                    const std::size_t j_idx = matches[k].second;
                    src_pts[2 * k + 0] = feats[i].xy[2 * i_idx + 0];
                    src_pts[2 * k + 1] = feats[i].xy[2 * i_idx + 1];
                    dst_pts[2 * k + 0] = feats[j].xy[2 * j_idx + 0];
                    dst_pts[2 * k + 1] = feats[j].xy[2 * j_idx + 1];
                }
                const UsacResult ures = usac_homography(src_pts.data(), dst_pts.data(), m, usac_opt);
                if (ures.success && ures.inlier_count >= 8 &&
                    is_homography_reasonable(ures.model.data(),
                                             images[i].height, images[i].width,
                                             images[j].height, images[j].width)) {
                    std::copy_n(ures.model.data(), 9, pa.H_ij.data());
                    double best_cc = compute_homography_ncc(
                        gray_feat[i].data(), images[i].height, images[i].width,
                        gray_feat[j].data(), images[j].height, images[j].width,
                        pa.H_ij.data());

                    EccResult ecc_res;
                    if (find_transform_ecc(
                            gray_feat[i].data(), images[i].height, images[i].width,
                            gray_feat[j].data(), images[j].height, images[j].width,
                            EccMotionType::homography, 30, 1e-4, 5, pa.H_ij.data(), ecc_res) &&
                        ecc_res.cc >= std::max(0.55, best_cc - 1e-4) &&
                        is_homography_reasonable(ecc_res.warp_matrix.data(),
                                                 images[i].height, images[i].width,
                                                 images[j].height, images[j].width)) {
                        pa.H_ij = ecc_res.warp_matrix;
                        best_cc = ecc_res.cc;
                    }

                    if (best_cc >= 0.45) {
                        for (std::size_t k = 0; k < m; ++k) {
                            if (ures.inliers[k]) {
                                pa.pts_i.push_back(src_pts[2 * k + 0]);
                                pa.pts_i.push_back(src_pts[2 * k + 1]);
                                pa.pts_j.push_back(dst_pts[2 * k + 0]);
                                pa.pts_j.push_back(dst_pts[2 * k + 1]);
                            }
                        }
                        pa.weight = static_cast<double>(ures.inlier_count) + std::max(0.0, best_cc) * 30.0;
                        pa.valid = true;
                    }
                }
            }

            // ECC multi-seed + phase-correlation fallback for adjacent pairs with sparse/repetitive features.
            if (!pa.valid && j == i + 1) {
                const std::size_t h_i = images[i].height, w_i = images[i].width;
                const std::size_t h_j = images[j].height, w_j = images[j].width;
                const double w_avg = 0.5 * static_cast<double>(w_i + w_j);
                const double h_avg = 0.5 * static_cast<double>(h_i + h_j);

                std::vector<std::pair<double, double>> seeds = {
                    {0.0, 0.0},
                    {-0.50 * w_avg, 0.0}, {0.50 * w_avg, 0.0},
                    {-0.33 * w_avg, 0.0}, {0.33 * w_avg, 0.0},
                    {-0.67 * w_avg, 0.0}, {0.67 * w_avg, 0.0},
                    {0.0, -0.35 * h_avg}, {0.0, 0.35 * h_avg}
                };

                // Add phase cross-correlation shift candidates (including periodic unwrapping).
                const std::size_t ph = std::max(h_i, h_j);
                const std::size_t pw = std::max(w_i, w_j);
                if (ph * pw <= phase_correlation_max_samples) {
                    std::vector<double> buf_i(ph * pw, 0.0), buf_j(ph * pw, 0.0);
                    double mi = 0.0, mj = 0.0;
                    for (double v : gray_feat[i]) mi += v;
                    for (double v : gray_feat[j]) mj += v;
                    mi /= static_cast<double>(h_i * w_i);
                    mj /= static_cast<double>(h_j * w_j);
                    for (std::size_t y = 0; y < h_i; ++y) {
                        for (std::size_t x = 0; x < w_i; ++x) {
                            buf_i[y * pw + x] = gray_feat[i][y * w_i + x] - mi;
                        }
                    }
                    for (std::size_t y = 0; y < h_j; ++y) {
                        for (std::size_t x = 0; x < w_j; ++x) {
                            buf_j[y * pw + x] = gray_feat[j][y * w_j + x] - mj;
                        }
                    }
                    PhaseCorrelationResult<double> pcr{};
                    if (phase_cross_correlation(buf_i.data(), buf_j.data(), ph, pw,
                                                PhaseCorrelationOptions{1, true}, pcr)) {
                        const double sy_p = -pcr.shift[0];
                        const double sx_p = -pcr.shift[1];
                        for (double ox : {0.0, -static_cast<double>(pw), static_cast<double>(pw)}) {
                            for (double oy : {0.0, -static_cast<double>(ph), static_cast<double>(ph)}) {
                                const double cand_dx = sx_p + ox;
                                const double cand_dy = sy_p + oy;
                                if (std::abs(cand_dx) < 0.85 * static_cast<double>(pw) &&
                                    std::abs(cand_dy) < 0.85 * static_cast<double>(ph)) {
                                    seeds.emplace_back(cand_dx, cand_dy);
                                }
                            }
                        }
                    }
                }

                // Rank seeds quickly by NCC before running iterative ECC.
                std::vector<std::pair<double, std::pair<double, double>>> ranked;
                ranked.reserve(seeds.size());
                for (const auto& sd : seeds) {
                    const double H_try[9] = {1.0, 0.0, sd.first, 0.0, 1.0, sd.second, 0.0, 0.0, 1.0};
                    const double ncc = compute_homography_ncc(
                        gray_feat[i].data(), h_i, w_i,
                        gray_feat[j].data(), h_j, w_j, H_try);
                    ranked.push_back({ncc, sd});
                }
                std::sort(ranked.begin(), ranked.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

                double best_cc = -1.0;
                std::array<double, 9> best_H{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                const std::size_t n_try = std::min<std::size_t>(3, ranked.size());
                for (std::size_t s_idx = 0; s_idx < n_try; ++s_idx) {
                    const double init_t[6] = {
                        1.0, 0.0, ranked[s_idx].second.first,
                        0.0, 1.0, ranked[s_idx].second.second
                    };
                    EccResult eres;
                    if (find_transform_ecc(
                            gray_feat[i].data(), h_i, w_i,
                            gray_feat[j].data(), h_j, w_j,
                            EccMotionType::translation, 40, 1e-4, 5, init_t, eres) &&
                        eres.cc > best_cc) {
                        best_cc = eres.cc;
                        best_H = eres.warp_matrix;
                    }
                }
                if (best_cc > 0.60) {
                    EccResult href_res;
                    if (find_transform_ecc(
                            gray_feat[i].data(), h_i, w_i,
                            gray_feat[j].data(), h_j, w_j,
                            EccMotionType::homography, 30, 1e-4, 5, best_H.data(), href_res) &&
                        href_res.cc >= best_cc - 1e-4 &&
                        is_homography_reasonable(href_res.warp_matrix.data(), h_i, w_i, h_j, w_j)) {
                        best_H = href_res.warp_matrix;
                        best_cc = href_res.cc;
                    }
                    pa.H_ij = best_H;
                    // Sample synthetic overlap correspondences for bundle adjustment.
                    for (int sy = 1; sy <= 5; ++sy) {
                        const double y = (static_cast<double>(sy) / 6.0) * static_cast<double>(h_i - 1);
                        for (int sx = 1; sx <= 5; ++sx) {
                            const double x = (static_cast<double>(sx) / 6.0) * static_cast<double>(w_i - 1);
                            const double z = pa.H_ij[6] * x + pa.H_ij[7] * y + pa.H_ij[8];
                            if (std::abs(z) < 1e-6) continue;
                            const double u = (pa.H_ij[0] * x + pa.H_ij[1] * y + pa.H_ij[2]) / z;
                            const double v = (pa.H_ij[3] * x + pa.H_ij[4] * y + pa.H_ij[5]) / z;
                            if (u >= 0.0 && u <= static_cast<double>(w_j - 1) &&
                                v >= 0.0 && v <= static_cast<double>(h_j - 1)) {
                                pa.pts_i.push_back(x);
                                pa.pts_i.push_back(y);
                                pa.pts_j.push_back(u);
                                pa.pts_j.push_back(v);
                            }
                        }
                    }
                    if (pa.pts_i.size() >= 8) {
                        pa.weight = best_cc * 20.0;
                        pa.valid = true;
                    }
                }
            }

            if (pa.valid) {
                extract_relative_rotation(pa.H_ij.data(), focal, cx[i], cy[i], cx[j], cy[j], pa.R_ji.data());
                pairs.push_back(std::move(pa));
            }
        }
    }

    // Build maximum spanning tree from anchor ref_cam to initialize global R_i and H_{i->ref}.
    const std::size_t ref_cam = N / 2;
    std::vector<std::array<double, 9>> R_cams(N, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    std::vector<std::array<double, 9>> H_to_ref(N, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    std::vector<std::size_t> bfs_order;
    bfs_order.reserve(N);

    {
        // Sort pairs descending by weight for Prim/BFS expansion.
        std::vector<bool> visited(N, false);
        visited[ref_cam] = true;
        bfs_order.push_back(ref_cam);

        while (bfs_order.size() < N) {
            int best_pair = -1;
            double best_w = -1.0;
            bool flip = false;
            for (int pid = 0; pid < static_cast<int>(pairs.size()); ++pid) {
                const auto& pr = pairs[static_cast<std::size_t>(pid)];
                if (visited[pr.i] && !visited[pr.j]) {
                    if (pr.weight > best_w) {
                        best_w = pr.weight;
                        best_pair = pid;
                        flip = false;
                    }
                } else if (visited[pr.j] && !visited[pr.i]) {
                    if (pr.weight > best_w) {
                        best_w = pr.weight;
                        best_pair = pid;
                        flip = true;
                    }
                }
            }
            if (best_pair < 0) {
                // Disconnected camera fallback: attach next unvisited camera near existing span.
                for (std::size_t c = 0; c < N; ++c) {
                    if (!visited[c]) {
                        visited[c] = true;
                        bfs_order.push_back(c);
                        break;
                    }
                }
                continue;
            }
            const auto& pr = pairs[static_cast<std::size_t>(best_pair)];
            const std::size_t src_c = flip ? pr.j : pr.i;
            const std::size_t dst_c = flip ? pr.i : pr.j;
            if (!flip) {
                // pr.i -> pr.j: R_j = R_ji * R_i, H_{j->ref} = H_{i->ref} * H_{ij}^{-1}
                mat3_mul(pr.R_ji.data(), R_cams[src_c].data(), R_cams[dst_c].data());
                double H_ji[9];
                if (slimcv::linalg::inv(pr.H_ij.data(), 3, H_ji)) {
                    mat3_mul(H_to_ref[src_c].data(), H_ji, H_to_ref[dst_c].data());
                } else {
                    H_to_ref[dst_c] = H_to_ref[src_c];
                }
            } else {
                // pr.j -> pr.i: R_i = R_ji^T * R_j, H_{i->ref} = H_{j->ref} * H_{ij}
                double R_ij[9];
                mat3_transpose(pr.R_ji.data(), R_ij);
                mat3_mul(R_ij, R_cams[src_c].data(), R_cams[dst_c].data());
                mat3_mul(H_to_ref[src_c].data(), pr.H_ij.data(), H_to_ref[dst_c].data());
            }
            visited[dst_c] = true;
            bfs_order.push_back(dst_c);
        }
    }

    // Global Rotation-Only Bundle Adjustment.
    run_rotation_ba(N, ref_cam, focal, cx, cy, pairs, R_cams);

    // Build final H_to_ref (for planar projection, prefer rotational homography if accurate,
    // otherwise keep chained planar homography to support pure 2D shifted scans cleanly).
    std::vector<std::array<double, 9>> H_ref_to_cam(N);
    std::vector<std::array<double, 9>> R_cams_T(N);
    for (std::size_t c = 0; c < N; ++c) {
        mat3_transpose(R_cams[c].data(), R_cams_T[c].data());
    }

    bool use_rot_planar = true;
    if (opts.projection == PanoramaProjection::planar && !pairs.empty()) {
        double rot_err_sum = 0.0, hom_err_sum = 0.0;
        std::size_t err_cnt = 0;
        const double inv_f = 1.0 / focal;
        const double K_ref[9] = {focal, 0.0, cx[ref_cam], 0.0, focal, cy[ref_cam], 0.0, 0.0, 1.0};
        for (const auto& pr : pairs) {
            const double K_i[9] = {focal, 0.0, cx[pr.i], 0.0, focal, cy[pr.i], 0.0, 0.0, 1.0};
            const double K_j_inv[9] = {inv_f, 0.0, -cx[pr.j] * inv_f, 0.0, inv_f, -cy[pr.j] * inv_f, 0.0, 0.0, 1.0};
            double R_ji[9], tmp[9], H_rot_ij[9];
            mat3_mul(R_cams[pr.j].data(), R_cams_T[pr.i].data(), R_ji);
            mat3_mul(R_ji, K_i, tmp);
            mat3_mul(K_j_inv, tmp, H_rot_ij);

            const std::size_t m = pr.pts_i.size() / 2;
            for (std::size_t k = 0; k < m; ++k) {
                const double x = pr.pts_i[2 * k], y = pr.pts_i[2 * k + 1];
                const double u = pr.pts_j[2 * k], v = pr.pts_j[2 * k + 1];
                const double zr = H_rot_ij[6] * x + H_rot_ij[7] * y + H_rot_ij[8];
                const double zh = pr.H_ij[6] * x + pr.H_ij[7] * y + pr.H_ij[8];
                if (std::abs(zr) > 1e-6 && std::abs(zh) > 1e-6) {
                    const double er = std::hypot((H_rot_ij[0] * x + H_rot_ij[1] * y + H_rot_ij[2]) / zr - u,
                                                 (H_rot_ij[3] * x + H_rot_ij[4] * y + H_rot_ij[5]) / zr - v);
                    const double eh = std::hypot((pr.H_ij[0] * x + pr.H_ij[1] * y + pr.H_ij[2]) / zh - u,
                                                 (pr.H_ij[3] * x + pr.H_ij[4] * y + pr.H_ij[5]) / zh - v);
                    rot_err_sum += er;
                    hom_err_sum += eh;
                    ++err_cnt;
                }
            }
        }
        (void)K_ref;
        if (err_cnt > 0 && (rot_err_sum / err_cnt) > 1.5 * (hom_err_sum / err_cnt) + 1.5) {
            use_rot_planar = false;
        }
    }

    if (opts.projection == PanoramaProjection::planar && use_rot_planar) {
        const double K_ref[9] = {focal, 0.0, cx[ref_cam], 0.0, focal, cy[ref_cam], 0.0, 0.0, 1.0};
        const double inv_f = 1.0 / focal;
        for (std::size_t c = 0; c < N; ++c) {
            const double K_c_inv[9] = {inv_f, 0.0, -cx[c] * inv_f, 0.0, inv_f, -cy[c] * inv_f, 0.0, 0.0, 1.0};
            double R_ref_c[9], tmp[9];
            mat3_mul(R_cams[ref_cam].data(), R_cams_T[c].data(), R_ref_c);
            mat3_mul(R_ref_c, K_c_inv, tmp);
            mat3_mul(K_ref, tmp, H_to_ref[c].data());
        }
    }

    for (std::size_t c = 0; c < N; ++c) {
        if (!slimcv::linalg::inv(H_to_ref[c].data(), 3, H_ref_to_cam[c].data())) {
            H_ref_to_cam[c] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        }
    }

    // Compute output canvas bounding box.
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();

    for (std::size_t c = 0; c < N; ++c) {
        const std::size_t ih = images[c].height;
        const std::size_t iw = images[c].width;
        for (int gy = 0; gy <= 16; ++gy) {
            const double y = (static_cast<double>(gy) / 16.0) * static_cast<double>(ih - 1);
            for (int gx = 0; gx <= 16; ++gx) {
                const double x = (static_cast<double>(gx) / 16.0) * static_cast<double>(iw - 1);
                double ox = 0.0, oy = 0.0;
                if (project_point_to_canvas(x, y, focal, cx[c], cy[c],
                                            R_cams_T[c].data(), H_to_ref[c].data(),
                                            opts.projection, ox, oy)) {
                    min_x = std::min(min_x, ox);
                    min_y = std::min(min_y, oy);
                    max_x = std::max(max_x, ox);
                    max_y = std::max(max_y, oy);
                }
            }
        }
    }

    if (!std::isfinite(min_x) || !std::isfinite(min_y) || !std::isfinite(max_x) || !std::isfinite(max_y) ||
        max_x <= min_x || max_y <= min_y) {
        throw std::runtime_error("stitch_panorama failed to compute valid canvas bounds");
    }

    std::size_t out_w = static_cast<std::size_t>(std::ceil(max_x - min_x)) + 1;
    std::size_t out_h = static_cast<std::size_t>(std::ceil(max_y - min_y)) + 1;
    constexpr std::size_t kMaxCanvasDim = 8192;
    out_w = std::clamp<std::size_t>(out_w, 1, kMaxCanvasDim);
    out_h = std::clamp<std::size_t>(out_h, 1, kMaxCanvasDim);
    const std::size_t out_pix = out_h * out_w;

    // Warp all images onto the canvas.
    std::vector<std::vector<double>> warped(N, std::vector<double>(out_pix * channels, 0.0));
    std::vector<std::vector<std::uint8_t>> valids(N);
    RemapOptions ro;
    ro.order = RemapOrder::linear;
    ro.border = GaussianBorder::constant;
    ro.cval = 0.0;

    {
        std::vector<double> map_y, map_x;
        for (std::size_t c = 0; c < N; ++c) {
            build_canvas_inverse_map(
                out_h, out_w, min_x, min_y,
                images[c].height, images[c].width,
                focal, cx[c], cy[c],
                R_cams[c].data(), H_ref_to_cam[c].data(),
                opts.projection, map_y, map_x, valids[c]);
            remap_2d_into(
                images[c].data, map_y.data(), map_x.data(), warped[c].data(),
                PixelType::float64, PixelType::float64, PixelType::float64,
                images[c].height, images[c].width, channels,
                out_h, out_w, ro);
        }
    }

    if (opts.gain_comp) {
        compute_gain_compensation(warped, valids, out_pix, channels, range_scale);
    }

    // Composite in BFS order using pairwise graph-cut (or Voronoi) seams + multi-band blending.
    std::vector<double> comp_img = std::move(warped[bfs_order[0]]);
    std::vector<std::uint8_t> comp_valid = std::move(valids[bfs_order[0]]);

    std::vector<double> mask(out_pix);
    std::vector<double> buf1(out_pix * channels);
    std::vector<double> buf2(out_pix * channels);
    std::vector<double> blended(out_pix * channels);

    for (std::size_t idx = 1; idx < bfs_order.size(); ++idx) {
        const std::size_t k = bfs_order[idx];
        const auto& next_img = warped[k];
        const auto& next_valid = valids[k];

        compute_seam_mask(
            comp_img.data(), comp_valid.data(),
            next_img.data(), next_valid.data(),
            out_h, out_w, channels, range_scale, opts.seam_method, mask);

        // Fill non-overlapping valid pixels across buffers to prevent pyramid boundary halos.
        for (std::size_t p = 0; p < out_pix; ++p) {
            const bool cv = comp_valid[p] != 0;
            const bool nv = next_valid[p] != 0;
            for (std::size_t c = 0; c < channels; ++c) {
                const std::size_t off = p * channels + c;
                buf1[off] = cv ? comp_img[off] : (nv ? next_img[off] : 0.0);
                buf2[off] = nv ? next_img[off] : (cv ? comp_img[off] : 0.0);
            }
        }

        if (!multiband_blend_into(
                buf1.data(), buf2.data(), mask.data(), blended.data(),
                out_h, out_w, channels, opts.blend_levels)) {
            throw std::runtime_error("multiband_blend_into failed during panorama stitching");
        }

        for (std::size_t p = 0; p < out_pix; ++p) {
            const std::uint8_t combined = comp_valid[p] | next_valid[p];
            comp_valid[p] = combined;
            if (!combined) {
                for (std::size_t c = 0; c < channels; ++c) {
                    blended[p * channels + c] = 0.0;
                }
            }
        }
        comp_img.swap(blended);
        warped[k].clear();
        warped[k].shrink_to_fit();
    }

    for (double& v : comp_img) {
        if (!std::isfinite(v)) {
            v = 0.0;
        } else {
            v = std::clamp(v, std::min(0.0, global_min), std::max(0.0, global_max));
        }
    }

    StitchPanoramaResult result;
    result.image = std::move(comp_img);
    result.height = out_h;
    result.width = out_w;
    result.channels = channels;
    result.success = true;
    return result;
}

}  // namespace slimcv
