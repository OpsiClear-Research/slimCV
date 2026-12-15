#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/optimize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slimcv::calib3d {
namespace {

inline void build_proj_matrix(const double R[9], const double t[3], double P[12]) noexcept {
    P[0] = R[0]; P[1] = R[1]; P[2]  = R[2]; P[3]  = t[0];
    P[4] = R[3]; P[5] = R[4]; P[6]  = R[5]; P[7]  = t[1];
    P[8] = R[6]; P[9] = R[7]; P[10] = R[8]; P[11] = t[2];
}

inline void cam_center_from_Rt(const double R[9], const double t[3], double C[3]) noexcept {
    // C = -R^T * t
    C[0] = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
    C[1] = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
    C[2] = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);
}

inline double compute_parallax_angle(const double X[3], const double C1[3], const double C2[3]) noexcept {
    const double d1[3] = {X[0] - C1[0], X[1] - C1[1], X[2] - C1[2]};
    const double d2[3] = {X[0] - C2[0], X[1] - C2[1], X[2] - C2[2]};
    const double n1 = std::sqrt(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]);
    const double n2 = std::sqrt(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]);
    if (!(n1 > 1e-12) || !(n2 > 1e-12)) return 0.0;
    const double cos_a = std::clamp(
        (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (n1 * n2), -1.0, 1.0);
    return std::acos(cos_a);
}

inline bool project_and_error(
    const double X[3],
    const double R[9],
    const double t[3],
    const double K[9],
    double u_obs,
    double v_obs,
    double& err_sq_out) noexcept {
    const double Xc[3] = {
        R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0],
        R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1],
        R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2]
    };
    if (!(Xc[2] > 1e-6) || !std::isfinite(Xc[0]) || !std::isfinite(Xc[1]) || !std::isfinite(Xc[2])) {
        return false;
    }
    const double inv_z = 1.0 / Xc[2];
    const double xn = Xc[0] * inv_z;
    const double yn = Xc[1] * inv_z;
    const double u = K[0] * xn + K[1] * yn + K[2];
    const double v = K[4] * yn + K[5];
    const double du = u - u_obs;
    const double dv = v - v_obs;
    err_sq_out = du * du + dv * dv;
    return std::isfinite(err_sq_out);
}

void polish_pnp_pose(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    double rvec[3],
    double tvec[3]) {
    if (n < 4) return;
    double x0[6] = {rvec[0], rvec[1], rvec[2], tvec[0], tvec[1], tvec[2]};
    std::vector<double> proj(2 * n), j_local(2 * n * 10);
    std::span<const double> empty_dist;

    auto fn = [&](const double* x, double* res, double* jac) {
        project_points_rvec(obj_pts, n, x, x + 3, K, empty_dist, DistortionModel::pinhole,
                            proj.data(), jac ? j_local.data() : nullptr);
        for (std::size_t i = 0; i < n; ++i) {
            res[2 * i + 0] = proj[2 * i + 0] - img_pts[2 * i + 0];
            res[2 * i + 1] = proj[2 * i + 1] - img_pts[2 * i + 1];
            if (jac) {
                for (int c = 0; c < 6; ++c) {
                    jac[(2 * i + 0) * 6 + c] = j_local[(2 * i + 0) * 10 + c];
                    jac[(2 * i + 1) * 6 + c] = j_local[(2 * i + 1) * 10 + c];
                }
            }
        }
    };

    slimcv::optimize::LmOptions opts;
    opts.max_iters = 20;
    opts.ftol = 1e-12;
    opts.xtol = 1e-12;
    opts.gtol = 1e-12;
    const auto res = slimcv::optimize::levenberg_marquardt(2 * n, 6, x0, fn, nullptr, nullptr, opts, true);
    for (int k = 0; k < 3; ++k) {
        rvec[k] = res.x[k];
        tvec[k] = res.x[3 + k];
    }
}

struct CanonicalPair {
    std::size_t view_a = 0;
    std::size_t view_b = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> matches;
};

}  // namespace

SfmResult reconstruct_sfm(
    const double K[9],
    std::span<const double* const> keypoints_views,
    std::span<const std::size_t> keypoint_counts,
    std::span<const PairwiseMatch> pairwise_matches,
    double max_reproj_err,
    std::size_t min_inliers,
    std::size_t ba_iters) {
    SfmResult result;
    const std::size_t n_views = keypoints_views.size();
    result.num_views = n_views;
    result.poses.assign(n_views * 16, 0.0);
    for (std::size_t v = 0; v < n_views; ++v) {
        result.poses[v * 16 + 0] = 1.0;
        result.poses[v * 16 + 5] = 1.0;
        result.poses[v * 16 + 10] = 1.0;
        result.poses[v * 16 + 15] = 1.0;
    }

    if (!K || n_views < 2 || keypoint_counts.size() != n_views) {
        return result;
    }
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(K[i])) {
            throw std::invalid_argument("reconstruct_sfm: K contains non-finite values");
        }
    }
    if (K[0] <= 0.0 || K[4] <= 0.0) {
        throw std::invalid_argument("reconstruct_sfm: K focal lengths must be positive");
    }
    if (!std::isfinite(max_reproj_err) || max_reproj_err <= 0.0) {
        throw std::invalid_argument("reconstruct_sfm: max_reproj_err must be positive and finite");
    }
    if (min_inliers < 5) {
        min_inliers = 5;
    }

    // Precompute normalized keypoint coordinates for triangulation
    std::vector<std::vector<double>> norm_kps(n_views);
    std::span<const double> empty_dist;
    for (std::size_t v = 0; v < n_views; ++v) {
        if (keypoint_counts[v] > 0 && !keypoints_views[v]) {
            throw std::invalid_argument("reconstruct_sfm: null keypoints pointer");
        }
        norm_kps[v].resize(2 * keypoint_counts[v]);
        if (keypoint_counts[v] > 0) {
            undistort_points(keypoints_views[v], keypoint_counts[v], K, empty_dist,
                             DistortionModel::pinhole, norm_kps[v].data());
        }
    }

    // Canonicalize pairwise matches (view_a < view_b)
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> pair_map;
    std::vector<CanonicalPair> pairs;
    for (const auto& pm : pairwise_matches) {
        if (pm.view_i >= n_views || pm.view_j >= n_views || pm.view_i == pm.view_j) continue;
        if (pm.matches.size() % 2 != 0) {
            throw std::invalid_argument("reconstruct_sfm: pairwise matches must have length 2 * P");
        }
        const bool swapped = pm.view_i > pm.view_j;
        const std::size_t va = swapped ? pm.view_j : pm.view_i;
        const std::size_t vb = swapped ? pm.view_i : pm.view_j;
        const auto key = std::make_pair(va, vb);
        auto it = pair_map.find(key);
        std::size_t pid = 0;
        if (it == pair_map.end()) {
            pid = pairs.size();
            pair_map[key] = pid;
            pairs.push_back(CanonicalPair{va, vb, {}});
        } else {
            pid = it->second;
        }
        const std::size_t n_m = pm.matches.size() / 2;
        for (std::size_t k = 0; k < n_m; ++k) {
            const std::int64_t ia = swapped ? pm.matches[2 * k + 1] : pm.matches[2 * k + 0];
            const std::int64_t ib = swapped ? pm.matches[2 * k + 0] : pm.matches[2 * k + 1];
            if (ia >= 0 && static_cast<std::size_t>(ia) < keypoint_counts[va] &&
                ib >= 0 && static_cast<std::size_t>(ib) < keypoint_counts[vb]) {
                pairs[pid].matches.emplace_back(ia, ib);
            }
        }
    }

    if (pairs.empty()) {
        return result;
    }

    // Build view adjacency list
    std::vector<std::vector<std::size_t>> view_pairs(n_views);
    for (std::size_t pid = 0; pid < pairs.size(); ++pid) {
        view_pairs[pairs[pid].view_a].push_back(pid);
        view_pairs[pairs[pid].view_b].push_back(pid);
    }

    const double max_err_sq = max_reproj_err * max_reproj_err;

    // 1. Pick best baseline pair with wide parallax
    std::size_t best_pid = pairs.size();
    double best_score = -1.0;
    std::array<double, 9> best_R{};
    std::array<double, 3> best_t{};
    std::vector<std::pair<std::size_t, std::array<double, 3>>> best_init_pts;

    for (std::size_t pid = 0; pid < pairs.size(); ++pid) {
        const auto& pr = pairs[pid];
        const std::size_t m = pr.matches.size();
        if (m < min_inliers) continue;

        std::vector<double> pts_a(2 * m), pts_b(2 * m);
        std::vector<double> npts_a(2 * m), npts_b(2 * m);
        for (std::size_t k = 0; k < m; ++k) {
            const auto ia = static_cast<std::size_t>(pr.matches[k].first);
            const auto ib = static_cast<std::size_t>(pr.matches[k].second);
            pts_a[2 * k + 0] = keypoints_views[pr.view_a][2 * ia + 0];
            pts_a[2 * k + 1] = keypoints_views[pr.view_a][2 * ia + 1];
            pts_b[2 * k + 0] = keypoints_views[pr.view_b][2 * ib + 0];
            pts_b[2 * k + 1] = keypoints_views[pr.view_b][2 * ib + 1];
            npts_a[2 * k + 0] = norm_kps[pr.view_a][2 * ia + 0];
            npts_a[2 * k + 1] = norm_kps[pr.view_a][2 * ia + 1];
            npts_b[2 * k + 0] = norm_kps[pr.view_b][2 * ib + 0];
            npts_b[2 * k + 1] = norm_kps[pr.view_b][2 * ib + 1];
        }

        UsacOptions opt;
        opt.threshold = max_reproj_err;
        opt.confidence = 0.999;
        opt.max_iterations = 800;
        opt.score = UsacScore::magsac_pp;
        opt.sampler = UsacSampler::prosac;

        const auto e_res = find_essential_matrix_5pt(pts_a.data(), pts_b.data(), m, K, K, opt);
        if (!e_res.success || e_res.inlier_count < min_inliers) continue;

        const auto rp = recover_pose(
            e_res.model.data(), pts_a.data(), pts_b.data(), m, K, K, e_res.inliers.data(), 500.0);
        if (!rp.success || static_cast<std::size_t>(rp.inlier_count) < min_inliers) continue;

        constexpr double I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        constexpr double Z3[3] = {0, 0, 0};
        double P1[12]{}, P2[12]{};
        build_proj_matrix(I3, Z3, P1);
        build_proj_matrix(rp.R.data(), rp.t.data(), P2);

        std::vector<double> pts3d(3 * m);
        if (!triangulate_points(P1, P2, npts_a.data(), npts_b.data(), m, pts3d.data())) continue;

        double C2[3]{};
        cam_center_from_Rt(rp.R.data(), rp.t.data(), C2);

        std::vector<double> parallaxes;
        std::vector<std::pair<std::size_t, std::array<double, 3>>> good_pts;
        parallaxes.reserve(m);
        good_pts.reserve(m);

        for (std::size_t k = 0; k < m; ++k) {
            if (!rp.mask[k]) continue;
            const double* X = pts3d.data() + 3 * k;
            double e1 = 0.0, e2 = 0.0;
            if (!project_and_error(X, I3, Z3, K, pts_a[2 * k], pts_a[2 * k + 1], e1)) continue;
            if (!project_and_error(X, rp.R.data(), rp.t.data(), K, pts_b[2 * k], pts_b[2 * k + 1], e2)) continue;
            if (e1 > max_err_sq || e2 > max_err_sq) continue;
            const double ang = compute_parallax_angle(X, Z3, C2);
            parallaxes.push_back(ang);
            good_pts.push_back({k, {X[0], X[1], X[2]}});
        }

        if (good_pts.size() < min_inliers) continue;
        std::sort(parallaxes.begin(), parallaxes.end());
        const double med_par = parallaxes[parallaxes.size() / 2];
        const double parallax_weight = (med_par >= 0.015) ? std::min(med_par, 0.35) : (0.1 * med_par);
        const double score = static_cast<double>(good_pts.size()) * parallax_weight;
        if (score > best_score) {
            best_score = score;
            best_pid = pid;
            best_R = rp.R;
            best_t = rp.t;
            best_init_pts = std::move(good_pts);
        }
    }

    if (best_pid >= pairs.size()) {
        return result;
    }

    // Track state across views
    std::vector<bool> registered(n_views, false);
    std::vector<bool> failed(n_views, false);
    std::vector<std::array<double, 3>> rvec_views(n_views);
    std::vector<std::array<double, 3>> tvec_views(n_views);
    std::vector<std::array<double, 9>> R_views(n_views, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    std::vector<std::vector<std::int64_t>> kp_to_pt(n_views);
    for (std::size_t v = 0; v < n_views; ++v) {
        kp_to_pt[v].assign(keypoint_counts[v], -1);
    }

    std::vector<double> points3d;
    std::vector<std::size_t> reg_order;

    const std::size_t v0 = pairs[best_pid].view_a;
    const std::size_t v1 = pairs[best_pid].view_b;
    registered[v0] = true;
    registered[v1] = true;
    reg_order.push_back(v0);
    reg_order.push_back(v1);

    rvec_views[v0] = {0.0, 0.0, 0.0};
    tvec_views[v0] = {0.0, 0.0, 0.0};
    R_views[v1] = best_R;
    slimcv::lie::so3_log(best_R.data(), rvec_views[v1].data());
    tvec_views[v1] = best_t;

    for (const auto& item : best_init_pts) {
        const std::size_t k = item.first;
        const auto ia = static_cast<std::size_t>(pairs[best_pid].matches[k].first);
        const auto ib = static_cast<std::size_t>(pairs[best_pid].matches[k].second);
        if (kp_to_pt[v0][ia] >= 0 || kp_to_pt[v1][ib] >= 0) continue;
        const auto pt_id = static_cast<std::int64_t>(points3d.size() / 3);
        points3d.push_back(item.second[0]);
        points3d.push_back(item.second[1]);
        points3d.push_back(item.second[2]);
        kp_to_pt[v0][ia] = pt_id;
        kp_to_pt[v1][ib] = pt_id;
    }

    auto run_ba = [&](std::size_t iters, slimcv::optimize::RobustLoss loss, double f_scale) {
        if (iters == 0 || points3d.empty() || reg_order.size() < 2) return;

        // Map view_id -> dense cam_idx (with reg_order[0] = v0 fixed at index 0)
        std::vector<int> view_to_cam(n_views, -1);
        for (std::size_t c = 0; c < reg_order.size(); ++c) {
            view_to_cam[reg_order[c]] = static_cast<int>(c);
        }

        const std::size_t n_pts = points3d.size() / 3;
        std::vector<int> obs_cam;
        std::vector<int> obs_pt;
        std::vector<double> obs_uv;
        std::vector<std::size_t> pt_obs_count(n_pts, 0);

        for (std::size_t v : reg_order) {
            const int cam_idx = view_to_cam[v];
            for (std::size_t kp = 0; kp < keypoint_counts[v]; ++kp) {
                const std::int64_t pt_id = kp_to_pt[v][kp];
                if (pt_id < 0) continue;
                const double* X = points3d.data() + static_cast<std::size_t>(pt_id) * 3;
                const double u = keypoints_views[v][2 * kp + 0];
                const double v_px = keypoints_views[v][2 * kp + 1];
                double e_sq = 0.0;
                if (!project_and_error(X, R_views[v].data(), tvec_views[v].data(), K, u, v_px, e_sq)) {
                    kp_to_pt[v][kp] = -1;
                    continue;
                }
                obs_cam.push_back(cam_idx);
                obs_pt.push_back(static_cast<int>(pt_id));
                obs_uv.push_back(u);
                obs_uv.push_back(v_px);
                pt_obs_count[static_cast<std::size_t>(pt_id)] += 1;
            }
        }
        if (obs_cam.empty()) return;

        // Only pass active points with >= 1 observation to bundle_adjust
        std::vector<int> pt_remap(n_pts, -1);
        std::vector<double> active_pts;
        for (std::size_t p = 0; p < n_pts; ++p) {
            if (pt_obs_count[p] >= 2) {
                pt_remap[p] = static_cast<int>(active_pts.size() / 3);
                active_pts.push_back(points3d[3 * p + 0]);
                active_pts.push_back(points3d[3 * p + 1]);
                active_pts.push_back(points3d[3 * p + 2]);
            }
        }
        if (active_pts.empty()) return;

        std::vector<int> filt_cam, filt_pt;
        std::vector<double> filt_uv;
        for (std::size_t k = 0; k < obs_cam.size(); ++k) {
            const int np = pt_remap[static_cast<std::size_t>(obs_pt[k])];
            if (np >= 0) {
                filt_cam.push_back(obs_cam[k]);
                filt_pt.push_back(np);
                filt_uv.push_back(obs_uv[2 * k + 0]);
                filt_uv.push_back(obs_uv[2 * k + 1]);
            }
        }
        if (filt_cam.empty()) return;

        const std::size_t n_cams = reg_order.size();
        std::vector<double> init_rvecs(n_cams * 3), init_tvecs(n_cams * 3);
        for (std::size_t c = 0; c < n_cams; ++c) {
            const std::size_t v = reg_order[c];
            std::copy_n(rvec_views[v].data(), 3, init_rvecs.data() + 3 * c);
            std::copy_n(tvec_views[v].data(), 3, init_tvecs.data() + 3 * c);
        }

        BundleAdjustOptions ba_opts;
        ba_opts.model = DistortionModel::pinhole;
        ba_opts.fixed_cams = 1;
        ba_opts.optimize_intrinsics = false;
        ba_opts.optimize_distortion = false;
        ba_opts.loss = loss;
        ba_opts.f_scale = f_scale;
        ba_opts.max_iters = iters;
        ba_opts.ftol = 1e-10;
        ba_opts.xtol = 1e-10;
        ba_opts.gtol = 1e-10;

        const auto ba_res = bundle_adjust(
            n_cams, active_pts.size() / 3,
            init_rvecs.data(), init_tvecs.data(), K, empty_dist,
            active_pts.data(), filt_cam.size(),
            filt_cam.data(), filt_pt.data(), filt_uv.data(), ba_opts);

        for (std::size_t c = 0; c < n_cams; ++c) {
            const std::size_t v = reg_order[c];
            std::copy_n(ba_res.rvecs.data() + 3 * c, 3, rvec_views[v].data());
            std::copy_n(ba_res.tvecs.data() + 3 * c, 3, tvec_views[v].data());
            slimcv::lie::so3_exp(rvec_views[v].data(), R_views[v].data());
        }
        for (std::size_t p = 0; p < n_pts; ++p) {
            if (pt_remap[p] >= 0) {
                const std::size_t np = static_cast<std::size_t>(pt_remap[p]);
                points3d[3 * p + 0] = ba_res.points_3d[3 * np + 0];
                points3d[3 * p + 1] = ba_res.points_3d[3 * np + 1];
                points3d[3 * p + 2] = ba_res.points_3d[3 * np + 2];
            }
        }
    };

    auto triangulate_pair = [&](std::size_t pid) {
        const auto& pr = pairs[pid];
        const std::size_t va = pr.view_a;
        const std::size_t vb = pr.view_b;
        if (!registered[va] || !registered[vb]) return;

        // First link already-triangulated points observed in one view to the other
        for (const auto& m_pair : pr.matches) {
            const auto ia = static_cast<std::size_t>(m_pair.first);
            const auto ib = static_cast<std::size_t>(m_pair.second);
            const std::int64_t pa = kp_to_pt[va][ia];
            const std::int64_t pb = kp_to_pt[vb][ib];
            if (pa >= 0 && pb < 0) {
                double e_sq = 0.0;
                if (project_and_error(points3d.data() + static_cast<std::size_t>(pa) * 3,
                                      R_views[vb].data(), tvec_views[vb].data(), K,
                                      keypoints_views[vb][2 * ib], keypoints_views[vb][2 * ib + 1], e_sq) &&
                    e_sq <= max_err_sq) {
                    kp_to_pt[vb][ib] = pa;
                }
            } else if (pb >= 0 && pa < 0) {
                double e_sq = 0.0;
                if (project_and_error(points3d.data() + static_cast<std::size_t>(pb) * 3,
                                      R_views[va].data(), tvec_views[va].data(), K,
                                      keypoints_views[va][2 * ia], keypoints_views[va][2 * ia + 1], e_sq) &&
                    e_sq <= max_err_sq) {
                    kp_to_pt[va][ia] = pb;
                }
            }
        }

        // Now collect un-triangulated pairs
        std::vector<std::size_t> cand_ia, cand_ib;
        std::vector<double> na, nb;
        for (const auto& m_pair : pr.matches) {
            const auto ia = static_cast<std::size_t>(m_pair.first);
            const auto ib = static_cast<std::size_t>(m_pair.second);
            if (kp_to_pt[va][ia] < 0 && kp_to_pt[vb][ib] < 0) {
                cand_ia.push_back(ia);
                cand_ib.push_back(ib);
                na.push_back(norm_kps[va][2 * ia + 0]);
                na.push_back(norm_kps[va][2 * ia + 1]);
                nb.push_back(norm_kps[vb][2 * ib + 0]);
                nb.push_back(norm_kps[vb][2 * ib + 1]);
            }
        }
        if (cand_ia.empty()) return;

        double Pa[12]{}, Pb[12]{};
        build_proj_matrix(R_views[va].data(), tvec_views[va].data(), Pa);
        build_proj_matrix(R_views[vb].data(), tvec_views[vb].data(), Pb);

        std::vector<double> tri3d(3 * cand_ia.size());
        if (!triangulate_points(Pa, Pb, na.data(), nb.data(), cand_ia.size(), tri3d.data())) {
            return;
        }

        double Ca[3]{}, Cb[3]{};
        cam_center_from_Rt(R_views[va].data(), tvec_views[va].data(), Ca);
        cam_center_from_Rt(R_views[vb].data(), tvec_views[vb].data(), Cb);

        for (std::size_t k = 0; k < cand_ia.size(); ++k) {
            const std::size_t ia = cand_ia[k];
            const std::size_t ib = cand_ib[k];
            if (kp_to_pt[va][ia] >= 0 || kp_to_pt[vb][ib] >= 0) continue;

            const double* X = tri3d.data() + 3 * k;
            double ea = 0.0, eb = 0.0;
            if (!project_and_error(X, R_views[va].data(), tvec_views[va].data(), K,
                                   keypoints_views[va][2 * ia], keypoints_views[va][2 * ia + 1], ea)) {
                continue;
            }
            if (!project_and_error(X, R_views[vb].data(), tvec_views[vb].data(), K,
                                   keypoints_views[vb][2 * ib], keypoints_views[vb][2 * ib + 1], eb)) {
                continue;
            }
            if (ea > max_err_sq || eb > max_err_sq) continue;
            if (compute_parallax_angle(X, Ca, Cb) < 0.008) continue;

            const auto pt_id = static_cast<std::int64_t>(points3d.size() / 3);
            points3d.push_back(X[0]);
            points3d.push_back(X[1]);
            points3d.push_back(X[2]);
            kp_to_pt[va][ia] = pt_id;
            kp_to_pt[vb][ib] = pt_id;
        }
    };

    // Initial 2-view BA
    run_ba(std::max<std::size_t>(10, ba_iters / 2), slimcv::optimize::RobustLoss::huber,
           std::max(1.0, max_reproj_err * 0.5));

    // 2. Incremental Next-Best-View loop
    const std::size_t min_pnp_corrs = std::min<std::size_t>(min_inliers, 6);
    while (reg_order.size() < n_views) {
        std::size_t best_u = n_views;
        std::vector<std::pair<std::int64_t, std::size_t>> best_corrs; // (pt_id, kp_u)

        for (std::size_t u = 0; u < n_views; ++u) {
            if (registered[u] || failed[u]) continue;
            // Collect unique pt_id -> kp_u
            std::unordered_map<std::int64_t, std::size_t> pt_to_kp;
            for (std::size_t pid : view_pairs[u]) {
                const auto& pr = pairs[pid];
                const bool u_is_a = (pr.view_a == u);
                const std::size_t other_v = u_is_a ? pr.view_b : pr.view_a;
                if (!registered[other_v]) continue;

                for (const auto& m_pair : pr.matches) {
                    const auto kp_u = static_cast<std::size_t>(u_is_a ? m_pair.first : m_pair.second);
                    const auto kp_r = static_cast<std::size_t>(u_is_a ? m_pair.second : m_pair.first);
                    const std::int64_t pt_id = kp_to_pt[other_v][kp_r];
                    if (pt_id >= 0 && pt_to_kp.find(pt_id) == pt_to_kp.end()) {
                        pt_to_kp.emplace(pt_id, kp_u);
                    }
                }
            }
            if (pt_to_kp.size() > best_corrs.size()) {
                best_u = u;
                best_corrs.assign(pt_to_kp.begin(), pt_to_kp.end());
            }
        }

        if (best_u >= n_views || best_corrs.size() < min_pnp_corrs) {
            break;
        }

        const std::size_t nc = best_corrs.size();
        std::vector<double> obj_pts(3 * nc), img_pts(2 * nc);
        for (std::size_t k = 0; k < nc; ++k) {
            const auto pt_id = static_cast<std::size_t>(best_corrs[k].first);
            const std::size_t kp_u = best_corrs[k].second;
            obj_pts[3 * k + 0] = points3d[3 * pt_id + 0];
            obj_pts[3 * k + 1] = points3d[3 * pt_id + 1];
            obj_pts[3 * k + 2] = points3d[3 * pt_id + 2];
            img_pts[2 * k + 0] = keypoints_views[best_u][2 * kp_u + 0];
            img_pts[2 * k + 1] = keypoints_views[best_u][2 * kp_u + 1];
        }

        UsacOptions pnp_opt;
        pnp_opt.threshold = max_reproj_err;
        pnp_opt.confidence = 0.999;
        pnp_opt.max_iterations = 600;
        pnp_opt.score = UsacScore::magsac_pp;
        pnp_opt.sampler = UsacSampler::prosac;

        PnpResult pnp = solve_pnp_p3p(
            obj_pts.data(), img_pts.data(), nc, K, empty_dist, DistortionModel::pinhole, true, pnp_opt);
        if (!pnp.success) {
            pnp = solve_pnp_sqpnp(obj_pts.data(), img_pts.data(), nc, K, empty_dist, DistortionModel::pinhole);
        }
        if (!pnp.success) {
            failed[best_u] = true;
            continue;
        }

        // Gather inliers under P3P / SQPnP pose
        std::vector<std::size_t> inlier_k;
        std::vector<double> in_obj, in_img;
        for (std::size_t k = 0; k < nc; ++k) {
            double e_sq = 0.0;
            if (project_and_error(obj_pts.data() + 3 * k, pnp.R.data(), pnp.tvec.data(), K,
                                  img_pts[2 * k], img_pts[2 * k + 1], e_sq) &&
                e_sq <= max_err_sq) {
                inlier_k.push_back(k);
                in_obj.push_back(obj_pts[3 * k + 0]);
                in_obj.push_back(obj_pts[3 * k + 1]);
                in_obj.push_back(obj_pts[3 * k + 2]);
                in_img.push_back(img_pts[2 * k + 0]);
                in_img.push_back(img_pts[2 * k + 1]);
            }
        }
        if (inlier_k.size() < min_pnp_corrs) {
            failed[best_u] = true;
            continue;
        }

        // Refine on inliers with SQPnP + pose-only LM
        double best_rvec[3] = {pnp.rvec[0], pnp.rvec[1], pnp.rvec[2]};
        double best_tvec[3] = {pnp.tvec[0], pnp.tvec[1], pnp.tvec[2]};
        double best_R_u[9]{};
        std::copy_n(pnp.R.data(), 9, best_R_u);

        const auto sq = solve_pnp_sqpnp(
            in_obj.data(), in_img.data(), inlier_k.size(), K, empty_dist, DistortionModel::pinhole);
        if (sq.success) {
            double sq_rvec[3] = {sq.rvec[0], sq.rvec[1], sq.rvec[2]};
            double sq_tvec[3] = {sq.tvec[0], sq.tvec[1], sq.tvec[2]};
            polish_pnp_pose(in_obj.data(), in_img.data(), inlier_k.size(), K, sq_rvec, sq_tvec);
            double sq_R[9]{};
            slimcv::lie::so3_exp(sq_rvec, sq_R);

            // Compare inlier RMSE
            double err_p3p = 0.0, err_sq = 0.0;
            bool ok_sq = true;
            for (std::size_t i = 0; i < inlier_k.size(); ++i) {
                double e1 = 0.0, e2 = 0.0;
                project_and_error(in_obj.data() + 3 * i, best_R_u, best_tvec, K,
                                  in_img[2 * i], in_img[2 * i + 1], e1);
                if (!project_and_error(in_obj.data() + 3 * i, sq_R, sq_tvec, K,
                                       in_img[2 * i], in_img[2 * i + 1], e2)) {
                    ok_sq = false;
                    break;
                }
                err_p3p += e1;
                err_sq += e2;
            }
            if (ok_sq && err_sq <= err_p3p) {
                std::copy_n(sq_rvec, 3, best_rvec);
                std::copy_n(sq_tvec, 3, best_tvec);
                std::copy_n(sq_R, 9, best_R_u);
            }
        } else {
            polish_pnp_pose(in_obj.data(), in_img.data(), inlier_k.size(), K, best_rvec, best_tvec);
            slimcv::lie::so3_exp(best_rvec, best_R_u);
        }

        registered[best_u] = true;
        reg_order.push_back(best_u);
        std::copy_n(best_rvec, 3, rvec_views[best_u].data());
        std::copy_n(best_tvec, 3, tvec_views[best_u].data());
        std::copy_n(best_R_u, 9, R_views[best_u].data());

        for (std::size_t k : inlier_k) {
            const std::int64_t pt_id = best_corrs[k].first;
            const std::size_t kp_u = best_corrs[k].second;
            if (kp_to_pt[best_u][kp_u] < 0) {
                kp_to_pt[best_u][kp_u] = pt_id;
            }
        }

        // Triangulate new 3D points between best_u and all connected registered views
        for (std::size_t pid : view_pairs[best_u]) {
            triangulate_pair(pid);
        }

        // Incremental BA
        run_ba(std::max<std::size_t>(10, ba_iters / 2), slimcv::optimize::RobustLoss::huber,
               std::max(1.0, max_reproj_err * 0.5));
    }

    // Triangulate any remaining pairs among registered views
    for (std::size_t pid = 0; pid < pairs.size(); ++pid) {
        triangulate_pair(pid);
    }

    // Final BA pass with Huber loss
    run_ba(ba_iters, slimcv::optimize::RobustLoss::huber, std::max(1.0, max_reproj_err * 0.5));

    // Prune outlier observations
    for (std::size_t v : reg_order) {
        for (std::size_t kp = 0; kp < keypoint_counts[v]; ++kp) {
            const std::int64_t pt_id = kp_to_pt[v][kp];
            if (pt_id < 0) continue;
            double e_sq = 0.0;
            if (!project_and_error(points3d.data() + static_cast<std::size_t>(pt_id) * 3,
                                  R_views[v].data(), tvec_views[v].data(), K,
                                  keypoints_views[v][2 * kp], keypoints_views[v][2 * kp + 1], e_sq) ||
                e_sq > max_err_sq) {
                kp_to_pt[v][kp] = -1;
            }
        }
    }

    // Polish BA with trivial L2 loss on clean inliers
    run_ba(ba_iters, slimcv::optimize::RobustLoss::trivial, 1.0);

    // Compact points3d to those observed by >= 2 registered views
    const std::size_t raw_pts = points3d.size() / 3;
    std::vector<std::size_t> obs_counts(raw_pts, 0);
    for (std::size_t v : reg_order) {
        for (std::size_t kp = 0; kp < keypoint_counts[v]; ++kp) {
            const std::int64_t pt_id = kp_to_pt[v][kp];
            if (pt_id >= 0) obs_counts[static_cast<std::size_t>(pt_id)] += 1;
        }
    }

    std::vector<std::int64_t> pt_compact(raw_pts, -1);
    for (std::size_t p = 0; p < raw_pts; ++p) {
        if (obs_counts[p] >= 2) {
            pt_compact[p] = static_cast<std::int64_t>(result.points3d.size() / 3);
            result.points3d.push_back(points3d[3 * p + 0]);
            result.points3d.push_back(points3d[3 * p + 1]);
            result.points3d.push_back(points3d[3 * p + 2]);
        }
    }

    // Build sorted registered_views and final poses
    std::vector<std::int64_t> reg_sorted;
    reg_sorted.reserve(reg_order.size());
    for (std::size_t v : reg_order) {
        reg_sorted.push_back(static_cast<std::int64_t>(v));
        double* pose = result.poses.data() + v * 16;
        pose[0] = R_views[v][0]; pose[1] = R_views[v][1]; pose[2]  = R_views[v][2]; pose[3]  = tvec_views[v][0];
        pose[4] = R_views[v][3]; pose[5] = R_views[v][4]; pose[6]  = R_views[v][5]; pose[7]  = tvec_views[v][1];
        pose[8] = R_views[v][6]; pose[9] = R_views[v][7]; pose[10] = R_views[v][8]; pose[11] = tvec_views[v][2];
        pose[12] = 0.0; pose[13] = 0.0; pose[14] = 0.0; pose[15] = 1.0;
    }
    std::sort(reg_sorted.begin(), reg_sorted.end());
    result.registered_views = std::move(reg_sorted);

    // Build final observation arrays and compute exact reproj_rmse
    double sq_sum = 0.0;
    std::size_t n_final_obs = 0;
    for (std::int64_t v_i64 : result.registered_views) {
        const auto v = static_cast<std::size_t>(v_i64);
        for (std::size_t kp = 0; kp < keypoint_counts[v]; ++kp) {
            const std::int64_t old_pt = kp_to_pt[v][kp];
            if (old_pt < 0) continue;
            const std::int64_t new_pt = pt_compact[static_cast<std::size_t>(old_pt)];
            if (new_pt < 0) continue;
            double e_sq = 0.0;
            if (!project_and_error(result.points3d.data() + static_cast<std::size_t>(new_pt) * 3,
                                  R_views[v].data(), tvec_views[v].data(), K,
                                  keypoints_views[v][2 * kp], keypoints_views[v][2 * kp + 1], e_sq)) {
                continue;
            }
            result.camera_indices.push_back(v_i64);
            result.point_indices.push_back(new_pt);
            sq_sum += e_sq;
            ++n_final_obs;
        }
    }
    result.reproj_rmse = (n_final_obs > 0) ? std::sqrt(sq_sum / static_cast<double>(n_final_obs)) : 0.0;
    return result;
}

}  // namespace slimcv::calib3d
