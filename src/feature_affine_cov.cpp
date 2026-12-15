#include "slimcv/feature_affine_cov.hpp"
#include "slimcv/corner_response.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/hessian.hpp"
#include "slimcv/hessian_det.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/structure_tensor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

std::vector<double> make_gaussian_weights(double sigma, double truncate = 3.5) {
    const double raw_r = std::floor(sigma * truncate + 0.5);
    const std::size_t radius = (raw_r < 1.0) ? std::size_t{1} : static_cast<std::size_t>(raw_r);
    const std::size_t len = 2 * radius + 1;
    std::vector<double> weights(len, 0.0);
    weights[radius] = 1.0;
    double sum = 1.0;
    const double inv_s2 = (sigma > 1e-12) ? (1.0 / (sigma * sigma)) : 1.0;
    for (std::size_t k = 1; k <= radius; ++k) {
        const double dk = static_cast<double>(k);
        const double w = std::exp(-0.5 * dk * dk * inv_s2);
        weights[radius - k] = w;
        weights[radius + k] = w;
        sum += 2.0 * w;
    }
    for (double& w : weights) {
        w /= sum;
    }
    return weights;
}

std::vector<GaussianPass> make_2d_gaussian_passes(double sigma, GaussianBorder border, double truncate = 3.5) {
    auto w = make_gaussian_weights(sigma, truncate);
    std::vector<GaussianPass> passes(2);
    passes[0].axis = 0;
    passes[0].weights = w;
    passes[0].border = border;
    passes[1].axis = 1;
    passes[1].weights = std::move(w);
    passes[1].border = border;
    return passes;
}

struct ScaleLevel {
    double sigma = 0.0;
    double sigma_d = 0.0;
    std::vector<double> smoothed;
    std::vector<double> response;
    std::vector<double> log_mag;
};

struct Candidate {
    double row = 0.0;
    double col = 0.0;
    double sigma = 0.0;
    double response = 0.0;
};

struct RefinedRegion {
    double row = 0.0;
    double col = 0.0;
    std::array<double, 4> shape{};
    double response = 0.0;
};

void matmul_2x2(const std::array<double, 4>& a, const std::array<double, 4>& b, std::array<double, 4>& out) noexcept {
    out[0] = a[0] * b[0] + a[1] * b[2];
    out[1] = a[0] * b[1] + a[1] * b[3];
    out[2] = a[2] * b[0] + a[3] * b[2];
    out[3] = a[2] * b[1] + a[3] * b[3];
}

void matmul_2x2_abt(const std::array<double, 4>& a, const std::array<double, 4>& b, std::array<double, 4>& out) noexcept {
    out[0] = a[0] * b[0] + a[1] * b[1];
    out[1] = a[0] * b[2] + a[1] * b[3];
    out[2] = a[2] * b[0] + a[3] * b[1];
    out[3] = a[2] * b[2] + a[3] * b[3];
}

bool compute_subpixel_step_3x3(const double* patch_resp, std::size_t pitch, std::size_t cy, std::size_t cx,
                               double& dr_out, double& dc_out) noexcept {
    const std::size_t c = cy * pitch + cx;
    const double v_c = patch_resp[c];
    const double v_n = patch_resp[c - pitch];
    const double v_s = patch_resp[c + pitch];
    const double v_w = patch_resp[c - 1];
    const double v_e = patch_resp[c + 1];
    const double v_nw = patch_resp[c - pitch - 1];
    const double v_ne = patch_resp[c - pitch + 1];
    const double v_sw = patch_resp[c + pitch - 1];
    const double v_se = patch_resp[c + pitch + 1];

    const double g_r = 0.5 * (v_s - v_n);
    const double g_c = 0.5 * (v_e - v_w);
    const double h_rr = v_s + v_n - 2.0 * v_c;
    const double h_cc = v_e + v_w - 2.0 * v_c;
    const double h_rc = 0.25 * (v_se - v_sw - v_ne + v_nw);

    // Must be locally concave (negative definite Hessian) for a maximum
    const double det_h = h_rr * h_cc - h_rc * h_rc;
    if (!(h_rr < -1e-18 && det_h > 1e-18)) {
        return false;
    }
    const double dr = -(h_cc * g_r - h_rc * g_c) / det_h;
    const double dc = -(h_rr * g_c - h_rc * g_r) / det_h;
    if (!std::isfinite(dr) || !std::isfinite(dc) || (dr * dr + dc * dc) > 0.5) {
        return false;
    }
    dr_out = dr;
    dc_out = dc;
    return true;
}

} // namespace

AffineRegionResult detect_affine_regions(
    const double* image,
    std::size_t rows,
    std::size_t cols,
    AffineRegionMethod method,
    double threshold,
    int max_iters,
    double sigma_init,
    std::size_t max_regions) {

    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw std::invalid_argument("detect_affine_regions: threshold must be finite and non-negative");
    }
    if (max_iters < 1) {
        throw std::invalid_argument("detect_affine_regions: max_iters must be >= 1");
    }
    if (!std::isfinite(sigma_init) || sigma_init <= 0.0) {
        throw std::invalid_argument("detect_affine_regions: sigma_init must be finite and positive");
    }

    AffineRegionResult result;
    if (rows == 0 || cols == 0 || max_regions == 0) {
        return result;
    }
    if (!image) {
        throw std::invalid_argument("detect_affine_regions: image pointer cannot be null");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::overflow_error("detect_affine_regions: image dimensions overflow");
    }
    const std::size_t n = rows * cols;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("detect_affine_regions: image must contain only finite values");
        }
    }
    if (rows < 3 || cols < 3) {
        return result;
    }

    // Build multi-scale representation
    const std::vector<std::size_t> img_shape{rows, cols};
    const std::vector<GaussianBorder> reflect_borders{GaussianBorder::reflect, GaussianBorder::reflect};
    const double max_sigma = std::max(sigma_init, 0.25 * static_cast<double>(std::min(rows, cols)));
    constexpr double kScaleStep = 1.25;
    constexpr int kMaxScales = 6;

    std::vector<ScaleLevel> levels;
    {
        double s = sigma_init;
        for (int idx = 0; idx < kMaxScales; ++idx) {
            if (idx > 0 && s > max_sigma) {
                break;
            }
            ScaleLevel lvl;
            lvl.sigma = s;
            lvl.sigma_d = 0.7 * s;
            lvl.smoothed.resize(n);
            lvl.response.resize(n);
            lvl.log_mag.resize(n);

            const auto smooth_passes = make_2d_gaussian_passes(lvl.sigma_d, GaussianBorder::reflect, 3.5);
            gaussian_nd_into(image, lvl.smoothed.data(), PixelType::float64, PixelType::float64,
                             img_shape, smooth_passes, true);

            // Compute Hessian on smoothed image for LoG scale selection (and Hessian-Affine response)
            std::vector<double> h_rr(n), h_rc(n), h_cc(n);
            void* h_ptrs[3] = {h_rr.data(), h_rc.data(), h_cc.data()};
            if (!hessian_matrix_into(lvl.smoothed.data(), PixelType::float64, h_ptrs, img_shape, {{}}, false)) {
                throw std::runtime_error("detect_affine_regions: hessian_matrix_into failed");
            }
            const double s2 = s * s;
            for (std::size_t i = 0; i < n; ++i) {
                lvl.log_mag[i] = std::abs(s2 * (h_rr[i] + h_cc[i]));
            }

            if (method == AffineRegionMethod::harris_affine) {
                std::vector<double> st_rr(n), st_rc(n), st_cc(n);
                void* st_ptrs[3] = {st_rr.data(), st_rc.data(), st_cc.data()};
                const auto int_passes = make_2d_gaussian_passes(s, GaussianBorder::reflect, 3.5);
                if (!structure_tensor_into(lvl.smoothed.data(), PixelType::float64, st_ptrs,
                                           img_shape, int_passes, reflect_borders)) {
                    throw std::runtime_error("detect_affine_regions: structure_tensor_into failed");
                }
                const double scale_norm = (lvl.sigma_d * lvl.sigma_d) / 64.0;
                for (std::size_t i = 0; i < n; ++i) {
                    st_rr[i] *= scale_norm;
                    st_rc[i] *= scale_norm;
                    st_cc[i] *= scale_norm;
                }
                const void* st_const[3] = {st_rr.data(), st_rc.data(), st_cc.data()};
                if (!corner_response_into(st_const, lvl.response.data(), nullptr, n, false,
                                          CornerResponse::harris, 0.04, false)) {
                    throw std::runtime_error("detect_affine_regions: corner_response_into failed");
                }
            } else {
                const void* h_const[3] = {h_rr.data(), h_rc.data(), h_cc.data()};
                if (!hessian_det_from_fields_into(h_const, lvl.response.data(), n, 2, false)) {
                    throw std::runtime_error("detect_affine_regions: hessian_det_from_fields_into failed");
                }
                const double s4 = s2 * s2;
                for (std::size_t i = 0; i < n; ++i) {
                    lvl.response[i] *= s4;
                }
            }

            levels.push_back(std::move(lvl));
            s *= kScaleStep;
        }
    }

    // Extract initial 2D spatial maxima with scale-space LoG extremum filtering
    const double init_thresh = threshold * 0.25;
    std::vector<Candidate> candidates;
    const std::size_t n_levels = levels.size();
    for (std::size_t s = 0; s < n_levels; ++s) {
        const auto& resp = levels[s].response;
        const auto& logm = levels[s].log_mag;
        for (std::size_t r = 1; r + 1 < rows; ++r) {
            for (std::size_t c = 1; c + 1 < cols; ++c) {
                const std::size_t idx = r * cols + c;
                const double v = resp[idx];
                if (v <= init_thresh) {
                    continue;
                }
                bool is_max = true;
                for (int dr = -1; dr <= 1 && is_max; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const std::size_t ni = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(r) + dr) * cols
                                             + static_cast<std::size_t>(static_cast<std::ptrdiff_t>(c) + dc);
                        if (resp[ni] > v || (resp[ni] == v && ni < idx)) {
                            is_max = false;
                            break;
                        }
                    }
                }
                if (!is_max) {
                    continue;
                }
                if (n_levels > 1) {
                    const double lv = logm[idx];
                    if (s > 0 && levels[s - 1].log_mag[idx] > lv) {
                        continue;
                    }
                    if (s + 1 < n_levels && levels[s + 1].log_mag[idx] > lv) {
                        continue;
                    }
                }
                candidates.push_back(Candidate{
                    static_cast<double>(r),
                    static_cast<double>(c),
                    levels[s].sigma,
                    v
                });
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.response > b.response;
    });
    const std::size_t max_cands = std::max<std::size_t>(max_regions * 3, 512);
    if (candidates.size() > max_cands) {
        candidates.resize(max_cands);
    }

    // Normalized patch buffers (17 x 17, integration sigma_norm_I = 2.5)
    constexpr std::size_t kRadius = 8;
    constexpr std::size_t kPatch = 2 * kRadius + 1;
    constexpr std::size_t kPatchN = kPatch * kPatch;
    constexpr std::size_t kCenter = kRadius * kPatch + kRadius;
    constexpr double kSigmaNormI = 2.5;
    const std::vector<std::size_t> patch_shape{kPatch, kPatch};
    const std::vector<GaussianBorder> patch_borders{GaussianBorder::nearest, GaussianBorder::nearest};
    const auto patch_st_passes = make_2d_gaussian_passes(kSigmaNormI, GaussianBorder::nearest, 3.0);

    std::vector<double> map_y(kPatchN), map_x(kPatchN), patch(kPatchN);
    std::vector<double> pst_rr(kPatchN), pst_rc(kPatchN), pst_cc(kPatchN), patch_resp(kPatchN);
    void* pst_ptrs[3] = {pst_rr.data(), pst_rc.data(), pst_cc.data()};
    const void* pst_const[3] = {pst_rr.data(), pst_rc.data(), pst_cc.data()};
    std::vector<double> ph_rr(kPatchN), ph_rc(kPatchN), ph_cc(kPatchN);
    void* ph_ptrs[3] = {ph_rr.data(), ph_rc.data(), ph_cc.data()};

    std::vector<RefinedRegion> refined;
    refined.reserve(candidates.size());

    for (const auto& cand : candidates) {
        double r = cand.row;
        double c = cand.col;
        const double sigma = cand.sigma;
        const double h = sigma / kSigmaNormI;
        std::array<double, 4> U{1.0, 0.0, 0.0, 1.0};

        bool valid = true;
        double final_response = 0.0;

        auto sample_and_eval = [&](bool need_resp) -> bool {
            // Choose pyramid level to prevent aliasing when sampling step > 1.25
            std::array<double, 4> UUt{};
            matmul_2x2_abt(U, U, UUt);
            std::array<double, 2> u_evals{};
            std::array<double, 4> u_evecs{};
            if (!linalg::eigh(UUt.data(), 2, u_evals.data(), u_evecs.data())) {
                return false;
            }
            const double min_step = h * std::sqrt(std::max(0.0, u_evals[0]));
            const double* src_img = image;
            if (min_step > 1.25 && !levels.empty()) {
                const double target_sd = 0.6 * min_step;
                double best_diff = std::abs(0.0 - target_sd);
                for (const auto& lvl : levels) {
                    const double diff = std::abs(lvl.sigma_d - target_sd);
                    if (diff < best_diff) {
                        best_diff = diff;
                        src_img = lvl.smoothed.data();
                    }
                }
            }

            for (std::size_t py = 0; py < kPatch; ++py) {
                const double dr = (static_cast<double>(py) - static_cast<double>(kRadius)) * h;
                for (std::size_t px = 0; px < kPatch; ++px) {
                    const double dc = (static_cast<double>(px) - static_cast<double>(kRadius)) * h;
                    const std::size_t idx = py * kPatch + px;
                    map_y[idx] = r + U[0] * dr + U[1] * dc;
                    map_x[idx] = c + U[2] * dr + U[3] * dc;
                }
            }

            const RemapOptions r_opt{RemapOrder::linear, GaussianBorder::nearest, 0.0, false};
            if (!remap_2d_into(src_img, map_y.data(), map_x.data(), patch.data(),
                               PixelType::float64, PixelType::float64, PixelType::float64,
                               rows, cols, 1, kPatch, kPatch, r_opt)) {
                return false;
            }
            if (!structure_tensor_into(patch.data(), PixelType::float64, pst_ptrs,
                                       patch_shape, patch_st_passes, patch_borders)) {
                return false;
            }
            for (std::size_t i = 0; i < kPatchN; ++i) {
                pst_rr[i] /= 64.0;
                pst_rc[i] /= 64.0;
                pst_cc[i] /= 64.0;
            }
            if (need_resp) {
                if (method == AffineRegionMethod::harris_affine) {
                    if (!corner_response_into(pst_const, patch_resp.data(), nullptr, kPatchN, false,
                                              CornerResponse::harris, 0.04, false)) {
                        return false;
                    }
                } else {
                    if (!hessian_matrix_into(patch.data(), PixelType::float64, ph_ptrs, patch_shape, {{}}, false)) {
                        return false;
                    }
                    const void* ph_const[3] = {ph_rr.data(), ph_rc.data(), ph_cc.data()};
                    if (!hessian_det_from_fields_into(ph_const, patch_resp.data(), kPatchN, 2, false)) {
                        return false;
                    }
                    const double s4 = kSigmaNormI * kSigmaNormI * kSigmaNormI * kSigmaNormI;
                    for (std::size_t i = 0; i < kPatchN; ++i) {
                        patch_resp[i] *= s4;
                    }
                }
            }
            return true;
        };

        for (int it = 0; it < max_iters; ++it) {
            if (!sample_and_eval(true)) {
                valid = false;
                break;
            }

            const std::array<double, 4> mu{
                pst_rr[kCenter], pst_rc[kCenter],
                pst_rc[kCenter], pst_cc[kCenter]
            };
            std::array<double, 2> evals{};
            std::array<double, 4> evecs{};
            if (!linalg::eigh(mu.data(), 2, evals.data(), evecs.data())) {
                valid = false;
                break;
            }
            if (!std::isfinite(evals[0]) || !std::isfinite(evals[1]) ||
                evals[0] <= 1e-14 || evals[1] <= 1e-14) {
                valid = false;
                break;
            }
            const double ratio = evals[1] / evals[0];
            if (ratio > 64.0) {
                valid = false;
                break;
            }

            final_response = patch_resp[kCenter];

            // Optional subpixel spatial refinement in normalized frame
            if (it + 1 < max_iters) {
                double dr_n = 0.0, dc_n = 0.0;
                if (compute_subpixel_step_3x3(patch_resp.data(), kPatch, kRadius, kRadius, dr_n, dc_n)) {
                    const double nr = r + h * (U[0] * dr_n + U[1] * dc_n);
                    const double nc = c + h * (U[2] * dr_n + U[3] * dc_n);
                    if (nr >= 1.0 && nr <= static_cast<double>(rows - 2) &&
                        nc >= 1.0 && nc <= static_cast<double>(cols - 2)) {
                        r = nr;
                        c = nc;
                    }
                }
            }

            if ((1.0 - evals[0] / evals[1]) < 0.03) {
                break;
            }

            // Update U <- U * dU where dU = V * diag((l1/l0)^{1/4}, (l0/l1)^{1/4}) * V^T
            const double s0 = std::pow(ratio, 0.25);
            const double s1 = 1.0 / s0;
            const double v0r = evecs[0];
            const double v0c = evecs[2];
            const double v1r = evecs[1];
            const double v1c = evecs[3];

            const std::array<double, 4> dU{
                v0r * v0r * s0 + v1r * v1r * s1,
                v0r * v0c * s0 + v1r * v1c * s1,
                v0r * v0c * s0 + v1r * v1c * s1,
                v0c * v0c * s0 + v1c * v1c * s1
            };
            std::array<double, 4> U_next{};
            matmul_2x2(U, dU, U_next);

            double det_U = 0.0;
            if (!linalg::det(U_next.data(), 2, det_U) || !std::isfinite(det_U) || det_U <= 1e-12) {
                valid = false;
                break;
            }
            const double inv_sqrt_det = 1.0 / std::sqrt(det_U);
            for (double& x : U_next) {
                x *= inv_sqrt_det;
            }

            // Check eccentricity of U_next * U_next^T
            std::array<double, 4> UUt_next{};
            matmul_2x2_abt(U_next, U_next, UUt_next);
            std::array<double, 2> u_evals{};
            std::array<double, 4> u_evecs{};
            if (!linalg::eigh(UUt_next.data(), 2, u_evals.data(), u_evecs.data()) ||
                u_evals[0] <= 1e-12 || (u_evals[1] / u_evals[0]) > 64.0) {
                valid = false;
                break;
            }
            U = U_next;

            if (it + 1 == max_iters) {
                if (!sample_and_eval(true)) {
                    valid = false;
                    break;
                }
                final_response = patch_resp[kCenter];
            }
        }

        if (!valid || !std::isfinite(final_response) || final_response < threshold) {
            continue;
        }

        // Shape matrix M = (sigma^2 * U * U^T)^{-1} (SPD second-moment matrix)
        std::array<double, 4> S_mat{};
        matmul_2x2_abt(U, U, S_mat);
        const double s2 = sigma * sigma;
        for (double& x : S_mat) {
            x *= s2;
        }
        std::array<double, 4> M_shape{};
        if (!linalg::inv(S_mat.data(), 2, M_shape.data())) {
            continue;
        }
        const double off = 0.5 * (M_shape[1] + M_shape[2]);
        M_shape[1] = off;
        M_shape[2] = off;

        std::array<double, 2> m_evals{};
        std::array<double, 4> m_evecs{};
        if (!linalg::eigh(M_shape.data(), 2, m_evals.data(), m_evecs.data()) ||
            !std::isfinite(m_evals[0]) || !std::isfinite(m_evals[1]) || m_evals[0] <= 0.0) {
            continue;
        }

        refined.push_back(RefinedRegion{r, c, M_shape, final_response});
    }

    // Sort descending by response and deduplicate close regions
    std::sort(refined.begin(), refined.end(), [](const RefinedRegion& a, const RefinedRegion& b) {
        return a.response > b.response;
    });

    std::vector<RefinedRegion> kept;
    kept.reserve(std::min(refined.size(), max_regions));
    constexpr double kDupRadiusSq = 4.0;
    for (const auto& reg : refined) {
        bool dup = false;
        for (const auto& prev : kept) {
            const double dr = reg.row - prev.row;
            const double dc = reg.col - prev.col;
            if (dr * dr + dc * dc < kDupRadiusSq) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }
        kept.push_back(reg);
        if (kept.size() >= max_regions) {
            break;
        }
    }

    result.count = kept.size();
    result.keypoints.resize(result.count * 2);
    result.shapes.resize(result.count * 4);
    result.responses.resize(result.count);
    for (std::size_t i = 0; i < result.count; ++i) {
        result.keypoints[2 * i + 0] = kept[i].row;
        result.keypoints[2 * i + 1] = kept[i].col;
        result.shapes[4 * i + 0] = kept[i].shape[0];
        result.shapes[4 * i + 1] = kept[i].shape[1];
        result.shapes[4 * i + 2] = kept[i].shape[2];
        result.shapes[4 * i + 3] = kept[i].shape[3];
        result.responses[i] = kept[i].response;
    }

    return result;
}

} // namespace slimcv
