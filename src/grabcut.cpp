#include "slimcv/grabcut.hpp"

#include "slimcv/kmeans.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/maxflow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr std::size_t kGmmComponents = 5;
constexpr std::size_t kModelSize = kGmmComponents * (1 + 3 + 9); // 65 doubles
constexpr double kGrabCutGamma = 50.0;

struct Gmm3 {
    std::array<double, kGmmComponents> weights{};
    std::array<std::array<double, 3>, kGmmComponents> means{};
    std::array<std::array<double, 9>, kGmmComponents> covs{};
    std::array<std::array<double, 9>, kGmmComponents> inv_covs{};
    std::array<double, kGmmComponents> log_dets{};
};

inline bool is_fgd_label(std::uint8_t cls) noexcept {
    return cls == static_cast<std::uint8_t>(GrabCutClass::fgd) ||
           cls == static_cast<std::uint8_t>(GrabCutClass::pr_fgd);
}

void regularize_and_invert_cov(
    std::array<double, 9>& cov,
    std::array<double, 9>& inv_cov,
    double& log_det,
    double min_eig) {
    // Symmetrize first
    cov[1] = cov[3] = 0.5 * (cov[1] + cov[3]);
    cov[2] = cov[6] = 0.5 * (cov[2] + cov[6]);
    cov[5] = cov[7] = 0.5 * (cov[5] + cov[7]);

    cov[0] += min_eig;
    cov[4] += min_eig;
    cov[8] += min_eig;

    std::array<double, 9> chol{};
    bool ok = slimcv::linalg::cholesky(cov.data(), 3, chol.data(), false);
    if (ok) {
        if (!(chol[0] > 1e-15 && chol[4] > 1e-15 && chol[8] > 1e-15)) {
            ok = false;
        }
    }
    if (!ok) {
        std::array<double, 3> evals{};
        std::array<double, 9> evecs{};
        if (slimcv::linalg::eigh(cov.data(), 3, evals.data(), evecs.data(), true)) {
            for (double& ev : evals) {
                if (!std::isfinite(ev) || ev < min_eig) {
                    ev = min_eig;
                }
            }
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < 3; ++k) {
                        s += evecs[r * 3 + k] * evals[k] * evecs[c * 3 + k];
                    }
                    cov[r * 3 + c] = s;
                }
            }
            cov[1] = cov[3] = 0.5 * (cov[1] + cov[3]);
            cov[2] = cov[6] = 0.5 * (cov[2] + cov[6]);
            cov[5] = cov[7] = 0.5 * (cov[5] + cov[7]);
            ok = slimcv::linalg::cholesky(cov.data(), 3, chol.data(), false);
        }
    }
    if (!ok || !slimcv::linalg::inv(cov.data(), 3, inv_cov.data())) {
        cov = {min_eig, 0.0, 0.0, 0.0, min_eig, 0.0, 0.0, 0.0, min_eig};
        const double inv_val = 1.0 / min_eig;
        inv_cov = {inv_val, 0.0, 0.0, 0.0, inv_val, 0.0, 0.0, 0.0, inv_val};
        log_det = 3.0 * std::log(min_eig);
        return;
    }
    log_det = 2.0 * (std::log(chol[0]) + std::log(chol[4]) + std::log(chol[8]));
}

double component_nll(const Gmm3& gmm, std::size_t k, const double* rgb) noexcept {
    const double w = gmm.weights[k];
    if (!(w > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const double d0 = rgb[0] - gmm.means[k][0];
    const double d1 = rgb[1] - gmm.means[k][1];
    const double d2 = rgb[2] - gmm.means[k][2];
    const auto& ic = gmm.inv_covs[k];
    const double q =
        d0 * (ic[0] * d0 + ic[1] * d1 + ic[2] * d2) +
        d1 * (ic[3] * d0 + ic[4] * d1 + ic[5] * d2) +
        d2 * (ic[6] * d0 + ic[7] * d1 + ic[8] * d2);
    return -std::log(w) + 0.5 * gmm.log_dets[k] + 0.5 * std::max(0.0, q);
}

std::pair<std::size_t, double> best_component_nll(const Gmm3& gmm, const double* rgb) noexcept {
    std::size_t best_k = 0;
    double best_val = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        const double v = component_nll(gmm, k, rgb);
        if (v < best_val) {
            best_val = v;
            best_k = k;
        }
    }
    return {best_k, best_val};
}

void pack_gmm(const Gmm3& gmm, std::vector<double>& out) {
    out.assign(kModelSize, 0.0);
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        out[k] = gmm.weights[k];
        for (std::size_t d = 0; d < 3; ++d) {
            out[kGmmComponents + k * 3 + d] = gmm.means[k][d];
        }
        for (std::size_t j = 0; j < 9; ++j) {
            out[kGmmComponents + kGmmComponents * 3 + k * 9 + j] = gmm.covs[k][j];
        }
    }
}

void unpack_gmm(const double* in, Gmm3& gmm, double min_eig) {
    double weight_sum = 0.0;
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        const double w = in[k];
        if (!std::isfinite(w) || w < 0.0) {
            throw std::invalid_argument("GrabCut GMM weights must be finite and non-negative");
        }
        gmm.weights[k] = w;
        weight_sum += w;
        for (std::size_t d = 0; d < 3; ++d) {
            const double m = in[kGmmComponents + k * 3 + d];
            if (!std::isfinite(m)) {
                throw std::invalid_argument("GrabCut GMM means must be finite");
            }
            gmm.means[k][d] = m;
        }
        for (std::size_t j = 0; j < 9; ++j) {
            const double c = in[kGmmComponents + kGmmComponents * 3 + k * 9 + j];
            if (!std::isfinite(c)) {
                throw std::invalid_argument("GrabCut GMM covariances must be finite");
            }
            gmm.covs[k][j] = c;
        }
        if (w > 0.0) {
            regularize_and_invert_cov(gmm.covs[k], gmm.inv_covs[k], gmm.log_dets[k], min_eig);
        }
    }
    if (!(weight_sum > 0.0)) {
        throw std::invalid_argument("GrabCut GMM must have positive total weight");
    }
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        gmm.weights[k] /= weight_sum;
    }
}

void fit_gmm_from_assignments(
    const double* samples,
    std::size_t n_samples,
    const std::int64_t* comp_ids,
    Gmm3& gmm,
    double min_eig) {
    if (n_samples == 0) {
        return;
    }
    std::array<std::size_t, kGmmComponents> counts{};
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        gmm.weights[k] = 0.0;
        gmm.means[k] = {0.0, 0.0, 0.0};
        gmm.covs[k].fill(0.0);
    }

    for (std::size_t i = 0; i < n_samples; ++i) {
        const auto k = static_cast<std::size_t>(comp_ids[i]);
        const double* p = samples + i * 3;
        counts[k]++;
        gmm.means[k][0] += p[0];
        gmm.means[k][1] += p[1];
        gmm.means[k][2] += p[2];
    }

    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        if (counts[k] > 0) {
            const double inv_n = 1.0 / static_cast<double>(counts[k]);
            gmm.means[k][0] *= inv_n;
            gmm.means[k][1] *= inv_n;
            gmm.means[k][2] *= inv_n;
        }
    }

    for (std::size_t i = 0; i < n_samples; ++i) {
        const auto k = static_cast<std::size_t>(comp_ids[i]);
        const double* p = samples + i * 3;
        const double d0 = p[0] - gmm.means[k][0];
        const double d1 = p[1] - gmm.means[k][1];
        const double d2 = p[2] - gmm.means[k][2];
        auto& c = gmm.covs[k];
        c[0] += d0 * d0; c[1] += d0 * d1; c[2] += d0 * d2;
        c[3] += d1 * d0; c[4] += d1 * d1; c[5] += d1 * d2;
        c[6] += d2 * d0; c[7] += d2 * d1; c[8] += d2 * d2;
    }

    const double inv_total = 1.0 / static_cast<double>(n_samples);
    for (std::size_t k = 0; k < kGmmComponents; ++k) {
        gmm.weights[k] = static_cast<double>(counts[k]) * inv_total;
        if (counts[k] > 0) {
            const double inv_n = 1.0 / static_cast<double>(counts[k]);
            for (double& v : gmm.covs[k]) {
                v *= inv_n;
            }
            regularize_and_invert_cov(gmm.covs[k], gmm.inv_covs[k], gmm.log_dets[k], min_eig);
        }
    }
}

void init_gmm_kmeans(
    const std::vector<double>& samples,
    Gmm3& gmm,
    double min_eig) {
    const std::size_t n_samples = samples.size() / 3;
    if (n_samples == 0) {
        throw std::invalid_argument("GrabCut requires non-empty foreground and background initialization");
    }
    const std::size_t k_eff = std::min(kGmmComponents, n_samples);
    std::vector<double> centers(k_eff * 3, 0.0);
    std::vector<std::int64_t> labels(n_samples, 0);

    kmeans_plusplus_init(samples.data(), n_samples, 3, k_eff, 0x4752414243555431ULL, centers.data());
    KMeansOptions opts;
    opts.max_iter = 20;
    opts.tol = 1e-6;
    kmeans_elkan(samples.data(), n_samples, 3, k_eff, centers.data(), labels.data(), opts);

    fit_gmm_from_assignments(samples.data(), n_samples, labels.data(), gmm, min_eig);
}

void learn_gmms_from_mask(
    const std::vector<double>& pixels_rgb,
    const std::vector<std::uint8_t>& mask,
    Gmm3& bgd_gmm,
    Gmm3& fgd_gmm,
    double min_eig) {
    const std::size_t n = mask.size();
    std::vector<double> bgd_samples;
    std::vector<double> fgd_samples;
    std::vector<std::int64_t> bgd_comp;
    std::vector<std::int64_t> fgd_comp;
    bgd_samples.reserve(n * 3 / 2);
    fgd_samples.reserve(n * 3 / 2);
    bgd_comp.reserve(n / 2);
    fgd_comp.reserve(n / 2);

    for (std::size_t i = 0; i < n; ++i) {
        const double* rgb = pixels_rgb.data() + i * 3;
        if (is_fgd_label(mask[i])) {
            fgd_samples.push_back(rgb[0]);
            fgd_samples.push_back(rgb[1]);
            fgd_samples.push_back(rgb[2]);
            fgd_comp.push_back(static_cast<std::int64_t>(best_component_nll(fgd_gmm, rgb).first));
        } else {
            bgd_samples.push_back(rgb[0]);
            bgd_samples.push_back(rgb[1]);
            bgd_samples.push_back(rgb[2]);
            bgd_comp.push_back(static_cast<std::int64_t>(best_component_nll(bgd_gmm, rgb).first));
        }
    }

    if (!bgd_comp.empty()) {
        fit_gmm_from_assignments(bgd_samples.data(), bgd_comp.size(), bgd_comp.data(), bgd_gmm, min_eig);
    }
    if (!fgd_comp.empty()) {
        fit_gmm_from_assignments(fgd_samples.data(), fgd_comp.size(), fgd_comp.data(), fgd_gmm, min_eig);
    }
}

double compute_gibbs_energy(
    std::size_t height,
    std::size_t width,
    const std::vector<double>& pixels_rgb,
    const std::vector<std::uint8_t>& mask,
    const Gmm3& bgd_gmm,
    const Gmm3& fgd_gmm,
    const std::vector<double>& right_caps,
    const std::vector<double>& down_caps,
    const std::vector<double>& diag1_caps,
    const std::vector<double>& diag2_caps) {
    double energy = 0.0;
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        const double* rgb = pixels_rgb.data() + i * 3;
        if (is_fgd_label(mask[i])) {
            energy += best_component_nll(fgd_gmm, rgb).second;
        } else {
            energy += best_component_nll(bgd_gmm, rgb).second;
        }
    }

    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t u = r * width + c;
            const bool u_fg = is_fgd_label(mask[u]);
            if (c + 1 < width) {
                const bool v_fg = is_fgd_label(mask[u + 1]);
                if (u_fg != v_fg) {
                    energy += right_caps[r * (width - 1) + c];
                }
            }
            if (r + 1 < height) {
                const bool v_fg = is_fgd_label(mask[u + width]);
                if (u_fg != v_fg) {
                    energy += down_caps[r * width + c];
                }
            }
            if (r + 1 < height && c + 1 < width) {
                const bool v_fg = is_fgd_label(mask[u + width + 1]);
                if (u_fg != v_fg) {
                    energy += diag1_caps[r * (width - 1) + c];
                }
                const bool u2_fg = is_fgd_label(mask[r * width + (c + 1)]);
                const bool v2_fg = is_fgd_label(mask[(r + 1) * width + c]);
                if (u2_fg != v2_fg) {
                    energy += diag2_caps[r * (width - 1) + c];
                }
            }
        }
    }
    return energy;
}

double compute_potts_energy(
    std::size_t height,
    std::size_t width,
    std::size_t n_labels,
    const double* unary_costs,
    const double* pair_right,
    bool right_compact,
    const double* pair_down,
    bool down_compact,
    const std::vector<std::int64_t>& labels) {
    (void)down_compact;
    double energy = 0.0;
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        energy += unary_costs[i * n_labels + static_cast<std::size_t>(labels[i])];
    }
    if (pair_right && width > 1) {
        const std::size_t stride = right_compact ? (width - 1) : width;
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c + 1 < width; ++c) {
                const std::size_t u = r * width + c;
                if (labels[u] != labels[u + 1]) {
                    energy += pair_right[r * stride + c];
                }
            }
        }
    }
    if (pair_down && height > 1) {
        for (std::size_t r = 0; r + 1 < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                const std::size_t u = r * width + c;
                if (labels[u] != labels[u + width]) {
                    energy += pair_down[r * width + c];
                }
            }
        }
    }
    return energy;
}

} // namespace

GrabCutResult grabcut(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    GrabCutMode mode,
    const GrabCutRect* rect,
    const std::uint8_t* mask_in,
    const double* bgd_model_in,
    const double* fgd_model_in,
    int iter_count) {
    if (!image || height == 0 || width == 0) {
        throw std::invalid_argument("grabcut requires a non-empty image");
    }
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("grabcut requires 1 or 3 image channels");
    }
    if (iter_count < 0) {
        throw std::invalid_argument("grabcut iter_count must be >= 0");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("grabcut image size overflows");
    }
    const std::size_t n = height * width;

    std::vector<double> pixels_rgb(n * 3);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < 3; ++d) {
            const double val = image[i * channels + (channels == 1 ? 0 : d)];
            if (!std::isfinite(val)) {
                throw std::invalid_argument("grabcut image must contain only finite values");
            }
            pixels_rgb[i * 3 + d] = val;
            max_abs = std::max(max_abs, std::abs(val));
        }
    }
    const double min_eig = (max_abs > 2.0) ? 1e-3 : 1e-6;

    GrabCutResult res;
    res.mask.resize(n);

    if (mode == GrabCutMode::init_with_rect) {
        if (!rect) {
            throw std::invalid_argument("grabcut init_with_rect requires rect");
        }
        if (rect->height == 0 || rect->width == 0 ||
            rect->row + rect->height > height || rect->col + rect->width > width) {
            throw std::invalid_argument("grabcut rect is out of image bounds");
        }
        std::fill(res.mask.begin(), res.mask.end(), static_cast<std::uint8_t>(GrabCutClass::bgd));
        for (std::size_t r = rect->row; r < rect->row + rect->height; ++r) {
            for (std::size_t c = rect->col; c < rect->col + rect->width; ++c) {
                res.mask[r * width + c] = static_cast<std::uint8_t>(GrabCutClass::pr_fgd);
            }
        }
    } else {
        if (!mask_in) {
            throw std::invalid_argument("grabcut requires mask_in for init_with_mask or eval mode");
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (mask_in[i] > 3) {
                throw std::invalid_argument("grabcut mask values must be in {0, 1, 2, 3}");
            }
            res.mask[i] = mask_in[i];
        }
    }

    // Compute beta and 8-connected smoothness capacities
    double sum_diff2 = 0.0;
    std::size_t edge_count = 0;
    auto sq_color_diff = [&](std::size_t u, std::size_t v) noexcept {
        const double d0 = pixels_rgb[u * 3 + 0] - pixels_rgb[v * 3 + 0];
        const double d1 = pixels_rgb[u * 3 + 1] - pixels_rgb[v * 3 + 1];
        const double d2 = pixels_rgb[u * 3 + 2] - pixels_rgb[v * 3 + 2];
        return d0 * d0 + d1 * d1 + d2 * d2;
    };

    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t u = r * width + c;
            if (c + 1 < width) {
                sum_diff2 += sq_color_diff(u, u + 1);
                ++edge_count;
            }
            if (r + 1 < height) {
                sum_diff2 += sq_color_diff(u, u + width);
                ++edge_count;
            }
            if (r + 1 < height && c + 1 < width) {
                sum_diff2 += sq_color_diff(u, u + width + 1);
                sum_diff2 += sq_color_diff(r * width + (c + 1), (r + 1) * width + c);
                edge_count += 2;
            }
        }
    }
    const double beta = (edge_count > 0 && sum_diff2 > 1e-12)
        ? (0.5 * static_cast<double>(edge_count) / sum_diff2)
        : 0.0;

    std::vector<double> right_caps(width > 1 ? height * (width - 1) : 0, 0.0);
    std::vector<double> down_caps(height > 1 ? (height - 1) * width : 0, 0.0);
    std::vector<double> diag1_caps((height > 1 && width > 1) ? (height - 1) * (width - 1) : 0, 0.0);
    std::vector<double> diag2_caps((height > 1 && width > 1) ? (height - 1) * (width - 1) : 0, 0.0);

    const double diag_gamma = kGrabCutGamma / std::sqrt(2.0);
    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t u = r * width + c;
            if (c + 1 < width) {
                right_caps[r * (width - 1) + c] = kGrabCutGamma * std::exp(-beta * sq_color_diff(u, u + 1));
            }
            if (r + 1 < height) {
                down_caps[r * width + c] = kGrabCutGamma * std::exp(-beta * sq_color_diff(u, u + width));
            }
            if (r + 1 < height && c + 1 < width) {
                diag1_caps[r * (width - 1) + c] =
                    diag_gamma * std::exp(-beta * sq_color_diff(u, u + width + 1));
                diag2_caps[r * (width - 1) + c] =
                    diag_gamma * std::exp(-beta * sq_color_diff(r * width + (c + 1), (r + 1) * width + c));
            }
        }
    }

    Gmm3 bgd_gmm{};
    Gmm3 fgd_gmm{};
    if (mode == GrabCutMode::eval && bgd_model_in && fgd_model_in) {
        unpack_gmm(bgd_model_in, bgd_gmm, min_eig);
        unpack_gmm(fgd_model_in, fgd_gmm, min_eig);
    } else {
        std::vector<double> bgd_samples;
        std::vector<double> fgd_samples;
        bgd_samples.reserve(n * 3 / 2);
        fgd_samples.reserve(n * 3 / 2);
        for (std::size_t i = 0; i < n; ++i) {
            const double* rgb = pixels_rgb.data() + i * 3;
            if (is_fgd_label(res.mask[i])) {
                fgd_samples.push_back(rgb[0]);
                fgd_samples.push_back(rgb[1]);
                fgd_samples.push_back(rgb[2]);
            } else {
                bgd_samples.push_back(rgb[0]);
                bgd_samples.push_back(rgb[1]);
                bgd_samples.push_back(rgb[2]);
            }
        }
        init_gmm_kmeans(bgd_samples, bgd_gmm, min_eig);
        init_gmm_kmeans(fgd_samples, fgd_gmm, min_eig);
    }

    const double hard_lambda = 9.0 * kGrabCutGamma + 1.0;
    std::vector<double> source_caps(n, 0.0);
    std::vector<double> sink_caps(n, 0.0);

    for (int iter = 0; iter < iter_count; ++iter) {
        if (iter > 0 || mode != GrabCutMode::eval) {
            learn_gmms_from_mask(pixels_rgb, res.mask, bgd_gmm, fgd_gmm, min_eig);
        }

        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t cls = res.mask[i];
            if (cls == static_cast<std::uint8_t>(GrabCutClass::bgd)) {
                source_caps[i] = 0.0;
                sink_caps[i] = hard_lambda;
            } else if (cls == static_cast<std::uint8_t>(GrabCutClass::fgd)) {
                source_caps[i] = hard_lambda;
                sink_caps[i] = 0.0;
            } else {
                const double* rgb = pixels_rgb.data() + i * 3;
                const double d_bgd = best_component_nll(bgd_gmm, rgb).second;
                const double d_fgd = best_component_nll(fgd_gmm, rgb).second;
                const double m = std::min(d_bgd, d_fgd);
                // Source = FG (label 0 cuts sink_caps), Sink = BG (label 1 cuts source_caps)
                source_caps[i] = std::max(0.0, d_bgd - m);
                sink_caps[i] = std::max(0.0, d_fgd - m);
            }
        }

        const auto cut = slimcv::maxflow::maxflow_grid_2d(
            height, width,
            source_caps.data(), sink_caps.data(),
            right_caps.empty() ? nullptr : right_caps.data(),
            down_caps.empty() ? nullptr : down_caps.data(),
            diag1_caps.empty() ? nullptr : diag1_caps.data(),
            diag2_caps.empty() ? nullptr : diag2_caps.data(),
            true, true, true, true);

        bool changed = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (res.mask[i] == static_cast<std::uint8_t>(GrabCutClass::pr_bgd) ||
                res.mask[i] == static_cast<std::uint8_t>(GrabCutClass::pr_fgd)) {
                const std::uint8_t next_cls = (cut.labels[i] == 0)
                    ? static_cast<std::uint8_t>(GrabCutClass::pr_fgd)
                    : static_cast<std::uint8_t>(GrabCutClass::pr_bgd);
                if (next_cls != res.mask[i]) {
                    res.mask[i] = next_cls;
                    changed = true;
                }
            }
        }

        res.energy_history.push_back(compute_gibbs_energy(
            height, width, pixels_rgb, res.mask, bgd_gmm, fgd_gmm,
            right_caps, down_caps, diag1_caps, diag2_caps));

        if (!changed && iter > 0) {
            break;
        }
    }

    pack_gmm(bgd_gmm, res.bgd_model);
    pack_gmm(fgd_gmm, res.fgd_model);
    return res;
}

AlphaExpansionResult alpha_expansion(
    std::size_t height,
    std::size_t width,
    std::size_t n_labels,
    const double* unary_costs,
    const double* pair_right,
    bool right_compact,
    const double* pair_down,
    bool down_compact,
    int max_iters,
    const std::int64_t* init_labels) {
    (void)down_compact;
    if (n_labels == 0) {
        throw std::invalid_argument("alpha_expansion requires n_labels >= 1");
    }
    if (max_iters < 0) {
        throw std::invalid_argument("alpha_expansion max_iters must be >= 0");
    }
    if (height == 0 || width == 0) {
        return {};
    }
    if (!unary_costs) {
        throw std::invalid_argument("alpha_expansion unary_costs must be non-null");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("alpha_expansion grid size overflows");
    }
    const std::size_t n_pixels = height * width;
    if (n_pixels > std::numeric_limits<std::size_t>::max() / n_labels) {
        throw std::overflow_error("alpha_expansion unary table overflows");
    }

    for (std::size_t i = 0; i < n_pixels * n_labels; ++i) {
        if (!std::isfinite(unary_costs[i])) {
            throw std::invalid_argument("alpha_expansion unary_costs must be finite");
        }
    }

    double max_pair_w = 0.0;
    if (pair_right && width > 1) {
        const std::size_t stride = right_compact ? (width - 1) : width;
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c + 1 < width; ++c) {
                const double w = pair_right[r * stride + c];
                if (!std::isfinite(w) || w < 0.0) {
                    throw std::invalid_argument("alpha_expansion pair_right must be finite and non-negative");
                }
                max_pair_w = std::max(max_pair_w, w);
            }
        }
    }
    if (pair_down && height > 1) {
        for (std::size_t r = 0; r + 1 < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                const double w = pair_down[r * width + c];
                if (!std::isfinite(w) || w < 0.0) {
                    throw std::invalid_argument("alpha_expansion pair_down must be finite and non-negative");
                }
                max_pair_w = std::max(max_pair_w, w);
            }
        }
    }

    AlphaExpansionResult res;
    res.labels.resize(n_pixels, 0);
    if (init_labels) {
        for (std::size_t i = 0; i < n_pixels; ++i) {
            if (init_labels[i] < 0 || static_cast<std::size_t>(init_labels[i]) >= n_labels) {
                throw std::invalid_argument("alpha_expansion init_labels out of range");
            }
            res.labels[i] = init_labels[i];
        }
    } else {
        for (std::size_t i = 0; i < n_pixels; ++i) {
            const double* row = unary_costs + i * n_labels;
            std::size_t best_l = 0;
            double best_cost = row[0];
            for (std::size_t l = 1; l < n_labels; ++l) {
                if (row[l] < best_cost) {
                    best_cost = row[l];
                    best_l = l;
                }
            }
            res.labels[i] = static_cast<std::int64_t>(best_l);
        }
    }

    double current_energy = compute_potts_energy(
        height, width, n_labels, unary_costs, pair_right, right_compact, pair_down, down_compact, res.labels);

    if (n_labels == 1 || max_iters == 0) {
        res.energy_history.push_back(current_energy);
        return res;
    }

    double max_unary_span = 0.0;
    for (std::size_t i = 0; i < n_pixels; ++i) {
        const double* row = unary_costs + i * n_labels;
        const auto [mn, mx] = std::minmax_element(row, row + n_labels);
        max_unary_span = std::max(max_unary_span, *mx - *mn);
    }
    const double hard_cap = 1.0 + max_unary_span + 8.0 * max_pair_w;

    std::vector<double> t_source;
    std::vector<double> t_sink;
    std::vector<std::int64_t> edge_u;
    std::vector<std::int64_t> edge_v;
    std::vector<double> cap_uv;
    std::vector<double> cap_vu;
    std::vector<std::int64_t> candidate_labels(n_pixels);

    for (int iter = 0; iter < max_iters; ++iter) {
        bool any_changed = false;

        for (std::size_t alpha_u = 0; alpha_u < n_labels; ++alpha_u) {
            const auto alpha = static_cast<std::int64_t>(alpha_u);

            t_source.assign(n_pixels, 0.0);
            t_sink.assign(n_pixels, 0.0);
            edge_u.clear();
            edge_v.clear();
            cap_uv.clear();
            cap_vu.clear();

            // Convention: Source (0) => expand to alpha; Sink (1) => keep current label
            for (std::size_t p = 0; p < n_pixels; ++p) {
                const std::int64_t lp = res.labels[p];
                if (lp == alpha) {
                    t_source[p] = hard_cap;
                    t_sink[p] = 0.0;
                } else {
                    const double c_alpha = unary_costs[p * n_labels + alpha_u];
                    const double c_keep = unary_costs[p * n_labels + static_cast<std::size_t>(lp)];
                    const double m = std::min(c_alpha, c_keep);
                    t_sink[p] = c_alpha - m;
                    t_source[p] = c_keep - m;
                }
            }

            auto add_potts_edge = [&](std::size_t p, std::size_t q, double w) {
                if (!(w > 0.0)) {
                    return;
                }
                const std::int64_t lp = res.labels[p];
                const std::int64_t lq = res.labels[q];
                if (lp == alpha && lq == alpha) {
                    return;
                }
                if (lp == lq) {
                    // lp == lq != alpha: symmetric edge between p and q
                    edge_u.push_back(static_cast<std::int64_t>(p));
                    edge_v.push_back(static_cast<std::int64_t>(q));
                    cap_uv.push_back(w);
                    cap_vu.push_back(w);
                } else if (lp == alpha) {
                    // p forced in S (alpha), penalize q in T (keep lq)
                    t_source[q] += w;
                } else if (lq == alpha) {
                    // q forced in S (alpha), penalize p in T (keep lp)
                    t_source[p] += w;
                } else {
                    // lp != lq, neither is alpha: auxiliary node a
                    const auto a = static_cast<std::int64_t>(t_source.size());
                    t_source.push_back(w);
                    t_sink.push_back(0.0);
                    edge_u.push_back(static_cast<std::int64_t>(p));
                    edge_v.push_back(a);
                    cap_uv.push_back(w);
                    cap_vu.push_back(w);
                    edge_u.push_back(static_cast<std::int64_t>(q));
                    edge_v.push_back(a);
                    cap_uv.push_back(w);
                    cap_vu.push_back(w);
                }
            };

            if (pair_right && width > 1) {
                const std::size_t stride = right_compact ? (width - 1) : width;
                for (std::size_t r = 0; r < height; ++r) {
                    for (std::size_t c = 0; c + 1 < width; ++c) {
                        const std::size_t u = r * width + c;
                        add_potts_edge(u, u + 1, pair_right[r * stride + c]);
                    }
                }
            }
            if (pair_down && height > 1) {
                for (std::size_t r = 0; r + 1 < height; ++r) {
                    for (std::size_t c = 0; c < width; ++c) {
                        const std::size_t u = r * width + c;
                        add_potts_edge(u, u + width, pair_down[r * width + c]);
                    }
                }
            }

            const auto cut = slimcv::maxflow::maxflow_graph(
                t_source.size(),
                t_source.data(),
                t_sink.data(),
                edge_u.size(),
                edge_u.empty() ? nullptr : edge_u.data(),
                edge_v.empty() ? nullptr : edge_v.data(),
                cap_uv.empty() ? nullptr : cap_uv.data(),
                cap_vu.empty() ? nullptr : cap_vu.data(),
                slimcv::maxflow::MaxFlowMethod::bk);

            bool move_changed = false;
            for (std::size_t p = 0; p < n_pixels; ++p) {
                if (res.labels[p] != alpha && cut.labels[p] == 0) {
                    candidate_labels[p] = alpha;
                    move_changed = true;
                } else {
                    candidate_labels[p] = res.labels[p];
                }
            }

            if (move_changed) {
                const double next_energy = compute_potts_energy(
                    height, width, n_labels, unary_costs,
                    pair_right, right_compact, pair_down, down_compact, candidate_labels);
                if (next_energy <= current_energy + 1e-12) {
                    res.labels.swap(candidate_labels);
                    current_energy = next_energy;
                    any_changed = true;
                }
            }
        }

        res.energy_history.push_back(current_energy);
        if (!any_changed) {
            break;
        }
    }

    return res;
}

} // namespace slimcv
