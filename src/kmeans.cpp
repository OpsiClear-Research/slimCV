#include "slimcv/kmeans.hpp"

#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

double squared_distance(const double* a, const double* b, std::size_t dims) noexcept {
    double sum = 0.0;
    for (std::size_t d = 0; d < dims; ++d) {
        const double diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

void validate_kmeans_args(const double* data, std::size_t n_samples, std::size_t n_features,
                          std::size_t k, const double* centers) {
    if (!data || !centers || n_samples == 0 || n_features == 0 || k == 0 || k > n_samples)
        throw std::invalid_argument("invalid k-means dimensions or null buffer");
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (n_samples > limit / n_features || k > limit / n_features)
        throw std::overflow_error("k-means dimensions overflow");
}

void compute_center_distances(const double* centers, std::size_t k, std::size_t dims,
                              double* cc_dist, double* half_min) {
    std::fill_n(half_min, k, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < k; ++i) {
        cc_dist[i * k + i] = 0.0;
        const double* ci = centers + i * dims;
        for (std::size_t j = i + 1; j < k; ++j) {
            const double d = std::sqrt(squared_distance(ci, centers + j * dims, dims));
            cc_dist[i * k + j] = d;
            cc_dist[j * k + i] = d;
            const double half = 0.5 * d;
            if (half < half_min[i]) half_min[i] = half;
            if (half < half_min[j]) half_min[j] = half;
        }
    }
}

double update_centers(const double* data, std::size_t n_samples, std::size_t dims, std::size_t k,
                      const std::int64_t* labels, double* centers, double* shift,
                      int workers, double& total_shift_sq) {
    std::vector<double> partial_sums(static_cast<std::size_t>(workers) * k * dims, 0.0);
    std::vector<std::size_t> partial_counts(static_cast<std::size_t>(workers) * k, 0);
    detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
        double* sums = partial_sums.data() + id * k * dims;
        std::size_t* counts = partial_counts.data() + id * k;
        for (std::size_t i = begin; i < end; ++i) {
            const auto c = static_cast<std::size_t>(labels[i]);
            ++counts[c];
            const double* x = data + i * dims;
            double* dst = sums + c * dims;
            for (std::size_t d = 0; d < dims; ++d) dst[d] += x[d];
        }
    });

    total_shift_sq = 0.0;
    for (std::size_t c = 0; c < k; ++c) {
        std::size_t total_count = 0;
        for (int w = 0; w < workers; ++w)
            total_count += partial_counts[static_cast<std::size_t>(w) * k + c];
        if (total_count == 0) {
            shift[c] = 0.0;
            continue;
        }
        double* dst = centers + c * dims;
        double dist2 = 0.0;
        for (std::size_t d = 0; d < dims; ++d) {
            double total = 0.0;
            for (int w = 0; w < workers; ++w)
                total += partial_sums[(static_cast<std::size_t>(w) * k + c) * dims + d];
            const double next = total / static_cast<double>(total_count);
            const double diff = next - dst[d];
            dist2 += diff * diff;
            dst[d] = next;
        }
        total_shift_sq += dist2;
        shift[c] = std::sqrt(dist2);
    }
    return total_shift_sq;
}

double compute_inertia(const double* data, std::size_t n_samples, std::size_t dims,
                       const double* centers, const std::int64_t* labels, int workers) {
    std::vector<double> partial(static_cast<std::size_t>(workers), 0.0);
    detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
        double sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            const auto c = static_cast<std::size_t>(labels[i]);
            sum += squared_distance(data + i * dims, centers + c * dims, dims);
        }
        partial[id] = sum;
    });
    return std::accumulate(partial.begin(), partial.end(), 0.0);
}

}  // namespace

void kmeans_plusplus_init(const double* data, std::size_t n_samples, std::size_t n_features,
                          std::size_t k, std::uint64_t seed, double* centers_out) {
    validate_kmeans_args(data, n_samples, n_features, k, centers_out);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick_first(0, n_samples - 1);
    const std::size_t first = pick_first(rng);
    std::copy_n(data + first * n_features, n_features, centers_out);
    if (k == 1) return;

    const int workers = detail::active_workers(n_samples * n_features);
    std::vector<double> closest(n_samples);
    detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, auto) {
        const double* c0 = centers_out;
        for (std::size_t i = begin; i < end; ++i)
            closest[i] = squared_distance(data + i * n_features, c0, n_features);
    });
    double closest_sum = std::accumulate(closest.begin(), closest.end(), 0.0);
    const std::size_t trials = 2 + static_cast<std::size_t>(std::log(static_cast<double>(k)));
    std::vector<double> prefix(n_samples);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    for (std::size_t j = 1; j < k; ++j) {
        if (!(closest_sum > 0.0)) {
            const std::size_t idx = pick_first(rng);
            std::copy_n(data + idx * n_features, n_features, centers_out + j * n_features);
            continue;
        }
        std::partial_sum(closest.begin(), closest.end(), prefix.begin());
        std::size_t best_idx = 0;
        double best_potential = std::numeric_limits<double>::infinity();
        for (std::size_t t = 0; t < trials; ++t) {
            const double target = unit(rng) * closest_sum;
            const auto it = std::lower_bound(prefix.begin(), prefix.end(), target);
            const std::size_t cand = static_cast<std::size_t>(
                std::min<std::ptrdiff_t>(it - prefix.begin(), static_cast<std::ptrdiff_t>(n_samples - 1)));
            const double* cand_ptr = data + cand * n_features;
            std::vector<double> partial(static_cast<std::size_t>(workers), 0.0);
            detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
                double pot = 0.0;
                for (std::size_t i = begin; i < end; ++i)
                    pot += std::min(closest[i], squared_distance(data + i * n_features, cand_ptr, n_features));
                partial[id] = pot;
            });
            const double pot = std::accumulate(partial.begin(), partial.end(), 0.0);
            if (pot < best_potential) {
                best_potential = pot;
                best_idx = cand;
            }
        }
        const double* chosen = data + best_idx * n_features;
        std::copy_n(chosen, n_features, centers_out + j * n_features);
        if (j + 1 < k) {
            std::vector<double> partial(static_cast<std::size_t>(workers), 0.0);
            detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
                double sum = 0.0;
                for (std::size_t i = begin; i < end; ++i) {
                    const double d2 = squared_distance(data + i * n_features, chosen, n_features);
                    if (d2 < closest[i]) closest[i] = d2;
                    sum += closest[i];
                }
                partial[id] = sum;
            });
            closest_sum = std::accumulate(partial.begin(), partial.end(), 0.0);
        }
    }
}

KMeansResult kmeans_elkan(const double* data, std::size_t n_samples, std::size_t n_features,
                          std::size_t k, double* centers, std::int64_t* labels,
                          const KMeansOptions& options) {
    validate_kmeans_args(data, n_samples, n_features, k, centers);
    if (!labels || options.max_iter < 0 || !std::isfinite(options.tol) || options.tol < 0.0)
        throw std::invalid_argument("invalid k-means options or labels buffer");

    const int workers = detail::active_workers(n_samples * n_features);
    if (options.max_iter == 0) {
        detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, auto) {
            for (std::size_t i = begin; i < end; ++i) {
                const double* x = data + i * n_features;
                std::size_t best_c = 0;
                double best_d2 = squared_distance(x, centers, n_features);
                for (std::size_t c = 1; c < k; ++c) {
                    const double d2 = squared_distance(x, centers + c * n_features, n_features);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_c = c;
                    }
                }
                labels[i] = static_cast<std::int64_t>(best_c);
            }
        });
        return {0, false, compute_inertia(data, n_samples, n_features, centers, labels, workers)};
    }

    if (k == 1) {
        std::fill_n(labels, n_samples, std::int64_t{0});
        std::vector<double> shift(1, 0.0);
        double total_shift_sq = 0.0;
        update_centers(data, n_samples, n_features, 1, labels, centers, shift.data(), workers, total_shift_sq);
        const int iters = options.stop_on_unchanged_labels && options.max_iter >= 2 ? 2 : 1;
        return {iters, true, compute_inertia(data, n_samples, n_features, centers, labels, workers)};
    }

    constexpr double upper_slack = 1.0 + 1e-12;
    constexpr double lower_slack = 1.0 - 1e-12;
    constexpr double tiny = 1e-300;
    // Cap full N x K lower-bound matrix at 32M doubles (~256 MB); fall back to
    // Hamerly's O(N) single lower bound if larger.
    const bool use_full_elkan = n_samples <= 32000000ULL / k;

    std::vector<double> cc_dist(k * k, 0.0);
    std::vector<double> half_min(k, 0.0);
    std::vector<double> shift(k, 0.0);
    std::vector<double> upper(n_samples, 0.0);
    std::vector<unsigned char> recompute(n_samples, 0);
    std::vector<double> lower(use_full_elkan ? n_samples * k : n_samples, 0.0);

    compute_center_distances(centers, k, n_features, cc_dist.data(), half_min.data());

    // Iteration 0: initial assignment using center-center triangle skip.
    detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, auto) {
        for (std::size_t i = begin; i < end; ++i) {
            const double* x = data + i * n_features;
            std::size_t best_c = 0;
            double best_d2 = squared_distance(x, centers, n_features);
            double best_d = std::sqrt(best_d2);
            if (use_full_elkan) {
                double* l_row = lower.data() + i * k;
                l_row[0] = best_d;
                for (std::size_t m = 1; m < k; ++m) {
                    const double cc = cc_dist[best_c * k + m];
                    if (0.5 * cc < best_d * upper_slack + tiny) {
                        const double d2 = squared_distance(x, centers + m * n_features, n_features);
                        const double d = std::sqrt(d2);
                        l_row[m] = d;
                        if (d2 < best_d2) {
                            best_c = m;
                            best_d2 = d2;
                            best_d = d;
                        }
                    } else {
                        l_row[m] = std::max(0.0, cc - best_d);
                    }
                }
            } else {
                double second_d = std::numeric_limits<double>::infinity();
                for (std::size_t m = 1; m < k; ++m) {
                    const double cc = cc_dist[best_c * k + m];
                    if (0.5 * cc < best_d * upper_slack + tiny) {
                        const double d2 = squared_distance(x, centers + m * n_features, n_features);
                        const double d = std::sqrt(d2);
                        if (d2 < best_d2) {
                            second_d = best_d;
                            best_c = m;
                            best_d2 = d2;
                            best_d = d;
                        } else if (d < second_d) {
                            second_d = d;
                        }
                    } else {
                        const double bound = std::max(0.0, cc - best_d);
                        if (bound < second_d) second_d = bound;
                    }
                }
                lower[i] = second_d;
            }
            labels[i] = static_cast<std::int64_t>(best_c);
            upper[i] = best_d;
        }
    });

    double total_shift_sq = 0.0;
    update_centers(data, n_samples, n_features, k, labels, centers, shift.data(), workers, total_shift_sq);
    if (!options.stop_on_unchanged_labels && total_shift_sq <= options.tol) {
        return {1, true, compute_inertia(data, n_samples, n_features, centers, labels, workers)};
    }

    const auto update_bounds = [&]() {
        double max_shift = 0.0, second_shift = 0.0;
        if (!use_full_elkan) {
            for (std::size_t m = 0; m < k; ++m) {
                if (shift[m] >= max_shift) {
                    second_shift = max_shift;
                    max_shift = shift[m];
                } else if (shift[m] > second_shift) {
                    second_shift = shift[m];
                }
            }
        }
        detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, auto) {
            for (std::size_t i = begin; i < end; ++i) {
                const auto c = static_cast<std::size_t>(labels[i]);
                upper[i] += shift[c];
                recompute[i] = 1;
                if (use_full_elkan) {
                    double* l_row = lower.data() + i * k;
                    for (std::size_t m = 0; m < k; ++m)
                        l_row[m] = std::max(0.0, l_row[m] - shift[m]);
                } else {
                    const double s_other = (shift[c] == max_shift) ? second_shift : max_shift;
                    lower[i] = std::max(0.0, lower[i] - s_other);
                }
            }
        });
    };

    update_bounds();

    int iterations = 1;
    bool converged = false;
    for (int iter = 1; iter < options.max_iter; ++iter) {
        compute_center_distances(centers, k, n_features, cc_dist.data(), half_min.data());
        std::atomic<bool> any_changed{false};

        detail::partition(n_samples, workers, [&](std::size_t begin, std::size_t end, auto) {
            bool local_changed = false;
            for (std::size_t i = begin; i < end; ++i) {
                auto c = static_cast<std::size_t>(labels[i]);
                if (use_full_elkan) {
                    if (upper[i] * upper_slack + tiny <= half_min[c]) continue;
                    double* l_row = lower.data() + i * k;
                    const double* x = data + i * n_features;
                    double d2_c = 0.0;
                    for (std::size_t m = 0; m < k; ++m) {
                        if (m == c) continue;
                        const double u_chk = upper[i] * upper_slack + tiny;
                        if (u_chk <= l_row[m] * lower_slack || u_chk <= 0.5 * cc_dist[c * k + m])
                            continue;
                        if (recompute[i]) {
                            d2_c = squared_distance(x, centers + c * n_features, n_features);
                            const double d_c = std::sqrt(d2_c);
                            upper[i] = d_c;
                            l_row[c] = d_c;
                            recompute[i] = 0;
                            const double u_chk2 = d_c * upper_slack + tiny;
                            if (u_chk2 <= l_row[m] * lower_slack || u_chk2 <= 0.5 * cc_dist[c * k + m])
                                continue;
                        }
                        const double d2_m = squared_distance(x, centers + m * n_features, n_features);
                        const double d_m = std::sqrt(d2_m);
                        l_row[m] = d_m;
                        if (d2_m < d2_c || (d2_m == d2_c && m < c)) {
                            c = m;
                            d2_c = d2_m;
                            upper[i] = d_m;
                            l_row[c] = d_m;
                        }
                    }
                } else {
                    const double m_bound = std::max(half_min[c], lower[i]);
                    if (upper[i] * upper_slack + tiny <= m_bound * lower_slack) continue;
                    const double* x = data + i * n_features;
                    double d2_c = squared_distance(x, centers + c * n_features, n_features);
                    double d_c = std::sqrt(d2_c);
                    upper[i] = d_c;
                    recompute[i] = 0;
                    if (d_c * upper_slack + tiny <= m_bound * lower_slack) continue;
                    std::size_t best_c = c;
                    double best_d2 = d2_c, best_d = d_c, second_d = std::numeric_limits<double>::infinity();
                    for (std::size_t m = 0; m < k; ++m) {
                        if (m == c) continue;
                        const double d2_m = squared_distance(x, centers + m * n_features, n_features);
                        const double d_m = std::sqrt(d2_m);
                        if (d2_m < best_d2 || (d2_m == best_d2 && m < best_c)) {
                            second_d = best_d;
                            best_c = m;
                            best_d2 = d2_m;
                            best_d = d_m;
                        } else if (d_m < second_d) {
                            second_d = d_m;
                        }
                    }
                    c = best_c;
                    upper[i] = best_d;
                    lower[i] = second_d;
                }
                if (c != static_cast<std::size_t>(labels[i])) {
                    labels[i] = static_cast<std::int64_t>(c);
                    local_changed = true;
                }
            }
            if (local_changed) any_changed.store(true, std::memory_order_relaxed);
        });

        ++iterations;
        if (options.stop_on_unchanged_labels && !any_changed.load(std::memory_order_relaxed)) {
            converged = true;
            break;
        }
        update_centers(data, n_samples, n_features, k, labels, centers, shift.data(), workers, total_shift_sq);
        if (!options.stop_on_unchanged_labels && total_shift_sq <= options.tol) {
            converged = true;
            break;
        }
        update_bounds();
    }

    return {iterations, converged, compute_inertia(data, n_samples, n_features, centers, labels, workers)};
}

}  // namespace slimcv
