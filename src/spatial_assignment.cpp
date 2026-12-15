#include "slimcv/tracking.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::spatial {
namespace {

template <typename T>
LinearSumAssignmentResult solve_lsa(
    const T* cost_matrix,
    std::size_t n_rows,
    std::size_t n_cols,
    bool maximize) {
    LinearSumAssignmentResult result;
    if (n_rows == 0 || n_cols == 0) {
        return result;
    }
    if (!cost_matrix) {
        throw std::invalid_argument("cost_matrix must not be null");
    }

    // Validate all entries first (matching SciPy semantics):
    // For minimization: NaN and -inf are invalid; +inf is a forbidden edge.
    // For maximization: NaN and +inf are invalid; -inf is a forbidden edge.
    const std::size_t total = n_rows * n_cols;
    for (std::size_t idx = 0; idx < total; ++idx) {
        const double val = static_cast<double>(cost_matrix[idx]);
        if (std::isnan(val)) {
            throw std::invalid_argument("matrix contains invalid numeric entries");
        }
        if (std::isinf(val)) {
            if ((!maximize && val < 0.0) || (maximize && val > 0.0)) {
                throw std::invalid_argument("matrix contains invalid numeric entries");
            }
        }
    }

    const bool transpose = n_rows > n_cols;
    const std::size_t nr = transpose ? n_cols : n_rows;
    const std::size_t nc = transpose ? n_rows : n_cols;

    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> work(nr * nc, 0.0);
    for (std::size_t i = 0; i < nr; ++i) {
        double row_min = kInf;
        for (std::size_t j = 0; j < nc; ++j) {
            const double raw = transpose
                ? static_cast<double>(cost_matrix[j * n_cols + i])
                : static_cast<double>(cost_matrix[i * n_cols + j]);
            const double val = maximize ? -raw : raw;
            work[i * nc + j] = val;
            if (std::isfinite(val) && val < row_min) {
                row_min = val;
            }
        }
        if (!std::isfinite(row_min)) {
            throw std::invalid_argument("cost matrix is infeasible");
        }
        for (std::size_t j = 0; j < nc; ++j) {
            if (std::isfinite(work[i * nc + j])) {
                work[i * nc + j] -= row_min;
            }
        }
    }

    // Rectangular Jonker-Volgenant / Crouse shortest augmenting path O(nr * nc^2)
    std::vector<double> u(nr, 0.0);
    std::vector<double> v(nc, 0.0);
    std::vector<double> shortest_path_costs(nc, kInf);
    std::vector<std::size_t> path(nc, 0);
    std::vector<std::ptrdiff_t> col4row(nr, -1);
    std::vector<std::ptrdiff_t> row4col(nc, -1);
    std::vector<std::uint8_t> SR(nr, 0);
    std::vector<std::uint8_t> SC(nc, 0);
    std::vector<std::size_t> remaining(nc, 0);

    for (std::size_t cur_row = 0; cur_row < nr; ++cur_row) {
        double min_val = 0.0;
        std::size_t num_remaining = nc;
        for (std::size_t it = 0; it < nc; ++it) {
            remaining[it] = nc - 1 - it;
        }
        std::fill(SR.begin(), SR.end(), std::uint8_t{0});
        std::fill(SC.begin(), SC.end(), std::uint8_t{0});
        std::fill(shortest_path_costs.begin(), shortest_path_costs.end(), kInf);

        std::size_t i = cur_row;
        std::ptrdiff_t sink = -1;
        while (sink == -1) {
            std::ptrdiff_t best_it = -1;
            double lowest = kInf;
            SR[i] = 1;

            const double* row_ptr = work.data() + i * nc;
            const double ui = u[i];

            for (std::size_t it = 0; it < num_remaining; ++it) {
                const std::size_t j = remaining[it];
                const double c_ij = row_ptr[j];
                if (std::isfinite(c_ij)) {
                    const double r = min_val + c_ij - ui - v[j];
                    if (r < shortest_path_costs[j]) {
                        shortest_path_costs[j] = r;
                        path[j] = i;
                    }
                }
                const double spc = shortest_path_costs[j];
                if (spc < lowest || (spc == lowest && row4col[j] == -1)) {
                    lowest = spc;
                    best_it = static_cast<std::ptrdiff_t>(it);
                }
            }

            if (best_it < 0 || !std::isfinite(lowest)) {
                throw std::invalid_argument("cost matrix is infeasible");
            }

            min_val = lowest;
            const std::size_t b_it = static_cast<std::size_t>(best_it);
            const std::size_t j = remaining[b_it];
            SC[j] = 1;
            remaining[b_it] = remaining[--num_remaining];

            if (row4col[j] == -1) {
                sink = static_cast<std::ptrdiff_t>(j);
            } else {
                i = static_cast<std::size_t>(row4col[j]);
            }
        }

        // Update dual variables
        u[cur_row] += min_val;
        for (std::size_t k = 0; k < nr; ++k) {
            if (SR[k] && k != cur_row) {
                u[k] += min_val - shortest_path_costs[static_cast<std::size_t>(col4row[k])];
            }
        }
        for (std::size_t k = 0; k < nc; ++k) {
            if (SC[k]) {
                v[k] -= min_val - shortest_path_costs[k];
            }
        }

        // Augment along shortest alternating path
        std::ptrdiff_t j = sink;
        while (true) {
            const std::size_t col = static_cast<std::size_t>(j);
            const std::size_t row = path[col];
            row4col[col] = static_cast<std::ptrdiff_t>(row);
            std::swap(col4row[row], j);
            if (row == cur_row) {
                break;
            }
        }
    }

    result.row_ind.reserve(nr);
    result.col_ind.reserve(nr);
    if (!transpose) {
        for (std::size_t i = 0; i < nr; ++i) {
            result.row_ind.push_back(static_cast<std::int64_t>(i));
            result.col_ind.push_back(static_cast<std::int64_t>(col4row[i]));
        }
    } else {
        for (std::size_t j = 0; j < nc; ++j) {
            if (row4col[j] != -1) {
                result.row_ind.push_back(static_cast<std::int64_t>(j));
                result.col_ind.push_back(static_cast<std::int64_t>(row4col[j]));
            }
        }
    }
    return result;
}

} // namespace

LinearSumAssignmentResult linear_sum_assignment(
    const double* cost_matrix,
    std::size_t n_rows,
    std::size_t n_cols,
    bool maximize) {
    return solve_lsa(cost_matrix, n_rows, n_cols, maximize);
}

LinearSumAssignmentResult linear_sum_assignment(
    const float* cost_matrix,
    std::size_t n_rows,
    std::size_t n_cols,
    bool maximize) {
    return solve_lsa(cost_matrix, n_rows, n_cols, maximize);
}

} // namespace slimcv::spatial
