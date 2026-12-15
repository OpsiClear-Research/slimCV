#include "slimcv/sparse_linalg.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::sparse {
namespace {

inline int sparse_workers(std::size_t work) {
    return work >= 16384 ? slimcv::detail::worker_limit() : 1;
}

double dot_product(std::span<const double> a, std::span<const double> b) {
    const std::size_t n = a.size();
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

double norm2(std::span<const double> a) {
    return std::sqrt(dot_product(a, a));
}

void compute_residual(
    const CsrMatrix& A,
    std::span<const double> x,
    std::span<const double> b,
    std::span<double> r,
    std::vector<double>& tmp) {
    tmp.resize(A.rows);
    csr_spmv(A, x, tmp);
    for (std::size_t i = 0; i < A.rows; ++i) {
        r[i] = b[i] - tmp[i];
    }
}

// Dense symmetric Cholesky for small coarse systems (n <= ~128).
// Returns true if SPD Cholesky succeeded; false if fallback is needed.
bool dense_cholesky_factor(std::vector<double>& M, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            double s = M[i * n + j];
            for (std::size_t k = 0; k < j; ++k) {
                s -= M[i * n + k] * M[j * n + k];
            }
            M[i * n + j] = s / M[j * n + j];
        }
        double d = M[i * n + i];
        for (std::size_t k = 0; k < i; ++k) {
            d -= M[i * n + k] * M[i * n + k];
        }
        if (!(d > 0.0) || !std::isfinite(d)) {
            return false;
        }
        M[i * n + i] = std::sqrt(d);
    }
    return true;
}

void dense_cholesky_solve(const std::vector<double>& L, std::size_t n, std::span<const double> b, std::span<double> x) {
    for (std::size_t i = 0; i < n; ++i) {
        double s = b[i];
        for (std::size_t k = 0; k < i; ++k) {
            s -= L[i * n + k] * x[k];
        }
        x[i] = s / L[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) {
        double s = x[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            s -= L[k * n + i] * x[k];
        }
        x[i] = s / L[i * n + i];
    }
}

// Incomplete Cholesky IC(0) for SPD CSR matrices.
struct Ic0Factor {
    std::vector<std::int64_t> indptr;
    std::vector<std::int64_t> indices;
    std::vector<double> data;
    std::vector<double> diag;
    std::size_t n = 0;

    void build(const CsrMatrix& A) {
        n = A.rows;
        indptr.assign(n + 1, 0);
        indices.clear();
        data.clear();
        std::vector<double> orig_diag(n, 0.0);

        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t ii = static_cast<std::int64_t>(i);
            for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
                const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
                if (j < ii) {
                    indices.push_back(j);
                    data.push_back(A.data[static_cast<std::size_t>(p)]);
                } else if (j == ii) {
                    orig_diag[i] += A.data[static_cast<std::size_t>(p)];
                }
            }
            indptr[i + 1] = static_cast<std::int64_t>(indices.size());
        }

        std::vector<double> base_data = data;
        diag.resize(n);
        std::vector<double> work(n, 0.0);

        const double shifts[] = {0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0};
        bool ok = false;
        for (double sigma : shifts) {
            data = base_data;
            std::fill(work.begin(), work.end(), 0.0);
            ok = true;
            for (std::size_t i = 0; i < n; ++i) {
                const std::int64_t row_start = indptr[i];
                const std::int64_t row_end = indptr[i + 1];
                for (std::int64_t p = row_start; p < row_end; ++p) {
                    work[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])] =
                        data[static_cast<std::size_t>(p)];
                }

                double sum_sq = 0.0;
                for (std::int64_t p = row_start; p < row_end; ++p) {
                    const std::size_t j = static_cast<std::size_t>(indices[static_cast<std::size_t>(p)]);
                    double s = work[j];
                    for (std::int64_t q = indptr[j]; q < indptr[j + 1]; ++q) {
                        const std::size_t k = static_cast<std::size_t>(indices[static_cast<std::size_t>(q)]);
                        s -= data[static_cast<std::size_t>(q)] * work[k];
                    }
                    const double l_ij = s / diag[j];
                    work[j] = l_ij;
                    data[static_cast<std::size_t>(p)] = l_ij;
                    sum_sq += l_ij * l_ij;
                }

                for (std::int64_t p = row_start; p < row_end; ++p) {
                    work[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])] = 0.0;
                }

                const double d = orig_diag[i] * (1.0 + sigma) - sum_sq;
                if (!(d > 1e-15 * std::max(1.0, std::abs(orig_diag[i]))) || !std::isfinite(d)) {
                    ok = false;
                    break;
                }
                diag[i] = std::sqrt(d);
            }
            if (ok) {
                break;
            }
        }
        if (!ok) {
            // Fallback to diagonal scaling if extreme breakdown occurs.
            std::fill(data.begin(), data.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                diag[i] = (orig_diag[i] > 1e-15) ? std::sqrt(orig_diag[i]) : 1.0;
            }
        }
    }

    void apply(std::span<const double> r, std::span<double> z) const {
        for (std::size_t i = 0; i < n; ++i) {
            double s = r[i];
            for (std::int64_t p = indptr[i]; p < indptr[i + 1]; ++p) {
                s -= data[static_cast<std::size_t>(p)] * z[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])];
            }
            z[i] = s / diag[i];
        }
        for (std::size_t i = n; i-- > 0;) {
            const double zi = z[i] / diag[i];
            z[i] = zi;
            for (std::int64_t p = indptr[i]; p < indptr[i + 1]; ++p) {
                z[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])] -=
                    data[static_cast<std::size_t>(p)] * zi;
            }
        }
    }
};

// Incomplete LU(0) for nonsymmetric CSR matrices.
struct Ilu0Factor {
    std::vector<std::int64_t> indptr;
    std::vector<std::int64_t> indices;
    std::vector<double> data;
    std::vector<std::int64_t> diag_pos;
    std::size_t n = 0;

    void build(const CsrMatrix& A) {
        n = A.rows;
        indptr = A.indptr;
        indices = A.indices;
        data = A.data;
        diag_pos.assign(n, -1);

        std::vector<std::int64_t> col_to_pos(n, -1);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t row_start = indptr[i];
            const std::int64_t row_end = indptr[i + 1];
            const std::int64_t ii = static_cast<std::int64_t>(i);
            for (std::int64_t p = row_start; p < row_end; ++p) {
                const std::int64_t c = indices[static_cast<std::size_t>(p)];
                col_to_pos[static_cast<std::size_t>(c)] = p;
                if (c == ii) {
                    diag_pos[i] = p;
                }
            }
            if (diag_pos[i] < 0) {
                // Missing diagonal: degrade gracefully to Jacobi-like identity on this row.
                for (std::int64_t p = row_start; p < row_end; ++p) {
                    col_to_pos[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])] = -1;
                }
                continue;
            }
            for (std::int64_t p = row_start; p < diag_pos[i]; ++p) {
                const std::size_t k = static_cast<std::size_t>(indices[static_cast<std::size_t>(p)]);
                if (diag_pos[k] < 0) {
                    continue;
                }
                double u_kk = data[static_cast<std::size_t>(diag_pos[k])];
                if (std::abs(u_kk) < 1e-15) {
                    u_kk = (u_kk >= 0.0) ? 1e-15 : -1e-15;
                }
                const double l_ik = data[static_cast<std::size_t>(p)] / u_kk;
                data[static_cast<std::size_t>(p)] = l_ik;
                for (std::int64_t q = diag_pos[k] + 1; q < indptr[k + 1]; ++q) {
                    const std::int64_t j = indices[static_cast<std::size_t>(q)];
                    const std::int64_t pos_ij = col_to_pos[static_cast<std::size_t>(j)];
                    if (pos_ij >= 0) {
                        data[static_cast<std::size_t>(pos_ij)] -= l_ik * data[static_cast<std::size_t>(q)];
                    }
                }
            }
            for (std::int64_t p = row_start; p < row_end; ++p) {
                col_to_pos[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])] = -1;
            }
        }
    }

    void apply(std::span<const double> r, std::span<double> z) const {
        for (std::size_t i = 0; i < n; ++i) {
            if (diag_pos[i] < 0) {
                z[i] = r[i];
                continue;
            }
            double s = r[i];
            for (std::int64_t p = indptr[i]; p < diag_pos[i]; ++p) {
                s -= data[static_cast<std::size_t>(p)] *
                     z[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])];
            }
            z[i] = s;
        }
        for (std::size_t i = n; i-- > 0;) {
            if (diag_pos[i] < 0) {
                continue;
            }
            double s = z[i];
            for (std::int64_t p = diag_pos[i] + 1; p < indptr[i + 1]; ++p) {
                s -= data[static_cast<std::size_t>(p)] *
                     z[static_cast<std::size_t>(indices[static_cast<std::size_t>(p)])];
            }
            double u_ii = data[static_cast<std::size_t>(diag_pos[i])];
            if (std::abs(u_ii) < 1e-15) {
                u_ii = (u_ii >= 0.0) ? 1e-15 : -1e-15;
            }
            z[i] = s / u_ii;
        }
    }
};

std::vector<double> extract_diag_inv(const CsrMatrix& A) {
    std::vector<double> diag_inv(A.rows, 1.0);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        double d = 0.0;
        for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
            if (A.indices[static_cast<std::size_t>(p)] == ii) {
                d = A.data[static_cast<std::size_t>(p)];
                break;
            }
        }
        diag_inv[i] = (std::abs(d) > 1e-15) ? (1.0 / d) : 1.0;
    }
    return diag_inv;
}

void gauss_seidel_forward(
    const CsrMatrix& A,
    std::span<const double> diag_inv,
    std::span<const double> b,
    std::span<double> x) {
    for (std::size_t i = 0; i < A.rows; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        double s = b[i];
        for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
            const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
            if (j != ii) {
                s -= A.data[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(j)];
            }
        }
        x[i] = s * diag_inv[i];
    }
}

void gauss_seidel_backward(
    const CsrMatrix& A,
    std::span<const double> diag_inv,
    std::span<const double> b,
    std::span<double> x) {
    for (std::size_t i = A.rows; i-- > 0;) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        double s = b[i];
        for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
            const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
            if (j != ii) {
                s -= A.data[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(j)];
            }
        }
        x[i] = s * diag_inv[i];
    }
}

// ============================================================================
// Geometric Multigrid Helpers (2D & 3D)
// ============================================================================

struct GmgLevel2D {
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t stride = 1;
    double inv_h2 = 1.0;
    double inv_h2_end_r = 1.0;
    double inv_h2_end_c = 1.0;
    std::vector<double> u;
    std::vector<double> rhs;
    std::vector<double> res;
};

void gmg_2d_apply_residual(
    const GmgLevel2D& lvl,
    bool dirichlet_bc,
    double alpha,
    std::span<double> res_out) {
    const std::size_t h = lvl.h;
    const std::size_t w = lvl.w;
    const double inv_h2 = lvl.inv_h2;
    const double inv_h2_er = lvl.inv_h2_end_r;
    const double inv_h2_ec = lvl.inv_h2_end_c;
    const double* u = lvl.u.data();
    const double* f = lvl.rhs.data();
    double* r = res_out.data();

    const int workers = sparse_workers(h * w);
    slimcv::detail::partition(h, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        for (std::size_t row = r_begin; row < r_end; ++row) {
            const std::size_t base = row * w;
            const double r_end_diag = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_er : 0.0);
            const double r_beg_diag = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
            for (std::size_t col = 0; col < w; ++col) {
                const std::size_t idx = base + col;
                double sum_nbr = 0.0;
                if (row > 0) sum_nbr += u[idx - w];
                if (row + 1 < h) sum_nbr += u[idx + w];
                if (col > 0) sum_nbr += u[idx - 1];
                if (col + 1 < w) sum_nbr += u[idx + 1];
                const double c_beg_diag = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                const double c_end_diag = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_ec : 0.0);
                const double diag = alpha + r_beg_diag + r_end_diag + c_beg_diag + c_end_diag;
                const double Au = diag * u[idx] - inv_h2 * sum_nbr;
                r[idx] = f[idx] - Au;
            }
        }
    });
}

void gmg_2d_rbgs_sweep(
    GmgLevel2D& lvl,
    bool dirichlet_bc,
    double alpha,
    int color) {
    const std::size_t h = lvl.h;
    const std::size_t w = lvl.w;
    const double inv_h2 = lvl.inv_h2;
    const double inv_h2_er = lvl.inv_h2_end_r;
    const double inv_h2_ec = lvl.inv_h2_end_c;
    double* u = lvl.u.data();
    const double* f = lvl.rhs.data();

    const int workers = sparse_workers(h * w);
    slimcv::detail::partition(h, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        for (std::size_t row = r_begin; row < r_end; ++row) {
            const std::size_t base = row * w;
            const std::size_t start_col = (static_cast<std::size_t>(color) ^ (row & 1u)) & 1u;
            const double r_beg_diag = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
            const double r_end_diag = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_er : 0.0);
            if (dirichlet_bc && row > 0 && row + 1 < h) {
                const double inv_diag = 1.0 / (alpha + 4.0 * inv_h2);
                std::size_t col = start_col;
                if (col == 0 && w > 0) {
                    const std::size_t idx = base;
                    const double nbr = u[idx - w] + u[idx + w] + (w > 1 ? u[idx + 1] : 0.0);
                    const double c_end = (w > 1) ? inv_h2 : inv_h2_ec;
                    u[idx] = (f[idx] + inv_h2 * nbr) / (alpha + 3.0 * inv_h2 + c_end);
                    col += 2;
                }
                const std::size_t interior_end = (w > 1) ? (w - 1) : 0;
                for (; col < interior_end; col += 2) {
                    const std::size_t idx = base + col;
                    const double nbr = u[idx - w] + u[idx + w] + u[idx - 1] + u[idx + 1];
                    u[idx] = (f[idx] + inv_h2 * nbr) * inv_diag;
                }
                if (col == w - 1 && w > 1) {
                    const std::size_t idx = base + col;
                    const double nbr = u[idx - w] + u[idx + w] + u[idx - 1];
                    u[idx] = (f[idx] + inv_h2 * nbr) / (alpha + 3.0 * inv_h2 + inv_h2_ec);
                }
            } else {
                for (std::size_t col = start_col; col < w; col += 2) {
                    const std::size_t idx = base + col;
                    double nbr = 0.0;
                    if (row > 0) nbr += u[idx - w];
                    if (row + 1 < h) nbr += u[idx + w];
                    if (col > 0) nbr += u[idx - 1];
                    if (col + 1 < w) nbr += u[idx + 1];
                    const double c_beg_diag = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                    const double c_end_diag = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_ec : 0.0);
                    const double diag = alpha + r_beg_diag + r_end_diag + c_beg_diag + c_end_diag;
                    u[idx] = (f[idx] + inv_h2 * nbr) / diag;
                }
            }
        }
    });
}

void gmg_2d_restrict(
    std::span<const double> r_fine,
    std::size_t hf,
    std::size_t wf,
    std::span<double> rhs_coarse,
    std::size_t hc,
    std::size_t wc,
    bool dirichlet_bc) {
    const int workers = sparse_workers(hc * wc);
    slimcv::detail::partition(hc, workers, [&](std::size_t rc_begin, std::size_t rc_end, std::size_t) {
        for (std::size_t rc = rc_begin; rc < rc_end; ++rc) {
            const std::size_t rf = 2 * rc + 1;
            for (std::size_t cc = 0; cc < wc; ++cc) {
                const std::size_t cf = 2 * cc + 1;
                double acc = 0.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const std::ptrdiff_t rr = static_cast<std::ptrdiff_t>(rf) + dr;
                    double wr = (dr == 0) ? 2.0 : 1.0;
                    if (!dirichlet_bc && rc == 0 && dr == -1) {
                        wr = 2.0; // Adjoint of Neumann prolongation at boundary index 0
                    }
                    if (rr < 0 || rr >= static_cast<std::ptrdiff_t>(hf)) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        const std::ptrdiff_t ccol = static_cast<std::ptrdiff_t>(cf) + dc;
                        double wc_wt = (dc == 0) ? 2.0 : 1.0;
                        if (!dirichlet_bc && cc == 0 && dc == -1) {
                            wc_wt = 2.0;
                        }
                        if (ccol < 0 || ccol >= static_cast<std::ptrdiff_t>(wf)) continue;
                        acc += (wr * wc_wt) *
                               r_fine[static_cast<std::size_t>(rr) * wf + static_cast<std::size_t>(ccol)];
                    }
                }
                rhs_coarse[rc * wc + cc] = acc * (1.0 / 16.0);
            }
        }
    });
}

void gmg_2d_prolongate_add(
    std::span<const double> u_coarse,
    std::size_t hc,
    std::size_t wc,
    std::span<double> u_fine,
    std::size_t hf,
    std::size_t wf,
    bool dirichlet_bc) {
    auto sample_c = [&](std::ptrdiff_t rc, std::ptrdiff_t cc) -> double {
        if (rc < 0 || rc >= static_cast<std::ptrdiff_t>(hc) ||
            cc < 0 || cc >= static_cast<std::ptrdiff_t>(wc)) {
            if (dirichlet_bc) {
                return 0.0;
            }
            const std::size_t r_clamp = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(rc, 0, static_cast<std::ptrdiff_t>(hc) - 1));
            const std::size_t c_clamp = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(cc, 0, static_cast<std::ptrdiff_t>(wc) - 1));
            return u_coarse[r_clamp * wc + c_clamp];
        }
        return u_coarse[static_cast<std::size_t>(rc) * wc + static_cast<std::size_t>(cc)];
    };

    const int workers = sparse_workers(hf * wf);
    slimcv::detail::partition(hf, workers, [&](std::size_t rf_begin, std::size_t rf_end, std::size_t) {
        for (std::size_t rf = rf_begin; rf < rf_end; ++rf) {
            const bool r_odd = (rf & 1u) != 0;
            const std::ptrdiff_t rc0 = static_cast<std::ptrdiff_t>(rf) / 2 - (r_odd ? 0 : 1);
            for (std::size_t cf = 0; cf < wf; ++cf) {
                const bool c_odd = (cf & 1u) != 0;
                const std::ptrdiff_t cc0 = static_cast<std::ptrdiff_t>(cf) / 2 - (c_odd ? 0 : 1);
                double corr = 0.0;
                if (r_odd && c_odd) {
                    corr = sample_c(rc0, cc0);
                } else if (r_odd && !c_odd) {
                    corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1));
                } else if (!r_odd && c_odd) {
                    corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0 + 1, cc0));
                } else {
                    corr = 0.25 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1) +
                                   sample_c(rc0 + 1, cc0) + sample_c(rc0 + 1, cc0 + 1));
                }
                u_fine[rf * wf + cf] += corr;
            }
        }
    });
}

void gmg_2d_coarse_solve(
    GmgLevel2D& lvl,
    bool dirichlet_bc,
    double alpha,
    std::vector<double>& dense_L,
    bool& have_dense_L) {
    const std::size_t n = lvl.h * lvl.w;
    if (n == 0) {
        return;
    }
    if (!have_dense_L) {
        dense_L.assign(n * n, 0.0);
        const double inv_h2 = lvl.inv_h2;
        for (std::size_t r = 0; r < lvl.h; ++r) {
            const double r_beg = (r > 0 || dirichlet_bc) ? inv_h2 : 0.0;
            const double r_end = (r + 1 < lvl.h) ? inv_h2 : (dirichlet_bc ? lvl.inv_h2_end_r : 0.0);
            for (std::size_t c = 0; c < lvl.w; ++c) {
                const std::size_t idx = r * lvl.w + c;
                if (r > 0) dense_L[idx * n + (idx - lvl.w)] = -inv_h2;
                if (r + 1 < lvl.h) dense_L[idx * n + (idx + lvl.w)] = -inv_h2;
                if (c > 0) dense_L[idx * n + (idx - 1)] = -inv_h2;
                if (c + 1 < lvl.w) dense_L[idx * n + (idx + 1)] = -inv_h2;
                const double c_beg = (c > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                const double c_end = (c + 1 < lvl.w) ? inv_h2 : (dirichlet_bc ? lvl.inv_h2_end_c : 0.0);
                double diag = alpha + r_beg + r_end + c_beg + c_end;
                if (!dirichlet_bc && alpha <= 0.0 && idx == 0) {
                    diag += 1e-10 * inv_h2; // Pin nullspace for pure Neumann coarsest solve
                }
                dense_L[idx * n + idx] = diag;
            }
        }
        have_dense_L = dense_cholesky_factor(dense_L, n);
    }
    if (have_dense_L) {
        if (!dirichlet_bc && alpha <= 0.0) {
            double mean = 0.0;
            for (double v : lvl.rhs) mean += v;
            mean /= static_cast<double>(n);
            std::vector<double> rhs_zm(n);
            for (std::size_t i = 0; i < n; ++i) rhs_zm[i] = lvl.rhs[i] - mean;
            dense_cholesky_solve(dense_L, n, rhs_zm, lvl.u);
            double u_mean = 0.0;
            for (double v : lvl.u) u_mean += v;
            u_mean /= static_cast<double>(n);
            for (double& v : lvl.u) v -= u_mean;
        } else {
            dense_cholesky_solve(dense_L, n, lvl.rhs, lvl.u);
        }
    } else {
        std::fill(lvl.u.begin(), lvl.u.end(), 0.0);
        for (int it = 0; it < 40; ++it) {
            gmg_2d_rbgs_sweep(lvl, dirichlet_bc, alpha, 0);
            gmg_2d_rbgs_sweep(lvl, dirichlet_bc, alpha, 1);
        }
    }
}

struct GmgLevel3D {
    std::size_t d = 0;
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t stride = 1;
    double inv_h2 = 1.0;
    double inv_h2_end_d = 1.0;
    double inv_h2_end_r = 1.0;
    double inv_h2_end_c = 1.0;
    std::vector<double> u;
    std::vector<double> rhs;
    std::vector<double> res;
};

void gmg_3d_apply_residual(
    const GmgLevel3D& lvl,
    bool dirichlet_bc,
    double alpha,
    std::span<double> res_out) {
    const std::size_t d = lvl.d;
    const std::size_t h = lvl.h;
    const std::size_t w = lvl.w;
    const std::size_t hw = h * w;
    const double inv_h2 = lvl.inv_h2;
    const double inv_h2_ed = lvl.inv_h2_end_d;
    const double inv_h2_er = lvl.inv_h2_end_r;
    const double inv_h2_ec = lvl.inv_h2_end_c;
    const double* u = lvl.u.data();
    const double* f = lvl.rhs.data();
    double* r = res_out.data();

    const int workers = sparse_workers(d * hw);
    slimcv::detail::partition(d, workers, [&](std::size_t z_begin, std::size_t z_end, std::size_t) {
        for (std::size_t z = z_begin; z < z_end; ++z) {
            const double z_beg = (z > 0 || dirichlet_bc) ? inv_h2 : 0.0;
            const double z_end_d = (z + 1 < d) ? inv_h2 : (dirichlet_bc ? inv_h2_ed : 0.0);
            for (std::size_t row = 0; row < h; ++row) {
                const std::size_t base = z * hw + row * w;
                const double r_beg = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                const double r_end_d = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_er : 0.0);
                for (std::size_t col = 0; col < w; ++col) {
                    const std::size_t idx = base + col;
                    double nbr = 0.0;
                    if (z > 0) nbr += u[idx - hw];
                    if (z + 1 < d) nbr += u[idx + hw];
                    if (row > 0) nbr += u[idx - w];
                    if (row + 1 < h) nbr += u[idx + w];
                    if (col > 0) nbr += u[idx - 1];
                    if (col + 1 < w) nbr += u[idx + 1];
                    const double c_beg = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                    const double c_end_d = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_ec : 0.0);
                    const double diag = alpha + z_beg + z_end_d + r_beg + r_end_d + c_beg + c_end_d;
                    r[idx] = f[idx] - (diag * u[idx] - inv_h2 * nbr);
                }
            }
        }
    });
}

void gmg_3d_rbgs_sweep(
    GmgLevel3D& lvl,
    bool dirichlet_bc,
    double alpha,
    int color) {
    const std::size_t d = lvl.d;
    const std::size_t h = lvl.h;
    const std::size_t w = lvl.w;
    const std::size_t hw = h * w;
    const double inv_h2 = lvl.inv_h2;
    const double inv_h2_ed = lvl.inv_h2_end_d;
    const double inv_h2_er = lvl.inv_h2_end_r;
    const double inv_h2_ec = lvl.inv_h2_end_c;
    double* u = lvl.u.data();
    const double* f = lvl.rhs.data();

    const int workers = sparse_workers(d * hw);
    slimcv::detail::partition(d, workers, [&](std::size_t z_begin, std::size_t z_end, std::size_t) {
        for (std::size_t z = z_begin; z < z_end; ++z) {
            const double z_beg = (z > 0 || dirichlet_bc) ? inv_h2 : 0.0;
            const double z_end_d = (z + 1 < d) ? inv_h2 : (dirichlet_bc ? inv_h2_ed : 0.0);
            for (std::size_t row = 0; row < h; ++row) {
                const std::size_t base = z * hw + row * w;
                const std::size_t start_col = (static_cast<std::size_t>(color) ^ (z & 1u) ^ (row & 1u)) & 1u;
                const double r_beg = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                const double r_end_d = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_er : 0.0);
                if (dirichlet_bc && z > 0 && z + 1 < d && row > 0 && row + 1 < h) {
                    const double inv_diag = 1.0 / (alpha + 6.0 * inv_h2);
                    std::size_t col = start_col;
                    if (col == 0 && w > 0) {
                        const std::size_t idx = base;
                        const double nbr = u[idx - hw] + u[idx + hw] + u[idx - w] + u[idx + w] +
                                           (w > 1 ? u[idx + 1] : 0.0);
                        const double c_end_d = (w > 1) ? inv_h2 : inv_h2_ec;
                        u[idx] = (f[idx] + inv_h2 * nbr) / (alpha + 5.0 * inv_h2 + c_end_d);
                        col += 2;
                    }
                    const std::size_t interior_end = (w > 1) ? (w - 1) : 0;
                    for (; col < interior_end; col += 2) {
                        const std::size_t idx = base + col;
                        const double nbr = u[idx - hw] + u[idx + hw] +
                                           u[idx - w] + u[idx + w] +
                                           u[idx - 1] + u[idx + 1];
                        u[idx] = (f[idx] + inv_h2 * nbr) * inv_diag;
                    }
                    if (col == w - 1 && w > 1) {
                        const std::size_t idx = base + col;
                        const double nbr = u[idx - hw] + u[idx + hw] + u[idx - w] + u[idx + w] + u[idx - 1];
                        u[idx] = (f[idx] + inv_h2 * nbr) / (alpha + 5.0 * inv_h2 + inv_h2_ec);
                    }
                } else {
                    for (std::size_t col = start_col; col < w; col += 2) {
                        const std::size_t idx = base + col;
                        double nbr = 0.0;
                        if (z > 0) nbr += u[idx - hw];
                        if (z + 1 < d) nbr += u[idx + hw];
                        if (row > 0) nbr += u[idx - w];
                        if (row + 1 < h) nbr += u[idx + w];
                        if (col > 0) nbr += u[idx - 1];
                        if (col + 1 < w) nbr += u[idx + 1];
                        const double c_beg = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                        const double c_end_d = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_ec : 0.0);
                        const double diag = alpha + z_beg + z_end_d + r_beg + r_end_d + c_beg + c_end_d;
                        u[idx] = (f[idx] + inv_h2 * nbr) / diag;
                    }
                }
            }
        }
    });
}

void gmg_3d_restrict(
    std::span<const double> r_fine,
    std::size_t df,
    std::size_t hf,
    std::size_t wf,
    std::span<double> rhs_coarse,
    std::size_t dc,
    std::size_t hc,
    std::size_t wc,
    bool dirichlet_bc) {
    const std::size_t hwf = hf * wf;
    const std::size_t hwc = hc * wc;
    const int workers = sparse_workers(dc * hwc);
    slimcv::detail::partition(dc, workers, [&](std::size_t zc_begin, std::size_t zc_end, std::size_t) {
        for (std::size_t zc = zc_begin; zc < zc_end; ++zc) {
            const std::size_t zf = 2 * zc + 1;
            for (std::size_t rc = 0; rc < hc; ++rc) {
                const std::size_t rf = 2 * rc + 1;
                for (std::size_t cc = 0; cc < wc; ++cc) {
                    const std::size_t cf = 2 * cc + 1;
                    double acc = 0.0;
                    for (int dz = -1; dz <= 1; ++dz) {
                        const std::ptrdiff_t zz = static_cast<std::ptrdiff_t>(zf) + dz;
                        if (zz < 0 || zz >= static_cast<std::ptrdiff_t>(df)) continue;
                        double wz = (dz == 0) ? 2.0 : 1.0;
                        if (!dirichlet_bc && zc == 0 && dz == -1) wz = 2.0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            const std::ptrdiff_t rr = static_cast<std::ptrdiff_t>(rf) + dr;
                            if (rr < 0 || rr >= static_cast<std::ptrdiff_t>(hf)) continue;
                            double wr = (dr == 0) ? 2.0 : 1.0;
                            if (!dirichlet_bc && rc == 0 && dr == -1) wr = 2.0;
                            const double wzr = wz * wr;
                            for (int dc_off = -1; dc_off <= 1; ++dc_off) {
                                const std::ptrdiff_t ccol = static_cast<std::ptrdiff_t>(cf) + dc_off;
                                if (ccol < 0 || ccol >= static_cast<std::ptrdiff_t>(wf)) continue;
                                double wc_wt = (dc_off == 0) ? 2.0 : 1.0;
                                if (!dirichlet_bc && cc == 0 && dc_off == -1) wc_wt = 2.0;
                                acc += (wzr * wc_wt) * r_fine[static_cast<std::size_t>(zz) * hwf +
                                                              static_cast<std::size_t>(rr) * wf +
                                                              static_cast<std::size_t>(ccol)];
                            }
                        }
                    }
                    rhs_coarse[zc * hwc + rc * wc + cc] = acc * (1.0 / 64.0);
                }
            }
        }
    });
}

void gmg_3d_prolongate_add(
    std::span<const double> u_coarse,
    std::size_t dc,
    std::size_t hc,
    std::size_t wc,
    std::span<double> u_fine,
    std::size_t df,
    std::size_t hf,
    std::size_t wf,
    bool dirichlet_bc) {
    const std::size_t hwc = hc * wc;
    const std::size_t hwf = hf * wf;

    auto sample_c = [&](std::ptrdiff_t zc, std::ptrdiff_t rc, std::ptrdiff_t cc) -> double {
        if (zc < 0 || zc >= static_cast<std::ptrdiff_t>(dc) ||
            rc < 0 || rc >= static_cast<std::ptrdiff_t>(hc) ||
            cc < 0 || cc >= static_cast<std::ptrdiff_t>(wc)) {
            if (dirichlet_bc) {
                return 0.0;
            }
            const std::size_t z_cl = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(zc, 0, static_cast<std::ptrdiff_t>(dc) - 1));
            const std::size_t r_cl = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(rc, 0, static_cast<std::ptrdiff_t>(hc) - 1));
            const std::size_t c_cl = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(cc, 0, static_cast<std::ptrdiff_t>(wc) - 1));
            return u_coarse[z_cl * hwc + r_cl * wc + c_cl];
        }
        return u_coarse[static_cast<std::size_t>(zc) * hwc +
                        static_cast<std::size_t>(rc) * wc +
                        static_cast<std::size_t>(cc)];
    };

    const int workers = sparse_workers(df * hwf);
    slimcv::detail::partition(df, workers, [&](std::size_t zf_begin, std::size_t zf_end, std::size_t) {
        for (std::size_t zf = zf_begin; zf < zf_end; ++zf) {
            const bool z_odd = (zf & 1u) != 0;
            const std::ptrdiff_t zc0 = static_cast<std::ptrdiff_t>(zf) / 2 - (z_odd ? 0 : 1);
            const std::ptrdiff_t zc1 = z_odd ? zc0 : (zc0 + 1);
            const double wz = z_odd ? 1.0 : 0.5;
            for (std::size_t rf = 0; rf < hf; ++rf) {
                const bool r_odd = (rf & 1u) != 0;
                const std::ptrdiff_t rc0 = static_cast<std::ptrdiff_t>(rf) / 2 - (r_odd ? 0 : 1);
                const std::ptrdiff_t rc1 = r_odd ? rc0 : (rc0 + 1);
                const double wr = r_odd ? 1.0 : 0.5;
                for (std::size_t cf = 0; cf < wf; ++cf) {
                    const bool c_odd = (cf & 1u) != 0;
                    const std::ptrdiff_t cc0 = static_cast<std::ptrdiff_t>(cf) / 2 - (c_odd ? 0 : 1);
                    const std::ptrdiff_t cc1 = c_odd ? cc0 : (cc0 + 1);
                    const double wc_wt = c_odd ? 1.0 : 0.5;
                    double corr = 0.0;
                    if (z_odd && r_odd && c_odd) {
                        corr = sample_c(zc0, rc0, cc0);
                    } else {
                        const int nz = z_odd ? 1 : 2;
                        const int nr = r_odd ? 1 : 2;
                        const int nc = c_odd ? 1 : 2;
                        const std::ptrdiff_t zs[2] = {zc0, zc1};
                        const std::ptrdiff_t rs[2] = {rc0, rc1};
                        const std::ptrdiff_t cs[2] = {cc0, cc1};
                        for (int iz = 0; iz < nz; ++iz) {
                            for (int ir = 0; ir < nr; ++ir) {
                                for (int ic = 0; ic < nc; ++ic) {
                                    corr += sample_c(zs[iz], rs[ir], cs[ic]);
                                }
                            }
                        }
                        corr *= wz * wr * wc_wt;
                    }
                    u_fine[zf * hwf + rf * wf + cf] += corr;
                }
            }
        }
    });
}

void gmg_3d_coarse_solve(
    GmgLevel3D& lvl,
    bool dirichlet_bc,
    double alpha,
    std::vector<double>& dense_L,
    bool& have_dense_L) {
    const std::size_t hw = lvl.h * lvl.w;
    const std::size_t n = lvl.d * hw;
    if (n == 0) {
        return;
    }
    if (n <= 256) {
        if (!have_dense_L) {
            dense_L.assign(n * n, 0.0);
            const double inv_h2 = lvl.inv_h2;
            for (std::size_t z = 0; z < lvl.d; ++z) {
                const double z_beg = (z > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                const double z_end_d = (z + 1 < lvl.d) ? inv_h2 : (dirichlet_bc ? lvl.inv_h2_end_d : 0.0);
                for (std::size_t r = 0; r < lvl.h; ++r) {
                    const double r_beg = (r > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                    const double r_end_d = (r + 1 < lvl.h) ? inv_h2 : (dirichlet_bc ? lvl.inv_h2_end_r : 0.0);
                    for (std::size_t c = 0; c < lvl.w; ++c) {
                        const std::size_t idx = z * hw + r * lvl.w + c;
                        if (z > 0) dense_L[idx * n + (idx - hw)] = -inv_h2;
                        if (z + 1 < lvl.d) dense_L[idx * n + (idx + hw)] = -inv_h2;
                        if (r > 0) dense_L[idx * n + (idx - lvl.w)] = -inv_h2;
                        if (r + 1 < lvl.h) dense_L[idx * n + (idx + lvl.w)] = -inv_h2;
                        if (c > 0) dense_L[idx * n + (idx - 1)] = -inv_h2;
                        if (c + 1 < lvl.w) dense_L[idx * n + (idx + 1)] = -inv_h2;
                        const double c_beg = (c > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                        const double c_end_d = (c + 1 < lvl.w) ? inv_h2 : (dirichlet_bc ? lvl.inv_h2_end_c : 0.0);
                        double diag = alpha + z_beg + z_end_d + r_beg + r_end_d + c_beg + c_end_d;
                        if (!dirichlet_bc && alpha <= 0.0 && idx == 0) {
                            diag += 1e-10 * inv_h2;
                        }
                        dense_L[idx * n + idx] = diag;
                    }
                }
            }
            have_dense_L = dense_cholesky_factor(dense_L, n);
        }
        if (have_dense_L) {
            if (!dirichlet_bc && alpha <= 0.0) {
                double mean = 0.0;
                for (double v : lvl.rhs) mean += v;
                mean /= static_cast<double>(n);
                std::vector<double> rhs_zm(n);
                for (std::size_t i = 0; i < n; ++i) rhs_zm[i] = lvl.rhs[i] - mean;
                dense_cholesky_solve(dense_L, n, rhs_zm, lvl.u);
                double u_mean = 0.0;
                for (double v : lvl.u) u_mean += v;
                u_mean /= static_cast<double>(n);
                for (double& v : lvl.u) v -= u_mean;
            } else {
                dense_cholesky_solve(dense_L, n, lvl.rhs, lvl.u);
            }
            return;
        }
    }
    std::fill(lvl.u.begin(), lvl.u.end(), 0.0);
    for (int it = 0; it < 60; ++it) {
        gmg_3d_rbgs_sweep(lvl, dirichlet_bc, alpha, 0);
        gmg_3d_rbgs_sweep(lvl, dirichlet_bc, alpha, 1);
    }
}

void gmg_2d_vcycle(
    std::vector<GmgLevel2D>& levels,
    std::size_t lvl_idx,
    bool dirichlet_bc,
    double alpha,
    std::vector<double>& coarse_L,
    bool& have_coarse_L) {
    if (lvl_idx + 1 == levels.size()) {
        gmg_2d_coarse_solve(levels[lvl_idx], dirichlet_bc, alpha, coarse_L, have_coarse_L);
        return;
    }

    auto& fine = levels[lvl_idx];
    auto& coarse = levels[lvl_idx + 1];

    const int sweeps = (!dirichlet_bc && alpha == 0.0) ? 3 : 2;
    // Pre-smoothing: Red-Black Gauss-Seidel sweeps
    for (int s = 0; s < sweeps; ++s) {
        gmg_2d_rbgs_sweep(fine, dirichlet_bc, alpha, 0);
        gmg_2d_rbgs_sweep(fine, dirichlet_bc, alpha, 1);
    }

    gmg_2d_apply_residual(fine, dirichlet_bc, alpha, fine.res);
    gmg_2d_restrict(fine.res, fine.h, fine.w, coarse.rhs, coarse.h, coarse.w, dirichlet_bc);

    std::fill(coarse.u.begin(), coarse.u.end(), 0.0);
    gmg_2d_vcycle(levels, lvl_idx + 1, dirichlet_bc, alpha, coarse_L, have_coarse_L);

    gmg_2d_prolongate_add(coarse.u, coarse.h, coarse.w, fine.u, fine.h, fine.w, dirichlet_bc);

    // Post-smoothing: reverse color order for symmetric V-cycle
    for (int s = 0; s < sweeps; ++s) {
        gmg_2d_rbgs_sweep(fine, dirichlet_bc, alpha, 1);
        gmg_2d_rbgs_sweep(fine, dirichlet_bc, alpha, 0);
    }
}

void gmg_3d_vcycle(
    std::vector<GmgLevel3D>& levels,
    std::size_t lvl_idx,
    bool dirichlet_bc,
    double alpha,
    std::vector<double>& coarse_L,
    bool& have_coarse_L) {
    if (lvl_idx + 1 == levels.size()) {
        gmg_3d_coarse_solve(levels[lvl_idx], dirichlet_bc, alpha, coarse_L, have_coarse_L);
        return;
    }

    auto& fine = levels[lvl_idx];
    auto& coarse = levels[lvl_idx + 1];

    const int sweeps = (!dirichlet_bc && alpha == 0.0) ? 3 : 2;
    for (int s = 0; s < sweeps; ++s) {
        gmg_3d_rbgs_sweep(fine, dirichlet_bc, alpha, 0);
        gmg_3d_rbgs_sweep(fine, dirichlet_bc, alpha, 1);
    }

    gmg_3d_apply_residual(fine, dirichlet_bc, alpha, fine.res);
    gmg_3d_restrict(fine.res, fine.d, fine.h, fine.w, coarse.rhs, coarse.d, coarse.h, coarse.w, dirichlet_bc);

    std::fill(coarse.u.begin(), coarse.u.end(), 0.0);
    gmg_3d_vcycle(levels, lvl_idx + 1, dirichlet_bc, alpha, coarse_L, have_coarse_L);

    gmg_3d_prolongate_add(coarse.u, coarse.d, coarse.h, coarse.w, fine.u, fine.d, fine.h, fine.w, dirichlet_bc);

    for (int s = 0; s < sweeps; ++s) {
        gmg_3d_rbgs_sweep(fine, dirichlet_bc, alpha, 1);
        gmg_3d_rbgs_sweep(fine, dirichlet_bc, alpha, 0);
    }
}

} // namespace

// ============================================================================
// CSR Construction & Matrix Operations
// ============================================================================

CsrMatrix build_csr_from_coo(
    std::size_t rows,
    std::size_t cols,
    std::span<const std::int64_t> row_idx,
    std::span<const std::int64_t> col_idx,
    std::span<const double> vals) {
    if (row_idx.size() != col_idx.size() || col_idx.size() != vals.size()) {
        throw std::invalid_argument("COO arrays row_idx, col_idx, and vals must have equal length");
    }
    CsrMatrix A;
    A.rows = rows;
    A.cols = cols;
    A.indptr.assign(rows + 1, 0);

    const std::size_t nnz = vals.size();
    for (std::size_t k = 0; k < nnz; ++k) {
        const std::int64_t r = row_idx[k];
        const std::int64_t c = col_idx[k];
        if (r < 0 || static_cast<std::size_t>(r) >= rows ||
            c < 0 || static_cast<std::size_t>(c) >= cols) {
            throw std::invalid_argument("COO index out of bounds");
        }
        ++A.indptr[static_cast<std::size_t>(r) + 1];
    }

    for (std::size_t r = 0; r < rows; ++r) {
        A.indptr[r + 1] += A.indptr[r];
    }

    std::vector<std::int64_t> tmp_cols(nnz);
    std::vector<double> tmp_vals(nnz);
    std::vector<std::int64_t> cursor = A.indptr;
    for (std::size_t k = 0; k < nnz; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_idx[k]);
        const std::size_t pos = static_cast<std::size_t>(cursor[r]++);
        tmp_cols[pos] = col_idx[k];
        tmp_vals[pos] = vals[k];
    }

    A.indices.reserve(nnz);
    A.data.reserve(nnz);
    std::vector<std::int64_t> new_indptr(rows + 1, 0);
    std::vector<std::pair<std::int64_t, double>> row_buf;

    for (std::size_t r = 0; r < rows; ++r) {
        const std::int64_t start = A.indptr[r];
        const std::int64_t end = A.indptr[r + 1];
        const std::size_t len = static_cast<std::size_t>(end - start);
        if (len == 0) {
            new_indptr[r + 1] = new_indptr[r];
            continue;
        }
        if (len == 1) {
            A.indices.push_back(tmp_cols[static_cast<std::size_t>(start)]);
            A.data.push_back(tmp_vals[static_cast<std::size_t>(start)]);
            new_indptr[r + 1] = new_indptr[r] + 1;
            continue;
        }
        row_buf.resize(len);
        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t pos = static_cast<std::size_t>(start) + k;
            row_buf[k] = {tmp_cols[pos], tmp_vals[pos]};
        }
        std::sort(row_buf.begin(), row_buf.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        std::int64_t prev_col = row_buf[0].first;
        double acc = row_buf[0].second;
        for (std::size_t k = 1; k < len; ++k) {
            if (row_buf[k].first == prev_col) {
                acc += row_buf[k].second;
            } else {
                A.indices.push_back(prev_col);
                A.data.push_back(acc);
                prev_col = row_buf[k].first;
                acc = row_buf[k].second;
            }
        }
        A.indices.push_back(prev_col);
        A.data.push_back(acc);
        new_indptr[r + 1] = static_cast<std::int64_t>(A.indices.size());
    }
    A.indptr = std::move(new_indptr);
    return A;
}

CsrMatrix normalize_csr(
    std::size_t rows,
    std::size_t cols,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> vals) {
    if (indptr.size() != rows + 1) {
        throw std::invalid_argument("CSR indptr length must equal rows + 1");
    }
    if (indices.size() != vals.size()) {
        throw std::invalid_argument("CSR indices and data must have equal length");
    }
    if (indptr[0] != 0 || static_cast<std::size_t>(indptr[rows]) != vals.size()) {
        throw std::invalid_argument("Invalid CSR indptr endpoints");
    }

    bool strictly_sorted = true;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::int64_t s = indptr[r];
        const std::int64_t e = indptr[r + 1];
        if (s > e) {
            throw std::invalid_argument("CSR indptr must be non-decreasing");
        }
        std::int64_t prev = -1;
        for (std::int64_t p = s; p < e; ++p) {
            const std::int64_t c = indices[static_cast<std::size_t>(p)];
            if (c < 0 || static_cast<std::size_t>(c) >= cols) {
                throw std::invalid_argument("CSR column index out of bounds");
            }
            if (c <= prev) {
                strictly_sorted = false;
            }
            prev = c;
        }
    }

    if (strictly_sorted) {
        CsrMatrix A;
        A.rows = rows;
        A.cols = cols;
        A.indptr.assign(indptr.begin(), indptr.end());
        A.indices.assign(indices.begin(), indices.end());
        A.data.assign(vals.begin(), vals.end());
        return A;
    }

    CsrMatrix A;
    A.rows = rows;
    A.cols = cols;
    A.indptr.assign(rows + 1, 0);
    A.indices.reserve(indices.size());
    A.data.reserve(vals.size());
    std::vector<std::pair<std::int64_t, double>> row_buf;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::int64_t s = indptr[r];
        const std::int64_t e = indptr[r + 1];
        const std::size_t len = static_cast<std::size_t>(e - s);
        if (len == 0) {
            A.indptr[r + 1] = A.indptr[r];
            continue;
        }
        row_buf.resize(len);
        for (std::size_t k = 0; k < len; ++k) {
            const std::size_t pos = static_cast<std::size_t>(s) + k;
            row_buf[k] = {indices[pos], vals[pos]};
        }
        std::sort(row_buf.begin(), row_buf.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        std::int64_t prev_col = row_buf[0].first;
        double acc = row_buf[0].second;
        for (std::size_t k = 1; k < len; ++k) {
            if (row_buf[k].first == prev_col) {
                acc += row_buf[k].second;
            } else {
                A.indices.push_back(prev_col);
                A.data.push_back(acc);
                prev_col = row_buf[k].first;
                acc = row_buf[k].second;
            }
        }
        A.indices.push_back(prev_col);
        A.data.push_back(acc);
        A.indptr[r + 1] = static_cast<std::int64_t>(A.indices.size());
    }
    return A;
}

CsrMatrix csr_transpose(const CsrMatrix& A) {
    if (A.indptr.size() != A.rows + 1) {
        throw std::invalid_argument("Invalid CSR matrix indptr in csr_transpose");
    }
    CsrMatrix T;
    T.rows = A.cols;
    T.cols = A.rows;
    T.indptr.assign(T.rows + 1, 0);

    const std::size_t nnz = A.nnz();
    for (std::size_t p = 0; p < nnz; ++p) {
        const std::int64_t c = A.indices[p];
        if (c < 0 || static_cast<std::size_t>(c) >= A.cols) {
            throw std::invalid_argument("Column index out of bounds in csr_transpose");
        }
        ++T.indptr[static_cast<std::size_t>(c) + 1];
    }
    for (std::size_t r = 0; r < T.rows; ++r) {
        T.indptr[r + 1] += T.indptr[r];
    }

    T.indices.resize(nnz);
    T.data.resize(nnz);
    std::vector<std::int64_t> cursor = T.indptr;
    for (std::size_t r = 0; r < A.rows; ++r) {
        const std::int64_t rr = static_cast<std::int64_t>(r);
        for (std::int64_t p = A.indptr[r]; p < A.indptr[r + 1]; ++p) {
            const std::size_t c = static_cast<std::size_t>(A.indices[static_cast<std::size_t>(p)]);
            const std::size_t dst = static_cast<std::size_t>(cursor[c]++);
            T.indices[dst] = rr;
            T.data[dst] = A.data[static_cast<std::size_t>(p)];
        }
    }
    return T;
}

void csr_spmv(const CsrMatrix& A, std::span<const double> x, std::span<double> y) {
    if (A.indptr.size() != A.rows + 1) {
        throw std::invalid_argument("Invalid CSR matrix indptr in csr_spmv");
    }
    if (x.size() != A.cols || y.size() != A.rows) {
        throw std::invalid_argument("Dimension mismatch in csr_spmv");
    }
    const std::int64_t* indptr = A.indptr.data();
    const std::int64_t* indices = A.indices.data();
    const double* data = A.data.data();
    const double* x_ptr = x.data();
    double* y_ptr = y.data();

    const int workers = sparse_workers(A.nnz() + A.rows);
    slimcv::detail::partition(A.rows, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            double sum = 0.0;
            const std::int64_t p_end = indptr[r + 1];
            for (std::int64_t p = indptr[r]; p < p_end; ++p) {
                sum += data[p] * x_ptr[indices[p]];
            }
            y_ptr[r] = sum;
        }
    });
}

CsrMatrix csr_spmm(const CsrMatrix& A, const CsrMatrix& B) {
    if (A.cols != B.rows) {
        throw std::invalid_argument("Dimension mismatch in csr_spmm");
    }
    if (A.indptr.size() != A.rows + 1 || B.indptr.size() != B.rows + 1) {
        throw std::invalid_argument("Invalid CSR indptr in csr_spmm");
    }

    CsrMatrix C;
    C.rows = A.rows;
    C.cols = B.cols;
    C.indptr.assign(C.rows + 1, 0);
    if (A.rows == 0 || B.cols == 0) {
        return C;
    }

    std::vector<std::vector<std::int64_t>> row_cols(A.rows);
    std::vector<std::vector<double>> row_vals(A.rows);

    const int workers = sparse_workers(A.nnz() + B.nnz());
    slimcv::detail::partition(A.rows, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        std::vector<std::int64_t> marker(B.cols, -1);
        std::vector<double> acc(B.cols, 0.0);
        std::vector<std::int64_t> touched;
        std::vector<std::pair<std::int64_t, double>> pairs;

        for (std::size_t r = r_begin; r < r_end; ++r) {
            const std::int64_t mark = static_cast<std::int64_t>(r);
            touched.clear();
            for (std::int64_t pa = A.indptr[r]; pa < A.indptr[r + 1]; ++pa) {
                const std::size_t k = static_cast<std::size_t>(A.indices[static_cast<std::size_t>(pa)]);
                const double a_rk = A.data[static_cast<std::size_t>(pa)];
                for (std::int64_t pb = B.indptr[k]; pb < B.indptr[k + 1]; ++pb) {
                    const std::int64_t c = B.indices[static_cast<std::size_t>(pb)];
                    const std::size_t cu = static_cast<std::size_t>(c);
                    const double prod = a_rk * B.data[static_cast<std::size_t>(pb)];
                    if (marker[cu] != mark) {
                        marker[cu] = mark;
                        acc[cu] = prod;
                        touched.push_back(c);
                    } else {
                        acc[cu] += prod;
                    }
                }
            }
            if (touched.empty()) {
                continue;
            }
            pairs.clear();
            pairs.reserve(touched.size());
            for (std::int64_t c : touched) {
                const double v = acc[static_cast<std::size_t>(c)];
                if (v != 0.0) {
                    pairs.emplace_back(c, v);
                }
            }
            std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            row_cols[r].reserve(pairs.size());
            row_vals[r].reserve(pairs.size());
            for (const auto& kv : pairs) {
                row_cols[r].push_back(kv.first);
                row_vals[r].push_back(kv.second);
            }
        }
    });

    for (std::size_t r = 0; r < A.rows; ++r) {
        C.indptr[r + 1] = C.indptr[r] + static_cast<std::int64_t>(row_cols[r].size());
    }
    const std::size_t total_nnz = static_cast<std::size_t>(C.indptr[A.rows]);
    C.indices.reserve(total_nnz);
    C.data.reserve(total_nnz);
    for (std::size_t r = 0; r < A.rows; ++r) {
        C.indices.insert(C.indices.end(), row_cols[r].begin(), row_cols[r].end());
        C.data.insert(C.data.end(), row_vals[r].begin(), row_vals[r].end());
    }
    return C;
}

// ============================================================================
// Smoothed-Aggregation AMG Preconditioner
// ============================================================================

AmgPreconditioner::AmgPreconditioner(
    const CsrMatrix& A,
    std::size_t max_levels,
    std::size_t coarse_size,
    double strength_threshold,
    int smooth_sweeps) {
    setup(A, max_levels, coarse_size, strength_threshold, smooth_sweeps);
}

void AmgPreconditioner::setup(
    const CsrMatrix& A,
    std::size_t max_levels,
    std::size_t coarse_size,
    double strength_threshold,
    int smooth_sweeps) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("AmgPreconditioner requires a square matrix");
    }
    levels_.clear();
    coarse_cholesky_.clear();
    coarse_n_ = 0;
    coarse_spd_ = false;
    smooth_sweeps_ = std::max(1, smooth_sweeps);

    if (A.rows == 0) {
        return;
    }

    CsrMatrix cur_A = A;
    for (std::size_t lvl = 0; lvl < max_levels; ++lvl) {
        Level entry;
        entry.A = std::move(cur_A);
        entry.diag_inv = extract_diag_inv(entry.A);
        const std::size_t n = entry.A.rows;

        if (n <= coarse_size || lvl + 1 >= max_levels) {
            levels_.push_back(std::move(entry));
            break;
        }

        // Compute diagonal magnitudes for symmetric strength of connection.
        std::vector<double> diag_abs(n, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            diag_abs[i] = std::max(1e-15, std::abs(1.0 / entry.diag_inv[i]));
        }

        auto run_aggregation = [&](double theta, std::vector<std::int64_t>& agg) -> std::size_t {
            agg.assign(n, -1);
            std::size_t num_aggs = 0;
            // Phase 1: greedy independent-set aggregation over strong neighbors.
            for (std::size_t i = 0; i < n; ++i) {
                if (agg[i] != -1) {
                    continue;
                }
                const std::int64_t ii = static_cast<std::int64_t>(i);
                bool has_agg_strong_nbr = false;
                for (std::int64_t p = entry.A.indptr[i]; p < entry.A.indptr[i + 1]; ++p) {
                    const std::int64_t j = entry.A.indices[static_cast<std::size_t>(p)];
                    if (j == ii) continue;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    const double val = std::abs(entry.A.data[static_cast<std::size_t>(p)]);
                    if (val > 0.0 && val >= theta * std::sqrt(diag_abs[i] * diag_abs[ju])) {
                        if (agg[ju] != -1) {
                            has_agg_strong_nbr = true;
                            break;
                        }
                    }
                }
                if (has_agg_strong_nbr) {
                    continue;
                }
                const std::int64_t agg_id = static_cast<std::int64_t>(num_aggs++);
                agg[i] = agg_id;
                for (std::int64_t p = entry.A.indptr[i]; p < entry.A.indptr[i + 1]; ++p) {
                    const std::int64_t j = entry.A.indices[static_cast<std::size_t>(p)];
                    if (j == ii) continue;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (agg[ju] != -1) continue;
                    const double val = std::abs(entry.A.data[static_cast<std::size_t>(p)]);
                    if (val > 0.0 && val >= theta * std::sqrt(diag_abs[i] * diag_abs[ju])) {
                        agg[ju] = agg_id;
                    }
                }
            }
            // Phase 2: attach remaining nodes to strongest aggregated neighbor.
            for (std::size_t i = 0; i < n; ++i) {
                if (agg[i] != -1) {
                    continue;
                }
                const std::int64_t ii = static_cast<std::int64_t>(i);
                std::int64_t best_agg = -1;
                double best_score = 0.0;
                for (std::int64_t p = entry.A.indptr[i]; p < entry.A.indptr[i + 1]; ++p) {
                    const std::int64_t j = entry.A.indices[static_cast<std::size_t>(p)];
                    if (j == ii) continue;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (agg[ju] == -1) continue;
                    const double val = std::abs(entry.A.data[static_cast<std::size_t>(p)]);
                    const double score = val / std::sqrt(diag_abs[i] * diag_abs[ju]);
                    if (val > 0.0 && score >= theta && score > best_score) {
                        best_score = score;
                        best_agg = agg[ju];
                    }
                }
                if (best_agg != -1) {
                    agg[i] = best_agg;
                } else {
                    agg[i] = static_cast<std::int64_t>(num_aggs++);
                }
            }
            return num_aggs;
        };

        std::vector<std::int64_t> agg;
        std::size_t nc = run_aggregation(strength_threshold, agg);
        if (nc > (n * 85) / 100 && strength_threshold > 0.0) {
            std::vector<std::int64_t> agg_relaxed;
            const std::size_t nc_relaxed = run_aggregation(0.0, agg_relaxed);
            if (nc_relaxed < nc) {
                agg = std::move(agg_relaxed);
                nc = nc_relaxed;
            }
        }
        if (nc == 0 || nc >= (n * 92) / 100) {
            levels_.push_back(std::move(entry));
            break;
        }

        // Build tentative piecewise-constant prolongator P0 (n x nc).
        CsrMatrix P0;
        P0.rows = n;
        P0.cols = nc;
        P0.indptr.resize(n + 1);
        P0.indices.resize(n);
        P0.data.assign(n, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            P0.indptr[i] = static_cast<std::int64_t>(i);
            P0.indices[i] = agg[i];
        }
        P0.indptr[n] = static_cast<std::int64_t>(n);

        // Estimate spectral radius of D^{-1} A via 10 power iterations bounded by Gershgorin.
        double gershgorin = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double row_sum = 0.0;
            for (std::int64_t p = entry.A.indptr[i]; p < entry.A.indptr[i + 1]; ++p) {
                row_sum += std::abs(entry.A.data[static_cast<std::size_t>(p)]);
            }
            gershgorin = std::max(gershgorin, row_sum * std::abs(entry.diag_inv[i]));
        }
        std::vector<double> pv(n), pw(n);
        for (std::size_t i = 0; i < n; ++i) {
            pv[i] = (i & 1u) ? -0.7 : 1.0;
        }
        double pv_norm = norm2(pv);
        if (pv_norm > 0.0) {
            for (double& v : pv) v /= pv_norm;
        }
        double rho_est = gershgorin;
        for (int it = 0; it < 10; ++it) {
            csr_spmv(entry.A, pv, pw);
            for (std::size_t i = 0; i < n; ++i) {
                pw[i] *= entry.diag_inv[i];
            }
            const double ray = std::abs(dot_product(pv, pw));
            const double pw_norm = norm2(pw);
            if (pw_norm < 1e-15) break;
            for (std::size_t i = 0; i < n; ++i) pv[i] = pw[i] / pw_norm;
            rho_est = ray;
        }
        const double rho = std::max(1e-12, std::min(gershgorin, rho_est * 1.1));
        const double omega = 4.0 / (3.0 * rho);

        // Smoothed prolongator: P = (I - omega D^{-1} A) P0 on rows with off-diagonals.
        CsrMatrix AP0 = csr_spmm(entry.A, P0);
        CsrMatrix P;
        P.rows = n;
        P.cols = nc;
        P.indptr.assign(n + 1, 0);
        P.indices.reserve(AP0.nnz() + n);
        P.data.reserve(AP0.nnz() + n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t row_nnz_a = entry.A.indptr[i + 1] - entry.A.indptr[i];
            if (row_nnz_a <= 1) {
                P.indices.push_back(agg[i]);
                P.data.push_back(1.0);
                P.indptr[i + 1] = P.indptr[i] + 1;
                continue;
            }
            const double scale = -omega * entry.diag_inv[i];
            const std::int64_t target_col = agg[i];
            bool saw_target = false;
            for (std::int64_t p = AP0.indptr[i]; p < AP0.indptr[i + 1]; ++p) {
                const std::int64_t col = AP0.indices[static_cast<std::size_t>(p)];
                double val = scale * AP0.data[static_cast<std::size_t>(p)];
                if (col == target_col) {
                    val += 1.0;
                    saw_target = true;
                }
                if (val != 0.0) {
                    P.indices.push_back(col);
                    P.data.push_back(val);
                }
            }
            if (!saw_target) {
                // Insert target_col in sorted order.
                const auto begin_it = P.indices.begin() + P.indptr[i];
                const auto pos_it = std::lower_bound(begin_it, P.indices.end(), target_col);
                const std::ptrdiff_t offset = pos_it - P.indices.begin();
                P.indices.insert(pos_it, target_col);
                P.data.insert(P.data.begin() + offset, 1.0);
            }
            P.indptr[i + 1] = static_cast<std::int64_t>(P.indices.size());
        }

        entry.P = std::move(P);
        entry.R = csr_transpose(entry.P);
        CsrMatrix AP = csr_spmm(entry.A, entry.P);
        cur_A = csr_spmm(entry.R, AP);
        levels_.push_back(std::move(entry));
    }

    // Factorize coarsest level directly.
    if (!levels_.empty()) {
        const CsrMatrix& Ac = levels_.back().A;
        coarse_n_ = Ac.rows;
        coarse_cholesky_.assign(coarse_n_ * coarse_n_, 0.0);
        for (std::size_t i = 0; i < coarse_n_; ++i) {
            for (std::int64_t p = Ac.indptr[i]; p < Ac.indptr[i + 1]; ++p) {
                const std::size_t j = static_cast<std::size_t>(Ac.indices[static_cast<std::size_t>(p)]);
                coarse_cholesky_[i * coarse_n_ + j] += Ac.data[static_cast<std::size_t>(p)];
            }
        }
        coarse_spd_ = dense_cholesky_factor(coarse_cholesky_, coarse_n_);
    }
}

void AmgPreconditioner::vcycle(std::size_t lvl, std::span<const double> b, std::span<double> x) const {
    const auto& level = levels_[lvl];
    const std::size_t n = level.A.rows;
    if (lvl + 1 == levels_.size()) {
        if (coarse_spd_) {
            dense_cholesky_solve(coarse_cholesky_, coarse_n_, b, x);
        } else {
            for (int it = 0; it < 30; ++it) {
                gauss_seidel_forward(level.A, level.diag_inv, b, x);
                gauss_seidel_backward(level.A, level.diag_inv, b, x);
            }
        }
        return;
    }

    for (int s = 0; s < smooth_sweeps_; ++s) {
        gauss_seidel_forward(level.A, level.diag_inv, b, x);
    }

    std::vector<double> Ax(n);
    std::vector<double> r(n);
    csr_spmv(level.A, x, Ax);
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = b[i] - Ax[i];
    }

    const std::size_t nc = level.R.rows;
    std::vector<double> rc(nc);
    std::vector<double> ec(nc, 0.0);
    csr_spmv(level.R, r, rc);
    vcycle(lvl + 1, rc, ec);

    std::vector<double> e(n);
    csr_spmv(level.P, ec, e);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] += e[i];
    }

    for (int s = 0; s < smooth_sweeps_; ++s) {
        gauss_seidel_backward(level.A, level.diag_inv, b, x);
    }
}

void AmgPreconditioner::apply(std::span<const double> r, std::span<double> z) const {
    if (levels_.empty()) {
        std::copy(r.begin(), r.end(), z.begin());
        return;
    }
    if (r.size() != levels_[0].A.rows || z.size() != levels_[0].A.rows) {
        throw std::invalid_argument("Dimension mismatch in AmgPreconditioner::apply");
    }
    std::fill(z.begin(), z.end(), 0.0);
    vcycle(0, r, z);
}

SolveResult AmgPreconditioner::solve(std::span<const double> b, std::size_t max_iter, double tol) const {
    if (levels_.empty()) {
        return {{}, 0, 0.0, true};
    }
    const CsrMatrix& A = levels_[0].A;
    const std::size_t n = A.rows;
    if (b.size() != n) {
        throw std::invalid_argument("Dimension mismatch in AmgPreconditioner::solve");
    }
    const double b_norm = norm2(b);
    if (b_norm == 0.0) {
        return {std::vector<double>(n, 0.0), 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));
    std::vector<double> x(n, 0.0);
    std::vector<double> tmp(n);
    std::vector<double> r(n);
    double res_norm = b_norm;
    std::size_t iter = 0;
    for (; iter < max_iter; ++iter) {
        vcycle(0, b, x);
        compute_residual(A, x, b, r, tmp);
        res_norm = norm2(r);
        if (res_norm <= target) {
            return {std::move(x), iter + 1, res_norm, true};
        }
    }
    return {std::move(x), iter, res_norm, res_norm <= target};
}

// ============================================================================
// Iterative Solvers (PCG, BiCGSTAB, SOR, RBGS)
// ============================================================================

SolveResult pcg_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter,
    double tol,
    Preconditioner precond) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("pcg_solve requires a square matrix");
    }
    const std::size_t n = A.rows;
    if (b.size() != n) {
        throw std::invalid_argument("pcg_solve RHS size mismatch");
    }
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }

    const double b_norm = norm2(b);
    if (b_norm == 0.0) {
        return {std::vector<double>(n, 0.0), 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));

    std::vector<double> diag_inv;
    Ic0Factor ic0;
    AmgPreconditioner amg;
    if (precond == Preconditioner::jacobi) {
        diag_inv = extract_diag_inv(A);
    } else if (precond == Preconditioner::ic0) {
        ic0.build(A);
    } else if (precond == Preconditioner::amg) {
        amg.setup(A);
    }

    auto apply_M = [&](std::span<const double> r_in, std::span<double> z_out) {
        switch (precond) {
            case Preconditioner::none:
                std::copy(r_in.begin(), r_in.end(), z_out.begin());
                break;
            case Preconditioner::jacobi:
                for (std::size_t i = 0; i < n; ++i) {
                    z_out[i] = r_in[i] * diag_inv[i];
                }
                break;
            case Preconditioner::ic0:
                ic0.apply(r_in, z_out);
                break;
            case Preconditioner::amg:
                amg.apply(r_in, z_out);
                break;
        }
    };

    std::vector<double> x(n, 0.0);
    std::vector<double> r(b.begin(), b.end());
    std::vector<double> z(n, 0.0);
    apply_M(r, z);
    std::vector<double> p = z;
    std::vector<double> Ap(n, 0.0);
    double rz_old = dot_product(r, z);

    std::size_t iter = 0;
    for (; iter < max_iter; ++iter) {
        csr_spmv(A, p, Ap);
        const double pAp = dot_product(p, Ap);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            break;
        }
        const double alpha = rz_old / pAp;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        const double r_norm = norm2(r);
        if (r_norm <= target) {
            std::vector<double> tmp;
            compute_residual(A, x, b, r, tmp);
            const double true_norm = norm2(r);
            if (true_norm <= target) {
                return {std::move(x), iter + 1, true_norm, true};
            }
            apply_M(r, z);
            p = z;
            rz_old = dot_product(r, z);
            continue;
        }
        apply_M(r, z);
        const double rz_new = dot_product(r, z);
        if (std::abs(rz_old) < 1e-300 || !std::isfinite(rz_new)) {
            break;
        }
        const double beta = rz_new / rz_old;
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    std::vector<double> tmp;
    compute_residual(A, x, b, r, tmp);
    const double true_norm = norm2(r);
    return {std::move(x), iter, true_norm, true_norm <= target};
}

SolveResult bicgstab_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter,
    double tol,
    Preconditioner precond) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("bicgstab_solve requires a square matrix");
    }
    const std::size_t n = A.rows;
    if (b.size() != n) {
        throw std::invalid_argument("bicgstab_solve RHS size mismatch");
    }
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }

    const double b_norm = norm2(b);
    if (b_norm == 0.0) {
        return {std::vector<double>(n, 0.0), 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));

    std::vector<double> diag_inv;
    Ilu0Factor ilu0;
    AmgPreconditioner amg;
    if (precond == Preconditioner::jacobi) {
        diag_inv = extract_diag_inv(A);
    } else if (precond == Preconditioner::ic0) {
        ilu0.build(A);
    } else if (precond == Preconditioner::amg) {
        amg.setup(A);
    }

    auto apply_M = [&](std::span<const double> in, std::span<double> out) {
        switch (precond) {
            case Preconditioner::none:
                std::copy(in.begin(), in.end(), out.begin());
                break;
            case Preconditioner::jacobi:
                for (std::size_t i = 0; i < n; ++i) {
                    out[i] = in[i] * diag_inv[i];
                }
                break;
            case Preconditioner::ic0:
                ilu0.apply(in, out);
                break;
            case Preconditioner::amg:
                amg.apply(in, out);
                break;
        }
    };

    std::vector<double> x(n, 0.0);
    std::vector<double> r(b.begin(), b.end());
    std::vector<double> r0 = r;
    std::vector<double> p(n, 0.0);
    std::vector<double> p_hat(n, 0.0);
    std::vector<double> v(n, 0.0);
    std::vector<double> s(n, 0.0);
    std::vector<double> s_hat(n, 0.0);
    std::vector<double> t(n, 0.0);

    double rho = 1.0;
    double alpha = 1.0;
    double omega = 1.0;

    std::size_t iter = 0;
    for (; iter < max_iter; ++iter) {
        const double rho_new = dot_product(r0, r);
        if (std::abs(rho_new) < 1e-300 || !std::isfinite(rho_new)) {
            break;
        }
        const double beta = (rho_new / rho) * (alpha / omega);
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        apply_M(p, p_hat);
        csr_spmv(A, p_hat, v);
        const double r0v = dot_product(r0, v);
        if (std::abs(r0v) < 1e-300 || !std::isfinite(r0v)) {
            break;
        }
        alpha = rho_new / r0v;
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        if (norm2(s) <= target) {
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += alpha * p_hat[i];
            }
            std::vector<double> tmp;
            compute_residual(A, x, b, r, tmp);
            const double true_norm = norm2(r);
            if (true_norm <= target) {
                return {std::move(x), iter + 1, true_norm, true};
            }
        }
        apply_M(s, s_hat);
        csr_spmv(A, s_hat, t);
        const double tt = dot_product(t, t);
        if (tt < 1e-300 || !std::isfinite(tt)) {
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += alpha * p_hat[i];
            }
            break;
        }
        omega = dot_product(t, s) / tt;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += alpha * p_hat[i] + omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        rho = rho_new;
        if (norm2(r) <= target) {
            std::vector<double> tmp;
            compute_residual(A, x, b, r, tmp);
            const double true_norm = norm2(r);
            if (true_norm <= target) {
                return {std::move(x), iter + 1, true_norm, true};
            }
        }
        if (std::abs(omega) < 1e-300 || !std::isfinite(omega)) {
            break;
        }
    }

    std::vector<double> tmp;
    compute_residual(A, x, b, r, tmp);
    const double true_norm = norm2(r);
    return {std::move(x), iter, true_norm, true_norm <= target};
}

SolveResult sor_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    double omega,
    std::size_t max_iter,
    double tol) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("sor_solve requires a square matrix");
    }
    if (omega <= 0.0 || omega >= 2.0) {
        throw std::invalid_argument("sor_solve requires 0 < omega < 2");
    }
    const std::size_t n = A.rows;
    if (b.size() != n) {
        throw std::invalid_argument("sor_solve RHS size mismatch");
    }
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }
    const double b_norm = norm2(b);
    if (b_norm == 0.0) {
        return {std::vector<double>(n, 0.0), 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));
    const std::vector<double> diag_inv = extract_diag_inv(A);

    std::vector<double> x(n, 0.0);
    std::vector<double> r(n);
    std::vector<double> tmp(n);
    double res_norm = b_norm;

    std::size_t iter = 0;
    for (; iter < max_iter; ++iter) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t ii = static_cast<std::int64_t>(i);
            double s = b[i];
            for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
                const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
                if (j != ii) {
                    s -= A.data[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(j)];
                }
            }
            const double gs = s * diag_inv[i];
            x[i] = (1.0 - omega) * x[i] + omega * gs;
        }
        if ((iter & 7u) == 7u || iter + 1 == max_iter) {
            compute_residual(A, x, b, r, tmp);
            res_norm = norm2(r);
            if (res_norm <= target) {
                return {std::move(x), iter + 1, res_norm, true};
            }
        }
    }
    compute_residual(A, x, b, r, tmp);
    res_norm = norm2(r);
    return {std::move(x), iter, res_norm, res_norm <= target};
}

SolveResult rbgs_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter,
    double tol) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("rbgs_solve requires a square matrix");
    }
    const std::size_t n = A.rows;
    if (b.size() != n) {
        throw std::invalid_argument("rbgs_solve RHS size mismatch");
    }
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }
    const double b_norm = norm2(b);
    if (b_norm == 0.0) {
        return {std::vector<double>(n, 0.0), 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));
    const std::vector<double> diag_inv = extract_diag_inv(A);

    // Build symmetric graph coloring (2-coloring when bipartite, greedy otherwise).
    CsrMatrix AT = csr_transpose(A);
    std::vector<int> color(n, -1);
    std::vector<std::size_t> queue;
    queue.reserve(n);
    bool bipartite = true;
    for (std::size_t start = 0; start < n && bipartite; ++start) {
        if (color[start] != -1) continue;
        color[start] = 0;
        queue.clear();
        queue.push_back(start);
        for (std::size_t qh = 0; qh < queue.size() && bipartite; ++qh) {
            const std::size_t u = queue[qh];
            const int next_c = 1 - color[u];
            auto visit = [&](const CsrMatrix& G) {
                for (std::int64_t p = G.indptr[u]; p < G.indptr[u + 1]; ++p) {
                    const std::size_t v = static_cast<std::size_t>(G.indices[static_cast<std::size_t>(p)]);
                    if (v == u) continue;
                    if (color[v] == -1) {
                        color[v] = next_c;
                        queue.push_back(v);
                    } else if (color[v] == color[u]) {
                        bipartite = false;
                        return;
                    }
                }
            };
            visit(A);
            if (bipartite) visit(AT);
        }
    }

    int num_colors = 2;
    if (!bipartite) {
        std::fill(color.begin(), color.end(), -1);
        std::vector<int> used;
        num_colors = 0;
        for (std::size_t u = 0; u < n; ++u) {
            auto mark_used = [&](const CsrMatrix& G, int stamp) {
                for (std::int64_t p = G.indptr[u]; p < G.indptr[u + 1]; ++p) {
                    const std::size_t v = static_cast<std::size_t>(G.indices[static_cast<std::size_t>(p)]);
                    if (v != u && color[v] >= 0) {
                        if (static_cast<std::size_t>(color[v]) >= used.size()) {
                            used.resize(static_cast<std::size_t>(color[v]) + 1, -1);
                        }
                        used[static_cast<std::size_t>(color[v])] = stamp;
                    }
                }
            };
            const int stamp = static_cast<int>(u) + 1;
            mark_used(A, stamp);
            mark_used(AT, stamp);
            int c = 0;
            while (static_cast<std::size_t>(c) < used.size() && used[static_cast<std::size_t>(c)] == stamp) {
                ++c;
            }
            color[u] = c;
            num_colors = std::max(num_colors, c + 1);
        }
    }

    std::vector<std::vector<std::size_t>> buckets(static_cast<std::size_t>(num_colors));
    for (std::size_t i = 0; i < n; ++i) {
        buckets[static_cast<std::size_t>(color[i])].push_back(i);
    }

    std::vector<double> x(n, 0.0);
    std::vector<double> r(n);
    std::vector<double> tmp(n);
    double res_norm = b_norm;
    std::size_t iter = 0;
    for (; iter < max_iter; ++iter) {
        for (int c = 0; c < num_colors; ++c) {
            const auto& nodes = buckets[static_cast<std::size_t>(c)];
            const int workers = sparse_workers(nodes.size() * 4);
            slimcv::detail::partition(nodes.size(), workers, [&](std::size_t k0, std::size_t k1, std::size_t) {
                for (std::size_t k = k0; k < k1; ++k) {
                    const std::size_t i = nodes[k];
                    const std::int64_t ii = static_cast<std::int64_t>(i);
                    double s = b[i];
                    for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
                        const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
                        if (j != ii) {
                            s -= A.data[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(j)];
                        }
                    }
                    x[i] = s * diag_inv[i];
                }
            });
        }
        if ((iter & 7u) == 7u || iter + 1 == max_iter) {
            compute_residual(A, x, b, r, tmp);
            res_norm = norm2(r);
            if (res_norm <= target) {
                return {std::move(x), iter + 1, res_norm, true};
            }
        }
    }
    compute_residual(A, x, b, r, tmp);
    res_norm = norm2(r);
    return {std::move(x), iter, res_norm, res_norm <= target};
}

// ============================================================================
// Geometric Multigrid Poisson Solvers (2D & 3D)
// ============================================================================

SolveResult gmg_poisson_2d_solve(
    std::span<const double> rhs,
    std::size_t h,
    std::size_t w,
    std::span<double> x_out,
    bool dirichlet_bc,
    double screened_alpha,
    std::size_t max_vcycles,
    double tol) {
    if (rhs.size() != h * w || x_out.size() != h * w) {
        throw std::invalid_argument("gmg_poisson_2d_solve size mismatch");
    }
    if (screened_alpha < 0.0) {
        throw std::invalid_argument("screened_alpha must be non-negative");
    }
    const std::size_t n = h * w;
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }

    std::vector<GmgLevel2D> levels;
    {
        GmgLevel2D fine;
        fine.h = h;
        fine.w = w;
        fine.stride = 1;
        fine.inv_h2 = 1.0;
        fine.inv_h2_end_r = 1.0;
        fine.inv_h2_end_c = 1.0;
        fine.u.assign(n, 0.0);
        fine.rhs.assign(rhs.begin(), rhs.end());
        fine.res.assign(n, 0.0);
        levels.push_back(std::move(fine));
    }

    // For pure Neumann (alpha == 0), project out constant nullspace from RHS.
    if (!dirichlet_bc && screened_alpha == 0.0) {
        double mean = 0.0;
        for (double v : levels[0].rhs) mean += v;
        mean /= static_cast<double>(n);
        for (double& v : levels[0].rhs) v -= mean;
    }

    const double b_norm = norm2(levels[0].rhs);
    if (b_norm == 0.0) {
        std::fill(x_out.begin(), x_out.end(), 0.0);
        return {{}, 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));

    while (true) {
        const auto& prev = levels.back();
        if (prev.h <= 4 && prev.w <= 4) {
            break;
        }
        const std::size_t nh = prev.h > 2 ? (prev.h / 2) : prev.h;
        const std::size_t nw = prev.w > 2 ? (prev.w / 2) : prev.w;
        if (nh == prev.h && nw == prev.w) {
            break;
        }
        GmgLevel2D next;
        next.h = nh;
        next.w = nw;
        next.stride = prev.stride * 2;
        next.inv_h2 = prev.inv_h2 * 0.25;
        const std::size_t d_er = h - (nh * next.stride - 1);
        const std::size_t d_ec = w - (nw * next.stride - 1);
        next.inv_h2_end_r = 1.0 / (static_cast<double>(next.stride) * static_cast<double>(d_er));
        next.inv_h2_end_c = 1.0 / (static_cast<double>(next.stride) * static_cast<double>(d_ec));
        next.u.assign(nh * nw, 0.0);
        next.rhs.assign(nh * nw, 0.0);
        next.res.assign(nh * nw, 0.0);
        levels.push_back(std::move(next));
        if (nh * nw <= 16) {
            break;
        }
    }

    std::vector<double> coarse_L;
    bool have_coarse_L = false;
    double res_norm = b_norm;
    std::size_t cycle = 0;

    for (; cycle < max_vcycles; ++cycle) {
        gmg_2d_vcycle(levels, 0, dirichlet_bc, screened_alpha, coarse_L, have_coarse_L);
        if (!dirichlet_bc && screened_alpha == 0.0) {
            double u_mean = 0.0;
            for (double v : levels[0].u) u_mean += v;
            u_mean /= static_cast<double>(n);
            for (double& v : levels[0].u) v -= u_mean;
        }
        gmg_2d_apply_residual(levels[0], dirichlet_bc, screened_alpha, levels[0].res);
        res_norm = norm2(levels[0].res);
        if (res_norm <= target) {
            ++cycle;
            break;
        }
    }

    std::copy(levels[0].u.begin(), levels[0].u.end(), x_out.begin());
    return {{}, cycle, res_norm, res_norm <= target};
}

SolveResult gmg_poisson_3d_solve(
    std::span<const double> rhs,
    std::size_t d,
    std::size_t h,
    std::size_t w,
    std::span<double> x_out,
    bool dirichlet_bc,
    double screened_alpha,
    std::size_t max_vcycles,
    double tol) {
    const std::size_t n = d * h * w;
    if (rhs.size() != n || x_out.size() != n) {
        throw std::invalid_argument("gmg_poisson_3d_solve size mismatch");
    }
    if (screened_alpha < 0.0) {
        throw std::invalid_argument("screened_alpha must be non-negative");
    }
    if (n == 0) {
        return {{}, 0, 0.0, true};
    }

    std::vector<GmgLevel3D> levels;
    {
        GmgLevel3D fine;
        fine.d = d;
        fine.h = h;
        fine.w = w;
        fine.stride = 1;
        fine.inv_h2 = 1.0;
        fine.inv_h2_end_d = 1.0;
        fine.inv_h2_end_r = 1.0;
        fine.inv_h2_end_c = 1.0;
        fine.u.assign(n, 0.0);
        fine.rhs.assign(rhs.begin(), rhs.end());
        fine.res.assign(n, 0.0);
        levels.push_back(std::move(fine));
    }

    if (!dirichlet_bc && screened_alpha == 0.0) {
        double mean = 0.0;
        for (double v : levels[0].rhs) mean += v;
        mean /= static_cast<double>(n);
        for (double& v : levels[0].rhs) v -= mean;
    }

    const double b_norm = norm2(levels[0].rhs);
    if (b_norm == 0.0) {
        std::fill(x_out.begin(), x_out.end(), 0.0);
        return {{}, 0, 0.0, true};
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));

    while (true) {
        const auto& prev = levels.back();
        if (prev.d <= 4 && prev.h <= 4 && prev.w <= 4) {
            break;
        }
        const std::size_t nd = prev.d > 2 ? (prev.d / 2) : prev.d;
        const std::size_t nh = prev.h > 2 ? (prev.h / 2) : prev.h;
        const std::size_t nw = prev.w > 2 ? (prev.w / 2) : prev.w;
        if (nd == prev.d && nh == prev.h && nw == prev.w) {
            break;
        }
        GmgLevel3D next;
        next.d = nd;
        next.h = nh;
        next.w = nw;
        next.stride = prev.stride * 2;
        next.inv_h2 = prev.inv_h2 * 0.25;
        const std::size_t d_ed = d - (nd * next.stride - 1);
        const std::size_t d_er = h - (nh * next.stride - 1);
        const std::size_t d_ec = w - (nw * next.stride - 1);
        next.inv_h2_end_d = 1.0 / (static_cast<double>(next.stride) * static_cast<double>(d_ed));
        next.inv_h2_end_r = 1.0 / (static_cast<double>(next.stride) * static_cast<double>(d_er));
        next.inv_h2_end_c = 1.0 / (static_cast<double>(next.stride) * static_cast<double>(d_ec));
        const std::size_t nn = nd * nh * nw;
        next.u.assign(nn, 0.0);
        next.rhs.assign(nn, 0.0);
        next.res.assign(nn, 0.0);
        levels.push_back(std::move(next));
        if (nn <= 64) {
            break;
        }
    }

    std::vector<double> coarse_L;
    bool have_coarse_L = false;
    double res_norm = b_norm;
    std::size_t cycle = 0;

    for (; cycle < max_vcycles; ++cycle) {
        gmg_3d_vcycle(levels, 0, dirichlet_bc, screened_alpha, coarse_L, have_coarse_L);
        if (!dirichlet_bc && screened_alpha == 0.0) {
            double u_mean = 0.0;
            for (double v : levels[0].u) u_mean += v;
            u_mean /= static_cast<double>(n);
            for (double& v : levels[0].u) v -= u_mean;
        }
        gmg_3d_apply_residual(levels[0], dirichlet_bc, screened_alpha, levels[0].res);
        res_norm = norm2(levels[0].res);
        if (res_norm <= target) {
            ++cycle;
            break;
        }
    }

    std::copy(levels[0].u.begin(), levels[0].u.end(), x_out.begin());
    return {{}, cycle, res_norm, res_norm <= target};
}

} // namespace slimcv::sparse
