#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::sparse {

std::vector<std::int64_t> amd_ordering(const CsrMatrix& A) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("amd_ordering requires a square matrix");
    }
    if (A.indptr.size() != A.rows + 1) {
        throw std::invalid_argument("Invalid CSR indptr in amd_ordering");
    }
    const std::size_t n = A.rows;
    if (n == 0) {
        return {};
    }
    if (n == 1) {
        return {0};
    }

    // Build symmetric adjacency pattern of A + A^T without diagonal or duplicates.
    std::vector<std::vector<std::int64_t>> vars(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        for (std::int64_t p = A.indptr[i]; p < A.indptr[i + 1]; ++p) {
            const std::int64_t j = A.indices[static_cast<std::size_t>(p)];
            if (j < 0 || static_cast<std::size_t>(j) >= n) {
                throw std::invalid_argument("Column index out of bounds in amd_ordering");
            }
            if (j != ii) {
                vars[i].push_back(j);
                vars[static_cast<std::size_t>(j)].push_back(ii);
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        auto& row = vars[i];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    std::vector<std::vector<std::int64_t>> elems(n);
    std::vector<std::int64_t> nv(n, 1);
    std::vector<int> state(n, 0); // 0 = alive variable, 1 = element, 2 = dead/absorbed
    std::vector<std::int64_t> deg(n, 0);
    std::vector<std::int64_t> member_head(n);
    std::vector<std::int64_t> member_tail(n);
    std::vector<std::int64_t> member_next(n, -1);

    // Degree buckets (doubly linked lists per degree 0..n-1).
    std::vector<std::int64_t> head(n, -1);
    std::vector<std::int64_t> next(n, -1);
    std::vector<std::int64_t> prev(n, -1);
    std::size_t min_deg = n;

    auto bucket_insert = [&](std::int64_t v, std::int64_t d) {
        const std::size_t du = static_cast<std::size_t>(std::clamp<std::int64_t>(d, 0, static_cast<std::int64_t>(n - 1)));
        deg[v] = static_cast<std::int64_t>(du);
        const std::int64_t old_head = head[du];
        next[v] = old_head;
        prev[v] = -1;
        if (old_head != -1) {
            prev[old_head] = v;
        }
        head[du] = v;
        if (du < min_deg) {
            min_deg = du;
        }
    };

    auto bucket_remove = [&](std::int64_t v) {
        const std::size_t du = static_cast<std::size_t>(deg[v]);
        const std::int64_t pv = prev[v];
        const std::int64_t nv_node = next[v];
        if (pv != -1) {
            next[pv] = nv_node;
        } else {
            head[du] = nv_node;
        }
        if (nv_node != -1) {
            prev[nv_node] = pv;
        }
        prev[v] = -1;
        next[v] = -1;
    };

    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        member_head[i] = ii;
        member_tail[i] = ii;
        bucket_insert(ii, static_cast<std::int64_t>(vars[i].size()));
    }

    std::vector<std::int64_t> perm;
    perm.reserve(n);

    std::vector<std::int64_t> mark(n, 0);
    std::vector<std::int64_t> w_flag(n, 0);
    std::vector<std::int64_t> w_ext(n, 0);
    std::vector<std::int64_t> hash_head(n, -1);
    std::vector<std::int64_t> hash_next(n, -1);
    std::vector<std::int64_t> twin_mark(n, 0);
    std::int64_t tag = 0;
    std::int64_t twin_tag = 0;
    std::size_t nel = 0;
    std::vector<std::int64_t> L_p;
    std::vector<std::size_t> used_hashes;

    while (nel < n) {
        while (min_deg < n && head[min_deg] == -1) {
            ++min_deg;
        }
        if (min_deg >= n) {
            break;
        }
        const std::int64_t p = head[min_deg];
        bucket_remove(p);

        const std::int64_t nv_p = nv[static_cast<std::size_t>(p)];
        ++tag;
        mark[static_cast<std::size_t>(p)] = tag;
        L_p.clear();

        // Gather reach of p into clique L_p and absorb elements in elems[p].
        for (std::int64_t v : vars[static_cast<std::size_t>(p)]) {
            const std::size_t vu = static_cast<std::size_t>(v);
            if (state[vu] == 0 && mark[vu] != tag) {
                mark[vu] = tag;
                L_p.push_back(v);
            }
        }
        for (std::int64_t e : elems[static_cast<std::size_t>(p)]) {
            const std::size_t eu = static_cast<std::size_t>(e);
            if (state[eu] != 1) {
                continue;
            }
            for (std::int64_t v : vars[eu]) {
                const std::size_t vu = static_cast<std::size_t>(v);
                if (state[vu] == 0 && mark[vu] != tag) {
                    mark[vu] = tag;
                    L_p.push_back(v);
                }
            }
            state[eu] = 2; // Element absorbed into p
            std::vector<std::int64_t>().swap(vars[eu]);
        }

        // Convert p to an element and emit all original variables in supervariable p.
        state[static_cast<std::size_t>(p)] = 1;
        std::vector<std::int64_t>().swap(elems[static_cast<std::size_t>(p)]);
        vars[static_cast<std::size_t>(p)] = L_p;

        for (std::int64_t m = member_head[static_cast<std::size_t>(p)]; m != -1;
             m = member_next[static_cast<std::size_t>(m)]) {
            perm.push_back(m);
        }
        nel += static_cast<std::size_t>(nv_p);
        if (nel >= n) {
            break;
        }

        if (L_p.empty()) {
            continue;
        }

        std::int64_t l_p_size = 0;
        for (std::int64_t i : L_p) {
            const std::size_t iu = static_cast<std::size_t>(i);
            bucket_remove(i);
            l_p_size += nv[iu];
        }

        // Compute external element sizes w_ext[e] = |e \ L_p| for live elements adjacent to L_p.
        for (std::int64_t i : L_p) {
            auto& ei = elems[static_cast<std::size_t>(i)];
            std::size_t write = 0;
            for (std::size_t k = 0; k < ei.size(); ++k) {
                const std::int64_t e = ei[k];
                const std::size_t eu = static_cast<std::size_t>(e);
                if (state[eu] != 1) {
                    continue;
                }
                ei[write++] = e;
                if (w_flag[eu] != tag) {
                    w_flag[eu] = tag;
                    std::int64_t ext = 0;
                    for (std::int64_t v : vars[eu]) {
                        const std::size_t vu = static_cast<std::size_t>(v);
                        if (state[vu] == 0 && mark[vu] != tag) {
                            ext += nv[vu];
                        }
                    }
                    w_ext[eu] = ext;
                }
            }
            ei.resize(write);
        }

        // Update approximate external degrees and prune absorbed/L_p neighbors.
        used_hashes.clear();
        for (std::int64_t i : L_p) {
            const std::size_t iu = static_cast<std::size_t>(i);
            auto& vi = vars[iu];
            std::size_t write = 0;
            std::int64_t ext_vars = 0;
            std::size_t h = 0;
            for (std::size_t k = 0; k < vi.size(); ++k) {
                const std::int64_t v = vi[k];
                const std::size_t vu = static_cast<std::size_t>(v);
                if (state[vu] == 0 && mark[vu] != tag) {
                    vi[write++] = v;
                    ext_vars += nv[vu];
                    h += static_cast<std::size_t>(v) + 1;
                }
            }
            vi.resize(write);

            std::int64_t ext_elems = 0;
            for (std::int64_t e : elems[iu]) {
                ext_elems += w_ext[static_cast<std::size_t>(e)];
                h += static_cast<std::size_t>(e) + 1;
            }
            elems[iu].push_back(p);
            h += static_cast<std::size_t>(p) + 1;

            const std::int64_t rem = static_cast<std::int64_t>(n - nel) - nv[iu];
            const std::int64_t d1 = deg[iu] + l_p_size - nv[iu];
            const std::int64_t d2 = ext_vars + ext_elems + (l_p_size - nv[iu]);
            deg[iu] = std::max<std::int64_t>(0, std::min(rem, std::min(d1, d2)));

            const std::size_t hb = h % n;
            if (hash_head[hb] == -1) {
                used_hashes.push_back(hb);
            }
            hash_next[iu] = hash_head[hb];
            hash_head[hb] = i;
        }

        // Twin supervariable detection within each hash bucket.
        for (std::size_t hb : used_hashes) {
            for (std::int64_t i = hash_head[hb]; i != -1; i = hash_next[static_cast<std::size_t>(i)]) {
                const std::size_t iu = static_cast<std::size_t>(i);
                if (state[iu] != 0) {
                    continue;
                }
                std::int64_t prev_j = i;
                for (std::int64_t j = hash_next[iu]; j != -1;) {
                    const std::size_t ju = static_cast<std::size_t>(j);
                    const std::int64_t next_j = hash_next[ju];
                    if (state[ju] != 0 ||
                        vars[iu].size() != vars[ju].size() ||
                        elems[iu].size() != elems[ju].size()) {
                        prev_j = j;
                        j = next_j;
                        continue;
                    }
                    ++twin_tag;
                    for (std::int64_t v : vars[iu]) twin_mark[static_cast<std::size_t>(v)] = twin_tag;
                    for (std::int64_t e : elems[iu]) twin_mark[static_cast<std::size_t>(e)] = twin_tag;
                    bool same = true;
                    for (std::int64_t v : vars[ju]) {
                        if (twin_mark[static_cast<std::size_t>(v)] != twin_tag) {
                            same = false;
                            break;
                        }
                    }
                    if (same) {
                        for (std::int64_t e : elems[ju]) {
                            if (twin_mark[static_cast<std::size_t>(e)] != twin_tag) {
                                same = false;
                                break;
                            }
                        }
                    }
                    if (same) {
                        // Absorb j into supervariable i.
                        nv[iu] += nv[ju];
                        deg[iu] = std::max<std::int64_t>(0, deg[iu] - nv[ju]);
                        nv[ju] = 0;
                        state[ju] = 2;
                        member_next[static_cast<std::size_t>(member_tail[iu])] = member_head[ju];
                        member_tail[iu] = member_tail[ju];
                        std::vector<std::int64_t>().swap(vars[ju]);
                        std::vector<std::int64_t>().swap(elems[ju]);
                        hash_next[static_cast<std::size_t>(prev_j)] = next_j;
                    } else {
                        prev_j = j;
                    }
                    j = next_j;
                }
            }
            hash_head[hb] = -1;
        }

        // Reinsert surviving supervariables in L_p into degree buckets.
        for (std::int64_t i : L_p) {
            if (state[static_cast<std::size_t>(i)] == 0) {
                bucket_insert(i, deg[i]);
            }
        }
    }

    return perm;
}

// ============================================================================
// Direct Sparse Cholesky (LL^T)
// ============================================================================

SparseCholesky::SparseCholesky(const CsrMatrix& A, bool use_amd) {
    compute(A, use_amd);
}

void SparseCholesky::analyze(const CsrMatrix& A, bool use_amd) {
    if (A.rows != A.cols) {
        throw std::invalid_argument("SparseCholesky requires a square matrix");
    }
    if (A.indptr.size() != A.rows + 1) {
        throw std::invalid_argument("Invalid CSR indptr in SparseCholesky::analyze");
    }
    n_ = A.rows;
    analyzed_ = false;
    factorized_ = false;

    if (n_ == 0) {
        perm_.clear();
        inv_perm_.clear();
        etree_.clear();
        L_ = CsrMatrix{};
        L_.indptr.assign(1, 0);
        diag_.clear();
        analyzed_ = true;
        return;
    }

    if (use_amd) {
        perm_ = amd_ordering(A);
    } else {
        perm_.resize(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            perm_[i] = static_cast<std::int64_t>(i);
        }
    }

    inv_perm_.resize(n_);
    for (std::size_t i = 0; i < n_; ++i) {
        inv_perm_[static_cast<std::size_t>(perm_[i])] = static_cast<std::int64_t>(i);
    }

    // Build strictly lower-triangular pattern of C = P A P^T.
    std::vector<std::vector<std::int64_t>> c_pat(n_);
    for (std::size_t r = 0; r < n_; ++r) {
        const std::int64_t rp = inv_perm_[r];
        for (std::int64_t p = A.indptr[r]; p < A.indptr[r + 1]; ++p) {
            const std::int64_t c = A.indices[static_cast<std::size_t>(p)];
            if (c < 0 || static_cast<std::size_t>(c) >= n_) {
                throw std::invalid_argument("Column index out of bounds in SparseCholesky::analyze");
            }
            const std::int64_t cp = inv_perm_[static_cast<std::size_t>(c)];
            if (rp != cp) {
                const std::int64_t hi = std::max(rp, cp);
                const std::int64_t lo = std::min(rp, cp);
                c_pat[static_cast<std::size_t>(hi)].push_back(lo);
            }
        }
    }
    for (std::size_t i = 0; i < n_; ++i) {
        auto& row = c_pat[i];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    // Liu's elimination tree with path compression.
    etree_.assign(n_, -1);
    std::vector<std::int64_t> ancestor(n_, -1);
    for (std::size_t i = 0; i < n_; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        for (std::int64_t k : c_pat[i]) {
            std::int64_t r = k;
            std::int64_t next_anc = -1;
            while (r != -1 && r != ii) {
                next_anc = ancestor[static_cast<std::size_t>(r)];
                ancestor[static_cast<std::size_t>(r)] = ii;
                if (next_anc == -1) {
                    etree_[static_cast<std::size_t>(r)] = ii;
                    break;
                }
                r = next_anc;
            }
        }
    }

    // Symbolic factorization: compute exact sorted nonzero pattern of strictly lower L.
    L_.rows = n_;
    L_.cols = n_;
    L_.indptr.assign(n_ + 1, 0);
    L_.indices.clear();

    std::vector<std::int64_t> mark(n_, -1);
    std::vector<std::int64_t> row_cols;
    for (std::size_t i = 0; i < n_; ++i) {
        const std::int64_t ii = static_cast<std::int64_t>(i);
        row_cols.clear();
        for (std::int64_t k : c_pat[i]) {
            std::int64_t p = k;
            while (p != -1 && p < ii && mark[static_cast<std::size_t>(p)] != ii) {
                mark[static_cast<std::size_t>(p)] = ii;
                row_cols.push_back(p);
                p = etree_[static_cast<std::size_t>(p)];
            }
        }
        std::sort(row_cols.begin(), row_cols.end());
        L_.indices.insert(L_.indices.end(), row_cols.begin(), row_cols.end());
        L_.indptr[i + 1] = static_cast<std::int64_t>(L_.indices.size());
    }
    L_.data.assign(L_.indices.size(), 0.0);
    diag_.assign(n_, 0.0);
    analyzed_ = true;
}

void SparseCholesky::factorize(const CsrMatrix& A) {
    if (!analyzed_) {
        analyze(A, true);
    }
    if (A.rows != n_ || A.cols != n_) {
        throw std::invalid_argument("SparseCholesky::factorize matrix dimension mismatch");
    }
    if (n_ == 0) {
        factorized_ = true;
        return;
    }

    // Detect whether A stores both triangles or only one triangle.
    bool has_lower = false;
    bool has_upper = false;
    for (std::size_t r = 0; r < n_; ++r) {
        const std::int64_t rr = static_cast<std::int64_t>(r);
        for (std::int64_t p = A.indptr[r]; p < A.indptr[r + 1]; ++p) {
            const std::int64_t c = A.indices[static_cast<std::size_t>(p)];
            if (c < rr) has_lower = true;
            else if (c > rr) has_upper = true;
        }
        if (has_lower && has_upper) break;
    }
    const double offdiag_scale = (has_lower && has_upper) ? 0.5 : 1.0;

    // Permute values into strictly lower-triangular C_lower = lower(P A P^T) and diagonal diag_c.
    std::vector<double> diag_c(n_, 0.0);
    std::vector<std::vector<std::pair<std::int64_t, double>>> c_lower(n_);
    for (std::size_t r = 0; r < n_; ++r) {
        const std::int64_t rp = inv_perm_[r];
        for (std::int64_t p = A.indptr[r]; p < A.indptr[r + 1]; ++p) {
            const std::int64_t c = A.indices[static_cast<std::size_t>(p)];
            const double val = A.data[static_cast<std::size_t>(p)];
            const std::int64_t cp = inv_perm_[static_cast<std::size_t>(c)];
            if (rp == cp) {
                diag_c[static_cast<std::size_t>(rp)] += val;
            } else {
                const std::int64_t hi = std::max(rp, cp);
                const std::int64_t lo = std::min(rp, cp);
                c_lower[static_cast<std::size_t>(hi)].emplace_back(lo, val * offdiag_scale);
            }
        }
    }

    // Up-looking sparse Cholesky LL^T using row-wise CSR L.
    std::vector<double> x(n_, 0.0);
    for (std::size_t i = 0; i < n_; ++i) {
        for (const auto& kv : c_lower[i]) {
            x[static_cast<std::size_t>(kv.first)] += kv.second;
        }

        double sum_sq = 0.0;
        const std::int64_t row_start = L_.indptr[i];
        const std::int64_t row_end = L_.indptr[i + 1];
        for (std::int64_t p = row_start; p < row_end; ++p) {
            const std::size_t j = static_cast<std::size_t>(L_.indices[static_cast<std::size_t>(p)]);
            double rhs = x[j];
            for (std::int64_t q = L_.indptr[j]; q < L_.indptr[j + 1]; ++q) {
                const std::size_t k = static_cast<std::size_t>(L_.indices[static_cast<std::size_t>(q)]);
                rhs -= L_.data[static_cast<std::size_t>(q)] * x[k];
            }
            const double l_ij = rhs / diag_[j];
            x[j] = l_ij;
            L_.data[static_cast<std::size_t>(p)] = l_ij;
            sum_sq += l_ij * l_ij;
        }
        for (std::int64_t p = row_start; p < row_end; ++p) {
            x[static_cast<std::size_t>(L_.indices[static_cast<std::size_t>(p)])] = 0.0;
        }

        const double d = diag_c[i] - sum_sq;
        if (!(d > 0.0) || !std::isfinite(d)) {
            factorized_ = false;
            throw std::runtime_error("SparseCholesky: matrix is not positive definite");
        }
        diag_[i] = std::sqrt(d);
    }

    factorized_ = true;
}

void SparseCholesky::compute(const CsrMatrix& A, bool use_amd) {
    analyze(A, use_amd);
    factorize(A);
}

void SparseCholesky::solve(std::span<const double> b, std::span<double> x) const {
    if (!factorized_) {
        throw std::runtime_error("SparseCholesky::solve called before factorize");
    }
    if (b.size() != n_ || x.size() != n_) {
        throw std::invalid_argument("SparseCholesky::solve vector size mismatch");
    }
    if (n_ == 0) {
        return;
    }

    std::vector<double> y(n_);
    for (std::size_t i = 0; i < n_; ++i) {
        y[i] = b[static_cast<std::size_t>(perm_[i])];
    }

    // Forward substitution: L y = P b.
    for (std::size_t i = 0; i < n_; ++i) {
        double s = y[i];
        for (std::int64_t p = L_.indptr[i]; p < L_.indptr[i + 1]; ++p) {
            s -= L_.data[static_cast<std::size_t>(p)] *
                 y[static_cast<std::size_t>(L_.indices[static_cast<std::size_t>(p)])];
        }
        y[i] = s / diag_[i];
    }

    // Backward substitution: L^T z = y.
    for (std::size_t i = n_; i-- > 0;) {
        const double zi = y[i] / diag_[i];
        y[i] = zi;
        for (std::int64_t p = L_.indptr[i]; p < L_.indptr[i + 1]; ++p) {
            y[static_cast<std::size_t>(L_.indices[static_cast<std::size_t>(p)])] -=
                L_.data[static_cast<std::size_t>(p)] * zi;
        }
    }

    // Unpermute: x = P^T z.
    for (std::size_t i = 0; i < n_; ++i) {
        x[static_cast<std::size_t>(perm_[i])] = y[i];
    }
}

std::vector<double> SparseCholesky::solve(std::span<const double> b) const {
    std::vector<double> x(n_);
    solve(b, x);
    return x;
}

} // namespace slimcv::sparse
