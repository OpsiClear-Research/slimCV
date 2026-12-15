#include "wasm_ndarray.hpp"
#include "slimcv/sparse_linalg.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::sparse_ext {

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::size_t checked_size_arg(double val, const char* name) {
    if (val < 0.0 || !std::isfinite(val)) {
        throw std::invalid_argument(std::string(name) + " must be a non-negative finite integer");
    }
    return static_cast<std::size_t>(val);
}

slimcv::sparse::Preconditioner parse_precond(const std::string& precond_in) {
    const std::string p = to_lower_ascii(precond_in);
    if (p == "none") return slimcv::sparse::Preconditioner::none;
    if (p == "jacobi") return slimcv::sparse::Preconditioner::jacobi;
    if (p == "ic0" || p == "ilu0") return slimcv::sparse::Preconditioner::ic0;
    if (p == "amg") return slimcv::sparse::Preconditioner::amg;
    throw std::invalid_argument("precond must be 'none', 'jacobi', 'ic0', or 'amg'");
}

slimcv::sparse::CsrMatrix build_sparse_matrix_wasm(
    std::size_t rows,
    std::size_t cols,
    const WasmInputView& first_v,
    const WasmInputView& col_v,
    const WasmInputView& data_v) {
    if (first_v.shape.size() != 1 || col_v.shape.size() != 1 || data_v.shape.size() != 1) {
        throw std::invalid_argument("Sparse matrix index and data arrays must be 1D");
    }
    if (col_v.n != data_v.n) {
        throw std::invalid_argument("col_idx and data must have equal length");
    }

    const auto first_c = view_as_const<std::int64_t>(first_v);
    const auto col_c = view_as_const<std::int64_t>(col_v);
    const auto val_c = view_as_const<double>(data_v);

    const std::size_t first_len = first_v.n;
    const std::size_t nnz = data_v.n;
    const std::span<const std::int64_t> first_span(first_c.data(), first_len);
    const std::span<const std::int64_t> col_span(col_c.data(), nnz);
    const std::span<const double> val_span(val_c.data(), nnz);

    const bool looks_like_csr =
        (first_len == rows + 1) &&
        (first_len != nnz || (first_span[0] == 0 && first_span[rows] == static_cast<std::int64_t>(nnz)));

    if (looks_like_csr) {
        return slimcv::sparse::normalize_csr(rows, cols, first_span, col_span, val_span);
    }
    return slimcv::sparse::build_csr_from_coo(rows, cols, first_span, col_span, val_span);
}

} // namespace

WasmArray linalg_sparse_solve(
    double rows_d,
    double cols_d,
    std::uintptr_t first_ptr,
    int first_dt,
    const std::vector<double>& first_shape_js,
    std::uintptr_t col_ptr,
    int col_dt,
    const std::vector<double>& col_shape_js,
    std::uintptr_t data_ptr,
    int data_dt,
    const std::vector<double>& data_shape_js,
    std::uintptr_t b_ptr,
    int b_dt,
    const std::vector<double>& b_shape_js,
    const std::string& solver,
    const std::string& precond,
    double tol,
    double max_iter_d) {
    const std::size_t rows = checked_size_arg(rows_d, "rows");
    const std::size_t cols = checked_size_arg(cols_d, "cols");
    const std::size_t max_iter = checked_size_arg(max_iter_d, "max_iter");
    if (rows != cols) {
        throw std::invalid_argument("linalg_sparse_solve requires rows == cols");
    }

    const auto first_v = WasmInputView::from_wasm_heap(first_ptr, first_dt, first_shape_js);
    const auto col_v = WasmInputView::from_wasm_heap(col_ptr, col_dt, col_shape_js);
    const auto data_v = WasmInputView::from_wasm_heap(data_ptr, data_dt, data_shape_js);
    const auto b_v = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_shape_js);

    if (b_v.shape.size() != 1 || b_v.n != rows) {
        throw std::invalid_argument("b must be a 1D array of length rows");
    }

    const auto A = build_sparse_matrix_wasm(rows, cols, first_v, col_v, data_v);
    const auto b_c = view_as_const<double>(b_v);
    const std::span<const double> b_span(b_c.data(), b_v.n);

    const std::string solver_l = to_lower_ascii(solver);
    const auto precond_enum = parse_precond(precond);
    slimcv::sparse::SolveResult res;
    if (solver_l == "pcg" || solver_l == "cg") {
        res = slimcv::sparse::pcg_solve(A, b_span, max_iter, tol, precond_enum);
    } else if (solver_l == "bicgstab") {
        res = slimcv::sparse::bicgstab_solve(A, b_span, max_iter, tol, precond_enum);
    } else if (solver_l == "sor") {
        res = slimcv::sparse::sor_solve(A, b_span, 1.0, max_iter, tol);
    } else if (solver_l == "rbgs") {
        res = slimcv::sparse::rbgs_solve(A, b_span, max_iter, tol);
    } else if (solver_l == "amg") {
        slimcv::sparse::AmgPreconditioner amg(A);
        res = amg.solve(b_span, max_iter, tol);
    } else {
        throw std::invalid_argument("solver must be 'pcg', 'bicgstab', 'sor', 'rbgs', or 'amg'");
    }

    return WasmArray::from_vector(res.x, {rows});
}

WasmArray linalg_sparse_cholesky_solve(
    double n_d,
    std::uintptr_t indptr_ptr,
    int indptr_dt,
    const std::vector<double>& indptr_shape_js,
    std::uintptr_t indices_ptr,
    int indices_dt,
    const std::vector<double>& indices_shape_js,
    std::uintptr_t data_ptr,
    int data_dt,
    const std::vector<double>& data_shape_js,
    std::uintptr_t b_ptr,
    int b_dt,
    const std::vector<double>& b_shape_js,
    bool use_amd) {
    const std::size_t n = checked_size_arg(n_d, "n");
    const auto indptr_v = WasmInputView::from_wasm_heap(indptr_ptr, indptr_dt, indptr_shape_js);
    const auto indices_v = WasmInputView::from_wasm_heap(indices_ptr, indices_dt, indices_shape_js);
    const auto data_v = WasmInputView::from_wasm_heap(data_ptr, data_dt, data_shape_js);
    const auto b_v = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_shape_js);

    if (indptr_v.shape.size() != 1 || indices_v.shape.size() != 1 || data_v.shape.size() != 1) {
        throw std::invalid_argument("CSR indptr, indices, and data must be 1D arrays");
    }
    if (b_v.shape.size() != 1 || b_v.n != n) {
        throw std::invalid_argument("b must be a 1D array of length n");
    }

    const auto indptr_c = view_as_const<std::int64_t>(indptr_v);
    const auto indices_c = view_as_const<std::int64_t>(indices_v);
    const auto data_c = view_as_const<double>(data_v);
    const auto b_c = view_as_const<double>(b_v);

    const auto A = slimcv::sparse::normalize_csr(
        n, n,
        std::span<const std::int64_t>(indptr_c.data(), indptr_v.n),
        std::span<const std::int64_t>(indices_c.data(), indices_v.n),
        std::span<const double>(data_c.data(), data_v.n));

    WasmArray out = WasmArray::create<double>({n});
    slimcv::sparse::SparseCholesky chol(A, use_amd);
    chol.solve(std::span<const double>(b_c.data(), b_v.n), std::span<double>(out.mut_ptr<double>(), n));
    return out;
}

WasmArray linalg_poisson_solve_2d(
    std::uintptr_t rhs_ptr,
    int rhs_dt,
    const std::vector<double>& rhs_shape_js,
    double screened_alpha,
    const std::string& boundary) {
    const auto v = WasmInputView::from_wasm_heap(rhs_ptr, rhs_dt, rhs_shape_js);
    if (v.shape.size() != 2) {
        throw std::invalid_argument("linalg_poisson_solve_2d requires a 2D rhs array");
    }
    const std::string bc_l = to_lower_ascii(boundary);
    bool dirichlet = true;
    if (bc_l == "dirichlet") {
        dirichlet = true;
    } else if (bc_l == "neumann") {
        dirichlet = false;
    } else {
        throw std::invalid_argument("boundary must be 'dirichlet' or 'neumann'");
    }

    const auto rhs_c = view_as_const<double>(v);
    WasmArray out = WasmArray::create<double>(v.shape);
    slimcv::sparse::gmg_poisson_2d_solve(
        std::span<const double>(rhs_c.data(), v.n),
        v.shape[0], v.shape[1],
        std::span<double>(out.mut_ptr<double>(), v.n),
        dirichlet,
        screened_alpha);
    return out;
}

WasmArray linalg_poisson_solve_3d(
    std::uintptr_t rhs_ptr,
    int rhs_dt,
    const std::vector<double>& rhs_shape_js,
    double screened_alpha) {
    const auto v = WasmInputView::from_wasm_heap(rhs_ptr, rhs_dt, rhs_shape_js);
    if (v.shape.size() != 3) {
        throw std::invalid_argument("linalg_poisson_solve_3d requires a 3D rhs array");
    }

    const auto rhs_c = view_as_const<double>(v);
    WasmArray out = WasmArray::create<double>(v.shape);
    slimcv::sparse::gmg_poisson_3d_solve(
        std::span<const double>(rhs_c.data(), v.n),
        v.shape[0], v.shape[1], v.shape[2],
        std::span<double>(out.mut_ptr<double>(), v.n),
        true,
        screened_alpha);
    return out;
}

WasmArray linalg_amd_order(
    double n_d,
    std::uintptr_t indptr_ptr,
    int indptr_dt,
    const std::vector<double>& indptr_shape_js,
    std::uintptr_t indices_ptr,
    int indices_dt,
    const std::vector<double>& indices_shape_js) {
    const std::size_t n = checked_size_arg(n_d, "n");
    const auto indptr_v = WasmInputView::from_wasm_heap(indptr_ptr, indptr_dt, indptr_shape_js);
    const auto indices_v = WasmInputView::from_wasm_heap(indices_ptr, indices_dt, indices_shape_js);
    if (indptr_v.shape.size() != 1 || indices_v.shape.size() != 1) {
        throw std::invalid_argument("indptr and indices must be 1D arrays");
    }
    if (indptr_v.n != n + 1) {
        throw std::invalid_argument("indptr length must equal n + 1");
    }

    const auto indptr_c = view_as_const<std::int64_t>(indptr_v);
    const auto indices_c = view_as_const<std::int64_t>(indices_v);

    slimcv::sparse::CsrMatrix A;
    A.rows = n;
    A.cols = n;
    A.indptr.assign(indptr_c.data(), indptr_c.data() + indptr_v.n);
    A.indices.assign(indices_c.data(), indices_c.data() + indices_v.n);
    A.data.assign(A.indices.size(), 1.0);

    const auto perm = slimcv::sparse::amd_ordering(A);
    return WasmArray::from_vector(perm, {n});
}

} // namespace slimcv::wasm::sparse_ext

EMSCRIPTEN_BINDINGS(slimcv_sparse_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::sparse_ext;

    function("linalg_sparse_solve", &linalg_sparse_solve);
    function("linalg_sparse_cholesky_solve", &linalg_sparse_cholesky_solve);
    function("linalg_poisson_solve_2d", &linalg_poisson_solve_2d);
    function("linalg_poisson_solve_3d", &linalg_poisson_solve_3d);
    function("linalg_amd_order", &linalg_amd_order);
}
