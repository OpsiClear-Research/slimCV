#include "bind_api_common.hpp"
#include "slimcv/sparse_linalg.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

slimcv::sparse::Preconditioner parse_precond(const std::string& precond_in) {
    const std::string p = to_lower_ascii(precond_in);
    if (p == "none") return slimcv::sparse::Preconditioner::none;
    if (p == "jacobi") return slimcv::sparse::Preconditioner::jacobi;
    if (p == "ic0" || p == "ilu0") return slimcv::sparse::Preconditioner::ic0;
    if (p == "amg") return slimcv::sparse::Preconditioner::amg;
    throw nb::value_error("precond must be 'none', 'jacobi', 'ic0', or 'amg'");
}

slimcv::sparse::CsrMatrix build_sparse_matrix(
    std::size_t rows,
    std::size_t cols,
    nb::handle row_ptr_or_coo_i,
    nb::handle col_idx,
    nb::handle data) {
    auto first = b::as_c_array<std::int64_t>(b::as_array(row_ptr_or_coo_i));
    auto cols_arr = b::as_c_array<std::int64_t>(b::as_array(col_idx));
    auto vals_arr = b::as_c_array<double>(b::as_array(data));

    if (first.ndim() != 1 || cols_arr.ndim() != 1 || vals_arr.ndim() != 1) {
        throw nb::value_error("Sparse matrix index and data arrays must be 1D");
    }
    if (cols_arr.size() != vals_arr.size()) {
        throw nb::value_error("col_idx and data must have equal length");
    }

    const std::size_t first_len = static_cast<std::size_t>(first.size());
    const std::size_t nnz = static_cast<std::size_t>(vals_arr.size());
    const std::span<const std::int64_t> first_span(first.data(), first_len);
    const std::span<const std::int64_t> col_span(cols_arr.data(), nnz);
    const std::span<const double> val_span(vals_arr.data(), nnz);

    const bool looks_like_csr =
        (first_len == rows + 1) &&
        (first_len != nnz || (first_span[0] == 0 && first_span[rows] == static_cast<std::int64_t>(nnz)));

    if (looks_like_csr) {
        return slimcv::sparse::normalize_csr(rows, cols, first_span, col_span, val_span);
    }
    return slimcv::sparse::build_csr_from_coo(rows, cols, first_span, col_span, val_span);
}

b::array_t<double> sparse_solve_py(
    std::size_t rows,
    std::size_t cols,
    nb::handle row_ptr_or_coo_i,
    nb::handle col_idx,
    nb::handle data,
    nb::handle b_obj,
    const std::string& solver,
    const std::string& precond,
    double tol,
    std::size_t max_iter) {
    if (rows != cols) {
        throw nb::value_error("sparse_solve requires a square matrix (rows == cols)");
    }
    if (tol < 0.0) {
        throw nb::value_error("tol must be non-negative");
    }

    auto A = build_sparse_matrix(rows, cols, row_ptr_or_coo_i, col_idx, data);
    auto b_arr = b::as_c_array<double>(b::as_array(b_obj));
    if (b_arr.ndim() != 1 || static_cast<std::size_t>(b_arr.size()) != rows) {
        throw nb::value_error("b must be a 1D array of length equal to rows");
    }

    const std::string solver_l = to_lower_ascii(solver);
    const auto precond_enum = parse_precond(precond);
    const std::span<const double> b_span(b_arr.data(), rows);

    slimcv::sparse::SolveResult res;
    {
        nb::gil_scoped_release release;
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
    }

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(rows)});
    if (rows > 0) {
        std::memcpy(out.mutable_data(), res.x.data(), rows * sizeof(double));
    }
    return out;
}

b::array_t<double> sparse_cholesky_solve_py(
    std::size_t n,
    nb::handle indptr_obj,
    nb::handle indices_obj,
    nb::handle data_obj,
    nb::handle b_obj,
    bool use_amd) {
    auto indptr_arr = b::as_c_array<std::int64_t>(b::as_array(indptr_obj));
    auto indices_arr = b::as_c_array<std::int64_t>(b::as_array(indices_obj));
    auto data_arr = b::as_c_array<double>(b::as_array(data_obj));
    auto b_arr = b::as_c_array<double>(b::as_array(b_obj));

    if (indptr_arr.ndim() != 1 || indices_arr.ndim() != 1 || data_arr.ndim() != 1) {
        throw nb::value_error("CSR indptr, indices, and data must be 1D arrays");
    }
    if (b_arr.ndim() != 1 || static_cast<std::size_t>(b_arr.size()) != n) {
        throw nb::value_error("b must be a 1D array of length n");
    }

    auto A = slimcv::sparse::normalize_csr(
        n, n,
        std::span<const std::int64_t>(indptr_arr.data(), static_cast<std::size_t>(indptr_arr.size())),
        std::span<const std::int64_t>(indices_arr.data(), static_cast<std::size_t>(indices_arr.size())),
        std::span<const double>(data_arr.data(), static_cast<std::size_t>(data_arr.size())));

    const std::span<const double> b_span(b_arr.data(), n);
    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n)});
    const std::span<double> x_span(out.mutable_data(), n);

    {
        nb::gil_scoped_release release;
        slimcv::sparse::SparseCholesky chol(A, use_amd);
        chol.solve(b_span, x_span);
    }
    return out;
}

b::array_t<double> poisson_solve_2d_py(
    nb::handle rhs_obj,
    double screened_alpha,
    const std::string& boundary) {
    auto rhs_arr = b::as_c_array<double>(b::as_array(rhs_obj));
    if (rhs_arr.ndim() != 2) {
        throw nb::value_error("poisson_solve_2d requires a 2D rhs array");
    }
    if (screened_alpha < 0.0) {
        throw nb::value_error("screened_alpha must be non-negative");
    }
    const std::string bc_l = to_lower_ascii(boundary);
    bool dirichlet = true;
    if (bc_l == "dirichlet") {
        dirichlet = true;
    } else if (bc_l == "neumann") {
        dirichlet = false;
    } else {
        throw nb::value_error("boundary must be 'dirichlet' or 'neumann'");
    }

    const std::size_t h = static_cast<std::size_t>(rhs_arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(rhs_arr.shape(1));
    auto out = b::alloc_c_array<double>({rhs_arr.shape(0), rhs_arr.shape(1)});
    const std::span<const double> rhs_span(rhs_arr.data(), h * w);
    const std::span<double> x_span(out.mutable_data(), h * w);

    {
        nb::gil_scoped_release release;
        slimcv::sparse::gmg_poisson_2d_solve(rhs_span, h, w, x_span, dirichlet, screened_alpha);
    }
    return out;
}

b::array_t<double> poisson_solve_3d_py(
    nb::handle rhs_obj,
    double screened_alpha) {
    auto rhs_arr = b::as_c_array<double>(b::as_array(rhs_obj));
    if (rhs_arr.ndim() != 3) {
        throw nb::value_error("poisson_solve_3d requires a 3D rhs array");
    }
    if (screened_alpha < 0.0) {
        throw nb::value_error("screened_alpha must be non-negative");
    }

    const std::size_t d = static_cast<std::size_t>(rhs_arr.shape(0));
    const std::size_t h = static_cast<std::size_t>(rhs_arr.shape(1));
    const std::size_t w = static_cast<std::size_t>(rhs_arr.shape(2));
    auto out = b::alloc_c_array<double>({rhs_arr.shape(0), rhs_arr.shape(1), rhs_arr.shape(2)});
    const std::span<const double> rhs_span(rhs_arr.data(), d * h * w);
    const std::span<double> x_span(out.mutable_data(), d * h * w);

    {
        nb::gil_scoped_release release;
        slimcv::sparse::gmg_poisson_3d_solve(rhs_span, d, h, w, x_span, true, screened_alpha);
    }
    return out;
}

b::array_t<std::int64_t> amd_order_py(
    std::size_t n,
    nb::handle indptr_obj,
    nb::handle indices_obj) {
    auto indptr_arr = b::as_c_array<std::int64_t>(b::as_array(indptr_obj));
    auto indices_arr = b::as_c_array<std::int64_t>(b::as_array(indices_obj));
    if (indptr_arr.ndim() != 1 || indices_arr.ndim() != 1) {
        throw nb::value_error("indptr and indices must be 1D arrays");
    }
    if (static_cast<std::size_t>(indptr_arr.size()) != n + 1) {
        throw nb::value_error("indptr length must equal n + 1");
    }

    slimcv::sparse::CsrMatrix A;
    A.rows = n;
    A.cols = n;
    A.indptr.assign(indptr_arr.data(), indptr_arr.data() + indptr_arr.size());
    A.indices.assign(indices_arr.data(), indices_arr.data() + indices_arr.size());
    A.data.assign(A.indices.size(), 1.0);

    std::vector<std::int64_t> perm;
    {
        nb::gil_scoped_release release;
        perm = slimcv::sparse::amd_ordering(A);
    }

    auto out = b::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(n)});
    if (n > 0) {
        std::memcpy(out.mutable_data(), perm.data(), n * sizeof(std::int64_t));
    }
    return out;
}

} // namespace

void bind_sparse_linalg(nanobind::module_& sub, nanobind::list& names) {
    sub.def("sparse_solve", &sparse_solve_py,
            "rows"_a, "cols"_a, "row_ptr_or_coo_i"_a, "col_idx"_a, "data"_a, "b"_a,
            nb::kw_only(),
            "solver"_a = "pcg", "precond"_a = "amg", "tol"_a = 1e-10, "max_iter"_a = 1000);
    sub.def("sparse_cholesky_solve", &sparse_cholesky_solve_py,
            "n"_a, "indptr"_a, "indices"_a, "data"_a, "b"_a,
            nb::kw_only(),
            "use_amd"_a = true);
    sub.def("poisson_solve_2d", &poisson_solve_2d_py,
            "rhs"_a,
            nb::kw_only(),
            "screened_alpha"_a = 0.0, "boundary"_a = "dirichlet");
    sub.def("poisson_solve_3d", &poisson_solve_3d_py,
            "rhs"_a,
            nb::kw_only(),
            "screened_alpha"_a = 0.0);
    sub.def("amd_order", &amd_order_py,
            "n"_a, "indptr"_a, "indices"_a);

    names.append("sparse_solve");
    names.append("sparse_cholesky_solve");
    names.append("poisson_solve_2d");
    names.append("poisson_solve_3d");
    names.append("amd_order");
}
