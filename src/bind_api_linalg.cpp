#include "bind_api_common.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;

namespace {

void require_real_dtype(const b::array& arr, const char* name) {
    if (arr.dtype().kind() == 'c') {
        throw nb::type_error((std::string(name) + " must be a real numeric array").c_str());
    }
}

void require_2d(const b::array& arr, const char* name) {
    if (arr.ndim() != 2) {
        throw nb::value_error((std::string(name) + " must be a 2D array").c_str());
    }
}

void require_square(const b::array& arr, const char* name) {
    require_2d(arr, name);
    if (arr.shape(0) != arr.shape(1)) {
        throw nb::value_error((std::string(name) + " must be a square 2D matrix").c_str());
    }
}

bool is_f32_array(const b::array& arr) {
    return arr.dtype().num() == NPY_FLOAT;
}

template <class T>
nb::object solve_impl(const b::array& a_in, const b::array& b_in) {
    auto a = b::as_c_array<T>(a_in);
    auto rhs = b::as_c_array<T>(b_in);
    const std::size_t n = static_cast<std::size_t>(a.shape(0));
    const bool b_1d = (rhs.ndim() == 1);
    const std::size_t nrhs = b_1d ? 1 : static_cast<std::size_t>(rhs.shape(1));
    auto out = b_1d ? b::alloc_c_array<T>({a.shape(0)})
                    : b::alloc_c_array<T>({a.shape(0), rhs.shape(1)});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::solve(a.data(), n, rhs.data(), nrhs, out.mutable_data());
    }
    if (!ok) {
        throw std::runtime_error("Singular or invalid matrix in solve");
    }
    return out;
}

template <class T>
nb::object inv_impl(const b::array& a_in) {
    auto a = b::as_c_array<T>(a_in);
    const std::size_t n = static_cast<std::size_t>(a.shape(0));
    auto out = b::alloc_c_array<T>({a.shape(0), a.shape(1)});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::inv(a.data(), n, out.mutable_data());
    }
    if (!ok) {
        throw std::runtime_error("Singular or invalid matrix in inv");
    }
    return out;
}

template <class T>
nb::object pinv_impl(const b::array& a_in, double rcond) {
    auto a = b::as_c_array<T>(a_in);
    const std::size_t m = static_cast<std::size_t>(a.shape(0));
    const std::size_t n = static_cast<std::size_t>(a.shape(1));
    auto out = b::alloc_c_array<T>({a.shape(1), a.shape(0)});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::pinv(a.data(), m, n, out.mutable_data(), static_cast<T>(rcond));
    }
    if (!ok) {
        throw std::runtime_error("pinv computation failed");
    }
    return out;
}

template <class T>
nb::tuple lu_impl(const b::array& a_in) {
    auto a = b::as_c_array<T>(a_in);
    const Py_ssize_t pm = a.shape(0);
    const Py_ssize_t pn = a.shape(1);
    const Py_ssize_t pk = std::min(pm, pn);
    auto p_arr = b::alloc_c_array<T>({pm, pm});
    auto l_arr = b::alloc_c_array<T>({pm, pk});
    auto u_arr = b::alloc_c_array<T>({pk, pn});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::lu(
            a.data(),
            static_cast<std::size_t>(pm),
            static_cast<std::size_t>(pn),
            p_arr.mutable_data(),
            l_arr.mutable_data(),
            u_arr.mutable_data());
    }
    if (!ok) {
        throw std::runtime_error("lu decomposition failed");
    }
    return nb::make_tuple(p_arr, l_arr, u_arr);
}

template <class T>
nb::object cholesky_impl(const b::array& a_in, bool upper) {
    auto a = b::as_c_array<T>(a_in);
    const std::size_t n = static_cast<std::size_t>(a.shape(0));
    auto out = b::alloc_c_array<T>({a.shape(0), a.shape(1)});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::cholesky(a.data(), n, out.mutable_data(), upper);
    }
    if (!ok) {
        throw std::runtime_error("Matrix is not positive definite in cholesky");
    }
    return out;
}

template <class T>
nb::tuple qr_impl(const b::array& a_in, bool complete) {
    auto a = b::as_c_array<T>(a_in);
    const Py_ssize_t pm = a.shape(0);
    const Py_ssize_t pn = a.shape(1);
    const Py_ssize_t pk = std::min(pm, pn);
    const Py_ssize_t q_cols = complete ? pm : pk;
    const Py_ssize_t r_rows = complete ? pm : pk;
    auto q_arr = b::alloc_c_array<T>({pm, q_cols});
    auto r_arr = b::alloc_c_array<T>({r_rows, pn});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::qr(
            a.data(),
            static_cast<std::size_t>(pm),
            static_cast<std::size_t>(pn),
            q_arr.mutable_data(),
            r_arr.mutable_data(),
            complete);
    }
    if (!ok) {
        throw std::runtime_error("qr decomposition failed");
    }
    return nb::make_tuple(q_arr, r_arr);
}

template <class T>
nb::tuple svd_impl(const b::array& a_in, bool full_matrices) {
    auto a = b::as_c_array<T>(a_in);
    const Py_ssize_t pm = a.shape(0);
    const Py_ssize_t pn = a.shape(1);
    const Py_ssize_t pk = std::min(pm, pn);
    const Py_ssize_t u_cols = full_matrices ? pm : pk;
    const Py_ssize_t vt_rows = full_matrices ? pn : pk;
    auto u_arr = b::alloc_c_array<T>({pm, u_cols});
    auto s_arr = b::alloc_c_array<T>({pk});
    auto vt_arr = b::alloc_c_array<T>({vt_rows, pn});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::svd(
            a.data(),
            static_cast<std::size_t>(pm),
            static_cast<std::size_t>(pn),
            u_arr.mutable_data(),
            s_arr.mutable_data(),
            vt_arr.mutable_data(),
            full_matrices);
    }
    if (!ok) {
        throw std::runtime_error("svd decomposition failed");
    }
    return nb::make_tuple(u_arr, s_arr, vt_arr);
}

template <class T>
nb::tuple eigh_impl(const b::array& a_in, bool lower) {
    auto a = b::as_c_array<T>(a_in);
    const std::size_t n = static_cast<std::size_t>(a.shape(0));
    auto w_arr = b::alloc_c_array<T>({a.shape(0)});
    auto v_arr = b::alloc_c_array<T>({a.shape(0), a.shape(1)});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::eigh(a.data(), n, w_arr.mutable_data(), v_arr.mutable_data(), lower);
    }
    if (!ok) {
        throw std::runtime_error("eigh decomposition failed");
    }
    return nb::make_tuple(w_arr, v_arr);
}

template <class T>
nb::tuple lstsq_impl(const b::array& a_in, const b::array& b_in, double rcond) {
    auto a = b::as_c_array<T>(a_in);
    auto rhs = b::as_c_array<T>(b_in);
    const std::size_t m = static_cast<std::size_t>(a.shape(0));
    const std::size_t n = static_cast<std::size_t>(a.shape(1));
    const std::size_t k = std::min(m, n);
    const bool b_1d = (rhs.ndim() == 1);
    const std::size_t nrhs = b_1d ? 1 : static_cast<std::size_t>(rhs.shape(1));

    std::vector<Py_ssize_t> x_shape = b_1d
        ? std::vector<Py_ssize_t>{a.shape(1)}
        : std::vector<Py_ssize_t>{a.shape(1), rhs.shape(1)};
    auto x_arr = b::alloc_c_array<T>(x_shape);
    auto s_arr = b::alloc_c_array<T>({static_cast<Py_ssize_t>(k)});
    std::size_t rank = 0;
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::linalg::lstsq(
            a.data(), m, n, rhs.data(), nrhs,
            x_arr.mutable_data(),
            static_cast<T>(rcond),
            &rank,
            s_arr.mutable_data());
    }
    if (!ok) {
        throw std::runtime_error("lstsq computation failed");
    }

    const bool has_residuals = (m > n) && (rank == n) && (nrhs > 0);
    auto res_arr = b::alloc_c_array<T>({has_residuals ? static_cast<Py_ssize_t>(nrhs) : Py_ssize_t{0}});
    if (has_residuals) {
        const T* ap = a.data();
        const T* bp = rhs.data();
        const T* xp = x_arr.data();
        T* rp = res_arr.mutable_data();
        nb::gil_scoped_release release;
        std::fill_n(rp, nrhs, T{0});
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < nrhs; ++j) {
                double pred = 0.0;
                for (std::size_t col = 0; col < n; ++col) {
                    pred += static_cast<double>(ap[i * n + col]) * static_cast<double>(xp[col * nrhs + j]);
                }
                const double diff = static_cast<double>(bp[i * nrhs + j]) - pred;
                rp[j] = static_cast<T>(static_cast<double>(rp[j]) + diff * diff);
            }
        }
    }
    return nb::make_tuple(x_arr, res_arr, nb::int_(rank), s_arr);
}

// Batched or single Lie group dispatch helpers.
template <class T, class Fn>
nb::object lie_map_1_impl(const b::array& in_arr, std::initializer_list<Py_ssize_t> single_in,
                          std::initializer_list<Py_ssize_t> single_out, std::size_t in_stride,
                          std::size_t out_stride, Fn fn) {
    auto arr = b::as_c_array<T>(in_arr);
    const std::vector<Py_ssize_t> exp_in(single_in);
    const std::vector<Py_ssize_t> exp_out(single_out);
    if (arr.ndim() == static_cast<Py_ssize_t>(exp_in.size())) {
        for (std::size_t i = 0; i < exp_in.size(); ++i) {
            if (arr.shape(i) != exp_in[i]) {
                throw nb::value_error("unexpected input shape for Lie group operation");
            }
        }
        auto out = b::alloc_c_array<T>(exp_out);
        nb::gil_scoped_release release;
        fn(arr.data(), out.mutable_data(), std::size_t{1});
        return out;
    }
    if (arr.ndim() == static_cast<Py_ssize_t>(exp_in.size() + 1)) {
        for (std::size_t i = 0; i < exp_in.size(); ++i) {
            if (arr.shape(i + 1) != exp_in[i]) {
                throw nb::value_error("unexpected batched input shape for Lie group operation");
            }
        }
        const Py_ssize_t batch = arr.shape(0);
        std::vector<Py_ssize_t> out_shape{batch};
        out_shape.insert(out_shape.end(), exp_out.begin(), exp_out.end());
        auto out = b::alloc_c_array<T>(out_shape);
        nb::gil_scoped_release release;
        const T* src = arr.data();
        T* dst = out.mutable_data();
        for (Py_ssize_t b_idx = 0; b_idx < batch; ++b_idx) {
            fn(src + static_cast<std::size_t>(b_idx) * in_stride,
               dst + static_cast<std::size_t>(b_idx) * out_stride,
               std::size_t{1});
        }
        return out;
    }
    throw nb::value_error("unexpected input ndim for Lie group operation");
}

template <class T>
nb::object so3_exp_impl(const b::array& w_in) {
    return lie_map_1_impl<T>(w_in, {3}, {3, 3}, 3, 9, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::so3_exp(src, dst);
    });
}

template <class T>
nb::object so3_log_impl(const b::array& r_in) {
    return lie_map_1_impl<T>(r_in, {3, 3}, {3}, 9, 3, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::so3_log(src, dst);
    });
}

template <class T>
nb::object so3_left_jacobian_impl(const b::array& w_in) {
    return lie_map_1_impl<T>(w_in, {3}, {3, 3}, 3, 9, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::so3_left_jacobian(src, dst);
    });
}

template <class T>
nb::object se3_exp_impl(const b::array& xi_in) {
    return lie_map_1_impl<T>(xi_in, {6}, {4, 4}, 6, 16, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::se3_exp(src, dst);
    });
}

template <class T>
nb::object se3_log_impl(const b::array& t_in) {
    return lie_map_1_impl<T>(t_in, {4, 4}, {6}, 16, 6, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::se3_log(src, dst);
    });
}

template <class T>
nb::object se3_inverse_impl(const b::array& t_in) {
    return lie_map_1_impl<T>(t_in, {4, 4}, {4, 4}, 16, 16, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::se3_inverse(src, dst);
    });
}

template <class T>
nb::object se3_compose_impl(const b::array& a_in, const b::array& b_in) {
    auto a = b::as_c_array<T>(a_in);
    auto rhs = b::as_c_array<T>(b_in);
    if (a.ndim() == 2 && rhs.ndim() == 2) {
        if (a.shape(0) != 4 || a.shape(1) != 4 || rhs.shape(0) != 4 || rhs.shape(1) != 4) {
            throw nb::value_error("se3_compose expects (4, 4) matrices");
        }
        auto out = b::alloc_c_array<T>({4, 4});
        nb::gil_scoped_release release;
        slimcv::lie::se3_compose(a.data(), rhs.data(), out.mutable_data());
        return out;
    }
    if (a.ndim() == 3 && rhs.ndim() == 3) {
        if (a.shape(0) != rhs.shape(0) || a.shape(1) != 4 || a.shape(2) != 4 ||
            rhs.shape(1) != 4 || rhs.shape(2) != 4) {
            throw nb::value_error("se3_compose batched inputs must have matching (N, 4, 4) shapes");
        }
        const Py_ssize_t batch = a.shape(0);
        auto out = b::alloc_c_array<T>({batch, 4, 4});
        nb::gil_scoped_release release;
        for (Py_ssize_t i = 0; i < batch; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * 16;
            slimcv::lie::se3_compose(a.data() + off, rhs.data() + off, out.mutable_data() + off);
        }
        return out;
    }
    throw nb::value_error("se3_compose expects (4, 4) or (N, 4, 4) arrays");
}

template <class T>
nb::object quat_to_rot_impl(const b::array& q_in) {
    return lie_map_1_impl<T>(q_in, {4}, {3, 3}, 4, 9, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::quat_to_rot(src, dst);
    });
}

template <class T>
nb::object rot_to_quat_impl(const b::array& r_in) {
    return lie_map_1_impl<T>(r_in, {3, 3}, {4}, 9, 4, [](const T* src, T* dst, std::size_t) {
        slimcv::lie::rot_to_quat(src, dst);
    });
}

template <class T>
nb::object quat_slerp_impl(const b::array& q0_in, const b::array& q1_in, double t) {
    auto q0 = b::as_c_array<T>(q0_in);
    auto q1 = b::as_c_array<T>(q1_in);
    if (q0.ndim() == 1 && q1.ndim() == 1) {
        if (q0.shape(0) != 4 || q1.shape(0) != 4) {
            throw nb::value_error("quat_slerp expects length-4 quaternions [w, x, y, z]");
        }
        auto out = b::alloc_c_array<T>({4});
        nb::gil_scoped_release release;
        slimcv::lie::quat_slerp(q0.data(), q1.data(), static_cast<T>(t), out.mutable_data());
        return out;
    }
    if (q0.ndim() == 2 && q1.ndim() == 2) {
        if (q0.shape(0) != q1.shape(0) || q0.shape(1) != 4 || q1.shape(1) != 4) {
            throw nb::value_error("quat_slerp batched inputs must have matching (N, 4) shapes");
        }
        const Py_ssize_t batch = q0.shape(0);
        auto out = b::alloc_c_array<T>({batch, 4});
        nb::gil_scoped_release release;
        for (Py_ssize_t i = 0; i < batch; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * 4;
            slimcv::lie::quat_slerp(q0.data() + off, q1.data() + off, static_cast<T>(t), out.mutable_data() + off);
        }
        return out;
    }
    throw nb::value_error("quat_slerp expects (4,) or (N, 4) arrays");
}

}  // namespace

void bind_api_linalg(nb::module_& m) {
    auto sub = m.def_submodule("linalg", "Dense linear algebra and SO(3)/SE(3) Lie group routines.");

    sub.def("solve", [](nb::object a_obj, nb::object b_obj) {
        auto a = b::as_array(a_obj);
        auto rhs = b::as_array(b_obj);
        require_real_dtype(a, "a");
        require_real_dtype(rhs, "b");
        require_square(a, "a");
        if (rhs.ndim() != 1 && rhs.ndim() != 2) {
            throw nb::value_error("b must be 1D or 2D");
        }
        if (rhs.shape(0) != a.shape(0)) {
            throw nb::value_error("incompatible dimensions for solve");
        }
        return (is_f32_array(a) && is_f32_array(rhs))
            ? solve_impl<float>(a, rhs)
            : solve_impl<double>(a, rhs);
    }, "a"_a, "b"_a);

    sub.def("inv", [](nb::object a_obj) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_square(a, "a");
        return is_f32_array(a) ? inv_impl<float>(a) : inv_impl<double>(a);
    }, "a"_a);

    sub.def("pinv", [](nb::object a_obj, nb::object rcond_obj) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_2d(a, "a");
        const double rcond = rcond_obj.is_none() ? -1.0 : nb::cast<double>(rcond_obj);
        if (!rcond_obj.is_none() && (rcond < 0.0 || !std::isfinite(rcond))) {
            throw nb::value_error("rcond must be non-negative and finite");
        }
        return is_f32_array(a) ? pinv_impl<float>(a, rcond) : pinv_impl<double>(a, rcond);
    }, "a"_a, "rcond"_a = nb::none());

    sub.def("lu", [](nb::object a_obj) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_2d(a, "a");
        return is_f32_array(a) ? lu_impl<float>(a) : lu_impl<double>(a);
    }, "a"_a);

    sub.def("cholesky", [](nb::object a_obj, bool upper) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_square(a, "a");
        return is_f32_array(a) ? cholesky_impl<float>(a, upper) : cholesky_impl<double>(a, upper);
    }, "a"_a, "upper"_a = false);

    sub.def("qr", [](nb::object a_obj, const std::string& mode) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_2d(a, "a");
        bool complete = false;
        if (mode == "reduced") {
            complete = false;
        } else if (mode == "complete") {
            complete = true;
        } else {
            throw nb::value_error("qr mode must be 'reduced' or 'complete'");
        }
        return is_f32_array(a) ? qr_impl<float>(a, complete) : qr_impl<double>(a, complete);
    }, "a"_a, "mode"_a = "reduced");

    sub.def("svd", [](nb::object a_obj, bool full_matrices) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_2d(a, "a");
        return is_f32_array(a) ? svd_impl<float>(a, full_matrices) : svd_impl<double>(a, full_matrices);
    }, "a"_a, "full_matrices"_a = true);

    sub.def("eigh", [](nb::object a_obj, const std::string& uplo) {
        auto a = b::as_array(a_obj);
        require_real_dtype(a, "a");
        require_square(a, "a");
        bool lower = true;
        if (uplo == "L" || uplo == "l") {
            lower = true;
        } else if (uplo == "U" || uplo == "u") {
            lower = false;
        } else {
            throw nb::value_error("UPLO must be 'L' or 'U'");
        }
        return is_f32_array(a) ? eigh_impl<float>(a, lower) : eigh_impl<double>(a, lower);
    }, "a"_a, "UPLO"_a = "L");

    sub.def("lstsq", [](nb::object a_obj, nb::object b_obj, nb::object rcond_obj) {
        auto a = b::as_array(a_obj);
        auto rhs = b::as_array(b_obj);
        require_real_dtype(a, "a");
        require_real_dtype(rhs, "b");
        require_2d(a, "a");
        if (rhs.ndim() != 1 && rhs.ndim() != 2) {
            throw nb::value_error("b must be 1D or 2D");
        }
        if (rhs.shape(0) != a.shape(0)) {
            throw nb::value_error("incompatible leading dimensions for lstsq");
        }
        const double rcond = rcond_obj.is_none() ? -1.0 : nb::cast<double>(rcond_obj);
        if (!rcond_obj.is_none() && (rcond < 0.0 || !std::isfinite(rcond))) {
            throw nb::value_error("rcond must be non-negative and finite");
        }
        return (is_f32_array(a) && is_f32_array(rhs))
            ? lstsq_impl<float>(a, rhs, rcond)
            : lstsq_impl<double>(a, rhs, rcond);
    }, "a"_a, "b"_a, "rcond"_a = nb::none());

    sub.def("so3_exp", [](nb::object w_obj) {
        auto w = b::as_array(w_obj);
        require_real_dtype(w, "w");
        return is_f32_array(w) ? so3_exp_impl<float>(w) : so3_exp_impl<double>(w);
    }, "w"_a);

    sub.def("so3_log", [](nb::object r_obj) {
        auto r = b::as_array(r_obj);
        require_real_dtype(r, "R");
        return is_f32_array(r) ? so3_log_impl<float>(r) : so3_log_impl<double>(r);
    }, "R"_a);

    sub.def("so3_left_jacobian", [](nb::object w_obj) {
        auto w = b::as_array(w_obj);
        require_real_dtype(w, "w");
        return is_f32_array(w) ? so3_left_jacobian_impl<float>(w) : so3_left_jacobian_impl<double>(w);
    }, "w"_a);

    sub.def("se3_exp", [](nb::object xi_obj) {
        auto xi = b::as_array(xi_obj);
        require_real_dtype(xi, "xi");
        return is_f32_array(xi) ? se3_exp_impl<float>(xi) : se3_exp_impl<double>(xi);
    }, "xi"_a);

    sub.def("se3_log", [](nb::object t_obj) {
        auto t = b::as_array(t_obj);
        require_real_dtype(t, "T");
        return is_f32_array(t) ? se3_log_impl<float>(t) : se3_log_impl<double>(t);
    }, "T"_a);

    sub.def("se3_inverse", [](nb::object t_obj) {
        auto t = b::as_array(t_obj);
        require_real_dtype(t, "T");
        return is_f32_array(t) ? se3_inverse_impl<float>(t) : se3_inverse_impl<double>(t);
    }, "T"_a);

    sub.def("se3_compose", [](nb::object a_obj, nb::object b_obj) {
        auto a = b::as_array(a_obj);
        auto rhs = b::as_array(b_obj);
        require_real_dtype(a, "A");
        require_real_dtype(rhs, "B");
        return (is_f32_array(a) && is_f32_array(rhs))
            ? se3_compose_impl<float>(a, rhs)
            : se3_compose_impl<double>(a, rhs);
    }, "A"_a, "B"_a);

    sub.def("quat_to_rot", [](nb::object q_obj) {
        auto q = b::as_array(q_obj);
        require_real_dtype(q, "q");
        return is_f32_array(q) ? quat_to_rot_impl<float>(q) : quat_to_rot_impl<double>(q);
    }, "q"_a);

    sub.def("rot_to_quat", [](nb::object r_obj) {
        auto r = b::as_array(r_obj);
        require_real_dtype(r, "R");
        return is_f32_array(r) ? rot_to_quat_impl<float>(r) : rot_to_quat_impl<double>(r);
    }, "R"_a);

    sub.def("quat_slerp", [](nb::object q0_obj, nb::object q1_obj, double t) {
        auto q0 = b::as_array(q0_obj);
        auto q1 = b::as_array(q1_obj);
        require_real_dtype(q0, "q0");
        require_real_dtype(q1, "q1");
        return (is_f32_array(q0) && is_f32_array(q1))
            ? quat_slerp_impl<float>(q0, q1, t)
            : quat_slerp_impl<double>(q0, q1, t);
    }, "q0"_a, "q1"_a, "t"_a);

    nb::list names;
    for (const char* name : {
             "solve", "inv", "pinv", "lu", "cholesky", "qr", "svd", "eigh", "lstsq",
             "so3_exp", "so3_log", "so3_left_jacobian",
             "se3_exp", "se3_log", "se3_inverse", "se3_compose",
             "quat_to_rot", "rot_to_quat", "quat_slerp"}) {
        names.append(name);
    }
    // COORDINATOR_SPARSE_HOOK
    bind_sparse_linalg(sub, names);
    sub.attr("__all__") = names;
}
