#include "wasm_ndarray.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::linalg {
namespace {

void require_real(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must be a real numeric array");
    }
}

void require_2d(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2) {
        throw std::invalid_argument(std::string(name) + " must be a 2D matrix");
    }
}

void require_square(const WasmInputView& v, const char* name) {
    require_2d(v, name);
    if (v.shape[0] != v.shape[1]) {
        throw std::invalid_argument(std::string(name) + " must be a square 2D matrix");
    }
}

template <class T>
WasmArray solve_typed(const WasmInputView& va, const WasmInputView& vb) {
    const auto a = view_as_const<T>(va);
    const auto b = view_as_const<T>(vb);
    const std::size_t n = va.shape[0];
    const bool b_1d = (vb.shape.size() == 1);
    const std::size_t nrhs = b_1d ? 1 : vb.shape[1];
    std::vector<std::size_t> out_shape = b_1d
        ? std::vector<std::size_t>{n}
        : std::vector<std::size_t>{n, nrhs};
    WasmArray out = WasmArray::create<T>(out_shape);
    if (!slimcv::linalg::solve(a.data(), n, b.data(), nrhs, out.mut_ptr<T>())) {
        throw std::runtime_error("Singular or invalid matrix in linalg.solve");
    }
    return out;
}

template <class T>
WasmArray inv_typed(const WasmInputView& va) {
    const auto a = view_as_const<T>(va);
    const std::size_t n = va.shape[0];
    WasmArray out = WasmArray::create<T>({n, n});
    if (!slimcv::linalg::inv(a.data(), n, out.mut_ptr<T>())) {
        throw std::runtime_error("Singular or invalid matrix in linalg.inv");
    }
    return out;
}

template <class T>
WasmArray pinv_typed(const WasmInputView& va, T rcond) {
    const auto a = view_as_const<T>(va);
    const std::size_t m = va.shape[0];
    const std::size_t n = va.shape[1];
    WasmArray out = WasmArray::create<T>({n, m});
    if (!slimcv::linalg::pinv(a.data(), m, n, out.mut_ptr<T>(), rcond)) {
        throw std::runtime_error("linalg.pinv failed");
    }
    return out;
}

template <class T>
std::vector<WasmArray> lu_typed(const WasmInputView& va) {
    const auto a = view_as_const<T>(va);
    const std::size_t m = va.shape[0];
    const std::size_t n = va.shape[1];
    const std::size_t k = std::min(m, n);
    WasmArray p_arr = WasmArray::create<T>({m, m});
    WasmArray l_arr = WasmArray::create<T>({m, k});
    WasmArray u_arr = WasmArray::create<T>({k, n});
    if (!slimcv::linalg::lu(a.data(), m, n, p_arr.mut_ptr<T>(), l_arr.mut_ptr<T>(), u_arr.mut_ptr<T>())) {
        throw std::runtime_error("linalg.lu failed");
    }
    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(std::move(p_arr));
    out.push_back(std::move(l_arr));
    out.push_back(std::move(u_arr));
    return out;
}

template <class T>
WasmArray cholesky_typed(const WasmInputView& va, bool upper) {
    const auto a = view_as_const<T>(va);
    const std::size_t n = va.shape[0];
    WasmArray out = WasmArray::create<T>({n, n});
    if (!slimcv::linalg::cholesky(a.data(), n, out.mut_ptr<T>(), upper)) {
        throw std::runtime_error("Matrix is not positive definite in linalg.cholesky");
    }
    return out;
}

template <class T>
std::vector<WasmArray> qr_typed(const WasmInputView& va, bool complete) {
    const auto a = view_as_const<T>(va);
    const std::size_t m = va.shape[0];
    const std::size_t n = va.shape[1];
    const std::size_t k = std::min(m, n);
    const std::size_t q_cols = complete ? m : k;
    const std::size_t r_rows = complete ? m : k;
    WasmArray q_arr = WasmArray::create<T>({m, q_cols});
    WasmArray r_arr = WasmArray::create<T>({r_rows, n});
    if (!slimcv::linalg::qr(a.data(), m, n, q_arr.mut_ptr<T>(), r_arr.mut_ptr<T>(), complete)) {
        throw std::runtime_error("linalg.qr failed");
    }
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(std::move(q_arr));
    out.push_back(std::move(r_arr));
    return out;
}

template <class T>
std::vector<WasmArray> svd_typed(const WasmInputView& va, bool full_matrices) {
    const auto a = view_as_const<T>(va);
    const std::size_t m = va.shape[0];
    const std::size_t n = va.shape[1];
    const std::size_t k = std::min(m, n);
    const std::size_t u_cols = full_matrices ? m : k;
    const std::size_t vt_rows = full_matrices ? n : k;
    WasmArray u_arr = WasmArray::create<T>({m, u_cols});
    WasmArray s_arr = WasmArray::create<T>({k});
    WasmArray vt_arr = WasmArray::create<T>({vt_rows, n});
    if (!slimcv::linalg::svd(a.data(), m, n, u_arr.mut_ptr<T>(), s_arr.mut_ptr<T>(), vt_arr.mut_ptr<T>(), full_matrices)) {
        throw std::runtime_error("linalg.svd failed");
    }
    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(std::move(u_arr));
    out.push_back(std::move(s_arr));
    out.push_back(std::move(vt_arr));
    return out;
}

template <class T>
std::vector<WasmArray> eigh_typed(const WasmInputView& va, bool lower) {
    const auto a = view_as_const<T>(va);
    const std::size_t n = va.shape[0];
    WasmArray w_arr = WasmArray::create<T>({n});
    WasmArray v_arr = WasmArray::create<T>({n, n});
    if (!slimcv::linalg::eigh(a.data(), n, w_arr.mut_ptr<T>(), v_arr.mut_ptr<T>(), lower)) {
        throw std::runtime_error("linalg.eigh failed");
    }
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(std::move(w_arr));
    out.push_back(std::move(v_arr));
    return out;
}

template <class T>
std::vector<WasmArray> lstsq_typed(const WasmInputView& va, const WasmInputView& vb, T rcond) {
    const auto a = view_as_const<T>(va);
    const auto b = view_as_const<T>(vb);
    const std::size_t m = va.shape[0];
    const std::size_t n = va.shape[1];
    const std::size_t k = std::min(m, n);
    const bool b_1d = (vb.shape.size() == 1);
    const std::size_t nrhs = b_1d ? 1 : vb.shape[1];
    std::vector<std::size_t> x_shape = b_1d
        ? std::vector<std::size_t>{n}
        : std::vector<std::size_t>{n, nrhs};

    WasmArray x_arr = WasmArray::create<T>(x_shape);
    WasmArray s_arr = WasmArray::create<T>({k});
    std::size_t rank = 0;
    if (!slimcv::linalg::lstsq(a.data(), m, n, b.data(), nrhs, x_arr.mut_ptr<T>(), rcond, &rank, s_arr.mut_ptr<T>())) {
        throw std::runtime_error("linalg.lstsq failed");
    }

    const bool has_residuals = (m > n) && (rank == n) && (nrhs > 0);
    WasmArray res_arr = WasmArray::create<T>({has_residuals ? nrhs : std::size_t{0}});
    if (has_residuals) {
        const T* ap = a.data();
        const T* bp = b.data();
        const T* xp = x_arr.ptr<T>();
        T* rp = res_arr.mut_ptr<T>();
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

    WasmArray rank_arr(WasmDType::Float64, {1});
    rank_arr.mut_ptr<double>()[0] = static_cast<double>(rank);

    std::vector<WasmArray> out;
    out.reserve(4);
    out.push_back(std::move(x_arr));
    out.push_back(std::move(res_arr));
    out.push_back(std::move(rank_arr));
    out.push_back(std::move(s_arr));
    return out;
}

template <class T, class Fn>
WasmArray lie_map_1_typed(const WasmInputView& v, std::vector<std::size_t> single_in,
                          std::vector<std::size_t> single_out, std::size_t in_stride,
                          std::size_t out_stride, Fn fn) {
    const auto src_view = view_as_const<T>(v);
    if (v.shape == single_in) {
        WasmArray out = WasmArray::create<T>(single_out);
        fn(src_view.data(), out.mut_ptr<T>());
        return out;
    }
    if (v.shape.size() == single_in.size() + 1) {
        for (std::size_t i = 0; i < single_in.size(); ++i) {
            if (v.shape[i + 1] != single_in[i]) {
                throw std::invalid_argument("Unexpected batched shape for Lie group operation");
            }
        }
        const std::size_t batch = v.shape[0];
        if (v.n != batch * in_stride) {
            throw std::invalid_argument("Unexpected element count for Lie group operation");
        }
        std::vector<std::size_t> out_shape{batch};
        out_shape.insert(out_shape.end(), single_out.begin(), single_out.end());
        WasmArray out = WasmArray::create<T>(out_shape);
        const T* src = src_view.data();
        T* dst = out.mut_ptr<T>();
        for (std::size_t i = 0; i < batch; ++i) {
            fn(src + i * in_stride, dst + i * out_stride);
        }
        return out;
    }
    throw std::invalid_argument("Unexpected shape for Lie group operation");
}

}  // namespace

WasmArray linalg_solve(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                       std::uintptr_t b_ptr, int b_dt, const std::vector<double>& b_sh) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    const auto vb = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_sh);
    require_real(va, "a");
    require_real(vb, "b");
    require_square(va, "a");
    if (vb.shape.size() != 1 && vb.shape.size() != 2) {
        throw std::invalid_argument("b must be 1D or 2D");
    }
    if (vb.shape[0] != va.shape[0]) {
        throw std::invalid_argument("Incompatible dimensions for linalg.solve");
    }
    if (va.dtype == WasmDType::Float32 && vb.dtype == WasmDType::Float32) {
        return solve_typed<float>(va, vb);
    }
    return solve_typed<double>(va, vb);
}

WasmArray linalg_inv(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_square(va, "a");
    return (va.dtype == WasmDType::Float32) ? inv_typed<float>(va) : inv_typed<double>(va);
}

WasmArray linalg_pinv(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                      bool has_rcond, double rcond) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_2d(va, "a");
    if (has_rcond && (rcond < 0.0 || !std::isfinite(rcond))) {
        throw std::invalid_argument("rcond must be non-negative and finite");
    }
    const double rc = has_rcond ? rcond : -1.0;
    return (va.dtype == WasmDType::Float32)
        ? pinv_typed<float>(va, static_cast<float>(rc))
        : pinv_typed<double>(va, rc);
}

std::vector<WasmArray> linalg_lu(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_2d(va, "a");
    return (va.dtype == WasmDType::Float32) ? lu_typed<float>(va) : lu_typed<double>(va);
}

WasmArray linalg_cholesky(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh, bool upper) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_square(va, "a");
    return (va.dtype == WasmDType::Float32)
        ? cholesky_typed<float>(va, upper)
        : cholesky_typed<double>(va, upper);
}

std::vector<WasmArray> linalg_qr(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                                 const std::string& mode) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_2d(va, "a");
    bool complete = false;
    if (mode == "reduced") complete = false;
    else if (mode == "complete") complete = true;
    else throw std::invalid_argument("qr mode must be 'reduced' or 'complete'");
    return (va.dtype == WasmDType::Float32) ? qr_typed<float>(va, complete) : qr_typed<double>(va, complete);
}

std::vector<WasmArray> linalg_svd(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                                  bool full_matrices) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_2d(va, "a");
    return (va.dtype == WasmDType::Float32)
        ? svd_typed<float>(va, full_matrices)
        : svd_typed<double>(va, full_matrices);
}

std::vector<WasmArray> linalg_eigh(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                                   const std::string& uplo) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    require_real(va, "a");
    require_square(va, "a");
    bool lower = true;
    if (uplo == "L" || uplo == "l") lower = true;
    else if (uplo == "U" || uplo == "u") lower = false;
    else throw std::invalid_argument("UPLO must be 'L' or 'U'");
    return (va.dtype == WasmDType::Float32) ? eigh_typed<float>(va, lower) : eigh_typed<double>(va, lower);
}

std::vector<WasmArray> linalg_lstsq(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                                    std::uintptr_t b_ptr, int b_dt, const std::vector<double>& b_sh,
                                    bool has_rcond, double rcond) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    const auto vb = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_sh);
    require_real(va, "a");
    require_real(vb, "b");
    require_2d(va, "a");
    if (vb.shape.size() != 1 && vb.shape.size() != 2) {
        throw std::invalid_argument("b must be 1D or 2D");
    }
    if (vb.shape[0] != va.shape[0]) {
        throw std::invalid_argument("Incompatible leading dimensions for linalg.lstsq");
    }
    if (has_rcond && (rcond < 0.0 || !std::isfinite(rcond))) {
        throw std::invalid_argument("rcond must be non-negative and finite");
    }
    const double rc = has_rcond ? rcond : -1.0;
    if (va.dtype == WasmDType::Float32 && vb.dtype == WasmDType::Float32) {
        return lstsq_typed<float>(va, vb, static_cast<float>(rc));
    }
    return lstsq_typed<double>(va, vb, rc);
}

WasmArray linalg_so3_exp(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "w");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {3}, {3, 3}, 3, 9, [](const float* s, float* d) {
            slimcv::lie::so3_exp(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {3}, {3, 3}, 3, 9, [](const double* s, double* d) {
        slimcv::lie::so3_exp(s, d);
    });
}

WasmArray linalg_so3_log(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "R");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {3, 3}, {3}, 9, 3, [](const float* s, float* d) {
            slimcv::lie::so3_log(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {3, 3}, {3}, 9, 3, [](const double* s, double* d) {
        slimcv::lie::so3_log(s, d);
    });
}

WasmArray linalg_so3_left_jacobian(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "w");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {3}, {3, 3}, 3, 9, [](const float* s, float* d) {
            slimcv::lie::so3_left_jacobian(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {3}, {3, 3}, 3, 9, [](const double* s, double* d) {
        slimcv::lie::so3_left_jacobian(s, d);
    });
}

WasmArray linalg_se3_exp(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "xi");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {6}, {4, 4}, 6, 16, [](const float* s, float* d) {
            slimcv::lie::se3_exp(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {6}, {4, 4}, 6, 16, [](const double* s, double* d) {
        slimcv::lie::se3_exp(s, d);
    });
}

WasmArray linalg_se3_log(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "T");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {4, 4}, {6}, 16, 6, [](const float* s, float* d) {
            slimcv::lie::se3_log(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {4, 4}, {6}, 16, 6, [](const double* s, double* d) {
        slimcv::lie::se3_log(s, d);
    });
}

WasmArray linalg_se3_inverse(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "T");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {4, 4}, {4, 4}, 16, 16, [](const float* s, float* d) {
            slimcv::lie::se3_inverse(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {4, 4}, {4, 4}, 16, 16, [](const double* s, double* d) {
        slimcv::lie::se3_inverse(s, d);
    });
}

WasmArray linalg_se3_compose(std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
                             std::uintptr_t b_ptr, int b_dt, const std::vector<double>& b_sh) {
    const auto va = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
    const auto vb = WasmInputView::from_wasm_heap(b_ptr, b_dt, b_sh);
    require_real(va, "A");
    require_real(vb, "B");
    const bool single_f = (va.dtype == WasmDType::Float32 && vb.dtype == WasmDType::Float32);
    if (va.shape == std::vector<std::size_t>{4, 4} && vb.shape == std::vector<std::size_t>{4, 4}) {
        if (single_f) {
            const auto a = view_as_const<float>(va);
            const auto b = view_as_const<float>(vb);
            WasmArray out = WasmArray::create<float>({4, 4});
            slimcv::lie::se3_compose(a.data(), b.data(), out.mut_ptr<float>());
            return out;
        }
        const auto a = view_as_const<double>(va);
        const auto b = view_as_const<double>(vb);
        WasmArray out = WasmArray::create<double>({4, 4});
        slimcv::lie::se3_compose(a.data(), b.data(), out.mut_ptr<double>());
        return out;
    }
    if (va.shape.size() == 3 && vb.shape == va.shape && va.shape[1] == 4 && va.shape[2] == 4) {
        const std::size_t batch = va.shape[0];
        if (va.n != batch * 16 || vb.n != batch * 16) {
            throw std::invalid_argument("Invalid batched SE(3) buffer size");
        }
        if (single_f) {
            const auto a = view_as_const<float>(va);
            const auto b = view_as_const<float>(vb);
            WasmArray out = WasmArray::create<float>(va.shape);
            for (std::size_t i = 0; i < batch; ++i) {
                slimcv::lie::se3_compose(a.data() + i * 16, b.data() + i * 16, out.mut_ptr<float>() + i * 16);
            }
            return out;
        }
        const auto a = view_as_const<double>(va);
        const auto b = view_as_const<double>(vb);
        WasmArray out = WasmArray::create<double>(va.shape);
        for (std::size_t i = 0; i < batch; ++i) {
            slimcv::lie::se3_compose(a.data() + i * 16, b.data() + i * 16, out.mut_ptr<double>() + i * 16);
        }
        return out;
    }
    throw std::invalid_argument("se3_compose expects (4, 4) or (N, 4, 4) arrays");
}

WasmArray linalg_quat_to_rot(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "q");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {4}, {3, 3}, 4, 9, [](const float* s, float* d) {
            slimcv::lie::quat_to_rot(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {4}, {3, 3}, 4, 9, [](const double* s, double* d) {
        slimcv::lie::quat_to_rot(s, d);
    });
}

WasmArray linalg_rot_to_quat(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_real(v, "R");
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1_typed<float>(v, {3, 3}, {4}, 9, 4, [](const float* s, float* d) {
            slimcv::lie::rot_to_quat(s, d);
        });
    }
    return lie_map_1_typed<double>(v, {3, 3}, {4}, 9, 4, [](const double* s, double* d) {
        slimcv::lie::rot_to_quat(s, d);
    });
}

WasmArray linalg_quat_slerp(std::uintptr_t q0_ptr, int q0_dt, const std::vector<double>& q0_sh,
                            std::uintptr_t q1_ptr, int q1_dt, const std::vector<double>& q1_sh,
                            double t) {
    const auto v0 = WasmInputView::from_wasm_heap(q0_ptr, q0_dt, q0_sh);
    const auto v1 = WasmInputView::from_wasm_heap(q1_ptr, q1_dt, q1_sh);
    require_real(v0, "q0");
    require_real(v1, "q1");
    const bool single_f = (v0.dtype == WasmDType::Float32 && v1.dtype == WasmDType::Float32);
    if (v0.shape == std::vector<std::size_t>{4} && v1.shape == std::vector<std::size_t>{4}) {
        if (single_f) {
            const auto q0 = view_as_const<float>(v0);
            const auto q1 = view_as_const<float>(v1);
            WasmArray out = WasmArray::create<float>({4});
            slimcv::lie::quat_slerp(q0.data(), q1.data(), static_cast<float>(t), out.mut_ptr<float>());
            return out;
        }
        const auto q0 = view_as_const<double>(v0);
        const auto q1 = view_as_const<double>(v1);
        WasmArray out = WasmArray::create<double>({4});
        slimcv::lie::quat_slerp(q0.data(), q1.data(), t, out.mut_ptr<double>());
        return out;
    }
    if (v0.shape.size() == 2 && v1.shape == v0.shape && v0.shape[1] == 4) {
        const std::size_t batch = v0.shape[0];
        if (v0.n != batch * 4 || v1.n != batch * 4) {
            throw std::invalid_argument("Invalid batched quaternion buffer size");
        }
        if (single_f) {
            const auto q0 = view_as_const<float>(v0);
            const auto q1 = view_as_const<float>(v1);
            WasmArray out = WasmArray::create<float>(v0.shape);
            for (std::size_t i = 0; i < batch; ++i) {
                slimcv::lie::quat_slerp(q0.data() + i * 4, q1.data() + i * 4, static_cast<float>(t), out.mut_ptr<float>() + i * 4);
            }
            return out;
        }
        const auto q0 = view_as_const<double>(v0);
        const auto q1 = view_as_const<double>(v1);
        WasmArray out = WasmArray::create<double>(v0.shape);
        for (std::size_t i = 0; i < batch; ++i) {
            slimcv::lie::quat_slerp(q0.data() + i * 4, q1.data() + i * 4, t, out.mut_ptr<double>() + i * 4);
        }
        return out;
    }
    throw std::invalid_argument("quat_slerp expects (4,) or (N, 4) arrays");
}

}  // namespace slimcv::wasm::linalg

EMSCRIPTEN_BINDINGS(slimcv_linalg) {
    using namespace emscripten;
    using namespace slimcv::wasm::linalg;

    function("linalg_solve", &linalg_solve);
    function("linalg_inv", &linalg_inv);
    function("linalg_pinv", &linalg_pinv);
    function("linalg_lu", &linalg_lu);
    function("linalg_cholesky", &linalg_cholesky);
    function("linalg_qr", &linalg_qr);
    function("linalg_svd", &linalg_svd);
    function("linalg_eigh", &linalg_eigh);
    function("linalg_lstsq", &linalg_lstsq);
    function("linalg_so3_exp", &linalg_so3_exp);
    function("linalg_so3_log", &linalg_so3_log);
    function("linalg_so3_left_jacobian", &linalg_so3_left_jacobian);
    function("linalg_se3_exp", &linalg_se3_exp);
    function("linalg_se3_log", &linalg_se3_log);
    function("linalg_se3_inverse", &linalg_se3_inverse);
    function("linalg_se3_compose", &linalg_se3_compose);
    function("linalg_quat_to_rot", &linalg_quat_to_rot);
    function("linalg_rot_to_quat", &linalg_rot_to_quat);
    function("linalg_quat_slerp", &linalg_quat_slerp);
}
