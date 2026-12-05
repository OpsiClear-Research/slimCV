#include "wasm_ndarray.hpp"
#include "execution.hpp"

#include "slimcv/downscale.hpp"
#include "slimcv/epipolar.hpp"
#include "slimcv/finite_radon.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/hough_circle.hpp"
#include "slimcv/hough_circle_peaks.hpp"
#include "slimcv/hough_ellipse.hpp"
#include "slimcv/hough_line.hpp"
#include "slimcv/hough_line_peaks.hpp"
#include "slimcv/integral.hpp"
#include "slimcv/integrate.hpp"
#include "slimcv/order_angles_golden_ratio.hpp"
#include "slimcv/piecewise_affine.hpp"
#include "slimcv/polynomial.hpp"
#include "slimcv/probabilistic_hough_line.hpp"
#include "slimcv/projective.hpp"
#include "slimcv/resize_local_mean.hpp"
#include "slimcv/thin_plate_spline.hpp"
#include "slimcv/tomography.hpp"
#include "slimcv/warp.hpp"

#include "resample_detail.hpp"
#include "resize_clip.hpp"
#include "resize_gaussian.hpp"
#include "resize_range.hpp"
#include "spline_detail.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::transform {

constexpr double kPi = 3.14159265358979323846;

struct TransformRadonResult {
    WasmArray sinogram;
    bool outside_circle = false;
};

struct Float64ReadView {
    ConstTypedView<double> view;
    std::vector<double> scaled;
    const double* data() const noexcept { return scaled.empty() ? view.data() : scaled.data(); }
    std::size_t size() const noexcept { return scaled.empty() ? view.size() : scaled.size(); }
};

Float64ReadView img_as_float64_view(const WasmInputView& view, bool preserve_range) {
    if (preserve_range || view.dtype == WasmDType::Float64 || view.dtype == WasmDType::Float32) {
        return {view_as_const<double>(view), {}};
    }
    auto out = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    if (view.dtype == WasmDType::Bool) {
        return {{}, std::move(out)};
    }
    double scale = 1.0;
    bool is_signed = false;
    switch (view.dtype) {
        case WasmDType::UInt8: scale = 1.0 / 255.0; break;
        case WasmDType::Int8: scale = 1.0 / 127.0; is_signed = true; break;
        case WasmDType::UInt16: scale = 1.0 / 65535.0; break;
        case WasmDType::Int16: scale = 1.0 / 32767.0; is_signed = true; break;
        case WasmDType::UInt32: scale = 1.0 / 4294967295.0; break;
        case WasmDType::Int32: scale = 1.0 / 2147483647.0; is_signed = true; break;
        case WasmDType::UInt64: scale = 1.0 / 18446744073709551615.0; break;
        case WasmDType::Int64: scale = 1.0 / 9223372036854775807.0; is_signed = true; break;
        default: break;
    }
    for (double& v : out) {
        v *= scale;
        if (is_signed && v < -1.0) v = -1.0;
    }
    return {{}, std::move(out)};
}

GaussianBorder parse_border(const std::string& mode) {
    if (mode == "constant") return GaussianBorder::constant;
    if (mode == "edge" || mode == "nearest") return GaussianBorder::nearest;
    if (mode == "symmetric") return GaussianBorder::mirror;
    if (mode == "reflect") return GaussianBorder::reflect;
    if (mode == "mirror") return GaussianBorder::mirror;
    if (mode == "wrap") return GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported border mode: " + mode);
}

// ---------- Geometric & Coordinate Transforms ----------

WasmArray projective_apply(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_shape_js,
    std::uintptr_t mat_ptr, int mat_dt, const std::vector<double>& mat_shape_js
) {
    const auto pts = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_shape_js);
    const auto mat = WasmInputView::from_wasm_heap(mat_ptr, mat_dt, mat_shape_js);
    if (pts.shape.size() != 2 || mat.shape.size() != 2 ||
        mat.shape[0] != mat.shape[1] || mat.shape[0] != pts.shape[1] + 1 ||
        pts.shape[1] < 1) {
        throw std::invalid_argument("projective_apply coordinate/matrix shape mismatch");
    }
    const std::size_t count = pts.shape[0];
    const std::size_t dims = pts.shape[1];
    auto p64 = view_as_const<double>(pts);
    auto m64 = view_as_const<double>(mat);
    WasmArray out = WasmArray::create<double>({count, dims});
    const std::ptrdiff_t p_row = static_cast<std::ptrdiff_t>(dims * sizeof(double));
    const std::ptrdiff_t p_col = static_cast<std::ptrdiff_t>(sizeof(double));
    const std::ptrdiff_t m_row = static_cast<std::ptrdiff_t>((dims + 1) * sizeof(double));
    const std::ptrdiff_t m_col = static_cast<std::ptrdiff_t>(sizeof(double));
    slimcv::projective_apply_into(p64.data(), p_row, p_col, m64.data(), m_row, m_col,
                                     out.mut_ptr<double>(), count, dims);
    return out;
}

WasmArray epipolar_lines(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_shape_js,
    std::uintptr_t mat_ptr, int mat_dt, const std::vector<double>& mat_shape_js
) {
    const auto pts = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_shape_js);
    const auto mat = WasmInputView::from_wasm_heap(mat_ptr, mat_dt, mat_shape_js);
    if (pts.shape.size() != 2 || pts.shape[1] != 2 ||
        mat.shape.size() != 2 || mat.shape[0] != 3 || mat.shape[1] != 3) {
        throw std::invalid_argument("epipolar_lines requires (N, 2) points and (3, 3) matrix");
    }
    auto p64 = view_as_const<double>(pts);
    auto m64 = view_as_const<double>(mat);
    WasmArray out = WasmArray::create<double>({pts.shape[0], 3});
    if (!slimcv::epipolar_lines(p64.data(), pts.shape[0], m64.data(), out.mut_ptr<double>())) {
        throw std::runtime_error("epipolar_lines encountered nonfinite values");
    }
    return out;
}

WasmArray epipolar_residuals(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_shape_js,
    std::uintptr_t mat_ptr, int mat_dt, const std::vector<double>& mat_shape_js
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto dst = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_shape_js);
    const auto mat = WasmInputView::from_wasm_heap(mat_ptr, mat_dt, mat_shape_js);
    if (src.shape.size() != 2 || src.shape[1] != 2 ||
        dst.shape != src.shape ||
        mat.shape.size() != 2 || mat.shape[0] != 3 || mat.shape[1] != 3) {
        throw std::invalid_argument("epipolar_residuals shape mismatch");
    }
    auto s64 = view_as_const<double>(src);
    auto d64 = view_as_const<double>(dst);
    auto m64 = view_as_const<double>(mat);
    WasmArray out = WasmArray::create<double>({src.shape[0]});
    if (!slimcv::epipolar_residuals(s64.data(), d64.data(), src.shape[0], m64.data(), out.mut_ptr<double>())) {
        throw std::runtime_error("epipolar_residuals encountered nonfinite values");
    }
    return out;
}

std::vector<WasmArray> epipolar_constraints(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_shape_js,
    int scaling_mode
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto dst = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_shape_js);
    if (src.shape.size() != 2 || src.shape[1] != 2 || dst.shape != src.shape || src.shape[0] < 8) {
        return {};
    }
    auto s64 = view_as_const<double>(src);
    auto d64 = view_as_const<double>(dst);
    WasmArray eq = WasmArray::create<double>({src.shape[0], 9});
    WasmArray smat = WasmArray::create<double>({3, 3});
    WasmArray dmat = WasmArray::create<double>({3, 3});
    const auto sc = scaling_mode == 1 ? EpipolarScaling::mean_radius
                  : scaling_mode == 2 ? EpipolarScaling::raw
                  : EpipolarScaling::rms;
    if (!slimcv::epipolar_constraints(s64.data(), d64.data(), src.shape[0], sc,
                                         eq.mut_ptr<double>(), smat.mut_ptr<double>(), dmat.mut_ptr<double>())) {
        return {};
    }
    std::vector<WasmArray> res;
    res.push_back(std::move(eq));
    res.push_back(std::move(smat));
    res.push_back(std::move(dmat));
    return res;
}

WasmArray epipolar_matrix(
    std::uintptr_t u_ptr, int u_dt, const std::vector<double>& u_shape_js,
    std::uintptr_t s_ptr, int s_dt, const std::vector<double>& s_shape_js,
    std::uintptr_t vt_ptr, int vt_dt, const std::vector<double>& vt_shape_js,
    std::uintptr_t sm_ptr, int sm_dt, const std::vector<double>& sm_shape_js,
    std::uintptr_t dm_ptr, int dm_dt, const std::vector<double>& dm_shape_js,
    bool essential
) {
    auto u = view_as_const<double>(WasmInputView::from_wasm_heap(u_ptr, u_dt, u_shape_js));
    auto s = view_as_const<double>(WasmInputView::from_wasm_heap(s_ptr, s_dt, s_shape_js));
    auto vt = view_as_const<double>(WasmInputView::from_wasm_heap(vt_ptr, vt_dt, vt_shape_js));
    auto sm = view_as_const<double>(WasmInputView::from_wasm_heap(sm_ptr, sm_dt, sm_shape_js));
    auto dm = view_as_const<double>(WasmInputView::from_wasm_heap(dm_ptr, dm_dt, dm_shape_js));
    WasmArray out = WasmArray::create<double>({3, 3});
    slimcv::epipolar_matrix(u.data(), s.data(), vt.data(), sm.data(), dm.data(), essential, out.mut_ptr<double>());
    return out;
}

WasmArray polynomial_apply(
    std::uintptr_t coords_ptr, int coords_dt, const std::vector<double>& coords_shape_js,
    std::uintptr_t params_ptr, int params_dt, const std::vector<double>& params_shape_js
) {
    const auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dt, coords_shape_js);
    const auto params = WasmInputView::from_wasm_heap(params_ptr, params_dt, params_shape_js);
    if (coords.shape.size() != 2 || coords.shape[1] != 2 ||
        params.shape.size() != 2 || params.shape[0] != 2) {
        throw std::invalid_argument("polynomial_apply requires (N, 2) coords and (2, K) params");
    }
    auto c64 = view_as_const<double>(coords);
    auto p64 = view_as_const<double>(params);
    WasmArray out = WasmArray::create<double>({coords.shape[0], 2});
    if (!slimcv::polynomial_apply(c64.data(), coords.shape[0], p64.data(), params.shape[1], out.mut_ptr<double>())) {
        throw std::runtime_error("polynomial_apply failed (order > 5 or nonfinite values)");
    }
    return out;
}

WasmArray polynomial_constraints(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_shape_js,
    unsigned order, bool has_weights,
    std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_shape_js
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto dst = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_shape_js);
    if (order > slimcv::polynomial_max_order ||
        src.shape.size() != 2 || src.shape[1] != 2 || dst.shape != src.shape) {
        return WasmArray();
    }
    const std::size_t count = src.shape[0];
    const std::size_t cols = (order + 1) * (order + 2) + 1;
    ConstTypedView<double> w64;
    const double* w_raw = nullptr;
    if (has_weights) {
        const auto wv = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_shape_js);
        if (wv.shape.size() != 1 || wv.shape[0] != count) {
            throw std::invalid_argument("polynomial_constraints weights length mismatch");
        }
        w64 = view_as_const<double>(wv);
        w_raw = w64.data();
    }
    auto s64 = view_as_const<double>(src);
    auto d64 = view_as_const<double>(dst);
    WasmArray eq = WasmArray::create<double>({2 * count, cols});
    if (!slimcv::polynomial_constraints(s64.data(), d64.data(), w_raw, count, order, eq.mut_ptr<double>())) {
        return WasmArray();
    }
    return eq;
}

std::vector<WasmArray> piecewise_affine_fit(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_shape_js
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto dst = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_shape_js);
    if (src.shape.size() != 2 || src.shape[1] != 2 || dst.shape != src.shape) {
        return {};
    }
    auto s64 = view_as_const<double>(src);
    auto d64 = view_as_const<double>(dst);
    PiecewiseAffineMesh mesh;
    if (!slimcv::piecewise_affine_fit(s64.data(), d64.data(), src.shape[0], mesh)) {
        return {};
    }
    const std::size_t m = mesh.simplices.size();
    WasmArray sim = WasmArray::create<std::int32_t>({m, 3});
    WasmArray tri = WasmArray::create<double>({m, 6});
    WasmArray mat = WasmArray::create<double>({m, 3, 3});
    auto* sim_p = sim.mut_ptr<std::int32_t>();
    auto* tri_p = tri.mut_ptr<double>();
    auto* mat_p = mat.mut_ptr<double>();
    for (std::size_t i = 0; i < m; ++i) {
        std::copy_n(mesh.simplices[i].data(), 3, sim_p + 3 * i);
        std::copy_n(mesh.triangles[i].data(), 6, tri_p + 6 * i);
        std::copy_n(mesh.matrices[i].data(), 9, mat_p + 9 * i);
    }
    std::vector<WasmArray> res;
    res.push_back(std::move(sim));
    res.push_back(std::move(tri));
    res.push_back(std::move(mat));
    return res;
}

WasmArray piecewise_affine_apply(
    std::uintptr_t tri_ptr, int tri_dt, const std::vector<double>& tri_shape_js,
    std::uintptr_t mat_ptr, int mat_dt, const std::vector<double>& mat_shape_js,
    std::uintptr_t coords_ptr, int coords_dt, const std::vector<double>& coords_shape_js
) {
    const auto tri = WasmInputView::from_wasm_heap(tri_ptr, tri_dt, tri_shape_js);
    const auto mat = WasmInputView::from_wasm_heap(mat_ptr, mat_dt, mat_shape_js);
    const auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dt, coords_shape_js);
    if (coords.shape.size() != 2 || coords.shape[1] != 2 ||
        tri.shape.size() != 2 || tri.shape[1] != 6 ||
        mat.shape.size() != 3 || mat.shape[0] != tri.shape[0] || mat.shape[1] != 3 || mat.shape[2] != 3) {
        throw std::invalid_argument("piecewise_affine_apply shape mismatch");
    }
    const std::size_t m = tri.shape[0];
    const std::size_t n = coords.shape[0];
    auto tri64 = view_as_const<double>(tri);
    auto mat64 = view_as_const<double>(mat);
    auto c64 = view_as_const<double>(coords);
    std::vector<PiecewiseTriangle> tris(m);
    std::vector<PiecewiseMatrix> mats(m);
    for (std::size_t i = 0; i < m; ++i) {
        std::copy_n(tri64.data() + 6 * i, 6, tris[i].data());
        std::copy_n(mat64.data() + 9 * i, 9, mats[i].data());
    }
    WasmArray out = WasmArray::create<double>({n, 2});
    if (!slimcv::piecewise_affine_apply(tris.data(), mats.data(), m, c64.data(), n, out.mut_ptr<double>())) {
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < n; ++i) {
            const double x = c64[2 * i];
            const double y = c64[2 * i + 1];
            bool found = false;
            for (std::size_t s = 0; s < m; ++s) {
                const auto& t = tris[s];
                const double dx = x - t[4];
                const double dy = y - t[5];
                const double b0 = t[0] * dx + t[1] * dy;
                const double b1 = t[2] * dx + t[3] * dy;
                const double b2 = 1.0 - b0 - b1;
                if (b0 >= -1e-12 && b1 >= -1e-12 && b2 >= -1e-12) {
                    const auto& pm = mats[s];
                    dst[2 * i] = pm[0] * x + pm[1] * y + pm[2];
                    dst[2 * i + 1] = pm[3] * x + pm[4] * y + pm[5];
                    found = true;
                    break;
                }
            }
            if (!found) {
                dst[2 * i] = std::numeric_limits<double>::quiet_NaN();
                dst[2 * i + 1] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    return out;
}

bool solve_linear_system(std::vector<double>& a, std::vector<double>& b, std::size_t n, std::size_t rhs_cols) {
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t pivot = i;
        double max_val = std::abs(a[i * n + i]);
        for (std::size_t r = i + 1; r < n; ++r) {
            const double v = std::abs(a[r * n + i]);
            if (v > max_val) {
                max_val = v;
                pivot = r;
            }
        }
        if (max_val < 1e-14 || !std::isfinite(max_val)) return false;
        if (pivot != i) {
            for (std::size_t c = i; c < n; ++c) std::swap(a[i * n + c], a[pivot * n + c]);
            for (std::size_t c = 0; c < rhs_cols; ++c) std::swap(b[i * rhs_cols + c], b[pivot * rhs_cols + c]);
        }
        const double diag = a[i * n + i];
        for (std::size_t r = i + 1; r < n; ++r) {
            const double factor = a[r * n + i] / diag;
            a[r * n + i] = 0.0;
            for (std::size_t c = i + 1; c < n; ++c) a[r * n + c] -= factor * a[i * n + c];
            for (std::size_t c = 0; c < rhs_cols; ++c) b[r * rhs_cols + c] -= factor * b[i * rhs_cols + c];
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        const double diag = a[i * n + i];
        for (std::size_t c = 0; c < rhs_cols; ++c) {
            double sum = b[i * rhs_cols + c];
            for (std::size_t k = i + 1; k < n; ++k) sum -= a[i * n + k] * b[k * rhs_cols + c];
            b[i * rhs_cols + c] = sum / diag;
        }
    }
    return true;
}

WasmArray thin_plate_spline_fit(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_shape_js
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto dst = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_shape_js);
    if (src.shape.size() != 2 || src.shape[1] != 2 || dst.shape != src.shape || src.shape[0] < 3) {
        return WasmArray();
    }
    const std::size_t n = src.shape[0];
    auto s64 = view_as_const<double>(src);
    auto d64 = view_as_const<double>(dst);
    std::vector<double> weights;
    if (slimcv::thin_plate_spline_fit(s64.data(), d64.data(), n, weights)) {
        return WasmArray::from_vector(weights, {n + 3, 2});
    }
    // General fallback for >128 controls
    if (n > slimcv::thin_plate_spline_max_controls) {
        const std::size_t m = n + 3;
        std::vector<double> L(m * m, 0.0);
        std::vector<double> rhs(m * 2, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                const double dx = s64[2 * i] - s64[2 * j];
                const double dy = s64[2 * i + 1] - s64[2 * j + 1];
                const double r2 = dx * dx + dy * dy;
                L[i * m + j] = r2 == 0.0 ? 0.0 : r2 * std::log(r2 + 1e-8);
            }
            L[i * m + n] = 1.0;
            L[i * m + n + 1] = s64[2 * i];
            L[i * m + n + 2] = s64[2 * i + 1];
            L[n * m + i] = 1.0;
            L[(n + 1) * m + i] = s64[2 * i];
            L[(n + 2) * m + i] = s64[2 * i + 1];
            rhs[2 * i] = d64[2 * i];
            rhs[2 * i + 1] = d64[2 * i + 1];
        }
        if (solve_linear_system(L, rhs, m, 2)) {
            return WasmArray::from_vector(rhs, {m, 2});
        }
    }
    return WasmArray();
}

WasmArray thin_plate_spline_apply(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_shape_js,
    std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_shape_js,
    std::uintptr_t coords_ptr, int coords_dt, const std::vector<double>& coords_shape_js
) {
    const auto src = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_shape_js);
    const auto w = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_shape_js);
    const auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dt, coords_shape_js);
    if (src.shape.size() != 2 || src.shape[1] != 2 ||
        w.shape.size() != 2 || w.shape[1] != 2 || w.shape[0] != src.shape[0] + 3 ||
        coords.shape.size() != 2 || coords.shape[1] != 2) {
        throw std::invalid_argument("thin_plate_spline_apply shape mismatch");
    }
    auto s64 = view_as_const<double>(src);
    auto w64 = view_as_const<double>(w);
    auto c64 = view_as_const<double>(coords);
    const std::size_t n = src.shape[0];
    const std::size_t m = coords.shape[0];
    WasmArray out = WasmArray::create<double>({m, 2});
    if (!slimcv::thin_plate_spline_apply(s64.data(), w64.data(), n, c64.data(), m, out.mut_ptr<double>())) {
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < m; ++i) {
            const double x = c64[2 * i];
            const double y = c64[2 * i + 1];
            double ox = w64[2 * n] + w64[2 * (n + 1)] * x + w64[2 * (n + 2)] * y;
            double oy = w64[2 * n + 1] + w64[2 * (n + 1) + 1] * x + w64[2 * (n + 2) + 1] * y;
            for (std::size_t j = 0; j < n; ++j) {
                const double dx = x - s64[2 * j];
                const double dy = y - s64[2 * j + 1];
                const double r2 = dx * dx + dy * dy;
                const double k = r2 == 0.0 ? 0.0 : r2 * std::log(r2 + 1e-8);
                ox += k * w64[2 * j];
                oy += k * w64[2 * j + 1];
            }
            dst[2 * i] = ox;
            dst[2 * i + 1] = oy;
        }
    }
    return out;
}

// ---------- Warp / Map Coordinates / Polar / Swirl ----------

double extend_coord(double x, std::ptrdiff_t n, GaussianBorder border) {
    if (x >= 0.0 && x <= static_cast<double>(n - 1)) return x;
    if (n <= 1) return border == GaussianBorder::constant ? x : 0.0;
    switch (border) {
        case GaussianBorder::constant: return x;
        case GaussianBorder::nearest: return std::clamp(x, 0.0, static_cast<double>(n - 1));
        case GaussianBorder::mirror: {
            const double period = static_cast<double>(2 * n - 2);
            const double offset = std::abs(std::fmod(x, period));
            return offset < static_cast<double>(n) ? offset : period - offset;
        }
        case GaussianBorder::reflect: {
            const double period = static_cast<double>(2 * n);
            if (x < 0.0) {
                if (x < -period) x = std::fmod(x, period);
                if (x < -static_cast<double>(n)) return x + period;
                return (x > -1e-15 ? 1e-15 : -x) - 1.0;
            }
            x = std::fmod(x, period);
            return x >= static_cast<double>(n) ? period - x - 1.0 : x;
        }
        case GaussianBorder::wrap: {
            if (x < 0.0) {
                return x + static_cast<double>(n * (static_cast<std::ptrdiff_t>((-1.0 - x) / static_cast<double>(n)) + 1));
            }
            return std::fmod(x, static_cast<double>(n));
        }
    }
    return x;
}

std::ptrdiff_t tap_coord(std::ptrdiff_t idx, std::ptrdiff_t len, GaussianBorder border) {
    if (idx >= 0 && idx < len) return idx;
    if (len <= 1) return border == GaussianBorder::constant ? -1 : 0;
    switch (border) {
        case GaussianBorder::constant: return -1;
        case GaussianBorder::nearest: return idx < 0 ? 0 : len - 1;
        case GaussianBorder::mirror: {
            const std::ptrdiff_t period = 2 * (len - 1);
            const std::ptrdiff_t off = std::abs(idx % period);
            return off < len ? off : period - off;
        }
        case GaussianBorder::reflect: {
            const std::ptrdiff_t period = 2 * len;
            std::ptrdiff_t off = idx % period;
            if (off < 0) off += period;
            return off < len ? off : period - 1 - off;
        }
        case GaussianBorder::wrap: {
            std::ptrdiff_t off = idx % len;
            return off < 0 ? off + len : off;
        }
    }
    return -1;
}

void map_coordinates_2d(
    const double* img, std::size_t in_h, std::size_t in_w, std::size_t channels,
    const double* row_coords, const double* col_coords, std::size_t out_n,
    int order, GaussianBorder border, double cval, double* dst
) {
    const std::size_t taps = static_cast<std::size_t>(order + 1);
    std::vector<double> coeffs(in_h * in_w);
    std::vector<double> plane(in_h * in_w);
    const std::vector<std::size_t> shape{in_h, in_w};

    for (std::size_t c = 0; c < channels; ++c) {
        for (std::size_t i = 0; i < in_h * in_w; ++i) {
            plane[i] = img[i * channels + c];
        }
        if (order >= 2) {
            slimcv::detail::spline_filter_into(plane.data(), coeffs.data(), shape, order, border, false, true);
        } else {
            std::copy(plane.begin(), plane.end(), coeffs.begin());
        }
        for (std::size_t p = 0; p < out_n; ++p) {
            double ry = row_coords[p];
            double cx = col_coords[p];
            if (!std::isfinite(ry) || !std::isfinite(cx)) {
                dst[p * channels + c] = cval;
                continue;
            }
            if (border == GaussianBorder::constant &&
                (ry < 0.0 || ry > static_cast<double>(in_h - 1) ||
                 cx < 0.0 || cx > static_cast<double>(in_w - 1))) {
                dst[p * channels + c] = cval;
                continue;
            }
            const double ey = extend_coord(ry, static_cast<std::ptrdiff_t>(in_h), border);
            const double ex = extend_coord(cx, static_cast<std::ptrdiff_t>(in_w), border);
            const auto wy = slimcv::detail::spline_weights(ey, order);
            const auto wx = slimcv::detail::spline_weights(ex, order);
            const std::ptrdiff_t sy = static_cast<std::ptrdiff_t>(std::floor(ey + (order & 1 ? 0.0 : 0.5))) - order / 2;
            const std::ptrdiff_t sx = static_cast<std::ptrdiff_t>(std::floor(ex + (order & 1 ? 0.0 : 0.5))) - order / 2;
            double acc = 0.0;
            for (std::size_t ty = 0; ty < taps; ++ty) {
                const std::ptrdiff_t iy = tap_coord(sy + static_cast<std::ptrdiff_t>(ty), static_cast<std::ptrdiff_t>(in_h), border);
                double row_sum = 0.0;
                for (std::size_t tx = 0; tx < taps; ++tx) {
                    const std::ptrdiff_t ix = tap_coord(sx + static_cast<std::ptrdiff_t>(tx), static_cast<std::ptrdiff_t>(in_w), border);
                    const double v = (iy < 0 || ix < 0) ? cval : coeffs[static_cast<std::size_t>(iy) * in_w + static_cast<std::size_t>(ix)];
                    row_sum += wx[tx] * v;
                }
                acc += wy[ty] * row_sum;
            }
            dst[p * channels + c] = acc;
        }
    }
}

void clip_to_input_range(const double* src, std::size_t src_n, double* dst, std::size_t dst_n,
                         const std::string& mode, double cval) {
    if (src_n == 0 || dst_n == 0) return;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < src_n; ++i) {
        if (!std::isnan(src[i])) {
            if (src[i] < lo) lo = src[i];
            if (src[i] > hi) hi = src[i];
        }
    }
    if (mode == "constant") {
        if (cval < lo) lo = cval;
        if (cval > hi) hi = cval;
    }
    if (lo <= hi) {
        for (std::size_t i = 0; i < dst_n; ++i) {
            if (dst[i] < lo) dst[i] = lo;
            else if (dst[i] > hi) dst[i] = hi;
        }
    }
}

WasmArray warp_sample(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::size_t out_rows, std::size_t out_cols, int mapping,
    const std::vector<double>& params_js, int order, const std::string& mode,
    double cval, bool clip, bool preserve_range
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (img.shape.size() != 2 && img.shape.size() != 3) {
        throw std::invalid_argument("warp requires 2D or 3D image");
    }
    const std::size_t in_h = img.shape[0], in_w = img.shape[1];
    const std::size_t ch = img.shape.size() == 3 ? img.shape[2] : 1;
    std::vector<std::size_t> out_shape = img.shape.size() == 3
        ? std::vector<std::size_t>{out_rows, out_cols, ch}
        : std::vector<std::size_t>{out_rows, out_cols};
    const GaussianBorder border = parse_border(mode);

    WarpMap wmap{};
    wmap.kind = static_cast<WarpMapping>(mapping);
    for (std::size_t i = 0; i < std::min<std::size_t>(9, params_js.size()); ++i) {
        wmap.params[i] = params_js[i];
    }

    const bool fast_dtype =
        img.dtype == WasmDType::Float64 ||
        img.dtype == WasmDType::Float32 ||
        img.dtype == WasmDType::UInt8 ||
        (img.dtype == WasmDType::Bool && order == 0);
    const bool fast_order = order >= 0 && order <= 3 &&
        (ch == 1 || order <= 1 || (mapping == 0 && order == 3));

    if (fast_dtype && fast_order) {
        const WarpShape src_sh{in_h, in_w, ch};
        const WarpShape dst_sh{out_rows, out_cols, ch};
        const WarpOptions wopt{order, border, cval, clip, preserve_range, false, true};
        const PixelType ptype = to_pixel_type(img.dtype);
        const WasmDType out_dt = (img.dtype == WasmDType::UInt8 && order != 0) ? WasmDType::Float64 : img.dtype;
        WasmArray out(out_dt, out_shape);
        if (slimcv::warp_into(img.ptr, out.bytes.data(), ptype, src_sh, dst_sh, wmap, wopt)) {
            return out;
        }
    }

    // General float64 fallback for arbitrary dtypes / orders 0..5
    auto f64 = img_as_float64_view(img, preserve_range);
    const std::size_t out_n = out_rows * out_cols;
    std::vector<double> r_coords(out_n);
    std::vector<double> c_coords(out_n);
    for (std::size_t r = 0; r < out_rows; ++r) {
        for (std::size_t c = 0; c < out_cols; ++c) {
            const std::size_t idx = r * out_cols + c;
            const double x = static_cast<double>(c);
            const double y = static_cast<double>(r);
            if (mapping == 0) {
                const auto& p = wmap.params;
                const double z = p[6] * x + p[7] * y + p[8];
                c_coords[idx] = (p[0] * x + p[1] * y + p[2]) / z;
                r_coords[idx] = (p[3] * x + p[4] * y + p[5]) / z;
            } else if (mapping == 1) {
                const double cx = wmap.params[0], cy = wmap.params[1];
                const double rot = wmap.params[2], str = wmap.params[3], dec = wmap.params[4];
                const double dx = x - cx, dy = y - cy;
                const double rad = std::hypot(dx, dy);
                const double theta = std::atan2(dy, dx) + rot + str * std::exp(-rad / dec);
                c_coords[idx] = cx + rad * std::cos(theta);
                r_coords[idx] = cy + rad * std::sin(theta);
            } else {
                const double cx = wmap.params[0], cy = wmap.params[1];
                const double ka = wmap.params[2], kr = wmap.params[3];
                const double angle = y / ka;
                const double rad = (mapping == 2) ? (x / kr) : std::exp(x / kr);
                c_coords[idx] = cx + rad * std::cos(angle);
                r_coords[idx] = cy + rad * std::sin(angle);
            }
        }
    }

    WasmArray out = WasmArray::create<double>(out_shape);
    map_coordinates_2d(f64.data(), in_h, in_w, ch, r_coords.data(), c_coords.data(), out_n,
                       order, border, cval, out.mut_ptr<double>());
    if (clip) {
        clip_to_input_range(f64.data(), f64.size(), out.mut_ptr<double>(), out_n * ch, mode, cval);
    }
    return out;
}

WasmArray warp_map_coords(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t coords_ptr, int coords_dt, const std::vector<double>& coords_shape_js,
    int order, const std::string& mode, double cval, bool clip, bool preserve_range
) {
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dt, coords_shape_js);
    if (img.shape.size() != 2 && img.shape.size() != 3) {
        throw std::invalid_argument("warp_map_coords expects 2D or 3D image");
    }
    if (coords.shape.size() < 3 || coords.shape[0] < 2) {
        throw std::invalid_argument("warp_map_coords expects coordinate array of shape (2|3, H, W[, C])");
    }
    const std::size_t in_h = img.shape[0], in_w = img.shape[1];
    const std::size_t ch = img.shape.size() == 3 ? img.shape[2] : 1;
    const std::size_t out_h = coords.shape[1], out_w = coords.shape[2];
    const std::size_t out_n = out_h * out_w;
    auto c64 = view_as_const<double>(coords);
    auto f64 = img_as_float64_view(img, preserve_range);
    const GaussianBorder border = parse_border(mode);

    std::vector<double> r_coords(out_n);
    std::vector<double> col_coords(out_n);
    if (coords.shape.size() == 3) {
        std::copy_n(c64.data(), out_n, r_coords.data());
        std::copy_n(c64.data() + out_n, out_n, col_coords.data());
    } else {
        const std::size_t c_ch = coords.shape[3];
        const std::size_t plane_n = out_n * c_ch;
        for (std::size_t i = 0; i < out_n; ++i) {
            r_coords[i] = c64[i * c_ch];
            col_coords[i] = c64[plane_n + i * c_ch];
        }
    }

    std::vector<std::size_t> out_shape = img.shape.size() == 3
        ? std::vector<std::size_t>{out_h, out_w, ch}
        : std::vector<std::size_t>{out_h, out_w};
    WasmArray out = WasmArray::create<double>(out_shape);
    map_coordinates_2d(f64.data(), in_h, in_w, ch, r_coords.data(), col_coords.data(), out_n,
                       order, border, cval, out.mut_ptr<double>());
    if (clip) {
        clip_to_input_range(f64.data(), f64.size(), out.mut_ptr<double>(), out_n * ch, mode, cval);
    }
    return out;
}

WasmArray warp_coords(const std::vector<double>& shape_js, const std::vector<double>& matrix_js, bool use_float32) {
    const auto shape = cast_shape(shape_js);
    if ((shape.size() != 2 && shape.size() != 3) || matrix_js.size() != 9) {
        throw std::invalid_argument("warp_coords requires 2D/3D shape and 3x3 matrix");
    }
    const bool color = shape.size() == 3;
    const WarpShape ws{shape[0], shape[1], color ? shape[2] : 1};
    WarpMap map{WarpMapping::matrix, {}};
    std::copy_n(matrix_js.data(), 9, map.params.data());
    std::vector<std::size_t> out_shape = color
        ? std::vector<std::size_t>{3, shape[0], shape[1], shape[2]}
        : std::vector<std::size_t>{2, shape[0], shape[1]};
    if (use_float32) {
        WasmArray out = WasmArray::create<float>(out_shape);
        if (!slimcv::warp_coords_into(out.mut_ptr<float>(), ws, color, map)) {
            throw std::runtime_error("warp_coords failed");
        }
        return out;
    }
    WasmArray out = WasmArray::create<double>(out_shape);
    if (!slimcv::warp_coords_into(out.mut_ptr<double>(), ws, color, map)) {
        throw std::runtime_error("warp_coords failed");
    }
    return out;
}

// ---------- Resize / Downscale / Gaussian Smooth ----------

std::vector<double> gaussian_kernel_1d(double sigma) {
    const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(4.0 * sigma + 0.5);
    std::vector<double> k(static_cast<std::size_t>(2 * radius + 1));
    const double inv = -0.5 / (sigma * sigma);
    double sum = 0.0;
    for (std::ptrdiff_t x = -radius; x <= radius; ++x) {
        const double v = std::exp(inv * static_cast<double>(x * x));
        k[static_cast<std::size_t>(x + radius)] = v;
        sum += v;
    }
    for (double& v : k) v /= sum;
    return k;
}

inline double zoom_map_coordinate(double coordinate, std::ptrdiff_t length, GaussianBorder border) {
    if (border == GaussianBorder::constant) return coordinate;
    if (length <= 1) return 0.0;
    if (coordinate < 0.0) {
        switch (border) {
            case GaussianBorder::mirror: {
                const auto period = 2 * length - 2;
                coordinate = period * std::ptrdiff_t(-coordinate / period) + coordinate;
                return coordinate <= 1 - length ? coordinate + period : -coordinate;
            }
            case GaussianBorder::reflect: {
                const auto period = 2 * length;
                if (coordinate < -period) {
                    coordinate = period * std::ptrdiff_t(-coordinate / period) + coordinate;
                }
                return coordinate < -length ? coordinate + period : (coordinate > -1e-15 ? 1e-15 : -coordinate) - 1.0;
            }
            case GaussianBorder::wrap:
                return coordinate + length * (std::ptrdiff_t((-1.0 - coordinate) / length) + 1);
            case GaussianBorder::nearest:
                return 0.0;
            default:
                break;
        }
    } else if (coordinate > static_cast<double>(length - 1)) {
        switch (border) {
            case GaussianBorder::mirror: {
                const auto period = 2 * length - 2;
                coordinate -= period * std::ptrdiff_t(coordinate / period);
                return coordinate >= length ? period - coordinate : coordinate;
            }
            case GaussianBorder::reflect: {
                const auto period = 2 * length;
                coordinate -= period * std::ptrdiff_t(coordinate / period);
                return coordinate >= length ? period - coordinate - 1.0 : coordinate;
            }
            case GaussianBorder::wrap:
                return coordinate - length * std::ptrdiff_t(coordinate / length);
            case GaussianBorder::nearest:
                return static_cast<double>(length - 1);
            default:
                break;
        }
    }
    return coordinate;
}

#ifdef __wasm_simd128__
struct ResizeWasmLinearTap {
    std::ptrdiff_t lower;
    std::ptrdiff_t upper;
    double fraction;
};

static std::vector<ResizeWasmLinearTap> resize_wasm_linear_axis(
    std::size_t input_size, std::size_t output_size, GaussianBorder border
) {
    const auto length = static_cast<std::ptrdiff_t>(input_size);
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    std::vector<ResizeWasmLinearTap> taps(output_size);
    for (std::size_t i = 0; i < output_size; ++i) {
        double coordinate = (static_cast<double>(i) + 0.5) * scale - 0.5;
        if (border != GaussianBorder::constant && border != GaussianBorder::nearest) {
            coordinate = zoom_map_coordinate(coordinate, length, border);
        }
        const double lower_d = std::floor(coordinate);
        const auto idx0 = static_cast<std::ptrdiff_t>(lower_d);
        const std::ptrdiff_t idx1 = idx0 + 1;
        std::ptrdiff_t off0;
        std::ptrdiff_t off1;
        if (border == GaussianBorder::constant) {
            off0 = (idx0 < 0 || idx0 >= length) ? -1 : idx0;
            off1 = (idx1 < 0 || idx1 >= length) ? -1 : idx1;
        } else {
            off0 = static_cast<std::ptrdiff_t>(zoom_map_coordinate(static_cast<double>(idx0), length, border));
            off1 = static_cast<std::ptrdiff_t>(zoom_map_coordinate(static_cast<double>(idx1), length, border));
        }
        taps[i] = {off0, off1, coordinate - lower_d};
    }
    return taps;
}

template <class T>
static void resize_wasm_linear_row(
    const T* input, double* output, const std::vector<ResizeWasmLinearTap>& taps,
    double cval, bool constant_border
) {
    std::size_t x = 0;
    if (!constant_border) {
        const v128_t one = wasm_f64x2_splat(1.0);
        for (; taps.size() - x >= 2; x += 2) {
            const auto& a = taps[x];
            const auto& b = taps[x + 1];
            const v128_t lower = wasm_f64x2_make(input[a.lower], input[b.lower]);
            const v128_t upper = wasm_f64x2_make(input[a.upper], input[b.upper]);
            const v128_t fraction = wasm_f64x2_make(a.fraction, b.fraction);
            const v128_t value = wasm_f64x2_add(
                wasm_f64x2_mul(lower, wasm_f64x2_sub(one, fraction)),
                wasm_f64x2_mul(upper, fraction)
            );
            wasm_v128_store(output + x, value);
        }
    }

    for (; x < taps.size(); ++x) {
        const auto& tap = taps[x];
        const double lower = tap.lower < 0 ? cval : static_cast<double>(input[tap.lower]);
        const double upper = tap.upper < 0 ? cval : static_cast<double>(input[tap.upper]);
        output[x] = lower * (1.0 - tap.fraction) + upper * tap.fraction;
    }
}

template <class T>
static void resize_wasm_linear_2d(
    const T* input, T* output, std::size_t in_h, std::size_t in_w,
    std::size_t out_h, std::size_t out_w, GaussianBorder border, double cval
) {
    const auto x_taps = resize_wasm_linear_axis(in_w, out_w, border);
    const auto y_taps = resize_wasm_linear_axis(in_h, out_h, border);
    const bool constant_border = border == GaussianBorder::constant;
    const int workers = static_cast<int>(std::min(
        out_h, static_cast<std::size_t>(slimcv::detail::active_workers(out_h * out_w))
    ));
    std::vector<double> workspace(static_cast<std::size_t>(workers) * 2 * out_w);

    detail::partition(out_h, workers,
        [&](std::size_t begin, std::size_t end, std::size_t worker) {
            double* const cache = workspace.data() + worker * 2 * out_w;
            std::ptrdiff_t cached_rows[2] = {-2, -2};
            const auto load_row = [&](std::ptrdiff_t row, int slot) -> const double* {
                double* const buffer = cache + slot * out_w;
                if (cached_rows[slot] != row) {
                    if (row < 0) {
                        std::fill_n(buffer, out_w, cval);
                    } else {
                        resize_wasm_linear_row(
                            input + static_cast<std::size_t>(row) * in_w, buffer,
                            x_taps, cval, constant_border
                        );
                    }
                    cached_rows[slot] = row;
                }
                return buffer;
            };

            for (std::size_t y = begin; y < end; ++y) {
                const auto& tap = y_taps[y];
                const int lower_slot =
                    cached_rows[1] == tap.lower ||
                    (cached_rows[0] != tap.lower && cached_rows[0] == tap.upper) ? 1 : 0;
                const double* const lower = load_row(tap.lower, lower_slot);
                const double* const upper =
                    tap.lower == tap.upper ? lower : load_row(tap.upper, 1 - lower_slot);
                T* const row = output + y * out_w;
                const v128_t lower_weight = wasm_f64x2_splat(1.0 - tap.fraction);
                const v128_t upper_weight = wasm_f64x2_splat(tap.fraction);

                std::size_t x = 0;
                for (; out_w - x >= 2; x += 2) {
                    const v128_t value = wasm_f64x2_add(
                        wasm_f64x2_mul(wasm_v128_load(lower + x), lower_weight),
                        wasm_f64x2_mul(wasm_v128_load(upper + x), upper_weight)
                    );
                    if constexpr (std::is_same_v<T, double>) {
                        wasm_v128_store(row + x, value);
                    } else {
                        const v128_t packed = wasm_f32x4_demote_f64x2_zero(value);
                        wasm_v128_store64_lane(row + x, packed, 0);
                    }
                }
                for (; x < out_w; ++x) {
                    row[x] = static_cast<T>(
                        lower[x] * (1.0 - tap.fraction) + upper[x] * tap.fraction
                    );
                }
            }
        });
}

template <class T>
static bool resize_wasm_clip_simd128(
    const T* input, std::size_t input_count, T* output, std::size_t output_count,
    bool constant_border, double cval
) {
    constexpr bool is_double = std::is_same_v<T, double>;
    constexpr std::size_t lanes = is_double ? 2 : 4;
    if (std::isnan(input[0])) return false;

    const auto splat = [](T value) -> v128_t {
        if constexpr (is_double) {
            return wasm_f64x2_splat(value);
        } else {
            return wasm_f32x4_splat(value);
        }
    };

    v128_t minimum = splat(input[0]);
    v128_t maximum = minimum;
    std::size_t i = 0;
    for (; input_count - i >= lanes; i += lanes) {
        const v128_t values = wasm_v128_load(input + i);
        if constexpr (is_double) {
            if (wasm_v128_any_true(wasm_f64x2_ne(values, values))) return false;
            minimum = wasm_f64x2_min(minimum, values);
            maximum = wasm_f64x2_max(maximum, values);
        } else {
            if (wasm_v128_any_true(wasm_f32x4_ne(values, values))) return false;
            minimum = wasm_f32x4_min(minimum, values);
            maximum = wasm_f32x4_max(maximum, values);
        }
    }

    T lower_lanes[lanes], upper_lanes[lanes];
    wasm_v128_store(lower_lanes, minimum);
    wasm_v128_store(upper_lanes, maximum);
    T lower = *std::min_element(lower_lanes, lower_lanes + lanes);
    T upper = *std::max_element(upper_lanes, upper_lanes + lanes);
    for (; i < input_count; ++i) {
        if (std::isnan(input[i])) return false;
        lower = std::min(lower, input[i]);
        upper = std::max(upper, input[i]);
    }
    if (constant_border) {
        const T fill = static_cast<T>(cval);
        lower = std::min(lower, fill);
        upper = std::max(upper, fill);
    }

    const v128_t lower_bound = splat(lower);
    const v128_t upper_bound = splat(upper);
    i = 0;
    for (; output_count - i >= lanes; i += lanes) {
        const v128_t values = wasm_v128_load(output + i);
        v128_t below, above;
        if constexpr (is_double) {
            below = wasm_f64x2_lt(values, lower_bound);
            above = wasm_f64x2_gt(values, upper_bound);
        } else {
            below = wasm_f32x4_lt(values, lower_bound);
            above = wasm_f32x4_gt(values, upper_bound);
        }
        const v128_t raised = wasm_v128_bitselect(lower_bound, values, below);
        wasm_v128_store(output + i, wasm_v128_bitselect(upper_bound, raised, above));
    }
    for (; i < output_count; ++i) {
        if (output[i] < lower) output[i] = lower;
        else if (output[i] > upper) output[i] = upper;
    }
    return true;
}
#endif

WasmArray resize(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& out_shape_js, int order, const std::string& mode,
    double cval, bool clip, bool preserve_range, bool anti_aliasing,
    const std::vector<double>& aa_sigmas_js
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    auto in_shape = view.shape;
    auto target_shape = cast_shape(out_shape_js);
    if (target_shape.size() > in_shape.size()) {
        in_shape.resize(target_shape.size(), 1);
    } else if (target_shape.size() + 1 == in_shape.size()) {
        target_shape.push_back(in_shape.back());
    } else if (target_shape.size() < in_shape.size()) {
        throw std::invalid_argument("output_shape length cannot be smaller than image ndim");
    }
    if (order < 0 || order > 5) {
        throw std::invalid_argument("Spline interpolation order must be in [0, 5]");
    }
    if (view.dtype == WasmDType::Bool && order != 0) {
        throw std::invalid_argument("Boolean image resize requires order=0");
    }
    const GaussianBorder border = parse_border(mode);
    const std::size_t ndim = in_shape.size();

    WasmDType work_dt = view.dtype;
    Float64ReadView f64_view;
    const void* work_ptr = view.ptr;

    if (order > 0 && view.dtype != WasmDType::Float32 && view.dtype != WasmDType::Float64) {
        f64_view = img_as_float64_view(view, preserve_range);
        work_dt = WasmDType::Float64;
        work_ptr = f64_view.data();
    }
    const PixelType work_pt = to_pixel_type(work_dt);

    std::vector<std::uint8_t> filtered_buf;
    const void* filtered_ptr = work_ptr;
    if (anti_aliasing) {
        std::vector<GaussianPass> passes;
        for (std::size_t ax = 0; ax < ndim; ++ax) {
            const double factor = static_cast<double>(in_shape[ax]) / static_cast<double>(target_shape[ax]);
            const double sig = ax < aa_sigmas_js.size() ? aa_sigmas_js[ax] : std::max(0.0, (factor - 1.0) / 2.0);
            if (sig > 1e-15) {
                GaussianPass p;
                p.axis = ax;
                p.border = border;
                p.cval = cval;
                p.weights = gaussian_kernel_1d(sig);
                passes.push_back(std::move(p));
            }
        }
        if (!passes.empty()) {
            filtered_buf.resize(view.n * dtype_size(work_dt));
            slimcv::detail::gaussian_raw_into(work_ptr, filtered_buf.data(), work_pt, in_shape, passes);
            filtered_ptr = filtered_buf.data();
        }
    }

    WasmArray out(work_dt, target_shape);
    const bool identity = (in_shape == target_shape);
    const bool should_clip = clip && view.n > 0 && out.numel() > 0;
    bool used_linear_simd = false;
#ifdef __wasm_simd128__
    const bool linear_shape = ndim == 2 || (ndim == 3 && in_shape[2] == 1 && target_shape[2] == 1);
    const bool linear_dtype = work_dt == WasmDType::Float32 || work_dt == WasmDType::Float64;
    if (order == 1 && linear_shape && linear_dtype && view.n > 0 && out.numel() > 0 &&
        (identity || border != GaussianBorder::constant || std::isfinite(cval))) {
        if (identity) {
            std::memcpy(out.bytes.data(), filtered_ptr, view.n * dtype_size(work_dt));
        } else if (work_dt == WasmDType::Float64) {
            resize_wasm_linear_2d(
                static_cast<const double*>(filtered_ptr),
                reinterpret_cast<double*>(out.bytes.data()),
                in_shape[0], in_shape[1], target_shape[0], target_shape[1], border, cval
            );
        } else {
            resize_wasm_linear_2d(
                static_cast<const float*>(filtered_ptr),
                reinterpret_cast<float*>(out.bytes.data()),
                in_shape[0], in_shape[1], target_shape[0], target_shape[1], border, cval
            );
        }
        used_linear_simd = true;
    }
#endif

    if (!used_linear_simd) {
        slimcv::detail::ZoomOptions zopt;
        zopt.order = order;
        zopt.border = border;
        zopt.cval = cval;
        zopt.legacy_reflect = false;
        zopt.identity_copy = identity;
        zopt.allow_simd = true;
        slimcv::detail::zoom_typed_into(filtered_ptr, out.bytes.data(), work_pt, in_shape, target_shape, zopt);
    }

    if (!should_clip) return out;
#ifdef __wasm_simd128__
    if (work_dt == WasmDType::Float64 || work_dt == WasmDType::Float32) {
        const bool constant_border = border == GaussianBorder::constant;
        const bool clipped = work_dt == WasmDType::Float64
            ? resize_wasm_clip_simd128(
                static_cast<const double*>(work_ptr), view.n,
                reinterpret_cast<double*>(out.bytes.data()), out.numel(), constant_border, cval
            )
            : resize_wasm_clip_simd128(
                static_cast<const float*>(work_ptr), view.n,
                reinterpret_cast<float*>(out.bytes.data()), out.numel(), constant_border, cval
            );
        if (clipped) return out;
    }
#endif

    std::vector<std::uint8_t> lo(dtype_size(work_dt)), hi(dtype_size(work_dt));
    const auto info = slimcv::detail::resize_range_into(work_ptr, view.n, work_pt, lo.data(), hi.data());
    if (info.has_value && mode == "constant") {
        if (work_dt == WasmDType::Float64) {
            double l, h;
            std::memcpy(&l, lo.data(), sizeof(double));
            std::memcpy(&h, hi.data(), sizeof(double));
            l = std::min(l, cval);
            h = std::max(h, cval);
            std::memcpy(lo.data(), &l, sizeof(double));
            std::memcpy(hi.data(), &h, sizeof(double));
        } else if (work_dt == WasmDType::Float32) {
            float l, h;
            std::memcpy(&l, lo.data(), sizeof(float));
            std::memcpy(&h, hi.data(), sizeof(float));
            const float cf = static_cast<float>(cval);
            l = std::min(l, cf);
            h = std::max(h, cf);
            std::memcpy(lo.data(), &l, sizeof(float));
            std::memcpy(hi.data(), &h, sizeof(float));
        }
    }
    if (info.has_value) {
        slimcv::detail::resize_clip_into(out.bytes.data(), out.numel(), work_pt,
                                            lo.data(), hi.data(),
                                            slimcv::detail::ResizeClipPolicy::modern);
    }
    return out;
}

WasmArray resize_local_mean(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& out_shape_js, bool grid_mode, bool preserve_range
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    auto out_shape = cast_shape(out_shape_js);
    if (out_shape.size() != view.shape.size()) {
        throw std::invalid_argument("resize_local_mean output_shape rank mismatch");
    }
    const std::size_t ndim = view.shape.size();
    if (ndim == 2 && grid_mode && (view.dtype == WasmDType::UInt8 || view.dtype == WasmDType::UInt16)) {
        const int h = static_cast<int>(view.shape[0]), w = static_cast<int>(view.shape[1]);
        const int rows = static_cast<int>(out_shape[0]), cols = static_cast<int>(out_shape[1]);
        if (h >= 16 && h <= 2048 && w >= 16 && w <= 2048 && rows > 0 && cols > 0) {
            WasmArray out = WasmArray::create<double>(out_shape);
            if (slimcv::resize_local_mean_into(view.ptr, to_pixel_type(view.dtype), view.n,
                                                    h, w, out.mut_ptr<double>(), out.numel(),
                                                    rows, cols, preserve_range)) {
                return out;
            }
        }
    }

    auto src = img_as_float64_view(view, preserve_range);
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    const std::size_t out_n = checked_numel(out_shape);
    std::vector<double> cur_owned;
    const double* cur_ptr = src.data();
    std::vector<std::size_t> cur_shape = view.shape;

    for (std::size_t ax = 0; ax < ndim; ++ax) {
        const std::size_t in_len = cur_shape[ax];
        const std::size_t out_len = out_shape[ax];
        if (in_len == out_len) continue;
        std::size_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < ax; ++d) outer *= cur_shape[d];
        for (std::size_t d = ax + 1; d < ndim; ++d) inner *= cur_shape[d];
        std::vector<std::size_t> next_shape = cur_shape;
        next_shape[ax] = out_len;
        std::vector<double> next(outer * out_len * inner, 0.0);

        const double scale = grid_mode
            ? static_cast<double>(in_len) / static_cast<double>(out_len)
            : (out_len > 1 ? static_cast<double>(in_len - 1) / static_cast<double>(out_len - 1) : 1.0);
        const double radius = std::max(1.0, scale) * 0.5;

        for (std::size_t j = 0; j < out_len; ++j) {
            const double center = grid_mode ? (static_cast<double>(j) + 0.5) * scale - 0.5
                                            : static_cast<double>(j) * scale;
            const double lo = center - radius;
            const double hi = center + radius;
            const std::ptrdiff_t i0 = std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(std::floor(lo - 0.5)));
            const std::ptrdiff_t i1 = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(in_len) - 1,
                                                                static_cast<std::ptrdiff_t>(std::ceil(hi + 0.5)));
            std::vector<std::pair<std::size_t, double>> taps;
            double wsum = 0.0;
            for (std::ptrdiff_t i = i0; i <= i1; ++i) {
                const double overlap = std::min(hi, static_cast<double>(i) + 0.5) -
                                       std::max(lo, static_cast<double>(i) - 0.5);
                if (overlap > 0.0) {
                    taps.emplace_back(static_cast<std::size_t>(i), overlap);
                    wsum += overlap;
                }
            }
            if (wsum > 0.0) {
                for (auto& t : taps) t.second /= wsum;
            }
            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t inn = 0; inn < inner; ++inn) {
                    double acc = 0.0;
                    for (const auto& t : taps) {
                        acc += t.second * cur_ptr[(o * in_len + t.first) * inner + inn];
                    }
                    next[(o * out_len + j) * inner + inn] = acc;
                }
            }
        }
        cur_owned = std::move(next);
        cur_ptr = cur_owned.data();
        cur_shape = std::move(next_shape);
    }

    if (out_dt == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(out_shape);
        float* p = out.mut_ptr<float>();
        for (std::size_t i = 0; i < out_n; ++i) p[i] = static_cast<float>(cur_ptr[i]);
        return out;
    }
    WasmArray out = WasmArray::create<double>(out_shape);
    std::copy_n(cur_ptr, out_n, out.mut_ptr<double>());
    return out;
}

WasmArray downscale_local_mean(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& factors_js, double cval
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const std::size_t ndim = view.shape.size();
    const auto factors = cast_shape(factors_js);
    if (factors.size() != ndim) {
        throw std::invalid_argument("factors length must match image ndim");
    }
    std::vector<std::size_t> out_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        if (factors[d] < 1) throw std::invalid_argument("Down-sampling factors must be >= 1");
        out_shape[d] = view.shape[d] == 0 ? 0 : (view.shape[d] - 1) / factors[d] + 1;
    }

    LocalMeanView lmv;
    lmv.data = view.ptr;
    lmv.type = to_pixel_type(view.dtype);
    lmv.shape = view.shape;
    lmv.strides.resize(ndim);
    std::ptrdiff_t step = static_cast<std::ptrdiff_t>(dtype_size(view.dtype));
    for (std::size_t d = ndim; d-- > 0;) {
        lmv.strides[d] = step;
        step *= static_cast<std::ptrdiff_t>(view.shape[d]);
    }

    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, out_shape);
    std::vector<std::size_t> out_strides(ndim);
    std::size_t ostep = dtype_size(out_dt);
    for (std::size_t d = ndim; d-- > 0;) {
        out_strides[d] = ostep;
        ostep *= out_shape[d];
    }

    std::vector<std::uint8_t> cval_buf(dtype_size(view.dtype), 0);
    switch (view.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: { auto v = static_cast<std::uint8_t>(cval); std::memcpy(cval_buf.data(), &v, 1); break; }
        case WasmDType::Int8: { auto v = static_cast<std::int8_t>(cval); std::memcpy(cval_buf.data(), &v, 1); break; }
        case WasmDType::UInt16: { auto v = static_cast<std::uint16_t>(cval); std::memcpy(cval_buf.data(), &v, 2); break; }
        case WasmDType::Int16: { auto v = static_cast<std::int16_t>(cval); std::memcpy(cval_buf.data(), &v, 2); break; }
        case WasmDType::UInt32: { auto v = static_cast<std::uint32_t>(cval); std::memcpy(cval_buf.data(), &v, 4); break; }
        case WasmDType::Int32: { auto v = static_cast<std::int32_t>(cval); std::memcpy(cval_buf.data(), &v, 4); break; }
        case WasmDType::UInt64: { auto v = static_cast<std::uint64_t>(cval); std::memcpy(cval_buf.data(), &v, 8); break; }
        case WasmDType::Int64: { auto v = static_cast<std::int64_t>(cval); std::memcpy(cval_buf.data(), &v, 8); break; }
        case WasmDType::Float32: { auto v = static_cast<float>(cval); std::memcpy(cval_buf.data(), &v, 4); break; }
        case WasmDType::Float64: { std::memcpy(cval_buf.data(), &cval, 8); break; }
        default: break;
    }

    slimcv::downscale_local_mean_into(lmv, factors, cval_buf.data(), out.bytes.data(), out_strides);
    return out;
}

WasmArray gaussian_smooth(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& sigmas_js, const std::string& mode, double cval, bool preserve_range
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const GaussianBorder border = parse_border(mode);
    std::vector<GaussianPass> passes;
    for (std::size_t ax = 0; ax < sigmas_js.size() && ax < view.shape.size(); ++ax) {
        if (sigmas_js[ax] > 1e-15) {
            GaussianPass p;
            p.axis = ax;
            p.border = border;
            p.cval = cval;
            p.weights = gaussian_kernel_1d(sigmas_js[ax]);
            passes.push_back(std::move(p));
        }
    }
    const WasmDType out_dt = (view.dtype == WasmDType::Float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, view.shape);
    slimcv::gaussian_nd_into(view.ptr, out.bytes.data(), to_pixel_type(view.dtype),
                                to_pixel_type(out_dt), view.shape, passes, preserve_range);
    return out;
}

// ---------- Integral, Integrate, Finite Radon, Golden Ratio ----------

WasmArray integral_image(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int target_dt_code
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    const WasmDType out_dt = static_cast<WasmDType>(target_dt_code);
    WasmArray out(out_dt, view.shape);
    slimcv::integral_image_into(view.ptr, out.bytes.data(), to_pixel_type(view.dtype),
                                   to_pixel_type(out_dt), view.shape);
    return out;
}

WasmArray integrate(
    std::uintptr_t ii_ptr, int ii_dt, const std::vector<double>& ii_shape_js,
    std::uintptr_t start_ptr, int start_dt, const std::vector<double>& start_shape_js,
    std::uintptr_t end_ptr, int end_dt, const std::vector<double>& end_shape_js
) {
    const auto ii = WasmInputView::from_wasm_heap(ii_ptr, ii_dt, ii_shape_js);
    const auto st = WasmInputView::from_wasm_heap(start_ptr, start_dt, start_shape_js);
    const auto en = WasmInputView::from_wasm_heap(end_ptr, end_dt, end_shape_js);
    if (st.shape.size() != 2 || en.shape.size() != 2 ||
        st.shape[0] != en.shape[0] || st.shape[1] != ii.shape.size() || en.shape[1] != ii.shape.size()) {
        throw std::invalid_argument("integrate start/end coordinate shapes must be (N, ii.ndim)");
    }
    const std::size_t rows = st.shape[0];
    const std::size_t rank = ii.shape.size();
    auto s64 = view_as_const<std::int64_t>(st);
    auto e64 = view_as_const<std::int64_t>(en);
    std::vector<std::int64_t> lower(rows * rank);
    std::vector<std::int64_t> upper(rows * rank);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t ax = 0; ax < rank; ++ax) {
            const std::int64_t dim = static_cast<std::int64_t>(ii.shape[ax]);
            std::int64_t f = s64[r * rank + ax];
            std::int64_t l = e64[r * rank + ax];
            if (f < 0) f += dim;
            if (l < 0) l += dim;
            if (l < f) {
                throw std::out_of_range("end coordinates must be greater or equal to start");
            }
            if (l < -dim || l >= dim) {
                throw std::out_of_range("index out of bounds in integrate");
            }
            if (l < 0) l += dim;
            lower[r * rank + ax] = f - 1;
            upper[r * rank + ax] = l;
        }
    }

    IntegralTableView view;
    view.data = ii.ptr;
    view.type = to_pixel_type(ii.dtype);
    view.shape = ii.shape;
    view.strides.resize(rank);
    std::ptrdiff_t step = static_cast<std::ptrdiff_t>(dtype_size(ii.dtype));
    for (std::size_t d = rank; d-- > 0;) {
        view.strides[d] = step;
        step *= static_cast<std::ptrdiff_t>(ii.shape[d]);
    }
    WasmArray out = WasmArray::create<double>({rows});
    if (!slimcv::integrate_windows_into(view, lower.data(), upper.data(), out.mut_ptr<double>(), rows)) {
        throw std::runtime_error("integrate failed (nonfinite or overflowing values)");
    }
    return out;
}

WasmArray frt2(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2 || view.shape[0] != view.shape[1]) {
        throw std::invalid_argument("Input must be a square, 2-D array");
    }
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(view.shape[0]);
    const std::size_t item = dtype_size(view.dtype);
    CropView cv;
    cv.data = view.ptr;
    cv.shape = {n, n};
    cv.strides = {n * static_cast<std::ptrdiff_t>(item), static_cast<std::ptrdiff_t>(item)};
    cv.itemsize = item;
    const FiniteRadonInput fin{cv, to_pixel_type(view.dtype), false, false, false};
    const auto res = slimcv::frt2(fin);
    return WasmArray::from_vector(res.values, {res.rows, res.columns});
}

WasmArray ifrt2(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2 || view.shape[0] != view.shape[1] + 1) {
        throw std::invalid_argument("Input must be an (n+1) row x n column, 2-D array");
    }
    const std::ptrdiff_t rows = static_cast<std::ptrdiff_t>(view.shape[0]);
    const std::ptrdiff_t cols = static_cast<std::ptrdiff_t>(view.shape[1]);
    if (cols == 0) {
        throw std::out_of_range("index 0 is out of bounds for axis 0 with size 0");
    }
    const std::size_t item = dtype_size(view.dtype);
    CropView cv;
    cv.data = view.ptr;
    cv.shape = {rows, cols};
    cv.strides = {cols * static_cast<std::ptrdiff_t>(item), static_cast<std::ptrdiff_t>(item)};
    cv.itemsize = item;
    const FiniteRadonInput fin{cv, to_pixel_type(view.dtype), false, false, false};
    const FiniteRadonPlan plan{64, false, view.dtype == WasmDType::Bool};
    const auto res = slimcv::ifrt2(fin, plan);
    return WasmArray::from_vector(res.values, {res.rows, res.columns});
}

std::vector<double> order_angles_golden_ratio(
    std::uintptr_t theta_ptr, int theta_dt, const std::vector<double>& theta_shape_js
) {
    const auto view = WasmInputView::from_wasm_heap(theta_ptr, theta_dt, theta_shape_js);
    if (view.shape.size() != 1) {
        throw std::invalid_argument("order_angles_golden_ratio requires 1D theta");
    }
    const std::size_t n = view.shape[0];
    if (n == 0) return {};

    bool use_native = (n <= 16);
    auto angles = view_as_const<double>(view);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = angles[i];
        if (!std::isfinite(a) || a < -360.0 || a > 360.0) {
            use_native = false;
            break;
        }
    }
    if (use_native) {
        ComponentsView cv;
        cv.data = view.ptr;
        cv.type = to_pixel_type(view.dtype);
        cv.shape = view.shape;
        cv.strides = {static_cast<std::ptrdiff_t>(dtype_size(view.dtype))};
        const auto indices = slimcv::order_angles_golden_ratio(cv, GoldenScalarPolicy::wide);
        std::vector<double> out(indices.size());
        for (std::size_t i = 0; i < indices.size(); ++i) out[i] = static_cast<double>(indices[i]);
        return out;
    }

    // General golden-ratio ordering
    std::vector<std::size_t> rem(n);
    std::iota(rem.begin(), rem.end(), 0);
    std::vector<double> out;
    out.reserve(n);
    double angle = angles[0];
    double inc = (angles[n - 1] - angles[0]) * (3.0 - std::sqrt(5.0)) / 2.0;
    const double span = angles[n - 1] - angles[0];
    for (std::size_t step = 0; step < n; ++step) {
        if (step > 0) {
            angle += inc;
            if (span > 0.0) {
                while (angle > angles[n - 1]) angle -= span;
                while (angle < angles[0]) angle += span;
            }
        }
        std::size_t best_pos = 0;
        double best_dist = std::abs(angles[rem[0]] - angle);
        for (std::size_t k = 1; k < rem.size(); ++k) {
            const double d = std::abs(angles[rem[k]] - angle);
            if (d < best_dist) {
                best_dist = d;
                best_pos = k;
            }
        }
        out.push_back(static_cast<double>(rem[best_pos]));
        rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(best_pos));
    }
    return out;
}

// ---------- Tomography ----------

template <class T>
inline std::pair<int, int> radon_axis_span_analytical(
    T step, T row_base, T offset, int size, T lower, T upper
) {
    if (size <= 0 || !(lower < upper)) return {0, 0};

    const auto coord = [&](int column) -> T {
        return (step * static_cast<T>(column) + row_base) + offset;
    };
    const T first = coord(0);
    const T last = coord(size - 1);
    if (first == last) {
        return first > lower && first < upper
            ? std::pair<int, int>{0, size} : std::pair<int, int>{0, 0};
    }

    const bool increasing = step > T(0);
    if (increasing ? (first >= upper || last <= lower)
                   : (first <= lower || last >= upper)) {
        return {0, 0};
    }

    const auto transition = [&](T bound, const auto& reached) -> int {
        if (reached(first)) return 0;
        if (!reached(last)) return size;

        const double estimate = std::clamp(
            ((static_cast<double>(bound) - static_cast<double>(offset)) -
             static_cast<double>(row_base)) / static_cast<double>(step),
            0.0, static_cast<double>(size)
        );
        const int lo = static_cast<int>(std::floor(std::max(0.0, estimate - 2.0)));
        const int hi = static_cast<int>(
            std::ceil(std::min(static_cast<double>(size), estimate + 2.0))
        );

        // Cancellation can move a rounded transition outside the analytical guard.
        if (lo > 0 && reached(coord(lo - 1))) return -1;
        for (int column = lo; column < hi; ++column) {
            if (reached(coord(column))) return column;
        }
        return hi == size || reached(coord(hi)) ? hi : -1;
    };

    const int begin = increasing
        ? transition(lower, [&](T value) { return value > lower; })
        : transition(upper, [&](T value) { return value < upper; });
    const int end = increasing
        ? transition(upper, [&](T value) { return value >= upper; })
        : transition(lower, [&](T value) { return value <= lower; });
    if (begin < 0 || end < 0) return {-1, -1};
    return begin < end ? std::pair<int, int>{begin, end} : std::pair<int, int>{0, 0};
}

#ifdef __wasm_simd128__
template <class T>
struct RadonWasmSimd128;

template <>
struct RadonWasmSimd128<double> {
    static constexpr int lanes = 2;

    static v128_t columns(int c) { return wasm_f64x2_make(c, c + 1); }
    static v128_t splat(double x) { return wasm_f64x2_splat(x); }
    static v128_t add(v128_t a, v128_t b) { return wasm_f64x2_add(a, b); }
    static v128_t sub(v128_t a, v128_t b) { return wasm_f64x2_sub(a, b); }
    static v128_t mul(v128_t a, v128_t b) { return wasm_f64x2_mul(a, b); }
    static v128_t floor(v128_t x) { return wasm_f64x2_floor(x); }

    static void gather(
        const double* square, int pitch, int u_origin, int v_origin,
        v128_t u_floor, v128_t v_floor,
        v128_t& tl, v128_t& tr, v128_t& bl, v128_t& br
    ) {
        const int u0 = static_cast<int>(wasm_f64x2_extract_lane(u_floor, 0)) - u_origin;
        const int u1 = static_cast<int>(wasm_f64x2_extract_lane(u_floor, 1)) - u_origin;
        const int v0 = static_cast<int>(wasm_f64x2_extract_lane(v_floor, 0)) - v_origin;
        const int v1 = static_cast<int>(wasm_f64x2_extract_lane(v_floor, 1)) - v_origin;
        const double* const p0 = square + static_cast<std::ptrdiff_t>(v0) * pitch + u0;
        const double* const p1 = square + static_cast<std::ptrdiff_t>(v1) * pitch + u1;
        const v128_t t0 = wasm_v128_load(p0);
        const v128_t t1 = wasm_v128_load(p1);
        const v128_t b0 = wasm_v128_load(p0 + pitch);
        const v128_t b1 = wasm_v128_load(p1 + pitch);
        tl = wasm_i64x2_shuffle(t0, t1, 0, 2);
        tr = wasm_i64x2_shuffle(t0, t1, 1, 3);
        bl = wasm_i64x2_shuffle(b0, b1, 0, 2);
        br = wasm_i64x2_shuffle(b0, b1, 1, 3);
    }
};

template <>
struct RadonWasmSimd128<float> {
    static constexpr int lanes = 4;

    static v128_t columns(int c) { return wasm_f32x4_make(c, c + 1, c + 2, c + 3); }
    static v128_t splat(float x) { return wasm_f32x4_splat(x); }
    static v128_t add(v128_t a, v128_t b) { return wasm_f32x4_add(a, b); }
    static v128_t sub(v128_t a, v128_t b) { return wasm_f32x4_sub(a, b); }
    static v128_t mul(v128_t a, v128_t b) { return wasm_f32x4_mul(a, b); }
    static v128_t floor(v128_t x) { return wasm_f32x4_floor(x); }

    static void gather(
        const float* square, int pitch, int u_origin, int v_origin,
        v128_t u_floor, v128_t v_floor,
        v128_t& tl, v128_t& tr, v128_t& bl, v128_t& br
    ) {
        const v128_t u = wasm_i32x4_sub(
            wasm_i32x4_trunc_sat_f32x4(u_floor), wasm_i32x4_splat(u_origin)
        );
        const v128_t v = wasm_i32x4_sub(
            wasm_i32x4_trunc_sat_f32x4(v_floor), wasm_i32x4_splat(v_origin)
        );
        const auto sample = [&](int row, int column) {
            return square + static_cast<std::ptrdiff_t>(row) * pitch + column;
        };
        const float* const p0 = sample(wasm_i32x4_extract_lane(v, 0), wasm_i32x4_extract_lane(u, 0));
        const float* const p1 = sample(wasm_i32x4_extract_lane(v, 1), wasm_i32x4_extract_lane(u, 1));
        const float* const p2 = sample(wasm_i32x4_extract_lane(v, 2), wasm_i32x4_extract_lane(u, 2));
        const float* const p3 = sample(wasm_i32x4_extract_lane(v, 3), wasm_i32x4_extract_lane(u, 3));

        const v128_t t01 = wasm_i32x4_shuffle(
            wasm_v128_load64_zero(p0), wasm_v128_load64_zero(p1), 0, 1, 4, 5
        );
        const v128_t t23 = wasm_i32x4_shuffle(
            wasm_v128_load64_zero(p2), wasm_v128_load64_zero(p3), 0, 1, 4, 5
        );
        const v128_t b01 = wasm_i32x4_shuffle(
            wasm_v128_load64_zero(p0 + pitch), wasm_v128_load64_zero(p1 + pitch), 0, 1, 4, 5
        );
        const v128_t b23 = wasm_i32x4_shuffle(
            wasm_v128_load64_zero(p2 + pitch), wasm_v128_load64_zero(p3 + pitch), 0, 1, 4, 5
        );
        tl = wasm_i32x4_shuffle(t01, t23, 0, 2, 4, 6);
        tr = wasm_i32x4_shuffle(t01, t23, 1, 3, 5, 7);
        bl = wasm_i32x4_shuffle(b01, b23, 0, 2, 4, 6);
        br = wasm_i32x4_shuffle(b01, b23, 1, 3, 5, 7);
    }
};
#endif

template <class T>
void radon_simd128(
    const T* image, int rows, int columns, const RadonRotation* rotations,
    int angles, bool circle, T* sinogram
) {
    if (rows <= 0 || columns <= 0 || angles <= 0 || std::fegetround() != FE_TONEAREST) {
        slimcv::radon_into(image, rows, columns, rotations, angles, circle, sinogram);
        return;
    }

    const int size = slimcv::radon_detector_size(rows, columns, circle);
    if (std::is_same_v<T, float> && size > (1 << 24)) {
        slimcv::radon_into(image, rows, columns, rotations, angles, circle, sinogram);
        return;
    }
    bool needs_transpose = false;
    for (int k = 0; k < angles; ++k) {
        const T cosine = static_cast<T>(rotations[k].cosine);
        const T sine = static_cast<T>(rotations[k].sine);
        const T offset_x = static_cast<T>(rotations[k].column_offset);
        const T offset_y = static_cast<T>(rotations[k].row_offset);
        const T last_column = static_cast<T>(size - 1);
        const T extent = std::abs(cosine) * last_column + std::abs(sine) * last_column;
        if (!std::isfinite(extent + std::abs(offset_x)) ||
            !std::isfinite(extent + std::abs(offset_y))) {
            slimcv::radon_into(image, rows, columns, rotations, angles, circle, sinogram);
            return;
        }
        needs_transpose = needs_transpose || std::abs(sine) > std::abs(cosine);
    }

    const int pitch = size + 2;
    std::vector<T> prepared(static_cast<std::size_t>(pitch) * pitch, T(0));
    T* const square = prepared.data() + pitch + 1;
    const int source_row = circle ? (rows - size + 1) / 2 : 0;
    const int source_col = circle ? (columns - size + 1) / 2 : 0;
    const int target_row = circle ? 0 : size / 2 - rows / 2;
    const int target_col = circle ? 0 : size / 2 - columns / 2;
    const int copied_rows = circle ? size : rows;
    const int copied_cols = circle ? size : columns;
    for (int r = 0; r < copied_rows; ++r) {
        std::copy_n(
            image + static_cast<std::size_t>(r + source_row) * columns + source_col,
            copied_cols, square + static_cast<std::size_t>(r + target_row) * pitch + target_col
        );
    }

    int left = size, top = size, right = -1, bottom = -1;
    for (int r = target_row; r < target_row + copied_rows; ++r) {
        const T* const row = square + static_cast<std::size_t>(r) * pitch;
        int first = target_col;
        int last = target_col + copied_cols - 1;
        while (first <= last && row[first] == T(0)) ++first;
        if (first > last) continue;
        while (row[last] == T(0)) --last;
        left = std::min(left, first);
        right = std::max(right, last);
        top = std::min(top, r);
        bottom = r;
    }
    if (bottom < 0) {
        std::fill_n(sinogram, static_cast<std::size_t>(size) * angles, T(0));
        return;
    }

    const int pitch_T = bottom - top + 3;
    std::vector<T> prepared_T;
    const T* square_T = nullptr;
    if (needs_transpose) {
        prepared_T.resize(static_cast<std::size_t>(right - left + 3) * pitch_T, T(0));
        T* const transpose = prepared_T.data() + pitch_T + 1;
        for (int c = left; c <= right; ++c) {
            T* const row = transpose + static_cast<std::size_t>(c - left) * pitch_T;
            for (int r = top; r <= bottom; ++r) {
                row[r - top] = square[static_cast<std::size_t>(r) * pitch + c];
            }
        }
        square_T = transpose;
    }

    const T x_min = static_cast<T>(left - 1);
    const T x_max = static_cast<T>(right + 1);
    const T y_min = static_cast<T>(top - 1);
    const T y_max = static_cast<T>(bottom + 1);

    constexpr int cache_budget = 24 * 1024;
    const int tile_size = std::min(
        angles, std::clamp(cache_budget / (static_cast<int>(sizeof(T)) * size), 1, 8)
    );
    const int workers = std::min(
        angles, slimcv::detail::active_workers(static_cast<std::size_t>(size) * size * angles)
    );
    std::vector<T> workspace(static_cast<std::size_t>(workers) * size * tile_size);

    detail::partition(static_cast<std::size_t>(angles), workers,
        [&](std::size_t begin, std::size_t end, std::size_t worker) {
            T* const tile = workspace.data() + worker * size * tile_size;
            for (std::size_t first = begin; first < end; first += tile_size) {
                const std::size_t last = std::min(first + tile_size, end);
                for (std::size_t k = first; k < last; ++k) {
                    T* const sums = tile + (k - first) * size;
                    const auto& rotation = rotations[k];
                    const T cosine = static_cast<T>(rotation.cosine);
                    const T sine = static_cast<T>(rotation.sine);
                    const T offset_x = static_cast<T>(rotation.column_offset);
                    const T offset_y = static_cast<T>(rotation.row_offset);
                    std::fill_n(sums, size, T(0));

                    if (cosine == T(1) && sine == T(0) && offset_x == T(0) && offset_y == T(0)) {
                        for (int r = top; r <= bottom; ++r) {
                            const T* const row = square + static_cast<std::size_t>(r) * pitch;
                            for (int c = left; c <= right; ++c) sums[c] += row[c];
                        }
                        continue;
                    }

                    const auto accumulate = [&](auto transposed) {
                        constexpr bool swap_axes = decltype(transposed)::value;
                        const T* const samples = swap_axes ? square_T : square;
                        const int sample_pitch = swap_axes ? pitch_T : pitch;
                        const int u_origin = swap_axes ? top : 0;
                        const int v_origin = swap_axes ? left : 0;
                        const T u_step = swap_axes ? -sine : cosine;
                        const T v_step = swap_axes ? cosine : -sine;
                        const T u_row_step = swap_axes ? cosine : sine;
                        const T v_row_step = swap_axes ? sine : cosine;
                        const T u_off = swap_axes ? offset_y : offset_x;
                        const T v_off = swap_axes ? offset_x : offset_y;
                        const T u_min = swap_axes ? y_min : x_min;
                        const T u_max = swap_axes ? y_max : x_max;
                        const T v_min = swap_axes ? x_min : y_min;
                        const T v_max = swap_axes ? x_max : y_max;

#ifdef __wasm_simd128__
                        using Simd = RadonWasmSimd128<T>;
                        const v128_t v_one = Simd::splat(T(1));
                        const v128_t v_stride = Simd::splat(static_cast<T>(Simd::lanes));
                        const v128_t v_u_step = Simd::splat(u_step);
                        const v128_t v_v_step = Simd::splat(v_step);
                        const v128_t v_u_off = Simd::splat(u_off);
                        const v128_t v_v_off = Simd::splat(v_off);
#endif

                        for (int r = 0; r < size; ++r) {
                            const T u_row = u_row_step * static_cast<T>(r);
                            const T v_row = v_row_step * static_cast<T>(r);
                            const auto [u_begin, u_end] =
                                radon_axis_span_analytical(u_step, u_row, u_off, size, u_min, u_max);
                            if (u_end == 0) continue;
                            const auto [v_begin, v_end] =
                                radon_axis_span_analytical(v_step, v_row, v_off, size, v_min, v_max);
                            if (v_end == 0) continue;

                            const bool guard_u = u_begin < 0;
                            const bool guard_v = v_begin < 0;
                            int c = std::max(guard_u ? 0 : u_begin, guard_v ? 0 : v_begin);
                            const int stop = std::min(guard_u ? size : u_end, guard_v ? size : v_end);
                            if (c >= stop) continue;

#ifdef __wasm_simd128__
                            if (!guard_u && !guard_v && stop - c >= Simd::lanes) {
                                const v128_t v_u_row = Simd::splat(u_row);
                                const v128_t v_v_row = Simd::splat(v_row);
                                v128_t v_c = Simd::columns(c);
                                for (; stop - c >= Simd::lanes; c += Simd::lanes) {
                                    const v128_t vu = Simd::add(
                                        Simd::add(Simd::mul(v_c, v_u_step), v_u_row), v_u_off
                                    );
                                    const v128_t vv = Simd::add(
                                        Simd::add(Simd::mul(v_c, v_v_step), v_v_row), v_v_off
                                    );
                                    const v128_t fu = Simd::floor(vu);
                                    const v128_t fv = Simd::floor(vv);
                                    const v128_t du = Simd::sub(vu, fu);
                                    const v128_t dv = Simd::sub(vv, fv);
                                    const v128_t dc = swap_axes ? dv : du;
                                    const v128_t dr = swap_axes ? du : dv;
                                    const v128_t lc = Simd::sub(v_one, dc);
                                    const v128_t lr = Simd::sub(v_one, dr);
                                    v128_t tl, tr, bl, br;
                                    Simd::gather(
                                        samples, sample_pitch, u_origin, v_origin, fu, fv,
                                        tl, tr, bl, br
                                    );
                                    // Keep the interpolation in the original image's axis order.
                                    if constexpr (swap_axes) std::swap(tr, bl);
                                    const v128_t top_value =
                                        Simd::add(Simd::mul(lc, tl), Simd::mul(dc, tr));
                                    const v128_t bottom_value =
                                        Simd::add(Simd::mul(lc, bl), Simd::mul(dc, br));
                                    const v128_t value = Simd::add(
                                        Simd::mul(lr, top_value), Simd::mul(dr, bottom_value)
                                    );
                                    wasm_v128_store(
                                        sums + c, Simd::add(wasm_v128_load(sums + c), value)
                                    );
                                    v_c = Simd::add(v_c, v_stride);
                                }
                            }
#endif

                            for (; c < stop; ++c) {
                                const T u = (u_step * static_cast<T>(c) + u_row) + u_off;
                                const T v = (v_step * static_cast<T>(c) + v_row) + v_off;
                                if ((guard_u && !(u > u_min && u < u_max)) ||
                                    (guard_v && !(v > v_min && v < v_max))) {
                                    continue;
                                }
                                const int u_floor = static_cast<int>(std::floor(u));
                                const int v_floor = static_cast<int>(std::floor(v));
                                const T du = u - static_cast<T>(u_floor);
                                const T dv = v - static_cast<T>(v_floor);
                                const T dc = swap_axes ? dv : du;
                                const T dr = swap_axes ? du : dv;
                                const T* const pixel = samples +
                                    static_cast<std::ptrdiff_t>(v_floor - v_origin) * sample_pitch +
                                    (u_floor - u_origin);
                                const int right_stride = swap_axes ? sample_pitch : 1;
                                const int down_stride = swap_axes ? 1 : sample_pitch;
                                const double top_value = (T(1) - dc) * pixel[0] +
                                    dc * pixel[right_stride];
                                const double bottom_value = (T(1) - dc) * pixel[down_stride] +
                                    dc * pixel[down_stride + right_stride];
                                sums[c] += static_cast<T>(
                                    (T(1) - dr) * top_value + dr * bottom_value
                                );
                            }
                        }
                    };

                    if (std::abs(sine) > std::abs(cosine)) {
                        accumulate(std::true_type{});
                    } else {
                        accumulate(std::false_type{});
                    }
                }

                for (int c = 0; c < size; ++c) {
                    T* const out = sinogram + static_cast<std::size_t>(c) * angles + first;
                    for (std::size_t k = first; k < last; ++k) {
                        out[k - first] = tile[(k - first) * size + c];
                    }
                }
            }
        });
}

TransformRadonResult radon(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<double>& theta_js, bool circle, bool preserve_range
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2 || theta_js.empty()) {
        throw std::invalid_argument("radon requires 2D image and nonempty theta");
    }
    const int rows = static_cast<int>(view.shape[0]);
    const int cols = static_cast<int>(view.shape[1]);
    const int n_angles = static_cast<int>(theta_js.size());
    const int side = circle ? std::min(rows, cols)
                            : static_cast<int>(std::ceil(std::sqrt(2.0) * std::max(rows, cols)));
    const double center = static_cast<double>(side / 2);
    std::vector<RadonRotation> rotations(static_cast<std::size_t>(n_angles));
    for (int k = 0; k < n_angles; ++k) {
        const double rad = theta_js[static_cast<std::size_t>(k)] * (kPi / 180.0);
        const double c = std::cos(rad);
        const double s = std::sin(rad);
        rotations[static_cast<std::size_t>(k)] = {c, s, -center * (c + s - 1.0), -center * (c - s - 1.0)};
    }
    const int det = slimcv::radon_detector_size(rows, cols, circle);
    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        const bool warn = circle && slimcv::radon_outside_circle(src.data(), rows, cols);
        WasmArray out = WasmArray::create<float>({static_cast<std::size_t>(det), static_cast<std::size_t>(n_angles)});
        radon_simd128(src.data(), rows, cols, rotations.data(), n_angles, circle, out.mut_ptr<float>());
        return {std::move(out), warn};
    }
    auto src = img_as_float64_view(view, preserve_range);
    const bool warn = circle && slimcv::radon_outside_circle(src.data(), rows, cols);
    WasmArray out = WasmArray::create<double>({static_cast<std::size_t>(det), static_cast<std::size_t>(n_angles)});
    radon_simd128(src.data(), rows, cols, rotations.data(), n_angles, circle, out.mut_ptr<double>());
    return {std::move(out), warn};
}

WasmArray iradon(
    std::uintptr_t sino_ptr, int sino_dt, const std::vector<double>& sino_shape_js,
    const std::vector<double>& theta_js, int output_size,
    int filter_idx, int interp_idx, bool circle, bool preserve_range
) {
    const auto view = WasmInputView::from_wasm_heap(sino_ptr, sino_dt, sino_shape_js);
    if (view.shape.size() != 2 || theta_js.size() != view.shape[1]) {
        throw std::invalid_argument("iradon requires 2D sinogram and matching theta length");
    }
    const int detectors = static_cast<int>(view.shape[0]);
    const int angles = static_cast<int>(view.shape[1]);
    const int size = output_size > 0
        ? output_size
        : (circle ? detectors : static_cast<int>(std::floor(std::sqrt(static_cast<double>(detectors * detectors) / 2.0))));

    std::vector<double> cosines(static_cast<std::size_t>(angles));
    std::vector<double> sines(static_cast<std::size_t>(angles));
    for (int k = 0; k < angles; ++k) {
        const double rad = theta_js[static_cast<std::size_t>(k)] * (kPi / 180.0);
        cosines[static_cast<std::size_t>(k)] = std::cos(rad);
        sines[static_cast<std::size_t>(k)] = std::sin(rad);
    }
    const auto filt = static_cast<TomographyFilter>(filter_idx);
    const auto interp = static_cast<TomographyInterpolation>(interp_idx);

    if (view.dtype == WasmDType::Float32) {
        auto src = view_as_const<float>(view);
        WasmArray out = WasmArray::create<float>({static_cast<std::size_t>(size), static_cast<std::size_t>(size)});
        slimcv::iradon_into(src.data(), detectors, angles, cosines.data(), sines.data(),
                               size, filt, interp, circle, out.mut_ptr<float>());
        return out;
    }
    auto src = img_as_float64_view(view, preserve_range);
    WasmArray out = WasmArray::create<double>({static_cast<std::size_t>(size), static_cast<std::size_t>(size)});
    slimcv::iradon_into(src.data(), detectors, angles, cosines.data(), sines.data(),
                           size, filt, interp, circle, out.mut_ptr<double>());
    return out;
}

WasmArray iradon_sart(
    std::uintptr_t sino_ptr, int sino_dt, const std::vector<double>& sino_shape_js,
    const std::vector<double>& theta_js,
    bool has_init, std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_shape_js,
    const std::vector<double>& shifts_js,
    bool has_clip, double clip_min, double clip_max,
    double relaxation, bool use_float32
) {
    const auto view = WasmInputView::from_wasm_heap(sino_ptr, sino_dt, sino_shape_js);
    if (view.shape.size() != 2 || theta_js.size() != view.shape[1] || shifts_js.size() != view.shape[1]) {
        throw std::invalid_argument("iradon_sart shape mismatch");
    }
    const int size = static_cast<int>(view.shape[0]);
    const int angles = static_cast<int>(view.shape[1]);

    auto run_typed = [&](auto tag) -> WasmArray {
        using T = decltype(tag);
        auto sino = view_as_const<T>(view);
        std::vector<T> th(static_cast<std::size_t>(angles));
        std::vector<T> sh(static_cast<std::size_t>(angles));
        for (int i = 0; i < angles; ++i) {
            th[static_cast<std::size_t>(i)] = static_cast<T>(theta_js[static_cast<std::size_t>(i)]);
            sh[static_cast<std::size_t>(i)] = static_cast<T>(shifts_js[static_cast<std::size_t>(i)]);
        }
        WasmArray img = WasmArray::create<T>({static_cast<std::size_t>(size), static_cast<std::size_t>(size)});
        if (has_init) {
            const auto iv = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_shape_js);
            if (iv.shape.size() != 2 || iv.shape[0] != static_cast<std::size_t>(size) ||
                iv.shape[1] != static_cast<std::size_t>(size)) {
                throw std::invalid_argument("iradon_sart initial image shape must be (detectors, detectors)");
            }
            auto init_vec = view_as_const<T>(iv);
            std::copy_n(init_vec.data(), init_vec.size(), img.mut_ptr<T>());
        }
        if (has_clip) {
            const T bounds[2]{static_cast<T>(clip_min), static_cast<T>(clip_max)};
            WasmArray clipped = WasmArray::create<T>({static_cast<std::size_t>(size), static_cast<std::size_t>(size)});
            slimcv::iradon_sart_into(sino.data(), size, angles, th.data(), sh.data(),
                                        static_cast<T>(relaxation), false, img.mut_ptr<T>(),
                                        bounds, clipped.mut_ptr<T>());
            return clipped;
        }
        slimcv::iradon_sart_into(sino.data(), size, angles, th.data(), sh.data(),
                                    static_cast<T>(relaxation), false, img.mut_ptr<T>());
        return img;
    };

    if (use_float32) return run_typed(float{});
    return run_typed(double{});
}

// ---------- Hough Transforms ----------

struct ByteMaskView {
    const std::uint8_t* ptr = nullptr;
    std::size_t n = 0;
    std::vector<std::uint8_t> owned;
    const std::uint8_t* data() const noexcept { return owned.empty() ? ptr : owned.data(); }
    std::size_t size() const noexcept { return n; }
    std::uint8_t operator[](std::size_t i) const noexcept { return data()[i]; }
};

ByteMaskView to_byte_mask(const WasmInputView& view) {
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        return {view.as_typed<std::uint8_t>(), view.n, {}};
    }
    auto vals = view_as_const<double>(view);
    std::vector<std::uint8_t> out(view.n);
    for (std::size_t i = 0; i < view.n; ++i) out[i] = (vals[i] != 0.0) ? 1 : 0;
    return {nullptr, view.n, std::move(out)};
}

void general_circle_points(int radius, std::vector<int>& rr, std::vector<int>& cc) {
    if (radius == 0) {
        rr.push_back(0);
        cc.push_back(0);
        return;
    }
    int r = radius, c = 0, err = 1 - radius;
    auto push8 = [&](int y, int x) {
        rr.push_back(y); cc.push_back(x);
        if (x != 0) { rr.push_back(y); cc.push_back(-x); }
        if (y != 0) { rr.push_back(-y); cc.push_back(x); }
        if (x != 0 && y != 0) { rr.push_back(-y); cc.push_back(-x); }
        if (x != y) {
            rr.push_back(x); cc.push_back(y);
            if (y != 0) { rr.push_back(x); cc.push_back(-y); }
            if (x != 0) { rr.push_back(-x); cc.push_back(y); }
            if (x != 0 && y != 0) { rr.push_back(-x); cc.push_back(-y); }
        }
    };
    while (r >= c) {
        push8(r, c);
        c++;
        if (err < 0) err += 2 * c + 1;
        else { r--; err += 2 * (c - r + 1); }
    }
}

WasmArray hough_circle(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    const std::vector<int>& radii, bool normalize, bool full_output
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2 || radii.empty()) {
        throw std::invalid_argument("hough_circle requires 2D image and nonempty radii");
    }
    const int h = static_cast<int>(view.shape[0]), w = static_cast<int>(view.shape[1]);
    auto mask = to_byte_mask(view);
    const auto plane = slimcv::hough_circle_plane(h, w, radii, full_output);
    if (plane) {
        WasmArray out = WasmArray::create<double>({radii.size(),
                                                   static_cast<std::size_t>(plane->height),
                                                   static_cast<std::size_t>(plane->width)});
        slimcv::hough_circle_into(mask.data(), mask.size(), h, w, radii, normalize, full_output,
                                     out.mut_ptr<double>(), out.numel());
        return out;
    }

    // General fallback for arbitrary radii/dimensions
    const int max_rad = *std::max_element(radii.begin(), radii.end());
    const int ext = full_output ? max_rad : 0;
    const int out_h = h + 2 * ext;
    const int out_w = w + 2 * ext;
    WasmArray out = WasmArray::create<double>({radii.size(),
                                               static_cast<std::size_t>(out_h),
                                               static_cast<std::size_t>(out_w)});
    double* acc = out.mut_ptr<double>();
    std::vector<std::pair<int, int>> fg;
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            if (mask[static_cast<std::size_t>(r) * w + c]) fg.emplace_back(r, c);
        }
    }
    for (std::size_t ri = 0; ri < radii.size(); ++ri) {
        std::vector<int> cr, cc;
        general_circle_points(radii[ri], cr, cc);
        const double w_vote = normalize && !cr.empty() ? 1.0 / static_cast<double>(cr.size()) : 1.0;
        double* plane_p = acc + ri * static_cast<std::size_t>(out_h) * out_w;
        for (const auto& pt : fg) {
            for (std::size_t k = 0; k < cr.size(); ++k) {
                const int yy = pt.first + ext + cr[k];
                const int xx = pt.second + ext + cc[k];
                if (yy >= 0 && yy < out_h && xx >= 0 && xx < out_w) {
                    plane_p[static_cast<std::size_t>(yy) * out_w + xx] += w_vote;
                }
            }
        }
    }
    return out;
}

std::vector<WasmArray> hough_circle_peaks(
    std::uintptr_t hs_ptr, int hs_dt, const std::vector<double>& hs_shape_js,
    const std::vector<int>& radii, int min_xdistance, int min_ydistance,
    bool has_threshold, double threshold_val,
    bool has_num_peaks, int num_peaks,
    bool has_total_num_peaks, int total_num_peaks,
    bool normalize
) {
    const auto hs = WasmInputView::from_wasm_heap(hs_ptr, hs_dt, hs_shape_js);
    if (hs.shape.size() != 3 || hs.shape[0] != radii.size()) {
        throw std::invalid_argument("hough_circle_peaks shape mismatch with radii");
    }
    const int n_planes = static_cast<int>(hs.shape[0]);
    const int h = static_cast<int>(hs.shape[1]);
    const int w = static_cast<int>(hs.shape[2]);
    const std::size_t plane_n = static_cast<std::size_t>(h) * w;
    auto hs64 = view_as_const<double>(hs);
    const std::optional<double> thresh = has_threshold ? std::optional<double>(threshold_val) : std::nullopt;

    struct Cand { double vote; int x; int y; int radius; };
    std::vector<Cand> all_cands;

    for (int pi = 0; pi < n_planes; ++pi) {
        const double* plane = hs64.data() + static_cast<std::size_t>(pi) * plane_n;
        std::vector<HoughCirclePeak> peaks;
        auto native_peaks = (h <= 256 && w <= 256 && min_xdistance <= std::min(32, w) && min_ydistance <= 32)
            ? slimcv::hough_circle_peak_indices(plane, plane_n, h, w, min_xdistance, min_ydistance, thresh)
            : std::nullopt;
        if (native_peaks) {
            peaks = std::move(*native_peaks);
        } else {
            double mx = 0.0;
            for (std::size_t i = 0; i < plane_n; ++i) mx = std::max(mx, plane[i]);
            const double th = has_threshold ? threshold_val : 0.5 * mx;
            std::vector<std::tuple<double, int, int>> local;
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    const double v = plane[static_cast<std::size_t>(r) * w + c];
                    if (v < th) continue;
                    bool is_max = true;
                    for (int dr = -min_ydistance; dr <= min_ydistance && is_max; ++dr) {
                        const int rr = r + dr;
                        if (rr < 0 || rr >= h) continue;
                        for (int dc = -min_xdistance; dc <= min_xdistance; ++dc) {
                            const int cc = c + dc;
                            if (cc < 0 || cc >= w) continue;
                            if (plane[static_cast<std::size_t>(rr) * w + cc] > v) {
                                is_max = false;
                                break;
                            }
                        }
                    }
                    if (is_max) local.emplace_back(v, r, c);
                }
            }
            std::sort(local.begin(), local.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            std::vector<bool> suppressed(plane_n, false);
            for (const auto& t : local) {
                const int r = std::get<1>(t), c = std::get<2>(t);
                if (suppressed[static_cast<std::size_t>(r) * w + c]) continue;
                peaks.push_back({std::get<0>(t), r, c});
                for (int dr = -min_ydistance; dr <= min_ydistance; ++dr) {
                    const int rr = r + dr;
                    if (rr < 0 || rr >= h) continue;
                    for (int dc = -min_xdistance; dc <= min_xdistance; ++dc) {
                        const int cc = c + dc;
                        if (cc >= 0 && cc < w) suppressed[static_cast<std::size_t>(rr) * w + cc] = true;
                    }
                }
            }
        }
        if (has_num_peaks && static_cast<std::size_t>(num_peaks) < peaks.size()) {
            std::stable_sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
                return a.vote > b.vote;
            });
            peaks.resize(static_cast<std::size_t>(num_peaks));
        }
        for (const auto& pk : peaks) {
            all_cands.push_back({pk.vote, pk.column, pk.row, radii[static_cast<std::size_t>(pi)]});
        }
    }

    std::stable_sort(all_cands.begin(), all_cands.end(), [&](const Cand& a, const Cand& b) {
        const double sa = normalize ? (a.vote / a.radius) : a.vote;
        const double sb = normalize ? (b.vote / b.radius) : b.vote;
        return sa > sb;
    });

    const std::size_t limit = has_total_num_peaks ? static_cast<std::size_t>(std::max(0, total_num_peaks))
                                                  : all_cands.size();
    std::vector<Cand> kept;
    for (const auto& cand : all_cands) {
        if (kept.size() >= limit) break;
        bool conflict = false;
        if (min_xdistance != 1 || min_ydistance != 1) {
            for (const auto& prev : kept) {
                if (std::abs(cand.x - prev.x) <= min_xdistance &&
                    std::abs(cand.y - prev.y) <= min_ydistance) {
                    conflict = true;
                    break;
                }
            }
        }
        if (!conflict) kept.push_back(cand);
    }

    const std::size_t k = kept.size();
    WasmArray out_votes = WasmArray::create<double>({k});
    WasmArray out_x = WasmArray::create<std::int32_t>({k});
    WasmArray out_y = WasmArray::create<std::int32_t>({k});
    WasmArray out_r = WasmArray::create<std::int32_t>({k});
    for (std::size_t i = 0; i < k; ++i) {
        out_votes.mut_ptr<double>()[i] = kept[i].vote;
        out_x.mut_ptr<std::int32_t>()[i] = kept[i].x;
        out_y.mut_ptr<std::int32_t>()[i] = kept[i].y;
        out_r.mut_ptr<std::int32_t>()[i] = kept[i].radius;
    }
    std::vector<WasmArray> res;
    res.push_back(std::move(out_votes));
    res.push_back(std::move(out_x));
    res.push_back(std::move(out_y));
    res.push_back(std::move(out_r));
    return res;
}

WasmArray hough_ellipse(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int threshold, double accuracy, int min_size, bool has_max_size, int max_size
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("hough_ellipse requires 2D image");
    }
    const int h = static_cast<int>(view.shape[0]), w = static_cast<int>(view.shape[1]);
    auto mask = to_byte_mask(view);
    const std::optional<int> max_sz = has_max_size ? std::optional<int>(max_size) : std::nullopt;
    auto native = slimcv::hough_ellipse_bounded(mask.data(), mask.size(), h, w,
                                                   threshold, accuracy, min_size, max_sz);
    if (native) {
        if (!native->has_foreground) return WasmArray::create<double>({0, 6});
        const std::size_t m = native->detections.size();
        WasmArray out = WasmArray::create<double>({m, 6});
        double* p = out.mut_ptr<double>();
        for (std::size_t i = 0; i < m; ++i) {
            const auto& d = native->detections[i];
            p[6 * i + 0] = static_cast<double>(d.accumulator);
            p[6 * i + 1] = d.yc;
            p[6 * i + 2] = d.xc;
            p[6 * i + 3] = d.a;
            p[6 * i + 4] = d.b;
            p[6 * i + 5] = d.orientation;
        }
        return out;
    }

    // General Xie-Ji ellipse Hough fallback
    std::vector<std::pair<int, int>> pts;
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            if (mask[static_cast<std::size_t>(r) * w + c]) pts.emplace_back(r, c);
        }
    }
    if (pts.empty()) return WasmArray::create<double>({0, 6});
    const double bin_size = accuracy * accuracy;
    const double min_b2 = static_cast<double>(min_size) * min_size;
    const double max_b2 = has_max_size ? static_cast<double>(max_size) * max_size : std::numeric_limits<double>::infinity();
    std::vector<std::array<double, 6>> detections;
    const std::size_t n = pts.size();
    for (std::size_t p1 = 0; p1 < n; ++p1) {
        const double y1 = pts[p1].first, x1 = pts[p1].second;
        for (std::size_t p2 = 0; p2 < p1; ++p2) {
            const double y2 = pts[p2].first, x2 = pts[p2].second;
            const double dx = x1 - x2, dy = y1 - y2;
            const double d2 = dx * dx + dy * dy;
            const double a = 0.5 * std::sqrt(d2);
            if (a < min_size || (has_max_size && a > max_size)) continue;
            const double xc = 0.5 * (x1 + x2), yc = 0.5 * (y1 + y2);
            std::vector<int> bins;
            for (std::size_t k = 0; k < n; ++k) {
                if (k == p1 || k == p2) continue;
                const double y = pts[k].first, x = pts[k].second;
                const double d = std::hypot(x - xc, y - yc);
                if (d > a) continue;
                const double f2 = (x - x2) * (x - x2) + (y - y2) * (y - y2);
                const double a2 = a * a;
                const double d2c = d * d;
                const double cos2 = std::pow((a2 + d2c - f2) / (2.0 * a * std::max(1e-12, d)), 2);
                const double sin2 = std::max(0.0, 1.0 - cos2);
                if (a2 * sin2 < 1e-12) continue;
                const double b2 = (a2 * d2c * sin2) / (a2 - d2c * cos2);
                if (b2 >= min_b2 && b2 <= max_b2 && std::isfinite(b2)) {
                    bins.push_back(static_cast<int>(std::round(b2 / bin_size)));
                }
            }
            if (bins.empty()) continue;
            std::sort(bins.begin(), bins.end());
            int best_bin = bins[0], best_cnt = 1, cur_cnt = 1;
            for (std::size_t i = 1; i < bins.size(); ++i) {
                if (bins[i] == bins[i - 1]) {
                    cur_cnt++;
                    if (cur_cnt > best_cnt) { best_cnt = cur_cnt; best_bin = bins[i]; }
                } else {
                    cur_cnt = 1;
                }
            }
            if (best_cnt > threshold) {
                const double b = std::sqrt(static_cast<double>(best_bin) * bin_size);
                const double ori = std::atan2(y1 - y2, x1 - x2);
                detections.push_back({static_cast<double>(best_cnt), yc, xc, a, b, ori});
            }
        }
    }
    WasmArray out = WasmArray::create<double>({detections.size(), 6});
    double* p = out.mut_ptr<double>();
    for (std::size_t i = 0; i < detections.size(); ++i) {
        std::copy_n(detections[i].data(), 6, p + 6 * i);
    }
    return out;
}

namespace {

struct HoughLineTables {
    std::vector<double> angles;
    std::vector<double> cosines;
    std::vector<double> sines;
};

HoughLineTables make_hough_line_tables(bool has_theta, const std::vector<double>& theta_js) {
    HoughLineTables tables;
    auto& [angles, cosines, sines] = tables;
    if (has_theta) {
        angles = theta_js;
    } else {
        angles.resize(180);
        for (std::size_t i = 0; i < 180; ++i) {
            angles[i] = -kPi / 2.0 + static_cast<double>(i) * (kPi / 180.0);
        }
    }
    const std::size_t na = angles.size();
    cosines.resize(na);
    sines.resize(na);
    for (std::size_t i = 0; i < na; ++i) {
        cosines[i] = std::cos(angles[i]);
        sines[i] = std::sin(angles[i]);
    }
    return tables;
}

} // namespace

std::vector<WasmArray> hough_line(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    bool has_theta, const std::vector<double>& theta_js
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("hough_line requires 2D image");
    }
    const std::size_t h = view.shape[0], w = view.shape[1];
    const auto [angles, cosines, sines] = make_hough_line_tables(has_theta, theta_js);
    const std::size_t na = angles.size();
    auto mask = to_byte_mask(view);
    const std::size_t offset = static_cast<std::size_t>(std::ceil(std::hypot(static_cast<double>(h), static_cast<double>(w))));
    const std::size_t out_rows = 2 * offset + 1;
    WasmArray acc = WasmArray::create<std::uint64_t>({out_rows, na});

    if (h >= 1 && h <= 4096 && w >= 1 && w <= 4096 && h * w <= 1048576 &&
        na >= 1 && na <= 1024 && h * w * na <= 134217728) {
        const int native_off = slimcv::hough_line_offset(h, w, na);
        if (static_cast<std::size_t>(native_off) == offset) {
            slimcv::hough_line_into(mask.data(), mask.size(), h, w,
                                       cosines.data(), sines.data(), na,
                                       acc.mut_ptr<std::uint64_t>(), acc.numel());
        } else {
            acc = WasmArray::create<std::uint64_t>({static_cast<std::size_t>(2 * native_off + 1), na});
            slimcv::hough_line_into(mask.data(), mask.size(), h, w,
                                       cosines.data(), sines.data(), na,
                                       acc.mut_ptr<std::uint64_t>(), acc.numel());
        }
        const std::size_t actual_rows = acc.shape[0];
        const double actual_off = static_cast<double>(actual_rows / 2);
        std::vector<double> dists(actual_rows);
        for (std::size_t i = 0; i < actual_rows; ++i) {
            dists[i] = -actual_off + static_cast<double>(i);
        }
        std::vector<WasmArray> res;
        res.push_back(std::move(acc));
        res.push_back(WasmArray::from_vector(angles, {na}));
        res.push_back(WasmArray::from_vector(dists, {actual_rows}));
        return res;
    }

    auto* votes = acc.mut_ptr<std::uint64_t>();
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            if (!mask[r * w + c]) continue;
            for (std::size_t ai = 0; ai < na; ++ai) {
                const double d = static_cast<double>(c) * cosines[ai] + static_cast<double>(r) * sines[ai];
                const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(std::round(d)) + static_cast<std::ptrdiff_t>(offset);
                if (idx >= 0 && idx < static_cast<std::ptrdiff_t>(out_rows)) {
                    votes[static_cast<std::size_t>(idx) * na + ai] += 1;
                }
            }
        }
    }
    std::vector<double> dists(out_rows);
    for (std::size_t i = 0; i < out_rows; ++i) dists[i] = -static_cast<double>(offset) + static_cast<double>(i);
    std::vector<WasmArray> res;
    res.push_back(std::move(acc));
    res.push_back(WasmArray::from_vector(angles, {na}));
    res.push_back(WasmArray::from_vector(dists, {out_rows}));
    return res;
}

std::vector<WasmArray> hough_line_peaks(
    std::uintptr_t hs_ptr, int hs_dt, const std::vector<double>& hs_shape_js,
    const std::vector<double>& angles_js, const std::vector<double>& dists_js,
    int min_distance, int min_angle, bool has_threshold, double threshold_val,
    bool has_num_peaks, int num_peaks
) {
    const auto hs = WasmInputView::from_wasm_heap(hs_ptr, hs_dt, hs_shape_js);
    if (hs.shape.size() != 2 || hs.shape[0] != dists_js.size() || hs.shape[1] != angles_js.size()) {
        throw std::invalid_argument("hough_line_peaks shape mismatch");
    }
    const int h = static_cast<int>(hs.shape[0]);
    const int w = static_cast<int>(hs.shape[1]);
    const std::optional<double> thresh = has_threshold ? std::optional<double>(threshold_val) : std::nullopt;
    const int clamped_ang = std::min(min_angle, w);

    std::vector<std::tuple<double, int, int>> peaks;
    if (hs.dtype == WasmDType::UInt64 && h >= 1 && h <= 1024 && w >= 1 && w <= 512 &&
        hs.n < 262144 && min_distance >= 0 && min_distance <= 32 && clamped_ang >= 0 && clamped_ang <= 32) {
        const auto native = slimcv::hough_line_peak_indices(
            hs.as_typed<std::uint64_t>(), hs.n, h, w, min_distance, clamped_ang, thresh);
        for (const auto& pk : native) {
            peaks.emplace_back(static_cast<double>(pk.votes), pk.distance, pk.angle);
        }
    } else {
        auto vals = view_as_const<double>(hs);
        double mx = 0.0;
        for (std::size_t i = 0; i < vals.size(); ++i) mx = std::max(mx, vals[i]);
        const double th = has_threshold ? threshold_val : 0.5 * mx;
        std::vector<std::tuple<double, int, int>> cands;
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                const double v = vals[static_cast<std::size_t>(r) * w + c];
                if (v >= th) cands.emplace_back(v, r, c);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) > std::get<0>(b);
        });
        std::vector<bool> supp(hs.n, false);
        for (const auto& cand : cands) {
            const int r = std::get<1>(cand), c = std::get<2>(cand);
            if (supp[static_cast<std::size_t>(r) * w + c]) continue;
            peaks.push_back(cand);
            for (int dr = -min_distance; dr <= min_distance; ++dr) {
                const int rr = r + dr;
                if (rr < 0 || rr >= h) continue;
                for (int dc = -clamped_ang; dc <= clamped_ang; ++dc) {
                    const int cc = c + dc;
                    if (cc >= 0 && cc < w) supp[static_cast<std::size_t>(rr) * w + cc] = true;
                }
            }
        }
    }

    if (has_num_peaks && static_cast<std::size_t>(num_peaks) < peaks.size()) {
        std::stable_sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) > std::get<0>(b);
        });
        peaks.resize(static_cast<std::size_t>(std::max(0, num_peaks)));
    }

    const std::size_t k = peaks.size();
    WasmArray out_v = WasmArray::create<double>({k});
    WasmArray out_a = WasmArray::create<double>({k});
    WasmArray out_d = WasmArray::create<double>({k});
    for (std::size_t i = 0; i < k; ++i) {
        out_v.mut_ptr<double>()[i] = std::get<0>(peaks[i]);
        out_a.mut_ptr<double>()[i] = angles_js[static_cast<std::size_t>(std::get<2>(peaks[i]))];
        out_d.mut_ptr<double>()[i] = dists_js[static_cast<std::size_t>(std::get<1>(peaks[i]))];
    }
    std::vector<WasmArray> res;
    res.push_back(std::move(out_v));
    res.push_back(std::move(out_a));
    res.push_back(std::move(out_d));
    return res;
}

std::vector<double> probabilistic_hough_line(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    int threshold, int line_length, int line_gap,
    bool has_theta, const std::vector<double>& theta_js,
    bool has_seed, double seed_val
) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("probabilistic_hough_line requires 2D image");
    }
    const int h = static_cast<int>(view.shape[0]), w = static_cast<int>(view.shape[1]);
    auto mask = to_byte_mask(view);
    const auto [angles, cosines, sines] = make_hough_line_tables(has_theta, theta_js);
    const std::size_t na = angles.size();
    const std::size_t fg_count = [&]() {
        const std::uint8_t* mp = mask.data();
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < mask.size(); ++i) cnt += (mp[i] != 0);
        return cnt;
    }();
    if (fg_count == 0) return {};

    std::vector<std::intptr_t> perm(fg_count);
    std::iota(perm.begin(), perm.end(), 0);
    const std::uint64_t seed = has_seed ? static_cast<std::uint64_t>(seed_val) : std::random_device{}();
    std::mt19937_64 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);

    if (h >= 1 && h <= 256 && w >= 1 && w <= 256 && fg_count <= 4096 &&
        na <= 256 && threshold >= 1 && threshold <= 4096 &&
        line_length >= 0 && line_length <= 256 && line_gap >= 0 && line_gap <= 256) {
        const auto segs = slimcv::probabilistic_hough_line_ordered(
            mask.data(), mask.size(), h, w, cosines.data(), sines.data(), na,
            perm.data(), fg_count, threshold, line_length, line_gap);
        std::vector<double> flat;
        flat.reserve(segs.size() * 4);
        for (const auto& seg : segs) {
            flat.push_back(static_cast<double>(seg.first.x));
            flat.push_back(static_cast<double>(seg.first.y));
            flat.push_back(static_cast<double>(seg.second.x));
            flat.push_back(static_cast<double>(seg.second.y));
        }
        return flat;
    }

    // General PPHT fallback for larger images
    std::vector<std::pair<int, int>> pts;
    pts.reserve(fg_count);
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            if (mask[static_cast<std::size_t>(r) * w + c]) pts.emplace_back(c, r);
        }
    }
    const int offset = static_cast<int>(std::ceil(std::hypot(static_cast<double>(h), static_cast<double>(w))));
    const int n_bins = 2 * offset + 1;
    std::vector<int> accum(static_cast<std::size_t>(n_bins) * na, 0);
    std::vector<std::uint8_t> active(mask.data(), mask.data() + mask.size());
    std::vector<double> flat;
    for (std::size_t idx_pos = perm.size(); idx_pos-- > 0;) {
        const auto [x, y] = pts[static_cast<std::size_t>(perm[idx_pos])];
        if (!active[static_cast<std::size_t>(y) * w + x]) continue;
        int max_val = threshold - 1;
        int best_theta = -1;
        for (std::size_t ai = 0; ai < na; ++ai) {
            const int d = static_cast<int>(std::round(x * cosines[ai] + y * sines[ai])) + offset;
            const int v = ++accum[static_cast<std::size_t>(d) * na + ai];
            if (v > max_val) { max_val = v; best_theta = static_cast<int>(ai); }
        }
        if (best_theta < 0) continue;
        const double dx0 = -sines[static_cast<std::size_t>(best_theta)];
        const double dy0 = cosines[static_cast<std::size_t>(best_theta)];
        double step_x = dx0, step_y = dy0;
        const double m = std::max(std::abs(step_x), std::abs(step_y));
        if (m > 0.0) { step_x /= m; step_y /= m; }
        int end_x[2]{x, x}, end_y[2]{y, y};
        for (int dir = 0; dir < 2; ++dir) {
            const double sign = dir == 0 ? -1.0 : 1.0;
            double cx = x, cy = y;
            int gap = 0;
            while (gap <= line_gap) {
                cx += sign * step_x;
                cy += sign * step_y;
                const int ix = static_cast<int>(std::round(cx));
                const int iy = static_cast<int>(std::round(cy));
                if (ix < 0 || ix >= w || iy < 0 || iy >= h) break;
                if (active[static_cast<std::size_t>(iy) * w + ix]) {
                    end_x[dir] = ix;
                    end_y[dir] = iy;
                    gap = 0;
                } else {
                    gap++;
                }
            }
        }
        const bool good = std::abs(end_x[1] - end_x[0]) >= line_length ||
                          std::abs(end_y[1] - end_y[0]) >= line_length;
        for (int dir = 0; dir < 2; ++dir) {
            const double sign = dir == 0 ? -1.0 : 1.0;
            double cx = x, cy = y;
            while (true) {
                const int ix = static_cast<int>(std::round(cx));
                const int iy = static_cast<int>(std::round(cy));
                if (ix < 0 || ix >= w || iy < 0 || iy >= h) break;
                if (active[static_cast<std::size_t>(iy) * w + ix]) {
                    if (good) {
                        for (std::size_t ai = 0; ai < na; ++ai) {
                            const int d = static_cast<int>(std::round(ix * cosines[ai] + iy * sines[ai])) + offset;
                            accum[static_cast<std::size_t>(d) * na + ai] -= 1;
                        }
                    }
                    active[static_cast<std::size_t>(iy) * w + ix] = 0;
                }
                if (ix == end_x[dir] && iy == end_y[dir]) break;
                cx += sign * step_x;
                cy += sign * step_y;
            }
        }
        if (good) {
            flat.push_back(static_cast<double>(end_x[0]));
            flat.push_back(static_cast<double>(end_y[0]));
            flat.push_back(static_cast<double>(end_x[1]));
            flat.push_back(static_cast<double>(end_y[1]));
        }
    }
    return flat;
}

} // namespace slimcv::wasm::transform

EMSCRIPTEN_BINDINGS(slimcv_transform) {
    using namespace emscripten;
    using namespace slimcv::wasm::transform;

    class_<TransformRadonResult>("transform_RadonResult")
        .property("sinogram", &TransformRadonResult::sinogram)
        .property("outsideCircle", &TransformRadonResult::outside_circle);

    function("transform_projective_apply", &projective_apply);
    function("transform_epipolar_lines", &epipolar_lines);
    function("transform_epipolar_residuals", &epipolar_residuals);
    function("transform_epipolar_constraints", &epipolar_constraints);
    function("transform_epipolar_matrix", &epipolar_matrix);
    function("transform_polynomial_apply", &polynomial_apply);
    function("transform_polynomial_constraints", &polynomial_constraints);
    function("transform_piecewise_affine_fit", &piecewise_affine_fit);
    function("transform_piecewise_affine_apply", &piecewise_affine_apply);
    function("transform_thin_plate_spline_fit", &thin_plate_spline_fit);
    function("transform_thin_plate_spline_apply", &thin_plate_spline_apply);

    function("transform_warp_sample", &warp_sample);
    function("transform_warp_map_coords", &warp_map_coords);
    function("transform_warp_coords", &warp_coords);

    function("transform_resize", &resize);
    function("transform_resize_local_mean", &resize_local_mean);
    function("transform_downscale_local_mean", &downscale_local_mean);
    function("transform_gaussian_smooth", &gaussian_smooth);

    function("transform_integral_image", &integral_image);
    function("transform_integrate", &integrate);
    function("transform_frt2", &frt2);
    function("transform_ifrt2", &ifrt2);
    function("transform_order_angles_golden_ratio", &order_angles_golden_ratio);

    function("transform_radon", &radon);
    function("transform_iradon", &iradon);
    function("transform_iradon_sart", &iradon_sart);

    function("transform_hough_circle", &hough_circle);
    function("transform_hough_circle_peaks", &hough_circle_peaks);
    function("transform_hough_ellipse", &hough_ellipse);
    function("transform_hough_line", &hough_line);
    function("transform_hough_line_peaks", &hough_line_peaks);
    function("transform_probabilistic_hough_line", &probabilistic_hough_line);
}
