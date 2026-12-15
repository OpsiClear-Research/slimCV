#include "slimcv/poisson_inpaint.hpp"
#include "slimcv/fft.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

namespace slimcv {
namespace {

inline double dot_vec(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline double norm2_vec(const std::vector<double>& a) noexcept {
    return std::sqrt(dot_vec(a, a));
}

std::vector<double> solve_pcg_with_amg(
    const sparse::CsrMatrix& A,
    const sparse::AmgPreconditioner& amg,
    const std::vector<double>& b,
    std::size_t max_iter = 1000,
    double tol = 1e-12,
    const std::vector<double>* x_init = nullptr) {
    const std::size_t n = A.rows;
    if (n == 0) return {};
    const double b_norm = norm2_vec(b);
    if (b_norm == 0.0) {
        return std::vector<double>(n, 0.0);
    }
    const double target = std::max(1e-13 * b_norm, std::min(tol, tol * b_norm));

    std::vector<double> x(n, 0.0);
    std::vector<double> r = b;
    std::vector<double> Ap(n, 0.0);
    if (x_init != nullptr && x_init->size() == n) {
        x = *x_init;
        sparse::csr_spmv(A, x, Ap);
        for (std::size_t i = 0; i < n; ++i) {
            r[i] = b[i] - Ap[i];
        }
        if (norm2_vec(r) <= target) {
            return x;
        }
    }
    std::vector<double> z(n, 0.0);
    amg.apply(r, z);
    std::vector<double> p = z;
    double rz_old = dot_vec(r, z);

    for (std::size_t iter = 0; iter < max_iter; ++iter) {
        sparse::csr_spmv(A, p, Ap);
        const double pAp = dot_vec(p, Ap);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            break;
        }
        const double alpha = rz_old / pAp;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        if (norm2_vec(r) <= target) {
            sparse::csr_spmv(A, x, Ap);
            double res_sq = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = b[i] - Ap[i];
                res_sq += r[i] * r[i];
            }
            if (std::sqrt(res_sq) <= target) {
                break;
            }
            amg.apply(r, z);
            p = z;
            rz_old = dot_vec(r, z);
            continue;
        }
        amg.apply(r, z);
        const double rz_new = dot_vec(r, z);
        if (!std::isfinite(rz_new) || rz_old == 0.0) {
            break;
        }
        const double beta = rz_new / rz_old;
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }
    return x;
}

bool try_gpu_gmg_smooth_solve(
    slimcv::gpu::GpuBackend backend,
    const sparse::CsrMatrix& A,
    const std::vector<double>& rhs,
    const std::vector<std::size_t>& omega_ry,
    const std::vector<std::size_t>& omega_rx,
    std::size_t box_h,
    std::size_t box_w,
    std::vector<double>& sol_out,
    bool& converged_out,
    bool& has_warm_start) {
    converged_out = false;
    has_warm_start = false;
    const std::size_t K = omega_ry.size();
    if (K == 0 || box_h < 2 || box_w < 2) return false;
    constexpr std::size_t int_lim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (box_h > int_lim / box_w) return false;
    const std::size_t box_n = box_h * box_w;
    if (box_n > std::max<std::size_t>(K * 16, 65536)) return false;

    const double b_norm = norm2_vec(rhs);
    if (b_norm == 0.0) {
        sol_out.assign(K, 0.0);
        converged_out = true;
        return true;
    }
    const double target = std::max(1e-13 * b_norm, std::min(1e-12, 1e-12 * b_norm));

    std::vector<double> rhs_box(box_n, 0.0);
    for (std::size_t k = 0; k < K; ++k) {
        rhs_box[omega_ry[k] * box_w + omega_rx[k]] = rhs[k];
    }
    std::vector<double> u_box(box_n, 0.0);

    bool ok = false;
    if (box_h >= 4 && box_w >= 4) {
        const std::size_t hc = box_h / 2;
        const std::size_t wc = box_w / 2;
        std::vector<double> rhs_c(hc * wc, 0.0);
        for (std::size_t rc = 0; rc < hc; ++rc) {
            const std::size_t r0 = 2 * rc;
            const std::size_t r1 = std::min(r0 + 1, box_h - 1);
            for (std::size_t cc = 0; cc < wc; ++cc) {
                const std::size_t c0 = 2 * cc;
                const std::size_t c1 = std::min(c0 + 1, box_w - 1);
                rhs_c[rc * wc + cc] = 0.25 * (
                    rhs_box[r0 * box_w + c0] + rhs_box[r0 * box_w + c1] +
                    rhs_box[r1 * box_w + c0] + rhs_box[r1 * box_w + c1]);
            }
        }
        std::vector<double> u_c(hc * wc, 0.0);
        const double inv_h2_c = 0.25;
        for (int s = 0; s < 16; ++s) {
            for (int color = 0; color < 2; ++color) {
                for (std::size_t row = 0; row < hc; ++row) {
                    for (std::size_t col = (static_cast<std::size_t>(color) ^ (row & 1u)) & 1u;
                         col < wc; col += 2) {
                        const std::size_t idx = row * wc + col;
                        double nbr = 0.0;
                        if (row > 0) nbr += u_c[idx - wc];
                        if (row + 1 < hc) nbr += u_c[idx + wc];
                        if (col > 0) nbr += u_c[idx - 1];
                        if (col + 1 < wc) nbr += u_c[idx + 1];
                        u_c[idx] = (rhs_c[idx] + inv_h2_c * nbr) / (4.0 * inv_h2_c);
                    }
                }
            }
        }
        ok = (backend == slimcv::gpu::GpuBackend::cuda)
            ? pipeline::backend::cuda_gmg_rb_smooth(
                  u_box.data(), rhs_box.data(), pipeline::DType::f64,
                  box_h, box_w, 0.0, 1.0, 1.0, 1.0, true, 16,
                  u_c.data(), hc, wc)
            : pipeline::backend::vulkan_gmg_rb_smooth(
                  u_box.data(), rhs_box.data(), pipeline::DType::f64,
                  box_h, box_w, 0.0, 1.0, 1.0, 1.0, true, 16,
                  u_c.data(), hc, wc);
    } else {
        ok = (backend == slimcv::gpu::GpuBackend::cuda)
            ? pipeline::backend::cuda_gmg_rb_smooth(
                  u_box.data(), rhs_box.data(), pipeline::DType::f64,
                  box_h, box_w, 0.0, 1.0, 1.0, 1.0, true, 16)
            : pipeline::backend::vulkan_gmg_rb_smooth(
                  u_box.data(), rhs_box.data(), pipeline::DType::f64,
                  box_h, box_w, 0.0, 1.0, 1.0, 1.0, true, 16);
    }
    if (!ok) {
        return false;
    }

    std::vector<double> cand(K);
    for (std::size_t k = 0; k < K; ++k) {
        const double v = u_box[omega_ry[k] * box_w + omega_rx[k]];
        if (!std::isfinite(v)) return false;
        cand[k] = v;
    }

    std::vector<double> Ax(K, 0.0);
    sparse::csr_spmv(A, cand, Ax);
    const double xAx = dot_vec(cand, Ax);
    const double xr = dot_vec(cand, rhs);
    if (xAx > 0.0 && xr > 0.0 && std::isfinite(xAx) && std::isfinite(xr)) {
        const double alpha = xr / xAx;
        for (std::size_t k = 0; k < K; ++k) {
            cand[k] *= alpha;
        }
        for (std::size_t k = 0; k < K; ++k) {
            Ax[k] *= alpha;
        }
    }

    double res_sq = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        const double rk = rhs[k] - Ax[k];
        res_sq += rk * rk;
    }
    const double r_norm = std::sqrt(res_sq);
    if (!std::isfinite(r_norm)) {
        return false;
    }
    if (r_norm <= target) {
        sol_out = std::move(cand);
        converged_out = true;
        return true;
    }
    if (r_norm < b_norm) {
        sol_out = std::move(cand);
        has_warm_start = true;
        return true;
    }
    return false;
}

template <typename T>
double sample_src_channel(
    const T* src,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t channels,
    std::ptrdiff_t sy,
    std::ptrdiff_t sx,
    std::size_t c,
    bool monochrome) {
    const std::size_t cy = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(sy, 0, static_cast<std::ptrdiff_t>(src_h) - 1));
    const std::size_t cx = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(sx, 0, static_cast<std::ptrdiff_t>(src_w) - 1));
    const T* px = src + (cy * src_w + cx) * channels;
    if (!monochrome || channels < 3) {
        return static_cast<double>(px[c]);
    }
    return 0.299 * static_cast<double>(px[0]) +
           0.587 * static_cast<double>(px[1]) +
           0.114 * static_cast<double>(px[2]);
}

template <typename T>
double sample_dst_channel(
    const T* dst,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t dy,
    std::ptrdiff_t dx,
    std::size_t c) {
    const std::size_t cy = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(dy, 0, static_cast<std::ptrdiff_t>(dst_h) - 1));
    const std::size_t cx = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(dx, 0, static_cast<std::ptrdiff_t>(dst_w) - 1));
    return static_cast<double>(dst[(cy * dst_w + cx) * channels + c]);
}

template <typename T>
bool poisson_blend_impl(
    const T* src,
    const T* dst,
    const std::uint8_t* mask,
    T* out,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t center_y,
    std::ptrdiff_t center_x,
    PoissonBlendMethod method) {
    if (!src || !dst || !mask || !out) return false;
    if (src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0 || channels == 0) return false;

    const std::size_t dst_pixels = dst_h * dst_w;
    if (out != dst) {
        std::copy_n(dst, dst_pixels * channels, out);
    }

    // Bounding box of mask in src
    std::size_t my0 = src_h, my1 = 0, mx0 = src_w, mx1 = 0;
    for (std::size_t y = 0; y < src_h; ++y) {
        for (std::size_t x = 0; x < src_w; ++x) {
            if (mask[y * src_w + x] != 0) {
                my0 = std::min(my0, y);
                my1 = std::max(my1, y + 1);
                mx0 = std::min(mx0, x);
                mx1 = std::max(mx1, x + 1);
            }
        }
    }
    if (my0 >= my1 || mx0 >= mx1) {
        return true; // Empty mask: output equals dst
    }

    const std::size_t mask_h = my1 - my0;
    const std::size_t mask_w = mx1 - mx0;
    const std::ptrdiff_t off_y = center_y - static_cast<std::ptrdiff_t>(mask_h / 2) - static_cast<std::ptrdiff_t>(my0);
    const std::ptrdiff_t off_x = center_x - static_cast<std::ptrdiff_t>(mask_w / 2) - static_cast<std::ptrdiff_t>(mx0);

    // Clipped bounding box in dst
    const std::ptrdiff_t raw_y0 = static_cast<std::ptrdiff_t>(my0) + off_y;
    const std::ptrdiff_t raw_y1 = static_cast<std::ptrdiff_t>(my1) + off_y;
    const std::ptrdiff_t raw_x0 = static_cast<std::ptrdiff_t>(mx0) + off_x;
    const std::ptrdiff_t raw_x1 = static_cast<std::ptrdiff_t>(mx1) + off_x;

    const std::ptrdiff_t clip_y0 = std::max<std::ptrdiff_t>(0, raw_y0);
    const std::ptrdiff_t clip_y1 = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(dst_h), raw_y1);
    const std::ptrdiff_t clip_x0 = std::max<std::ptrdiff_t>(0, raw_x0);
    const std::ptrdiff_t clip_x1 = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(dst_w), raw_x1);

    if (clip_y0 >= clip_y1 || clip_x0 >= clip_x1) {
        return true; // Mask falls completely outside dst
    }

    const std::size_t by0 = static_cast<std::size_t>(clip_y0);
    const std::size_t by1 = static_cast<std::size_t>(clip_y1);
    const std::size_t bx0 = static_cast<std::size_t>(clip_x0);
    const std::size_t bx1 = static_cast<std::size_t>(clip_x1);
    const std::size_t box_h = by1 - by0;
    const std::size_t box_w = bx1 - bx0;
    const std::size_t box_n = box_h * box_w;

    std::vector<std::int64_t> omega_id(box_n, -1);
    std::vector<std::size_t> omega_ry;
    std::vector<std::size_t> omega_rx;
    omega_ry.reserve(box_n);
    omega_rx.reserve(box_n);

    for (std::size_t ry = 0; ry < box_h; ++ry) {
        const std::ptrdiff_t dy = static_cast<std::ptrdiff_t>(by0 + ry);
        const std::size_t sy = static_cast<std::size_t>(dy - off_y);
        for (std::size_t rx = 0; rx < box_w; ++rx) {
            const std::ptrdiff_t dx = static_cast<std::ptrdiff_t>(bx0 + rx);
            const std::size_t sx = static_cast<std::size_t>(dx - off_x);
            if (mask[sy * src_w + sx] != 0) {
                const std::int64_t id = static_cast<std::int64_t>(omega_ry.size());
                omega_id[ry * box_w + rx] = id;
                omega_ry.push_back(ry);
                omega_rx.push_back(rx);
            }
        }
    }

    const std::size_t K = omega_ry.size();
    if (K == 0) {
        return true;
    }

    const bool is_monochrome = (method == PoissonBlendMethod::monochrome);
    const bool is_mixed = (method == PoissonBlendMethod::mixed);

    constexpr std::ptrdiff_t kDr[4] = {-1, 0, 0, 1};
    constexpr std::ptrdiff_t kDc[4] = {0, -1, 1, 0};

    auto compute_rhs_at = [&](std::size_t ry, std::size_t rx, std::size_t c) -> double {
        const std::ptrdiff_t dy = static_cast<std::ptrdiff_t>(by0 + ry);
        const std::ptrdiff_t dx = static_cast<std::ptrdiff_t>(bx0 + rx);
        const std::ptrdiff_t sy = dy - off_y;
        const std::ptrdiff_t sx = dx - off_x;

        const double g_p = sample_src_channel(src, src_h, src_w, channels, sy, sx, c, is_monochrome);
        const double f_p = sample_dst_channel(dst, dst_h, dst_w, channels, dy, dx, c);

        double rhs = 0.0;
        for (int n = 0; n < 4; ++n) {
            const std::ptrdiff_t nry = static_cast<std::ptrdiff_t>(ry) + kDr[n];
            const std::ptrdiff_t nrx = static_cast<std::ptrdiff_t>(rx) + kDc[n];
            const std::ptrdiff_t ndy = dy + kDr[n];
            const std::ptrdiff_t ndx = dx + kDc[n];
            const std::ptrdiff_t nsy = sy + kDr[n];
            const std::ptrdiff_t nsx = sx + kDc[n];

            const double g_q = sample_src_channel(src, src_h, src_w, channels, nsy, nsx, c, is_monochrome);
            const double f_q = sample_dst_channel(dst, dst_h, dst_w, channels, ndy, ndx, c);

            double v_pq = g_p - g_q;
            if (is_mixed) {
                const double d_pq = f_p - f_q;
                if (std::abs(d_pq) > std::abs(v_pq)) {
                    v_pq = d_pq;
                }
            }
            rhs += v_pq;

            const bool in_omega = (nry >= 0 && nry < static_cast<std::ptrdiff_t>(box_h) &&
                                   nrx >= 0 && nrx < static_cast<std::ptrdiff_t>(box_w) &&
                                   omega_id[static_cast<std::size_t>(nry) * box_w + static_cast<std::size_t>(nrx)] >= 0);
            if (!in_omega) {
                rhs += f_q;
            }
        }
        return rhs;
    };

    const bool use_dst_fast = (K == box_n && box_h >= 2 && box_w >= 2);
    if (use_dst_fast) {
        std::vector<double> eig_y(box_h);
        std::vector<double> eig_x(box_w);
        const double pi = std::numbers::pi;
        for (std::size_t ky = 0; ky < box_h; ++ky) {
            const double s = std::sin(pi * static_cast<double>(ky + 1) / (2.0 * static_cast<double>(box_h + 1)));
            eig_y[ky] = 4.0 * s * s;
        }
        for (std::size_t kx = 0; kx < box_w; ++kx) {
            const double s = std::sin(pi * static_cast<double>(kx + 1) / (2.0 * static_cast<double>(box_w + 1)));
            eig_x[kx] = 4.0 * s * s;
        }

        const std::size_t shape[2] = {box_h, box_w};
        std::vector<double> rhs(box_n);
        std::vector<double> spec(box_n);
        std::vector<double> sol(box_n);

        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t ry = 0; ry < box_h; ++ry) {
                for (std::size_t rx = 0; rx < box_w; ++rx) {
                    rhs[ry * box_w + rx] = compute_rhs_at(ry, rx, c);
                }
            }
            dstn_into(rhs.data(), spec.data(), shape, {}, 1, DctNorm::ortho);
            for (std::size_t ky = 0; ky < box_h; ++ky) {
                const double ey = eig_y[ky];
                for (std::size_t kx = 0; kx < box_w; ++kx) {
                    spec[ky * box_w + kx] /= (ey + eig_x[kx]);
                }
            }
            idstn_into(spec.data(), sol.data(), shape, {}, 1, DctNorm::ortho);

            for (std::size_t ry = 0; ry < box_h; ++ry) {
                const std::size_t dy = by0 + ry;
                for (std::size_t rx = 0; rx < box_w; ++rx) {
                    const std::size_t dx = bx0 + rx;
                    out[(dy * dst_w + dx) * channels + c] = static_cast<T>(sol[ry * box_w + rx]);
                }
            }
        }
        return true;
    }

    // Arbitrary mask: build canonical CSR matrix directly in sorted column order
    sparse::CsrMatrix A;
    A.rows = K;
    A.cols = K;
    A.indptr.resize(K + 1, 0);
    A.indices.reserve(K * 5);
    A.data.reserve(K * 5);

    for (std::size_t k = 0; k < K; ++k) {
        const std::size_t ry = omega_ry[k];
        const std::size_t rx = omega_rx[k];
        if (ry > 0) {
            const std::int64_t nid = omega_id[(ry - 1) * box_w + rx];
            if (nid >= 0) {
                A.indices.push_back(nid);
                A.data.push_back(-1.0);
            }
        }
        if (rx > 0) {
            const std::int64_t nid = omega_id[ry * box_w + (rx - 1)];
            if (nid >= 0) {
                A.indices.push_back(nid);
                A.data.push_back(-1.0);
            }
        }
        A.indices.push_back(static_cast<std::int64_t>(k));
        A.data.push_back(4.0);
        if (rx + 1 < box_w) {
            const std::int64_t nid = omega_id[ry * box_w + (rx + 1)];
            if (nid >= 0) {
                A.indices.push_back(nid);
                A.data.push_back(-1.0);
            }
        }
        if (ry + 1 < box_h) {
            const std::int64_t nid = omega_id[(ry + 1) * box_w + rx];
            if (nid >= 0) {
                A.indices.push_back(nid);
                A.data.push_back(-1.0);
            }
        }
        A.indptr[k + 1] = static_cast<std::int64_t>(A.indices.size());
    }

    const auto gpu_backend = slimcv::gpu::select_gpu_backend(K, 262144);
    std::unique_ptr<sparse::AmgPreconditioner> amg;
    std::vector<double> rhs(K);
    std::vector<double> sol;
    for (std::size_t c = 0; c < channels; ++c) {
        for (std::size_t k = 0; k < K; ++k) {
            rhs[k] = compute_rhs_at(omega_ry[k], omega_rx[k], c);
        }
        bool converged = false;
        bool has_warm_start = false;
        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            try_gpu_gmg_smooth_solve(
                gpu_backend, A, rhs, omega_ry, omega_rx, box_h, box_w, sol, converged, has_warm_start);
        }
        if (!converged) {
            if (!amg) {
                amg = std::make_unique<sparse::AmgPreconditioner>(A);
            }
            sol = solve_pcg_with_amg(A, *amg, rhs, 1000, 1e-12, has_warm_start ? &sol : nullptr);
        }
        for (std::size_t k = 0; k < K; ++k) {
            const std::size_t dy = by0 + omega_ry[k];
            const std::size_t dx = bx0 + omega_rx[k];
            out[(dy * dst_w + dx) * channels + c] = static_cast<T>(sol[k]);
        }
    }
    return true;
}

} // namespace

bool poisson_blend_into(
    const double* src,
    const double* dst,
    const std::uint8_t* mask,
    double* out,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t center_y,
    std::ptrdiff_t center_x,
    PoissonBlendMethod method) {
    return poisson_blend_impl<double>(src, dst, mask, out, src_h, src_w, dst_h, dst_w, channels, center_y, center_x, method);
}

bool poisson_blend_into(
    const float* src,
    const float* dst,
    const std::uint8_t* mask,
    float* out,
    std::size_t src_h,
    std::size_t src_w,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    std::ptrdiff_t center_y,
    std::ptrdiff_t center_x,
    PoissonBlendMethod method) {
    return poisson_blend_impl<float>(src, dst, mask, out, src_h, src_w, dst_h, dst_w, channels, center_y, center_x, method);
}

} // namespace slimcv
