#include "slimcv/deconvolve_admm.hpp"
#include "slimcv/fft.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

std::size_t checked_shape_numel(std::span<const std::size_t> shape, const char* name) {
    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " requires 2D or 3D arrays");
    }
    std::size_t total = 1;
    for (std::size_t d : shape) {
        if (d == 0) {
            throw std::invalid_argument(std::string(name) + " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::size_t>::max() / d) {
            throw std::overflow_error(std::string(name) + " size overflows size_t");
        }
        total *= d;
    }
    return total;
}

void validate_finite(const double* ptr, std::size_t n, const char* what) {
    if (!ptr) {
        throw std::invalid_argument(std::string(what) + " pointer must be non-null");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::domain_error(std::string(what) + " contains non-finite values");
        }
    }
}

std::size_t reflect_coord(std::ptrdiff_t pos, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    const std::ptrdiff_t period = 2 * n;
    std::ptrdiff_t m = pos % period;
    if (m < 0) m += period;
    return static_cast<std::size_t>(m < n ? m : (period - 1 - m));
}

struct Box3D {
    std::size_t ndim = 2;
    std::array<std::size_t, 3> dims{1, 1, 1};
    std::array<std::size_t, 3> strides{0, 0, 1};

    explicit Box3D(std::span<const std::size_t> shape) : ndim(shape.size()) {
        if (ndim == 2) {
            dims = {1, shape[0], shape[1]};
            strides = {shape[0] * shape[1], shape[1], 1};
        } else {
            dims = {shape[0], shape[1], shape[2]};
            strides = {shape[1] * shape[2], shape[2], 1};
        }
    }

    std::size_t idx(std::size_t z, std::size_t y, std::size_t x) const noexcept {
        return z * strides[0] + y * strides[1] + x;
    }
};

std::vector<std::size_t> make_fft_shape(const Box3D& img, const Box3D& psf, bool pad_double) {
    std::vector<std::size_t> fshape;
    const std::size_t start = (img.ndim == 2) ? 1 : 0;
    for (std::size_t d = start; d < 3; ++d) {
        const std::size_t extra = pad_double ? (2 * psf.dims[d]) : (psf.dims[d] - 1);
        fshape.push_back(next_fast_len(img.dims[d] + extra, true));
    }
    return fshape;
}

std::size_t complex_spectrum_size(std::span<const std::size_t> fshape) {
    std::size_t n = fshape.back() / 2 + 1;
    for (std::size_t d = 0; d + 1 < fshape.size(); ++d) {
        n *= fshape[d];
    }
    return n;
}

void scatter_psf_centered(
    const double* psf,
    const Box3D& pbox,
    double psf_scale,
    double* dst,
    const Box3D& fbox) {
    std::fill(dst, dst + fbox.dims[0] * fbox.dims[1] * fbox.dims[2], 0.0);
    const std::size_t cz = (pbox.dims[0] - 1) / 2;
    const std::size_t cy = (pbox.dims[1] - 1) / 2;
    const std::size_t cx = (pbox.dims[2] - 1) / 2;

    for (std::size_t kz = 0; kz < pbox.dims[0]; ++kz) {
        const std::size_t fz = (kz + fbox.dims[0] - cz) % fbox.dims[0];
        for (std::size_t ky = 0; ky < pbox.dims[1]; ++ky) {
            const std::size_t fy = (ky + fbox.dims[1] - cy) % fbox.dims[1];
            for (std::size_t kx = 0; kx < pbox.dims[2]; ++kx) {
                const std::size_t fx = (kx + fbox.dims[2] - cx) % fbox.dims[2];
                dst[fbox.idx(fz, fy, fx)] = psf[pbox.idx(kz, ky, kx)] * psf_scale;
            }
        }
    }
}

double taper_weight_1d(std::size_t k, std::size_t pad_before, std::size_t len, std::size_t full, std::size_t keep_margin) {
    if (k >= pad_before && k < pad_before + len) {
        return 1.0;
    }
    std::size_t dist = 0;
    std::size_t max_dist = 1;
    if (k < pad_before) {
        dist = pad_before - k;
        max_dist = pad_before;
    } else {
        dist = k - (pad_before + len - 1);
        max_dist = full - (pad_before + len);
    }
    if (dist <= keep_margin || max_dist <= keep_margin) {
        return 1.0;
    }
    const double t = static_cast<double>(dist - keep_margin) / static_cast<double>(max_dist - keep_margin);
    return 0.5 * (1.0 + std::cos(kPi * std::clamp(t, 0.0, 1.0)));
}

void fill_reflective_padded(
    const double* image,
    const Box3D& ibox,
    double* dst,
    const Box3D& fbox,
    const std::array<std::size_t, 3>& pad_before,
    const std::array<std::size_t, 3>& keep_margin,
    double img_mean,
    bool apply_taper) {
    for (std::size_t fz = 0; fz < fbox.dims[0]; ++fz) {
        const std::size_t iz = (ibox.ndim == 3)
            ? reflect_coord(static_cast<std::ptrdiff_t>(fz) - static_cast<std::ptrdiff_t>(pad_before[0]), ibox.dims[0])
            : 0;
        const double wz = (apply_taper && ibox.ndim == 3)
            ? taper_weight_1d(fz, pad_before[0], ibox.dims[0], fbox.dims[0], keep_margin[0])
            : 1.0;
        for (std::size_t fy = 0; fy < fbox.dims[1]; ++fy) {
            const std::size_t iy = reflect_coord(
                static_cast<std::ptrdiff_t>(fy) - static_cast<std::ptrdiff_t>(pad_before[1]), ibox.dims[1]);
            const double wy = apply_taper
                ? taper_weight_1d(fy, pad_before[1], ibox.dims[1], fbox.dims[1], keep_margin[1])
                : 1.0;
            for (std::size_t fx = 0; fx < fbox.dims[2]; ++fx) {
                const std::size_t ix = reflect_coord(
                    static_cast<std::ptrdiff_t>(fx) - static_cast<std::ptrdiff_t>(pad_before[2]), ibox.dims[2]);
                const double wx = apply_taper
                    ? taper_weight_1d(fx, pad_before[2], ibox.dims[2], fbox.dims[2], keep_margin[2])
                    : 1.0;
                const double val = image[ibox.idx(iz, iy, ix)];
                const double w = wz * wy * wx;
                dst[fbox.idx(fz, fy, fx)] = apply_taper ? (img_mean + w * (val - img_mean)) : val;
            }
        }
    }
}

void crop_region(
    const double* src,
    const Box3D& fbox,
    double* dst,
    const Box3D& ibox,
    const std::array<std::size_t, 3>& offset) {
    for (std::size_t z = 0; z < ibox.dims[0]; ++z) {
        for (std::size_t y = 0; y < ibox.dims[1]; ++y) {
            const double* row = src + fbox.idx(offset[0] + z, offset[1] + y, offset[2]);
            std::copy_n(row, ibox.dims[2], dst + ibox.idx(z, y, 0));
        }
    }
}

void convolve_fft(
    const double* in_real,
    const std::vector<std::complex<double>>& H_hat,
    std::span<const std::size_t> fshape,
    std::vector<std::complex<double>>& spec_buf,
    double* out_real,
    bool adjoint) {
    rfftn_into(in_real, spec_buf.data(), fshape);
    const std::size_t n_spec = spec_buf.size();
    if (adjoint) {
        for (std::size_t i = 0; i < n_spec; ++i) {
            spec_buf[i] *= std::conj(H_hat[i]);
        }
    } else {
        for (std::size_t i = 0; i < n_spec; ++i) {
            spec_buf[i] *= H_hat[i];
        }
    }
    irfftn_into(spec_buf.data(), out_real, fshape);
}

} // namespace

std::vector<double> richardson_lucy_3d(
    const double* image,
    std::span<const std::size_t> image_shape,
    const double* psf,
    std::span<const std::size_t> psf_shape,
    const RichardsonLucy3DOptions& options) {
    const std::size_t img_n = checked_shape_numel(image_shape, "richardson_lucy_3d");
    const std::size_t psf_n = checked_shape_numel(psf_shape, "richardson_lucy_3d");
    if (image_shape.size() != psf_shape.size()) {
        throw std::invalid_argument("richardson_lucy_3d image and psf must have matching rank");
    }
    if (!std::isfinite(options.eps) || options.eps <= 0.0) {
        throw std::invalid_argument("richardson_lucy_3d eps must be finite and strictly positive");
    }

    validate_finite(image, img_n, "richardson_lucy_3d image");
    validate_finite(psf, psf_n, "richardson_lucy_3d psf");

    double img_min = image[0];
    double img_max = image[0];
    double img_sum = 0.0;
    for (std::size_t i = 0; i < img_n; ++i) {
        img_min = std::min(img_min, image[i]);
        img_max = std::max(img_max, image[i]);
        img_sum += std::max(0.0, image[i]);
    }
    if (img_min < -1e-9) {
        throw std::domain_error("richardson_lucy_3d image must be non-negative");
    }

    double psf_sum = 0.0;
    for (std::size_t i = 0; i < psf_n; ++i) {
        if (psf[i] < 0.0) {
            throw std::domain_error("richardson_lucy_3d psf must be non-negative");
        }
        psf_sum += psf[i];
    }
    if (psf_sum <= 1e-15) {
        throw std::domain_error("richardson_lucy_3d psf must have positive sum");
    }

    std::vector<double> result(img_n);
    if (options.num_iter == 0) {
        for (std::size_t i = 0; i < img_n; ++i) {
            double v = std::max(0.0, image[i]);
            if (options.clip && img_max <= 1.0 + 1e-6) {
                v = std::clamp(v, 0.0, 1.0);
            }
            result[i] = v;
        }
        return result;
    }

    const Box3D ibox(image_shape);
    const Box3D pbox(psf_shape);
    const std::vector<std::size_t> fshape = make_fft_shape(ibox, pbox, options.reflective_bc);
    const Box3D fbox(fshape);
    const std::size_t f_n = fbox.dims[0] * fbox.dims[1] * fbox.dims[2];
    const std::size_t spec_n = complex_spectrum_size(fshape);

    std::vector<double> work(f_n, 0.0);
    scatter_psf_centered(psf, pbox, 1.0 / psf_sum, work.data(), fbox);

    std::vector<std::complex<double>> H_hat(spec_n);
    std::vector<std::complex<double>> spec_buf(spec_n);
    rfftn_into(work.data(), H_hat.data(), fshape);

    std::array<std::size_t, 3> pad_before{0, 0, 0};
    std::array<std::size_t, 3> keep_margin{0, 0, 0};
    const double img_mean = std::max(img_sum / static_cast<double>(img_n), options.eps);

    std::vector<double> obs(f_n, 0.0);
    if (options.reflective_bc) {
        for (std::size_t d = 0; d < 3; ++d) {
            pad_before[d] = (fbox.dims[d] - ibox.dims[d]) / 2;
            keep_margin[d] = (d == 0 && ibox.ndim == 2) ? 0 : (pbox.dims[d] / 2);
        }
        fill_reflective_padded(image, ibox, obs.data(), fbox, pad_before, keep_margin, img_mean, true);
        for (double& v : obs) {
            v = std::max(0.0, v);
        }
    } else {
        for (std::size_t z = 0; z < ibox.dims[0]; ++z) {
            for (std::size_t y = 0; y < ibox.dims[1]; ++y) {
                const double* row = image + ibox.idx(z, y, 0);
                double* dst_row = obs.data() + fbox.idx(z, y, 0);
                for (std::size_t x = 0; x < ibox.dims[2]; ++x) {
                    dst_row[x] = std::max(0.0, row[x]);
                }
            }
        }
    }

    std::vector<double> x_cur(f_n, 0.0);
    if (options.reflective_bc) {
        std::fill(x_cur.begin(), x_cur.end(), img_mean);
    } else {
        for (std::size_t z = 0; z < ibox.dims[0]; ++z) {
            for (std::size_t y = 0; y < ibox.dims[1]; ++y) {
                std::fill_n(x_cur.data() + fbox.idx(z, y, 0), ibox.dims[2], img_mean);
            }
        }
    }

    std::vector<double> x_prev;
    std::vector<double> y_ext(f_n, 0.0);
    std::vector<double> g_prev;
    std::vector<double> g_prev2;
    std::vector<double> conv(f_n, 0.0);
    std::vector<double> corr(f_n, 0.0);

    if (options.accelerated) {
        x_prev = x_cur;
        g_prev.assign(f_n, 0.0);
        g_prev2.assign(f_n, 0.0);
    }

    for (std::size_t iter = 0; iter < options.num_iter; ++iter) {
        double alpha = 0.0;
        if (options.accelerated && iter >= 2) {
            double num = 0.0;
            double den = 0.0;
            for (std::size_t i = 0; i < f_n; ++i) {
                num += g_prev[i] * g_prev2[i];
                den += g_prev2[i] * g_prev2[i];
            }
            if (den > options.eps) {
                alpha = std::clamp(num / den, 0.0, 1.0);
            }
        }

        if (options.accelerated) {
            for (std::size_t i = 0; i < f_n; ++i) {
                const double yv = x_cur[i] + alpha * (x_cur[i] - x_prev[i]);
                y_ext[i] = std::max(options.eps, yv);
            }
            if (!options.reflective_bc) {
                // Keep support zero outside image ROI when not using reflective padding.
                for (std::size_t z = 0; z < fbox.dims[0]; ++z) {
                    for (std::size_t y = 0; y < fbox.dims[1]; ++y) {
                        for (std::size_t x = 0; x < fbox.dims[2]; ++x) {
                            if (z >= ibox.dims[0] || y >= ibox.dims[1] || x >= ibox.dims[2]) {
                                y_ext[fbox.idx(z, y, x)] = 0.0;
                            }
                        }
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < f_n; ++i) {
                y_ext[i] = x_cur[i];
            }
        }

        convolve_fft(y_ext.data(), H_hat, fshape, spec_buf, conv.data(), false);

        if (options.reflective_bc) {
            for (std::size_t i = 0; i < f_n; ++i) {
                work[i] = obs[i] / std::max(conv[i], options.eps);
            }
        } else {
            std::fill(work.begin(), work.end(), 0.0);
            for (std::size_t z = 0; z < ibox.dims[0]; ++z) {
                for (std::size_t y = 0; y < ibox.dims[1]; ++y) {
                    const std::size_t row_off = fbox.idx(z, y, 0);
                    for (std::size_t x = 0; x < ibox.dims[2]; ++x) {
                        const std::size_t idx = row_off + x;
                        work[idx] = obs[idx] / std::max(conv[idx], options.eps);
                    }
                }
            }
        }

        convolve_fft(work.data(), H_hat, fshape, spec_buf, corr.data(), true);

        if (options.accelerated) {
            g_prev2.swap(g_prev);
            x_prev = x_cur;
            for (std::size_t i = 0; i < f_n; ++i) {
                const double next_val = std::max(0.0, y_ext[i] * corr[i]);
                g_prev[i] = next_val - y_ext[i];
                x_cur[i] = next_val;
            }
        } else {
            for (std::size_t i = 0; i < f_n; ++i) {
                x_cur[i] = std::max(0.0, y_ext[i] * corr[i]);
            }
        }
    }

    crop_region(x_cur.data(), fbox, result.data(), ibox, pad_before);

    if (options.clip) {
        const bool unit_range = (img_max <= 1.0 + 1e-6);
        for (double& v : result) {
            v = unit_range ? std::clamp(v, 0.0, 1.0) : std::max(0.0, v);
        }
    }
    return result;
}

std::vector<double> deconvolve_tv_admm(
    const double* image,
    std::span<const std::size_t> image_shape,
    const double* psf,
    std::span<const std::size_t> psf_shape,
    const DeconvolveTvAdmmOptions& options) {
    const std::size_t img_n = checked_shape_numel(image_shape, "deconvolve_tv_admm");
    const std::size_t psf_n = checked_shape_numel(psf_shape, "deconvolve_tv_admm");
    if (image_shape.size() != psf_shape.size()) {
        throw std::invalid_argument("deconvolve_tv_admm image and psf must have matching rank");
    }
    if (!std::isfinite(options.lam) || options.lam < 0.0) {
        throw std::invalid_argument("deconvolve_tv_admm lam must be finite and non-negative");
    }
    if (!std::isfinite(options.rho) || options.rho <= 0.0) {
        throw std::invalid_argument("deconvolve_tv_admm rho must be finite and strictly positive");
    }
    if (!std::isfinite(options.tol) || options.tol < 0.0) {
        throw std::invalid_argument("deconvolve_tv_admm tol must be finite and non-negative");
    }

    validate_finite(image, img_n, "deconvolve_tv_admm image");
    validate_finite(psf, psf_n, "deconvolve_tv_admm psf");

    double psf_abs_sum = 0.0;
    for (std::size_t i = 0; i < psf_n; ++i) {
        psf_abs_sum += std::abs(psf[i]);
    }
    if (psf_abs_sum <= 1e-15) {
        throw std::domain_error("deconvolve_tv_admm psf cannot be identically zero");
    }

    std::vector<double> result(image, image + img_n);
    if (options.max_iters == 0) {
        return result;
    }

    const Box3D ibox(image_shape);
    const Box3D pbox(psf_shape);

    std::vector<std::size_t> fshape;
    const std::size_t start_axis = (ibox.ndim == 2) ? 1 : 0;
    for (std::size_t d = start_axis; d < 3; ++d) {
        fshape.push_back(next_fast_len(ibox.dims[d] + 2 * (pbox.dims[d] / 2), true));
    }
    const Box3D fbox(fshape);
    const std::size_t f_n = fbox.dims[0] * fbox.dims[1] * fbox.dims[2];
    const std::size_t spec_n = complex_spectrum_size(fshape);

    std::array<std::size_t, 3> pad_before{0, 0, 0};
    for (std::size_t d = 0; d < 3; ++d) {
        pad_before[d] = (fbox.dims[d] - ibox.dims[d]) / 2;
    }
    const std::array<std::size_t, 3> zero_keep{0, 0, 0};

    std::vector<double> b_pad(f_n, 0.0);
    fill_reflective_padded(image, ibox, b_pad.data(), fbox, pad_before, zero_keep, 0.0, false);

    std::vector<double> work(f_n, 0.0);
    scatter_psf_centered(psf, pbox, 1.0, work.data(), fbox);

    std::vector<std::complex<double>> H_hat(spec_n);
    std::vector<std::complex<double>> B_hat(spec_n);
    rfftn_into(work.data(), H_hat.data(), fshape);
    rfftn_into(b_pad.data(), B_hat.data(), fshape);

    std::vector<std::complex<double>> HT_b_hat(spec_n);
    std::vector<double> denom(spec_n);

    const std::size_t fz_dim = fbox.dims[0];
    const std::size_t fy_dim = fbox.dims[1];
    const std::size_t fx_dim = fbox.dims[2];
    const std::size_t fx_spec = fx_dim / 2 + 1;

    std::vector<double> eig_z(fz_dim, 0.0);
    std::vector<double> eig_y(fy_dim, 0.0);
    std::vector<double> eig_x(fx_spec, 0.0);
    if (ibox.ndim == 3) {
        for (std::size_t fz = 0; fz < fz_dim; ++fz) {
            eig_z[fz] = 2.0 - 2.0 * std::cos(2.0 * kPi * static_cast<double>(fz) / static_cast<double>(fz_dim));
        }
    }
    for (std::size_t fy = 0; fy < fy_dim; ++fy) {
        eig_y[fy] = 2.0 - 2.0 * std::cos(2.0 * kPi * static_cast<double>(fy) / static_cast<double>(fy_dim));
    }
    for (std::size_t fx = 0; fx < fx_spec; ++fx) {
        eig_x[fx] = 2.0 - 2.0 * std::cos(2.0 * kPi * static_cast<double>(fx) / static_cast<double>(fx_dim));
    }

    for (std::size_t fz = 0; fz < fz_dim; ++fz) {
        for (std::size_t fy = 0; fy < fy_dim; ++fy) {
            const std::size_t row_off = (fz * fy_dim + fy) * fx_spec;
            const double lap_zy = eig_z[fz] + eig_y[fy];
            for (std::size_t fx = 0; fx < fx_spec; ++fx) {
                const std::size_t k = row_off + fx;
                HT_b_hat[k] = std::conj(H_hat[k]) * B_hat[k];
                const double h2 = std::norm(H_hat[k]);
                denom[k] = std::max(h2 + options.rho * (lap_zy + eig_x[fx]), 1e-12);
            }
        }
    }

    const std::size_t ndim = ibox.ndim;
    std::vector<double> x = b_pad;
    std::vector<double> x_prev(f_n, 0.0);
    std::vector<std::vector<double>> g(ndim, std::vector<double>(f_n, 0.0));
    std::vector<std::vector<double>> z(ndim, std::vector<double>(f_n, 0.0));
    std::vector<std::vector<double>> u(ndim, std::vector<double>(f_n, 0.0));
    std::vector<std::complex<double>> rhs_hat(spec_n);

    const double tau = options.lam / options.rho;

    // Axis indexing helpers for 2D (axes y, x -> fbox axes 1, 2) and 3D (axes z, y, x -> 0, 1, 2).
    const std::array<std::size_t, 3> axis_strides = (ndim == 2)
        ? std::array<std::size_t, 3>{fbox.strides[1], fbox.strides[2], 0}
        : std::array<std::size_t, 3>{fbox.strides[0], fbox.strides[1], fbox.strides[2]};
    const std::array<std::size_t, 3> axis_dims = (ndim == 2)
        ? std::array<std::size_t, 3>{fbox.dims[1], fbox.dims[2], 1}
        : std::array<std::size_t, 3>{fbox.dims[0], fbox.dims[1], fbox.dims[2]};

    for (std::size_t iter = 0; iter < options.max_iters; ++iter) {
        x_prev = x;

        // 1. Real-space RHS = rho * sum_j D_j^T (z_j - u_j), where (D_j^T v)[p] = v[p - e_j] - v[p].
        std::fill(work.begin(), work.end(), 0.0);
        for (std::size_t ax = 0; ax < ndim; ++ax) {
            const std::size_t step = axis_strides[ax];
            const std::size_t dim = axis_dims[ax];
            const std::size_t wrap_jump = (dim - 1) * step;
            const auto& z_ax = z[ax];
            const auto& u_ax = u[ax];
            for (std::size_t fz = 0; fz < fz_dim; ++fz) {
                for (std::size_t fy = 0; fy < fy_dim; ++fy) {
                    const std::size_t row = fbox.idx(fz, fy, 0);
                    for (std::size_t fx = 0; fx < fx_dim; ++fx) {
                        const std::size_t p = row + fx;
                        const std::size_t c = (ndim == 2) ? (ax == 0 ? fy : fx)
                                                          : (ax == 0 ? fz : (ax == 1 ? fy : fx));
                        const std::size_t pm = (c > 0) ? (p - step) : (p + wrap_jump);
                        const double v_p = z_ax[p] - u_ax[p];
                        const double v_pm = z_ax[pm] - u_ax[pm];
                        work[p] += options.rho * (v_pm - v_p);
                    }
                }
            }
        }

        // 2. Closed-form Fourier x-update.
        rfftn_into(work.data(), rhs_hat.data(), fshape);
        for (std::size_t k = 0; k < spec_n; ++k) {
            rhs_hat[k] = (HT_b_hat[k] + rhs_hat[k]) / denom[k];
        }
        irfftn_into(rhs_hat.data(), x.data(), fshape);

        // 3. Forward circular gradients g_j = D_j x.
        for (std::size_t ax = 0; ax < ndim; ++ax) {
            const std::size_t step = axis_strides[ax];
            const std::size_t dim = axis_dims[ax];
            const std::size_t wrap_jump = (dim - 1) * step;
            auto& g_ax = g[ax];
            for (std::size_t fz = 0; fz < fz_dim; ++fz) {
                for (std::size_t fy = 0; fy < fy_dim; ++fy) {
                    const std::size_t row = fbox.idx(fz, fy, 0);
                    for (std::size_t fx = 0; fx < fx_dim; ++fx) {
                        const std::size_t p = row + fx;
                        const std::size_t c = (ndim == 2) ? (ax == 0 ? fy : fx)
                                                          : (ax == 0 ? fz : (ax == 1 ? fy : fx));
                        const std::size_t pp = (c + 1 < dim) ? (p + step) : (p - wrap_jump);
                        g_ax[p] = x[pp] - x[p];
                    }
                }
            }
        }

        // 4. z-subproblem: isotropic or anisotropic shrinkage.
        if (options.isotropic) {
            for (std::size_t p = 0; p < f_n; ++p) {
                double n2 = 0.0;
                for (std::size_t ax = 0; ax < ndim; ++ax) {
                    const double v = g[ax][p] + u[ax][p];
                    n2 += v * v;
                }
                const double norm = std::sqrt(n2);
                const double scale = (norm > tau) ? (1.0 - tau / norm) : 0.0;
                for (std::size_t ax = 0; ax < ndim; ++ax) {
                    z[ax][p] = scale * (g[ax][p] + u[ax][p]);
                }
            }
        } else {
            for (std::size_t ax = 0; ax < ndim; ++ax) {
                auto& z_ax = z[ax];
                const auto& g_ax = g[ax];
                const auto& u_ax = u[ax];
                for (std::size_t p = 0; p < f_n; ++p) {
                    const double v = g_ax[p] + u_ax[p];
                    const double av = std::abs(v);
                    z_ax[p] = (av > tau) ? ((v > 0.0 ? 1.0 : -1.0) * (av - tau)) : 0.0;
                }
            }
        }

        // 5. Dual update & convergence check.
        double primal_sq = 0.0;
        for (std::size_t ax = 0; ax < ndim; ++ax) {
            auto& u_ax = u[ax];
            const auto& g_ax = g[ax];
            const auto& z_ax = z[ax];
            for (std::size_t p = 0; p < f_n; ++p) {
                const double r = g_ax[p] - z_ax[p];
                u_ax[p] += r;
                primal_sq += r * r;
            }
        }

        double diff_sq = 0.0;
        double x_sq = 0.0;
        for (std::size_t p = 0; p < f_n; ++p) {
            const double d = x[p] - x_prev[p];
            diff_sq += d * d;
            x_sq += x[p] * x[p];
        }
        const double x_rms = std::max(std::sqrt(x_sq / static_cast<double>(f_n)), 1e-12);
        const double rel_change = std::sqrt(diff_sq) / std::max(std::sqrt(x_sq), 1e-12);
        const double rel_primal = std::sqrt(primal_sq / static_cast<double>(ndim * f_n)) / x_rms;
        if (iter >= 2 && rel_change < options.tol && rel_primal < options.tol * 10.0) {
            break;
        }
    }

    crop_region(x.data(), fbox, result.data(), ibox, pad_before);
    return result;
}

} // namespace slimcv
