#include "slimcv/convolve.hpp"
#include "slimcv/fft.hpp"
#include "border_index.hpp"
#include "execution.hpp"
#include "fft_internal.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

std::size_t prod(std::span<const std::size_t> s) {
    std::size_t p = 1;
    for (auto d : s) {
        if (d == 0) return 0;
        p *= d;
    }
    return p;
}

std::vector<std::size_t> make_strides(std::span<const std::size_t> shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t d = shape.size(); d-- > 1;) {
        strides[d - 1] = strides[d] * shape[d];
    }
    return strides;
}

void validate_pair(std::span<const std::size_t> s1, std::span<const std::size_t> s2, ConvolveMode mode) {
    if (s1.empty() || s1.size() != s2.size()) {
        throw std::invalid_argument("convolution inputs must be nonempty and have matching rank");
    }
    for (std::size_t d = 0; d < s1.size(); ++d) {
        if (s1[d] == 0 || s2[d] == 0) throw std::invalid_argument("convolution shapes must be positive");
        if (mode == ConvolveMode::valid && s1[d] < s2[d] && s2[d] < s1[d]) {
            // unreachable, kept for clarity
        }
    }
}

void compute_conv_shapes(std::span<const std::size_t> s1, std::span<const std::size_t> s2,
                         ConvolveMode mode, std::vector<std::size_t>& out_shape,
                         std::vector<std::size_t>& start_off) {
    const auto ndim = s1.size();
    out_shape.resize(ndim);
    start_off.resize(ndim);
    bool s1_ge_s2 = true;
    bool s2_ge_s1 = true;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (s1[d] < s2[d]) s1_ge_s2 = false;
        if (s2[d] < s1[d]) s2_ge_s1 = false;
    }
    if (mode == ConvolveMode::valid && !s1_ge_s2 && !s2_ge_s1) {
        throw std::invalid_argument("for 'valid' mode, one array must be at least as large as the other in every dimension");
    }
    for (std::size_t d = 0; d < ndim; ++d) {
        const auto full = s1[d] + s2[d] - 1;
        if (mode == ConvolveMode::full) {
            out_shape[d] = full;
            start_off[d] = 0;
        } else if (mode == ConvolveMode::same) {
            out_shape[d] = s1[d];
            start_off[d] = (full - s1[d]) / 2;
        } else {
            const auto v = s1_ge_s2 ? (s1[d] - s2[d] + 1) : (s2[d] - s1[d] + 1);
            out_shape[d] = v;
            start_off[d] = (full - v) / 2;
        }
    }
}

template <class T>
void scatter_zero_padded(const T* src, std::span<const std::size_t> src_shape,
                         T* dst, std::span<const std::size_t> dst_shape) {
    const std::size_t ndim = src_shape.size();
    const std::size_t dst_total = prod(dst_shape);
    std::fill_n(dst, dst_total, T(0));
    if (ndim == 1) {
        std::copy_n(src, src_shape[0], dst);
        return;
    }
    const auto last = src_shape.back();
    const std::size_t outer = prod(src_shape) / last;
    const auto s_strides = make_strides(src_shape);
    const auto d_strides = make_strides(dst_shape);
    for (std::size_t row = 0; row < outer; ++row) {
        std::size_t rem = row * last;
        std::size_t d_off = 0;
        for (std::size_t d = 0; d + 1 < ndim; ++d) {
            const std::size_t coord = rem / s_strides[d];
            rem %= s_strides[d];
            d_off += coord * d_strides[d];
        }
        std::copy_n(src + row * last, last, dst + d_off);
    }
}

template <class T>
void extract_crop(const T* src, std::span<const std::size_t> src_shape,
                  T* dst, std::span<const std::size_t> dst_shape,
                  std::span<const std::size_t> start_off) {
    const std::size_t ndim = dst_shape.size();
    const std::size_t last = dst_shape.back();
    const std::size_t outer = prod(dst_shape) / last;
    const auto s_strides = make_strides(src_shape);
    const auto d_strides = make_strides(dst_shape);
    for (std::size_t row = 0; row < outer; ++row) {
        std::size_t rem = row * last;
        std::size_t s_off = start_off.back();
        for (std::size_t d = 0; d + 1 < ndim; ++d) {
            const std::size_t coord = rem / d_strides[d];
            rem %= d_strides[d];
            s_off += (coord + start_off[d]) * s_strides[d];
        }
        std::copy_n(src + s_off, last, dst + row * last);
    }
}

template <class T>
void fftconvolve_impl(const T* in1, std::span<const std::size_t> s1,
                      const T* in2, std::span<const std::size_t> s2,
                      T* dst, ConvolveMode mode) {
    validate_pair(s1, s2, mode);
    const auto ndim = s1.size();
    std::vector<std::size_t> out_shape, start_off;
    compute_conv_shapes(s1, s2, mode, out_shape, start_off);

    std::vector<std::size_t> fft_shape(ndim);
    std::vector<std::size_t> axes(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        fft_shape[d] = detail::fft_next_fast_len(s1[d] + s2[d] - 1, true);
        axes[d] = d;
    }
    const std::size_t f_total = prod(fft_shape);
    auto spec_shape = fft_shape;
    spec_shape.back() = fft_shape.back() / 2 + 1;
    const std::size_t spec_total = prod(spec_shape);
    const int workers = detail::active_workers(f_total);

    std::vector<T> pad1(f_total), pad2(f_total);
    scatter_zero_padded(in1, s1, pad1.data(), fft_shape);
    scatter_zero_padded(in2, s2, pad2.data(), fft_shape);

    std::vector<std::complex<T>> sp1(spec_total), sp2(spec_total);
    detail::fft_r2c(fft_shape, axes, pad1.data(), sp1.data(), workers);
    detail::fft_r2c(fft_shape, axes, pad2.data(), sp2.data(), workers);

    detail::partition(spec_total, workers, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t i = b; i < e; ++i) sp1[i] *= sp2[i];
    });
    detail::fft_c2r(fft_shape, axes, sp1.data(), pad1.data(), workers);
    extract_crop(pad1.data(), fft_shape, dst, out_shape, start_off);
}

template <class T>
void oaconvolve_impl(const T* in1, std::span<const std::size_t> s1,
                     const T* in2, std::span<const std::size_t> s2,
                     T* dst, ConvolveMode mode) {
    validate_pair(s1, s2, mode);
    const auto ndim = s1.size();
    // Ensure input A is at least as large or swap for efficiency when mode != same.
    if (mode != ConvolveMode::same && prod(s1) < prod(s2)) {
        oaconvolve_impl(in2, s2, in1, s1, dst, mode);
        return;
    }

    std::vector<std::size_t> out_shape, start_off;
    compute_conv_shapes(s1, s2, mode, out_shape, start_off);
    const std::size_t out_total = prod(out_shape);

    // Choose tile step along each axis ~ next_fast_len(2*k) - k + 1, clamped to s1[d].
    std::vector<std::size_t> block_fft(ndim), step(ndim), axes(ndim), nblocks(ndim);
    bool single_block = true;
    for (std::size_t d = 0; d < ndim; ++d) {
        axes[d] = d;
        const std::size_t full_d = s1[d] + s2[d] - 1;
        const std::size_t target = std::min(full_d, std::max<std::size_t>(s2[d] * 4, 64));
        block_fft[d] = detail::fft_next_fast_len(std::max(target, s2[d]), true);
        if (block_fft[d] >= full_d) {
            block_fft[d] = detail::fft_next_fast_len(full_d, true);
            step[d] = s1[d];
        } else {
            step[d] = block_fft[d] - s2[d] + 1;
            single_block = false;
        }
        nblocks[d] = (s1[d] + step[d] - 1) / step[d];
    }
    if (single_block) {
        fftconvolve_impl(in1, s1, in2, s2, dst, mode);
        return;
    }

    const std::size_t b_total = prod(block_fft);
    auto spec_shape = block_fft;
    spec_shape.back() = block_fft.back() / 2 + 1;
    const std::size_t spec_total = prod(spec_shape);
    const int workers = detail::active_workers(b_total);

    std::vector<T> kern_pad(b_total);
    scatter_zero_padded(in2, s2, kern_pad.data(), block_fft);
    std::vector<std::complex<T>> kern_spec(spec_total);
    detail::fft_r2c(block_fft, axes, kern_pad.data(), kern_spec.data(), workers);

    std::vector<std::size_t> full_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) full_shape[d] = s1[d] + s2[d] - 1;
    const std::size_t full_total = prod(full_shape);
    const bool direct_full = (mode == ConvolveMode::full);
    std::vector<T> full_buf(direct_full ? 0 : full_total, T(0));
    T* accum = direct_full ? dst : full_buf.data();
    if (direct_full) std::fill_n(accum, full_total, T(0));

    const auto in1_strides = make_strides(s1);
    const auto acc_strides = make_strides(full_shape);
    const auto blk_strides = make_strides(block_fft);

    const std::size_t total_blocks = prod(nblocks);
    std::vector<T> tile_in(b_total);
    std::vector<std::complex<T>> tile_spec(spec_total);

    for (std::size_t bidx = 0; bidx < total_blocks; ++bidx) {
        std::vector<std::size_t> bcoord(ndim), b_in_off(ndim), b_in_len(ndim), b_out_len(ndim);
        std::size_t rem = bidx;
        for (std::size_t d = ndim; d-- > 0;) {
            bcoord[d] = rem % nblocks[d];
            rem /= nblocks[d];
            b_in_off[d] = bcoord[d] * step[d];
            b_in_len[d] = std::min(step[d], s1[d] - b_in_off[d]);
            b_out_len[d] = b_in_len[d] + s2[d] - 1;
        }
        std::fill_n(tile_in.data(), b_total, T(0));
        // Copy input tile
        const std::size_t in_last = b_in_len.back();
        const std::size_t in_rows = prod(b_in_len) / in_last;
        const auto tile_in_strides = make_strides(b_in_len);
        for (std::size_t r = 0; r < in_rows; ++r) {
            std::size_t tr = r * in_last;
            std::size_t s_off = b_in_off.back();
            std::size_t d_off = 0;
            for (std::size_t d = 0; d + 1 < ndim; ++d) {
                const auto c = tr / tile_in_strides[d];
                tr %= tile_in_strides[d];
                s_off += (b_in_off[d] + c) * in1_strides[d];
                d_off += c * blk_strides[d];
            }
            std::copy_n(in1 + s_off, in_last, tile_in.data() + d_off);
        }

        detail::fft_r2c(block_fft, axes, tile_in.data(), tile_spec.data(), workers);
        detail::partition(spec_total, workers, [&](std::size_t b, std::size_t e, int) {
            for (std::size_t i = b; i < e; ++i) tile_spec[i] *= kern_spec[i];
        });
        detail::fft_c2r(block_fft, axes, tile_spec.data(), tile_in.data(), workers);

        // Overlap-add into accum
        const std::size_t out_last = b_out_len.back();
        const std::size_t out_rows = prod(b_out_len) / out_last;
        const auto tile_out_strides = make_strides(b_out_len);
        for (std::size_t r = 0; r < out_rows; ++r) {
            std::size_t tr = r * out_last;
            std::size_t a_off = b_in_off.back();
            std::size_t t_off = 0;
            for (std::size_t d = 0; d + 1 < ndim; ++d) {
                const auto c = tr / tile_out_strides[d];
                tr %= tile_out_strides[d];
                a_off += (b_in_off[d] + c) * acc_strides[d];
                t_off += c * blk_strides[d];
            }
            for (std::size_t x = 0; x < out_last; ++x) {
                accum[a_off + x] += tile_in[t_off + x];
            }
        }
    }

    if (!direct_full) {
        extract_crop(accum, full_shape, dst, out_shape, start_off);
        (void)out_total;
    }
}

inline std::ptrdiff_t map_border(std::ptrdiff_t idx, std::ptrdiff_t size, ConvolveBorder border) noexcept {
    return detail::map_border_index(idx, static_cast<std::size_t>(size), border);
}

template <class T>
void convolve_correlate_impl(const T* input, std::span<const std::size_t> shape,
                             const T* kernel, std::span<const std::size_t> kshape,
                             T* dst, ConvolveBorder border, T cval, bool is_convolve) {
    if (shape.empty() || shape.size() != kshape.size()) {
        throw std::invalid_argument("input and kernel must be nonempty with matching rank");
    }
    const std::size_t ndim = shape.size();
    const std::size_t n_total = prod(shape);
    const std::size_t k_total = prod(kshape);
    if (n_total == 0 || k_total == 0) {
        throw std::invalid_argument("convolution shape and kernel shape must be positive");
    }

    // For constant cval == 0 and large odd-sized kernels, route directly through FFT/OA conv!
    bool all_odd = true;
    for (auto kd : kshape) if ((kd & 1u) == 0) { all_odd = false; break; }
    if (all_odd && border == ConvolveBorder::constant && cval == T(0) && k_total > 128) {
        std::vector<T> kbuf;
        const T* kptr = kernel;
        if (!is_convolve) {
            kbuf.assign(kernel, kernel + k_total);
            std::reverse(kbuf.begin(), kbuf.end());
            kptr = kbuf.data();
        }
        if (n_total > 4 * k_total) oaconvolve_impl(input, shape, kptr, kshape, dst, ConvolveMode::same);
        else fftconvolve_impl(input, shape, kptr, kshape, dst, ConvolveMode::same);
        return;
    }

    // Prepare effective kernel: for convolve, reverse kernel and use origin = (kshape[d] - 1) - floor(kshape[d]/2)
    //Wait: verified against SciPy:
    // correlate(in, k): out[x] = sum_{j=0}^{K-1} in[x + j - floor(K/2)] * k[j]
    // convolve(in, k):  out[x] = sum_{j=0}^{K-1} in[x + floor(K/2) - j] * k[j]
    //                          = sum_{j'=0}^{K-1} in[x + j' - (K - 1 - floor(K/2))] * k_rev[j']
    std::vector<T> eff_kernel(k_total);
    std::vector<std::ptrdiff_t> origin(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        const auto kd = static_cast<std::ptrdiff_t>(kshape[d]);
        origin[d] = is_convolve ? (kd - 1 - kd / 2) : (kd / 2);
    }
    if (is_convolve) {
        for (std::size_t i = 0; i < k_total; ++i) eff_kernel[i] = kernel[k_total - 1 - i];
    } else {
        std::copy_n(kernel, k_total, eff_kernel.data());
    }

    const auto in_strides = make_strides(shape);
    const auto k_strides = make_strides(kshape);
    const int workers = detail::active_workers(n_total);

    // Precompute nonzero kernel taps (offset coords + value)
    struct Tap {
        std::vector<std::ptrdiff_t> delta;
        T weight;
    };
    std::vector<Tap> taps;
    taps.reserve(k_total);
    for (std::size_t ki = 0; ki < k_total; ++ki) {
        if (eff_kernel[ki] == T(0)) continue;
        Tap t;
        t.delta.resize(ndim);
        t.weight = eff_kernel[ki];
        std::size_t rem = ki;
        for (std::size_t d = 0; d < ndim; ++d) {
            const auto kc = static_cast<std::ptrdiff_t>(rem / k_strides[d]);
            rem %= k_strides[d];
            t.delta[d] = kc - origin[d];
        }
        taps.push_back(std::move(t));
    }

    if (taps.empty()) {
        std::fill_n(dst, n_total, T(0));
        return;
    }

    // Fast 2D interior + border path
    if (ndim == 2) {
        const auto H = static_cast<std::ptrdiff_t>(shape[0]);
        const auto W = static_cast<std::ptrdiff_t>(shape[1]);
        std::ptrdiff_t min_dy = 0, max_dy = 0, min_dx = 0, max_dx = 0;
        for (const auto& t : taps) {
            min_dy = std::min(min_dy, t.delta[0]);
            max_dy = std::max(max_dy, t.delta[0]);
            min_dx = std::min(min_dx, t.delta[1]);
            max_dx = std::max(max_dx, t.delta[1]);
        }
        const std::ptrdiff_t y0 = std::clamp(-min_dy, std::ptrdiff_t(0), H);
        const std::ptrdiff_t y1 = std::clamp(H - max_dy, y0, H);
        const std::ptrdiff_t x0 = std::clamp(-min_dx, std::ptrdiff_t(0), W);
        const std::ptrdiff_t x1 = std::clamp(W - max_dx, x0, W);

        detail::partition(std::size_t(H), workers, [&](std::size_t rb, std::size_t re, int) {
            for (std::size_t uy = rb; uy < re; ++uy) {
                const auto y = static_cast<std::ptrdiff_t>(uy);
                T* out_row = dst + uy * std::size_t(W);
                const bool y_interior = (y >= y0 && y < y1);
                if (y_interior) {
                    for (std::ptrdiff_t x = 0; x < x0; ++x) {
                        double acc = 0.0;
                        for (const auto& t : taps) {
                            const auto sy = y + t.delta[0];
                            const auto sx = map_border(x + t.delta[1], W, border);
                            const T val = (sx >= 0) ? input[std::size_t(sy) * std::size_t(W) + std::size_t(sx)] : cval;
                            acc += double(val) * double(t.weight);
                        }
                        out_row[x] = T(acc);
                    }
                    if (x1 > x0) {
                        std::fill(out_row + x0, out_row + x1, T(0));
                        for (const auto& t : taps) {
                            const T* src_row = input + std::size_t(y + t.delta[0]) * std::size_t(W) + t.delta[1];
                            const T w = t.weight;
                            for (std::ptrdiff_t x = x0; x < x1; ++x) out_row[x] += src_row[x] * w;
                        }
                    }
                    for (std::ptrdiff_t x = x1; x < W; ++x) {
                        double acc = 0.0;
                        for (const auto& t : taps) {
                            const auto sy = y + t.delta[0];
                            const auto sx = map_border(x + t.delta[1], W, border);
                            const T val = (sx >= 0) ? input[std::size_t(sy) * std::size_t(W) + std::size_t(sx)] : cval;
                            acc += double(val) * double(t.weight);
                        }
                        out_row[x] = T(acc);
                    }
                } else {
                    for (std::ptrdiff_t x = 0; x < W; ++x) {
                        double acc = 0.0;
                        for (const auto& t : taps) {
                            const auto sy = map_border(y + t.delta[0], H, border);
                            const auto sx = map_border(x + t.delta[1], W, border);
                            const T val = (sy >= 0 && sx >= 0)
                                              ? input[std::size_t(sy) * std::size_t(W) + std::size_t(sx)]
                                              : cval;
                            acc += double(val) * double(t.weight);
                        }
                        out_row[x] = T(acc);
                    }
                }
            }
        });
        return;
    }

    // General ND path
    detail::partition(n_total, workers, [&](std::size_t begin, std::size_t end, int) {
        std::vector<std::ptrdiff_t> coords(ndim);
        for (std::size_t idx = begin; idx < end; ++idx) {
            std::size_t rem = idx;
            for (std::size_t d = 0; d < ndim; ++d) {
                coords[d] = static_cast<std::ptrdiff_t>(rem / in_strides[d]);
                rem %= in_strides[d];
            }
            double acc = 0.0;
            for (const auto& t : taps) {
                bool oob = false;
                std::size_t s_off = 0;
                for (std::size_t d = 0; d < ndim; ++d) {
                    const auto sd = map_border(coords[d] + t.delta[d], static_cast<std::ptrdiff_t>(shape[d]), border);
                    if (sd < 0) {
                        oob = true;
                        break;
                    }
                    s_off += std::size_t(sd) * in_strides[d];
                }
                acc += double(oob ? cval : input[s_off]) * double(t.weight);
            }
            dst[idx] = T(acc);
        }
    });
}

}  // namespace

void fftconvolve_into(const float* in1, std::span<const std::size_t> shape1,
                      const float* in2, std::span<const std::size_t> shape2,
                      float* dst, ConvolveMode mode) {
    fftconvolve_impl(in1, shape1, in2, shape2, dst, mode);
}
void fftconvolve_into(const double* in1, std::span<const std::size_t> shape1,
                      const double* in2, std::span<const std::size_t> shape2,
                      double* dst, ConvolveMode mode) {
    fftconvolve_impl(in1, shape1, in2, shape2, dst, mode);
}
void oaconvolve_into(const float* in1, std::span<const std::size_t> shape1,
                     const float* in2, std::span<const std::size_t> shape2,
                     float* dst, ConvolveMode mode) {
    oaconvolve_impl(in1, shape1, in2, shape2, dst, mode);
}
void oaconvolve_into(const double* in1, std::span<const std::size_t> shape1,
                     const double* in2, std::span<const std::size_t> shape2,
                     double* dst, ConvolveMode mode) {
    oaconvolve_impl(in1, shape1, in2, shape2, dst, mode);
}
void convolve_into(const float* input, std::span<const std::size_t> shape,
                   const float* kernel, std::span<const std::size_t> kshape,
                   float* dst, ConvolveBorder border, float cval) {
    convolve_correlate_impl(input, shape, kernel, kshape, dst, border, cval, true);
}
void convolve_into(const double* input, std::span<const std::size_t> shape,
                   const double* kernel, std::span<const std::size_t> kshape,
                   double* dst, ConvolveBorder border, double cval) {
    convolve_correlate_impl(input, shape, kernel, kshape, dst, border, cval, true);
}
void correlate_into(const float* input, std::span<const std::size_t> shape,
                    const float* kernel, std::span<const std::size_t> kshape,
                    float* dst, ConvolveBorder border, float cval) {
    convolve_correlate_impl(input, shape, kernel, kshape, dst, border, cval, false);
}
void correlate_into(const double* input, std::span<const std::size_t> shape,
                    const double* kernel, std::span<const std::size_t> kshape,
                    double* dst, ConvolveBorder border, double cval) {
    convolve_correlate_impl(input, shape, kernel, kshape, dst, border, cval, false);
}

}  // namespace slimcv
