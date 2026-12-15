#include "slimcv/poisson_inpaint.hpp"
#include "slimcv/eikonal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace slimcv {
namespace {

template <typename T>
bool inpaint_telea_impl(
    const T* image,
    const std::uint8_t* mask,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double radius) {
    if (!image || !mask || !out) return false;
    if (height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(radius) || radius <= 0.0) return false;

    const std::size_t total = height * width;
    if (out != image) {
        std::copy_n(image, total * channels, out);
    }

    // Bounding box of unknown pixels
    std::size_t y0 = height, y1 = 0, x0 = width, x1 = 0;
    std::size_t mask_count = 0;
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            if (mask[y * width + x] != 0) {
                y0 = std::min(y0, y);
                y1 = std::max(y1, y + 1);
                x0 = std::min(x0, x);
                x1 = std::max(x1, x + 1);
                ++mask_count;
            }
        }
    }
    if (mask_count == 0 || mask_count == total) {
        return true; // Nothing to do or no known pixels
    }

    const int irad = std::max(1, static_cast<int>(std::ceil(radius)));
    const std::size_t pad = static_cast<std::size_t>(irad + 2);
    const std::size_t by0 = (y0 > pad) ? (y0 - pad) : 0;
    const std::size_t bx0 = (x0 > pad) ? (x0 - pad) : 0;
    const std::size_t by1 = std::min(height, y1 + pad);
    const std::size_t bx1 = std::min(width, x1 + pad);
    const std::size_t bh = by1 - by0;
    const std::size_t bw = bx1 - bx0;
    const std::size_t bn = bh * bw;

    std::vector<double> speed(bn, 1.0);
    std::vector<std::uint8_t> known_seed(bn, 0);
    std::vector<std::uint8_t> unknown_seed(bn, 0);
    std::vector<std::uint8_t> is_known(bn, 0);

    for (std::size_t ry = 0; ry < bh; ++ry) {
        const std::size_t gy = by0 + ry;
        for (std::size_t rx = 0; rx < bw; ++rx) {
            const std::size_t gx = bx0 + rx;
            const bool unk = (mask[gy * width + gx] != 0);
            known_seed[ry * bw + rx] = unk ? 0 : 1;
            unknown_seed[ry * bw + rx] = unk ? 1 : 0;
            is_known[ry * bw + rx] = unk ? 0 : 1;
        }
    }

    const std::size_t box_shape[2] = {bh, bw};
    const std::vector<double> t_in = eikonal::fast_marching_nd(box_shape, speed.data(), known_seed.data());
    const std::vector<double> t_out = eikonal::fast_marching_nd(box_shape, speed.data(), unknown_seed.data());

    std::vector<double> t_signed(bn, 0.0);
    std::vector<std::size_t> order;
    order.reserve(mask_count);

    for (std::size_t idx = 0; idx < bn; ++idx) {
        if (unknown_seed[idx]) {
            t_signed[idx] = t_in[idx];
            order.push_back(idx);
        } else {
            t_signed[idx] = -t_out[idx];
        }
    }

    // Visit unknown pixels in strictly ascending FMM arrival order: O(K log K)
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return t_in[a] < t_in[b];
    });

    const double r2 = radius * radius;
    std::vector<double> acc(channels, 0.0);

    for (const std::size_t p_idx : order) {
        const std::size_t pry = p_idx / bw;
        const std::size_t prx = p_idx % bw;
        const std::size_t pgy = by0 + pry;
        const std::size_t pgx = bx0 + prx;

        // Gradient of distance field T at p
        double grad_ty = 0.0;
        if (pry > 0 && pry + 1 < bh) {
            grad_ty = 0.5 * (t_signed[(pry + 1) * bw + prx] - t_signed[(pry - 1) * bw + prx]);
        } else if (pry + 1 < bh) {
            grad_ty = t_signed[(pry + 1) * bw + prx] - t_signed[p_idx];
        } else if (pry > 0) {
            grad_ty = t_signed[p_idx] - t_signed[(pry - 1) * bw + prx];
        }

        double grad_tx = 0.0;
        if (prx > 0 && prx + 1 < bw) {
            grad_tx = 0.5 * (t_signed[pry * bw + (prx + 1)] - t_signed[pry * bw + (prx - 1)]);
        } else if (prx + 1 < bw) {
            grad_tx = t_signed[pry * bw + (prx + 1)] - t_signed[p_idx];
        } else if (prx > 0) {
            grad_tx = t_signed[p_idx] - t_signed[pry * bw + (prx - 1)];
        }

        const double grad_t_norm = std::hypot(grad_ty, grad_tx);
        const double ny = (grad_t_norm > 1e-12) ? (grad_ty / grad_t_norm) : 0.0;
        const double nx = (grad_t_norm > 1e-12) ? (grad_tx / grad_t_norm) : 0.0;

        std::fill(acc.begin(), acc.end(), 0.0);
        double w_sum = 0.0;

        const std::size_t qy_min = (pry > static_cast<std::size_t>(irad)) ? (pry - static_cast<std::size_t>(irad)) : 0;
        const std::size_t qy_max = std::min(bh - 1, pry + static_cast<std::size_t>(irad));
        const std::size_t qx_min = (prx > static_cast<std::size_t>(irad)) ? (prx - static_cast<std::size_t>(irad)) : 0;
        const std::size_t qx_max = std::min(bw - 1, prx + static_cast<std::size_t>(irad));

        for (std::size_t qry = qy_min; qry <= qy_max; ++qry) {
            const double dy = static_cast<double>(pry) - static_cast<double>(qry);
            const double dy2 = dy * dy;
            const std::size_t qgy = by0 + qry;
            for (std::size_t qrx = qx_min; qrx <= qx_max; ++qrx) {
                const std::size_t q_idx = qry * bw + qrx;
                if (!is_known[q_idx]) continue;

                const double dx = static_cast<double>(prx) - static_cast<double>(qrx);
                const double dist2 = dy2 + dx * dx;
                if (dist2 <= 0.0 || dist2 > r2) continue;

                const double dist = std::sqrt(dist2);
                const double dir_w = (grad_t_norm > 1e-12)
                    ? std::max(std::abs(ny * dy + nx * dx) / dist, 1e-6)
                    : 1.0;
                const double dst_w = 1.0 / dist2;
                const double lev_w = 1.0 / (1.0 + std::abs(t_in[p_idx] - t_in[q_idx]));
                const double w = dir_w * dst_w * lev_w;

                const std::size_t qgx = bx0 + qrx;
                const T* q_ptr = out + (qgy * width + qgx) * channels;

                const bool has_up = (qry > 0 && is_known[(qry - 1) * bw + qrx]);
                const bool has_dn = (qry + 1 < bh && is_known[(qry + 1) * bw + qrx]);
                const bool has_lt = (qrx > 0 && is_known[qry * bw + (qrx - 1)]);
                const bool has_rt = (qrx + 1 < bw && is_known[qry * bw + (qrx + 1)]);

                for (std::size_t c = 0; c < channels; ++c) {
                    const double iq = static_cast<double>(q_ptr[c]);
                    double iy = 0.0;
                    if (has_up && has_dn) {
                        iy = 0.5 * (static_cast<double>(out[((qgy + 1) * width + qgx) * channels + c]) -
                                    static_cast<double>(out[((qgy - 1) * width + qgx) * channels + c]));
                    } else if (has_dn) {
                        iy = static_cast<double>(out[((qgy + 1) * width + qgx) * channels + c]) - iq;
                    } else if (has_up) {
                        iy = iq - static_cast<double>(out[((qgy - 1) * width + qgx) * channels + c]);
                    }

                    double ix = 0.0;
                    if (has_lt && has_rt) {
                        ix = 0.5 * (static_cast<double>(out[(qgy * width + (qgx + 1)) * channels + c]) -
                                    static_cast<double>(out[(qgy * width + (qgx - 1)) * channels + c]));
                    } else if (has_rt) {
                        ix = static_cast<double>(out[(qgy * width + (qgx + 1)) * channels + c]) - iq;
                    } else if (has_lt) {
                        ix = iq - static_cast<double>(out[(qgy * width + (qgx - 1)) * channels + c]);
                    }

                    acc[c] += w * (iq + iy * dy + ix * dx);
                }
                w_sum += w;
            }
        }

        if (w_sum > 0.0) {
            T* p_ptr = out + (pgy * width + pgx) * channels;
            for (std::size_t c = 0; c < channels; ++c) {
                p_ptr[c] = static_cast<T>(acc[c] / w_sum);
            }
        }
        is_known[p_idx] = 1;
    }

    return true;
}

} // namespace

bool inpaint_telea_into(
    const double* image,
    const std::uint8_t* mask,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double radius) {
    return inpaint_telea_impl<double>(image, mask, out, height, width, channels, radius);
}

bool inpaint_telea_into(
    const float* image,
    const std::uint8_t* mask,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double radius) {
    return inpaint_telea_impl<float>(image, mask, out, height, width, channels, radius);
}

} // namespace slimcv
