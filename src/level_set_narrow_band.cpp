#include "slimcv/level_set_narrow_band.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/eikonal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr double kEps = 1e-12;
constexpr double kFarPosPhi = 3.5;
constexpr double kFarNegPhi = -3.5;

std::size_t checked_numel(std::span<const std::size_t> shape) {
    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument("level_set_narrow_band requires a 2D or 3D image");
    }
    std::size_t total = 1;
    for (std::size_t d : shape) {
        if (d == 0) {
            throw std::invalid_argument("level_set_narrow_band image dimensions must be positive");
        }
        if (total > std::numeric_limits<std::size_t>::max() / d) {
            throw std::overflow_error("level_set_narrow_band image size overflows size_t");
        }
        total *= d;
    }
    return total;
}

void validate_options(const NarrowBandLevelSetOptions& opt) {
    if (!std::isfinite(opt.mu) || opt.mu < 0.0) {
        throw std::invalid_argument("mu must be finite and non-negative");
    }
    if (!std::isfinite(opt.lambda1) || !std::isfinite(opt.lambda2)) {
        throw std::invalid_argument("lambda1 and lambda2 must be finite");
    }
    if (opt.method == NarrowBandMethod::chan_vese && (opt.lambda1 < 0.0 || opt.lambda2 < 0.0)) {
        throw std::invalid_argument("lambda1 and lambda2 must be non-negative for chan_vese");
    }
    if (!std::isfinite(opt.dt) || opt.dt <= 0.0) {
        throw std::invalid_argument("dt must be finite and strictly positive");
    }
    if (!std::isfinite(opt.tol) || opt.tol < 0.0) {
        throw std::invalid_argument("tol must be finite and non-negative");
    }
}

struct Grid3D {
    std::size_t ndim = 2;
    std::array<std::size_t, 3> dims{1, 1, 1};
    std::array<std::size_t, 3> strides{0, 0, 1};

    explicit Grid3D(std::span<const std::size_t> shape) : ndim(shape.size()) {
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

    void coords(std::size_t flat, std::size_t& z, std::size_t& y, std::size_t& x) const noexcept {
        if (ndim == 2) {
            z = 0;
            y = flat / dims[2];
            x = flat % dims[2];
        } else {
            z = flat / strides[0];
            const std::size_t rem = flat % strides[0];
            y = rem / dims[2];
            x = rem % dims[2];
        }
    }

    template <typename Fn>
    void for_each_neighbor(std::size_t flat, Fn&& fn) const {
        std::size_t z = 0, y = 0, x = 0;
        coords(flat, z, y, x);
        if (ndim == 3) {
            if (z > 0) fn(flat - strides[0]);
            if (z + 1 < dims[0]) fn(flat + strides[0]);
        }
        if (y > 0) fn(flat - dims[2]);
        if (y + 1 < dims[1]) fn(flat + dims[2]);
        if (x > 0) fn(flat - 1);
        if (x + 1 < dims[2]) fn(flat + 1);
    }
};

// Light separable binomial smoothing [0.25, 0.5, 0.25] for edge-stopping field in GAC.
std::vector<double> smooth_binomial(const std::vector<double>& src, const Grid3D& g, int passes) {
    std::vector<double> cur = src;
    std::vector<double> tmp(src.size());
    const std::size_t D = g.dims[0], H = g.dims[1], W = g.dims[2];

    for (int p = 0; p < passes; ++p) {
        // X-axis
        for (std::size_t z = 0; z < D; ++z) {
            for (std::size_t y = 0; y < H; ++y) {
                const std::size_t row = z * g.strides[0] + y * W;
                for (std::size_t x = 0; x < W; ++x) {
                    const std::size_t xm = (x > 0) ? (x - 1) : 0;
                    const std::size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);
                    tmp[row + x] = 0.25 * cur[row + xm] + 0.5 * cur[row + x] + 0.25 * cur[row + xp];
                }
            }
        }
        // Y-axis
        for (std::size_t z = 0; z < D; ++z) {
            for (std::size_t y = 0; y < H; ++y) {
                const std::size_t ym = (y > 0) ? (y - 1) : 0;
                const std::size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
                const std::size_t z_off = z * g.strides[0];
                for (std::size_t x = 0; x < W; ++x) {
                    cur[z_off + y * W + x] =
                        0.25 * tmp[z_off + ym * W + x] +
                        0.50 * tmp[z_off + y * W + x] +
                        0.25 * tmp[z_off + yp * W + x];
                }
            }
        }
        // Z-axis (if 3D)
        if (g.ndim == 3) {
            for (std::size_t z = 0; z < D; ++z) {
                const std::size_t zm = (z > 0) ? (z - 1) : 0;
                const std::size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
                for (std::size_t y = 0; y < H; ++y) {
                    for (std::size_t x = 0; x < W; ++x) {
                        const std::size_t off = y * W + x;
                        tmp[z * g.strides[0] + off] =
                            0.25 * cur[zm * g.strides[0] + off] +
                            0.50 * cur[z * g.strides[0] + off] +
                            0.25 * cur[zp * g.strides[0] + off];
                    }
                }
            }
            cur.swap(tmp);
        }
    }
    return cur;
}

struct GacField {
    std::vector<double> g;
    std::vector<double> dg_dz;
    std::vector<double> dg_dy;
    std::vector<double> dg_dx;
};

GacField build_gac_field(const std::vector<double>& img_norm, const Grid3D& g) {
    const std::size_t total = img_norm.size();
    const std::vector<double> smooth = smooth_binomial(img_norm, g, 2);

    GacField field;
    field.g.resize(total);
    field.dg_dy.resize(total);
    field.dg_dx.resize(total);
    if (g.ndim == 3) {
        field.dg_dz.resize(total);
    }

    const std::size_t D = g.dims[0], H = g.dims[1], W = g.dims[2];
    constexpr double kAlpha = 1000.0;

    for (std::size_t z = 0; z < D; ++z) {
        const std::size_t zm = (z > 0) ? (z - 1) : 0;
        const std::size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
        for (std::size_t y = 0; y < H; ++y) {
            const std::size_t ym = (y > 0) ? (y - 1) : 0;
            const std::size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
            for (std::size_t x = 0; x < W; ++x) {
                const std::size_t xm = (x > 0) ? (x - 1) : 0;
                const std::size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);
                const std::size_t i = g.idx(z, y, x);

                const double dx = (W > 1) ? 0.5 * (smooth[g.idx(z, y, xp)] - smooth[g.idx(z, y, xm)]) : 0.0;
                const double dy = (H > 1) ? 0.5 * (smooth[g.idx(z, yp, x)] - smooth[g.idx(z, ym, x)]) : 0.0;
                const double dz = (g.ndim == 3 && D > 1)
                    ? 0.5 * (smooth[g.idx(zp, y, x)] - smooth[g.idx(zm, y, x)])
                    : 0.0;
                const double grad2 = dx * dx + dy * dy + dz * dz;
                field.g[i] = 1.0 / (1.0 + kAlpha * grad2);
            }
        }
    }

    for (std::size_t z = 0; z < D; ++z) {
        const std::size_t zm = (z > 0) ? (z - 1) : 0;
        const std::size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
        for (std::size_t y = 0; y < H; ++y) {
            const std::size_t ym = (y > 0) ? (y - 1) : 0;
            const std::size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
            for (std::size_t x = 0; x < W; ++x) {
                const std::size_t xm = (x > 0) ? (x - 1) : 0;
                const std::size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);
                const std::size_t i = g.idx(z, y, x);
                field.dg_dx[i] = (W > 1) ? 0.5 * (field.g[g.idx(z, y, xp)] - field.g[g.idx(z, y, xm)]) : 0.0;
                field.dg_dy[i] = (H > 1) ? 0.5 * (field.g[g.idx(z, yp, x)] - field.g[g.idx(z, ym, x)]) : 0.0;
                if (g.ndim == 3) {
                    field.dg_dz[i] = (D > 1) ? 0.5 * (field.g[g.idx(zp, y, x)] - field.g[g.idx(zm, y, x)]) : 0.0;
                }
            }
        }
    }
    return field;
}

struct WhitakerState {
    std::vector<double> phi;
    std::vector<std::int8_t> status;
    std::vector<std::size_t> L0;
    std::vector<std::size_t> Lp1;
    std::vector<std::size_t> Ln1;
    std::vector<std::size_t> Lp2;
    std::vector<std::size_t> Ln2;
};

void rebuild_layers_from_phi(WhitakerState& st) {
    st.L0.clear();
    st.Lp1.clear();
    st.Ln1.clear();
    st.Lp2.clear();
    st.Ln2.clear();
    const std::size_t n = st.phi.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = st.phi[i];
        if (v >= -0.5 && v <= 0.5) {
            st.status[i] = 0;
            st.L0.push_back(i);
        } else if (v > 0.5 && v <= 1.5) {
            st.status[i] = 1;
            st.Lp1.push_back(i);
        } else if (v >= -1.5 && v < -0.5) {
            st.status[i] = -1;
            st.Ln1.push_back(i);
        } else if (v > 1.5 && v <= 2.5) {
            st.status[i] = 2;
            st.Lp2.push_back(i);
        } else if (v >= -2.5 && v < -1.5) {
            st.status[i] = -2;
            st.Ln2.push_back(i);
        } else if (v > 2.5) {
            st.status[i] = 3;
            st.phi[i] = kFarPosPhi;
        } else {
            st.status[i] = -3;
            st.phi[i] = kFarNegPhi;
        }
    }
}

void compact_layer(std::vector<std::size_t>& layer, const std::vector<std::int8_t>& status, std::int8_t target) {
    std::size_t w = 0;
    for (std::size_t r = 0; r < layer.size(); ++r) {
        const std::size_t idx = layer[r];
        if (status[idx] == target) {
            layer[w++] = idx;
        }
    }
    layer.resize(w);
}

// Compute curvature-scaled |grad phi| * kappa and first derivatives on the 3x3(x3) stencil.
void compute_level_set_derivatives(
    const std::vector<double>& phi,
    const Grid3D& g,
    std::size_t flat,
    double& phi_z,
    double& phi_y,
    double& phi_x,
    double& grad_mag,
    double& curvature_times_grad) {
    std::size_t z = 0, y = 0, x = 0;
    g.coords(flat, z, y, x);
    const std::size_t D = g.dims[0], H = g.dims[1], W = g.dims[2];
    const std::size_t zm = (z > 0) ? (z - 1) : 0;
    const std::size_t zp = (z + 1 < D) ? (z + 1) : (D - 1);
    const std::size_t ym = (y > 0) ? (y - 1) : 0;
    const std::size_t yp = (y + 1 < H) ? (y + 1) : (H - 1);
    const std::size_t xm = (x > 0) ? (x - 1) : 0;
    const std::size_t xp = (x + 1 < W) ? (x + 1) : (W - 1);

    const double p000 = phi[flat];
    const double pxm = phi[g.idx(z, y, xm)];
    const double pxp = phi[g.idx(z, y, xp)];
    const double pym = phi[g.idx(z, ym, x)];
    const double pyp = phi[g.idx(z, yp, x)];

    phi_x = (W > 1) ? 0.5 * (pxp - pxm) : 0.0;
    phi_y = (H > 1) ? 0.5 * (pyp - pym) : 0.0;
    const double phi_xx = (W > 1) ? (pxp - 2.0 * p000 + pxm) : 0.0;
    const double phi_yy = (H > 1) ? (pyp - 2.0 * p000 + pym) : 0.0;
    const double phi_xy = (W > 1 && H > 1)
        ? 0.25 * (phi[g.idx(z, yp, xp)] - phi[g.idx(z, yp, xm)] - phi[g.idx(z, ym, xp)] + phi[g.idx(z, ym, xm)])
        : 0.0;

    if (g.ndim == 2) {
        phi_z = 0.0;
        const double grad2 = phi_x * phi_x + phi_y * phi_y;
        grad_mag = std::sqrt(grad2);
        const double num = phi_xx * (phi_y * phi_y) - 2.0 * phi_x * phi_y * phi_xy + phi_yy * (phi_x * phi_x);
        curvature_times_grad = num / (grad2 + kEps);
    } else {
        const double pzm = phi[g.idx(zm, y, x)];
        const double pzp = phi[g.idx(zp, y, x)];
        phi_z = (D > 1) ? 0.5 * (pzp - pzm) : 0.0;
        const double phi_zz = (D > 1) ? (pzp - 2.0 * p000 + pzm) : 0.0;
        const double phi_xz = (D > 1 && W > 1)
            ? 0.25 * (phi[g.idx(zp, y, xp)] - phi[g.idx(zp, y, xm)] - phi[g.idx(zm, y, xp)] + phi[g.idx(zm, y, xm)])
            : 0.0;
        const double phi_yz = (D > 1 && H > 1)
            ? 0.25 * (phi[g.idx(zp, yp, x)] - phi[g.idx(zp, ym, x)] - phi[g.idx(zm, yp, x)] + phi[g.idx(zm, ym, x)])
            : 0.0;
        const double grad2 = phi_x * phi_x + phi_y * phi_y + phi_z * phi_z;
        grad_mag = std::sqrt(grad2);
        const double num =
            phi_xx * (phi_y * phi_y + phi_z * phi_z) +
            phi_yy * (phi_x * phi_x + phi_z * phi_z) +
            phi_zz * (phi_x * phi_x + phi_y * phi_y) -
            2.0 * (phi_x * phi_y * phi_xy + phi_x * phi_z * phi_xz + phi_y * phi_z * phi_yz);
        curvature_times_grad = num / (grad2 + kEps);
    }
}

// Subpixel-preserving narrow-band Eikonal reinitialization via slimcv::eikonal::fast_marching_nd
// on the tight bounding box of the 5 active layers.
void reinitialize_narrow_band(WhitakerState& st, const Grid3D& g) {
    if (st.L0.empty()) {
        return;
    }

    std::array<std::size_t, 3> bmin = {g.dims[0], g.dims[1], g.dims[2]};
    std::array<std::size_t, 3> bmax = {0, 0, 0};
    auto expand_box = [&](const std::vector<std::size_t>& layer) {
        for (std::size_t flat : layer) {
            std::size_t z = 0, y = 0, x = 0;
            g.coords(flat, z, y, x);
            bmin[0] = std::min(bmin[0], z);
            bmin[1] = std::min(bmin[1], y);
            bmin[2] = std::min(bmin[2], x);
            bmax[0] = std::max(bmax[0], z);
            bmax[1] = std::max(bmax[1], y);
            bmax[2] = std::max(bmax[2], x);
        }
    };
    expand_box(st.L0);
    expand_box(st.Lp1);
    expand_box(st.Ln1);
    expand_box(st.Lp2);
    expand_box(st.Ln2);

    for (std::size_t d = 0; d < 3; ++d) {
        bmin[d] = (bmin[d] > 1) ? (bmin[d] - 1) : 0;
        bmax[d] = std::min(g.dims[d] - 1, bmax[d] + 1);
    }

    const std::size_t bD = bmax[0] - bmin[0] + 1;
    const std::size_t bH = bmax[1] - bmin[1] + 1;
    const std::size_t bW = bmax[2] - bmin[2] + 1;
    const std::size_t bN = bD * bH * bW;

    std::vector<double> speed_pos(bN, 0.0);
    std::vector<double> speed_neg(bN, 0.0);
    std::vector<std::uint8_t> seed_pos(bN, 0);
    std::vector<std::uint8_t> seed_neg(bN, 0);
    std::vector<double> sval_pos(bN, 0.0);
    std::vector<double> sval_neg(bN, 0.0);

    bool any_pos_seed = false;
    bool any_neg_seed = false;

    const std::size_t b_stride_z = bH * bW;
    for (std::size_t bz = 0; bz < bD; ++bz) {
        const std::size_t gz = bmin[0] + bz;
        for (std::size_t by = 0; by < bH; ++by) {
            const std::size_t gy = bmin[1] + by;
            for (std::size_t bx = 0; bx < bW; ++bx) {
                const std::size_t gx = bmin[2] + bx;
                const std::size_t gi = g.idx(gz, gy, gx);
                const std::size_t bi = bz * b_stride_z + by * bW + bx;
                const std::int8_t s = st.status[gi];
                if (s < -2 || s > 2) {
                    continue;
                }
                const double p = st.phi[gi];
                const bool is_pos = (p >= 0.0);
                if (is_pos) speed_pos[bi] = 1.0;
                else speed_neg[bi] = 1.0;

                // Check opposite-sign neighbors to detect zero-crossing band and preserve subpixel intercept.
                double inv_d2_sum = 0.0;
                auto check_axis = [&](std::size_t coord, std::size_t limit, std::size_t step) {
                    double best_d = std::numeric_limits<double>::infinity();
                    if (coord > 0) {
                        const double pn = st.phi[gi - step];
                        if ((pn >= 0.0) != is_pos) {
                            const double d = std::abs(p) / std::max(std::abs(p - pn), kEps);
                            best_d = std::min(best_d, d);
                        }
                    }
                    if (coord + 1 < limit) {
                        const double pn = st.phi[gi + step];
                        if ((pn >= 0.0) != is_pos) {
                            const double d = std::abs(p) / std::max(std::abs(p - pn), kEps);
                            best_d = std::min(best_d, d);
                        }
                    }
                    if (std::isfinite(best_d)) {
                        const double clamped = std::max(best_d, 1e-4);
                        inv_d2_sum += 1.0 / (clamped * clamped);
                    }
                };
                if (g.ndim == 3) check_axis(gz, g.dims[0], g.strides[0]);
                check_axis(gy, g.dims[1], g.dims[2]);
                check_axis(gx, g.dims[2], 1);

                if (inv_d2_sum > 0.0) {
                    const double d_sub = std::clamp(1.0 / std::sqrt(inv_d2_sum), 0.0, 1.0);
                    if (is_pos) {
                        seed_pos[bi] = 1;
                        sval_pos[bi] = d_sub;
                        any_pos_seed = true;
                    } else {
                        seed_neg[bi] = 1;
                        sval_neg[bi] = d_sub;
                        any_neg_seed = true;
                    }
                }
            }
        }
    }

    if (!any_pos_seed || !any_neg_seed) {
        return;
    }

    std::array<std::size_t, 3> bshape_arr{};
    std::span<const std::size_t> bshape_span;
    if (g.ndim == 2) {
        bshape_arr = {bH, bW, 1};
        bshape_span = std::span<const std::size_t>(bshape_arr.data(), 2);
    } else {
        bshape_arr = {bD, bH, bW};
        bshape_span = std::span<const std::size_t>(bshape_arr.data(), 3);
    }

    const std::vector<double> d_pos = eikonal::fast_marching_nd(
        bshape_span, speed_pos.data(), seed_pos.data(), sval_pos.data());
    const std::vector<double> d_neg = eikonal::fast_marching_nd(
        bshape_span, speed_neg.data(), seed_neg.data(), sval_neg.data());

    for (std::size_t bz = 0; bz < bD; ++bz) {
        const std::size_t gz = bmin[0] + bz;
        for (std::size_t by = 0; by < bH; ++by) {
            const std::size_t gy = bmin[1] + by;
            for (std::size_t bx = 0; bx < bW; ++bx) {
                const std::size_t gx = bmin[2] + bx;
                const std::size_t gi = g.idx(gz, gy, gx);
                const std::int8_t s = st.status[gi];
                if (s < -2 || s > 2) {
                    continue;
                }
                const std::size_t bi = bz * b_stride_z + by * bW + bx;
                if (st.phi[gi] >= 0.0) {
                    if (std::isfinite(d_pos[bi])) {
                        st.phi[gi] = d_pos[bi];
                    }
                } else {
                    if (std::isfinite(d_neg[bi])) {
                        st.phi[gi] = -d_neg[bi];
                    }
                }
            }
        }
    }

    rebuild_layers_from_phi(st);
}

} // namespace

NarrowBandLevelSetResult level_set_narrow_band(
    const double* image,
    std::span<const std::size_t> shape,
    const double* init_phi,
    const NarrowBandLevelSetOptions& options) {
    const std::size_t total = checked_numel(shape);
    if (!image) {
        throw std::invalid_argument("level_set_narrow_band image pointer must be non-null");
    }
    validate_options(options);

    const Grid3D g(shape);

    double img_min = image[0];
    double img_max = image[0];
    for (std::size_t i = 0; i < total; ++i) {
        const double v = image[i];
        if (!std::isfinite(v)) {
            throw std::domain_error("level_set_narrow_band image contains non-finite values");
        }
        img_min = std::min(img_min, v);
        img_max = std::max(img_max, v);
    }

    std::vector<double> img_norm(total, 0.0);
    const double img_range = img_max - img_min;
    if (img_range > 0.0) {
        const double inv_range = 1.0 / img_range;
        for (std::size_t i = 0; i < total; ++i) {
            img_norm[i] = (image[i] - img_min) * inv_range;
        }
    }

    std::vector<std::uint8_t> init_mask(total, 0);
    std::size_t pos_count = 0;
    if (init_phi != nullptr) {
        for (std::size_t i = 0; i < total; ++i) {
            const double p = init_phi[i];
            if (!std::isfinite(p)) {
                throw std::domain_error("level_set_narrow_band init_phi contains non-finite values");
            }
            if (p >= 0.0) {
                init_mask[i] = 1;
                ++pos_count;
            }
        }
    } else {
        // Centered disk / ellipsoid initialization when init_phi is omitted.
        const double cz = 0.5 * static_cast<double>(g.dims[0] - 1);
        const double cy = 0.5 * static_cast<double>(g.dims[1] - 1);
        const double cx = 0.5 * static_cast<double>(g.dims[2] - 1);
        const std::size_t min_dim = (g.ndim == 2)
            ? std::min(g.dims[1], g.dims[2])
            : std::min({g.dims[0], g.dims[1], g.dims[2]});
        const double radius = std::max(1.0, 0.375 * static_cast<double>(min_dim));
        const double r2 = radius * radius;
        for (std::size_t z = 0; z < g.dims[0]; ++z) {
            const double dz = (g.ndim == 3) ? (static_cast<double>(z) - cz) : 0.0;
            for (std::size_t y = 0; y < g.dims[1]; ++y) {
                const double dy = static_cast<double>(y) - cy;
                for (std::size_t x = 0; x < g.dims[2]; ++x) {
                    const double dx = static_cast<double>(x) - cx;
                    if (dz * dz + dy * dy + dx * dx <= r2) {
                        init_mask[g.idx(z, y, x)] = 1;
                        ++pos_count;
                    }
                }
            }
        }
    }

    NarrowBandLevelSetResult result;
    result.mask = init_mask;
    result.phi.resize(total);

    if (pos_count == 0 || pos_count == total) {
        const double fill_val = (pos_count == total) ? kFarPosPhi : kFarNegPhi;
        std::fill(result.phi.begin(), result.phi.end(), fill_val);
        result.iterations = 0;
        return result;
    }

    // Exact N-D signed Euclidean distance transform for initial narrow-band SDF.
    signed_distance_transform_into(init_mask.data(), shape, {}, result.phi.data());
    for (std::size_t i = 0; i < total; ++i) {
        const double d = result.phi[i];
        result.phi[i] = (d > 0.0) ? (d - 0.5) : (d + 0.5);
    }

    if (options.max_iters == 0) {
        result.iterations = 0;
        return result;
    }

    GacField gac;
    if (options.method == NarrowBandMethod::gac) {
        gac = build_gac_field(img_norm, g);
    }

    WhitakerState st;
    st.phi = std::move(result.phi);
    st.status.assign(total, 0);
    rebuild_layers_from_phi(st);

    // Track Chan-Vese region sums incrementally in O(1) per sign flip.
    double sum_in = 0.0;
    double sum_out = 0.0;
    std::size_t count_in = 0;
    std::size_t count_out = 0;
    for (std::size_t i = 0; i < total; ++i) {
        if (st.phi[i] >= 0.0) {
            sum_in += img_norm[i];
            ++count_in;
        } else {
            sum_out += img_norm[i];
            ++count_out;
        }
    }

    std::vector<double> updates;
    std::vector<double> old_phi_l0;
    std::vector<std::size_t> next_L0;
    std::vector<std::size_t> S_p1;
    std::vector<std::size_t> S_n1;
    std::vector<std::size_t> S_p2;
    std::vector<std::size_t> S_n2;

    const double gac_balloon = options.lambda1 - options.lambda2;
    std::size_t completed = 0;

    for (std::size_t iter = 0; iter < options.max_iters; ++iter) {
        if (st.L0.empty()) {
            break;
        }

        const double c1 = (count_in > 0) ? (sum_in / static_cast<double>(count_in)) : 0.0;
        const double c2 = (count_out > 0) ? (sum_out / static_cast<double>(count_out)) : 0.0;

        updates.resize(st.L0.size());
        double sq_change = 0.0;

        for (std::size_t k = 0; k < st.L0.size(); ++k) {
            const std::size_t i = st.L0[k];
            double pz = 0.0, py = 0.0, px = 0.0, gmag = 0.0, curv_g = 0.0;
            compute_level_set_derivatives(st.phi, g, i, pz, py, px, gmag, curv_g);

            double speed = 0.0;
            if (options.method == NarrowBandMethod::chan_vese) {
                const double diff1 = img_norm[i] - c1;
                const double diff2 = img_norm[i] - c2;
                const double region_force = -options.lambda1 * diff1 * diff1 + options.lambda2 * diff2 * diff2;
                speed = options.mu * curv_g + region_force;
            } else {
                const double edge_stop = gac.g[i];
                const double advect = (g.ndim == 3 ? gac.dg_dz[i] * pz : 0.0) +
                                      gac.dg_dy[i] * py + gac.dg_dx[i] * px;
                const double advect_w = std::max(1.0, options.mu);
                speed = options.mu * edge_stop * curv_g + advect_w * advect + gac_balloon * edge_stop * gmag;
            }

            const double delta = std::clamp(options.dt * speed, -0.49, 0.49);
            updates[k] = delta;
            sq_change += delta * delta;
        }

        // Apply L0 updates, preserving |grad phi| <= 1 across opposite-sign neighbors
        // so L0 never tears when foreground and background push apart at a converged edge.
        for (std::size_t k = 0; k < st.L0.size(); ++k) {
            const std::size_t i = st.L0[k];
            updates[k] = st.phi[i] + updates[k]; // temporarily store candidate phi_new in updates[k]
        }
        old_phi_l0.resize(st.L0.size());
        for (std::size_t k = 0; k < st.L0.size(); ++k) {
            old_phi_l0[k] = st.phi[st.L0[k]];
            st.phi[st.L0[k]] = updates[k];
        }
        sq_change = 0.0;
        for (std::size_t k = 0; k < st.L0.size(); ++k) {
            const std::size_t i = st.L0[k];
            const double old_p = old_phi_l0[k];
            double new_p = st.phi[i];
            bool has_opp = false;
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if ((st.phi[nb] >= 0.0) != (new_p >= 0.0)) {
                    has_opp = true;
                }
            });
            if (has_opp) {
                new_p = (new_p >= 0.0) ? std::min(new_p, 0.5) : std::max(new_p, -0.5);
            }
            updates[k] = new_p;
            const double d = new_p - old_p;
            sq_change += d * d;
        }
        const double rms_change = std::sqrt(sq_change / static_cast<double>(st.L0.size()));

        for (std::size_t k = 0; k < st.L0.size(); ++k) {
            const std::size_t i = st.L0[k];
            const double old_p = old_phi_l0[k];
            const double new_p = updates[k];
            st.phi[i] = new_p;
            if ((old_p >= 0.0) != (new_p >= 0.0)) {
                const double val = img_norm[i];
                if (new_p >= 0.0) {
                    sum_in += val;
                    ++count_in;
                    sum_out -= val;
                    --count_out;
                } else {
                    sum_out += val;
                    ++count_out;
                    sum_in -= val;
                    --count_in;
                }
            }
        }

        // Whitaker 5-layer active list maintenance.
        next_L0.clear();
        S_p1.clear();
        S_n1.clear();
        S_p2.clear();
        S_n2.clear();

        // 1. Partition L0
        for (std::size_t i : st.L0) {
            const double v = st.phi[i];
            if (v > 0.5) {
                st.status[i] = 1;
                S_p1.push_back(i);
            } else if (v < -0.5) {
                st.status[i] = -1;
                S_n1.push_back(i);
            } else {
                st.status[i] = 0;
                next_L0.push_back(i);
            }
        }

        // 2. Scan Lp1
        for (std::size_t i : st.Lp1) {
            double min_l0 = std::numeric_limits<double>::infinity();
            double min_n1 = std::numeric_limits<double>::infinity();
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == 0) {
                    min_l0 = std::min(min_l0, st.phi[nb]);
                } else if (st.status[nb] == -1) {
                    min_n1 = std::min(min_n1, st.phi[nb]);
                }
            });
            const double m = std::isfinite(min_l0) ? min_l0 : min_n1;
            if (!std::isfinite(m)) {
                st.status[i] = 2;
                S_p2.push_back(i);
            } else {
                const double v = m + 1.0;
                st.phi[i] = v;
                if (v <= 0.5) {
                    st.status[i] = 0;
                    next_L0.push_back(i);
                } else if (v > 1.5) {
                    st.status[i] = 2;
                    S_p2.push_back(i);
                } else {
                    st.status[i] = 1;
                    S_p1.push_back(i);
                }
            }
        }

        // 3. Scan Ln1
        for (std::size_t i : st.Ln1) {
            double max_l0 = -std::numeric_limits<double>::infinity();
            double max_p1 = -std::numeric_limits<double>::infinity();
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == 0) {
                    max_l0 = std::max(max_l0, st.phi[nb]);
                } else if (st.status[nb] == 1) {
                    max_p1 = std::max(max_p1, st.phi[nb]);
                }
            });
            const double m = std::isfinite(max_l0) ? max_l0 : max_p1;
            if (!std::isfinite(m)) {
                st.status[i] = -2;
                S_n2.push_back(i);
            } else {
                const double v = m - 1.0;
                st.phi[i] = v;
                if (v >= -0.5) {
                    st.status[i] = 0;
                    next_L0.push_back(i);
                } else if (v < -1.5) {
                    st.status[i] = -2;
                    S_n2.push_back(i);
                } else {
                    st.status[i] = -1;
                    S_n1.push_back(i);
                }
            }
        }

        // 4. Scan Lp2
        for (std::size_t i : st.Lp2) {
            double min_p1 = std::numeric_limits<double>::infinity();
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == 1) {
                    min_p1 = std::min(min_p1, st.phi[nb]);
                }
            });
            if (!std::isfinite(min_p1)) {
                st.status[i] = 3;
                st.phi[i] = kFarPosPhi;
            } else {
                const double v = min_p1 + 1.0;
                st.phi[i] = v;
                if (v <= 1.5) {
                    st.status[i] = 1;
                    S_p1.push_back(i);
                } else {
                    st.status[i] = 2;
                    S_p2.push_back(i);
                }
            }
        }

        // 5. Scan Ln2
        for (std::size_t i : st.Ln2) {
            double max_n1 = -std::numeric_limits<double>::infinity();
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == -1) {
                    max_n1 = std::max(max_n1, st.phi[nb]);
                }
            });
            if (!std::isfinite(max_n1)) {
                st.status[i] = -3;
                st.phi[i] = kFarNegPhi;
            } else {
                const double v = max_n1 - 1.0;
                st.phi[i] = v;
                if (v >= -1.5) {
                    st.status[i] = -1;
                    S_n1.push_back(i);
                } else {
                    st.status[i] = -2;
                    S_n2.push_back(i);
                }
            }
        }

        // 6. Expand outward from next_L0 -> S_p1/S_n1 -> S_p2/S_n2
        for (std::size_t i : next_L0) {
            const double v = st.phi[i];
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] >= 2) {
                    st.phi[nb] = v + 1.0;
                    st.status[nb] = 1;
                    S_p1.push_back(nb);
                } else if (st.status[nb] <= -2) {
                    st.phi[nb] = v - 1.0;
                    st.status[nb] = -1;
                    S_n1.push_back(nb);
                }
            });
        }
        compact_layer(S_p1, st.status, 1);
        compact_layer(S_n1, st.status, -1);

        for (std::size_t i : S_p1) {
            const double v = st.phi[i];
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == 3) {
                    st.phi[nb] = v + 1.0;
                    st.status[nb] = 2;
                    S_p2.push_back(nb);
                }
            });
        }
        for (std::size_t i : S_n1) {
            const double v = st.phi[i];
            g.for_each_neighbor(i, [&](std::size_t nb) {
                if (st.status[nb] == -3) {
                    st.phi[nb] = v - 1.0;
                    st.status[nb] = -2;
                    S_n2.push_back(nb);
                }
            });
        }
        compact_layer(S_p2, st.status, 2);
        compact_layer(S_n2, st.status, -2);

        st.L0.swap(next_L0);
        st.Lp1.swap(S_p1);
        st.Ln1.swap(S_n1);
        st.Lp2.swap(S_p2);
        st.Ln2.swap(S_n2);

        ++completed;

        if (options.reinit_interval > 0 && (completed % options.reinit_interval == 0)) {
            reinitialize_narrow_band(st, g);
        }

        if (iter >= 4 && rms_change < options.tol) {
            break;
        }
    }

    result.phi = std::move(st.phi);
    result.iterations = completed;
    for (std::size_t i = 0; i < total; ++i) {
        result.mask[i] = (result.phi[i] >= 0.0) ? std::uint8_t{1} : std::uint8_t{0};
    }
    return result;
}

} // namespace slimcv
