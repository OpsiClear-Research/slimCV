#include "slimcv/eikonal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::eikonal {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::size_t kNotInHeap = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kInlineDims = 16;

std::size_t checked_shape_product(std::span<const std::size_t> shape) {
    if (shape.empty()) {
        throw std::invalid_argument("Eikonal solver requires rank D >= 1");
    }
    std::size_t total = 1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 0) {
            throw std::invalid_argument("Eikonal grid dimensions must be positive");
        }
        if (total > std::numeric_limits<std::size_t>::max() / shape[d]) {
            throw std::overflow_error("Eikonal grid size overflows size_t");
        }
        total *= shape[d];
    }
    return total;
}

void validate_inputs(
    std::size_t total,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values) {
    if (!speed || !seed_mask) {
        throw std::invalid_argument("speed and seed_mask must be non-null");
    }
    for (std::size_t i = 0; i < total; ++i) {
        const double f = speed[i];
        if (!std::isfinite(f) || f < 0.0) {
            throw std::invalid_argument("speed must be finite and non-negative");
        }
        if (seed_mask[i] != 0 && seed_values != nullptr) {
            if (!std::isfinite(seed_values[i])) {
                throw std::invalid_argument("seed_values must be finite");
            }
        }
    }
}

std::vector<double> validate_spacing(std::size_t ndim, const double* spacing) {
    std::vector<double> h(ndim, 1.0);
    if (spacing) {
        for (std::size_t d = 0; d < ndim; ++d) {
            if (!std::isfinite(spacing[d]) || spacing[d] <= 0.0) {
                throw std::invalid_argument("spacing values must be finite and strictly positive");
            }
            h[d] = spacing[d];
        }
    }
    return h;
}

// Upwind Godunov quadratic solver for n_valid > 0 finite axis minima t[0..n_valid-1]
// with corresponding inverse-squared spacings w[k] = 1 / h_k^2.
// Sorts t/w in-place in ascending order of t.
// FORMAL_PIN_START:EIKONAL_QUAD
inline double solve_godunov_small(double* t, double* w, std::size_t n_valid, double speed) noexcept {
    // Insertion sort (n_valid is tiny, typically <= 3..16)
    for (std::size_t i = 1; i < n_valid; ++i) {
        const double ti = t[i];
        const double wi = w[i];
        std::size_t j = i;
        while (j > 0 && t[j - 1] > ti) {
            t[j] = t[j - 1];
            w[j] = w[j - 1];
            --j;
        }
        t[j] = ti;
        w[j] = wi;
    }

    const double inv_f2 = 1.0 / (speed * speed);
    const double t0 = t[0];
    double T = t0 + 1.0 / (speed * std::sqrt(w[0]));
    double A = w[0];
    double B = 0.0;
    double sum_wd2 = 0.0;

    for (std::size_t k = 1; k < n_valid; ++k) {
        if (T <= t[k]) {
            break;
        }
        const double d = t[k] - t0;
        const double wk = w[k];
        A += wk;
        B += wk * d;
        sum_wd2 += wk * d * d;
        const double disc = A * inv_f2 - (A * sum_wd2 - B * B);
        const double u = (B + std::sqrt(std::max(disc, 0.0))) / A;
        T = t0 + u;
    }
    return T;
}

inline double solve_godunov_2d_vals(
    double tx, double ty,
    double inv_hx2, double inv_hy2,
    double speed) noexcept {
    const bool fx = std::isfinite(tx);
    const bool fy = std::isfinite(ty);
    if (!fx && !fy) return kInf;
    if (fx && !fy) return tx + 1.0 / (speed * std::sqrt(inv_hx2));
    if (!fx && fy) return ty + 1.0 / (speed * std::sqrt(inv_hy2));

    double t0 = tx;
    double t1 = ty;
    double w0 = inv_hx2;
    double w1 = inv_hy2;
    if (t1 < t0) {
        std::swap(t0, t1);
        std::swap(w0, w1);
    }
    const double T1 = t0 + 1.0 / (speed * std::sqrt(w0));
    if (T1 <= t1) {
        return T1;
    }
    const double d = t1 - t0;
    const double A = w0 + w1;
    const double B = w1 * d;
    const double disc = A / (speed * speed) - w0 * w1 * d * d;
    return t0 + (B + std::sqrt(std::max(disc, 0.0))) / A;
}
// FORMAL_PIN_END:EIKONAL_QUAD

class IndexedMinHeap {
public:
    IndexedMinHeap(std::size_t num_nodes, const std::vector<double>& values)
        : values_(values), pos_(num_nodes, kNotInHeap) {}

    bool empty() const noexcept { return heap_.empty(); }

    void push_or_decrease(std::size_t node) {
        std::size_t idx = pos_[node];
        if (idx == kNotInHeap) {
            idx = heap_.size();
            heap_.push_back(node);
            pos_[node] = idx;
        }
        sift_up(idx);
    }

    std::size_t pop_min() {
        const std::size_t top = heap_[0];
        pos_[top] = kNotInHeap;
        const std::size_t last = heap_.back();
        heap_.pop_back();
        if (!heap_.empty()) {
            heap_[0] = last;
            pos_[last] = 0;
            sift_down(0);
        }
        return top;
    }

private:
    const std::vector<double>& values_;
    std::vector<std::size_t> heap_;
    std::vector<std::size_t> pos_;

    void sift_up(std::size_t idx) {
        const std::size_t node = heap_[idx];
        const double val = values_[node];
        while (idx > 0) {
            const std::size_t parent = (idx - 1) >> 1;
            const std::size_t p_node = heap_[parent];
            if (val >= values_[p_node]) break;
            heap_[idx] = p_node;
            pos_[p_node] = idx;
            idx = parent;
        }
        heap_[idx] = node;
        pos_[node] = idx;
    }

    void sift_down(std::size_t idx) {
        const std::size_t n = heap_.size();
        const std::size_t node = heap_[idx];
        const double val = values_[node];
        while (true) {
            const std::size_t left = (idx << 1) + 1;
            if (left >= n) break;
            const std::size_t right = left + 1;
            std::size_t best = left;
            if (right < n && values_[heap_[right]] < values_[heap_[left]]) {
                best = right;
            }
            const std::size_t b_node = heap_[best];
            if (val <= values_[b_node]) break;
            heap_[idx] = b_node;
            pos_[b_node] = idx;
            idx = best;
        }
        heap_[idx] = node;
        pos_[node] = idx;
    }
};

} // namespace

std::vector<double> fast_marching_nd(
    std::span<const std::size_t> shape,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values,
    const double* spacing) {
    const std::size_t ndim = shape.size();
    const std::size_t total = checked_shape_product(shape);
    validate_inputs(total, speed, seed_mask, seed_values);
    const std::vector<double> h = validate_spacing(ndim, spacing);

    std::vector<double> inv_h2(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        inv_h2[d] = 1.0 / (h[d] * h[d]);
    }

    std::vector<std::size_t> strides(ndim, 1);
    for (std::size_t d = ndim; d-- > 1;) {
        strides[d - 1] = strides[d] * shape[d];
    }

    enum State : std::uint8_t { kFar = 0, kTrial = 1, kFrozen = 2 };
    std::vector<double> T(total, kInf);
    std::vector<std::uint8_t> state(total, kFar);
    std::vector<std::uint8_t> is_seed(total, 0);

    IndexedMinHeap heap(total, T);
    for (std::size_t i = 0; i < total; ++i) {
        if (seed_mask[i] != 0) {
            is_seed[i] = 1;
            T[i] = seed_values ? seed_values[i] : 0.0;
            state[i] = kTrial;
            heap.push_or_decrease(i);
        }
    }

    std::vector<std::size_t> coords(ndim, 0);
    std::array<double, kInlineDims> t_buf_inline{};
    std::array<double, kInlineDims> w_buf_inline{};
    std::vector<double> t_buf_heap;
    std::vector<double> w_buf_heap;
    if (ndim > kInlineDims) {
        t_buf_heap.resize(ndim);
        w_buf_heap.resize(ndim);
    }
    double* t_buf = (ndim <= kInlineDims) ? t_buf_inline.data() : t_buf_heap.data();
    double* w_buf = (ndim <= kInlineDims) ? w_buf_inline.data() : w_buf_heap.data();

    auto update_neighbor = [&](std::size_t v, const std::vector<std::size_t>& v_coords) {
        if (state[v] == kFrozen || is_seed[v] || speed[v] <= 0.0) {
            return;
        }
        std::size_t n_valid = 0;
        for (std::size_t k = 0; k < ndim; ++k) {
            double tmin = kInf;
            const std::size_t st = strides[k];
            if (v_coords[k] > 0 && state[v - st] == kFrozen) {
                tmin = std::min(tmin, T[v - st]);
            }
            if (v_coords[k] + 1 < shape[k] && state[v + st] == kFrozen) {
                tmin = std::min(tmin, T[v + st]);
            }
            if (std::isfinite(tmin)) {
                t_buf[n_valid] = tmin;
                w_buf[n_valid] = inv_h2[k];
                ++n_valid;
            }
        }
        if (n_valid == 0) return;
        const double T_new = solve_godunov_small(t_buf, w_buf, n_valid, speed[v]);
        if (T_new < T[v]) {
            T[v] = T_new;
            state[v] = kTrial;
            heap.push_or_decrease(v);
        }
    };

    while (!heap.empty()) {
        const std::size_t u = heap.pop_min();
        state[u] = kFrozen;

        // Unravel coordinates of u once per pop
        std::size_t rem = u;
        for (std::size_t d = 0; d < ndim; ++d) {
            coords[d] = rem / strides[d];
            rem %= strides[d];
        }

        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t st = strides[d];
            const std::size_t cd = coords[d];
            if (cd > 0) {
                coords[d] = cd - 1;
                update_neighbor(u - st, coords);
                coords[d] = cd;
            }
            if (cd + 1 < shape[d]) {
                coords[d] = cd + 1;
                update_neighbor(u + st, coords);
                coords[d] = cd;
            }
        }
    }

    return T;
}

std::vector<double> fast_sweeping_2d(
    std::size_t height,
    std::size_t width,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values,
    double dy,
    double dx,
    double tol,
    std::size_t max_iters) {
    if (height == 0 || width == 0) {
        throw std::invalid_argument("fast_sweeping_2d dimensions must be positive");
    }
    if (!std::isfinite(dy) || dy <= 0.0 || !std::isfinite(dx) || dx <= 0.0) {
        throw std::invalid_argument("fast_sweeping_2d spacing must be finite and strictly positive");
    }
    if (!std::isfinite(tol) || tol < 0.0) {
        throw std::invalid_argument("fast_sweeping_2d tol must be finite and non-negative");
    }
    if (max_iters == 0) {
        throw std::invalid_argument("fast_sweeping_2d max_iters must be >= 1");
    }

    const std::size_t total = height * width;
    validate_inputs(total, speed, seed_mask, seed_values);

    std::vector<double> T(total, kInf);
    std::vector<std::uint8_t> fixed(total, 0);
    bool has_seed = false;
    for (std::size_t i = 0; i < total; ++i) {
        if (seed_mask[i] != 0) {
            fixed[i] = 1;
            T[i] = seed_values ? seed_values[i] : 0.0;
            has_seed = true;
        } else if (speed[i] <= 0.0) {
            fixed[i] = 1; // obstacle stays +inf
        }
    }
    if (!has_seed) {
        return T;
    }

    const double inv_hx2 = 1.0 / (dx * dx);
    const double inv_hy2 = 1.0 / (dy * dy);

    auto sweep_step = [&](std::size_t r, std::size_t c, double& max_delta) {
        const std::size_t idx = r * width + c;
        if (fixed[idx]) return;

        double tx = kInf;
        if (c > 0) tx = std::min(tx, T[idx - 1]);
        if (c + 1 < width) tx = std::min(tx, T[idx + 1]);

        double ty = kInf;
        if (r > 0) ty = std::min(ty, T[idx - width]);
        if (r + 1 < height) ty = std::min(ty, T[idx + width]);

        const double T_cand = solve_godunov_2d_vals(tx, ty, inv_hx2, inv_hy2, speed[idx]);
        const double T_old = T[idx];
        if (T_cand < T_old) {
            const double delta = std::isinf(T_old) ? kInf : (T_old - T_cand);
            T[idx] = T_cand;
            if (delta > max_delta) max_delta = delta;
        }
    };

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        double max_delta = 0.0;

        // Sweep 1: r++, c++
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                sweep_step(r, c, max_delta);
            }
        }
        // Sweep 2: r--, c++
        for (std::size_t r = height; r-- > 0;) {
            for (std::size_t c = 0; c < width; ++c) {
                sweep_step(r, c, max_delta);
            }
        }
        // Sweep 3: r--, c--
        for (std::size_t r = height; r-- > 0;) {
            for (std::size_t c = width; c-- > 0;) {
                sweep_step(r, c, max_delta);
            }
        }
        // Sweep 4: r++, c--
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = width; c-- > 0;) {
                sweep_step(r, c, max_delta);
            }
        }

        if (max_delta <= tol) {
            break;
        }
    }

    return T;
}

std::vector<double> fast_sweeping_3d(
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values,
    double dz,
    double dy,
    double dx,
    double tol,
    std::size_t max_iters) {
    const std::array<std::size_t, 3> shape_arr{depth, height, width};
    const std::size_t total = checked_shape_product(shape_arr);
    if (!std::isfinite(dz) || dz <= 0.0 ||
        !std::isfinite(dy) || dy <= 0.0 ||
        !std::isfinite(dx) || dx <= 0.0) {
        throw std::invalid_argument("fast_sweeping_3d spacing must be finite and strictly positive");
    }
    if (!std::isfinite(tol) || tol < 0.0) {
        throw std::invalid_argument("fast_sweeping_3d tol must be finite and non-negative");
    }
    if (max_iters == 0) {
        throw std::invalid_argument("fast_sweeping_3d max_iters must be >= 1");
    }

    validate_inputs(total, speed, seed_mask, seed_values);

    std::vector<double> T(total, kInf);
    std::vector<std::uint8_t> fixed(total, 0);
    bool has_seed = false;
    for (std::size_t i = 0; i < total; ++i) {
        if (seed_mask[i] != 0) {
            fixed[i] = 1;
            T[i] = seed_values ? seed_values[i] : 0.0;
            has_seed = true;
        } else if (speed[i] <= 0.0) {
            fixed[i] = 1;
        }
    }
    if (!has_seed) {
        return T;
    }

    const std::size_t hw = height * width;
    const double inv_hz2 = 1.0 / (dz * dz);
    const double inv_hy2 = 1.0 / (dy * dy);
    const double inv_hx2 = 1.0 / (dx * dx);

    auto sweep_step = [&](std::size_t z, std::size_t y, std::size_t x, double& max_delta) {
        const std::size_t idx = z * hw + y * width + x;
        if (fixed[idx]) return;

        double t_arr[3];
        double w_arr[3];
        std::size_t n_valid = 0;

        double tz = kInf;
        if (z > 0) tz = std::min(tz, T[idx - hw]);
        if (z + 1 < depth) tz = std::min(tz, T[idx + hw]);
        if (std::isfinite(tz)) {
            t_arr[n_valid] = tz;
            w_arr[n_valid] = inv_hz2;
            ++n_valid;
        }

        double ty = kInf;
        if (y > 0) ty = std::min(ty, T[idx - width]);
        if (y + 1 < height) ty = std::min(ty, T[idx + width]);
        if (std::isfinite(ty)) {
            t_arr[n_valid] = ty;
            w_arr[n_valid] = inv_hy2;
            ++n_valid;
        }

        double tx = kInf;
        if (x > 0) tx = std::min(tx, T[idx - 1]);
        if (x + 1 < width) tx = std::min(tx, T[idx + 1]);
        if (std::isfinite(tx)) {
            t_arr[n_valid] = tx;
            w_arr[n_valid] = inv_hx2;
            ++n_valid;
        }

        if (n_valid == 0) return;
        const double T_cand = solve_godunov_small(t_arr, w_arr, n_valid, speed[idx]);
        const double T_old = T[idx];
        if (T_cand < T_old) {
            const double delta = std::isinf(T_old) ? kInf : (T_old - T_cand);
            T[idx] = T_cand;
            if (delta > max_delta) max_delta = delta;
        }
    };

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        double max_delta = 0.0;
        for (int dir = 0; dir < 8; ++dir) {
            const bool fwd_z = (dir & 4) == 0;
            const bool fwd_y = (dir & 2) == 0;
            const bool fwd_x = (dir & 1) == 0;
            for (std::size_t iz = 0; iz < depth; ++iz) {
                const std::size_t z = fwd_z ? iz : (depth - 1 - iz);
                for (std::size_t iy = 0; iy < height; ++iy) {
                    const std::size_t y = fwd_y ? iy : (height - 1 - iy);
                    for (std::size_t ix = 0; ix < width; ++ix) {
                        const std::size_t x = fwd_x ? ix : (width - 1 - ix);
                        sweep_step(z, y, x, max_delta);
                    }
                }
            }
        }
        if (max_delta <= tol) {
            break;
        }
    }

    return T;
}

std::vector<double> fast_sweeping_nd(
    std::span<const std::size_t> shape,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values,
    const double* spacing,
    double tol,
    std::size_t max_iters) {
    const std::size_t ndim = shape.size();
    const std::size_t total = checked_shape_product(shape);
    const std::vector<double> h = validate_spacing(ndim, spacing);

    if (ndim == 2) {
        return fast_sweeping_2d(
            shape[0], shape[1], speed, seed_mask, seed_values, h[0], h[1], tol, max_iters);
    }
    if (ndim == 3) {
        return fast_sweeping_3d(
            shape[0], shape[1], shape[2], speed, seed_mask, seed_values, h[0], h[1], h[2], tol, max_iters);
    }

    if (!std::isfinite(tol) || tol < 0.0) {
        throw std::invalid_argument("fast_sweeping_nd tol must be finite and non-negative");
    }
    if (max_iters == 0) {
        throw std::invalid_argument("fast_sweeping_nd max_iters must be >= 1");
    }
    if (ndim > 16) {
        throw std::invalid_argument("fast_sweeping_nd supports rank up to 16 (2^D sweeps)");
    }

    validate_inputs(total, speed, seed_mask, seed_values);

    std::vector<double> T(total, kInf);
    std::vector<std::uint8_t> fixed(total, 0);
    bool has_seed = false;
    for (std::size_t i = 0; i < total; ++i) {
        if (seed_mask[i] != 0) {
            fixed[i] = 1;
            T[i] = seed_values ? seed_values[i] : 0.0;
            has_seed = true;
        } else if (speed[i] <= 0.0) {
            fixed[i] = 1;
        }
    }
    if (!has_seed) {
        return T;
    }

    if (ndim == 1) {
        const std::size_t n = shape[0];
        const double h0 = h[0];
        for (std::size_t iter = 0; iter < max_iters; ++iter) {
            double max_delta = 0.0;
            for (int dir = 0; dir < 2; ++dir) {
                for (std::size_t k = 0; k < n; ++k) {
                    const std::size_t i = (dir == 0) ? k : (n - 1 - k);
                    if (fixed[i]) continue;
                    double tmin = kInf;
                    if (i > 0) tmin = std::min(tmin, T[i - 1]);
                    if (i + 1 < n) tmin = std::min(tmin, T[i + 1]);
                    if (!std::isfinite(tmin)) continue;
                    const double T_cand = tmin + h0 / speed[i];
                    const double T_old = T[i];
                    if (T_cand < T_old) {
                        const double delta = std::isinf(T_old) ? kInf : (T_old - T_cand);
                        T[i] = T_cand;
                        if (delta > max_delta) max_delta = delta;
                    }
                }
            }
            if (max_delta <= tol) break;
        }
        return T;
    }

    // General D >= 4: 2^D sweeps via coordinate-odometer iteration (zero divisions).
    std::vector<std::size_t> strides(ndim, 1);
    for (std::size_t d = ndim; d-- > 1;) {
        strides[d - 1] = strides[d] * shape[d];
    }
    std::vector<double> inv_h2(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        inv_h2[d] = 1.0 / (h[d] * h[d]);
    }

    std::vector<std::size_t> coords(ndim, 0);
    std::array<double, kInlineDims> t_buf{};
    std::array<double, kInlineDims> w_buf{};
    const std::size_t n_sweeps = std::size_t{1} << ndim;

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        double max_delta = 0.0;
        for (std::size_t dir_mask = 0; dir_mask < n_sweeps; ++dir_mask) {
            std::size_t flat = 0;
            for (std::size_t d = 0; d < ndim; ++d) {
                const bool fwd = ((dir_mask >> d) & 1U) == 0;
                coords[d] = fwd ? 0 : (shape[d] - 1);
                flat += coords[d] * strides[d];
            }

            for (std::size_t step = 0; step < total; ++step) {
                if (!fixed[flat]) {
                    std::size_t n_valid = 0;
                    for (std::size_t d = 0; d < ndim; ++d) {
                        double tmin = kInf;
                        const std::size_t st = strides[d];
                        if (coords[d] > 0) tmin = std::min(tmin, T[flat - st]);
                        if (coords[d] + 1 < shape[d]) tmin = std::min(tmin, T[flat + st]);
                        if (std::isfinite(tmin)) {
                            t_buf[n_valid] = tmin;
                            w_buf[n_valid] = inv_h2[d];
                            ++n_valid;
                        }
                    }
                    if (n_valid > 0) {
                        const double T_cand = solve_godunov_small(
                            t_buf.data(), w_buf.data(), n_valid, speed[flat]);
                        const double T_old = T[flat];
                        if (T_cand < T_old) {
                            const double delta = std::isinf(T_old) ? kInf : (T_old - T_cand);
                            T[flat] = T_cand;
                            if (delta > max_delta) max_delta = delta;
                        }
                    }
                }

                // Advance odometer
                for (std::size_t d = ndim; d-- > 0;) {
                    const bool fwd = ((dir_mask >> d) & 1U) == 0;
                    if (fwd) {
                        if (coords[d] + 1 < shape[d]) {
                            ++coords[d];
                            flat += strides[d];
                            break;
                        } else {
                            flat -= coords[d] * strides[d];
                            coords[d] = 0;
                        }
                    } else {
                        if (coords[d] > 0) {
                            --coords[d];
                            flat -= strides[d];
                            break;
                        } else {
                            coords[d] = shape[d] - 1;
                            flat += coords[d] * strides[d];
                        }
                    }
                }
            }
        }
        if (max_delta <= tol) {
            break;
        }
    }

    return T;
}

} // namespace slimcv::eikonal
