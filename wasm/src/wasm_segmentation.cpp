#include "wasm_ndarray.hpp"
#include "execution.hpp"

#include "slimcv/active_contour.hpp"
#include "slimcv/chan_vese.hpp"
#include "slimcv/component_consumers.hpp"
#include "slimcv/components.hpp"
#include "slimcv/expand_labels.hpp"
#include "slimcv/felzenszwalb.hpp"
#include "slimcv/find_boundaries.hpp"
#include "slimcv/flood_fill.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/image.hpp"
#include "slimcv/join_segmentations.hpp"
#include "slimcv/level_set.hpp"
#include "slimcv/local_extrema.hpp"
#include "slimcv/mark_boundaries.hpp"
#include "slimcv/morphological_snakes.hpp"
#include "slimcv/perceptual.hpp"
#include "slimcv/quickshift.hpp"
#include "slimcv/random_walker.hpp"
#include "slimcv/regular_grid.hpp"
#include "slimcv/regular_seeds.hpp"
#include "slimcv/slic.hpp"
#include "slimcv/watershed.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv {
std::vector<std::uint64_t> components_relabel_sequential_fast(const void*, std::size_t,
    std::size_t, bool, std::unordered_map<std::uint64_t, std::uint64_t>&);
void components_relabel_write_fast(const void*, std::size_t, std::size_t,
    const std::vector<std::uint64_t>&, std::uint64_t, std::unordered_map<std::uint64_t, std::uint64_t>&,
    void*, void*, void*, std::size_t);
bool components_clear_border_fast(const ComponentsView&, void*, std::size_t, std::size_t);
}

namespace slimcv::wasm::segmentation {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

ComponentsView make_components_view(const WasmInputView& v) {
    ComponentsView cv;
    cv.data = v.ptr;
    cv.type = to_pixel_type(v.dtype);
    cv.shape = v.shape;
    cv.strides = slimcv::wasm::c_ptrdiff_byte_strides(v.shape, dtype_size(v.dtype));
    return cv;
}

bool is_integer_dtype(WasmDType dt) {
    return dt == WasmDType::UInt8 || dt == WasmDType::Int8 ||
           dt == WasmDType::UInt16 || dt == WasmDType::Int16 ||
           dt == WasmDType::UInt32 || dt == WasmDType::Int32 ||
           dt == WasmDType::UInt64 || dt == WasmDType::Int64;
}

bool is_signed_dtype(WasmDType dt) {
    return dt == WasmDType::Int8 || dt == WasmDType::Int16 ||
           dt == WasmDType::Int32 || dt == WasmDType::Int64;
}

std::vector<double> gaussian_weights_1d(double sigma) {
    const int radius = static_cast<int>(4.0 * sigma + 0.5);
    const std::size_t len = static_cast<std::size_t>(2 * radius + 1);
    std::vector<double> w(len);
    const double var = sigma * sigma;
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-0.5 / var * static_cast<double>(i * i));
        w[static_cast<std::size_t>(i + radius)] = v;
        sum += v;
    }
    for (double& v : w) v /= sum;
    std::reverse(w.begin(), w.end());
    return w;
}

inline std::ptrdiff_t gauss_border_idx(std::ptrdiff_t x, std::size_t len, GaussianBorder mode) {
    const auto n = static_cast<std::ptrdiff_t>(len);
    if (x >= 0 && x < n) return x;
    if (mode == GaussianBorder::nearest) return std::clamp(x, std::ptrdiff_t(0), n - 1);
    if (n <= 1) return 0;
    const auto period = 2 * n;
    x %= period;
    if (x < 0) x += period;
    return x < n ? x : period - 1 - x;
}

void gaussian_2d_double_simd128(
    const double* src, double* dst, std::size_t H, std::size_t W, std::size_t C,
    const std::vector<double>& wy, GaussianBorder border_y,
    const std::vector<double>& wx, GaussianBorder border_x
) {
    if (H == 0 || W == 0 || C == 0) return;

    const std::size_t row_elems = W * C;
    const std::size_t elements = H * row_elems;
    const bool in_place = src == dst;
    if (wy.empty() && wx.empty()) {
        if (!in_place) std::copy_n(src, elements, dst);
        return;
    }

    std::vector<double> tmp;
    const double* input = src;
    if (in_place && !wy.empty()) {
        tmp.assign(src, src + elements);
        input = tmp.data();
    }

    const auto run_rows = [&](const auto& run) {
        const auto threads = slimcv::get_num_threads();
        if (!in_place && elements >= 32768 && threads > 1) {
            slimcv::detail::partition(H, threads, run);
        } else {
            run(0, H);
        }
    };

    const std::size_t ry = wy.size() / 2;
    const double vertical_center_weight = wy.empty() ? 1.0 : wy[ry];
    const auto vertical_neighbors = [&](std::size_t y, bool interior, std::size_t distance) {
        if (interior) {
            return std::make_pair(input + (y - distance) * row_elems,
                                  input + (y + distance) * row_elems);
        }
        const auto center = static_cast<std::ptrdiff_t>(y);
        const auto offset = static_cast<std::ptrdiff_t>(distance);
        const auto lo = gauss_border_idx(center - offset, H, border_y);
        const auto hi = gauss_border_idx(center + offset, H, border_y);
        return std::make_pair(input + static_cast<std::size_t>(lo) * row_elems,
                              input + static_cast<std::size_t>(hi) * row_elems);
    };

    const auto vertical_scalar = [&](const double* center, std::size_t y,
                                     bool interior, std::size_t i) {
        double sum = center[i] * vertical_center_weight;
        for (std::size_t j = 0; j < ry; ++j) {
            const auto rows = vertical_neighbors(y, interior, ry - j);
            sum += (rows.first[i] + rows.second[i]) * wy[j];
        }
        return sum;
    };

    const auto vertical_row = [&](std::size_t y, double* out_row) {
        const double* center = input + y * row_elems;
        const bool interior = y >= ry && ry < H - y;
        std::size_t i = 0;
#ifdef __wasm_simd128__
        const v128_t center_weight = wasm_f64x2_splat(vertical_center_weight);
        for (; row_elems - i >= 2; i += 2) {
            v128_t sum = wasm_f64x2_mul(wasm_v128_load(center + i), center_weight);
            for (std::size_t j = 0; j < ry; ++j) {
                const auto rows = vertical_neighbors(y, interior, ry - j);
                const v128_t pair = wasm_f64x2_add(wasm_v128_load(rows.first + i),
                                                  wasm_v128_load(rows.second + i));
                sum = wasm_f64x2_add(sum, wasm_f64x2_mul(pair, wasm_f64x2_splat(wy[j])));
            }
            wasm_v128_store(out_row + i, sum);
        }
#endif
        for (; i < row_elems; ++i) {
            out_row[i] = vertical_scalar(center, y, interior, i);
        }
    };

    if (wx.empty()) {
        run_rows([&](std::size_t begin, std::size_t end, auto...) {
            for (std::size_t y = begin; y < end; ++y) {
                vertical_row(y, dst + y * row_elems);
            }
        });
        return;
    }

    const std::size_t rx = wx.size() / 2;
    const double horizontal_center_weight = wx[rx];
    const std::size_t inside_begin = std::min(rx, W);
    const std::size_t inside_end = rx < W ? W - rx : 0;

    const auto horizontal_scalar = [&](const double* row, std::size_t stride, std::size_t x) {
        double sum = row[x * stride] * horizontal_center_weight;
        if (x >= inside_begin && x < inside_end) {
            for (std::size_t j = 0; j < rx; ++j) {
                const std::size_t distance = rx - j;
                sum += (row[(x - distance) * stride] + row[(x + distance) * stride]) * wx[j];
            }
        } else {
            const auto center = static_cast<std::ptrdiff_t>(x);
            for (std::size_t j = 0; j < rx; ++j) {
                const auto distance = static_cast<std::ptrdiff_t>(rx - j);
                const auto lo = static_cast<std::size_t>(gauss_border_idx(center - distance, W, border_x));
                const auto hi = static_cast<std::size_t>(gauss_border_idx(center + distance, W, border_x));
                sum += (row[lo * stride] + row[hi * stride]) * wx[j];
            }
        }
        return sum;
    };

#ifdef __wasm_simd128__
    const auto horizontal_pair = [&](const double* row, std::size_t x) {
        v128_t sum = wasm_f64x2_mul(wasm_v128_load(row + x),
                                   wasm_f64x2_splat(horizontal_center_weight));
        for (std::size_t j = 0; j < rx; ++j) {
            const std::size_t distance = rx - j;
            const v128_t pair = wasm_f64x2_add(wasm_v128_load(row + x - distance),
                                              wasm_v128_load(row + x + distance));
            sum = wasm_f64x2_add(sum, wasm_f64x2_mul(pair, wasm_f64x2_splat(wx[j])));
        }
        return sum;
    };
#endif

    run_rows([&](std::size_t begin, std::size_t end, auto...) {
        if (begin >= end) return;
        thread_local std::vector<double> row_buf;
        const bool needs_row = C == 3 || !wy.empty() || in_place;
        if (needs_row) row_buf.resize(row_elems);

        for (std::size_t y = begin; y < end; ++y) {
            const double* center = input + y * row_elems;
            double* out_row = dst + y * row_elems;
            if (C == 3) {
                double* p0 = row_buf.data();
                double* p1 = p0 + W;
                double* p2 = p1 + W;
                const bool interior = y >= ry && ry < H - y;
                std::size_t x = 0;
#ifdef __wasm_simd128__
                const v128_t center_weight = wasm_f64x2_splat(vertical_center_weight);
                for (; W - x >= 2; x += 2) {
                    const std::size_t i = 3 * x;
                    v128_t s0 = wasm_v128_load(center + i);
                    v128_t s1 = wasm_v128_load(center + i + 2);
                    v128_t s2 = wasm_v128_load(center + i + 4);
                    if (!wy.empty()) {
                        s0 = wasm_f64x2_mul(s0, center_weight);
                        s1 = wasm_f64x2_mul(s1, center_weight);
                        s2 = wasm_f64x2_mul(s2, center_weight);
                        for (std::size_t j = 0; j < ry; ++j) {
                            const auto rows = vertical_neighbors(y, interior, ry - j);
                            const double* lo = rows.first + i;
                            const double* hi = rows.second + i;
                            const v128_t weight = wasm_f64x2_splat(wy[j]);
                            const v128_t a0 = wasm_f64x2_add(wasm_v128_load(lo), wasm_v128_load(hi));
                            const v128_t a1 = wasm_f64x2_add(wasm_v128_load(lo + 2), wasm_v128_load(hi + 2));
                            const v128_t a2 = wasm_f64x2_add(wasm_v128_load(lo + 4), wasm_v128_load(hi + 4));
                            s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(a0, weight));
                            s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(a1, weight));
                            s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(a2, weight));
                        }
                    }
                    wasm_v128_store(p0 + x, wasm_i64x2_shuffle(s0, s1, 0, 3));
                    wasm_v128_store(p1 + x, wasm_i64x2_shuffle(s0, s2, 1, 2));
                    wasm_v128_store(p2 + x, wasm_i64x2_shuffle(s1, s2, 0, 3));
                }
#endif
                for (; x < W; ++x) {
                    const std::size_t i = 3 * x;
                    if (wy.empty()) {
                        p0[x] = center[i];
                        p1[x] = center[i + 1];
                        p2[x] = center[i + 2];
                    } else {
                        p0[x] = vertical_scalar(center, y, interior, i);
                        p1[x] = vertical_scalar(center, y, interior, i + 1);
                        p2[x] = vertical_scalar(center, y, interior, i + 2);
                    }
                }

                const auto store_scalar = [&](std::size_t pixel) {
                    out_row[3 * pixel] = horizontal_scalar(p0, 1, pixel);
                    out_row[3 * pixel + 1] = horizontal_scalar(p1, 1, pixel);
                    out_row[3 * pixel + 2] = horizontal_scalar(p2, 1, pixel);
                };

                x = 0;
                for (; x < inside_begin; ++x) store_scalar(x);
#ifdef __wasm_simd128__
                for (; x < inside_end && inside_end - x >= 2; x += 2) {
                    const v128_t r = horizontal_pair(p0, x);
                    const v128_t g = horizontal_pair(p1, x);
                    const v128_t b = horizontal_pair(p2, x);
                    double* out = out_row + 3 * x;
                    wasm_v128_store(out, wasm_i64x2_shuffle(r, g, 0, 2));
                    wasm_v128_store(out + 2, wasm_i64x2_shuffle(b, r, 0, 3));
                    wasm_v128_store(out + 4, wasm_i64x2_shuffle(g, b, 1, 3));
                }
#endif
                for (; x < W; ++x) store_scalar(x);
                continue;
            }

            const double* in_row = center;
            if (!wy.empty()) {
                vertical_row(y, row_buf.data());
                in_row = row_buf.data();
            } else if (in_place) {
                std::copy_n(center, row_elems, row_buf.data());
                in_row = row_buf.data();
            }

            if (C == 1) {
                std::size_t x = 0;
                for (; x < inside_begin; ++x) out_row[x] = horizontal_scalar(in_row, 1, x);
#ifdef __wasm_simd128__
                for (; x < inside_end && inside_end - x >= 2; x += 2) {
                    wasm_v128_store(out_row + x, horizontal_pair(in_row, x));
                }
#endif
                for (; x < W; ++x) out_row[x] = horizontal_scalar(in_row, 1, x);
            } else {
                for (std::size_t x = 0; x < W; ++x) {
                    for (std::size_t c = 0; c < C; ++c) {
                        out_row[x * C + c] = horizontal_scalar(in_row + c, C, x);
                    }
                }
            }
        }

        if (row_buf.capacity() > 262144) {
            std::vector<double>().swap(row_buf);
        }
    });
}

} // namespace

// ---------------------------------------------------------------------------
// Exposed result structs
// ---------------------------------------------------------------------------

struct ChanVeseResultBox {
    WasmArray segmentation;
    WasmArray level_set;
    std::vector<double> energies;
};

struct RelabelResultBox {
    WasmArray relabeled;
    WasmArray old_keys;
    WasmArray new_values;
};

struct RandomWalkerResultBox {
    WasmArray output;
    bool convergence_warning = false;
    bool probability_warning = false;
};

struct JoinDivmodResultBox {
    WasmArray quotient;
    WasmArray remainder;
};

// ---------------------------------------------------------------------------
// active_contour
// ---------------------------------------------------------------------------

WasmArray active_contour_wasm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    std::uintptr_t snk_ptr, int snk_dt, const std::vector<double>& snk_shape_js,
    double alpha, double beta, double w_line, double w_edge, double gamma,
    double max_px_move, int max_num_iter, double convergence,
    const std::string& boundary_condition) {
    auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    auto snk = WasmInputView::from_wasm_heap(snk_ptr, snk_dt, snk_shape_js);
    if ((img.shape.size() != 2 && (img.shape.size() != 3 || img.shape[2] != 3)) ||
        snk.shape.size() != 2 || snk.shape[1] != 2) {
        throw std::invalid_argument("active_contour expects 2D/RGB image and (N, 2) snake");
    }
    ActiveContourBoundary bc = ActiveContourBoundary::periodic;
    if (boundary_condition == "periodic") bc = ActiveContourBoundary::periodic;
    else if (boundary_condition == "fixed" || boundary_condition == "fixed-fixed") bc = ActiveContourBoundary::fixed;
    else if (boundary_condition == "free" || boundary_condition == "free-free") bc = ActiveContourBoundary::free;
    else if (boundary_condition == "fixed-free") bc = ActiveContourBoundary::fixed_free;
    else if (boundary_condition == "free-fixed") bc = ActiveContourBoundary::free_fixed;
    else throw std::invalid_argument("Unsupported boundary_condition: " + boundary_condition);

    const std::size_t rows = img.shape[0];
    const std::size_t cols = img.shape[1];
    const std::size_t channels = img.shape.size() == 3 ? 3 : 1;
    const std::size_t points = snk.shape[0];
    if (!slimcv::active_contour_shape_supported(rows, cols, channels, points)) {
        throw std::invalid_argument("active_contour shape is outside supported range");
    }

    const ActiveContourOptions opts{alpha, beta, w_line, w_edge, gamma, max_px_move, max_num_iter, convergence, bc};

    if (img.dtype == WasmDType::Float32) {
        auto snk_f32 = view_as_const<float>(snk);
        std::vector<float> fitted;
        if (!slimcv::active_contour(img.as_typed<float>(), rows, cols, channels,
                                       snk_f32.data(), points, opts, fitted)) {
            throw std::runtime_error("active_contour failed (singular system or unsupported values)");
        }
        return WasmArray::from_vector(fitted, {points, 2});
    }

    auto snk_f64 = view_as_const<double>(snk);
    std::vector<double> fitted;
    bool ok = false;
    if (img.dtype == WasmDType::UInt8) {
        ok = slimcv::active_contour(img.as_typed<std::uint8_t>(), rows, cols, channels,
                                       snk_f64.data(), points, opts, fitted);
    } else {
        auto img_f64 = view_as_const<double>(img);
        ok = slimcv::active_contour(img_f64.data(), rows, cols, channels,
                                       snk_f64.data(), points, opts, fitted);
    }
    if (!ok) {
        throw std::runtime_error("active_contour failed (singular system or unsupported values)");
    }
    return WasmArray::from_vector(fitted, {points, 2});
}

// ---------------------------------------------------------------------------
// level sets & chan_vese
// ---------------------------------------------------------------------------

WasmArray checkerboard_level_set_wasm(const std::vector<double>& shape_js, double square_size_d) {
    const auto shape = cast_shape(shape_js);
    const std::int64_t square_size = static_cast<std::int64_t>(square_size_d);
    if (square_size == 0) throw std::invalid_argument("square_size must be nonzero");
    WasmArray out(WasmDType::Int8, shape);
    const detail::LevelSetShape ls{shape.data(), shape.size(), out.numel()};
    detail::checkerboard_level_set_into(ls, square_size, out.mut_ptr<std::int8_t>(), slimcv::get_num_threads());
    return out;
}

WasmArray disk_level_set_wasm(const std::vector<double>& shape_js,
                              bool has_center, const std::vector<double>& center_js,
                              bool has_radius, double radius_in) {
    const auto shape = cast_shape(shape_js);
    const std::size_t ndim = shape.size();
    std::vector<double> center(ndim);
    if (has_center) {
        if (center_js.size() == 1 && ndim > 1) {
            std::fill(center.begin(), center.end(), center_js[0]);
        } else if (center_js.size() == ndim) {
            center = center_js;
        } else {
            throw std::invalid_argument("center length must match image_shape");
        }
    } else {
        for (std::size_t d = 0; d < ndim; ++d) center[d] = static_cast<double>(shape[d] / 2);
    }

    double radius = radius_in;
    if (!has_radius) {
        if (ndim == 0) {
            radius = 0.0;
        } else {
            std::size_t mn = shape[0];
            for (std::size_t d = 1; d < ndim; ++d) mn = std::min(mn, shape[d]);
            radius = static_cast<double>(mn) * 3.0 / 8.0;
        }
    }

    WasmArray out(WasmDType::Int8, shape);
    const std::size_t count = out.numel();
    bool int_center = true;
    std::vector<std::int64_t> icenter(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        const double rounded = std::trunc(center[d]);
        if (rounded != center[d] || !std::isfinite(center[d])) {
            int_center = false;
            break;
        }
        icenter[d] = static_cast<std::int64_t>(rounded);
    }

    if (int_center && ndim > 0) {
        const detail::LevelSetShape ls{shape.data(), ndim, count};
        if (detail::disk_level_set_geometry_admissible(ls, icenter.data(), radius) &&
            detail::disk_level_set_into(ls, icenter.data(), radius, out.mut_ptr<std::int8_t>(),
                                        slimcv::get_num_threads())) {
            return out;
        }
    }

    std::int8_t* dst = out.mut_ptr<std::int8_t>();
    std::vector<std::size_t> strides(ndim, 1);
    for (std::size_t d = ndim; d-- > 0;) {
        if (d + 1 < ndim) strides[d] = strides[d + 1] * shape[d + 1];
    }
    for (std::size_t idx = 0; idx < count; ++idx) {
        std::size_t rem = idx;
        double d2 = 0.0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / strides[d];
            rem %= strides[d];
            const double diff = static_cast<double>(coord) - center[d];
            d2 += diff * diff;
        }
        dst[idx] = (radius - std::sqrt(d2) > 0.0) ? 1 : 0;
    }
    return out;
}

ChanVeseResultBox chan_vese_wasm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_shape_js,
    double mu, double lambda1, double lambda2, double tol, std::size_t max_num_iter,
    double dt_step, const std::string& init_mode,
    std::uintptr_t phi_ptr, int phi_dt, const std::vector<double>& phi_shape_js,
    bool extended_output) {
    auto img = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (img.shape.size() != 2 || img.n == 0) {
        throw std::invalid_argument("chan_vese requires a non-empty 2D image");
    }
    const std::size_t h = img.shape[0], w = img.shape[1];
    const ChanVeseOptions opts{mu, lambda1, lambda2, tol, max_num_iter, dt_step, extended_output, 0};

    auto make_init = [&](auto tag) {
        using T = decltype(tag);
        std::vector<T> phi(img.n);
        if (phi_ptr != 0) {
            auto pview = WasmInputView::from_wasm_heap(phi_ptr, phi_dt, phi_shape_js);
            if (pview.shape != img.shape) {
                throw std::invalid_argument("init_level_set shape must match image shape");
            }
            auto pv = view_as_const<T>(pview);
            phi.assign(pv.begin(), pv.end());
            return phi;
        }
        if (init_mode == "checkerboard") {
            std::vector<T> sin_r(h), sin_c(w);
            for (std::size_t r = 0; r < h; ++r) sin_r[r] = std::sin(static_cast<T>(r) * static_cast<T>(kPi / 5.0));
            for (std::size_t c = 0; c < w; ++c) sin_c[c] = std::sin(static_cast<T>(c) * static_cast<T>(kPi / 5.0));
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) phi[r * w + c] = sin_r[r] * sin_c[c];
            }
        } else if (init_mode == "disk" || init_mode == "small disk") {
            const double cr = static_cast<double>((h - 1) / 2);
            const double cc = static_cast<double>((w - 1) / 2);
            double rad = std::min(cr, cc);
            const bool small = (init_mode == "small disk");
            if (small) rad *= 0.5;
            const double denom = small ? (rad * 3.0) : rad;
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const double dist = std::hypot(static_cast<double>(r) - cr, static_cast<double>(c) - cc);
                    phi[r * w + c] = static_cast<T>((rad - dist) / denom);
                }
            }
        } else {
            throw std::invalid_argument("Unsupported init_level_set: " + init_mode);
        }
        return phi;
    };

    if (img.dtype == WasmDType::Float32) {
        const auto phi = make_init(float{});
        const auto res = slimcv::chan_vese<float>(img.as_typed<float>(), phi.data(), img.n, h, w, opts);
        WasmArray seg(WasmDType::Bool, {h, w});
        std::memcpy(seg.bytes.data(), res.segmentation.data(), res.segmentation.size());
        WasmArray ls = extended_output
            ? WasmArray::from_vector(res.energies.empty() ? phi : res.level_set, {h, w})
            : WasmArray::create<float>({0});
        std::vector<double> energies(res.energies.begin(), res.energies.end());
        return {std::move(seg), std::move(ls), std::move(energies)};
    }

    const auto f64 = view_as_const<double>(img);
    const auto phi = make_init(double{});
    const auto res = slimcv::chan_vese<double>(f64.data(), phi.data(), img.n, h, w, opts);
    WasmArray seg(WasmDType::Bool, {h, w});
    std::memcpy(seg.bytes.data(), res.segmentation.data(), res.segmentation.size());
    WasmArray ls = extended_output
        ? WasmArray::from_vector(res.energies.empty() ? phi : res.level_set, {h, w})
        : WasmArray::create<double>({0});
    return {std::move(seg), std::move(ls), res.energies};
}

// ---------------------------------------------------------------------------
// clear_border
// ---------------------------------------------------------------------------

WasmArray clear_border_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    int buffer_size, double bgval,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t ndim = view.shape.size();
    if (mptr == 0) {
        for (std::size_t d = 0; d < ndim; ++d) {
            if (buffer_size < 0 || static_cast<std::size_t>(buffer_size) >= view.shape[d]) {
                throw std::invalid_argument("buffer size may not be greater than labels size");
            }
        }
    }

    if (mptr == 0 && ndim == 2 && bgval == 0.0 &&
        (view.dtype != WasmDType::Int64 && view.dtype != WasmDType::UInt64)) {
        const auto cv = make_components_view(view);
        WasmArray out(view.dtype, view.shape);
        if (slimcv::components_clear_border_fast(cv, out.bytes.data(), dtype_size(view.dtype),
                                                    static_cast<std::size_t>(buffer_size) + 1)) {
            return out;
        }
    }

    std::vector<std::uint8_t> borders(view.n, 0);
    if (mptr != 0) {
        auto mview = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mview.shape != view.shape) throw std::invalid_argument("mask shape must match labels shape");
        const auto mb = view_as_const<std::uint8_t>(mview);
        for (std::size_t i = 0; i < view.n; ++i) borders[i] = mb[i] ? 0 : 1;
    } else {
        const std::size_t ext = static_cast<std::size_t>(buffer_size) + 1;
        std::vector<std::size_t> stops(ndim), starts(ndim);
        for (std::size_t d = 0; d < ndim; ++d) {
            stops[d] = std::min(ext, view.shape[d]);
            starts[d] = view.shape[d] > ext ? view.shape[d] - ext : 0;
        }
        slimcv::consumer_border_into(borders.data(), view.shape, stops, starts);
    }

    std::vector<std::intptr_t> comp_in(view.n), comp_out(view.n);
    if (view.dtype == WasmDType::Bool) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) comp_in[i] = p[i] ? 1 : 0;
    } else {
        const auto cv = make_components_view(view);
        slimcv::components_prepare_index_into(cv, comp_in.data());
    }
    const std::size_t num = slimcv::components_label_index_into(
        comp_in.data(), comp_out.data(), view.shape, 0, static_cast<int>(ndim));
    const auto remove = slimcv::consumer_border_ids(comp_out.data(), borders.data(), view.n, num);

    WasmArray out = view.to_owned();
    ConsumerRaster target;
    target.data = out.bytes.data();
    target.shape = view.shape;
    target.itemsize = dtype_size(view.dtype);
    target.strides = slimcv::wasm::c_ptrdiff_byte_strides(view.shape, target.itemsize);

    std::array<std::uint8_t, 16> fill_bytes{};
    switch (view.dtype) {
        case WasmDType::Bool: { const std::uint8_t v = bgval != 0.0 ? 1 : 0; std::memcpy(fill_bytes.data(), &v, 1); break; }
        case WasmDType::UInt8: { const auto v = static_cast<std::uint8_t>(bgval); std::memcpy(fill_bytes.data(), &v, 1); break; }
        case WasmDType::Int8: { const auto v = static_cast<std::int8_t>(bgval); std::memcpy(fill_bytes.data(), &v, 1); break; }
        case WasmDType::UInt16: { const auto v = static_cast<std::uint16_t>(bgval); std::memcpy(fill_bytes.data(), &v, 2); break; }
        case WasmDType::Int16: { const auto v = static_cast<std::int16_t>(bgval); std::memcpy(fill_bytes.data(), &v, 2); break; }
        case WasmDType::UInt32: { const auto v = static_cast<std::uint32_t>(bgval); std::memcpy(fill_bytes.data(), &v, 4); break; }
        case WasmDType::Int32: { const auto v = static_cast<std::int32_t>(bgval); std::memcpy(fill_bytes.data(), &v, 4); break; }
        case WasmDType::UInt64: { const auto v = static_cast<std::uint64_t>(bgval); std::memcpy(fill_bytes.data(), &v, 8); break; }
        case WasmDType::Int64: { const auto v = static_cast<std::int64_t>(bgval); std::memcpy(fill_bytes.data(), &v, 8); break; }
        case WasmDType::Float32: { const auto v = static_cast<float>(bgval); std::memcpy(fill_bytes.data(), &v, 4); break; }
        case WasmDType::Float64: { std::memcpy(fill_bytes.data(), &bgval, 8); break; }
        default: throw std::invalid_argument("Unsupported dtype for clear_border");
    }
    slimcv::consumer_clear_into(comp_out.data(), remove.data(), num, fill_bytes.data(), target);
    return out;
}

// ---------------------------------------------------------------------------
// expand_labels
// ---------------------------------------------------------------------------

WasmArray expand_labels_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    double distance, const std::vector<double>& spacing_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t rank = view.shape.size();
    if (rank < 1 || rank > 4) throw std::invalid_argument("expand_labels supports 1D to 4D arrays");
    if (spacing_js.size() != rank) throw std::invalid_argument("spacing length must match label_image ndim");

    WasmArray out(view.dtype, view.shape);
    switch (view.dtype) {
        case WasmDType::Int8:
            slimcv::expand_labels_into(view.as_typed<std::int8_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::int8_t>(), view.n);
            break;
        case WasmDType::UInt8:
            slimcv::expand_labels_into(view.as_typed<std::uint8_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::uint8_t>(), view.n);
            break;
        case WasmDType::Int16:
            slimcv::expand_labels_into(view.as_typed<std::int16_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::int16_t>(), view.n);
            break;
        case WasmDType::UInt16:
            slimcv::expand_labels_into(view.as_typed<std::uint16_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::uint16_t>(), view.n);
            break;
        case WasmDType::Int32:
            slimcv::expand_labels_into(view.as_typed<std::int32_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::int32_t>(), view.n);
            break;
        case WasmDType::UInt32:
            slimcv::expand_labels_into(view.as_typed<std::uint32_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::uint32_t>(), view.n);
            break;
        case WasmDType::Int64:
            slimcv::expand_labels_into(view.as_typed<std::int64_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::int64_t>(), view.n);
            break;
        case WasmDType::UInt64:
            slimcv::expand_labels_into(view.as_typed<std::uint64_t>(), view.n, rank, view.shape.data(),
                                          spacing_js.data(), distance, out.mut_ptr<std::uint64_t>(), view.n);
            break;
        default:
            throw std::invalid_argument("expand_labels requires integer label_image");
    }
    return out;
}

// ---------------------------------------------------------------------------
// felzenszwalb
// ---------------------------------------------------------------------------

inline void felzenszwalb_costs_simd128(
    const double* image, double* out, std::ptrdiff_t height, std::ptrdiff_t width, std::ptrdiff_t ch
) {
    if (height <= 0 || width <= 0) return;
    if (ch != 1 && ch != 3) {
        slimcv::felzenszwalb_costs_into(image, out, height, width, ch);
        return;
    }

    const auto h = static_cast<std::size_t>(height);
    const auto w = static_cast<std::size_t>(width);
    const auto channels = static_cast<std::size_t>(ch);
    const auto threads = slimcv::get_num_threads();
    const bool parallel = threads > 1 && h * w >= 16384;

    const auto fill_span = [&](const double* a, const double* b, double* dst, std::size_t count) {
        std::size_t col = 0;
#ifdef __wasm_simd128__
        if (channels == 1) {
            for (; count - col >= 2; col += 2, a += 2, b += 2) {
                const v128_t d = wasm_f64x2_sub(wasm_v128_load(a), wasm_v128_load(b));
                wasm_v128_store(dst + col, wasm_f64x2_sqrt(wasm_f64x2_mul(d, d)));
            }
        } else {
            for (; count - col >= 2; col += 2, a += 6, b += 6) {
                const v128_t d0 = wasm_f64x2_sub(wasm_v128_load(a), wasm_v128_load(b));
                const v128_t d1 = wasm_f64x2_sub(wasm_v128_load(a + 2), wasm_v128_load(b + 2));
                const v128_t d2 = wasm_f64x2_sub(wasm_v128_load(a + 4), wasm_v128_load(b + 4));
                const v128_t sq0 = wasm_f64x2_mul(d0, d0);
                const v128_t sq1 = wasm_f64x2_mul(d1, d1);
                const v128_t sq2 = wasm_f64x2_mul(d2, d2);
                const v128_t s0 = wasm_i64x2_shuffle(sq0, sq1, 0, 3);
                const v128_t s1 = wasm_i64x2_shuffle(sq0, sq2, 1, 2);
                const v128_t s2 = wasm_i64x2_shuffle(sq1, sq2, 0, 3);
                const v128_t sum = wasm_f64x2_add(wasm_f64x2_add(s0, s1), s2);
                wasm_v128_store(dst + col, wasm_f64x2_sqrt(sum));
            }
        }
#endif
        for (; col < count; ++col, a += channels, b += channels) {
            double sq = 0.0;
            for (std::size_t k = 0; k < channels; ++k) {
                const double diff = a[k] - b[k];
                sq += diff * diff;
            }
            dst[col] = std::sqrt(sq);
        }
    };

    const auto run_rows = [&](std::size_t rows, const auto& run) {
        if (parallel && rows > 1) {
            slimcv::detail::partition(rows, threads, run);
        } else {
            run(0, rows);
        }
    };

    std::size_t offset = 0;
    const auto fill_rows = [&](std::size_t rows, std::size_t cols,
                               std::size_t first, std::size_t delta) {
        if (rows == 0 || cols == 0) return;
        double* block = out + offset;
        run_rows(rows, [&](std::size_t begin, std::size_t end, auto...) {
            for (std::size_t row = begin; row < end; ++row) {
                const double* a = image + (row * w + first) * channels;
                fill_span(a, a + delta * channels, block + row * cols, cols);
            }
        });
        offset += rows * cols;
    };

    fill_rows(h, w - 1, 0, 1);

    if (h > 1) {
        double* block = out + offset;
        // Keep partition starts on the original flattened SIMD pair boundaries.
        const std::size_t rows_per_unit = 1 + (w & 1);
        const std::size_t down_rows = h - 1;
        const std::size_t units = (down_rows + rows_per_unit - 1) / rows_per_unit;
        run_rows(units, [&](std::size_t begin, std::size_t end, auto...) {
            if (begin >= end) return;
            const std::size_t first = begin * rows_per_unit * w;
            const std::size_t last = std::min(end * rows_per_unit, down_rows) * w;
            const double* a = image + first * channels;
            fill_span(a, a + w * channels, block + first, last - first);
        });
        offset += down_rows * w;
    }

    fill_rows(h - 1, w - 1, 0, w + 1);
    fill_rows(h - 1, w - 1, 1, w - 1);
}

template<class Index>
inline void felzenszwalb_stable_sort_edges(
    const double* costs, std::size_t edge_count, std::vector<Index>& order
) {
    order.resize(edge_count);
    std::iota(order.begin(), order.end(), Index{0});
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
        return costs[static_cast<std::size_t>(a)] < costs[static_cast<std::size_t>(b)];
    });
}

inline void felzenszwalb_sort_edges(
    const double* costs, std::size_t edge_count, std::vector<std::uint32_t>& order
) {
    if (edge_count < 1024) {
        felzenszwalb_stable_sort_edges(costs, edge_count, order);
        return;
    }

    constexpr unsigned radix_bits = 11;
    constexpr std::size_t radix = 1u << radix_bits;
    constexpr std::uint64_t mask = radix - 1;
    constexpr unsigned passes = 6;

    std::vector<std::uint64_t> keys0(edge_count);
    std::uint64_t first_bits = 0;
    std::uint64_t diff_mask = 0;
    for (std::size_t i = 0; i < edge_count; ++i) {
        const double cost = costs[i];
        if (!(cost >= 0.0) || !std::isfinite(cost)) {
            felzenszwalb_stable_sort_edges(costs, edge_count, order);
            return;
        }
        std::uint64_t bits = 0;
        if (cost != 0.0) std::memcpy(&bits, &cost, sizeof(bits));
        if (i == 0) first_bits = bits;
        diff_mask |= bits ^ first_bits;
        keys0[i] = bits;
    }

    std::vector<std::uint32_t> idx0(edge_count);
    std::iota(idx0.begin(), idx0.end(), std::uint32_t{0});
    if (diff_mask == 0) {
        order = std::move(idx0);
        return;
    }

    std::vector<std::uint64_t> keys1(edge_count);
    std::vector<std::uint32_t> idx1(edge_count);
    std::array<std::uint32_t, radix> histogram;
    for (unsigned pass = 0; pass < passes; ++pass) {
        const unsigned shift = pass * radix_bits;
        if (((diff_mask >> shift) & mask) == 0) continue;

        histogram.fill(0);
        for (const std::uint64_t key : keys0) {
            ++histogram[(key >> shift) & mask];
        }

        std::uint32_t offset = 0;
        for (std::uint32_t& count : histogram) {
            const std::uint32_t size = count;
            count = offset;
            offset += size;
        }

        for (std::size_t i = 0; i < edge_count; ++i) {
            const std::uint64_t key = keys0[i];
            const std::uint32_t pos = histogram[(key >> shift) & mask]++;
            keys1[pos] = key;
            idx1[pos] = idx0[i];
        }
        keys0.swap(keys1);
        idx0.swap(idx1);
    }

    order = std::move(idx0);
}

namespace {

void felzenszwalb_labels_i32_into(
    const double* costs, const std::uint32_t* order, std::int32_t* out_labels,
    std::ptrdiff_t height, std::ptrdiff_t width, double scale, std::ptrdiff_t min_size
) {
    const auto h = static_cast<std::size_t>(height);
    const auto w = static_cast<std::size_t>(width);
    const std::size_t pixels = h * w;
    const std::size_t right_cols = w - 1;
    const std::size_t right = h * right_cols;
    const std::size_t down = (h - 1) * w;
    const std::size_t diagonal = (h - 1) * right_cols;
    const std::size_t diagonal_begin = right + down;
    const std::size_t second_diagonal_begin = diagonal_begin + diagonal;
    const std::size_t count = second_diagonal_begin + diagonal;

    std::vector<std::uint32_t> origins(right);
    if (right_cols != 0) {
        for (std::size_t row = 0; row < h; ++row) {
            const std::size_t first = row * right_cols;
            for (std::size_t col = 0; col < right_cols; ++col) {
                origins[first + col] = static_cast<std::uint32_t>(row * w + col);
            }
        }
    }

    const auto endpoints = [&](std::size_t edge) -> std::pair<std::int32_t, std::int32_t> {
        std::size_t first;
        std::size_t step;
        if (edge < right) {
            first = origins[edge];
            step = 1;
        } else if (edge < diagonal_begin) {
            first = edge - right;
            step = w;
        } else if (edge < second_diagonal_begin) {
            first = origins[edge - diagonal_begin];
            step = w + 1;
        } else {
            first = static_cast<std::size_t>(origins[edge - second_diagonal_begin]) + 1;
            step = w - 1;
        }
        return {static_cast<std::int32_t>(first), static_cast<std::int32_t>(first + step)};
    };

    const double scaled_scale = scale / 255.0;
    std::vector<std::int32_t> parent(pixels, -1);
    std::vector<float> thresholds(pixels, static_cast<float>(scaled_scale));
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pending;

    const auto find_root = [&](std::int32_t node) {
        while (parent[node] >= 0) {
            const std::int32_t next = parent[node];
            if (parent[next] >= 0) parent[node] = parent[next];
            node = parent[node];
        }
        return node;
    };

    const auto unite = [&](std::int32_t a, std::int32_t b) {
        if (parent[a] > parent[b]) std::swap(a, b);
        parent[a] += parent[b];
        parent[b] = a;
        return a;
    };

    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t edge = order[i];
        const auto [first, second] = endpoints(edge);
        const std::int32_t a = find_root(first);
        const std::int32_t b = find_root(second);
        if (a == b) continue;
        const double cost = costs[edge];
        if (cost < std::min(thresholds[a], thresholds[b])) {
            const std::int32_t root = unite(a, b);
            const double size = static_cast<double>(-parent[root]);
            thresholds[root] = static_cast<float>(cost + scaled_scale / size);
        } else if (min_size > 1) {
            pending.emplace_back(static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(b));
        }
    }

    if (min_size > 1) {
        // Edges already connected in the first pass stay connected.
        for (const auto& [first, second] : pending) {
            const std::int32_t a = find_root(static_cast<std::int32_t>(first));
            const std::int32_t b = find_root(static_cast<std::int32_t>(second));
            if (a != b && (-parent[a] < min_size || -parent[b] < min_size)) {
                unite(a, b);
            }
        }
    }

    std::int32_t next_label = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        const auto pixel = static_cast<std::int32_t>(i);
        if (parent[pixel] == pixel) continue;
        if (parent[pixel] < 0) {
            parent[pixel] = pixel;
            out_labels[pixel] = next_label++;
            continue;
        }

        std::int32_t root = parent[pixel];
        while (parent[root] >= 0 && parent[root] != root) {
            root = parent[root];
        }
        for (std::int32_t node = pixel; node != root;) {
            const std::int32_t next = parent[node];
            parent[node] = root;
            node = next;
        }
        if (parent[root] < 0) {
            parent[root] = root;
            out_labels[root] = next_label++;
        }
        out_labels[pixel] = out_labels[root];
    }
}

} // namespace

WasmArray felzenszwalb_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    double scale, double sigma, std::ptrdiff_t min_size
) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 3 || view.n == 0 || view.shape[2] > 3) {
        throw std::invalid_argument("felzenszwalb prepared expects non-empty (H, W, C<=3) array");
    }
    if (sigma < 0.0 || !std::isfinite(scale) || !std::isfinite(sigma)) {
        throw std::invalid_argument("Invalid felzenszwalb scale or sigma");
    }

    const std::ptrdiff_t h = static_cast<std::ptrdiff_t>(view.shape[0]);
    const std::ptrdiff_t w = static_cast<std::ptrdiff_t>(view.shape[1]);
    const std::ptrdiff_t ch = static_cast<std::ptrdiff_t>(view.shape[2]);

    ConstTypedView<double> f64_view;
    std::vector<double> work;
    const double* val_ptr = nullptr;

    if (sigma > 1e-15) {
        const auto w1d = gaussian_weights_1d(sigma);
        if (view.dtype == WasmDType::Float64 && (ch == 1 || ch == 3)) {
            work.resize(view.n);
            gaussian_2d_double_simd128(
                view.as_typed<double>(), work.data(), view.shape[0], view.shape[1], view.shape[2],
                w1d, GaussianBorder::nearest, w1d, GaussianBorder::nearest);
        } else if ((ch == 1 || ch == 3) && view.dtype == WasmDType::UInt8) {
            std::vector<double> norm(view.n);
            const auto* src_u8 = view.as_typed<std::uint8_t>();
            constexpr double inv255 = 1.0 / 255.0;
            for (std::size_t i = 0; i < view.n; ++i) norm[i] = static_cast<double>(src_u8[i]) * inv255;
            work.resize(view.n);
            gaussian_2d_double_simd128(
                norm.data(), work.data(), view.shape[0], view.shape[1], view.shape[2],
                w1d, GaussianBorder::nearest, w1d, GaussianBorder::nearest);
        } else {
            work.resize(view.n);
            std::vector<GaussianPass> passes{
                GaussianPass{0, w1d, GaussianBorder::nearest, 0.0},
                GaussianPass{1, w1d, GaussianBorder::nearest, 0.0}
            };
            slimcv::gaussian_nd_into(view.ptr, work.data(), to_pixel_type(view.dtype),
                                        PixelType::float64, view.shape, passes, view.dtype != WasmDType::UInt8);
        }
        val_ptr = work.data();
    } else if (view.dtype == WasmDType::UInt8) {
        work.resize(view.n);
        const auto* src_u8 = view.as_typed<std::uint8_t>();
        constexpr double inv255 = 1.0 / 255.0;
        for (std::size_t i = 0; i < view.n; ++i) work[i] = static_cast<double>(src_u8[i]) * inv255;
        val_ptr = work.data();
    } else {
        f64_view = view_as_const<double>(view);
        val_ptr = f64_view.data();
    }

    const auto rows = static_cast<std::uint64_t>(view.shape[0]);
    const auto cols = static_cast<std::uint64_t>(view.shape[1]);
    const std::uint64_t pixels = rows * cols;
    const std::uint64_t edge_count_wide =
        rows * (cols - 1) + (rows - 1) * cols + 2 * (rows - 1) * (cols - 1);

    std::vector<double> costs;
    if (edge_count_wide > costs.max_size()) {
        throw std::length_error("Too many felzenszwalb edges");
    }
    const auto edge_count = static_cast<std::size_t>(edge_count_wide);
    costs.resize(edge_count);
    felzenszwalb_costs_simd128(val_ptr, costs.data(), h, w, ch);

    WasmArray out = WasmArray::create<std::int32_t>({view.shape[0], view.shape[1]});
    auto* dst = out.mut_ptr<std::int32_t>();
    if (pixels > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        edge_count_wide > std::numeric_limits<std::uint32_t>::max()) {
        std::vector<std::ptrdiff_t> order;
        felzenszwalb_stable_sort_edges(costs.data(), edge_count, order);
        std::vector<std::ptrdiff_t> labels(static_cast<std::size_t>(pixels));
        slimcv::felzenszwalb_labels_into(costs.data(), order.data(), labels.data(), h, w, scale, min_size);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(labels[i]);
        }
    } else {
        std::vector<std::uint32_t> order;
        felzenszwalb_sort_edges(costs.data(), edge_count, order);
        felzenszwalb_labels_i32_into(costs.data(), order.data(), dst, h, w, scale, min_size);
    }
    return out;
}

// ---------------------------------------------------------------------------
// find_boundaries
// ---------------------------------------------------------------------------

WasmArray find_boundaries_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    int connectivity, const std::string& mode, double background) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.empty() || view.shape.size() > 8) {
        throw std::invalid_argument("find_boundaries requires rank 1..8");
    }
    if (view.dtype != WasmDType::Bool && !is_integer_dtype(view.dtype)) {
        throw std::invalid_argument("find_boundaries requires bool or integer label_img");
    }

    detail::FindBoundaryMode bmode = detail::FindBoundaryMode::thick;
    if (mode == "thick") bmode = detail::FindBoundaryMode::thick;
    else if (mode == "inner") bmode = detail::FindBoundaryMode::inner;
    else if (mode == "outer") bmode = detail::FindBoundaryMode::outer;
    else if (mode == "subpixel") bmode = detail::FindBoundaryMode::subpixel;
    else throw std::invalid_argument("Invalid find_boundaries mode: " + mode);

    const std::size_t rank = view.shape.size();
    const unsigned conn = static_cast<unsigned>(std::max(1, std::min(static_cast<int>(rank), connectivity)));

    const auto cv = make_components_view(view);
    std::vector<std::size_t> out_shape;
    if (!detail::find_boundaries_shape(cv, bmode, out_shape)) {
        throw std::invalid_argument("Unsupported shape for find_boundaries");
    }

    const bool is_bool = (view.dtype == WasmDType::Bool);
    const std::size_t bits = dtype_size(view.dtype) * 8;
    const bool is_signed = is_signed_dtype(view.dtype);
    bool representable = false;
    std::uint64_t bg_bits = 0;
    if (std::isfinite(background) && std::trunc(background) == background) {
        if (is_bool) {
            representable = (background == 0.0 || background == 1.0);
            bg_bits = static_cast<std::uint64_t>(background != 0.0);
        } else if (is_signed) {
            const std::int64_t min_v = (bits == 64) ? std::numeric_limits<std::int64_t>::min()
                                                    : -(std::int64_t{1} << (bits - 1));
            const std::int64_t max_v = (bits == 64) ? std::numeric_limits<std::int64_t>::max()
                                                    : ((std::int64_t{1} << (bits - 1)) - 1);
            if (background >= static_cast<double>(min_v) && background <= static_cast<double>(max_v)) {
                representable = true;
                bg_bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(background));
            }
        } else {
            const std::uint64_t max_v = (bits == 64) ? std::numeric_limits<std::uint64_t>::max()
                                                     : ((std::uint64_t{1} << bits) - 1);
            if (background >= 0.0 && background <= static_cast<double>(max_v)) {
                representable = true;
                bg_bits = static_cast<std::uint64_t>(background);
            }
        }
    }

    detail::FindBoundaryParameters params;
    params.mode = bmode;
    params.connectivity = conn;
    params.background_bits = bg_bits;
    params.background_representable = representable;

    WasmArray out(WasmDType::Bool, out_shape);
    const auto out_strides = slimcv::wasm::c_ptrdiff_byte_strides(out_shape, 1);
    if (detail::find_boundaries_into(cv, params, out.mut_ptr<std::uint8_t>(), out_strides, 0)) {
        return out;
    }

    // Fallback via int32 if 64-bit outer is declined on wasm32
    const auto i64 = view_as_const<std::int64_t>(view);
    std::vector<std::int32_t> i32(view.n);
    for (std::size_t i = 0; i < view.n; ++i) i32[i] = static_cast<std::int32_t>(i64[i]);
    ComponentsView cv32;
    cv32.data = i32.data();
    cv32.type = PixelType::int32;
    cv32.shape = view.shape;
    cv32.strides = slimcv::wasm::c_ptrdiff_byte_strides(view.shape, sizeof(std::int32_t));
    params.background_bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(background)));
    params.background_representable = true;
    if (!detail::find_boundaries_into(cv32, params, out.mut_ptr<std::uint8_t>(), out_strides, 0)) {
        throw std::runtime_error("find_boundaries failed");
    }
    return out;
}

// ---------------------------------------------------------------------------
// flood & flood_fill
// ---------------------------------------------------------------------------

WasmArray flood_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    const std::vector<double>& seed_js,
    std::uintptr_t fptr, int fdt, const std::vector<double>& fshape_js,
    int connectivity, bool has_tolerance, double tolerance) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t ndim = view.shape.size();
    if (view.n == 0) {
        return WasmArray(WasmDType::Bool, view.shape);
    }
    if (seed_js.size() != ndim) {
        throw std::invalid_argument("seed_point length must match image ndim");
    }

    FloodGeometry g;
    g.shape.assign(view.shape.begin(), view.shape.end());
    g.strides = slimcv::wasm::c_ptrdiff_byte_strides(view.shape, dtype_size(view.dtype));
    g.seed.resize(ndim);
    std::vector<std::ptrdiff_t> raw_seed(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        const std::ptrdiff_t dim = g.shape[d];
        std::ptrdiff_t s = static_cast<std::ptrdiff_t>(seed_js[d]) % dim;
        if (s < 0) s += dim;
        g.seed[d] = s;
        raw_seed[d] = s;
    }

    if (fptr != 0) {
        auto fview = WasmInputView::from_wasm_heap(fptr, fdt, fshape_js);
        if (fview.shape.size() != ndim) throw std::invalid_argument("footprint ndim must match image ndim");
        for (std::size_t s : fview.shape) {
            if (s % 2 != 1) throw std::invalid_argument("footprint size must be odd along all dimensions");
        }
        g.footprint_shape.assign(fview.shape.begin(), fview.shape.end());
        auto fp_v = view_as_const<std::uint8_t>(fview);
        g.footprint.resize(fview.n);
        for (std::size_t i = 0; i < fview.n; ++i) g.footprint[i] = fp_v[i] ? 1 : 0;
    } else {
        const int conn = std::max(1, connectivity <= 0 ? static_cast<int>(ndim) : connectivity);
        g.footprint_shape.assign(ndim, 3);
        std::size_t fn = 1;
        for (std::size_t d = 0; d < ndim; ++d) fn *= 3;
        g.footprint.resize(fn);
        for (std::size_t idx = 0; idx < fn; ++idx) {
            std::size_t rem = idx;
            int dist = 0;
            for (std::size_t d = 0; d < ndim; ++d) {
                const int c = static_cast<int>(rem % 3) - 1;
                rem /= 3;
                dist += std::abs(c);
            }
            g.footprint[idx] = (dist <= conn) ? 1 : 0;
        }
    }

    std::size_t seed_linear = 0;
    for (std::size_t d = 0; d < ndim; ++d) {
        seed_linear = seed_linear * view.shape[d] + static_cast<std::size_t>(raw_seed[d]);
    }
    const double tol_abs = std::abs(tolerance);

    auto run_flood = [&](auto tag) -> FloodMask {
        using T = decltype(tag);
        const T* data = view.as_typed<T>();
        if (!has_tolerance) {
            return slimcv::flood(data, g, false, T{}, T{});
        }
        const double sv = static_cast<double>(data[seed_linear]);
        double low_d = sv - tol_abs;
        double high_d = sv + tol_abs;
        if constexpr (std::is_integral_v<T>) {
            low_d = std::max(static_cast<double>(std::numeric_limits<T>::min()), low_d);
            high_d = std::min(static_cast<double>(std::numeric_limits<T>::max()), high_d);
        }
        return slimcv::flood(data, g, true, static_cast<T>(low_d), static_cast<T>(high_d));
    };

    FloodMask fm;
    switch (view.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: fm = run_flood(std::uint8_t{}); break;
        case WasmDType::Int8: fm = run_flood(std::int8_t{}); break;
        case WasmDType::UInt16: fm = run_flood(std::uint16_t{}); break;
        case WasmDType::Int16: fm = run_flood(std::int16_t{}); break;
        case WasmDType::UInt32: fm = run_flood(std::uint32_t{}); break;
        case WasmDType::Int32: fm = run_flood(std::int32_t{}); break;
        case WasmDType::UInt64: fm = run_flood(std::uint64_t{}); break;
        case WasmDType::Int64: fm = run_flood(std::int64_t{}); break;
        case WasmDType::Float32: fm = run_flood(float{}); break;
        case WasmDType::Float64: fm = run_flood(double{}); break;
        default: throw std::invalid_argument("Unsupported dtype for flood");
    }

    // Slice out padding from fm.storage into contiguous Bool WasmArray
    WasmArray out(WasmDType::Bool, view.shape);
    std::uint8_t* dst = out.mut_ptr<std::uint8_t>();
    std::vector<std::ptrdiff_t> pad_strides(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        pad_strides[d] = fm.strides[d];
    }
    const auto c_strides = slimcv::wasm::c_element_strides(view.shape);
    for (std::size_t idx = 0; idx < view.n; ++idx) {
        std::size_t rem = idx;
        std::ptrdiff_t src_off = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / c_strides[d];
            rem %= c_strides[d];
            src_off += (static_cast<std::ptrdiff_t>(coord) + fm.padding[d]) * pad_strides[d];
        }
        dst[idx] = fm.storage[static_cast<std::size_t>(src_off)] != 0 ? 1 : 0;
    }
    return out;
}

// ---------------------------------------------------------------------------
// morphological_snakes
// ---------------------------------------------------------------------------

WasmArray inverse_gaussian_gradient_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, double alpha, double sigma) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("inverse_gaussian_gradient expects 2D or 3D image");
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(view.shape);
        slimcv::inverse_gaussian_gradient_into(view.as_typed<float>(), out.mut_ptr<float>(),
                                                  view.shape, alpha, sigma);
        return out;
    }
    const auto f64 = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    slimcv::inverse_gaussian_gradient_into(f64.data(), out.mut_ptr<double>(),
                                              view.shape, alpha, sigma);
    return out;
}

WasmArray morphological_chan_vese_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    std::uintptr_t iptr, int idt, const std::vector<double>& ishape_js,
    std::size_t num_iter, std::size_t smoothing, double lambda1, double lambda2, bool reverse_curvature) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    auto iview = WasmInputView::from_wasm_heap(iptr, idt, ishape_js);
    if (view.shape != iview.shape) throw std::invalid_argument("init_level_set shape must match image shape");
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("morphological_chan_vese expects 2D or 3D image");
    }
    const auto init_i8 = view_as_const<std::int8_t>(iview);
    WasmArray out = WasmArray::create<std::int8_t>(view.shape);
    if (view.dtype == WasmDType::Float32) {
        slimcv::morphological_chan_vese_into(view.as_typed<float>(), init_i8.data(),
                                                out.mut_ptr<std::int8_t>(), view.shape,
                                                num_iter, smoothing, lambda1, lambda2, reverse_curvature);
        return out;
    }
    const auto f64 = view_as_const<double>(view);
    slimcv::morphological_chan_vese_into(f64.data(), init_i8.data(),
                                            out.mut_ptr<std::int8_t>(), view.shape,
                                            num_iter, smoothing, lambda1, lambda2, reverse_curvature);
    return out;
}

WasmArray morphological_geodesic_active_contour_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    std::uintptr_t iptr, int idt, const std::vector<double>& ishape_js,
    std::size_t num_iter, std::size_t smoothing,
    bool auto_threshold, double threshold, double balloon, bool reverse_curvature) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    auto iview = WasmInputView::from_wasm_heap(iptr, idt, ishape_js);
    if (view.shape != iview.shape) throw std::invalid_argument("init_level_set shape must match image shape");
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("morphological_geodesic_active_contour expects 2D or 3D image");
    }
    const auto init_i8 = view_as_const<std::int8_t>(iview);
    const int balloon_dir = (balloon > 0.0) - (balloon < 0.0);

    auto compute_percentile_40 = [](const auto* data, std::size_t n) {
        std::vector<double> sorted(n);
        for (std::size_t i = 0; i < n; ++i) sorted[i] = static_cast<double>(data[i]);
        std::sort(sorted.begin(), sorted.end());
        const double pos = 0.4 * static_cast<double>(n - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
        const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
        return sorted[lo] + (pos - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
    };

    WasmArray out = WasmArray::create<std::int8_t>(view.shape);
    if (view.dtype == WasmDType::Float32) {
        const float* g = view.as_typed<float>();
        double cutoff = auto_threshold ? compute_percentile_40(g, view.n) : threshold;
        if (balloon_dir != 0) cutoff = static_cast<double>(static_cast<float>(cutoff / std::abs(balloon)));
        slimcv::morphological_geodesic_active_contour_into(
            g, init_i8.data(), out.mut_ptr<std::int8_t>(), view.shape,
            num_iter, smoothing, cutoff, balloon_dir, reverse_curvature);
        return out;
    }

    const auto f64 = view_as_const<double>(view);
    double cutoff = auto_threshold ? compute_percentile_40(f64.data(), view.n) : threshold;
    if (balloon_dir != 0) cutoff = cutoff / std::abs(balloon);
    slimcv::morphological_geodesic_active_contour_into(
        f64.data(), init_i8.data(), out.mut_ptr<std::int8_t>(), view.shape,
        num_iter, smoothing, cutoff, balloon_dir, reverse_curvature);
    return out;
}

// ---------------------------------------------------------------------------
// relabel_sequential & join_segmentations
// ---------------------------------------------------------------------------

RelabelResultBox relabel_sequential_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, int offset) {
    if (offset <= 0) throw std::invalid_argument("Offset must be strictly positive.");
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (!is_integer_dtype(view.dtype)) {
        throw std::invalid_argument("label_field must have an integer dtype");
    }
    const std::size_t bytes = dtype_size(view.dtype);
    const bool signed_in = is_signed_dtype(view.dtype);

    std::unordered_map<std::uint64_t, std::uint64_t> mapping;
    const auto keys = slimcv::components_relabel_sequential_fast(
        view.ptr, view.n, bytes, signed_in, mapping);
    if (keys.empty() && view.n > 0) {
        throw std::invalid_argument("Cannot relabel array that contains negative values.");
    }

    const std::size_t positive = keys.size() - static_cast<std::size_t>(!keys.empty() && keys.front() == 0);
    const std::uint64_t last = positive ? static_cast<std::uint64_t>(offset) + positive - 1 : 0;

    WasmDType req = WasmDType::UInt64;
    if (last <= std::numeric_limits<std::uint8_t>::max()) req = WasmDType::UInt8;
    else if (last <= std::numeric_limits<std::uint16_t>::max()) req = WasmDType::UInt16;
    else if (last <= std::numeric_limits<std::uint32_t>::max()) req = WasmDType::UInt32;

    const std::size_t bits = bytes * 8 - (signed_in ? 1 : 0);
    const std::uint64_t in_max = (bits == 64) ? std::numeric_limits<std::uint64_t>::max()
                                              : ((std::uint64_t{1} << bits) - 1);
    const WasmDType out_dt = (bytes >= dtype_size(req) && last < in_max) ? view.dtype : req;

    WasmArray old_keys(view.dtype, {keys.size()});
    WasmArray new_values(out_dt, {keys.size()});
    WasmArray output(out_dt, view.shape);

    slimcv::components_relabel_write_fast(
        view.ptr, view.n, bytes, keys, static_cast<std::uint64_t>(offset), mapping,
        old_keys.bytes.data(), new_values.bytes.data(), output.bytes.data(), dtype_size(out_dt));

    return {std::move(output), std::move(old_keys), std::move(new_values)};
}

double array_max_u64_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.n == 0) return 0.0;
    const auto vals = view_as_const<double>(view);
    return *std::max_element(vals.begin(), vals.end());
}

WasmArray join_encode_wasm(
    std::uintptr_t lptr, int ldt, const std::vector<double>& lshape_js,
    std::uintptr_t rptr, int rdt, const std::vector<double>& rshape_js,
    double factor_d) {
    auto lview = WasmInputView::from_wasm_heap(lptr, ldt, lshape_js);
    auto rview = WasmInputView::from_wasm_heap(rptr, rdt, rshape_js);
    if (lview.shape != rview.shape) throw std::invalid_argument("join_encode shape mismatch");
    const std::uint64_t factor = static_cast<std::uint64_t>(factor_d);
    const JoinType lt{static_cast<unsigned>(dtype_size(lview.dtype)), is_signed_dtype(lview.dtype), false};
    const JoinType rt{static_cast<unsigned>(dtype_size(rview.dtype)), is_signed_dtype(rview.dtype), false};
    const JoinType out_jt{8, false, false};
    WasmArray out(WasmDType::UInt64, lview.shape);
    slimcv::join_encode(lview.ptr, lt, rview.ptr, rt, lview.n, factor, out_jt, out_jt, out.bytes.data());
    return out;
}

JoinDivmodResultBox join_divmod_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, double factor_d) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::uint64_t factor = static_cast<std::uint64_t>(factor_d);
    const JoinType lt{static_cast<unsigned>(dtype_size(view.dtype)), is_signed_dtype(view.dtype), false};
    const JoinType rt{8, false, false};
    WasmArray q(WasmDType::UInt64, view.shape);
    WasmArray r(WasmDType::UInt64, view.shape);
    slimcv::join_divmod(view.ptr, lt, view.n, factor, rt, q.bytes.data(), r.bytes.data());
    return {std::move(q), std::move(r)};
}

// ---------------------------------------------------------------------------
// mark_boundaries
// ---------------------------------------------------------------------------

WasmArray mark_boundaries_wasm(
    std::uintptr_t iptr, int idt, const std::vector<double>& ishape_js,
    std::uintptr_t lptr, int ldt, const std::vector<double>& lshape_js,
    const std::vector<double>& color, bool has_outline, const std::vector<double>& outline_color,
    const std::string& mode, double background_label) {
    auto iview = WasmInputView::from_wasm_heap(iptr, idt, ishape_js);
    auto lview = WasmInputView::from_wasm_heap(lptr, ldt, lshape_js);

    const auto icv = make_components_view(iview);
    const auto lcv = make_components_view(lview);

    MarkBoundariesParameters params;
    if (mode == "thick") params.boundary.mode = detail::FindBoundaryMode::thick;
    else if (mode == "inner") params.boundary.mode = detail::FindBoundaryMode::inner;
    else if (mode == "outer") params.boundary.mode = detail::FindBoundaryMode::outer;
    else if (mode == "subpixel") params.boundary.mode = detail::FindBoundaryMode::subpixel;
    else throw std::invalid_argument("Unsupported mark_boundaries mode: " + mode);

    params.boundary.background_bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(background_label));
    params.boundary.background_representable = true;
    params.color.values = color;
    params.color.shape = {color.size()};
    params.outline = has_outline;
    if (has_outline) {
        params.outline_color.values = outline_color;
        params.outline_color.shape = {outline_color.size()};
    }

    const auto res = slimcv::mark_boundaries(icv, lcv, params, slimcv::get_num_threads());
    const WasmDType out_dt = (res.type == PixelType::float32) ? WasmDType::Float32 : WasmDType::Float64;
    WasmArray out(out_dt, res.shape);

    // Copy accounting for res.strides (element strides)
    const std::size_t rank = res.shape.size();
    const std::size_t numel = out.numel();
    const auto c_strides = slimcv::wasm::c_element_strides(res.shape);
    const std::size_t item = dtype_size(out_dt);
    const auto* src = static_cast<const std::uint8_t*>(res.data());
    for (std::size_t idx = 0; idx < numel; ++idx) {
        std::size_t rem = idx;
        std::ptrdiff_t src_elem = 0;
        for (std::size_t d = 0; d < rank; ++d) {
            const std::size_t coord = rem / c_strides[d];
            rem %= c_strides[d];
            src_elem += static_cast<std::ptrdiff_t>(coord) * res.strides[d];
        }
        std::memcpy(out.bytes.data() + idx * item, src + static_cast<std::size_t>(src_elem) * item, item);
    }
    return out;
}

// ---------------------------------------------------------------------------
// quickshift
// ---------------------------------------------------------------------------

WasmArray quickshift_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    double ratio, double kernel_size, double max_dist, double sigma,
    bool convert2lab, std::uint32_t rng_seed) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 3 || view.n == 0) {
        throw std::invalid_argument("quickshift expects non-empty (H, W, C) image");
    }
    const std::size_t H = view.shape[0], W = view.shape[1], C = view.shape[2];
    const std::size_t HW = H * W;

    std::vector<double> values;
    if (view.dtype == WasmDType::UInt8) {
        values.resize(view.n);
        const auto* src = view.as_typed<std::uint8_t>();
        constexpr double inv255 = 1.0 / 255.0;
        for (std::size_t i = 0; i < view.n; ++i) values[i] = static_cast<double>(src[i]) * inv255;
    } else {
        auto v = view_as_const<double>(view);
        values.assign(v.begin(), v.end());
    }

    if (convert2lab && C == 3) {
        std::vector<double> lab(values.size());
        slimcv::perceptual_into(values.data(), lab.data(), HW, PixelType::float64,
                                   PerceptualTransform::rgb2lab);
        values = std::move(lab);
    }

    if (sigma > 0.0) {
        const auto w1d = gaussian_weights_1d(sigma);
        std::vector<GaussianPass> passes{
            GaussianPass{0, w1d, GaussianBorder::reflect, 0.0},
            GaussianPass{1, w1d, GaussianBorder::reflect, 0.0}
        };
        std::vector<double> smoothed(values.size());
        slimcv::gaussian_nd_into(values.data(), smoothed.data(), PixelType::float64,
                                    PixelType::float64, view.shape, passes, true);
        values = std::move(smoothed);
    }

    for (double& v : values) v *= ratio;

    std::mt19937 gen(rng_seed);
    std::normal_distribution<double> dist(0.0, 0.00001);
    std::vector<double> noise(HW);
    for (std::size_t i = 0; i < HW; ++i) noise[i] = dist(gen);

    std::vector<std::ptrdiff_t> labels(HW);
    slimcv::quickshift_into(values.data(), noise.data(), labels.data(),
                               static_cast<std::ptrdiff_t>(H), static_cast<std::ptrdiff_t>(W),
                               static_cast<std::ptrdiff_t>(C), kernel_size, max_dist);

    WasmArray out = WasmArray::create<std::int32_t>({H, W});
    auto* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < HW; ++i) dst[i] = static_cast<std::int32_t>(labels[i]);
    return out;
}

// ---------------------------------------------------------------------------
// random_walker
// ---------------------------------------------------------------------------

RandomWalkerResultBox random_walker_wasm(
    std::uintptr_t dptr, int ddt, const std::vector<double>& dshape_js,
    std::uintptr_t lptr, int ldt, const std::vector<double>& lshape_js,
    double beta, double tol, double prob_tol,
    const std::vector<double>& spacing_js, bool return_full_prob) {
    auto dview = WasmInputView::from_wasm_heap(dptr, ddt, dshape_js);
    auto lview = WasmInputView::from_wasm_heap(lptr, ldt, lshape_js);
    if (dview.shape != lview.shape) throw std::invalid_argument("data and labels shapes must match");
    if (dview.shape.empty() || dview.shape.size() > RandomWalkerOptions::max_rank)
        throw std::invalid_argument("random_walker supports 1D through 4D scalar fields");
    if (spacing_js.size() != dview.shape.size())
        throw std::invalid_argument("Input argument spacing incorrect length");

    RandomWalkerOptions opts;
    opts.beta = beta;
    opts.tolerance = tol;
    opts.probability_tolerance = prob_tol;
    opts.return_probabilities = return_full_prob;
    std::copy(spacing_js.begin(), spacing_js.end(), opts.spacing.begin());

    ConstTypedView<double> d_f64;
    const void* data_ptr = dview.ptr;
    PixelType data_pt = PixelType::float64;
    if (dview.dtype == WasmDType::UInt8 || dview.dtype == WasmDType::Float32 || dview.dtype == WasmDType::Float64) {
        data_pt = to_pixel_type(dview.dtype);
    } else {
        d_f64 = view_as_const<double>(dview);
        data_ptr = d_f64.data();
    }

    ConstTypedView<std::int32_t> l_i32;
    const void* lbl_ptr = lview.ptr;
    PixelType lbl_pt = PixelType::int32;
    WasmDType out_lbl_dt = lview.dtype;
    if (is_integer_dtype(lview.dtype)) {
        lbl_pt = to_pixel_type(lview.dtype);
    } else {
        l_i32 = view_as_const<std::int32_t>(lview);
        lbl_ptr = l_i32.data();
        out_lbl_dt = WasmDType::Int32;
    }

    struct ProbabilityOutput {
        const std::vector<std::size_t>& shape;
        WasmArray array;

        static double* allocate(void* context, std::size_t classes) {
            auto& output = *static_cast<ProbabilityOutput*>(context);
            std::vector<std::size_t> shape(output.shape.size() + 1);
            shape[0] = classes;
            std::copy(output.shape.begin(), output.shape.end(), shape.begin() + 1);
            output.array = WasmArray::create<double>(std::move(shape));
            return output.array.mut_ptr<double>();
        }
    } probabilities{dview.shape, {}};
    const auto res = slimcv::detail::random_walker_with_output(
        data_ptr, data_pt, lbl_ptr, lbl_pt, dview.shape, opts, ProbabilityOutput::allocate, &probabilities);
    if (!res.has_value()) {
        throw std::runtime_error("random_walker failed (degenerate or unsupported input)");
    }

    if (return_full_prob)
        return {std::move(probabilities.array), res->convergence_warning, res->probability_warning};

    WasmArray out(out_lbl_dt, std::move(dview.shape));
    const std::size_t n = res->labels.size();
    switch (out_lbl_dt) {
        case WasmDType::Int8: { auto* p = out.mut_ptr<std::int8_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int8_t>(res->labels[i]); break; }
        case WasmDType::UInt8: { auto* p = out.mut_ptr<std::uint8_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint8_t>(res->labels[i]); break; }
        case WasmDType::Int16: { auto* p = out.mut_ptr<std::int16_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int16_t>(res->labels[i]); break; }
        case WasmDType::UInt16: { auto* p = out.mut_ptr<std::uint16_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint16_t>(res->labels[i]); break; }
        case WasmDType::Int32: { auto* p = out.mut_ptr<std::int32_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::int32_t>(res->labels[i]); break; }
        case WasmDType::UInt32: { auto* p = out.mut_ptr<std::uint32_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint32_t>(res->labels[i]); break; }
        case WasmDType::Int64: { auto* p = out.mut_ptr<std::int64_t>(); std::memcpy(p, res->labels.data(), n * sizeof(std::int64_t)); break; }
        case WasmDType::UInt64: { auto* p = out.mut_ptr<std::uint64_t>(); for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint64_t>(res->labels[i]); break; }
        default: break;
    }
    return {std::move(out), res->convergence_warning, res->probability_warning};
}

// ---------------------------------------------------------------------------
// slic
// ---------------------------------------------------------------------------

#ifdef __wasm_simd128__
inline v128_t decode_srgb_unit_f64x2(v128_t v) {
    const v128_t linear = wasm_f64x2_mul(v, wasm_f64x2_splat(1.0 / 12.92));
    const v128_t t = wasm_f64x2_mul(
        wasm_f64x2_add(v, wasm_f64x2_splat(0.055)),
        wasm_f64x2_splat(1.0 / 1.055));
    const v128_t u = wasm_f64x2_mul(
        wasm_f64x2_sub(wasm_f64x2_sqrt(t), wasm_f64x2_splat(0.65)),
        wasm_f64x2_splat(1.0 / 0.35));
    constexpr double coefficients[] = {
        0.12646900795420254, 0.3268737436338828,
        0.3344169837464327, 0.16806597142064353,
        0.040723679137006794, 0.0035085010133136686,
        -6.297922350637895e-05, 5.814783880832748e-06,
        -8.49282688989798e-07, 1.6127639324246362e-07,
        -4.687244394470842e-08, 1.2412883286054091e-08
    };
    v128_t polynomial = wasm_f64x2_splat(coefficients[11]);
    for (int k = 10; k >= 0; --k) {
        polynomial = wasm_f64x2_add(
            wasm_f64x2_mul(polynomial, u), wasm_f64x2_splat(coefficients[k]));
    }
    polynomial = wasm_v128_bitselect(
        wasm_f64x2_splat(1.0), polynomial, wasm_f64x2_eq(v, wasm_f64x2_splat(1.0)));
    return wasm_v128_bitselect(
        linear, polynomial, wasm_f64x2_le(v, wasm_f64x2_splat(0.04045)));
}

inline v128_t cbrt_nr_f64x2(v128_t x) {
    const v128_t x_safe = wasm_f64x2_max(x, wasm_f64x2_splat(0.008));
    const v128_t xf = wasm_f32x4_demote_f64x2_zero(x_safe);
    const v128_t mul64 = wasm_u64x2_extmul_low_u32x4(
        xf, wasm_i32x4_splat(0x55555556));
    const v128_t q64 = wasm_u64x2_shr(mul64, 32);
    const v128_t q32 = wasm_i32x4_shuffle(q64, q64, 0, 2, 0, 2);
    const v128_t yf = wasm_i32x4_sub(wasm_i32x4_splat(0x54a21d2a), q32);
    v128_t y = wasm_f64x2_promote_low_f32x4(yf);
    const v128_t third_x = wasm_f64x2_mul(wasm_f64x2_splat(1.0 / 3.0), x_safe);
    const v128_t four_thirds = wasm_f64x2_splat(4.0 / 3.0);
    for (int k = 0; k < 4; ++k) {
        const v128_t correction = wasm_f64x2_mul(
            wasm_f64x2_mul(wasm_f64x2_mul(third_x, y), y), y);
        y = wasm_f64x2_mul(y, wasm_f64x2_sub(four_thirds, correction));
    }
    return wasm_f64x2_mul(wasm_f64x2_mul(x_safe, y), y);
}

inline void srgb_to_lab_pair_f64x2(
    v128_t r, v128_t g, v128_t b, v128_t& l, v128_t& a, v128_t& lab_b
) {
    r = decode_srgb_unit_f64x2(r);
    g = decode_srgb_unit_f64x2(g);
    b = decode_srgb_unit_f64x2(b);
    const auto xyz = [=](double cr, double cg, double cb) {
        return wasm_f64x2_add(
            wasm_f64x2_add(wasm_f64x2_mul(r, wasm_f64x2_splat(cr)),
                           wasm_f64x2_mul(g, wasm_f64x2_splat(cg))),
            wasm_f64x2_mul(b, wasm_f64x2_splat(cb)));
    };
    const auto transform = [](v128_t sv) {
        const v128_t linear = wasm_f64x2_add(
            wasm_f64x2_mul(wasm_f64x2_splat(7.787), sv),
            wasm_f64x2_splat(16.0 / 116.0));
        return wasm_v128_bitselect(
            cbrt_nr_f64x2(sv), linear, wasm_f64x2_gt(sv, wasm_f64x2_splat(0.008856)));
    };
    const v128_t x = transform(wasm_f64x2_mul(
        xyz(0.412453, 0.35758, 0.180423), wasm_f64x2_splat(1.0 / 0.95047)));
    const v128_t y = transform(xyz(0.212671, 0.71516, 0.072169));
    const v128_t z = transform(wasm_f64x2_mul(
        xyz(0.019334, 0.119193, 0.950227), wasm_f64x2_splat(1.0 / 1.08883)));
    l = wasm_f64x2_sub(wasm_f64x2_mul(wasm_f64x2_splat(116.0), y), wasm_f64x2_splat(16.0));
    a = wasm_f64x2_mul(wasm_f64x2_splat(500.0), wasm_f64x2_sub(x, y));
    lab_b = wasm_f64x2_mul(wasm_f64x2_splat(200.0), wasm_f64x2_sub(y, z));
}
#endif

inline void slic_rgb_to_lab_scalar(const double* rgb, double* lab) {
    const auto decode = [](double v) {
        return v > 0.04045 ? std::pow((v + 0.055) / 1.055, 2.4) : v / 12.92;
    };
    const auto transform = [](double v) {
        return v > 0.008856 ? std::cbrt(v) : 7.787 * v + 16.0 / 116.0;
    };
    const double r = decode(rgb[0]);
    const double g = decode(rgb[1]);
    const double b = decode(rgb[2]);
    const double x = transform(((0.412453 * r + 0.35758 * g) + 0.180423 * b) / 0.95047);
    const double y = transform((0.212671 * r + 0.71516 * g) + 0.072169 * b);
    const double z = transform(((0.019334 * r + 0.119193 * g) + 0.950227 * b) / 1.08883);
    lab[0] = 116.0 * y - 16.0;
    lab[1] = 500.0 * (x - y);
    lab[2] = 200.0 * (y - z);
}

template <class T>
inline std::array<double, 2> slic_sample_bounds(
    const T* samples, std::size_t n, double scale
) {
    double low = static_cast<double>(samples[0]) * scale;
    double high = low;
    if (std::isnan(low)) return {low, high};

    std::size_t i = 0;
#ifdef __wasm_simd128__
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        v128_t min_values = wasm_i8x16_splat(-1);
        v128_t max_values = wasm_i8x16_splat(0);
        for (; n - i >= 16; i += 16) {
            const v128_t v = wasm_v128_load(samples + i);
            min_values = wasm_u8x16_min(min_values, v);
            max_values = wasm_u8x16_max(max_values, v);
        }
        if (i != 0) {
            std::uint8_t min_lanes[16], max_lanes[16];
            wasm_v128_store(min_lanes, min_values);
            wasm_v128_store(max_lanes, max_values);
            low = static_cast<double>(*std::min_element(min_lanes, min_lanes + 16)) * scale;
            high = static_cast<double>(*std::max_element(max_lanes, max_lanes + 16)) * scale;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        v128_t min_values = wasm_f32x4_splat(samples[0]);
        v128_t max_values = min_values;
        for (; n - i >= 4; i += 4) {
            const v128_t v = wasm_v128_load(samples + i);
            const v128_t valid = wasm_f32x4_eq(v, v);
            min_values = wasm_f32x4_min(min_values, wasm_v128_bitselect(v, min_values, valid));
            max_values = wasm_f32x4_max(max_values, wasm_v128_bitselect(v, max_values, valid));
        }
        float min_lanes[4], max_lanes[4];
        wasm_v128_store(min_lanes, min_values);
        wasm_v128_store(max_lanes, max_values);
        low = *std::min_element(min_lanes, min_lanes + 4);
        high = *std::max_element(max_lanes, max_lanes + 4);
    } else {
        v128_t min_values = wasm_f64x2_splat(low);
        v128_t max_values = min_values;
        for (; n - i >= 2; i += 2) {
            const v128_t v = wasm_v128_load(samples + i);
            const v128_t valid = wasm_f64x2_eq(v, v);
            min_values = wasm_f64x2_min(min_values, wasm_v128_bitselect(v, min_values, valid));
            max_values = wasm_f64x2_max(max_values, wasm_v128_bitselect(v, max_values, valid));
        }
        low = std::min(wasm_f64x2_extract_lane(min_values, 0),
                       wasm_f64x2_extract_lane(min_values, 1));
        high = std::max(wasm_f64x2_extract_lane(max_values, 0),
                        wasm_f64x2_extract_lane(max_values, 1));
    }
#endif
    for (; i < n; ++i) {
        const double v = static_cast<double>(samples[i]) * scale;
        if (v < low) low = v;
        if (v > high) high = v;
    }
    return {low, high};
}

inline void slic_connect_2d_i32(
    std::size_t height, std::size_t width, const std::int32_t* labels,
    std::int32_t* output, std::size_t min_size, std::size_t max_size, std::int32_t start
) {
    struct Pixel {
        std::int32_t offset;
        std::int32_t column;
    };
    const std::int32_t w = static_cast<std::int32_t>(width);
    const std::int32_t pixels = static_cast<std::int32_t>(height * width);
    const std::int32_t missing = start - 1;
    std::fill_n(output, pixels, missing);
    std::vector<Pixel> queue;
    queue.reserve(max_size);
    std::int32_t next_label = start;
    std::int32_t origin = 0;
    while (origin < pixels) {
        for (std::int32_t x = 0; x < w; ++x, ++origin) {
            const std::int32_t label = labels[origin];
            if (label == missing || output[origin] != missing) continue;
            std::int32_t adjacent = next_label;
            output[origin] = next_label;
            queue.clear();
            queue.push_back({origin, x});
            const auto visit = [&](std::int32_t offset, std::int32_t column) {
                const std::int32_t prev = output[offset];
                if (labels[offset] == label && prev == missing) {
                    output[offset] = next_label;
                    queue.push_back({offset, column});
                    return queue.size() == max_size;
                }
                if (prev != missing && prev != next_label) adjacent = prev;
                return false;
            };
            for (std::size_t visited = 0; visited < queue.size() && queue.size() < max_size; ++visited) {
                const auto [offset, column] = queue[visited];
                if ((column + 1 < w && visit(offset + 1, column + 1)) ||
                    (column > 0 && visit(offset - 1, column - 1)) ||
                    (offset + w < pixels && visit(offset + w, column))) {
                    break;
                }
                if (offset >= w) visit(offset - w, column);
            }
            if (queue.size() < min_size) {
                for (const auto& pt : queue) output[pt.offset] = adjacent;
            } else {
                ++next_label;
            }
        }
    }
}

bool slic_2d_planar_simd128(
    const double* planar, std::size_t H, std::size_t W, std::size_t C,
    const SlicOptions& opts, std::int32_t* output
) {
    if (!H || !W || H > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / W ||
        (C != 1 && C != 3) || !opts.n_segments || opts.n_segments > (1u << 26) ||
        opts.start_label < 0 || opts.start_label > 1) {
        return false;
    }
    for (double sp : opts.spacing) {
        if (sp < 1.0 / 1024.0 || sp > 1024.0 || !std::isfinite(sp)) return false;
    }
    const std::size_t pixels = H * W;
    const std::size_t total = pixels * C;
    for (std::size_t i = 0; i < total; ++i) {
        if (!(std::abs(planar[i]) <= static_cast<double>(1 << 20))) return false;
    }

    const std::array<std::int64_t, 3> shape3{
        1, static_cast<std::int64_t>(H), static_cast<std::int64_t>(W)};
    std::array<slimcv::RegularGridSlice, 3> slices{};
    if (!slimcv::detail::regular_grid_slices_i64(shape3.data(), 3, opts.n_segments, slices.data())) {
        return false;
    }
    const std::size_t y0 = static_cast<std::size_t>(slices[1].start);
    const std::size_t seed_y = static_cast<std::size_t>(slices[1].step);
    const std::size_t x0 = static_cast<std::size_t>(slices[2].start);
    const std::size_t seed_x = static_cast<std::size_t>(slices[2].step);
    if (y0 >= H || x0 >= W || seed_y == 0 || seed_x == 0) return false;
    const std::size_t seed_count = (1 + (H - 1 - y0) / seed_y) * (1 + (W - 1 - x0) / seed_x);

    std::array<slimcv::RegularGridSlice, 3> win_slices{};
    if (!slimcv::detail::regular_grid_slices_i64(shape3.data(), 3, seed_count, win_slices.data())) {
        return false;
    }
    const std::size_t window_y = static_cast<std::size_t>(2 * win_slices[1].step);
    const std::size_t window_x = static_cast<std::size_t>(2 * win_slices[2].step);

    std::size_t min_size = 0, max_size = 0;
    if (opts.enforce_connectivity) {
        const double nominal = static_cast<double>(pixels) / static_cast<double>(seed_count);
        const double mn = opts.min_size_factor * nominal;
        const double mx = opts.max_size_factor * nominal;
        if (!std::isfinite(mn) || !std::isfinite(mx) || mn < 0.0 || mx < 1.0) return false;
        min_size = static_cast<std::size_t>(std::min(mn, static_cast<double>(pixels) + 1.0));
        max_size = static_cast<std::size_t>(std::min(mx, static_cast<double>(pixels)));
    }

    const double sy = opts.spacing[0];
    const double sx = opts.spacing[1];
    const float step_f = static_cast<float>(std::max(seed_y, seed_x));
    const double spatial_weight = 1.0 / (step_f * step_f);
    const double initial_distance = std::numeric_limits<double>::max();
    const std::int32_t start = static_cast<std::int32_t>(opts.start_label);
    const std::int32_t missing = start - 1;
    const std::size_t features = 3 + C;

    std::vector<double> centers(seed_count * features, 0.0);
    std::vector<std::size_t> members(seed_count, 0);
    std::vector<double> maximum_color(seed_count, 1.0);
    std::vector<double> distances(pixels);
    std::vector<double> x_distances(W);
    std::vector<double> y_distances(H);
    std::vector<std::int32_t> nearest_buf;
    std::int32_t* nearest = output;
    if (opts.enforce_connectivity) {
        nearest_buf.resize(pixels);
        nearest = nearest_buf.data();
    }

    std::size_t seed = 0;
    for (std::size_t y = y0; y < H; y += seed_y) {
        for (std::size_t x = x0; x < W; x += seed_x, ++seed) {
            centers[seed * features + 1] = static_cast<double>(y);
            centers[seed * features + 2] = static_cast<double>(x);
        }
    }
    std::fill_n(nearest, pixels, missing);

    const double* p0 = planar;
    const double* p1 = C == 3 ? planar + pixels : nullptr;
    const double* p2 = C == 3 ? planar + 2 * pixels : nullptr;
#ifdef __wasm_simd128__
    const v128_t v_sw = wasm_f64x2_splat(spatial_weight);
#endif

    for (std::size_t iter = 0; iter < opts.max_num_iter; ++iter) {
        bool change = false;
        std::fill_n(distances.data(), pixels, initial_distance);
        for (std::size_t k = 0; k < seed_count; ++k) {
            if (iter && !members[k]) continue;
            const double* center = centers.data() + k * features;
            const double cy = center[1], cx = center[2];
            const std::size_t y_min = static_cast<std::size_t>(
                std::max(cy - static_cast<double>(window_y), 0.0));
            const std::size_t x_min = static_cast<std::size_t>(
                std::max(cx - static_cast<double>(window_x), 0.0));
            const std::size_t y_max = static_cast<std::size_t>(
                std::min(cy + static_cast<double>(window_y) + 1.0, static_cast<double>(H)));
            const std::size_t x_max = static_cast<std::size_t>(
                std::min(cx + static_cast<double>(window_x) + 1.0, static_cast<double>(W)));
            const double color_scale = opts.slic_zero ? maximum_color[k] : 1.0;
            for (std::size_t x = x_min; x < x_max; ++x) {
                const double dx = sx * (cx - static_cast<double>(x));
                x_distances[x] = dx * dx;
            }
            for (std::size_t y = y_min; y < y_max; ++y) {
                const double dy = sy * (cy - static_cast<double>(y));
                y_distances[y] = dy * dy;
            }
            const std::int32_t label = static_cast<std::int32_t>(k) + start;
            const double inv_cs = 1.0 / color_scale;
            const bool do_scale = color_scale != 1.0;
            const double c0 = center[3];
            const double c1 = C == 3 ? center[4] : 0.0;
            const double c2 = C == 3 ? center[5] : 0.0;
#ifdef __wasm_simd128__
            const v128_t vc0 = wasm_f64x2_splat(c0);
            const v128_t vc1 = wasm_f64x2_splat(c1);
            const v128_t vc2 = wasm_f64x2_splat(c2);
            const v128_t v_cs = wasm_f64x2_splat(color_scale);
            const v128_t v_label = wasm_i32x4_splat(label);
            v128_t changed_mask = wasm_i32x4_splat(0);
            const auto pair_distance = [&](std::size_t offset, std::size_t x, v128_t v_syz) {
                const v128_t d0 = wasm_f64x2_sub(wasm_v128_load(p0 + offset), vc0);
                v128_t color = wasm_f64x2_mul(d0, d0);
                if (C == 3) {
                    const v128_t d1 = wasm_f64x2_sub(wasm_v128_load(p1 + offset), vc1);
                    const v128_t d2 = wasm_f64x2_sub(wasm_v128_load(p2 + offset), vc2);
                    color = wasm_f64x2_add(wasm_f64x2_add(color, wasm_f64x2_mul(d1, d1)),
                                           wasm_f64x2_mul(d2, d2));
                }
                if (do_scale) color = wasm_f64x2_div(color, v_cs);
                const v128_t spatial = wasm_f64x2_mul(
                    wasm_f64x2_add(v_syz, wasm_v128_load(x_distances.data() + x)), v_sw);
                return wasm_f64x2_add(spatial, color);
            };
#endif

            for (std::size_t y = y_min; y < y_max; ++y) {
                const double spatial_yz = y_distances[y];
                std::size_t offset = y * W + x_min;
                std::size_t x = x_min;
#ifdef __wasm_simd128__
                const v128_t v_syz = wasm_f64x2_splat(spatial_yz);
                for (; x + 4 <= x_max; x += 4, offset += 4) {
                    double* dst = distances.data() + offset;
                    const v128_t dist01 = pair_distance(offset, x, v_syz);
                    const v128_t dist23 = pair_distance(offset + 2, x + 2, v_syz);
                    const v128_t cur01 = wasm_v128_load(dst);
                    const v128_t cur23 = wasm_v128_load(dst + 2);
                    const v128_t mask01 = wasm_f64x2_gt(cur01, dist01);
                    const v128_t mask23 = wasm_f64x2_gt(cur23, dist23);
                    const v128_t mask32 = wasm_i32x4_shuffle(mask01, mask23, 0, 2, 4, 6);
                    wasm_v128_store(dst, wasm_v128_bitselect(dist01, cur01, mask01));
                    wasm_v128_store(dst + 2, wasm_v128_bitselect(dist23, cur23, mask23));
                    wasm_v128_store(nearest + offset, wasm_v128_bitselect(
                        v_label, wasm_v128_load(nearest + offset), mask32));
                    changed_mask = wasm_v128_or(changed_mask, wasm_v128_or(mask01, mask23));
                }
                if (x + 2 <= x_max) {
                    double* dst = distances.data() + offset;
                    const v128_t dist = pair_distance(offset, x, v_syz);
                    const v128_t cur = wasm_v128_load(dst);
                    const v128_t mask = wasm_f64x2_gt(cur, dist);
                    const v128_t mask32 = wasm_i32x4_shuffle(mask, mask, 0, 2, 0, 2);
                    wasm_v128_store(dst, wasm_v128_bitselect(dist, cur, mask));
                    wasm_v128_store64_lane(nearest + offset, wasm_v128_bitselect(
                        v_label, wasm_v128_load64_zero(nearest + offset), mask32), 0);
                    changed_mask = wasm_v128_or(changed_mask, mask);
                    x += 2;
                    offset += 2;
                }
#endif
                for (; x < x_max; ++x, ++offset) {
                    const double d0 = p0[offset] - c0;
                    double color = d0 * d0;
                    if (C == 3) {
                        const double d1 = p1[offset] - c1;
                        const double d2 = p2[offset] - c2;
                        color = (color + d1 * d1) + d2 * d2;
                    }
                    if (do_scale) color *= inv_cs;
                    const double dist = (spatial_yz + x_distances[x]) * spatial_weight + color;
                    if (distances[offset] > dist) {
                        nearest[offset] = label;
                        distances[offset] = dist;
                        change = true;
                    }
                }
            }
#ifdef __wasm_simd128__
            if (wasm_v128_any_true(changed_mask)) change = true;
#endif
        }
        if (!change) break;

        if (iter + 1 == opts.max_num_iter) {
            if (std::find(nearest, nearest + pixels, missing) != nearest + pixels) return false;
            break;
        }

        std::fill(members.begin(), members.end(), 0);
        std::fill(centers.begin(), centers.end(), 0.0);
        std::size_t offset = 0;
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x, ++offset) {
                const std::int32_t lbl = nearest[offset];
                if (lbl == missing) return false;
                const std::size_t k = static_cast<std::size_t>(lbl - start);
                ++members[k];
                double* c = centers.data() + k * features;
                c[1] += static_cast<double>(y);
                c[2] += static_cast<double>(x);
                c[3] += p0[offset];
                if (C == 3) {
                    c[4] += p1[offset];
                    c[5] += p2[offset];
                }
            }
        }
        for (std::size_t k = 0; k < seed_count; ++k) {
            if (!members[k]) continue;
            const double inv_m = 1.0 / static_cast<double>(members[k]);
            double* c = centers.data() + k * features;
            for (std::size_t f = 1; f < features; ++f) c[f] *= inv_m;
        }
        if (opts.slic_zero) {
            for (std::size_t p = 0; p < pixels; ++p) {
                const std::size_t k = static_cast<std::size_t>(nearest[p] - start);
                const double* c = centers.data() + k * features + 3;
                const double d0 = p0[p] - c[0];
                double color = d0 * d0;
                if (C == 3) {
                    const double d1 = p1[p] - c[1];
                    const double d2 = p2[p] - c[2];
                    color = (color + d1 * d1) + d2 * d2;
                }
                if (maximum_color[k] < color) maximum_color[k] = color;
            }
        }
    }

    if (opts.enforce_connectivity) {
        slic_connect_2d_i32(H, W, nearest, output, min_size, max_size, start);
    }
    return true;
}

WasmArray slic_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    std::size_t spatial_rank, std::size_t n_segments, double compactness,
    std::size_t max_num_iter, const std::vector<double>& sigma_js,
    const std::vector<double>& spacing_js, bool convert2lab,
    bool enforce_connectivity, double min_size_factor, double max_size_factor,
    bool slic_zero, std::ptrdiff_t start_label
) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (spatial_rank < 1 || spatial_rank > 4 ||
        (view.shape.size() != spatial_rank && view.shape.size() != spatial_rank + 1))
        throw std::invalid_argument("slic requires 1 to 4 spatial axes and an optional channel axis");
    if (view.n > (1u << 26) || std::any_of(view.shape.begin(), view.shape.end(),
                                          [](std::size_t n) { return n > (1u << 20); }))
        throw std::invalid_argument("slic image exceeds storage limits");
    if (spacing_js.size() != spatial_rank || sigma_js.size() != spatial_rank)
        throw std::invalid_argument("slic requires one spacing and sigma per spatial axis");
    bool any_sigma = false;
    for (std::size_t i = 0; i < spatial_rank; ++i) {
        const double s = sigma_js[i];
        if (!(spacing_js[i] >= 1. / 1024 && spacing_js[i] <= 1024.))
            throw std::invalid_argument("slic requires finite positive spacing in [1/1024, 1024]");
        // gaussian_weights_1d squares signed integer kernel offsets.
        const double radius = std::floor(4. * s + .5);
        if (!(s >= 0. && radius * radius <= std::numeric_limits<int>::max()))
            throw std::invalid_argument("slic sigma is negative, non-finite or exceeds the kernel limit");
        any_sigma |= s > 0.;
    }

    SlicOptions opts;
    opts.n_segments = n_segments;
    opts.compactness = compactness;
    opts.max_num_iter = max_num_iter;
    opts.enforce_connectivity = enforce_connectivity;
    opts.min_size_factor = min_size_factor;
    opts.max_size_factor = max_size_factor;
    opts.slic_zero = slic_zero;
    opts.start_label = start_label;
    std::copy(spacing_js.begin(), spacing_js.end(), opts.spacing.begin());

    const std::size_t C = view.shape.size() == spatial_rank ? 1 : view.shape.back();
    if (!C) throw std::invalid_argument("slic requires at least one channel");
    const std::size_t spatial_n = view.n / C;
    static_assert(sizeof(std::ptrdiff_t) == sizeof(std::int32_t));
    WasmArray out = WasmArray::create<std::int32_t>(
        std::vector<std::size_t>(view.shape.begin(), view.shape.begin() + spatial_rank));
    if (!spatial_n) return out;
    const auto& shape = out.shape;
    auto* labels = out.mut_ptr<std::ptrdiff_t>();
    const auto finish = [&](const std::vector<double>& values) {
        if (spatial_rank == 2 && (C == 1 || C == 3) &&
            slic_2d_planar_simd128(values.data(), shape[0], shape[1], C, opts, out.mut_ptr<std::int32_t>()))
            return;
        if (!slimcv::slic_prepared_into(values.data(), values.size(), shape, C, opts, labels, spatial_n, true))
            throw std::runtime_error("slic failed on unsupported or non-finite input");
    };

    const double inv_comp = 1.0 / compactness;
    const auto prepare = [&](const auto* raw, double scale, bool direct) {
        if (direct && !convert2lab && !any_sigma && compactness >= 1. / 1024 && compactness <= 1024.) {
            if (!slimcv::slic_into(raw, view.n, shape, C, opts, labels, spatial_n))
                throw std::runtime_error("slic failed on unsupported or non-finite input");
            return;
        }

        const auto bounds = slic_sample_bounds(raw, view.n, scale);
        const double low = bounds[0];
        const double high = bounds[1];
        const double inv_span = high != low ? 1.0 / (high - low) : 0.0;
        const bool lab = convert2lab && C == 3;
        if (!std::isfinite(high - low))
            throw std::invalid_argument("slic requires a finite input range");
        const bool planar_lab = lab && !any_sigma;
        const auto normalize = [&](double v) {
            return inv_span != 0.0 ? (v - low) * inv_span : 0.0;
        };

        std::vector<double> work(view.n);
        if (lab) {
            using SampleT = std::remove_cv_t<std::remove_pointer_t<decltype(raw)>>;
            double* p0_out = work.data();
            double* p1_out = p0_out + spatial_n;
            double* p2_out = p1_out + spatial_n;
#ifdef __wasm_simd128__
            const v128_t v_low = wasm_f64x2_splat(low);
            const v128_t v_inv_span = wasm_f64x2_splat(inv_span);
            const v128_t v_inv_comp = wasm_f64x2_splat(inv_comp);
            const v128_t v_zero = wasm_f64x2_splat(0.0);
            const v128_t v_one = wasm_f64x2_splat(1.0);
#endif
            for (std::size_t p = 0; p < spatial_n; p += 2) {
                const bool pair = p + 1 < spatial_n;
                const auto store_lab = [&](std::size_t i, double l, double a, double b) {
                    if (planar_lab) {
                        p0_out[i] = l * inv_comp;
                        p1_out[i] = a * inv_comp;
                        p2_out[i] = b * inv_comp;
                    } else {
                        work[3 * i] = l;
                        work[3 * i + 1] = a;
                        work[3 * i + 2] = b;
                    }
                };
#ifdef __wasm_simd128__
                if constexpr (std::is_same_v<SampleT, double>) {
                    if (pair) {
                        const double* s = raw + 3 * p;
                        const v128_t s0 = wasm_v128_load(s);
                        const v128_t s1 = wasm_v128_load(s + 2);
                        const v128_t s2 = wasm_v128_load(s + 4);
                        const v128_t vr_raw = wasm_i64x2_shuffle(s0, s1, 0, 3);
                        const v128_t vg_raw = wasm_i64x2_shuffle(s0, s2, 1, 2);
                        const v128_t vb_raw = wasm_i64x2_shuffle(s1, s2, 0, 3);
                        const v128_t vr = inv_span != 0.0
                            ? wasm_f64x2_mul(wasm_f64x2_sub(vr_raw, v_low), v_inv_span) : v_zero;
                        const v128_t vg = inv_span != 0.0
                            ? wasm_f64x2_mul(wasm_f64x2_sub(vg_raw, v_low), v_inv_span) : v_zero;
                        const v128_t vb = inv_span != 0.0
                            ? wasm_f64x2_mul(wasm_f64x2_sub(vb_raw, v_low), v_inv_span) : v_zero;
                        const v128_t ok = wasm_v128_and(
                            wasm_v128_and(wasm_v128_and(wasm_f64x2_ge(vr, v_zero), wasm_f64x2_le(vr, v_one)),
                                          wasm_v128_and(wasm_f64x2_ge(vg, v_zero), wasm_f64x2_le(vg, v_one))),
                            wasm_v128_and(wasm_f64x2_ge(vb, v_zero), wasm_f64x2_le(vb, v_one)));
                        if (wasm_i64x2_all_true(ok)) {
                            v128_t l, a, b;
                            srgb_to_lab_pair_f64x2(vr, vg, vb, l, a, b);
                            if (planar_lab) {
                                wasm_v128_store(p0_out + p, wasm_f64x2_mul(l, v_inv_comp));
                                wasm_v128_store(p1_out + p, wasm_f64x2_mul(a, v_inv_comp));
                                wasm_v128_store(p2_out + p, wasm_f64x2_mul(b, v_inv_comp));
                            } else {
                                double* d = work.data() + 3 * p;
                                wasm_v128_store(d, wasm_i64x2_shuffle(l, a, 0, 2));
                                wasm_v128_store(d + 2, wasm_i64x2_shuffle(b, l, 0, 3));
                                wasm_v128_store(d + 4, wasm_i64x2_shuffle(a, b, 1, 3));
                            }
                            continue;
                        }
                    }
                }
#endif
                double rgb[2][3]{};
                bool simd = true;
                for (std::size_t lane = 0; lane < 1 + static_cast<std::size_t>(pair); ++lane) {
                    for (std::size_t c = 0; c < 3; ++c) {
                        const double v = static_cast<double>(raw[3 * (p + lane) + c]) * scale;
                        const double normalized = normalize(v);
                        rgb[lane][c] = normalized;
                        simd = simd && v >= low && v <= high &&
                               normalized >= 0.0 && normalized <= 1.0;
                    }
                }
#ifdef __wasm_simd128__
                if (simd) {
                    v128_t l, a, b;
                    srgb_to_lab_pair_f64x2(
                        wasm_f64x2_make(rgb[0][0], rgb[1][0]),
                        wasm_f64x2_make(rgb[0][1], rgb[1][1]),
                        wasm_f64x2_make(rgb[0][2], rgb[1][2]), l, a, b);
                    if (planar_lab && pair) {
                        wasm_v128_store(p0_out + p, wasm_f64x2_mul(l, v_inv_comp));
                        wasm_v128_store(p1_out + p, wasm_f64x2_mul(a, v_inv_comp));
                        wasm_v128_store(p2_out + p, wasm_f64x2_mul(b, v_inv_comp));
                    } else {
                        store_lab(p, wasm_f64x2_extract_lane(l, 0),
                                  wasm_f64x2_extract_lane(a, 0), wasm_f64x2_extract_lane(b, 0));
                        if (pair) {
                            store_lab(p + 1, wasm_f64x2_extract_lane(l, 1),
                                      wasm_f64x2_extract_lane(a, 1), wasm_f64x2_extract_lane(b, 1));
                        }
                    }
                    continue;
                }
#endif
                double values[3];
                slic_rgb_to_lab_scalar(rgb[0], values);
                store_lab(p, values[0], values[1], values[2]);
                if (pair) {
                    slic_rgb_to_lab_scalar(rgb[1], values);
                    store_lab(p + 1, values[0], values[1], values[2]);
                }
            }
            if (planar_lab) return finish(work);
        } else if (inv_span != 0.0) {
            for (std::size_t i = 0; i < view.n; ++i) {
                work[i] = normalize(static_cast<double>(raw[i]) * scale);
            }
        }

        // Reuse the smoothing scratch as the planar feature buffer.
        std::vector<double> planar;
        if (any_sigma) {
            if (spatial_rank == 2 && (C == 1 || C == 3)) {
                const std::vector<double> wy = shape[0] > 1 && sigma_js[0] > 0.0
                    ? gaussian_weights_1d(sigma_js[0]) : std::vector<double>{};
                const std::vector<double> wx = shape[1] > 1 && sigma_js[1] > 0.0
                    ? gaussian_weights_1d(sigma_js[1]) : std::vector<double>{};
                if (!wy.empty() || !wx.empty()) {
                    planar.resize(work.size());
                    gaussian_2d_double_simd128(
                        work.data(), planar.data(), shape[0], shape[1], C,
                        wy, GaussianBorder::reflect, wx, GaussianBorder::reflect);
                }
            } else {
                std::vector<GaussianPass> passes;
                for (std::size_t ax = 0; ax < spatial_rank; ++ax) {
                    if (shape[ax] > 1 && sigma_js[ax] > 0.0) {
                        passes.push_back(GaussianPass{
                            ax, gaussian_weights_1d(sigma_js[ax]), GaussianBorder::reflect, 0.0});
                    }
                }
                if (!passes.empty()) {
                    planar.resize(work.size());
                    slimcv::gaussian_nd_into(work.data(), planar.data(), PixelType::float64,
                                              PixelType::float64, view.shape, passes, true);
                }
            }
            if (!planar.empty()) {
                if (C == 1)
                    work = std::move(planar);
                else
                    work.swap(planar);
            }
        }

        if (C == 1) {
            for (double& v : work) v *= inv_comp;
            return finish(work);
        }

        planar.resize(work.size());
        for (std::size_t i = 0; i < spatial_n; ++i) {
            for (std::size_t c = 0; c < C; ++c) {
                planar[c * spatial_n + i] = work[i * C + c] * inv_comp;
            }
        }
        return finish(planar);
    };

    switch (view.dtype) {
        case WasmDType::UInt8:
            prepare(view.as_typed<std::uint8_t>(), 1.0 / 255.0, true);
            break;
        case WasmDType::Float32:
            prepare(view.as_typed<float>(), 1.0, true);
            break;
        case WasmDType::Float64:
            prepare(view.as_typed<double>(), 1.0, true);
            break;
        default: {
            const auto raw = view_as_const<double>(view);
            prepare(raw.data(), 1.0, false);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// watershed
// ---------------------------------------------------------------------------

namespace watershed_fast_detail {

constexpr std::uint32_t seed_age = UINT32_C(0x80000000);
constexpr std::uint64_t sign_bit = UINT64_C(0x8000000000000000);

inline std::uint64_t order_key(double value) {
    if (value == 0.0) return sign_bit;
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & sign_bit) ? ~bits : (bits ^ sign_bit);
}

inline double value_from_key(std::uint64_t key) {
    const std::uint64_t bits = (key & sign_bit) ? (key ^ sign_bit) : ~key;
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct RadixItem {
    std::uint64_t priority;
    std::uint32_t age;
    std::uint32_t index;
};

struct Scratch {
    std::vector<double> elevations;
    std::vector<std::uint8_t> labels_bytes;
    std::vector<std::uint8_t> active;
    std::vector<std::uint32_t> seeds;
    std::vector<std::uint64_t> seed_keys;
    std::array<std::vector<std::uint32_t>, 256> flood_buckets;
    std::array<std::vector<RadixItem>, 65> radix_buckets;
};

inline Scratch& scratch_for_thread() {
    static thread_local Scratch scratch;
    return scratch;
}

struct ReleaseLargeScratch {
    Scratch& scratch;
    bool release;

    ~ReleaseLargeScratch() {
        if (release) scratch = Scratch{};
    }
};

struct FloodBuckets {
    std::array<std::vector<std::uint32_t>, 256>& buckets;
    std::bitset<256> pending_seeds;
    std::size_t current = 0;
    std::size_t head = 0;
    std::size_t count = 0;

    explicit FloodBuckets(std::array<std::vector<std::uint32_t>, 256>& storage)
        : buckets(storage) {
        for (auto& bucket : buckets) bucket.clear();
    }

    void push(double value, std::uint32_t age, std::uint32_t index) {
        const auto priority = static_cast<std::size_t>(value);
        buckets[priority].push_back(index);
        if (age == seed_age) pending_seeds.set(priority);
        ++count;
    }

    bool empty() const { return count == 0; }

    bool pop(double& value, std::uint32_t& index) {
        while (head == buckets[current].size()) {
            buckets[current].clear();
            head = 0;
            ++current;
        }
        if (pending_seeds.test(current)) {
            if (buckets[current].size() - head > 1) return false;
            pending_seeds.reset(current);
        }
        value = static_cast<double>(current);
        index = buckets[current][head++];
        --count;
        return true;
    }
};

struct RadixHeap {
    std::array<std::vector<RadixItem>, 65>& buckets;
    std::uint64_t non_empty_lo = 0;
    std::uint64_t last_min = 0;
    std::size_t head0 = 0;

    explicit RadixHeap(std::array<std::vector<RadixItem>, 65>& storage)
        : buckets(storage) {
        for (auto& bucket : buckets) bucket.clear();
    }

    void append(const RadixItem& item) {
        const std::uint64_t delta = item.priority ^ last_min;
        const unsigned b = delta == 0 ? 0u : 64u - static_cast<unsigned>(__builtin_clzll(delta));
        buckets[b].push_back(item);
        if (b < 64) non_empty_lo |= UINT64_C(1) << b;
    }

    void push(double value, std::uint32_t age, std::uint32_t index) {
        append({order_key(value), age, index});
    }

    bool empty() const {
        return head0 == buckets[0].size() &&
               (non_empty_lo & ~UINT64_C(1)) == 0 && buckets[64].empty();
    }

    bool pop(double& value, std::uint32_t& index) {
        if (head0 < buckets[0].size()) {
            const RadixItem& item = buckets[0][head0++];
            value = value_from_key(item.priority);
            index = item.index;
            return true;
        }

        buckets[0].clear();
        head0 = 0;
        non_empty_lo &= ~UINT64_C(1);
        const unsigned b = non_empty_lo
            ? static_cast<unsigned>(__builtin_ctzll(non_empty_lo)) : 64u;
        auto& bucket = buckets[b];
        std::size_t best_index = 0;
        for (std::size_t i = 1; i < bucket.size(); ++i) {
            const RadixItem& item = bucket[i];
            const RadixItem& best = bucket[best_index];
            if (item.priority < best.priority ||
                (item.priority == best.priority && item.age < best.age)) {
                best_index = i;
            }
        }
        const RadixItem best = bucket[best_index];
        if (b < 64) non_empty_lo &= ~(UINT64_C(1) << b);
        last_min = best.priority;
        for (std::size_t i = 0; i < bucket.size(); ++i) {
            if (i == best_index) continue;
            const RadixItem& item = bucket[i];
            if (item.priority == last_min && item.age == seed_age) return false;
            append(item);
        }
        bucket.clear();
        value = value_from_key(best.priority);
        index = best.index;
        return true;
    }
};

}  // namespace watershed_fast_detail

template <class T>
bool watershed_2d_fast(
    const double* image, const T* markers, const std::uint8_t* mask,
    std::size_t H, std::size_t W, T* output, bool boolean_markers
) {
    using namespace watershed_fast_detail;
    if (H == 0 || W == 0) return true;
    constexpr std::size_t padded_limit = 1u << 30;
    constexpr std::size_t count_limit = 0x80000000u - 2u;
    if (H > padded_limit - 2 || W > padded_limit - 2) return false;
    const std::size_t padded_W = W + 2;
    const std::size_t padded_H = H + 2;
    if (padded_H > padded_limit / padded_W || H > count_limit / W) return false;
    const std::size_t padded_count = padded_H * padded_W;
    if (padded_count > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
        padded_count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return false;
    }

    Scratch& scratch = scratch_for_thread();
    const ReleaseLargeScratch release{scratch, padded_count > (4u << 20)};
    auto& elevations = scratch.elevations;
    auto& labels_bytes = scratch.labels_bytes;
    auto& active = scratch.active;
    auto& seeds = scratch.seeds;
    auto& seed_keys = scratch.seed_keys;
    elevations.resize(padded_count);
    labels_bytes.assign(padded_count * sizeof(T), 0);
    active.assign(padded_count, 0);
    seeds.clear();
    seed_keys.clear();

    bool finite = true;
    bool byte_range = true;
    for (std::size_t y = 0; y < H; ++y) {
        const std::size_t src_row = y * W;
        const std::size_t dst_row = (y + 1) * padded_W + 1;
        for (std::size_t x = 0; x < W; ++x) {
            const std::size_t src = src_row + x;
            if (mask && !mask[src]) continue;
            const std::size_t dst = dst_row + x;
            const double v = image[src];
            elevations[dst] = v;
            finite = finite && std::isfinite(v);
            byte_range = byte_range && v >= 0.0 && v <= 255.0 && std::trunc(v) == v;
            const T marker = markers[src];
            if (marker == T{0}) {
                active[dst] = 1;
            } else {
                if (boolean_markers && marker != T{1}) return false;
                std::memcpy(labels_bytes.data() + dst * sizeof(T), &marker, sizeof(T));
                seeds.push_back(static_cast<std::uint32_t>(dst));
            }
        }
    }

    bool ordered = finite;
    if (ordered && byte_range) {
        std::bitset<256> seen;
        for (const std::uint32_t seed : seeds) {
            const auto v = static_cast<std::size_t>(elevations[seed]);
            if (seen.test(v)) {
                ordered = false;
                break;
            }
            seen.set(v);
        }
    } else if (ordered) {
        seed_keys.reserve(seeds.size());
        for (const std::uint32_t seed : seeds) seed_keys.push_back(order_key(elevations[seed]));
        std::sort(seed_keys.begin(), seed_keys.end());
        ordered = std::adjacent_find(seed_keys.begin(), seed_keys.end()) == seed_keys.end();
    }
    if (!ordered) return false;

    const std::uint32_t stride = static_cast<std::uint32_t>(padded_W);
    const auto flood = [&](auto& queue) {
        for (const std::uint32_t seed : seeds) queue.push(elevations[seed], seed_age, seed);
        std::uint32_t age = seed_age;
        while (!queue.empty()) {
            double cur_val;
            std::uint32_t index;
            if (!queue.pop(cur_val, index)) return false;
            const std::uint32_t neighbors[] = {index - stride, index - 1, index + 1, index + stride};
            unsigned bits = static_cast<unsigned>(active[neighbors[0]]) |
                            (static_cast<unsigned>(active[neighbors[1]]) << 1) |
                            (static_cast<unsigned>(active[neighbors[2]]) << 2) |
                            (static_cast<unsigned>(active[neighbors[3]]) << 3);
            const auto* label = labels_bytes.data() + static_cast<std::size_t>(index) * sizeof(T);
            while (bits) {
                const std::uint32_t next = neighbors[__builtin_ctz(bits)];
                bits &= bits - 1;
                std::memcpy(labels_bytes.data() + static_cast<std::size_t>(next) * sizeof(T),
                            label, sizeof(T));
                active[next] = 0;
                const double elevation = elevations[next];
                const double value = elevation < cur_val ? cur_val : elevation;
                queue.push(value, ++age, next);
            }
        }
        return true;
    };

    if (byte_range) {
        FloodBuckets queue(scratch.flood_buckets);
        if (!flood(queue)) return false;
    } else {
        RadixHeap queue(scratch.radix_buckets);
        if (!flood(queue)) return false;
    }

    for (std::size_t y = 0; y < H; ++y) {
        const std::size_t row = (y + 1) * padded_W + 1;
        std::memcpy(output + y * W, labels_bytes.data() + row * sizeof(T), W * sizeof(T));
    }
    return true;
}

WasmArray watershed_wasm(
    std::uintptr_t iptr, int idt, const std::vector<double>& ishape_js,
    std::uintptr_t lptr, int ldt, const std::vector<double>& lshape_js,
    double markers_count_if_null,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js,
    int connectivity,
    std::uintptr_t cptr, int cdt, const std::vector<double>& cshape_js,
    bool has_offset, const std::vector<double>& offset_js,
    double compactness, bool watershed_line) {
    auto iview = WasmInputView::from_wasm_heap(iptr, idt, ishape_js);
    const std::size_t rank = iview.shape.size();
    if (rank == 0) throw std::invalid_argument("watershed requires positive-rank image");
    const auto img_f64 = view_as_const<double>(iview);

    std::vector<std::uint8_t> mask_buf;
    const std::uint8_t* mask_ptr = nullptr;
    if (mptr != 0) {
        auto mview = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mview.shape != iview.shape) throw std::invalid_argument("mask shape must match image shape");
        if (mview.dtype == WasmDType::Bool) {
            mask_ptr = mview.as_typed<std::uint8_t>();
        } else {
            const auto mv = view_as_const<std::uint8_t>(mview);
            mask_buf.resize(mview.n);
            for (std::size_t i = 0; i < mview.n; ++i) mask_buf[i] = mv[i] ? 1 : 0;
            mask_ptr = mask_buf.data();
        }
    }

    // Build neighborhood if custom connectivity/offset is given
    WatershedNeighborhood custom_nb;
    const WatershedNeighborhood* nb_ptr = nullptr;
    if (cptr != 0 || has_offset || connectivity > 1) {
        std::vector<std::size_t> fshape(rank, 3);
        std::vector<std::uint8_t> footprint;
        if (cptr != 0) {
            auto cview = WasmInputView::from_wasm_heap(cptr, cdt, cshape_js);
            if (cview.shape.size() != rank) throw std::invalid_argument("connectivity footprint ndim mismatch");
            fshape = cview.shape;
            const auto fv = view_as_const<std::uint8_t>(cview);
            footprint.resize(cview.n);
            for (std::size_t i = 0; i < cview.n; ++i) footprint[i] = fv[i] ? 1 : 0;
        } else {
            const int conn = std::max(1, std::min(static_cast<int>(rank), connectivity));
            std::size_t fn = 1;
            for (std::size_t d = 0; d < rank; ++d) fn *= 3;
            footprint.resize(fn);
            for (std::size_t idx = 0; idx < fn; ++idx) {
                std::size_t rem = idx;
                int dist = 0;
                for (std::size_t d = 0; d < rank; ++d) {
                    const int c = static_cast<int>(rem % 3) - 1;
                    rem /= 3;
                    dist += std::abs(c);
                }
                footprint[idx] = (dist <= conn) ? 1 : 0;
            }
        }

        std::vector<std::size_t> center(rank);
        for (std::size_t d = 0; d < rank; ++d) {
            center[d] = has_offset ? static_cast<std::size_t>(offset_js[d]) : (fshape[d] / 2);
        }
        custom_nb.padding = center;
        std::vector<std::size_t> padded_shape(rank);
        for (std::size_t d = 0; d < rank; ++d) padded_shape[d] = iview.shape[d] + 2 * center[d];
        std::vector<std::ptrdiff_t> pad_strides(rank, 1);
        for (std::size_t d = rank; d-- > 0;) {
            if (d + 1 < rank) pad_strides[d] = pad_strides[d + 1] * static_cast<std::ptrdiff_t>(padded_shape[d + 1]);
        }

        const std::size_t fn = footprint.size();
        std::vector<std::size_t> f_strides(rank, 1);
        for (std::size_t d = rank; d-- > 0;) {
            if (d + 1 < rank) f_strides[d] = f_strides[d + 1] * fshape[d + 1];
        }
        for (std::size_t idx = 0; idx < fn; ++idx) {
            if (!footprint[idx]) continue;
            std::size_t rem = idx;
            std::ptrdiff_t off = 0;
            bool is_center = true;
            for (std::size_t d = 0; d < rank; ++d) {
                const std::size_t coord = rem / f_strides[d];
                rem %= f_strides[d];
                if (coord != center[d]) is_center = false;
                off += (static_cast<std::ptrdiff_t>(coord) - static_cast<std::ptrdiff_t>(center[d])) * pad_strides[d];
            }
            if (!is_center) custom_nb.offsets.push_back(off);
        }
        nb_ptr = &custom_nb;
    }

    const bool use_fast = rank == 2 && !nb_ptr && compactness == 0.0 && !watershed_line;
    const auto run = [&](const auto* markers, auto* dst, bool boolean_markers) {
        if (use_fast && watershed_2d_fast(img_f64.data(), markers, mask_ptr,
                                          iview.shape[0], iview.shape[1], dst, boolean_markers)) {
            return;
        }
        slimcv::watershed_into(img_f64.data(), markers, mask_ptr, iview.n,
                                  iview.shape.data(), rank, compactness, watershed_line,
                                  dst, nb_ptr, boolean_markers);
    };

    if (lptr != 0) {
        auto lview = WasmInputView::from_wasm_heap(lptr, ldt, lshape_js);
        if (lview.shape != iview.shape) throw std::invalid_argument("markers shape must match image shape");
        WasmArray out(lview.dtype, iview.shape);
        switch (lview.dtype) {
            case WasmDType::Bool:
            case WasmDType::UInt8:
                run(lview.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(),
                    lview.dtype == WasmDType::Bool);
                break;
            case WasmDType::Int8:
                run(lview.as_typed<std::int8_t>(), out.mut_ptr<std::int8_t>(), false);
                break;
            case WasmDType::UInt16:
                run(lview.as_typed<std::uint16_t>(), out.mut_ptr<std::uint16_t>(), false);
                break;
            case WasmDType::Int16:
                run(lview.as_typed<std::int16_t>(), out.mut_ptr<std::int16_t>(), false);
                break;
            case WasmDType::UInt32:
                run(lview.as_typed<std::uint32_t>(), out.mut_ptr<std::uint32_t>(), false);
                break;
            case WasmDType::Int32:
                run(lview.as_typed<std::int32_t>(), out.mut_ptr<std::int32_t>(), false);
                break;
            case WasmDType::UInt64:
                run(lview.as_typed<std::uint64_t>(), out.mut_ptr<std::uint64_t>(), false);
                break;
            case WasmDType::Int64:
                run(lview.as_typed<std::int64_t>(), out.mut_ptr<std::int64_t>(), false);
                break;
            default:
                throw std::invalid_argument("watershed markers must be integer or bool");
        }
        return out;
    }

    if (iview.n == 0) return WasmArray::create<std::int32_t>(iview.shape);

    // Generate markers automatically: either regular_seeds if markers_count > 0, or local minima
    std::vector<std::int32_t> auto_markers(iview.n, 0);
    if (markers_count_if_null > 0.0) {
        std::size_t sel_count = iview.n;
        if (mask_ptr) {
            sel_count = 0;
            for (std::size_t i = 0; i < iview.n; ++i) sel_count += (mask_ptr[i] != 0);
        }
        const double frac = sel_count ? (static_cast<double>(sel_count) / static_cast<double>(iview.n)) : 1.0;
        const double target_n = std::max(1.0, std::floor(markers_count_if_null / frac));
        const double step_f = std::pow(static_cast<double>(iview.n) / target_n, 1.0 / static_cast<double>(rank));
        const std::size_t step = std::max<std::size_t>(1, static_cast<std::size_t>(std::round(step_f)));

        std::vector<detail::RegularSeedsAxis> axes(rank);
        std::size_t stride = 1;
        std::size_t sel = 1;
        for (std::size_t d = rank; d-- > 0;) {
            const std::size_t dim = iview.shape[d];
            const std::size_t cnt = (dim + step - 1) / step;
            const std::size_t start = (dim - (cnt - 1) * step) / 2;
            axes[d] = detail::RegularSeedsAxis{start, step, cnt, stride};
            stride *= dim;
            sel *= cnt;
        }
        const detail::RegularSeedsGrid grid{axes.data(), rank, sel, iview.n};
        detail::regular_seeds_into(grid, auto_markers.data(), detail::RegularSeedsType::i32,
                                   slimcv::get_num_threads());
        if (mask_ptr) {
            for (std::size_t i = 0; i < iview.n; ++i) {
                if (!mask_ptr[i]) auto_markers[i] = 0;
            }
        }
    } else {
        // Local minima + connected component labeling
        std::vector<std::uint8_t> minima(iview.n, 0);
        if (rank == 2 && is_integer_dtype(iview.dtype) && connectivity <= 2 && cptr == 0) {
            const auto i64 = view_as_const<std::int64_t>(iview);
            slimcv::local_extrema_2d_into(
                i64.data(), iview.n, iview.shape[0], iview.shape[1],
                LocalExtremaKind::minima,
                connectivity == 2 ? LocalExtremaNeighbors::eight : LocalExtremaNeighbors::four,
                true, minima.data(), iview.n, iview.shape[1]);
        } else {
            // General ND local minima (including plateaus via flat check / strict neighbors)
            std::vector<std::size_t> strides(rank, 1);
            for (std::size_t d = rank; d-- > 0;) {
                if (d + 1 < rank) strides[d] = strides[d + 1] * iview.shape[d + 1];
            }
            const int conn = std::max(1, std::min(static_cast<int>(rank), connectivity));
            std::size_t nb_total = 1;
            for (std::size_t d = 0; d < rank; ++d) nb_total *= 3;
            std::vector<std::vector<std::ptrdiff_t>> nboffs;
            for (std::size_t ni = 0; ni < nb_total; ++ni) {
                std::size_t rem = ni;
                int dist = 0;
                std::vector<std::ptrdiff_t> off(rank);
                for (std::size_t d = 0; d < rank; ++d) {
                    const int c = static_cast<int>(rem % 3) - 1;
                    rem /= 3;
                    dist += std::abs(c);
                    off[d] = c;
                }
                if (dist > 0 && dist <= conn) nboffs.push_back(std::move(off));
            }
            for (std::size_t idx = 0; idx < iview.n; ++idx) {
                if (mask_ptr && !mask_ptr[idx]) continue;
                std::size_t rem = idx;
                std::vector<std::ptrdiff_t> coord(rank);
                for (std::size_t d = 0; d < rank; ++d) {
                    coord[d] = static_cast<std::ptrdiff_t>(rem / strides[d]);
                    rem %= strides[d];
                }
                const double val = img_f64[idx];
                bool is_min = true;
                for (const auto& off : nboffs) {
                    std::size_t nidx = 0;
                    bool inside = true;
                    for (std::size_t d = 0; d < rank; ++d) {
                        const std::ptrdiff_t nc = coord[d] + off[d];
                        if (nc < 0 || nc >= static_cast<std::ptrdiff_t>(iview.shape[d])) {
                            inside = false;
                            break;
                        }
                        nidx += static_cast<std::size_t>(nc) * strides[d];
                    }
                    if (inside && img_f64[nidx] < val) {
                        is_min = false;
                        break;
                    }
                }
                if (is_min) minima[idx] = 1;
            }
        }
        if (mask_ptr) {
            for (std::size_t i = 0; i < iview.n; ++i) {
                if (!mask_ptr[i]) minima[i] = 0;
            }
        }
        if (rank <= 3) {
            const int conn = std::max(1, std::min(static_cast<int>(rank), connectivity));
            slimcv::components_label_bool_into(minima.data(), auto_markers.data(), false,
                                                  iview.shape, 0, conn);
        } else {
            std::int32_t next_lbl = 1;
            for (std::size_t i = 0; i < iview.n; ++i) {
                if (minima[i]) auto_markers[i] = next_lbl++;
            }
        }
    }

    WasmArray out = WasmArray::create<std::int32_t>(iview.shape);
    run(auto_markers.data(), out.mut_ptr<std::int32_t>(), false);
    return out;
}

} // namespace slimcv::wasm::segmentation

EMSCRIPTEN_BINDINGS(slimcv_segmentation) {
    using namespace emscripten;
    using namespace slimcv::wasm::segmentation;

    value_object<ChanVeseResultBox>("segmentation_ChanVeseResult")
        .field("segmentation", &ChanVeseResultBox::segmentation)
        .field("levelSet", &ChanVeseResultBox::level_set)
        .field("energies", &ChanVeseResultBox::energies);

    value_object<RelabelResultBox>("segmentation_RelabelResult")
        .field("relabeled", &RelabelResultBox::relabeled)
        .field("oldKeys", &RelabelResultBox::old_keys)
        .field("newValues", &RelabelResultBox::new_values);

    value_object<RandomWalkerResultBox>("segmentation_RandomWalkerResult")
        .field("output", &RandomWalkerResultBox::output)
        .field("convergenceWarning", &RandomWalkerResultBox::convergence_warning)
        .field("probabilityWarning", &RandomWalkerResultBox::probability_warning);

    value_object<JoinDivmodResultBox>("segmentation_JoinDivmodResult")
        .field("quotient", &JoinDivmodResultBox::quotient)
        .field("remainder", &JoinDivmodResultBox::remainder);

    function("segmentation_active_contour", &active_contour_wasm);
    function("segmentation_checkerboard_level_set", &checkerboard_level_set_wasm);
    function("segmentation_disk_level_set", &disk_level_set_wasm);
    function("segmentation_chan_vese", &chan_vese_wasm);
    function("segmentation_clear_border", &clear_border_wasm);
    function("segmentation_expand_labels", &expand_labels_wasm);
    function("segmentation_felzenszwalb", &felzenszwalb_wasm);
    function("segmentation_find_boundaries", &find_boundaries_wasm);
    function("segmentation_flood", &flood_wasm);
    function("segmentation_inverse_gaussian_gradient", &inverse_gaussian_gradient_wasm);
    function("segmentation_morphological_chan_vese", &morphological_chan_vese_wasm);
    function("segmentation_morphological_geodesic_active_contour", &morphological_geodesic_active_contour_wasm);
    function("segmentation_relabel_sequential", &relabel_sequential_wasm);
    function("segmentation_array_max_u64", &array_max_u64_wasm);
    function("segmentation_join_encode", &join_encode_wasm);
    function("segmentation_join_divmod", &join_divmod_wasm);
    function("segmentation_mark_boundaries", &mark_boundaries_wasm);
    function("segmentation_quickshift", &quickshift_wasm);
    function("segmentation_random_walker", &random_walker_wasm);
    function("segmentation_slic", &slic_wasm);
    function("segmentation_watershed", &watershed_wasm);
}
