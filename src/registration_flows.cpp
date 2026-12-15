#include "slimcv/registration_flows.hpp"

#include "execution.hpp"
#include "resample_detail.hpp"
#include "slimcv/adaptive.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(SLIMCV_AVX2) && (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SLIMCV_FLOW_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4752)
#define FLOW_AVX2 __declspec(noinline)
#else
#define FLOW_AVX2 __attribute__((target("avx2"), noinline))
#endif
#endif

namespace slimcv {
namespace detail {
template<class T>
void gaussian_nd_with_workspace(const T*, T*, T*, const std::vector<std::size_t>&,
                                const std::vector<GaussianPass>&);
}

namespace {

template<class T>
constexpr auto pixel_type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;

struct Shape {
    std::size_t height, width;

    std::size_t count() const { return height * width; }
    std::vector<std::size_t> axes() const { return {height, width}; }
};

template<class T>
void check_buffers(const T* reference, const T* moving, const T* flow, Shape shape) {
    if (!reference || !moving || !flow || shape.height < 2 || shape.width < 2)
        throw std::invalid_argument("optical flow requires nonnull images with both axes at least 2");
    constexpr auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / (2 * sizeof(T));
    if (shape.height > limit / shape.width)
        throw std::overflow_error("optical flow dimensions overflow");
}

std::vector<GaussianPass> gaussian_passes(double sigma, GaussianBorder border) {
    const auto radius = static_cast<std::ptrdiff_t>(4 * sigma + 0.5);
    const auto coefficient = -0.5 / (sigma * sigma);
    std::vector<double> weights(2 * radius + 1);
    for (auto x = -radius; x <= radius; ++x) {
        const auto distance = double(x);
        weights[x + radius] = std::exp(coefficient * (distance * distance));
    }
    const auto sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    for (auto& weight : weights) weight /= sum;
    return {{0, weights, border}, {1, std::move(weights), border}};
}

template<class T>
void prefilter_flow(const T* input, T* output, Shape shape) {
    const auto axes = shape.axes();
    const std::vector<std::size_t> window{3, 3};
    const std::vector<GaussianBorder> borders(2, GaussianBorder::reflect);
    for (std::size_t component = 0; component < 2; ++component) {
        const auto offset = component * shape.count();
        adaptive_filter_into(input + offset, output + offset, pixel_type<T>, axes,
                             window, borders, AdaptiveMethod::median);
    }
}

struct LinearPoint {
    std::size_t lo, hi;
    double low_weight, high_weight;
};

LinearPoint edge_point(double coordinate, std::size_t last) {
    if (coordinate >= 0 && coordinate < double(last)) {
        const auto base = static_cast<std::size_t>(coordinate);
        const double low = 1 - (coordinate - double(base));
        return {base, base + 1, low, 1 - low};
    }
    // Extend the two taps independently to preserve interpolation arithmetic
    // for fractional coordinates outside of the image.
    double integral;
    const auto fraction = std::modf(coordinate, &integral);
    const double low_weight = 1 - (fraction < 0 ? fraction + 1 : fraction);
    const double high_weight = 1 - low_weight;
    if (coordinate < 0) return {0, 0, low_weight, high_weight};
    return {last, last, low_weight, high_weight};
}

template<class T>
void warp(const T* image, const T* flow, T* output, Shape shape,
          const std::pair<T, T>& range, int workers) {
    const auto count = shape.count();
    detail::partition(shape.height, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) {
            const auto* vertical = flow + y * shape.width;
            const auto* horizontal = vertical + count;
            auto* row = output + y * shape.width;
            const auto row_coordinate = T(y);
            for (std::size_t x = 0; x < shape.width; ++x) {
                const auto dy = double(row_coordinate + vertical[x]);
                const auto dx = double(T(x) + horizontal[x]);
                if (!std::isfinite(dy) || !std::isfinite(dx)) {
                    row[x] = std::numeric_limits<T>::quiet_NaN();
                    continue;
                }
                const auto v = edge_point(dy, shape.height - 1);
                const auto u = edge_point(dx, shape.width - 1);
                const auto* top = image + v.lo * shape.width;
                const auto* bottom = image + v.hi * shape.width;
                double value = 0;
                value += double(top[u.lo]) * v.low_weight * u.low_weight;
                value += double(top[u.hi]) * v.low_weight * u.high_weight;
                value += double(bottom[u.lo]) * v.high_weight * u.low_weight;
                value += double(bottom[u.hi]) * v.high_weight * u.high_weight;
                row[x] = std::clamp(T(value), range.first, range.second);
            }
        }
    });
}

template<class T, class Store>
void gradient_row(const T* image, Shape shape, std::size_t y, const Store& store) {
    const auto* upper = image + (y ? y - 1 : y) * shape.width;
    const auto* lower = image + (y + 1 < shape.height ? y + 1 : y) * shape.width;
    const auto* row = image + y * shape.width;
    const auto factor = y && y + 1 < shape.height ? T(0.5) : T(1);
    const auto base = y * shape.width;
    const auto last = shape.width - 1;
    store(base, (lower[0] - upper[0]) * factor, row[1] - row[0]);
    for (std::size_t x = 1; x < last; ++x)
        store(base + x, (lower[x] - upper[x]) * factor, (row[x + 1] - row[x - 1]) * T(0.5));
    store(base + last, (lower[last] - upper[last]) * factor, row[last] - row[last - 1]);
}

template<class T, class Store>
void gradients(const T* image, Shape shape, int workers, const Store& store) {
    detail::partition(shape.height, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) gradient_row(image, shape, y, store);
    });
}

template<class T>
bool solve_local_system(T a, T b, T d, T rhs_y, T rhs_x, T& y, T& x) {
    // NumPy uses double-precision LAPACK for both supported result dtypes.
    const bool swap = std::abs(b) > std::abs(a);
    const double pivot = swap ? b : a;
    if (pivot == 0) {
        y = x = 0;
        return true;
    }
    const double upper = swap ? d : b;
    const double lower = swap ? a : b;
    const double factor = lower / pivot;
    const double diagonal = (swap ? double(b) : double(d)) - factor * upper;
    const double determinant = std::abs(pivot * diagonal);
    if (T(determinant) < T(1e-14)) {
        y = x = 0;
        return true;
    }
    if (!std::isfinite(determinant)) {
        y = x = 0;
        return std::isfinite(a) && std::isfinite(b) && std::isfinite(d);
    }
    const double first = swap ? rhs_x : rhs_y;
    const double second = swap ? rhs_y : rhs_x;
    const double solved_x = (second - factor * first) / diagonal;
    x = T(solved_x);
    y = T((first - upper * solved_x) / pivot);
    if (!std::isfinite(y) || !std::isfinite(x)) {
        y = x = 0;
        return std::isfinite(a) && std::isfinite(b) && std::isfinite(d) &&
               std::isfinite(rhs_y) && std::isfinite(rhs_x);
    }
    return true;
}

template<class T>
struct IlkScratch {
    std::vector<T> warped, median, unfiltered, filtered, gaussian_workspace;
    std::vector<T> tensor_ring, vertical_row;
    std::vector<T> tensor_all, vertical_all;
    std::vector<double> vertical_sums;
    std::vector<std::size_t> rows, columns, tensor_rows;
};

void mirror_indices(std::vector<std::size_t>& indices, std::size_t length, int radius) {
    indices.resize(length + 2 * std::size_t(radius));
    const auto period = 2 * (length - 1);
    const auto shift = std::size_t(radius) % period;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto x = (i + period - shift) % period;
        indices[i] = x < length ? x : period - x;
    }
}

#ifdef SLIMCV_FLOW_AVX2
FLOW_AVX2 std::size_t ilk_vertical_init_float(const float* row, double* sums, std::size_t terms) {
    std::size_t c = 0;
    for (; c + 8 <= terms; c += 8) {
        const __m256 v = _mm256_loadu_ps(row + c);
        const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        _mm256_storeu_pd(sums + c, _mm256_add_pd(_mm256_loadu_pd(sums + c), lo));
        _mm256_storeu_pd(sums + c + 4, _mm256_add_pd(_mm256_loadu_pd(sums + c + 4), hi));
    }
    return c;
}

FLOW_AVX2 std::size_t ilk_vertical_init_double(const double* row, double* sums, std::size_t terms) {
    std::size_t c = 0;
    for (; c + 4 <= terms; c += 4) {
        const __m256d v = _mm256_loadu_pd(row + c);
        _mm256_storeu_pd(sums + c, _mm256_add_pd(_mm256_loadu_pd(sums + c), v));
    }
    return c;
}

FLOW_AVX2 std::size_t ilk_vertical_step_float(const float* head, const float* tail, double* sums,
                                              float* out, std::size_t terms, double divisor) {
    const __m256d div = _mm256_set1_pd(divisor);
    std::size_t c = 0;
    for (; c + 8 <= terms; c += 8) {
        const __m256 vh = _mm256_loadu_ps(head + c);
        const __m256 vt = _mm256_loadu_ps(tail + c);
        const __m256d dh_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vh));
        const __m256d dh_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vh, 1));
        const __m256d dt_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vt));
        const __m256d dt_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vt, 1));
        const __m256d s_lo = _mm256_add_pd(_mm256_loadu_pd(sums + c), _mm256_sub_pd(dh_lo, dt_lo));
        const __m256d s_hi = _mm256_add_pd(_mm256_loadu_pd(sums + c + 4), _mm256_sub_pd(dh_hi, dt_hi));
        _mm256_storeu_pd(sums + c, s_lo);
        _mm256_storeu_pd(sums + c + 4, s_hi);
        const __m128 out_lo = _mm256_cvtpd_ps(_mm256_div_pd(s_lo, div));
        const __m128 out_hi = _mm256_cvtpd_ps(_mm256_div_pd(s_hi, div));
        _mm256_storeu_ps(out + c, _mm256_set_m128(out_hi, out_lo));
    }
    return c;
}

FLOW_AVX2 std::size_t ilk_vertical_step_double(const double* head, const double* tail, double* sums,
                                               double* out, std::size_t terms, double divisor) {
    const __m256d div = _mm256_set1_pd(divisor);
    std::size_t c = 0;
    for (; c + 4 <= terms; c += 4) {
        const __m256d s = _mm256_add_pd(_mm256_loadu_pd(sums + c),
                                        _mm256_sub_pd(_mm256_loadu_pd(head + c), _mm256_loadu_pd(tail + c)));
        _mm256_storeu_pd(sums + c, s);
        _mm256_storeu_pd(out + c, _mm256_div_pd(s, div));
    }
    return c;
}

FLOW_AVX2 std::size_t ilk_vertical_div_float(const double* sums, float* out, std::size_t terms, double divisor) {
    const __m256d div = _mm256_set1_pd(divisor);
    std::size_t c = 0;
    for (; c + 8 <= terms; c += 8) {
        const __m128 out_lo = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(sums + c), div));
        const __m128 out_hi = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(sums + c + 4), div));
        _mm256_storeu_ps(out + c, _mm256_set_m128(out_hi, out_lo));
    }
    return c;
}

FLOW_AVX2 std::size_t ilk_vertical_div_double(const double* sums, double* out, std::size_t terms, double divisor) {
    const __m256d div = _mm256_set1_pd(divisor);
    std::size_t c = 0;
    for (; c + 4 <= terms; c += 4)
        _mm256_storeu_pd(out + c, _mm256_div_pd(_mm256_loadu_pd(sums + c), div));
    return c;
}
#endif

template<class T>
void ilk_vertical_init(const T* row, double* sums, std::size_t terms, [[maybe_unused]] bool vectorized) {
    std::size_t c = 0;
#ifdef SLIMCV_FLOW_AVX2
    if (vectorized) {
        if constexpr (std::is_same_v<T, float>) c = ilk_vertical_init_float(row, sums, terms);
        else c = ilk_vertical_init_double(row, sums, terms);
    }
#endif
    for (; c < terms; ++c) sums[c] += double(row[c]);
}

template<class T>
void ilk_vertical_div(const double* sums, T* out, std::size_t terms, double divisor,
                      [[maybe_unused]] bool vectorized) {
    std::size_t c = 0;
#ifdef SLIMCV_FLOW_AVX2
    if (vectorized) {
        if constexpr (std::is_same_v<T, float>) c = ilk_vertical_div_float(sums, out, terms, divisor);
        else c = ilk_vertical_div_double(sums, out, terms, divisor);
    }
#endif
    for (; c < terms; ++c) out[c] = T(sums[c] / divisor);
}

template<class T>
void ilk_vertical_step(const T* head, const T* tail, double* sums, T* out, std::size_t terms,
                       double divisor, [[maybe_unused]] bool vectorized) {
    std::size_t c = 0;
#ifdef SLIMCV_FLOW_AVX2
    if (vectorized) {
        if constexpr (std::is_same_v<T, float>)
            c = ilk_vertical_step_float(head, tail, sums, out, terms, divisor);
        else
            c = ilk_vertical_step_double(head, tail, sums, out, terms, divisor);
    }
#endif
    for (; c < terms; ++c) {
        sums[c] += double(head[c]) - double(tail[c]);
        out[c] = T(sums[c] / divisor);
    }
}

template<class T>
bool solve_row_horizontal(const T* vertical, const std::size_t* columns, std::size_t width,
                          std::size_t window, double divisor, T* flow_y, T* flow_x) {
    std::array<double, 5> total{};
    for (std::size_t k = 0; k < window; ++k) {
        const auto* col = vertical + 5 * columns[k];
        for (std::size_t c = 0; c < 5; ++c) total[c] += col[c];
    }
    for (std::size_t x = 0; x < width; ++x) {
        if (x) {
            const auto* head = vertical + 5 * columns[x + window - 1];
            const auto* tail = vertical + 5 * columns[x - 1];
            for (std::size_t c = 0; c < 5; ++c) total[c] += double(head[c]) - double(tail[c]);
        }
        if (!solve_local_system(T(total[0] / divisor), T(total[1] / divisor),
                                T(total[2] / divisor), T(total[3] / divisor),
                                T(total[4] / divisor), flow_y[x], flow_x[x]))
            return false;
    }
    return true;
}

template<class T>
bool mean_tensor_solve(const T* reference, const T* current, const T* warped,
                       T* flow, Shape shape, int radius, int workers, IlkScratch<T>& scratch) {
    const auto count = shape.count();
    const auto window = 2 * std::size_t(radius) + 1;
    const auto terms = 5 * shape.width;
    const double divisor = double(window);
    const bool vectorized = has_avx2();

    if (workers <= 1) {
        const auto capacity = std::min(shape.height, window + 1);
        auto& sums = scratch.vertical_sums;
        auto& vertical = scratch.vertical_row;
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(scratch.tensor_rows.begin(), scratch.tensor_rows.end(), shape.height);

        const auto row_at = [&](std::size_t k) {
            const auto y = scratch.rows[k], slot = y % capacity;
            auto* data = scratch.tensor_ring.data() + slot * terms;
            if (scratch.tensor_rows[slot] != y) {
                const auto base = y * shape.width;
                gradient_row(warped, shape, y, [&](std::size_t i, T dy, T dx) {
                    const T residual = ((dy * current[i] + dx * current[count + i]) + reference[i]) - warped[i];
                    auto* tensor = data + 5 * (i - base);
                    tensor[0] = dy * dy;
                    tensor[1] = dy * dx;
                    tensor[2] = dx * dx;
                    tensor[3] = dy * residual;
                    tensor[4] = dx * residual;
                });
                scratch.tensor_rows[slot] = y;
            }
            return data;
        };

        for (std::size_t k = 0; k < window; ++k)
            ilk_vertical_init(row_at(k), sums.data(), terms, vectorized);
        ilk_vertical_div(sums.data(), vertical.data(), terms, divisor, vectorized);
        for (std::size_t y = 0; y < shape.height; ++y) {
            if (y) {
                const auto* tail = row_at(y - 1);
                const auto* head = row_at(y + window - 1);
                ilk_vertical_step(head, tail, sums.data(), vertical.data(), terms, divisor, vectorized);
            }
            const auto base = y * shape.width;
            if (!solve_row_horizontal(vertical.data(), scratch.columns.data(), shape.width, window,
                                      divisor, flow + base, flow + count + base))
                return false;
        }
        return true;
    }

    auto* tensor = scratch.tensor_all.data();
    auto* vertical = scratch.vertical_all.data();

    // Pass 1: compute the 5-term structure tensor per row in parallel.
    detail::partition(shape.height, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) {
            const auto base = y * shape.width;
            auto* row_tensor = tensor + y * terms;
            gradient_row(warped, shape, y, [&](std::size_t i, T dy, T dx) {
                const T residual = ((dy * current[i] + dx * current[count + i]) + reference[i]) - warped[i];
                auto* out = row_tensor + 5 * (i - base);
                out[0] = dy * dy;
                out[1] = dy * dx;
                out[2] = dx * dx;
                out[3] = dy * residual;
                out[4] = dx * residual;
            });
        }
    });

    // Pass 2: separable vertical box filter parallelized across column blocks.
    // Every column executes the exact sequential recurrence for bit-exact parity.
    constexpr std::size_t col_block = 64;
    const auto num_blocks = (terms + col_block - 1) / col_block;
    detail::partition(num_blocks, workers, [&](auto b_begin, auto b_end, auto) {
        std::array<double, col_block> sums{};
        for (auto blk = b_begin; blk < b_end; ++blk) {
            const auto c0 = blk * col_block;
            const auto len = std::min(col_block, terms - c0);
            std::fill_n(sums.data(), len, 0.0);
            for (std::size_t k = 0; k < window; ++k)
                ilk_vertical_init(tensor + scratch.rows[k] * terms + c0, sums.data(), len, vectorized);
            ilk_vertical_div(sums.data(), vertical + c0, len, divisor, vectorized);
            for (std::size_t y = 1; y < shape.height; ++y) {
                const auto* tail = tensor + scratch.rows[y - 1] * terms + c0;
                const auto* head = tensor + scratch.rows[y + window - 1] * terms + c0;
                ilk_vertical_step(head, tail, sums.data(), vertical + y * terms + c0, len, divisor, vectorized);
            }
        }
    });

    // Pass 3: horizontal box filter and per-pixel 2x2 solve per row in parallel.
    std::atomic<bool> stable{true};
    detail::partition(shape.height, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) {
            const auto base = y * shape.width;
            if (!solve_row_horizontal(vertical + y * terms, scratch.columns.data(), shape.width,
                                      window, divisor, flow + base, flow + count + base)) {
                stable.store(false, std::memory_order_relaxed);
                return;
            }
        }
    });
    return stable.load(std::memory_order_relaxed);
}

template<class T>
bool solve_ilk(const T* reference, const T* moving, T* flow, Shape shape, int workers,
               int radius, int num_warp, bool gaussian, bool prefilter,
               const std::vector<GaussianPass>& passes, IlkScratch<T>& scratch) {
    if (!num_warp) return true;
    const auto count = shape.count();
    const auto axes = shape.axes();
    const auto extrema = std::minmax_element(moving, moving + count);
    const auto range = std::make_pair(*extrema.first, *extrema.second);
    auto* warped = scratch.warped.data();
    auto* unfiltered = scratch.unfiltered.data();
    auto* filtered = scratch.filtered.data();
    if (!gaussian && radius) {
        mirror_indices(scratch.rows, shape.height, radius);
        mirror_indices(scratch.columns, shape.width, radius);
        const auto terms = 5 * shape.width;
        if (workers > 1) {
            if (count > scratch.tensor_all.max_size() / 5) throw std::bad_alloc();
            scratch.tensor_all.resize(5 * count);
            scratch.vertical_all.resize(5 * count);
        } else {
            const auto capacity = std::min(shape.height, 2 * std::size_t(radius) + 2);
            if (capacity > scratch.tensor_ring.max_size() / terms) throw std::bad_alloc();
            scratch.tensor_ring.resize(capacity * terms);
            scratch.tensor_rows.resize(capacity);
            scratch.vertical_row.resize(terms);
            scratch.vertical_sums.resize(terms);
        }
    }

    for (int step = 0; step < num_warp; ++step) {
        const auto* current = flow;
        if (prefilter) {
            prefilter_flow(flow, scratch.median.data(), shape);
            current = scratch.median.data();
        }
        warp(moving, current, warped, shape, range, workers);
        if (!gaussian && radius) {
            if (!mean_tensor_solve(reference, current, warped, flow, shape, radius, workers, scratch))
                return false;
            continue;
        }
        std::atomic<bool> stable{true};
        gradients(warped, shape, workers, [&](std::size_t i, T y, T x) {
            const T residual = ((y * current[i] + x * current[count + i]) + reference[i]) - warped[i];
            if (!gaussian) {
                if (!solve_local_system(y * y, y * x, x * x, y * residual, x * residual,
                                        flow[i], flow[count + i]))
                    stable.store(false, std::memory_order_relaxed);
                return;
            }
            unfiltered[i] = y * y;
            unfiltered[count + i] = y * x;
            unfiltered[2 * count + i] = x * x;
            unfiltered[3 * count + i] = y * residual;
            unfiltered[4 * count + i] = x * residual;
        });
        if (!gaussian) {
            if (!stable.load(std::memory_order_relaxed)) return false;
            continue;
        }
        if (workers > 1 && count >= 4096 && count < detail::parallel_min) {
            const int ch_workers = std::min(workers, 5);
            detail::partition(std::size_t(5), ch_workers, [&](std::size_t c_begin, std::size_t c_end, std::size_t) {
                std::vector<T> local_workspace(count);
                for (std::size_t channel = c_begin; channel < c_end; ++channel) {
                    detail::gaussian_nd_with_workspace(unfiltered + channel * count, filtered + channel * count,
                                                       local_workspace.data(), axes, passes);
                }
            });
        } else {
            for (std::size_t channel = 0; channel < 5; ++channel) {
                detail::gaussian_nd_with_workspace(unfiltered + channel * count, filtered + channel * count,
                                                   scratch.gaussian_workspace.data(), axes, passes);
            }
        }
        detail::partition(count, workers, [&](auto begin, auto end, auto) {
            for (auto i = begin; i < end; ++i) {
                if (!solve_local_system(filtered[i], filtered[count + i], filtered[2 * count + i],
                                        filtered[3 * count + i], filtered[4 * count + i], flow[i], flow[count + i])) {
                    stable.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (!stable.load(std::memory_order_relaxed)) return false;
    }
    return true;
}

template<class T>
void tvl1_data_pixel(T flow_y, T flow_x, T y, T x, T rho0, T strength, T cutoff,
                     T attachment, T& auxiliary_y, T& auxiliary_x) {
    const T rho = rho0 + (y * flow_y + x * flow_x);
    T delta_y, delta_x;
    if (std::abs(rho) <= cutoff) {
        delta_y = (rho * y) / strength;
        delta_x = (rho * x) / strength;
    } else {
        const T signed_attachment = std::isnan(rho) ? rho : std::copysign(attachment, rho);
        delta_y = signed_attachment * y;
        delta_x = signed_attachment * x;
    }
    auxiliary_y = flow_y - delta_y;
    auxiliary_x = flow_x - delta_x;
}

#ifdef SLIMCV_FLOW_AVX2
template<bool fused>
FLOW_AVX2 std::size_t regularize_float_row(
    const float* prior, const float* auxiliary, float* current, float* vertical, float* horizontal,
    Shape shape, std::size_t y, float factor) {
    const auto width = shape.width;
    const auto base = y * width;
    const bool bottom = y + 1 == shape.height;
    const auto zero = _mm256_setzero_ps();
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto step = _mm256_set1_ps(0.25f);
    const auto scale = _mm256_set1_ps(factor);
    const auto one = _mm256_set1_ps(1);
    const auto shift = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    const auto last_lane = _mm256_set1_epi32(7);
    auto left = fused ? _mm256_set1_ps(horizontal[base]) : zero;
    std::size_t x = 1;
    for (; x + 8 < width; x += 8) {
        const auto i = base + x;
        const auto center = _mm256_loadu_ps(prior + i);
        const auto dy = bottom ? zero : _mm256_sub_ps(_mm256_loadu_ps(prior + i + width), center);
        const auto dx = _mm256_sub_ps(_mm256_loadu_ps(prior + i + 1), center);
        const auto square = _mm256_add_ps(_mm256_mul_ps(dy, dy), _mm256_mul_ps(dx, dx));
        const auto norm = _mm256_add_ps(_mm256_mul_ps(_mm256_sqrt_ps(square), scale), one);
        const auto v = _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(vertical + i), _mm256_mul_ps(step, dy)), norm);
        const auto h = _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(horizontal + i), _mm256_mul_ps(step, dx)), norm);
        _mm256_storeu_ps(vertical + i, v);
        _mm256_storeu_ps(horizontal + i, h);
        if constexpr (fused) {
            auto divergence = _mm256_xor_ps(_mm256_add_ps(v, h), sign);
            if (y != 0) divergence = _mm256_add_ps(divergence, _mm256_loadu_ps(vertical + i - width));
            // Carry the preceding horizontal dual across vectors in a register.
            const auto previous = _mm256_blend_ps(_mm256_permutevar8x32_ps(h, shift), left, 1);
            divergence = _mm256_add_ps(divergence, previous);
            left = _mm256_permutevar8x32_ps(h, last_lane);
            _mm256_storeu_ps(current + i, _mm256_add_ps(_mm256_loadu_ps(auxiliary + i), divergence));
        }
    }
    return x;
}

FLOW_AVX2 std::size_t tvl1_data_float(const float* flow_y, const float* flow_x,
                                    const float* gy, const float* gx, const float* rho0,
                                    const float* strength, const float* cutoff, float attachment,
                                    float* auxiliary_y, float* auxiliary_x,
                                    std::size_t begin, std::size_t end) {
    const auto sign_bit = _mm256_set1_ps(-0.0f);
    const auto limit = _mm256_set1_ps(attachment);
    auto i = begin;
    for (; i + 8 <= end; i += 8) {
        const auto y = _mm256_loadu_ps(gy + i), x = _mm256_loadu_ps(gx + i);
        const auto vy = _mm256_loadu_ps(flow_y + i), vx = _mm256_loadu_ps(flow_x + i);
        const auto dot = _mm256_add_ps(_mm256_mul_ps(y, vy), _mm256_mul_ps(x, vx));
        const auto rho = _mm256_add_ps(_mm256_loadu_ps(rho0 + i), dot);
        const auto sign = _mm256_and_ps(rho, sign_bit);
        const auto magnitude = _mm256_xor_ps(rho, sign);
        const auto mask = _mm256_cmp_ps(magnitude, _mm256_loadu_ps(cutoff + i), _CMP_LE_OQ);
        const auto active = _mm256_movemask_ps(mask);
        __m256 dy, dx;
        if (active == 255) {
            const auto norm = _mm256_loadu_ps(strength + i);
            dy = _mm256_div_ps(_mm256_mul_ps(rho, y), norm);
            dx = _mm256_div_ps(_mm256_mul_ps(rho, x), norm);
        } else if (active == 0) {
            const auto signed_limit = _mm256_or_ps(limit, sign);
            const auto nan = _mm256_cmp_ps(rho, rho, _CMP_UNORD_Q);
            const auto clipped = _mm256_blendv_ps(signed_limit, rho, nan);
            dy = _mm256_mul_ps(clipped, y);
            dx = _mm256_mul_ps(clipped, x);
        } else {
            // Evaluate only the selected expression in each mixed lane.
            for (auto j = i; j < i + 8; ++j)
                tvl1_data_pixel(flow_y[j], flow_x[j], gy[j], gx[j], rho0[j], strength[j], cutoff[j],
                                attachment, auxiliary_y[j], auxiliary_x[j]);
            continue;
        }
        _mm256_storeu_ps(auxiliary_y + i, _mm256_sub_ps(vy, dy));
        _mm256_storeu_ps(auxiliary_x + i, _mm256_sub_ps(vx, dx));
    }
    return i;
}
template<bool fused>
FLOW_AVX2 std::size_t regularize_double_row(
    const double* prior, const double* auxiliary, double* current, double* vertical, double* horizontal,
    Shape shape, std::size_t y, double factor) {
    const auto width = shape.width;
    const auto base = y * width;
    const bool bottom = y + 1 == shape.height;
    const auto zero = _mm256_setzero_pd();
    const auto sign = _mm256_set1_pd(-0.0);
    const auto step = _mm256_set1_pd(0.25);
    const auto scale = _mm256_set1_pd(factor);
    const auto one = _mm256_set1_pd(1.0);
    auto left = fused ? _mm256_set1_pd(horizontal[base]) : zero;
    std::size_t x = 1;
    for (; x + 4 < width; x += 4) {
        const auto i = base + x;
        const auto center = _mm256_loadu_pd(prior + i);
        const auto dy = bottom ? zero : _mm256_sub_pd(_mm256_loadu_pd(prior + i + width), center);
        const auto dx = _mm256_sub_pd(_mm256_loadu_pd(prior + i + 1), center);
        const auto square = _mm256_add_pd(_mm256_mul_pd(dy, dy), _mm256_mul_pd(dx, dx));
        const auto norm = _mm256_add_pd(_mm256_mul_pd(_mm256_sqrt_pd(square), scale), one);
        const auto v = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(vertical + i), _mm256_mul_pd(step, dy)), norm);
        const auto h = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(horizontal + i), _mm256_mul_pd(step, dx)), norm);
        _mm256_storeu_pd(vertical + i, v);
        _mm256_storeu_pd(horizontal + i, h);
        if constexpr (fused) {
            auto divergence = _mm256_xor_pd(_mm256_add_pd(v, h), sign);
            if (y != 0) divergence = _mm256_add_pd(divergence, _mm256_loadu_pd(vertical + i - width));
            const auto previous = _mm256_blend_pd(_mm256_permute4x64_pd(h, _MM_SHUFFLE(2, 1, 0, 3)), left, 1);
            divergence = _mm256_add_pd(divergence, previous);
            left = _mm256_permute4x64_pd(h, _MM_SHUFFLE(3, 3, 3, 3));
            _mm256_storeu_pd(current + i, _mm256_add_pd(_mm256_loadu_pd(auxiliary + i), divergence));
        }
    }
    return x;
}

FLOW_AVX2 std::size_t tvl1_data_double(const double* flow_y, const double* flow_x,
                                       const double* gy, const double* gx, const double* rho0,
                                       const double* strength, const double* cutoff, double attachment,
                                       double* auxiliary_y, double* auxiliary_x,
                                       std::size_t begin, std::size_t end) {
    const auto sign_bit = _mm256_set1_pd(-0.0);
    const auto limit = _mm256_set1_pd(attachment);
    auto i = begin;
    for (; i + 4 <= end; i += 4) {
        const auto y = _mm256_loadu_pd(gy + i), x = _mm256_loadu_pd(gx + i);
        const auto vy = _mm256_loadu_pd(flow_y + i), vx = _mm256_loadu_pd(flow_x + i);
        const auto dot = _mm256_add_pd(_mm256_mul_pd(y, vy), _mm256_mul_pd(x, vx));
        const auto rho = _mm256_add_pd(_mm256_loadu_pd(rho0 + i), dot);
        const auto sign = _mm256_and_pd(rho, sign_bit);
        const auto magnitude = _mm256_xor_pd(rho, sign);
        const auto mask = _mm256_cmp_pd(magnitude, _mm256_loadu_pd(cutoff + i), _CMP_LE_OQ);
        const auto active = _mm256_movemask_pd(mask);
        __m256d dy, dx;
        if (active == 15) {
            const auto norm = _mm256_loadu_pd(strength + i);
            dy = _mm256_div_pd(_mm256_mul_pd(rho, y), norm);
            dx = _mm256_div_pd(_mm256_mul_pd(rho, x), norm);
        } else if (active == 0) {
            const auto signed_limit = _mm256_or_pd(limit, sign);
            const auto nan = _mm256_cmp_pd(rho, rho, _CMP_UNORD_Q);
            const auto clipped = _mm256_blendv_pd(signed_limit, rho, nan);
            dy = _mm256_mul_pd(clipped, y);
            dx = _mm256_mul_pd(clipped, x);
        } else {
            for (auto j = i; j < i + 4; ++j)
                tvl1_data_pixel(flow_y[j], flow_x[j], gy[j], gx[j], rho0[j], strength[j], cutoff[j],
                                attachment, auxiliary_y[j], auxiliary_x[j]);
            continue;
        }
        _mm256_storeu_pd(auxiliary_y + i, _mm256_sub_pd(vy, dy));
        _mm256_storeu_pd(auxiliary_x + i, _mm256_sub_pd(vx, dx));
    }
    return i;
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#undef FLOW_AVX2
#endif

template<class T>
void regularize(const T* auxiliary, T* current, T* vertical, T* horizontal,
                Shape shape, T factor, int workers, [[maybe_unused]] bool vectorized) {
    constexpr T time_step = T(0.25);
    const auto width = shape.width;
    const auto last = width - 1;
    const auto primal = [&](std::size_t i, std::size_t y, std::size_t x) {
        T divergence = -(vertical[i] + horizontal[i]);
        if (y != 0) divergence += vertical[i - width];
        if (x != 0) divergence += horizontal[i - 1];
        current[i] = auxiliary[i] + divergence;
    };
    const auto dual_row = [&](const T* prior, std::size_t y, auto fuse) {
        const auto base = y * width;
        const bool bottom = y + 1 == shape.height;
        const auto update = [&](std::size_t x, T dx) {
            const auto i = base + x;
            const T dy = bottom ? T(0) : prior[i + width] - prior[i];
            const T norm = std::sqrt(dy * dy + dx * dx) * factor + T(1);
            vertical[i] = (vertical[i] - time_step * dy) / norm;
            horizontal[i] = (horizontal[i] - time_step * dx) / norm;
            if constexpr (decltype(fuse)::value) primal(i, y, x);
        };
        update(0, prior[base + 1] - prior[base]);
        std::size_t x = 1;
#ifdef SLIMCV_FLOW_AVX2
        if constexpr (std::is_same_v<T, float>) {
            if (vectorized && width > 9)
                x = regularize_float_row<decltype(fuse)::value>(
                    prior, auxiliary, current, vertical, horizontal, shape, y, factor);
        } else {
            if (vectorized && width > 5)
                x = regularize_double_row<decltype(fuse)::value>(
                    prior, auxiliary, current, vertical, horizontal, shape, y, factor);
        }
#endif
        for (; x < last; ++x)
            update(x, prior[base + x + 1] - prior[base + x]);
        update(last, T(0));
    };

    if (workers == 1) {
        // Once the first update has written row y, the second can consume
        // row y-1. The first update still needs the first-pass duals on row y.
        dual_row(auxiliary, 0, std::true_type{});
        for (std::size_t y = 1; y < shape.height; ++y) {
            dual_row(auxiliary, y, std::true_type{});
            dual_row(current, y - 1, std::true_type{});
        }
        dual_row(current, shape.height - 1, std::true_type{});
        return;
    }

    const auto height = static_cast<std::ptrdiff_t>(shape.height);
    for (int iteration = 0; iteration < 2; ++iteration) {
        const auto* prior = iteration == 0 ? auxiliary : current;
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif
        for (std::ptrdiff_t y = 0; y < height; ++y) dual_row(prior, std::size_t(y), std::false_type{});
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static) nowait
#endif
        for (std::ptrdiff_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) primal(std::size_t(y) * width + x, std::size_t(y), x);
#ifdef _OPENMP
        #pragma omp barrier
#endif
    }
}

template<class T>
struct Tvl1Scratch {
    // Six image planes, two two-component flows, and four dual planes.
    static constexpr std::size_t planes = 14;
    std::unique_ptr<T[]> storage;

    explicit Tvl1Scratch(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / (planes * sizeof(T)))
            throw std::bad_alloc();
        if (count) storage.reset(new T[planes * count]);
    }
};

template<class T>
void solve_tvl1(const T* reference, const T* moving, T* flow, Shape shape, int workers,
                T attachment, T regularization, int num_warp, int num_iter, double tolerance,
                bool prefilter, Tvl1Scratch<T>& scratch) {
    if (!num_warp) return;
    const auto count = shape.count();
    const auto extrema = std::minmax_element(moving, moving + count);
    const auto range = std::make_pair(*extrema.first, *extrema.second);
    auto* warped = scratch.storage.get();
    auto* strength = warped + count;
    auto* cutoff = strength + count;
    auto* rho0 = cutoff + count;
    auto* gy = rho0 + count;
    auto* gx = gy + count;
    auto* auxiliary = gx + count;
    auto* previous = auxiliary + 2 * count;
    auto* projection = previous + 2 * count;
    std::fill_n(projection, 4 * count, T(0));
    const bool vectorized = std::isfinite(regularization) && has_avx2();

    for (int step = 0; step < num_warp; ++step) {
        if (prefilter) {
            std::copy_n(flow, 2 * count, previous);
            prefilter_flow(previous, flow, shape);
        }
        warp(moving, flow, warped, shape, range, workers);
        gradients(warped, shape, workers, [&](std::size_t i, T y, T x) {
            gy[i] = y;
            gx[i] = x;
            const T norm = y * y + x * x;
            strength[i] = norm == 0 ? T(1) : norm;
            if (num_iter != 0) cutoff[i] = attachment * strength[i];
            rho0[i] = (warped[i] - reference[i]) - (y * flow[i] + x * flow[count + i]);
        });
        const auto iterate = [&](std::size_t begin, std::size_t end, auto) {
            for (int iter = 0; iter < num_iter; ++iter) {
                // Stock's previous flow aliases the first data update of this
                // warp when prefiltering is disabled.
                const bool save_previous = !prefilter && iter == 0;
                auto i = begin;
#ifdef SLIMCV_FLOW_AVX2
                if constexpr (std::is_same_v<T, float>) {
                    if (vectorized && std::isfinite(attachment) && end - begin >= 8) {
                        i = tvl1_data_float(flow, flow + count, gy, gx, rho0, strength, cutoff, attachment,
                                            auxiliary, auxiliary + count, begin, end);
                    }
                } else {
                    if (vectorized && std::isfinite(attachment) && end - begin >= 4) {
                        i = tvl1_data_double(flow, flow + count, gy, gx, rho0, strength, cutoff, attachment,
                                             auxiliary, auxiliary + count, begin, end);
                    }
                }
#endif
                for (; i < end; ++i)
                    tvl1_data_pixel(flow[i], flow[count + i], gy[i], gx[i], rho0[i], strength[i], cutoff[i],
                                    attachment, auxiliary[i], auxiliary[count + i]);
                if (save_previous) {
                    std::copy(auxiliary + begin, auxiliary + end, previous + begin);
                    std::copy(auxiliary + count + begin, auxiliary + count + end, previous + count + begin);
                }
#ifdef _OPENMP
                if (workers > 1) {
                    #pragma omp barrier
                }
#endif
                for (std::size_t component = 0; component < 2; ++component) {
                    const auto offset = component * count;
                    regularize(auxiliary + offset, flow + offset,
                               projection + 2 * offset, projection + 2 * offset + count,
                               shape, regularization, workers, vectorized);
                }
            }
        };
        // Keep the partition's FP environment handling around the whole solver.
        if (num_iter) detail::partition(count, workers, iterate);
        if (!num_iter && !prefilter) {
            // The in-place convergence subtraction uses the same buffer twice.
            for (std::size_t i = 0; i < 2 * count; ++i) flow[i] -= flow[i];
            continue;
        }
        double change = 0;
        for (std::size_t i = 0; i < 2 * count; ++i) {
            const T delta = previous[i] - flow[i];
            change += T(delta * delta);
        }
        if (change < tolerance) break;
    }
}

template<class T>
std::vector<T> reduce_image(const T* image, Shape input, Shape output,
                            const std::vector<GaussianPass>& passes, std::vector<T>& smoothed) {
    std::vector<T> reduced(output.count());
    const auto input_axes = input.axes();
    gaussian_nd_into(image, smoothed.data(), pixel_type<T>, pixel_type<T>, input_axes, passes);
    detail::zoom_typed_into(smoothed.data(), reduced.data(), pixel_type<T>, input_axes, output.axes(), {});
    const auto extrema = std::minmax_element(smoothed.data(), smoothed.data() + input.count());
    for (auto& value : reduced) value = std::clamp(value, *extrema.first, *extrema.second);
    return reduced;
}

template<class T>
void expand_flow(const T* source, T* target, Shape from, Shape to, int workers,
                 std::vector<std::size_t>& columns) {
    const auto y_ratio = double(from.height - 1) / double(to.height - 1);
    const auto x_ratio = double(from.width - 1) / double(to.width - 1);
    const auto y_scale = T(double(to.height) / double(from.height));
    const auto x_scale = T(double(to.width) / double(from.width));
    columns.resize(to.width);
    for (std::size_t x = 0; x < to.width; ++x)
        columns[x] = static_cast<std::size_t>(double(x) * x_ratio + 0.5);
    const auto* source_horizontal = source + from.count();
    auto* target_horizontal = target + to.count();
    detail::partition(to.height, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) {
            const auto row = static_cast<std::size_t>(double(y) * y_ratio + 0.5);
            const auto* input_y = source + row * from.width;
            const auto* input_x = source_horizontal + row * from.width;
            auto* output_y = target + y * to.width;
            auto* output_x = target_horizontal + y * to.width;
            for (std::size_t x = 0; x < to.width; ++x) {
                const auto column = columns[x];
                output_y[x] = input_y[column] * y_scale;
                output_x[x] = input_x[column] * x_scale;
            }
        }
    });
}

template<class T, class Solver>
bool coarse_to_fine(const T* reference, const T* moving, T* output, Shape shape, const Solver& solve,
                    std::size_t parallel_threshold = detail::parallel_min) {
    struct Layer {
        Shape shape;
        std::vector<T> reference, moving;
    };
    std::vector<Layer> pyramid;
    const int workers = get_num_threads();
    auto current = shape;
    if (std::min(current.height, current.width) > 32) {
        const auto* previous_reference = reference;
        const auto* previous_moving = moving;
        const auto passes = gaussian_passes(2.0 / 3.0, GaussianBorder::reflect);
        std::vector<T> smoothed(current.count());
        for (int level = 1; level < 10 && std::min(current.height, current.width) > 32; ++level) {
            const Shape next{(current.height + 1) / 2, (current.width + 1) / 2};
            auto ref_reduced = reduce_image(previous_reference, current, next, passes, smoothed);
            auto moving_reduced = reduce_image(previous_moving, current, next, passes, smoothed);
            pyramid.push_back({next, std::move(ref_reduced), std::move(moving_reduced)});
            previous_reference = pyramid.back().reference.data();
            previous_moving = pyramid.back().moving.data();
            current = next;
        }
    }

    const auto layer_workers = [&](Shape layer) { return layer.count() >= parallel_threshold ? workers : 1; };
    if (pyramid.empty()) {
        std::fill_n(output, 2 * shape.count(), T(0));
        return solve(reference, moving, output, shape, layer_workers(shape));
    }
    std::vector<T> flow(2 * current.count(), T(0)), next_flow;
    std::vector<std::size_t> columns;
    columns.reserve(shape.width);
    // Intermediate flow alternates between two buffers until the final
    // expansion can write directly to the caller's output.
    flow.reserve(2 * pyramid.front().shape.count());
    next_flow.reserve(2 * pyramid.front().shape.count());
    for (auto level = pyramid.rbegin(); level != pyramid.rend(); ++level) {
        const auto threads = layer_workers(level->shape);
        if (level->shape.height != current.height || level->shape.width != current.width) {
            next_flow.resize(2 * level->shape.count());
            expand_flow(flow.data(), next_flow.data(), current, level->shape, threads, columns);
            flow.swap(next_flow);
        }
        if (!solve(level->reference.data(), level->moving.data(), flow.data(), level->shape, threads))
            return false;
        current = level->shape;
    }
    expand_flow(flow.data(), output, current, shape, layer_workers(shape), columns);
    return solve(reference, moving, output, shape, layer_workers(shape));
}

} // namespace

template<class T>
bool optical_flow_ilk_into(const T* reference, const T* moving, T* flow, std::size_t height,
                           std::size_t width, int radius, int num_warp, bool gaussian, bool prefilter) {
    const Shape shape{height, width};
    check_buffers(reference, moving, flow, shape);
    if (radius < 0 || num_warp < 0 || radius > (std::numeric_limits<int>::max() - 1) / 2)
        throw std::invalid_argument("invalid Lucas-Kanade radius or warp count");
    const auto passes = gaussian && num_warp ? gaussian_passes((2.0 * radius + 1) / 4, GaussianBorder::mirror)
                                             : std::vector<GaussianPass>{};
    IlkScratch<T> scratch;
    if (num_warp) {
        const auto count = shape.count();
        scratch.warped.resize(count);
        if (prefilter) scratch.median.resize(2 * count);
        if (gaussian) {
            if (count > scratch.unfiltered.max_size() / 5) throw std::bad_alloc();
            scratch.unfiltered.resize(5 * count);
            scratch.filtered.resize(5 * count);
            scratch.gaussian_workspace.resize(count);
        }
    }
    return coarse_to_fine(reference, moving, flow, shape,
                   [&](const T* ref, const T* mov, T* level, Shape dims, int workers) {
        return solve_ilk(ref, mov, level, dims, workers, radius, num_warp, gaussian, prefilter, passes, scratch);
    });
}

template<class T>
void optical_flow_tvl1_into(const T* reference, const T* moving, T* flow, std::size_t height,
                            std::size_t width, double attachment, double tightness, int num_warp,
                            int num_iter, double tol, bool prefilter) {
    const Shape shape{height, width};
    check_buffers(reference, moving, flow, shape);
    if (num_warp < 0 || num_iter < 0 || !std::isfinite(attachment) || attachment <= 0 ||
        !std::isfinite(tightness) || tightness <= 0 || !std::isfinite(tol) || tol < 0)
        throw std::invalid_argument("invalid TV-L1 solver parameters");
    Tvl1Scratch<T> scratch(num_warp ? shape.count() : 0);
    coarse_to_fine(reference, moving, flow, shape,
                   [&](const T* ref, const T* mov, T* level, Shape dims, int workers) {
        solve_tvl1(ref, mov, level, dims, workers, T(attachment * tightness), T(0.25 / tightness),
                   num_warp, num_iter, tol * double(dims.count()), prefilter, scratch);
        return true;
    }, num_iter >= 4 ? std::size_t{16384} : detail::parallel_min);
}

template bool optical_flow_ilk_into(const float*, const float*, float*, std::size_t, std::size_t,
                                   int, int, bool, bool);
template bool optical_flow_ilk_into(const double*, const double*, double*, std::size_t, std::size_t,
                                   int, int, bool, bool);
template void optical_flow_tvl1_into(const float*, const float*, float*, std::size_t, std::size_t,
                                    double, double, int, int, double, bool);
template void optical_flow_tvl1_into(const double*, const double*, double*, std::size_t, std::size_t,
                                    double, double, int, int, double, bool);

} // namespace slimcv
