#include "slimcv/structural_similarity.hpp"
#include "slimcv/metrics.hpp"
#include "uniform_filter.hpp"
#include "image_validation.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
#include <xmmintrin.h>
#endif

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::tuple<double, double, double, double, bool> metric_fast_reduce(
    const MetricImageView&, const MetricImageView&, std::size_t, MetricNormalization, bool, std::size_t);
template<class T>
std::size_t ssim_vertical_row(const T*, const T*, const T*, const T*, T*, const T*,
                              double*, T*, std::size_t, double);
template<class T>
std::size_t ssim_score_row(const double*, T*, std::size_t, double, T, T, T);
}
#endif

namespace slimcv {
namespace {

class ScoreEnvironment {
public:
    ScoreEnvironment() : active_(std::feholdexcept(&saved_) == 0) {}
    ~ScoreEnvironment() { if (active_) std::fesetenv(&saved_); }
    bool ready() const {
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
        if (_mm_getcsr() & 0x8040) return false;
#endif
        return active_ && std::fegetround() == FE_TONEAREST;
    }
    bool clean() const {
        return std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW) == 0;
    }

private:
    std::fenv_t saved_;
    bool active_;
};

template<class T>
T score_pixel(T a, T b, T aa, T bb, T ab, T norm, T c1, T c2) {
    const T a_sq = a * a, b_sq = b * b, ab_prod = a * b;
    const T vx = norm * (aa - a_sq);
    const T vy = norm * (bb - b_sq);
    const T vxy = norm * (ab - ab_prod);
    const T a1 = T(2) * ab_prod + c1;
    const T a2 = T(2) * vxy + c2;
    const T b1 = (a_sq + b_sq) + c1;
    const T b2 = (vx + vy) + c2;
    return (a1 * a2) / (b1 * b2);
}

template<class T>
bool filtered_score(const T* left, const T* right, std::span<const std::size_t> shape,
                    std::size_t size, std::size_t window, T norm, T c1, T c2, double& sum) {
    const int workers = detail::active_workers(size);
    std::unique_ptr<T[]> scratch(new T[size]);
    const auto filter = [&](const T* input, T* output) {
        return detail::uniform_filter_axes_into(input, output, scratch.get(), size, shape, window, workers);
    };

    std::unique_ptr<T[]> ux(new T[size]), uy(new T[size]), uxx(new T[size]),
                         uyy(new T[size]), uxy(new T[size]);
    if (!filter(left, ux.get()) || !filter(right, uy.get())) return false;
    const auto filter_product = [&](const T* a, const T* b, T* output) {
        // Start in the buffer that the first axis will read, not overwrite.
        T* product = shape.size() % 2 ? scratch.get() : output;
        for (std::size_t i = 0; i < size; ++i) product[i] = a[i] * b[i];
        return filter(product, output);
    };
    if (!filter_product(left, left, uxx.get()) || !filter_product(right, right, uyy.get()) ||
        !filter_product(left, right, uxy.get())) return false;

    const auto pad = window / 2;
    detail::for_each_window_row(shape, pad, pad, [&](std::size_t begin, std::size_t end) {
        double row_sum = 0.0;
        for (auto i = begin; i < end; ++i)
            row_sum += score_pixel(ux[i], uy[i], uxx[i], uyy[i], uxy[i], norm, c1, c2);
        sum += row_sum;
    });
    return true;
}

template<class T>
bool supported_pixel_value(T value, double data_range) {
    const auto magnitude = std::abs(value);
    return std::isfinite(value) && magnitude <= data_range &&
           (magnitude == 0 || magnitude >= T(1e-8));
}

template<class T>
bool validate_row(const T* left, const T* right, std::size_t row, std::size_t cols, double data_range) {
    const T* a = left + row * cols;
    const T* b = right + row * cols;
    for (std::size_t x = 0; x < cols; ++x)
        if (!supported_pixel_value(a[x], data_range) || !supported_pixel_value(b[x], data_range))
            return false;
    return true;
}

template<class T>
bool rolling_score(const T* left, const T* right, std::size_t rows, std::size_t cols,
                   std::size_t window, double data_range, T norm, T c1, T c2, double& out_sum) {
    const auto pad = window / 2;
    const auto out_rows = rows - 2 * pad;
    const auto width = cols - 2 * pad;
    const double divisor = static_cast<double>(window);
    const auto pitch = 3 * cols;
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
#endif
    const auto run_band = [&](std::size_t y_begin, std::size_t y_end, double* row_sums, double& serial_sum) -> bool {
        const std::unique_ptr<T[]> ring(new T[window * pitch]);
        std::vector<double> vertical(5 * cols);
        const std::unique_ptr<T[]> means(new T[5 * cols]);
        const std::unique_ptr<double[]> horizontal(new double[5 * width]);
        const std::unique_ptr<T[]> values(new T[width]);
        const auto advance = [&](std::size_t incoming, std::size_t outgoing, T* output) {
            const T* a = left + incoming * cols;
            const T* b = right + incoming * cols;
            auto* products = ring.get() + (incoming % window) * pitch;
            const bool rolling = outgoing != rows;
            const T* old_a = rolling ? left + outgoing * cols : nullptr;
            const T* old_b = rolling ? right + outgoing * cols : nullptr;
            const auto* old_products = rolling ? ring.get() + (outgoing % window) * pitch : nullptr;
            std::size_t x = 0;
#ifdef SLIMCV_AVX2
            if (vectorized)
                x = simd::ssim_vertical_row(a, b, old_a, old_b, products, old_products,
                                           vertical.data(), output, cols, divisor);
#endif
            for (; x < cols; ++x) {
                const T aa = a[x] * a[x], bb = b[x] * b[x], ab = a[x] * b[x];
                const T next[] = {a[x], b[x], aa, bb, ab};
                if (rolling) {
                    const T previous[] = {old_a[x], old_b[x], old_products[x],
                                          old_products[cols + x], old_products[2 * cols + x]};
                    for (std::size_t m = 0; m < 5; ++m)
                        vertical[m * cols + x] += double(next[m]) - double(previous[m]);
                } else {
                    for (std::size_t m = 0; m < 5; ++m)
                        vertical[m * cols + x] += double(next[m]);
                }
                products[x] = aa;
                products[cols + x] = bb;
                products[2 * cols + x] = ab;
                if (output)
                    for (std::size_t m = 0; m < 5; ++m) output[m * cols + x] = T(vertical[m * cols + x] / divisor);
            }
        };

        if (y_begin == pad) {
            for (std::size_t r = 0; r <= pad; ++r)
                if (!validate_row(left, right, r, cols, data_range)) return false;
            // Match the two uniform passes, including reflected leading-edge sums
            // and their subtract-then-add updates before the first interior pixel.
            for (std::size_t k = pad; k > 0; --k) advance(k - 1, rows, nullptr);
            for (std::size_t k = 0; k <= pad; ++k) advance(k, rows, nullptr);
            for (std::size_t y = 1; y < pad; ++y) {
                if (!validate_row(left, right, y + pad, cols, data_range)) return false;
                advance(y + pad, pad - y, nullptr);
            }
        } else {
            for (std::size_t r = y_begin - pad; r < y_begin + pad; ++r) {
                if (!validate_row(left, right, r, cols, data_range)) return false;
                advance(r, rows, nullptr);
            }
        }

        double sum = 0.0;
        for (std::size_t y = y_begin; y < y_end; ++y) {
            if (!validate_row(left, right, y + pad, cols, data_range)) return false;
            const auto outgoing = (y == y_begin && y_begin > pad) ? rows
                                : (y <= pad ? pad - y : y - pad - 1);
            advance(y + pad, outgoing, means.get());
            for (std::size_t m = 0; m < 5; ++m) {
                const auto* row = means.get() + m * cols;
                auto* out = horizontal.get() + m * width;
                double total = 0.0;
                for (std::size_t k = pad; k > 0; --k) total += row[k - 1];
                for (std::size_t k = 0; k <= pad; ++k) total += row[k];
                for (std::size_t x = 1; x <= pad; ++x)
                    total += double(row[x + pad]) - double(row[pad - x]);
                out[0] = total;
                for (std::size_t x = 1; x < width; ++x) {
                    total += double(row[x + window - 1]) - double(row[x - 1]);
                    out[x] = total;
                }
            }
            std::size_t x = 0;
#ifdef SLIMCV_AVX2
            if (vectorized)
                x = simd::ssim_score_row(horizontal.get(), values.get(), width, divisor, norm, c1, c2);
#endif
            for (; x < width; ++x) {
                const auto mean = [&](std::size_t m) { return T(horizontal[m * width + x] / divisor); };
                values[x] = score_pixel(mean(0), mean(1), mean(2), mean(3), mean(4), norm, c1, c2);
            }
            double row_sum = 0.0;
            for (std::size_t col = 0; col < width; ++col) row_sum += values[col];
            if (row_sums) row_sums[y - pad] = row_sum;
            else sum += row_sum;
        }
        if (!row_sums) serial_sum = sum;
        return true;
    };

    const int workers = std::min(detail::active_workers(rows * cols),
                                 int(std::min<std::size_t>(out_rows, std::size_t(std::numeric_limits<int>::max()))));
    if (workers <= 1) {
        double sum = 0.0;
        if (!run_band(pad, rows - pad, nullptr, sum)) return false;
        out_sum = sum;
        return true;
    }
    std::vector<double> row_sums(out_rows, 0.0);
    std::atomic<bool> ok{true};
    detail::partition(out_rows, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (begin >= end || !ok.load(std::memory_order_relaxed)) return;
        ScoreEnvironment local_env;
        if (!local_env.ready()) { ok.store(false, std::memory_order_relaxed); return; }
        double unused = 0.0;
        if (!run_band(pad + begin, pad + end, row_sums.data(), unused) || !local_env.clean())
            ok.store(false, std::memory_order_relaxed);
    });
    if (!ok.load(std::memory_order_relaxed)) return false;
    double sum = 0.0;
    for (std::size_t r = 0; r < out_rows; ++r) sum += row_sums[r];
    out_sum = sum;
    return true;
}

template<class T>
bool score_for(const T* left, const T* right, std::span<const std::size_t> shape, std::size_t size,
               std::size_t window, double data_range, bool sample, double& score) {
    detail::check_image_buffer(left, size * sizeof(T), alignof(T));
    detail::check_image_buffer(right, size * sizeof(T), alignof(T));

    const ScoreEnvironment environment;
    if (!environment.ready()) return false;

    double pixels = 1.0;
    std::size_t crop_count = 1;
    for (auto length : shape) {
        pixels *= static_cast<double>(window);
        crop_count *= length - window + 1;
    }
    const T norm = sample ? T(pixels / (pixels - 1.0)) : T(1.0);
    const double k1 = 0.01 * data_range, k2 = 0.03 * data_range;
    const T c1 = T(k1 * k1), c2 = T(k2 * k2);
    double sum = 0.0;
    if (shape.size() == 2 && window < shape[0] && window < shape[1] &&
        shape[1] <= std::numeric_limits<std::size_t>::max() / 5 / window) {
        if (!rolling_score(left, right, shape[0], shape[1], window, data_range, norm, c1, c2, sum))
            return false;
    } else {
        for (std::size_t i = 0; i < size; ++i)
            if (!supported_pixel_value(left[i], data_range) || !supported_pixel_value(right[i], data_range))
                return false;
        if (!filtered_score(left, right, shape, size, window, norm, c1, c2, sum))
            return false;
    }
    const double result = sum / static_cast<double>(crop_count);
    if (!environment.clean()) return false;
    score = result;
    return true;
}

} // namespace

bool structural_similarity_score(const void* left, const void* right, PixelType type,
                                  std::size_t rows, std::size_t cols,
                                  std::size_t window, double data_range,
                                  bool use_sample_covariance, double& score) {
    return structural_similarity_score(left, right, type, std::array{rows, cols},
                                       window, data_range, use_sample_covariance, score);
}

bool structural_similarity_score(const void* left, const void* right, PixelType type,
                                  std::span<const std::size_t> shape,
                                  std::size_t window, double data_range,
                                  bool use_sample_covariance, double& score) {
    if (!left || !right || window < 3 || window > 255 || window % 2 == 0 ||
        std::any_of(shape.begin(), shape.end(), [window](auto length) { return length < window; }))
        throw std::invalid_argument("SSIM requires non-null buffers and a valid odd window");
    const auto size = detail::image_pixels(shape);
    if (type != PixelType::float32 && type != PixelType::float64)
        throw std::invalid_argument("SSIM requires float32 or float64 buffers");
    if (!(data_range >= 0.5 && data_range <= 4.0)) return false;
    if (type == PixelType::float32)
        return score_for(static_cast<const float*>(left), static_cast<const float*>(right),
                         shape, size, window, data_range, use_sample_covariance, score);
    return score_for(static_cast<const double*>(left), static_cast<const double*>(right),
                     shape, size, window, data_range, use_sample_covariance, score);
}

} // namespace slimcv

namespace slimcv::detail {
// The native library sees the AVX2 build definition used for dispatch.
auto metric_fast_simd() -> std::tuple<double, double, double, double, bool> (*)(
    const MetricImageView&, const MetricImageView&, std::size_t, MetricNormalization, bool, std::size_t) {
#ifdef SLIMCV_AVX2
    return has_avx2() ? simd::metric_fast_reduce : nullptr;
#else
    return nullptr;
#endif
}
} // namespace slimcv::detail
