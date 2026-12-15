#include "slimcv/windowed_resample.hpp"
#include "slimcv/runtime.hpp"
#include "windowed_resample_detail.hpp"
#include "checked_math.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#if defined(SLIMCV_AVX2) && (defined(_M_X64) || defined(__x86_64__))
#include <immintrin.h>
#define SLIMCV_WINDOWED_RESAMPLE_SIMD
#if defined(_MSC_VER) && !defined(__clang__)
#define SLIMCV_WINDOWED_RESAMPLE_AVX2 __declspec(noinline)
#elif defined(__clang__)
#define SLIMCV_WINDOWED_RESAMPLE_AVX2 __attribute__((target("avx2"), noinline))
#else
#define SLIMCV_WINDOWED_RESAMPLE_AVX2 __attribute__((target("avx2"), optimize("fp-contract=off"), noinline))
#endif
#endif

namespace slimcv {
namespace {

struct Axis {
    std::size_t src, dst;
    double start, stop;

    double scale() const { return (stop - start) / static_cast<double>(dst); }
    bool is_identity() const { return src == dst && start == 0.0 && stop == static_cast<double>(src); }
};

std::size_t checked_product(std::size_t a, std::size_t b) {
    constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    std::size_t result;
    if (!detail::try_multiply(a, b, limit, result)) {
        throw std::overflow_error("windowed resample buffer size overflows ptrdiff_t");
    }
    return result;
}

template<class T>
std::size_t checked_elements(std::size_t rows, std::size_t stride) {
    const auto count = checked_product(rows, stride);
    checked_product(count, sizeof(T));
    return count;
}

Axis make_axis(std::size_t src, std::size_t dst, double start, double stop) {
    if (!std::isfinite(start) || !std::isfinite(stop)) {
        throw std::invalid_argument("windowed resample crop coordinates must be finite");
    }
    if (start == 0.0 && stop == 0.0) stop = static_cast<double>(src);
    if (start < 0.0 || stop <= start || stop > static_cast<double>(src)) {
        throw std::invalid_argument("windowed resample crop must be increasing and in bounds");
    }
    return {src, dst, start, stop};
}

std::size_t bounded_index(double index, std::size_t upper) {
    if (index <= 0.0) return 0;
    if (index >= static_cast<double>(upper)) return upper;
    return static_cast<std::size_t>(index);
}

std::size_t nearest_index(double center, std::size_t extent) {
    return bounded_index(std::floor(center), extent - 1);
}

using FilterFn = double (*)(double);
struct Filter {
    double support;
    FilterFn value;
};

double sinc(double x) {
    if (x == 0.0) return 1.0;
    if (x == std::floor(x)) return 0.0;
    constexpr double pi = 3.14159265358979323846;
    const auto angle = pi * x;
    return std::sin(angle) / angle;
}

Filter get_filter(ResampleKernel kernel) {
    switch (kernel) {
    case ResampleKernel::nearest:
        return {0.0, nullptr};
    case ResampleKernel::box:
        return {0.5, [](double x) { return x > -0.5 && x <= 0.5 ? 1.0 : 0.0; }};
    case ResampleKernel::bilinear:
        return {1.0, [](double x) { return (std::max)(0.0, 1.0 - std::abs(x)); }};
    case ResampleKernel::hamming:
        return {1.0, [](double x) {
            constexpr double pi = 3.14159265358979323846;
            x = std::abs(x);
            return x < 1.0 ? sinc(x) * (0.54 + 0.46 * std::cos(pi * x)) : 0.0;
        }};
    case ResampleKernel::bicubic:
        return {2.0, [](double x) {
            x = std::abs(x);
            if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
            if (x < 2.0) return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
            return 0.0;
        }};
    case ResampleKernel::lanczos:
        return {3.0, [](double x) { return std::abs(x) < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0; }};
    }
    throw std::invalid_argument("unsupported windowed resample kernel");
}

struct TapRange {
    std::size_t first, offset, count;
};

struct SourceInterval {
    std::size_t first, last;
};

SourceInterval tap_interval(double center, double support, std::size_t extent) {
    const auto first = bounded_index(std::floor(center - support + 0.5), extent);
    const auto last = bounded_index(std::floor(center + support + 0.5), extent);
    const auto nearest = nearest_index(center, extent);
    return {(std::min)(first, nearest), (std::max)(last, nearest + 1)};
}

SourceInterval filter_footprint(const Axis& axis, const Filter& filter) {
    const double scale = axis.scale();
    const double support = filter.support * (std::max)(scale, 1.0);
    const double first_center = axis.start + 0.5 * scale;
    const double last_center = axis.start + (static_cast<double>(axis.dst - 1) + 0.5) * scale;
    return {tap_interval(first_center, support, axis.src).first,
            tap_interval(last_center, support, axis.src).last};
}

template<class Weight>
struct AxisWeights {
    std::vector<TapRange> ranges;
    std::vector<Weight> weights;
};

template<class Weight>
Weight encode_weight(double weight) {
    if constexpr (std::is_same_v<Weight, std::int32_t>) {
        return static_cast<Weight>(std::llround(weight * detail::kFixedOne));
    } else {
        return static_cast<Weight>(weight);
    }
}

template<class Weight>
AxisWeights<Weight> make_weights(const Axis& axis, const Filter& filter) {
    AxisWeights<Weight> plan;
    plan.ranges.reserve(axis.dst);
    const double scale = axis.scale();
    const double filter_scale = (std::max)(scale, 1.0);
    const double support = filter.support * filter_scale;
    const double inverse_scale = 1.0 / filter_scale;
    std::vector<double> weights;

    for (std::size_t i = 0; i < axis.dst; ++i) {
        const double center = axis.start + (static_cast<double>(i) + 0.5) * scale;
        const auto first = bounded_index(std::floor(center - support + 0.5), axis.src);
        const auto last = bounded_index(std::floor(center + support + 0.5), axis.src);
        weights.resize(last - first);
        double total = 0.0;
        for (std::size_t k = 0; k < weights.size(); ++k) {
            weights[k] = filter.value((static_cast<double>(first + k) - center + 0.5) * inverse_scale);
            total += weights[k];
        }

        const auto offset = plan.weights.size();
        if (total == 0.0) {
            plan.ranges.push_back({nearest_index(center, axis.src), offset, 1});
            plan.weights.push_back(encode_weight<Weight>(1.0));
            continue;
        }
        std::size_t begin = 0, end = weights.size();
        while (weights[begin] == 0.0) ++begin;
        while (weights[end - 1] == 0.0) --end;
        std::int64_t fixed_total = 0;
        for (std::size_t k = begin; k < end; ++k) {
            const auto weight = encode_weight<Weight>(weights[k] / total);
            plan.weights.push_back(weight);
            if constexpr (std::is_same_v<Weight, std::int32_t>) fixed_total += weight;
        }
        if constexpr (std::is_same_v<Weight, std::int32_t>) {
            // Fall back when the gain error reaches half a uint8 output level.
            constexpr auto tolerance = (detail::kFixedOne - 1) / (2 * 255);
            if (fixed_total < detail::kFixedOne - tolerance ||
                fixed_total > detail::kFixedOne + tolerance) return {};
        }
        plan.ranges.push_back({first + begin, offset, end - begin});
    }
    return plan;
}

template<class Weight, class Apply>
void with_weights(const Axis& axis, const Filter& filter, Apply apply) {
    auto plan = make_weights<Weight>(axis, filter);
    if constexpr (std::is_same_v<Weight, std::int32_t>) {
        if (plan.ranges.empty()) {
            apply(make_weights<double>(axis, filter));
            return;
        }
    }
    apply(plan);
}

void resample_nearest(const void* src, void* dst, const Axis& y, const Axis& x,
                      std::size_t pixel_bytes, int workers) {
    const auto* input = static_cast<const unsigned char*>(src);
    auto* output = static_cast<unsigned char*>(dst);
    const double scale_y = y.scale(), scale_x = x.scale();
    detail::partition(y.dst, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto row = nearest_index(y.start + (static_cast<double>(r) + 0.5) * scale_y, y.src);
            for (std::size_t c = 0; c < x.dst; ++c) {
                const auto col = nearest_index(x.start + (static_cast<double>(c) + 0.5) * scale_x, x.src);
                std::memcpy(output + (r * x.dst + c) * pixel_bytes,
                            input + (row * x.src + col) * pixel_bytes, pixel_bytes);
            }
        }
    });
}

template<class T>
bool copy_uniform(const T* src, T* dst, std::size_t src_width, std::size_t dst_pixels,
                  SourceInterval y, SourceInterval x, std::size_t channels, bool alpha, int workers) {
    const auto* first = src + (y.first * src_width + x.first) * channels;
    if constexpr (std::is_floating_point_v<T>) {
        for (std::size_t c = 0; c < channels; ++c) {
            if (!std::isfinite(first[c])) return false;
        }
    }
    // A normalized kernel leaves a uniform image unchanged, including after quantization.
    for (auto r = y.first; r < y.last; ++r) {
        const auto* pixel = src + (r * src_width + x.first) * channels;
        for (auto c = x.first; c < x.last; ++c, pixel += channels) {
            if (std::memcmp(first, pixel, channels * sizeof(T)) != 0) return false;
        }
    }
    T pixel[4]{};
    std::copy_n(first, channels, pixel);
    if (alpha && channels >= 2 && channels <= 4 && pixel[channels - 1] == T{0}) {
        std::fill_n(pixel, channels - 1, T{0});
    }
    detail::partition(dst_pixels, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) std::copy_n(pixel, channels, dst + i * channels);
    });
    return true;
}

template<class T>
T from_double(double value) {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<T>(std::round(std::clamp(value, 0.0, 255.0)));
    } else {
        return static_cast<T>(value);
    }
}

template<class T, bool Associate, class Input>
T read_sample(const Input* pixel, std::size_t channel, std::size_t channels, int alpha_shift) {
    const auto value = static_cast<T>(pixel[channel]);
    if constexpr (Associate) {
        const auto alpha = static_cast<T>(pixel[channels - 1]);
        const auto scaled = alpha_shift ? std::ldexp(alpha, alpha_shift) : alpha;
        if (channel + 1 == channels) return scaled;
        return alpha == T{0} ? T{0} : value * scaled;
    } else {
        return value;
    }
}

int subnormal_alpha_shift(const double* src, std::size_t elements, std::size_t channels) {
    constexpr double tiny = (std::numeric_limits<double>::min)();
    bool subnormal = false;
    for (std::size_t i = channels - 1; i < elements; i += channels) {
        const auto alpha = std::abs(src[i]);
        if (alpha != 0.0 && alpha < tiny) {
            subnormal = true;
            break;
        }
    }
    if (!subnormal) return 0;
    // Scale both opacity and associated color together until the final division.
    // Leave headroom for sums in the box reduction and separable filters.
    int shift = std::numeric_limits<double>::digits + 1;
    constexpr int headroom = std::numeric_limits<double>::max_exponent -
                             std::numeric_limits<std::size_t>::digits - 4;
    for (std::size_t i = 0; i < elements && shift > 0; i += channels) {
        const auto alpha = src[i + channels - 1];
        if (!std::isfinite(alpha) || alpha == 0.0) continue;
        const int exponent = std::ilogb(alpha);
        shift = (std::min)(shift, headroom - exponent);
        for (std::size_t ch = 0; ch + 1 < channels; ++ch) {
            const auto value = src[i + ch];
            if (std::isfinite(value) && value != 0.0)
                shift = (std::min)(shift, headroom - exponent - std::ilogb(value));
        }
    }
    return (std::max)(shift, 0);
}

struct ReductionAxis {
    std::size_t start, stop, step;

    std::size_t size() const { return 1 + (stop - start - 1) / step; }

    Axis remap(const Axis& axis) const {
        const auto origin = static_cast<double>(start);
        const auto factor = static_cast<double>(step);
        return {size(), axis.dst, (axis.start - origin) / factor, (axis.stop - origin) / factor};
    }
};

std::size_t reduction_step(const Axis& axis, double gap) {
    return (std::max)(std::size_t{1}, bounded_index(std::floor(axis.scale() / gap), axis.src));
}

ReductionAxis reduction_axis(const Axis& axis, double support, std::size_t step) {
    if (step == 1) return {0, axis.src, 1};
    // Keep the source margin that the final filter can use beyond the requested crop.
    const auto margin = (support - 0.5) * axis.scale();
    const auto start = bounded_index(std::floor(axis.start - margin), axis.src);
    const auto stop = bounded_index(std::ceil(axis.stop + margin), axis.src);
    return {start, stop, step};
}

SourceInterval reduced_footprint(const Axis& axis, const Filter& filter, const ReductionAxis& reduction) {
    const auto footprint = filter_footprint(reduction.remap(axis), filter);
    return {reduction.start + footprint.first * reduction.step,
            footprint.last == reduction.size() ? reduction.stop
                                               : reduction.start + footprint.last * reduction.step};
}

template<bool Associate>
double overflow_safe_block_mean(const double* src, std::size_t stride, std::size_t channels,
                                std::size_t rows, std::size_t cols, std::size_t ch, double mean, int alpha_shift) {
    if (std::isfinite(mean)) return mean;
    const double count = static_cast<double>(rows * cols);
    int exponent;
    std::frexp(count, &exponent);
    double scaled = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double value = read_sample<double, Associate>(src + r * stride + c * channels, ch, channels, alpha_shift);
            if (!std::isfinite(value)) return mean;
            scaled += std::ldexp(value, -exponent);
        }
    }
    constexpr double limit = (std::numeric_limits<double>::max)();
    return std::clamp(scaled / std::ldexp(count, -exponent), -limit, limit);
}

template<class Working, bool Associate, class Input>
std::vector<Working> reduce_box(const Input* src, std::size_t src_width, std::size_t channels,
                                const ReductionAxis& y, const ReductionAxis& x, int workers, int alpha_shift) {
    const auto width = x.size(), height = y.size();
    std::vector<Working> out(checked_elements<Working>(height, checked_product(width, channels)));
    detail::partition(height, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto top = y.start + r * y.step;
            const auto rows = (std::min)(y.step, y.stop - top);
            for (std::size_t c = 0; c < width; ++c) {
                const auto left = x.start + c * x.step;
                const auto cols = (std::min)(x.step, x.stop - left);
                double sum[4]{};
                for (std::size_t dy = 0; dy < rows; ++dy) {
                    for (std::size_t dx = 0; dx < cols; ++dx) {
                        const auto* pixel = src + ((top + dy) * src_width + left + dx) * channels;
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            sum[ch] += read_sample<double, Associate>(pixel, ch, channels, alpha_shift);
                        }
                    }
                }
                auto* pixel = out.data() + (r * width + c) * channels;
                const double count = static_cast<double>(rows * cols);
                for (std::size_t ch = 0; ch < channels; ++ch) {
                    double mean = sum[ch] / count;
                    if constexpr (std::is_same_v<Input, double>) {
                        mean = overflow_safe_block_mean<Associate>(
                            src + (top * src_width + left) * channels, src_width * channels,
                            channels, rows, cols, ch, mean, alpha_shift);
                    }
                    pixel[ch] = from_double<Working>(mean);
                }
            }
        }
    });
    return out;
}

#ifdef SLIMCV_WINDOWED_RESAMPLE_SIMD
SLIMCV_WINDOWED_RESAMPLE_AVX2
std::size_t resample_vert_f64_avx2(const double* src, double* dst, std::size_t row_width,
                                   const double* weights, std::size_t taps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    std::size_t j = 0;
    for (; j + 8 <= row_width; j += 8) {
        auto sum0 = _mm256_setzero_pd();
        auto sum1 = _mm256_setzero_pd();
        const double* row = src + j;
        for (std::size_t k = 0; k < taps; ++k, row += row_width) {
            const auto w = _mm256_set1_pd(weights[k]);
            sum0 = _mm256_add_pd(sum0, _mm256_mul_pd(w, _mm256_loadu_pd(row)));
            sum1 = _mm256_add_pd(sum1, _mm256_mul_pd(w, _mm256_loadu_pd(row + 4)));
        }
        _mm256_storeu_pd(dst + j, sum0);
        _mm256_storeu_pd(dst + j + 4, sum1);
    }
    for (; j + 4 <= row_width; j += 4) {
        auto sum = _mm256_setzero_pd();
        const double* row = src + j;
        for (std::size_t k = 0; k < taps; ++k, row += row_width) {
            const auto w = _mm256_set1_pd(weights[k]);
            sum = _mm256_add_pd(sum, _mm256_mul_pd(w, _mm256_loadu_pd(row)));
        }
        _mm256_storeu_pd(dst + j, sum);
    }
    return j;
}
#endif

template<bool Associate, class Input, class Intermediate, class Weight>
void filter_horizontal(const Input* src, Intermediate* dst, std::size_t rows,
                       std::size_t src_width, std::size_t row_width, std::size_t channels,
                       const AxisWeights<Weight>& plan, int workers, int alpha_shift) {
    (void)alpha_shift;
    static constexpr bool fixed = std::is_same_v<Weight, std::int32_t>;
    using Accumulator = std::conditional_t<fixed, std::int64_t, double>;
#ifdef SLIMCV_AVX2
    const bool simd = fixed && channels != 2 && has_avx2();
#endif
    detail::partition(rows, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto* input = src + r * src_width;
            auto* output = dst + r * row_width;
            for (const auto& [first, offset, taps] : plan.ranges) {
                const auto* weights = plan.weights.data() + offset;
                const auto* pixel = input + first * channels;
                if constexpr (!fixed && !Associate) {
                    if (channels == 1) {
                        double sum = 0.0;
                        for (std::size_t k = 0; k < taps; ++k)
                            sum += static_cast<double>(weights[k]) * static_cast<double>(pixel[k]);
                        *output++ = from_double<Intermediate>(sum);
                    } else {
                        double sum[4]{};
                        for (std::size_t k = 0; k < taps; ++k) {
                            const double w = static_cast<double>(weights[k]);
                            const auto* p = pixel + k * channels;
                            for (std::size_t ch = 0; ch < channels; ++ch)
                                sum[ch] += w * static_cast<double>(p[ch]);
                        }
                        for (std::size_t ch = 0; ch < channels; ++ch)
                            *output++ = from_double<Intermediate>(sum[ch]);
                    }
                } else {
                    for (std::size_t ch = 0; ch < channels; ++ch) {
#ifdef SLIMCV_AVX2
                        if constexpr (fixed) {
                            if (simd && taps >= 8) {
                                *output++ = detail::resample_horiz_u8_avx2(pixel + ch, channels, weights, taps);
                                continue;
                            }
                        }
#endif
                        Accumulator sum = fixed ? detail::kHalf : 0;
                        for (std::size_t k = 0; k < taps; ++k) {
                            sum += static_cast<Accumulator>(weights[k]) *
                                   read_sample<Accumulator, Associate>(pixel + k * channels, ch, channels, alpha_shift);
                        }
                        if constexpr (fixed) *output++ = detail::resample_clip_u8(sum);
                        else *output++ = from_double<Intermediate>(sum);
                    }
                }
            }
        }
    });
}

template<bool Alpha, class Intermediate, class Output, class Weight>
void filter_vertical(const Intermediate* src, Output* dst, std::size_t y_min,
                     std::size_t row_width, std::size_t channels,
                     const AxisWeights<Weight>& plan, int workers, int alpha_shift) {
    (void)alpha_shift;
    static constexpr bool fixed = std::is_same_v<Weight, std::int32_t>;
    using Accumulator = std::conditional_t<fixed, std::int64_t, double>;
#ifdef SLIMCV_AVX2
    const bool simd = !Alpha && (fixed || std::is_same_v<Output, float> || std::is_same_v<Output, double>) && has_avx2();
#endif
    detail::partition(plan.ranges.size(), workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t r = begin; r < end; ++r) {
            const auto [first, offset, taps] = plan.ranges[r];
            const auto* weights = plan.weights.data() + offset;
            const auto* input = src + (first - y_min) * row_width;
            auto* output = dst + r * row_width;
            const auto dot = [&](std::size_t j) {
                Accumulator sum = fixed ? detail::kHalf : 0;
                for (std::size_t k = 0; k < taps; ++k) {
                    sum += static_cast<Accumulator>(weights[k]) * input[k * row_width + j];
                }
                return sum;
            };
            if constexpr (Alpha) {
                const auto alpha_channel = channels - 1;
                for (std::size_t j = 0; j < row_width; j += channels) {
                    const auto opacity = dot(j + alpha_channel);
                    const auto a_out = from_double<Output>(alpha_shift ? std::ldexp(opacity, -alpha_shift) : opacity);
                    for (std::size_t ch = 0; ch < alpha_channel; ++ch) {
                        output[j + ch] = a_out == Output{0} ? Output{0}
                                                           : from_double<Output>(dot(j + ch) / opacity);
                    }
                    output[j + alpha_channel] = a_out;
                }
            } else {
                std::size_t j = 0;
#ifdef SLIMCV_AVX2
                if constexpr (fixed) {
                    if (simd) j = detail::resample_vert_u8_avx2(input, output, row_width, weights, taps);
                } else if constexpr (std::is_same_v<Output, float>) {
                    if (simd) j = detail::resample_vert_f32_avx2(input, output, row_width, weights, taps);
                }
#ifdef SLIMCV_WINDOWED_RESAMPLE_SIMD
                else if constexpr (std::is_same_v<Output, double>) {
                    if (simd && row_width >= 4) j = resample_vert_f64_avx2(input, output, row_width, weights, taps);
                }
#endif
#endif
                for (; j < row_width; ++j) {
                    if constexpr (fixed) output[j] = detail::resample_clip_u8(dot(j));
                    else output[j] = from_double<Output>(dot(j));
                }
            }
        }
    });
}

template<class Intermediate, bool Alpha, bool Associate, class Input, class Output>
void resample_filtered(const Input* src, Output* dst, const Axis& y, const Axis& x,
                       std::size_t channels, const Filter& filter, int workers, int alpha_shift) {
    using Weight = std::conditional_t<std::is_same_v<Intermediate, std::uint8_t>, std::int32_t, Intermediate>;
    const auto src_width = checked_product(x.src, channels);
    const auto row_width = checked_product(x.dst, channels);
    const auto horizontal = [&](const Input* input, Intermediate* output, std::size_t rows) {
        with_weights<Weight>(x, filter, [&](const auto& plan) {
            filter_horizontal<Associate>(input, output, rows, src_width, row_width, channels, plan, workers, alpha_shift);
        });
    };

    if constexpr (!Alpha) {
        if (y.is_identity()) {
            if (x.is_identity()) {
                std::memcpy(dst, src, checked_elements<Input>(y.src, row_width) * sizeof(Input));
            } else {
                horizontal(src, dst, y.src);
            }
            return;
        }
    }
    with_weights<Weight>(y, filter, [&](const auto& plan) {
        if constexpr (!Alpha) {
            if (x.is_identity()) {
                filter_vertical<false>(src, dst, 0, row_width, channels, plan, workers, alpha_shift);
                return;
            }
        }
        std::size_t y_min = y.src, y_max = 0;
        for (const auto& range : plan.ranges) {
            y_min = (std::min)(y_min, range.first);
            y_max = (std::max)(y_max, range.first + range.count);
        }
        const auto rows = y_max - y_min;
        std::vector<Intermediate> mid(checked_elements<Intermediate>(rows, row_width));
        horizontal(src + y_min * src_width, mid.data(), rows);
        filter_vertical<Alpha>(mid.data(), dst, y_min, row_width, channels, plan, workers, alpha_shift);
    });
}

template<class T, bool Alpha>
void resize(const T* src, T* dst, const Axis& y, const Axis& x, std::size_t channels,
            const Filter& filter, double gap, int workers, int alpha_shift = 0) {
    using Working = std::conditional_t<Alpha, double, T>;
    if (gap > 1.0) {
        const auto step_x = reduction_step(x, gap), step_y = reduction_step(y, gap);
        if (step_x > 1 || step_y > 1) {
            const auto reduce_x = reduction_axis(x, filter.support, step_x);
            const auto reduce_y = reduction_axis(y, filter.support, step_y);
            if (copy_uniform(src, dst, x.src, y.dst * x.dst, reduced_footprint(y, filter, reduce_y),
                             reduced_footprint(x, filter, reduce_x), channels, Alpha, workers)) return;
            const auto reduced = reduce_box<Working, Alpha>(src, x.src, channels, reduce_y, reduce_x, workers, alpha_shift);
            resample_filtered<Working, Alpha, false>(
                reduced.data(), dst, reduce_y.remap(y), reduce_x.remap(x), channels, filter, workers, alpha_shift);
            return;
        }
    }
    if (copy_uniform(src, dst, x.src, y.dst * x.dst, filter_footprint(y, filter),
                     filter_footprint(x, filter), channels, Alpha, workers)) return;
    resample_filtered<Working, Alpha, Alpha>(src, dst, y, x, channels, filter, workers, alpha_shift);
}

template<class T>
void run(const void* src, void* dst, const Axis& y, const Axis& x, std::size_t channels,
         const Filter& filter, const WindowedResampleOptions& options) {
    const auto src_count = checked_elements<T>(y.src, checked_product(x.src, channels));
    const auto dst_count = checked_elements<T>(y.dst, checked_product(x.dst, channels));
    const auto src_address = reinterpret_cast<std::uintptr_t>(src);
    const auto dst_address = reinterpret_cast<std::uintptr_t>(dst);
    const bool overlap = src_address <= dst_address
        ? dst_address - src_address < src_count * sizeof(T)
        : src_address - dst_address < dst_count * sizeof(T);
    if (overlap) throw std::invalid_argument("windowed resample buffers must be disjoint");

    const int workers = detail::active_workers((std::max)(src_count, dst_count));
    if (options.kernel == ResampleKernel::nearest) {
        resample_nearest(src, dst, y, x, channels * sizeof(T), workers);
        return;
    }

    const auto* input = static_cast<const T*>(src);
    auto* output = static_cast<T*>(dst);
    const bool alpha = options.premultiply_alpha && (channels == 2 || channels == 4);
    if (x.is_identity() && y.is_identity()) {
        std::memcpy(output, input, src_count * sizeof(T));
        if (alpha) {
            detail::partition(src_count / channels, workers, [&](auto begin, auto end, auto) {
                for (auto i = begin; i < end; ++i) {
                    auto* pixel = output + i * channels;
                    if (pixel[channels - 1] == T{0}) std::fill_n(pixel, channels - 1, T{0});
                }
            });
        }
        return;
    }
    if (alpha) {
        int alpha_shift = 0;
        if constexpr (std::is_same_v<T, double>)
            alpha_shift = subnormal_alpha_shift(input, src_count, channels);
        resize<T, true>(input, output, y, x, channels, filter, options.reducing_gap, workers, alpha_shift);
    } else {
        resize<T, false>(input, output, y, x, channels, filter, options.reducing_gap, workers);
    }
}

}  // namespace

void windowed_resample_into(const void* src, void* dst, PixelType type,
                            std::size_t src_h, std::size_t src_w,
                            std::size_t dst_h, std::size_t dst_w,
                            std::size_t channels, const WindowedResampleOptions& options) {
    if (!src || !dst || !src_h || !src_w || !dst_h || !dst_w || channels < 1 || channels > 4) {
        throw std::invalid_argument("windowed resample requires nonempty buffers and 1 to 4 channels");
    }
    if (!std::isfinite(options.reducing_gap) ||
        (options.reducing_gap != 0.0 && options.reducing_gap < 1.0)) {
        throw std::invalid_argument("windowed resample reducing_gap must be zero or at least one");
    }
    const auto x = make_axis(src_w, dst_w, options.crop_x0, options.crop_x1);
    const auto y = make_axis(src_h, dst_h, options.crop_y0, options.crop_y1);
    const auto filter = get_filter(options.kernel);
    switch (type) {
    case PixelType::uint8:
        return run<std::uint8_t>(src, dst, y, x, channels, filter, options);
    case PixelType::float32:
        return run<float>(src, dst, y, x, channels, filter, options);
    case PixelType::float64:
        return run<double>(src, dst, y, x, channels, filter, options);
    default:
        throw std::invalid_argument("windowed resample supports uint8, float32 and float64");
    }
}

}  // namespace slimcv

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
