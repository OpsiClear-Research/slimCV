#include "slimcv/gradient_nd.hpp"
#include "slimcv/image.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "execution.hpp"
#include "gradient_factored.hpp"
#include "gradient_nd_detail.hpp"
#include "image_validation.hpp"
#include "separable_stencil.hpp"
#include "simd.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
#include "pipeline_fp.hpp"
#include <omp.h>
#endif

namespace slimcv {
namespace {
using Shape = std::span<const std::size_t>;
using Weights = std::array<double, 3>;

Weights smoothing(EdgeFilter filter) {
    switch (filter) {
        case EdgeFilter::sobel: return {.25, .5, .25};
        case EdgeFilter::prewitt: return {1./3, 1./3, 1./3};
        case EdgeFilter::scharr: return {3./16, 10./16, 3./16};
        default: throw std::invalid_argument("unsupported edge filter");
    }
}

// A derivative drops the middle slice of the 3^rank neighbourhood. Keep
// its remaining taps in C order: a sequence of rounded separable passes
// changes both cancellation and the support of nonfinite input values.
constexpr std::size_t max_taps = detail::gradient_nd_taps(4);
constexpr std::size_t max_rows = max_taps / 2;
struct Component {
    std::array<std::uint8_t, max_taps> rows;
    std::array<std::ptrdiff_t, max_taps> shifts;
    std::array<double, max_taps> weights;
};

struct Stencil {
    std::array<Component, 4> kernels;
    std::array<std::size_t, 4> strides;
    std::size_t pivot, components, taps;

    Stencil(Shape shape, const Weights& smooth, int axis)
        : pivot(shape.size() - 1), components(axis < 0 ? shape.size() : 1) {
        // Slide along the last varying dimension even for (..., n, 1, 1).
        while (pivot && shape[pivot] == 1) --pivot;
        std::size_t stride = 1, codes = 1, trailing = 1;
        for (auto d = shape.size(); d-- > 0;) {
            if (d == pivot) trailing = codes;
            strides[d] = stride;
            stride *= shape[d];
            codes *= 3;
        }
        taps = 2 * (codes / 3);
        std::array<std::size_t, 4> next{};
        for (std::size_t code = 0; code < codes; ++code) {
            std::array<int, 4> digit;
            auto value = code;
            for (auto d = shape.size(); d-- > 0;) {
                digit[d] = int(value % 3);
                value /= 3;
            }
            // Remove the pivot digit to index the shared row table.
            const auto row = (code / (3 * trailing)) * trailing + code % trailing;
            for (std::size_t i = 0; i < components; ++i) {
                const auto direction = axis < 0 ? i : std::size_t(axis);
                double weight = digit[direction] - 1;
                if (weight == 0) continue;
                for (std::size_t d = 0; d < shape.size(); ++d)
                    if (d != direction) weight *= smooth[digit[d]];
                const auto tap = next[i]++;
                kernels[i].rows[tap] = std::uint8_t(row);
                kernels[i].shifts[tap] = digit[pivot] - 1;
                kernels[i].weights[tap] = weight;
            }
        }
    }

    // Expand one outer coordinate at a time, sharing the mapped halo across
    // all columns and all directions. -1 denotes a constant-padding row.
    void row_starts(std::array<std::ptrdiff_t, max_rows>& rows, Shape shape,
                    std::size_t base, GaussianBorder border) const {
        rows[0] = std::ptrdiff_t(base);
        std::size_t count = 1;
        for (std::size_t d = 0; d < shape.size(); ++d) {
            if (d == pivot) continue;
            const auto x = std::ptrdiff_t((base / strides[d]) % shape[d]);
            const auto [lo, hi] = detail::border_pair(x, 1, shape[d], border);
            for (auto j = count; j-- > 0;) {
                const auto center = rows[j];
                const auto offset = [&](std::ptrdiff_t index) {
                    return center < 0 || index < 0 ? -1 : center + (index - x) * std::ptrdiff_t(strides[d]);
                };
                rows[3*j] = offset(lo);
                rows[3*j+1] = center;
                rows[3*j+2] = offset(hi);
            }
            count *= 3;
        }
    }
};

using detail::gradient_line::fast_input;
using detail::gradient_line::intensity;

template<class F>
void partition_gradient(std::size_t count, std::size_t rank, std::size_t components,
                        std::size_t cols, const F& body) {
    int workers = rank < 3 ? detail::active_workers(count)
                           : detail::gradient_nd_workers(count, rank, components, detail::worker_limit());
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
    if (workers > 1 && omp_in_parallel()) workers = 1;
    // Direct SDK calls can now use a team even for small volumes. Give
    // reused workers the caller's arithmetic controls, as the pipeline does.
    const pipeline::fp::Controls controls(workers > 1 && !pipeline::fp::Controls::current());
#endif
    detail::partition_gradient_rows(count, rank < 3 ? 1 : cols, workers, body);
}

template<class Input, class Output>
void apply_line(const Input* input, Output* output, std::size_t count, GaussianBorder border, double cval) {
    const auto boundary = [&](std::size_t x) {
        const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(x), 1, count, border);
        output[x] = detail::gradient_line::derivative<Output>(
            lo < 0 ? cval : intensity(input[lo]), hi < 0 ? cval : intensity(input[hi]));
    };
    partition_gradient(count, 1, 1, 1, [&](auto x, auto end, auto) {
        if (x == 0) boundary(x++);
        if (x == end) return;
        const auto stop = std::min(end, count - 1);
        detail::gradient_line::interior(input, output, x, stop);
        if (stop < end) boundary(stop);
    });
}

template<class Input, class Output>
void apply(const Input* input, Output* output, [[maybe_unused]] PixelType source,
           Shape shape, std::size_t count, const Stencil& plan, GaussianBorder border, double cval) {
    const auto width = shape[plan.pivot];
    const bool square = plan.components > 1;
    const auto divisor = square ? Output(std::sqrt(double(plan.components))) : Output(1);
#ifdef SLIMCV_AVX2
    const bool vectorized = fast_input<Input> && has_avx2();
#endif
    partition_gradient(count, shape.size(), plan.components, shape.back(), [&](auto begin, auto end, auto) {
        std::array<std::ptrdiff_t, max_rows> starts;
        std::array<const void*, max_taps> rows;
        while (begin < end) {
            const auto start = begin % width, base = begin - start;
            const auto stop = start + std::min(end - begin, width - start);
            plan.row_starts(starts, shape, base, border);
            auto* dst = output + base;
            for (std::size_t i = 0; i < plan.components; ++i) {
                const auto& kernel = plan.kernels[i];
                for (std::size_t t = 0; t < plan.taps; ++t) {
                    const auto at = starts[kernel.rows[t]];
                    rows[t] = at < 0 ? nullptr : input + at;
                }
                const auto scalar = [&](std::size_t x) {
                    const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(x), 1, width, border);
                    const std::ptrdiff_t cols[] = {lo, std::ptrdiff_t(x), hi};
                    double sum = 0;
                    for (std::size_t t = 0; t < plan.taps; ++t) {
                        const auto* row = static_cast<const Input*>(rows[t]);
                        const auto col = cols[1 + kernel.shifts[t]];
                        const double value = row && col >= 0 ? intensity(row[col]) : cval;
                        sum += value * kernel.weights[t];
                    }
                    // Round each component before taking its square, including
                    // float32 inputs whose dot product accumulates in double.
                    auto value = Output(sum);
                    if (square) value *= value;
                    dst[x] = i == 0 ? value : dst[x] + value;
                };
                auto x = start;
                if (x == 0) scalar(x++);
#ifdef SLIMCV_AVX2
                // Farid's ordered sparse dot product accepts arbitrary shifts
                // and coefficients, including null rows for constant borders.
                if (vectorized)
                    x = simd::farid_row(rows.data(), kernel.shifts.data(), kernel.weights.data(),
                                        plan.taps, dst, source, width, x, stop, cval, i == 0, square);
#endif
                for (; x < stop; ++x) scalar(x);
            }
            if (square) {
                auto x = start;
#ifdef SLIMCV_AVX2
                if (vectorized) x += simd::farid_finish(dst + x, stop - x, double(divisor));
#endif
                for (; x < stop; ++x) dst[x] = std::sqrt(dst[x]) / divisor;
            }
            begin = base + stop;
        }
    });
}

template<class Output>
bool separable_sample(double value) {
    const auto mag = std::abs(value);
    const auto max_mag = std::is_same_v<Output, float> ? 65536. : 1e12;
    if (!(mag <= max_mag)) return false;
    if (mag == 0.) return true;
    return mag >= std::sqrt(double(std::numeric_limits<Output>::min()));
}

template<class In>
inline double sample_intensity(In value) {
    if constexpr (std::is_same_v<In, double>) return value;
    else return intensity(value);
}

template<class F>
void partition_separable(std::size_t count, int workers, const F& body) {
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
    if (workers > 1 && omp_in_parallel()) workers = 1;
    const pipeline::fp::Controls controls(workers > 1 && !pipeline::fp::Controls::current());
#endif
    detail::partition(count, workers, body);
}

template<class In>
void smooth_axis_pass(const In* src, double* dst, Shape shape, const std::array<std::size_t, 4>& strides,
                      std::size_t count, std::size_t axis, const Weights& smooth,
                      GaussianBorder border, double cval, int workers) {
    const auto length = shape[axis], stride = strides[axis];
    const double s0 = smooth[0], s1 = smooth[1], s2 = smooth[2];
    const auto eval = [&](double a, double b, double c) {
        return ((0. + a * s0) + b * s1) + c * s2;
    };
    partition_separable(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (stride == 1) {
            while (begin < end) {
                auto x = begin % length;
                const auto base = begin - x, stop = x + std::min(end - begin, length - x);
                const auto* row = src + base;
                auto* out = dst + base;
                const auto edge = [&](std::size_t col) {
                    const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(col), 1, length, border);
                    const double a = lo < 0 ? cval : sample_intensity(row[lo]);
                    const double b = sample_intensity(row[col]);
                    const double c = hi < 0 ? cval : sample_intensity(row[hi]);
                    out[col] = eval(a, b, c);
                };
                if (x == 0 && x < stop) edge(x++);
                const auto interior_end = length > 1 ? std::min(stop, length - 1) : stop;
                for (; x < interior_end; ++x)
                    out[x] = eval(sample_intensity(row[x - 1]), sample_intensity(row[x]),
                                  sample_intensity(row[x + 1]));
                if (x < stop) edge(x++);
                begin = base + stop;
            }
        } else {
            while (begin < end) {
                const auto coord = (begin / stride) % length, inner = begin % stride;
                const auto stop = begin + std::min(end - begin, stride - inner);
                const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(coord), 1, length, border);
                const auto base = begin - coord * stride;
                const auto* p_lo = lo < 0 ? nullptr : src + base + std::size_t(lo) * stride;
                const auto* p_mid = src + begin;
                const auto* p_hi = hi < 0 ? nullptr : src + base + std::size_t(hi) * stride;
                const auto len = stop - begin;
                auto* out = dst + begin;
                if (p_lo && p_hi) {
                    for (std::size_t u = 0; u < len; ++u)
                        out[u] = eval(sample_intensity(p_lo[u]), sample_intensity(p_mid[u]),
                                      sample_intensity(p_hi[u]));
                } else {
                    for (std::size_t u = 0; u < len; ++u) {
                        const double a = p_lo ? sample_intensity(p_lo[u]) : cval;
                        const double b = sample_intensity(p_mid[u]);
                        const double c = p_hi ? sample_intensity(p_hi[u]) : cval;
                        out[u] = eval(a, b, c);
                    }
                }
                begin = stop;
            }
        }
    });
}

template<class In, class Output>
void diff_axis_pass(const In* src, Output* dst, Shape shape, const std::array<std::size_t, 4>& strides,
                    std::size_t count, std::size_t axis, GaussianBorder border, double cval,
                    bool directional, bool first_comp, int workers) {
    const auto length = shape[axis], stride = strides[axis];
    const auto emit = [&](std::size_t idx, double a, double c) {
        auto v = detail::gradient_line::derivative<Output>(a, c);
        if (directional) dst[idx] = v;
        else {
            v *= v;
            dst[idx] = first_comp ? v : dst[idx] + v;
        }
    };
    partition_separable(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (stride == 1) {
            while (begin < end) {
                auto x = begin % length;
                const auto base = begin - x, stop = x + std::min(end - begin, length - x);
                const auto* row = src + base;
                const auto edge = [&](std::size_t col) {
                    const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(col), 1, length, border);
                    emit(base + col, lo < 0 ? cval : sample_intensity(row[lo]),
                         hi < 0 ? cval : sample_intensity(row[hi]));
                };
                if (x == 0 && x < stop) edge(x++);
                const auto interior_end = length > 1 ? std::min(stop, length - 1) : stop;
                for (; x < interior_end; ++x)
                    emit(base + x, sample_intensity(row[x - 1]), sample_intensity(row[x + 1]));
                if (x < stop) edge(x++);
                begin = base + stop;
            }
        } else {
            while (begin < end) {
                const auto coord = (begin / stride) % length, inner = begin % stride;
                const auto stop = begin + std::min(end - begin, stride - inner);
                const auto [lo, hi] = detail::border_pair(std::ptrdiff_t(coord), 1, length, border);
                const auto base = begin - coord * stride;
                const auto* p_lo = lo < 0 ? nullptr : src + base + std::size_t(lo) * stride;
                const auto* p_hi = hi < 0 ? nullptr : src + base + std::size_t(hi) * stride;
                const auto len = stop - begin;
                if (p_lo && p_hi) {
                    for (std::size_t u = 0; u < len; ++u)
                        emit(begin + u, sample_intensity(p_lo[u]), sample_intensity(p_hi[u]));
                } else {
                    for (std::size_t u = 0; u < len; ++u)
                        emit(begin + u, p_lo ? sample_intensity(p_lo[u]) : cval,
                             p_hi ? sample_intensity(p_hi[u]) : cval);
                }
                begin = stop;
            }
        }
    });
}

template<class Input, class Output>
void apply_separable(const Input* input, Output* dst, Shape shape, std::size_t count,
                     const Weights& smooth, int axis, GaussianBorder border, double cval) {
    const auto rank = shape.size();
    std::array<std::size_t, 4> strides{};
    std::size_t stride = 1;
    for (auto d = rank; d-- > 0;) {
        strides[d] = stride;
        stride *= shape[d];
    }
    const int workers = detail::active_workers(count * rank * (axis < 0 ? rank : std::size_t(1)));
    const double smooth_gain = ((0. + smooth[0]) + smooth[1]) + smooth[2];
    const double fill0 = border == GaussianBorder::constant ? cval : 0.;
    const double fill1 = border == GaussianBorder::constant ? fill0 * smooth_gain : 0.;
    const double fill2 = border == GaussianBorder::constant ? fill1 * smooth_gain : 0.;
    const double fill3 = border == GaussianBorder::constant ? fill2 * smooth_gain : 0.;

    if (axis >= 0) {
        const auto target = std::size_t(axis);
        auto buf_a = std::make_unique_for_overwrite<double[]>(count);
        auto buf_b = rank > 2 ? std::make_unique_for_overwrite<double[]>(count) : nullptr;
        const double* cur = nullptr;
        double fill = fill0;
        for (auto d = rank; d-- > 0;) {
            if (d == target) continue;
            auto* out_buf = (cur == buf_a.get()) ? buf_b.get() : buf_a.get();
            if (cur) smooth_axis_pass(cur, out_buf, shape, strides, count, d, smooth, border, fill, workers);
            else smooth_axis_pass(input, out_buf, shape, strides, count, d, smooth, border, fill, workers);
            cur = out_buf;
            if (border == GaussianBorder::constant) fill *= smooth_gain;
        }
        diff_axis_pass(cur, dst, shape, strides, count, target, border, fill, true, true, workers);
        return;
    }

    auto buf_a = std::make_unique_for_overwrite<double[]>(count);
    if (rank == 2) {
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 1, smooth, border, fill0, workers);
        diff_axis_pass(buf_a.get(), dst, shape, strides, count, 0, border, fill1, false, true, workers);
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 0, smooth, border, fill0, workers);
        diff_axis_pass(buf_a.get(), dst, shape, strides, count, 1, border, fill1, false, false, workers);
    } else if (rank == 3) {
        auto buf_b = std::make_unique_for_overwrite<double[]>(count);
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 2, smooth, border, fill0, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 1, smooth, border, fill1, workers);
        diff_axis_pass(buf_b.get(), dst, shape, strides, count, 0, border, fill2, false, true, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 0, smooth, border, fill1, workers);
        diff_axis_pass(buf_b.get(), dst, shape, strides, count, 1, border, fill2, false, false, workers);
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 1, smooth, border, fill0, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 0, smooth, border, fill1, workers);
        diff_axis_pass(buf_b.get(), dst, shape, strides, count, 2, border, fill2, false, false, workers);
    } else {
        auto buf_b = std::make_unique_for_overwrite<double[]>(count);
        auto buf_c = std::make_unique_for_overwrite<double[]>(count);
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 3, smooth, border, fill0, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 2, smooth, border, fill1, workers);
        smooth_axis_pass(buf_b.get(), buf_c.get(), shape, strides, count, 1, smooth, border, fill2, workers);
        diff_axis_pass(buf_c.get(), dst, shape, strides, count, 0, border, fill3, false, true, workers);
        smooth_axis_pass(buf_b.get(), buf_c.get(), shape, strides, count, 0, smooth, border, fill2, workers);
        diff_axis_pass(buf_c.get(), dst, shape, strides, count, 1, border, fill3, false, false, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 1, smooth, border, fill1, workers);
        smooth_axis_pass(buf_b.get(), buf_c.get(), shape, strides, count, 0, smooth, border, fill2, workers);
        diff_axis_pass(buf_c.get(), dst, shape, strides, count, 2, border, fill3, false, false, workers);
        smooth_axis_pass(input, buf_a.get(), shape, strides, count, 2, smooth, border, fill0, workers);
        smooth_axis_pass(buf_a.get(), buf_b.get(), shape, strides, count, 1, smooth, border, fill1, workers);
        smooth_axis_pass(buf_b.get(), buf_c.get(), shape, strides, count, 0, smooth, border, fill2, workers);
        diff_axis_pass(buf_c.get(), dst, shape, strides, count, 3, border, fill3, false, false, workers);
    }
    const auto divisor = Output(std::sqrt(double(rank)));
#ifdef SLIMCV_AVX2
    const bool vectorized = fast_input<Input> && has_avx2();
#endif
    partition_separable(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        auto x = begin;
#ifdef SLIMCV_AVX2
        if (vectorized) x += simd::farid_finish(dst + x, end - x, double(divisor));
#endif
        for (; x < end; ++x) dst[x] = std::sqrt(dst[x]) / divisor;
    });
}
} // namespace

bool detail::try_factored_gradient(const float* src, float* dst, Shape shape, EdgeFilter filter, int workers) {
    if ((shape.size() != 3 && shape.size() != 4) ||
        (filter != EdgeFilter::sobel && filter != EdgeFilter::scharr) ||
        !pipeline::resource::standard_fp()) return false;
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
    if (workers > 1 && omp_in_parallel()) workers = 1;
#endif
#ifdef SLIMCV_AVX2
    if (has_avx2()) return simd::factored_gradient(src, dst, shape, filter, workers);
#endif
    return factored::try_apply<factored::Scalar>(src, dst, shape, filter, workers);
}

void gradient_nd_into(const void* input, void* output, PixelType source, Shape shape,
                      EdgeFilter filter, int axis, GaussianBorder border, double cval) {
    const auto count = detail::image_pixels(shape);
    if (axis < -1 || axis >= int(shape.size())) throw std::invalid_argument("gradient axis out of range");
    if (border < GaussianBorder::reflect || border > GaussianBorder::wrap)
        throw std::invalid_argument("unsupported gradient border");
    const auto smooth = smoothing(filter);
    const auto dispatch = [&]<class Input>(const Input* src) {
        using Output = std::conditional_t<std::is_same_v<Input, float>, float, double>;
        detail::check_image_buffers(src, count * sizeof(Input), alignof(Input),
                                    output, count * sizeof(Output), alignof(Output));
        auto* dst = static_cast<Output*>(output);
        if (shape.size() == 1) return apply_line(src, dst, count, border, cval);
        if constexpr (fast_input<Input>) {
            if (shape.size() == 2 && border == GaussianBorder::reflect)
                return gradient_into(src, dst, shape[0], shape[1], filter, axis);
        }
        if constexpr (std::is_same_v<Input, float>) {
            if (border == GaussianBorder::reflect && axis == -1 &&
                (shape.size() == 3 || shape.size() == 4) &&
                (filter == EdgeFilter::sobel || filter == EdgeFilter::scharr) &&
                detail::try_factored_gradient(src, dst, shape, filter, detail::active_workers(count)))
                return;
        }
        bool separable = shape.size() >= 2 &&
            (axis >= 0 || border != GaussianBorder::reflect) &&
            (border != GaussianBorder::constant || separable_sample<Output>(cval));
        if constexpr (std::is_floating_point_v<Input>) {
            if (separable) {
                separable = std::all_of(src, src + count, [](Input v) {
                    return separable_sample<Output>(double(v));
                });
            }
        }
        if (separable) return apply_separable(src, dst, shape, count, smooth, axis, border, cval);
        apply(src, dst, source, shape, count, Stencil(shape, smooth, axis), border, cval);
    };
    switch (source) {
        case PixelType::boolean: return dispatch(static_cast<const std::byte*>(input));
        case PixelType::uint8: return dispatch(static_cast<const std::uint8_t*>(input));
        case PixelType::int8: return dispatch(static_cast<const std::int8_t*>(input));
        case PixelType::uint16: return dispatch(static_cast<const std::uint16_t*>(input));
        case PixelType::int16: return dispatch(static_cast<const std::int16_t*>(input));
        case PixelType::uint32: return dispatch(static_cast<const std::uint32_t*>(input));
        case PixelType::int32: return dispatch(static_cast<const std::int32_t*>(input));
        case PixelType::uint64: return dispatch(static_cast<const std::uint64_t*>(input));
        case PixelType::int64: return dispatch(static_cast<const std::int64_t*>(input));
        case PixelType::float32: return dispatch(static_cast<const float*>(input));
        case PixelType::float64: return dispatch(static_cast<const double*>(input));
        default: throw std::invalid_argument("unsupported gradient input type");
    }
}

void gradient_nd_into(const void* input, void* output, PixelType source, Shape shape,
                      EdgeFilter filter, int axis) {
    gradient_nd_into(input, output, source, shape, filter, axis, GaussianBorder::reflect, 0.);
}
} // namespace slimcv
