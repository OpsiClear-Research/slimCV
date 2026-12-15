#include "slimcv/parallel_scan.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

template <typename T, bool IsBool = false>
void tilted_integral_typed(const T* src, double* dst, std::size_t rows, std::size_t cols) {
    const std::size_t out_stride = cols + 2;
    std::fill_n(dst, out_stride, 0.0);
    if (rows == 0 || cols == 0) {
        for (std::size_t r = 1; r <= rows; ++r) {
            std::fill_n(dst + r * out_stride, out_stride, 0.0);
        }
        return;
    }

    std::vector<double> prev_row(cols, 0.0);
    std::vector<double> curr_row(cols, 0.0);

    for (std::size_t r = 1; r <= rows; ++r) {
        const T* in_r = src + (r - 1) * cols;
        if constexpr (IsBool) {
            for (std::size_t c = 0; c < cols; ++c) {
                curr_row[c] = (in_r[c] != 0) ? 1.0 : 0.0;
            }
        } else {
            for (std::size_t c = 0; c < cols; ++c) {
                curr_row[c] = static_cast<double>(in_r[c]);
            }
        }

        const double* up1 = dst + (r - 1) * out_stride;
        const double* up2 = (r >= 2) ? (dst + (r - 2) * out_stride) : nullptr;
        double* out = dst + r * out_stride;

        out[0] = up1[1];
        if (r == 1) {
            for (std::size_t c = 1; c <= cols; ++c) {
                out[c] = curr_row[c - 1] + up1[c - 1] + up1[c + 1];
            }
        } else {
            for (std::size_t c = 1; c <= cols; ++c) {
                out[c] = curr_row[c - 1] + prev_row[c - 1] + up1[c - 1] + up1[c + 1] - up2[c];
            }
        }
        out[cols + 1] = up1[cols];

        prev_row.swap(curr_row);
    }
}

template <typename T, bool IsBool = false>
inline double to_f64(T v) noexcept {
    if constexpr (IsBool) {
        return (v != 0) ? 1.0 : 0.0;
    } else {
        return static_cast<double>(v);
    }
}

template <typename T, bool IsBool = false>
void compute_ranges_typed(
    const T* data,
    std::size_t num_samples,
    std::size_t dims,
    const std::uint8_t* mask,
    std::vector<std::pair<double, double>>& out_ranges) {
    out_ranges.assign(dims, {std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()});
    for (std::size_t i = 0; i < num_samples; ++i) {
        if (mask && mask[i] == 0) {
            continue;
        }
        const T* row = data + i * dims;
        for (std::size_t d = 0; d < dims; ++d) {
            const double v = to_f64<T, IsBool>(row[d]);
            if (std::isfinite(v)) {
                out_ranges[d].first = std::min(out_ranges[d].first, v);
                out_ranges[d].second = std::max(out_ranges[d].second, v);
            }
        }
    }
    for (std::size_t d = 0; d < dims; ++d) {
        if (!std::isfinite(out_ranges[d].first) || !std::isfinite(out_ranges[d].second) ||
            out_ranges[d].first > out_ranges[d].second) {
            out_ranges[d] = {0.0, 1.0};
        } else if (out_ranges[d].first == out_ranges[d].second) {
            out_ranges[d].first -= 0.5;
            out_ranges[d].second += 0.5;
        }
    }
}

inline std::size_t bin_index(
    double v,
    double low,
    double inv_span,
    std::size_t nb,
    const double* edges) noexcept {
    const double scaled = (v - low) * inv_span;
    std::size_t idx = (scaled <= 0.0) ? 0
        : (scaled >= static_cast<double>(nb) ? (nb - 1) : static_cast<std::size_t>(scaled));
    while (idx + 1 < nb && v >= edges[idx + 1]) {
        ++idx;
    }
    while (idx > 0 && v < edges[idx]) {
        --idx;
    }
    return idx;
}

template <typename T, bool IsBool = false>
HistogramNDResult histogram_nd_impl(
    const T* data,
    std::size_t num_samples,
    std::size_t dims,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges,
    const std::uint8_t* mask,
    bool density) {
    HistogramNDResult res;
    res.bins = bins;

    std::size_t total_bins = 1;
    for (std::size_t d = 0; d < dims; ++d) {
        if (bins[d] == 0) {
            throw std::invalid_argument("histogram_nd bins must be positive");
        }
        if (total_bins > std::numeric_limits<std::size_t>::max() / bins[d]) {
            throw std::overflow_error("histogram_nd total bin count overflows");
        }
        total_bins *= bins[d];
    }

    std::vector<std::pair<double, double>> eff_ranges;
    if (ranges != nullptr) {
        if (ranges->size() != dims) {
            throw std::invalid_argument("ranges length must match feature dimension");
        }
        eff_ranges = *ranges;
        for (std::size_t d = 0; d < dims; ++d) {
            const double lo = eff_ranges[d].first;
            const double hi = eff_ranges[d].second;
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
                throw std::invalid_argument("invalid range [low, high] in histogram_nd");
            }
            if (lo == hi) {
                eff_ranges[d].first -= 0.5;
                eff_ranges[d].second += 0.5;
            }
        }
    } else {
        compute_ranges_typed<T, IsBool>(data, num_samples, dims, mask, eff_ranges);
    }

    res.edges.resize(dims);
    std::vector<double> inv_spans(dims);
    std::vector<std::size_t> bin_strides(dims, 1);
    for (std::size_t d = dims; d-- > 1;) {
        bin_strides[d - 1] = bin_strides[d] * bins[d];
    }
    for (std::size_t d = 0; d < dims; ++d) {
        const double lo = eff_ranges[d].first;
        const double hi = eff_ranges[d].second;
        const std::size_t nb = bins[d];
        res.edges[d].resize(nb + 1);
        for (std::size_t k = 0; k < nb; ++k) {
            res.edges[d][k] = lo + (static_cast<double>(k) / static_cast<double>(nb)) * (hi - lo);
        }
        res.edges[d][nb] = hi;
        inv_spans[d] = static_cast<double>(nb) / (hi - lo);
    }

    res.hist.assign(total_bins, 0.0);
    if (num_samples > 0) {
        const int workers = (total_bins <= (std::size_t{1} << 20))
            ? detail::active_workers(num_samples * dims)
            : 1;
        if (workers <= 1) {
            for (std::size_t i = 0; i < num_samples; ++i) {
                if (mask && mask[i] == 0) continue;
                const T* row = data + i * dims;
                std::size_t flat = 0;
                bool ok = true;
                for (std::size_t d = 0; d < dims; ++d) {
                    const double v = to_f64<T, IsBool>(row[d]);
                    const double lo = eff_ranges[d].first;
                    const double hi = eff_ranges[d].second;
                    if (!std::isfinite(v) || v < lo || v > hi) {
                        ok = false;
                        break;
                    }
                    const std::size_t b = bin_index(v, lo, inv_spans[d], bins[d], res.edges[d].data());
                    flat += b * bin_strides[d];
                }
                if (ok) {
                    res.hist[flat] += 1.0;
                }
            }
        } else {
            std::vector<std::vector<double>> locals(static_cast<std::size_t>(workers));
            for (auto& buf : locals) {
                buf.assign(total_bins, 0.0);
            }
            detail::partition(num_samples, workers, [&](std::size_t begin, std::size_t end, std::size_t wid) {
                double* loc = locals[wid].data();
                for (std::size_t i = begin; i < end; ++i) {
                    if (mask && mask[i] == 0) continue;
                    const T* row = data + i * dims;
                    std::size_t flat = 0;
                    bool ok = true;
                    for (std::size_t d = 0; d < dims; ++d) {
                        const double v = to_f64<T, IsBool>(row[d]);
                        const double lo = eff_ranges[d].first;
                        const double hi = eff_ranges[d].second;
                        if (!std::isfinite(v) || v < lo || v > hi) {
                            ok = false;
                            break;
                        }
                        const std::size_t b = bin_index(v, lo, inv_spans[d], bins[d], res.edges[d].data());
                        flat += b * bin_strides[d];
                    }
                    if (ok) {
                        loc[flat] += 1.0;
                    }
                }
            });
            for (int w = 0; w < workers; ++w) {
                const double* loc = locals[static_cast<std::size_t>(w)].data();
                for (std::size_t k = 0; k < total_bins; ++k) {
                    res.hist[k] += loc[k];
                }
            }
        }
    }

    if (density) {
        double total_count = 0.0;
        for (double c : res.hist) {
            total_count += c;
        }
        double bin_vol = 1.0;
        for (std::size_t d = 0; d < dims; ++d) {
            bin_vol *= (eff_ranges[d].second - eff_ranges[d].first) / static_cast<double>(bins[d]);
        }
        if (total_count > 0.0 && bin_vol > 0.0) {
            const double factor = 1.0 / (total_count * bin_vol);
            for (double& c : res.hist) {
                c *= factor;
            }
        }
    }

    return res;
}

template <typename T, bool IsBool = false>
void backproject_histogram_impl(
    const T* data,
    std::size_t num_pixels,
    std::size_t dims,
    const double* hist,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges,
    double scale,
    double* output) {
    if (num_pixels == 0) {
        return;
    }

    std::vector<std::pair<double, double>> eff_ranges;
    if (ranges != nullptr) {
        if (ranges->size() != dims) {
            throw std::invalid_argument("ranges length must match feature dimension");
        }
        eff_ranges = *ranges;
        for (std::size_t d = 0; d < dims; ++d) {
            const double lo = eff_ranges[d].first;
            const double hi = eff_ranges[d].second;
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
                throw std::invalid_argument("invalid range [low, high] in backproject_histogram");
            }
            if (lo == hi) {
                eff_ranges[d].first -= 0.5;
                eff_ranges[d].second += 0.5;
            }
        }
    } else {
        compute_ranges_typed<T, IsBool>(data, num_pixels, dims, nullptr, eff_ranges);
    }

    std::vector<std::vector<double>> edges(dims);
    std::vector<double> inv_spans(dims);
    std::vector<std::size_t> bin_strides(dims, 1);
    for (std::size_t d = dims; d-- > 1;) {
        bin_strides[d - 1] = bin_strides[d] * bins[d];
    }
    for (std::size_t d = 0; d < dims; ++d) {
        if (bins[d] == 0) {
            throw std::invalid_argument("hist bins must be positive");
        }
        const double lo = eff_ranges[d].first;
        const double hi = eff_ranges[d].second;
        const std::size_t nb = bins[d];
        edges[d].resize(nb + 1);
        for (std::size_t k = 0; k < nb; ++k) {
            edges[d][k] = lo + (static_cast<double>(k) / static_cast<double>(nb)) * (hi - lo);
        }
        edges[d][nb] = hi;
        inv_spans[d] = static_cast<double>(nb) / (hi - lo);
    }

    const int workers = detail::active_workers(num_pixels * dims);
    detail::partition(num_pixels, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const T* row = data + i * dims;
            std::size_t flat = 0;
            bool ok = true;
            for (std::size_t d = 0; d < dims; ++d) {
                const double v = to_f64<T, IsBool>(row[d]);
                const double lo = eff_ranges[d].first;
                const double hi = eff_ranges[d].second;
                if (!std::isfinite(v) || v < lo || v > hi) {
                    ok = false;
                    break;
                }
                const std::size_t b = bin_index(v, lo, inv_spans[d], bins[d], edges[d].data());
                flat += b * bin_strides[d];
            }
            output[i] = ok ? (scale * hist[flat]) : 0.0;
        }
    });
}

} // namespace

void tilted_integral_image_into(
    const void* input,
    double* output,
    PixelType dtype,
    std::size_t rows,
    std::size_t cols) {
    if (!output) {
        throw std::invalid_argument("tilted_integral_image output must be nonnull");
    }
    if (rows > 0 && cols > 0 && !input) {
        throw std::invalid_argument("tilted_integral_image input must be nonnull");
    }
    switch (dtype) {
        case PixelType::boolean:
            tilted_integral_typed<std::uint8_t, true>(static_cast<const std::uint8_t*>(input), output, rows, cols);
            return;
        case PixelType::uint8:
            tilted_integral_typed(static_cast<const std::uint8_t*>(input), output, rows, cols);
            return;
        case PixelType::int8:
            tilted_integral_typed(static_cast<const std::int8_t*>(input), output, rows, cols);
            return;
        case PixelType::uint16:
            tilted_integral_typed(static_cast<const std::uint16_t*>(input), output, rows, cols);
            return;
        case PixelType::int16:
            tilted_integral_typed(static_cast<const std::int16_t*>(input), output, rows, cols);
            return;
        case PixelType::uint32:
            tilted_integral_typed(static_cast<const std::uint32_t*>(input), output, rows, cols);
            return;
        case PixelType::int32:
            tilted_integral_typed(static_cast<const std::int32_t*>(input), output, rows, cols);
            return;
        case PixelType::uint64:
            tilted_integral_typed(static_cast<const std::uint64_t*>(input), output, rows, cols);
            return;
        case PixelType::int64:
            tilted_integral_typed(static_cast<const std::int64_t*>(input), output, rows, cols);
            return;
        case PixelType::float32:
            tilted_integral_typed(static_cast<const float*>(input), output, rows, cols);
            return;
        case PixelType::float64:
            tilted_integral_typed(static_cast<const double*>(input), output, rows, cols);
            return;
    }
    throw std::invalid_argument("unsupported image dtype for tilted_integral_image");
}

HistogramNDResult histogram_nd_typed(
    const void* input,
    PixelType dtype,
    std::size_t num_samples,
    std::size_t dims,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges,
    const std::uint8_t* mask,
    bool density) {
    if (dims == 0 || bins.size() != dims) {
        throw std::invalid_argument("bins length must match feature dimension");
    }
    if (num_samples > 0 && !input) {
        throw std::invalid_argument("histogram_nd input must be nonnull");
    }
    switch (dtype) {
        case PixelType::boolean:
            return histogram_nd_impl<std::uint8_t, true>(static_cast<const std::uint8_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::uint8:
            return histogram_nd_impl(static_cast<const std::uint8_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::int8:
            return histogram_nd_impl(static_cast<const std::int8_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::uint16:
            return histogram_nd_impl(static_cast<const std::uint16_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::int16:
            return histogram_nd_impl(static_cast<const std::int16_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::uint32:
            return histogram_nd_impl(static_cast<const std::uint32_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::int32:
            return histogram_nd_impl(static_cast<const std::int32_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::uint64:
            return histogram_nd_impl(static_cast<const std::uint64_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::int64:
            return histogram_nd_impl(static_cast<const std::int64_t*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::float32:
            return histogram_nd_impl(static_cast<const float*>(input), num_samples, dims, bins, ranges, mask, density);
        case PixelType::float64:
            return histogram_nd_impl(static_cast<const double*>(input), num_samples, dims, bins, ranges, mask, density);
    }
    throw std::invalid_argument("unsupported image dtype for histogram_nd");
}

void backproject_histogram_typed(
    const void* image,
    PixelType image_dtype,
    std::size_t num_pixels,
    std::size_t dims,
    const double* hist,
    const std::vector<std::size_t>& bins,
    const std::vector<std::pair<double, double>>* ranges,
    double scale,
    double* output) {
    if (dims == 0 || bins.size() != dims) {
        throw std::invalid_argument("hist rank must match image feature dimension");
    }
    if (num_pixels > 0 && (!image || !hist || !output)) {
        throw std::invalid_argument("backproject_histogram pointers must be nonnull");
    }
    switch (image_dtype) {
        case PixelType::boolean:
            backproject_histogram_impl<std::uint8_t, true>(static_cast<const std::uint8_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::uint8:
            backproject_histogram_impl(static_cast<const std::uint8_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::int8:
            backproject_histogram_impl(static_cast<const std::int8_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::uint16:
            backproject_histogram_impl(static_cast<const std::uint16_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::int16:
            backproject_histogram_impl(static_cast<const std::int16_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::uint32:
            backproject_histogram_impl(static_cast<const std::uint32_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::int32:
            backproject_histogram_impl(static_cast<const std::int32_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::uint64:
            backproject_histogram_impl(static_cast<const std::uint64_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::int64:
            backproject_histogram_impl(static_cast<const std::int64_t*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::float32:
            backproject_histogram_impl(static_cast<const float*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
        case PixelType::float64:
            backproject_histogram_impl(static_cast<const double*>(image), num_pixels, dims, hist, bins, ranges, scale, output);
            return;
    }
    throw std::invalid_argument("unsupported image dtype for backproject_histogram");
}

} // namespace slimcv
