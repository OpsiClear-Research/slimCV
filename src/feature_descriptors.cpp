#include "slimcv/feature_descriptors.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/image.hpp"

#include "border_index.hpp"
#include "execution.hpp"
#include "fft_internal.hpp"
#include "simd.hpp"
#include "slimcv/draw_coordinates.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {
constexpr double pi = 3.14159265358979323846;

struct LinearSample {
    int low, high;
    double weight;
};

std::vector<LinearSample> samples(int count, const std::vector<double>& offsets) {
    std::vector<LinearSample> result;
    result.reserve(count * offsets.size());
    for (int i = 0; i < count; ++i) {
        for (const double offset : offsets) {
            const double position = i + offset;
            const auto low = static_cast<int>(std::floor(position));
            result.push_back({low, static_cast<int>(std::ceil(position)), position - low});
        }
    }
    return result;
}

template<LbpMethod Method>
void lbp_rows(const std::uint8_t* image, int rows, int cols, int points, int margin,
              const std::vector<LinearSample>& y, const std::vector<LinearSample>& x,
              double* output) {
    detail::partition(static_cast<std::size_t>(rows),
                      detail::active_workers(static_cast<std::size_t>(rows) * cols),
                      [&](auto begin, auto end, auto) {
        for (auto yi = begin; yi < end; ++yi) {
            const auto* vertical = y.data() + yi * points;
            // Resolve row pointers once per row and point, and use null for padding.
            std::array<const std::uint8_t*, 64> top{}, bottom{};
            for (int p = 0; p < points; ++p) {
                if (vertical[p].low >= 0 && vertical[p].low < rows)
                    top[p] = image + static_cast<std::size_t>(vertical[p].low) * cols;
                if (vertical[p].high >= 0 && vertical[p].high < rows)
                    bottom[p] = image + static_cast<std::size_t>(vertical[p].high) * cols;
            }
            const auto* current = image + yi * cols;
            auto* dest = output + yi * cols;
            auto row_pixels = [&](auto interior, int first, int last) {
                for (int xi = first; xi < last; ++xi) {
                    const auto* horizontal = x.data() + std::size_t(xi) * points;
                    double sum = 0, squares = 0;
                    unsigned code = 0;
                    int ones = 0, changes = 0, first_one = -1, first_zero = -1;
                    bool previous = false;
                    for (int p = 0; p < points; ++p) {
                        const auto& col = horizontal[p];
                        const auto get = [&](const std::uint8_t* row, int index) -> double {
                            if constexpr (!std::remove_cvref_t<decltype(interior)>::value) {
                                if (!row || index < 0 || index >= cols) return 0;
                            }
                            return row[index];
                        };
                        const double upper = (1 - col.weight) * get(top[p], col.low) +
                                             col.weight * get(top[p], col.high);
                        const double lower = (1 - col.weight) * get(bottom[p], col.low) +
                                             col.weight * get(bottom[p], col.high);
                        const double v = (1 - vertical[p].weight) * upper + vertical[p].weight * lower;
                        if constexpr (Method == LbpMethod::variance) {
                            sum += v;
                            squares += v * v;
                        } else {
                            const bool bit = v >= current[xi];
                            if constexpr (Method == LbpMethod::standard || Method == LbpMethod::rotation) {
                                code |= static_cast<unsigned>(bit) << p;
                            } else {
                                ones += bit;
                                changes += (p != 0 && bit != previous);
                                previous = bit;
                                if constexpr (Method == LbpMethod::oriented_uniform) {
                                    if (bit && first_one < 0) first_one = p;
                                    if (!bit && first_zero < 0) first_zero = p;
                                }
                            }
                        }
                    }
                    if constexpr (Method == LbpMethod::variance) {
                        const double variance = (squares - sum * sum / points) / points;
                        dest[xi] = variance != 0 ? variance : std::numeric_limits<double>::quiet_NaN();
                    } else if constexpr (Method == LbpMethod::uniform) {
                        dest[xi] = changes <= 2 ? ones : points + 1;
                    } else if constexpr (Method == LbpMethod::oriented_uniform) {
                        const int fixed = points * (points - 1);
                        if (changes > 2) dest[xi] = fixed + 2;
                        else if (!ones) dest[xi] = 0;
                        else if (ones == points) dest[xi] = fixed + 1;
                        else dest[xi] = 1 + (ones - 1) * points +
                                        (first_one == 0 ? ones - first_zero : points - first_one);
                    } else {
                        unsigned minimum = code;
                        if constexpr (Method == LbpMethod::rotation) {
                            for (int p = 1; p < points; ++p) {
                                code = (code >> 1) | ((code & 1U) << (points - 1));
                                minimum = std::min(minimum, code);
                            }
                        }
                        dest[xi] = minimum;
                    }
                }
            };
            if (yi >= static_cast<std::size_t>(margin) &&
                yi < static_cast<std::size_t>(rows - margin) && margin < cols - margin) {
                row_pixels(std::false_type{}, 0, margin);
                row_pixels(std::true_type{}, margin, cols - margin);
                row_pixels(std::false_type{}, cols - margin, cols);
            } else {
                row_pixels(std::false_type{}, 0, cols);
            }
        }
    });
}

template<class Int>
Int fast_extent(Int extent) {
    for (;; ++extent) {
        auto remaining = extent;
        for (const int prime : {2, 3, 5}) {
            while (remaining % prime == 0) remaining /= prime;
        }
        if (remaining == 1) return extent;
    }
}

template<class T>
void correlate(const T* image, const T* pattern, int rows, int cols, int ph, int pw,
               int oh, int ow, T* output) {
    // The wrapped tail of circular convolution only affects the leading
    // ph-1 rows or pw-1 columns, which the valid crop discards.
    const std::vector<std::size_t> dims{std::size_t(fast_extent(rows)),
                                        std::size_t(fast_extent(cols))};
    const std::vector<std::size_t> axes{0, 1};
    const auto stride = dims[1];
    std::vector<T> space(dims[0] * stride);
    const auto frequency_count = dims[0] * (stride / 2 + 1);
    std::vector<std::complex<T>> spectrum(frequency_count), kernel(frequency_count);
    const int workers = detail::active_workers(std::size_t(rows) * cols);
    for (int r = 0; r < rows; ++r)
        std::copy_n(image + std::size_t(r) * cols, cols, space.data() + r * stride);
    detail::fft_r2c(dims, axes, space.data(), spectrum.data(), workers);
    std::fill(space.begin(), space.end(), T{0});
    for (int r = 0; r < ph; ++r) {
        for (int c = 0; c < pw; ++c)
            space[r * stride + c] = pattern[std::size_t(ph - 1 - r) * pw + (pw - 1 - c)];
    }
    detail::fft_r2c(dims, axes, space.data(), kernel.data(), workers);
    for (std::size_t i = 0; i < frequency_count; ++i) spectrum[i] *= kernel[i];
    detail::fft_c2r(dims, axes, spectrum.data(), space.data(), workers);
    for (int r = 0; r < oh; ++r)
        std::copy_n(space.data() + (r + ph - 1) * stride + pw - 1, ow, output + std::size_t(r) * ow);
}

void vertical_gradient_row(const float* image, int rows, int cols, int r, float* dest) {
    const auto* row = image + std::size_t(r) * cols;
    const auto* prev = r > 0 ? row - cols : row;
    const auto* next = r + 1 < rows ? row + cols : row;
    const float weight = r > 0 && r + 1 < rows ? 0.5f : 1.0f;
    for (int c = 0; c < cols; ++c) dest[c] = (next[c] - prev[c]) * weight;
}

float horizontal_difference(const float* row, int cols, int c) {
    const int prev = c > 0 ? c - 1 : c;
    const int next = c + 1 < cols ? c + 1 : c;
    const float weight = c > 0 && c + 1 < cols ? 0.5f : 1.0f;
    return (row[next] - row[prev]) * weight;
}
} // namespace

void local_binary_pattern_into(const std::uint8_t* image, int rows, int cols,
                               int points, double radius, LbpMethod method, double* output) {
    if (rows < 0 || cols < 0 || points <= 0 || points > 64 ||
        !std::isfinite(radius) || radius < 0 || radius > 1e6)
        throw std::invalid_argument("Invalid local_binary_pattern arguments");
    if ((method == LbpMethod::standard || method == LbpMethod::rotation) && points > 31)
        throw std::invalid_argument("standard and rotation LBP require at most 31 points");
    if (rows == 0 || cols == 0) return;
    if (!image || !output)
        throw std::invalid_argument("Invalid local_binary_pattern buffer");
    std::vector<double> dy(points), dx(points);
    for (int p = 0; p < points; ++p) {
        const double angle = 2 * pi * p / points;
        dy[p] = std::nearbyint(-radius * std::sin(angle) * 1e5) / 1e5;
        dx[p] = std::nearbyint(radius * std::cos(angle) * 1e5) / 1e5;
    }
    const auto y = samples(rows, dy);
    const auto x = samples(cols, dx);
    const auto margin = static_cast<int>(std::ceil(radius));
    switch (method) {
        case LbpMethod::standard: lbp_rows<LbpMethod::standard>(image, rows, cols, points, margin, y, x, output); break;
        case LbpMethod::rotation: lbp_rows<LbpMethod::rotation>(image, rows, cols, points, margin, y, x, output); break;
        case LbpMethod::uniform: lbp_rows<LbpMethod::uniform>(image, rows, cols, points, margin, y, x, output); break;
        case LbpMethod::oriented_uniform: lbp_rows<LbpMethod::oriented_uniform>(image, rows, cols, points, margin, y, x, output); break;
        case LbpMethod::variance: lbp_rows<LbpMethod::variance>(image, rows, cols, points, margin, y, x, output); break;
    }
}

int multiblock_lbp(const float* integral, int cols, int row, int col, int width, int height) {
    auto sum = [&](int r, int c) {
        const auto* bottom = integral + std::size_t(r + height - 1) * cols;
        float value = bottom[c + width - 1];
        const auto* top = r > 0 ? integral + std::size_t(r - 1) * cols : nullptr;
        if (top && c > 0) value += top[c - 1];
        if (top) value -= top[c + width - 1];
        if (c > 0) value -= bottom[c - 1];
        return value;
    };
    const float center = sum(row + height, col + width);
    constexpr int dr[] = {0, 0, 0, 1, 2, 2, 2, 1};
    constexpr int dc[] = {0, 1, 2, 2, 2, 1, 0, 0};
    int code = 0;
    for (int p = 0; p < 8; ++p)
        code = (code << 1) | (sum(row + dr[p] * height, col + dc[p] * width) >= center);
    return code;
}

template<class Input, class Output>
void hog_into(const Input* image, const HogOptions& o, Output* features, Output* visualization) {
    if (o.rows < 0 || o.cols < 0 || o.channels <= 0 ||
        o.cell_rows <= 0 || o.cell_cols <= 0 ||
        o.block_rows <= 0 || o.block_cols <= 0 || o.orientations <= 0)
        throw std::invalid_argument("Invalid HOG options");
    if (visualization && (o.cell_rows < 2 || o.cell_cols < 2))
        throw std::invalid_argument("HOG visualization requires cell size at least 2x2");
    if (o.rows == 0 || o.cols == 0) return;
    if (!image) throw std::invalid_argument("Invalid HOG image buffer");
    const int cell_rows = o.rows / o.cell_rows, cell_cols = o.cols / o.cell_cols;
    const int block_rows = cell_rows - o.block_rows + 1, block_cols = cell_cols - o.block_cols + 1;
    const std::size_t block_size = std::size_t(o.block_rows) * o.block_cols * o.orientations;
    const double interval = 180.0 / o.orientations;
    const float cell_area = static_cast<float>(o.cell_rows * o.cell_cols);
    const int workers = detail::active_workers(std::size_t(o.rows) * o.cols);
    std::vector<double> histogram(std::size_t(cell_rows) * cell_cols * o.orientations);
    detail::partition(std::size_t(cell_rows), workers, [&](auto begin, auto end, auto) {
        std::vector<float> totals(o.orientations);
        const int row_stride = o.cols * o.channels;
        for (auto r = begin; r < end; ++r) {
            for (int c = 0; c < cell_cols; ++c) {
                std::fill(totals.begin(), totals.end(), 0.0f);
                for (int ry = 0; ry < o.cell_rows; ++ry) {
                    const auto y = r * o.cell_rows + ry;
                    const auto* row = image + y * row_stride;
                    const bool vertical_interior = y > 0 && y + 1 < std::size_t(o.rows);
                    const auto* p = row + c * o.cell_cols * o.channels;
                    for (int cx = 0; cx < o.cell_cols; ++cx) {
                        const int x = c * o.cell_cols + cx;
                        const bool horizontal_interior = x > 0 && x + 1 < o.cols;
                        double best_x = 0, best_y = 0, best = -1, best_mag = 0, best_root = 0;
                        for (int ch = 0; ch < o.channels; ++ch) {
                            const Output dy = vertical_interior
                                ? Output(p[ch + row_stride]) - Output(p[ch - row_stride]) : Output{0};
                            const Output dx = horizontal_interior
                                ? Output(p[ch + o.channels]) - Output(p[ch - o.channels]) : Output{0};
                            const double magnitude = double(dx) * dx + double(dy) * dy;
                            double root = 0;
                            double selection = magnitude;
                            if constexpr (std::is_same_v<Output, float>) {
                                if (o.channels > 1) {
                                    root = std::sqrt(magnitude);
                                    selection = double(static_cast<float>(root));
                                }
                            }
                            if (selection > best) {
                                best = selection;
                                best_mag = magnitude;
                                best_root = root;
                                best_x = dx;
                                best_y = dy;
                            }
                        }
                        if (best > 0) {
                            double degrees = std::atan2(best_y, best_x) * (180.0 / pi);
                            if (degrees < 0) degrees += 180;
                            else if (degrees >= 180) degrees -= 180;
                            auto bin = std::min(o.orientations - 1, static_cast<int>(degrees / interval));
                            if (bin > 0 && degrees < bin * interval) --bin;
                            if (bin + 1 < o.orientations && degrees >= (bin + 1) * interval) ++bin;
                            if (degrees < (bin + 1) * interval) {
                                double mag;
                                if constexpr (std::is_same_v<Output, float>) {
                                    mag = o.channels > 1 ? best_root
                                        : ((std::isfinite(best_mag) && best_mag >= 1e-300)
                                           ? std::sqrt(best_mag) : std::hypot(best_x, best_y));
                                } else {
                                    (void)best_root;
                                    mag = (std::isfinite(best_mag) && best_mag >= 1e-300)
                                        ? std::sqrt(best_mag) : std::hypot(best_x, best_y);
                                }
                                totals[bin] = static_cast<float>(totals[bin] + mag);
                            }
                        }
                        p += o.channels;
                    }
                }
                auto* dest = histogram.data() + (r * cell_cols + c) * o.orientations;
                for (int i = 0; i < o.orientations; ++i)
                    dest[i] = totals[i] / cell_area;
            }
        }
    });

    if (visualization) {
        std::fill_n(visualization, std::size_t(o.rows) * o.cols, Output{0});
        const auto radius = std::min(o.cell_rows, o.cell_cols) / 2 - 1;
        std::vector<double> dy(o.orientations), dx(o.orientations);
        for (int i = 0; i < o.orientations; ++i) {
            const double angle = pi * (i + 0.5) / o.orientations;
            dy[i] = radius * std::cos(angle);
            dx[i] = radius * std::sin(angle);
        }
        std::vector<std::intptr_t> yr(2 * radius + 1), xr(2 * radius + 1);
        for (int r = 0; r < cell_rows; ++r) {
            for (int c = 0; c < cell_cols; ++c) {
                const double cy = r * o.cell_rows + o.cell_rows / 2;
                const double cx = c * o.cell_cols + o.cell_cols / 2;
                for (int i = 0; i < o.orientations; ++i) {
                    const auto y0 = static_cast<std::intptr_t>(cy - dy[i]), y1 = static_cast<std::intptr_t>(cy + dy[i]);
                    const auto x0 = static_cast<std::intptr_t>(cx + dx[i]), x1 = static_cast<std::intptr_t>(cx - dx[i]);
                    const auto count = std::max(std::abs(y0 - y1), std::abs(x0 - x1)) + 1;
                    detail::draw_line_into(y0, x0, y1, x1, {yr.data(), xr.data(), 1, 1}, 1);
                    const auto value = histogram[(std::size_t(r) * cell_cols + c) * o.orientations + i];
                    for (std::intptr_t p = 0; p < count; ++p) {
                        auto& pixel = visualization[yr[p] * o.cols + xr[p]];
                        pixel = static_cast<Output>(pixel + value);
                    }
                }
            }
        }
    }

    if (block_rows <= 0 || block_cols <= 0) return;
    const bool l1 = o.norm == HogNorm::l1 || o.norm == HogNorm::l1_sqrt;
    detail::partition(std::size_t(block_rows), workers, [&](auto begin, auto end, auto) {
        std::vector<double> values(block_size);
        for (auto r = begin; r < end; ++r) {
            for (int c = 0; c < block_cols; ++c) {
                auto* dest = features + (r * block_cols + c) * block_size;
                for (int br = 0; br < o.block_rows; ++br) {
                    const auto* source = histogram.data() + ((r + br) * cell_cols + c) * o.orientations;
                    std::copy_n(source, o.block_cols * o.orientations,
                                values.data() + std::size_t(br) * o.block_cols * o.orientations);
                }
                double total = 0;
                for (const auto v : values) total += l1 ? v : v * v;
                double divisor = l1 ? total + 1e-5 : std::sqrt(total + 1e-10);
                if (o.norm == HogNorm::l2_hys) {
                    total = 0;
                    for (auto& v : values) {
                        v = std::min(v / divisor, 0.2);
                        total += v * v;
                    }
                    divisor = std::sqrt(total + 1e-10);
                }
                for (std::size_t i = 0; i < block_size; ++i) {
                    const double v = values[i] / divisor;
                    dest[i] = static_cast<Output>(o.norm == HogNorm::l1_sqrt ? std::sqrt(v) : v);
                }
            }
        }
    });
}

namespace {

struct DaisyRowSample {
    int row, column;
    std::size_t descriptor_offset;
};

struct DaisyScale {
    double sigma;
    std::vector<DaisyRowSample> samples;
    std::vector<double> weights;
    std::vector<std::size_t> row_starts;
    std::vector<int> top, bottom, left, right;

    DaisyScale(double sigma, int rows, int cols) : sigma(sigma) {
        if (!std::isfinite(sigma) || sigma < 0)
            throw std::invalid_argument("sigma and truncate must be finite and nonnegative");
        const auto reach = std::floor(4 * sigma + 0.5);
        if (!std::isfinite(reach) || reach > 100000)
            throw std::invalid_argument("Gaussian radius exceeds the supported limit (100000)");
        const auto radius = static_cast<int>(reach);
        if (radius == 0) return;
        weights.reserve(2 * radius + 1);
        double sum = 0;
        for (int i = -radius; i <= radius; ++i) {
            const double distance = double(i) / sigma;
            const double weight = std::exp(-0.5 * distance * distance);
            weights.push_back(weight);
            sum += weight;
        }
        for (auto& weight : weights) weight /= sum;

        constexpr auto border = GaussianBorder::reflect;
        const auto height = static_cast<std::size_t>(rows);
        const auto width = static_cast<std::size_t>(cols);
        for (int i = 0; i < radius; ++i) {
            top.push_back(static_cast<int>(detail::map_border_index(i - radius, height, border)));
            bottom.push_back(static_cast<int>(detail::map_border_index(std::ptrdiff_t(rows) + i, height, border)));
            left.push_back(static_cast<int>(detail::map_border_index(i - radius, width, border)));
            right.push_back(static_cast<int>(detail::map_border_index(std::ptrdiff_t(cols) + i, width, border)));
        }
    }
};

template<class T>
void daisy_convolve(const T* const* sources, T* output, int cols, const std::vector<double>& weights,
                    bool vectorized) {
#ifdef SLIMCV_AVX2
    if (vectorized) {
        simd::convolve(sources, output, cols, weights.data(), weights.size(), 1.0);
        return;
    }
#else
    (void)vectorized;
#endif
    // Match the SIMD primitive's symmetric accumulation for full eight-pixel
    // blocks and its ordered accumulation for the tail.
    const auto middle = weights.size() / 2;
    const int full = cols - cols % 8;
    for (int c = 0; c < full; ++c) {
        double sum = 0;
        sum += double(sources[middle][c]) * weights[middle];
        for (std::size_t k = 0; k < middle; ++k) {
            const double pair = double(sources[k][c]) + double(sources[2 * middle - k][c]);
            sum += pair * weights[k];
        }
        output[c] = static_cast<T>(sum);
    }
    for (int c = full; c < cols; ++c) {
        double sum = 0;
        for (std::size_t k = 0; k < weights.size(); ++k) sum += sources[k][c] * weights[k];
        output[c] = static_cast<T>(sum);
    }
}

template<class T>
void daisy_sample_rows(const T* histogram, const DaisyOptions& o, const DaisyScale& scale,
                       const T** row_sources, T* scratch, std::size_t scratch_stride,
                       int output_columns, int width, T* output, int threads, bool vectorized) {
    const auto taps = scale.weights.size();
    const auto radius = static_cast<std::ptrdiff_t>(taps / 2);
    const bool normalize = o.norm != DaisyNorm::off;
    detail::partition(scale.row_starts.size() - 1, threads, [&](auto begin, auto end, auto worker) {
        for (auto i = begin; i < end; ++i) {
            const auto first_sample = scale.row_starts[i];
            const int r = scale.samples[first_sample].row;
            const auto* row = histogram + std::size_t(r) * o.cols;
            if (taps) {
                auto* sources = row_sources + worker * taps;
                auto* padded = scratch + worker * scratch_stride;
                auto* vertical = padded + radius;
                auto* filtered = padded + o.cols + 2 * radius;
                const auto first = static_cast<std::ptrdiff_t>(r) - radius;
                if (first >= 0 && r + radius < o.rows) {
                    const auto* source = histogram + std::size_t(first) * o.cols;
                    for (std::size_t k = 0; k < taps; ++k, source += o.cols)
                        sources[k] = source;
                } else {
                    for (std::size_t k = 0; k < taps; ++k) {
                        const auto y = first + static_cast<std::ptrdiff_t>(k);
                        const auto reflected = y < 0 ? scale.top[y + radius] :
                            y >= o.rows ? scale.bottom[y - o.rows] : y;
                        sources[k] = histogram + std::size_t(reflected) * o.cols;
                    }
                }
                daisy_convolve(sources, vertical, o.cols, scale.weights, vectorized);
                for (std::ptrdiff_t k = 0; k < radius; ++k) {
                    padded[k] = vertical[scale.left[k]];
                    vertical[o.cols + k] = vertical[scale.right[k]];
                }
                for (std::size_t k = 0; k < taps; ++k) sources[k] = padded + k;
                daisy_convolve(sources, filtered, o.cols, scale.weights, vectorized);
                row = filtered;
            }
            // Sample the filtered row while it is hot and apply the
            // normalization offset before writing the descriptor.
            for (auto j = first_sample; j < scale.row_starts[i + 1]; ++j) {
                const auto& sample = scale.samples[j];
                auto* dest = output + sample.descriptor_offset;
                for (int c = 0; c < output_columns; ++c) {
                    const T value = row[sample.column + c * o.step];
                    dest[std::size_t(c) * width] = normalize ? value + T(1e-10) : value;
                }
            }
        }
    });
}

template<class T> struct DaisyGradient { T magnitude, ux, uy; };

template<class Input, class Output>
void daisy_gradients(const Input* row, const Input* below, int first, int last, int cols,
                     DaisyGradient<Output>* gradients) {
    constexpr auto scale = std::is_same_v<Input, std::uint8_t> ? Output(1.0 / 255.0) : Output{1};
    for (int c = first; c < last; ++c) {
        const auto center = Output(row[c]) * scale;
        const auto dx = c + 1 < cols ? Output(row[c + 1]) * scale - center : Output{0};
        const auto dy = below ? Output(below[c]) * scale - center : Output{0};
        const auto mag = std::sqrt(dx * dx + dy * dy);
        if (mag > Output{0} && std::isfinite(mag)) {
            const auto inv = Output{1} / mag;
            gradients[c - first] = {mag, dx * inv, dy * inv};
        } else if (mag == Output{0}) {
            gradients[c - first] = {Output{0}, Output{1}, Output{0}};
        } else {
            const auto angle = std::atan2(dy, dx);
            gradients[c - first] = {mag, std::cos(angle), std::sin(angle)};
        }
    }
}

} // namespace

template<class Input, class Output>
void daisy_into(const Input* image, const DaisyOptions& o, const double* sigmas,
                const double* radii, Output* output) {
    if (o.orientations <= 0) return;
    if (!image || o.rows <= 0 || o.cols <= 0)
        throw std::invalid_argument("image must be nonempty and nonnull");
    constexpr auto size_limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    if (std::size_t(o.rows) > size_limit / o.cols)
        throw std::overflow_error("image dimensions overflow");
    const auto size = std::size_t(o.rows) * o.cols;
    const int oh = 1 + (o.rows - 2 * o.radius - 1) / o.step;
    const int ow = 1 + (o.cols - 2 * o.radius - 1) / o.step;
    const int width = (1 + o.rings * o.histograms) * o.orientations;
    std::vector<DaisyScale> scales;
    std::size_t max_taps = 0;
    for (int ring = 0; ring <= o.rings; ++ring) {
        const auto sigma = sigmas[ring];
        auto it = std::find_if(scales.begin(), scales.end(), [sigma](const auto& scale) {
            return scale.sigma == sigma;
        });
        auto& scale = it == scales.end() ? scales.emplace_back(sigma, o.rows, o.cols) : *it;
        max_taps = std::max(max_taps, scale.weights.size());
        const auto add_sample = [&](int y, int x, int group) {
            for (int r = 0; r < oh; ++r) {
                scale.samples.push_back({o.radius + y + r * o.step, o.radius + x,
                                         std::size_t(r) * ow * width + group * o.orientations});
            }
        };
        if (ring == 0) {
            add_sample(0, 0, 0);
            continue;
        }
        for (int j = 0; j < o.histograms; ++j) {
            const double theta = 2 * pi * j / o.histograms;
            const auto y = static_cast<int>(std::nearbyint(radii[ring - 1] * std::sin(theta)));
            const auto x = static_cast<int>(std::nearbyint(radii[ring - 1] * std::cos(theta)));
            const int group = 1 + (ring - 1) * o.histograms + j;
            add_sample(y, x, group);
        }
    }
    for (auto& scale : scales) {
        std::sort(scale.samples.begin(), scale.samples.end(), [](const auto& a, const auto& b) {
            return a.row < b.row;
        });
        for (std::size_t i = 0; i < scale.samples.size(); ++i) {
            if (i == 0 || scale.samples[i - 1].row != scale.samples[i].row) scale.row_starts.push_back(i);
        }
        scale.row_starts.push_back(scale.samples.size());
    }

    const auto kappa = Output(o.orientations / pi);
    // Keep adjacent planes contiguous while bounding scratch for large inputs.
    constexpr std::size_t plane_budget = 16 * 1024 * 1024;
    const auto batch = static_cast<int>(std::clamp(plane_budget / sizeof(Output) / size,
                                                  std::size_t{1}, std::size_t(o.orientations)));
    const int threads = std::min(o.rows, detail::active_workers(size));
    std::unique_ptr<Output[]> planes(new Output[size * batch]);
    std::unique_ptr<DaisyGradient<Output>[]> gradients;
    if (batch < o.orientations) {
        gradients.reset(new DaisyGradient<Output>[size]);
        detail::partition(o.rows, threads, [&](auto begin, auto end, auto) {
            for (auto r = begin; r < end; ++r) {
                const auto* row = image + r * o.cols;
                const auto* below = r + 1 < std::size_t(o.rows) ? row + o.cols : nullptr;
                daisy_gradients(row, below, 0, o.cols, o.cols, gradients.get() + r * o.cols);
            }
        });
    }
    const auto scratch_stride = max_taps ? 2 * std::size_t(o.cols) + max_taps - 1 : 0;
    std::vector<const Output*> row_sources(max_taps * threads);
    std::unique_ptr<Output[]> scratch;
    if (max_taps) scratch.reset(new Output[scratch_stride * threads]);
    const bool vectorized = max_taps && has_avx2();
    if (o.orientations % 2 == 0 && batch >= 2) {
        const int half = o.orientations / 2;
        const int pair_batch = batch / 2;
        for (int first_pair = 0; first_pair < half; first_pair += pair_batch) {
            const int pairs = std::min(pair_batch, half - first_pair);
            std::vector<Output> kcos(pairs), ksin(pairs);
            for (int p = 0; p < pairs; ++p) {
                const double phi = 2 * (first_pair + p) * pi / o.orientations - pi;
                kcos[p] = kappa * Output(std::cos(phi));
                ksin[p] = kappa * Output(std::sin(phi));
            }
            detail::partition(o.rows, threads, [&](auto begin, auto end, auto) {
                std::array<DaisyGradient<Output>, 128> tile;
                for (auto r = begin; r < end; ++r) {
                    const auto offset = r * o.cols;
                    const auto* row = image + offset;
                    const auto* below = r + 1 < std::size_t(o.rows) ? row + o.cols : nullptr;
                    for (int c = 0; c < o.cols;) {
                        const int last = c + std::min(o.cols - c, static_cast<int>(tile.size()));
                        const auto* local = gradients ? gradients.get() + offset + c : tile.data();
                        if (!gradients) daisy_gradients(row, below, c, last, o.cols, tile.data());
                        for (int p = 0; p < pairs; ++p) {
                            auto* dest0 = planes.get() + std::size_t(2 * p) * size + offset + c;
                            auto* dest1 = planes.get() + std::size_t(2 * p + 1) * size + offset + c;
                            const auto kc = kcos[p], ks = ksin[p];
                            for (int i = 0; i < last - c; ++i) {
                                const auto mag = local[i].magnitude;
                                if (mag == Output{0}) {
                                    dest0[i] = Output{0};
                                    dest1[i] = Output{0};
                                } else {
                                    const auto e = std::exp(local[i].ux * kc + local[i].uy * ks);
                                    dest0[i] = e * mag;
                                    dest1[i] = mag / e;
                                }
                            }
                        }
                        c = last;
                    }
                }
            });
            for (int p = 0; p < pairs; ++p) {
                const auto* h0 = planes.get() + std::size_t(2 * p) * size;
                const auto* h1 = planes.get() + std::size_t(2 * p + 1) * size;
                const int bin0 = first_pair + p;
                const int bin1 = bin0 + half;
                for (const auto& scale : scales) {
                    daisy_sample_rows(h0, o, scale, row_sources.data(), scratch.get(), scratch_stride,
                                      ow, width, output + bin0, threads, vectorized);
                    daisy_sample_rows(h1, o, scale, row_sources.data(), scratch.get(), scratch_stride,
                                      ow, width, output + bin1, threads, vectorized);
                }
            }
        }
    } else {
        for (int first_bin = 0; first_bin < o.orientations; first_bin += batch) {
            const int count = std::min(batch, o.orientations - first_bin);
            std::vector<Output> kcos(count), ksin(count);
            for (int b = 0; b < count; ++b) {
                const double phi = 2 * (first_bin + b) * pi / o.orientations - pi;
                kcos[b] = kappa * Output(std::cos(phi));
                ksin[b] = kappa * Output(std::sin(phi));
            }
            detail::partition(o.rows, threads, [&](auto begin, auto end, auto) {
                std::array<DaisyGradient<Output>, 128> tile;
                for (auto r = begin; r < end; ++r) {
                    const auto offset = r * o.cols;
                    const auto* row = image + offset;
                    const auto* below = r + 1 < std::size_t(o.rows) ? row + o.cols : nullptr;
                    for (int c = 0; c < o.cols;) {
                        const int last = c + std::min(o.cols - c, static_cast<int>(tile.size()));
                        const auto* local = gradients ? gradients.get() + offset + c : tile.data();
                        if (!gradients) daisy_gradients(row, below, c, last, o.cols, tile.data());
                        for (int b = 0; b < count; ++b) {
                            auto* dest = planes.get() + b * size + offset + c;
                            const auto kc = kcos[b], ks = ksin[b];
                            for (int i = 0; i < last - c; ++i) {
                                const auto mag = local[i].magnitude;
                                dest[i] = mag == Output{0}
                                    ? Output{0}
                                    : std::exp(local[i].ux * kc + local[i].uy * ks) * mag;
                            }
                        }
                        c = last;
                    }
                }
            });
            for (int b = 0; b < count; ++b) {
                const auto* histogram = planes.get() + b * size;
                for (const auto& scale : scales) {
                    daisy_sample_rows(histogram, o, scale, row_sources.data(), scratch.get(), scratch_stride,
                                      ow, width, output + first_bin + b, threads, vectorized);
                }
            }
        }
    }
    if (o.norm == DaisyNorm::off) return;
    const auto chunk = o.norm == DaisyNorm::per_histogram ? o.orientations : width;
    const bool l1 = o.norm == DaisyNorm::l1;
    for (std::size_t i = 0; i < std::size_t(oh) * ow * width; i += chunk) {
        auto* dest = output + i;
        Output total = 0;
        if (l1) {
            for (int k = 0; k < chunk; ++k) total += dest[k];
        } else {
            for (int k = 0; k < chunk; ++k) total += dest[k] * dest[k];
            total = std::sqrt(total);
        }
        for (int k = 0; k < chunk; ++k) dest[k] /= total;
    }
}

template<class T>
bool match_template_into(const T* image, const T* pattern, const TemplateMatchOptions& o, T* output) {
    const int ph = o.template_rows, pw = o.template_cols;
    const auto volume = std::size_t(ph) * pw;
    double mean = 0, ssd = 0;
    for (std::size_t i = 0; i < volume; ++i) {
        if (!std::isfinite(pattern[i])) return false;
        mean += pattern[i];
    }
    mean /= static_cast<double>(volume);
    for (std::size_t i = 0; i < volume; ++i) {
        const double delta = pattern[i] - mean;
        ssd += delta * delta;
    }
    if (!std::isfinite(ssd)) return false;
    // Stock NCC subtracts uncentered moments in the input precision. Leave
    // near-constant templates with a large DC component to its FFT path.
    const double contrast = std::is_same_v<T, float> ? 4 : 16;
    if (ssd > 0 && std::abs(mean) > contrast * std::sqrt(ssd / static_cast<double>(volume)))
        return false;
    const int top = o.pad ? ph / 2 : 0, left = o.pad ? pw / 2 : 0;
    const int rows = o.rows + (o.pad ? ph - 1 : 0), cols = o.cols + (o.pad ? pw - 1 : 0);
    const int oh = rows - ph + 1, ow = cols - pw + 1;
    std::vector<T> padded;
    if (o.pad) {
        padded.assign(std::size_t(rows) * cols, static_cast<T>(o.constant));
        for (int r = 0; r < o.rows; ++r)
            std::copy_n(image + std::size_t(r) * o.cols, o.cols, padded.data() + std::size_t(r + top) * cols + left);
        image = padded.data();
    }

    struct Moments {
        T sum, squares;
        Moments operator+(const Moments& right) const {
            return {sum + right.sum, squares + right.squares};
        }
        Moments operator-(const Moments& right) const {
            return {sum - right.sum, squares - right.squares};
        }
    };
    const auto constant = static_cast<T>(o.constant);
    const Moments background{constant, constant * constant};
    // Match the two ordered prefixes used by the upstream window sums. The
    // omitted top/left padding still contributes to the prefix roundoff.
    Moments initial{0, 0};
    for (int i = 0; i < ph - top; ++i) initial = initial + background;
    const auto stride = std::size_t(cols) + 1;
    const auto capacity = std::size_t(ph) + 1;
    std::unique_ptr<Moments[]> integral(new Moments[capacity * stride]);
    const auto prefix_row = [&](std::size_t r) { return integral.get() + (r % capacity) * stride; };
    auto* validation = prefix_row(0);
    std::fill_n(validation, stride, initial);
    T minimum = std::numeric_limits<T>::infinity(), maximum = -minimum;
    // Verify every vertical prefix before permitting FFT or NCC output writes.
    for (int r = 0; r < rows; ++r) {
        const auto* source = image + std::size_t(r) * cols;
        validation[cols] = validation[cols] + background;
        for (int c = 0; c < cols; ++c) {
            const T v = source[c];
            if (!std::isfinite(v)) return false;
            minimum = std::min(minimum, v);
            maximum = std::max(maximum, v);
            validation[c] = validation[c] + Moments{v, v * v};
            if (!std::isfinite(validation[c].squares)) return false;
        }
    }
    if (ssd == 0) {
        std::fill_n(output, std::size_t(oh) * ow, T{0});
        return true;
    }
    if (minimum < maximum && std::max(double(minimum), -double(maximum)) >
        contrast * (double(maximum) - double(minimum)))
        return false;

    const auto input_address = reinterpret_cast<std::uintptr_t>(image);
    const auto output_address = reinterpret_cast<std::uintptr_t>(output);
    const auto input_count = std::size_t(rows) * cols;
    const auto output_count = std::size_t(oh) * ow;
    const bool overlaps = input_address <= output_address
        ? output_address - input_address < input_count * sizeof(T)
        : input_address - output_address < output_count * sizeof(T);
    std::vector<T> prefix_copy;
    if (overlaps) prefix_copy.assign(image, image + input_count);
    const auto* prefix_input = overlaps ? prefix_copy.data() : image;

    const bool use_fft = volume > 96;
    if (use_fft) correlate(prefix_input, pattern, rows, cols, ph, pw, oh, ow, output);
    const T template_mean = static_cast<T>(mean);
    const T template_ssd = static_cast<T>(ssd);
    const T template_volume = static_cast<T>(volume);
    using Product = std::conditional_t<std::is_same_v<T, float>, double, T>;

    const auto finalize_row = [&](int r, const Moments* a, const Moments* b, Moments* across_buf) {
        across_buf[0] = {0, 0};
        const auto outside_window = b[cols] - a[cols];
        for (int i = 0; i < pw - left; ++i) across_buf[0] = across_buf[0] + outside_window;
        for (int c = 0; c < cols; ++c) across_buf[c + 1] = across_buf[c] + (b[c] - a[c]);
        for (int c = 0; c < ow; ++c) {
            auto& dest = output[std::size_t(r) * ow + c];
            const auto window = across_buf[c + pw] - across_buf[c];
            const T scaled_square = (window.sum * window.sum) / template_volume;
            const T variance = window.squares - scaled_square;
            auto norm_square = std::max(Product{0}, Product(variance) * template_ssd);
            if constexpr (std::is_same_v<T, float>) {
                // Keep float rounding for products that fit in the original precision.
                if (norm_square <= (std::numeric_limits<T>::max)()) norm_square = T(norm_square);
            }
            const T denom = T(std::sqrt(norm_square));
            if (denom <= std::numeric_limits<T>::epsilon()) {
                dest = 0;
                continue;
            }
            double dot = 0;
            if (use_fft) {
                dot = dest;
            } else {
                for (int pr = 0; pr < ph; ++pr) {
                    const auto* values = prefix_input + std::size_t(r + pr) * cols + c;
                    const auto* weights = pattern + std::size_t(pr) * pw;
                    for (int pc = 0; pc < pw; ++pc) dot += double(values[pc]) * weights[pc];
                }
            }
            const T numerator = static_cast<T>(dot) - window.sum * template_mean;
            dest = numerator / denom;
        }
    };

    const int workers = detail::active_workers(output_count);
    if (workers <= 1 || oh < 2) {
        std::fill_n(prefix_row(0), stride, initial);
        const auto advance = [&](std::size_t r) {
            auto* dest = prefix_row(r + 1);
            const auto* above = prefix_row(r);
            const auto* source = prefix_input + r * cols;
            dest[cols] = above[cols] + background;
            for (int c = 0; c < cols; ++c) {
                const T v = source[c];
                dest[c] = above[c] + Moments{v, v * v};
            }
        };
        std::vector<Moments> across(stride);
        for (int r = 0; r < ph - 1; ++r) advance(std::size_t(r));
        for (int r = 0; r < oh; ++r) {
            const auto bottom = std::size_t(r) + ph;
            advance(bottom - 1);
            finalize_row(r, prefix_row(std::size_t(r)), prefix_row(bottom), across.data());
        }
    } else {
        integral.reset();
        std::unique_ptr<Moments[]> full_prefix(new Moments[(std::size_t(rows) + 1) * stride]);
        std::fill_n(full_prefix.get(), stride, initial);
        detail::partition(stride, workers, [&](auto c_begin, auto c_end, auto) {
            for (int r = 0; r < rows; ++r) {
                auto* dest = full_prefix.get() + std::size_t(r + 1) * stride;
                const auto* above = full_prefix.get() + std::size_t(r) * stride;
                const auto* source = prefix_input + std::size_t(r) * cols;
                for (auto c = c_begin; c < c_end; ++c) {
                    if (c == static_cast<std::size_t>(cols)) {
                        dest[c] = above[c] + background;
                    } else {
                        const T v = source[c];
                        dest[c] = above[c] + Moments{v, v * v};
                    }
                }
            }
        });
        detail::partition(static_cast<std::size_t>(oh), workers, [&](auto r_begin, auto r_end, auto) {
            std::vector<Moments> across(stride);
            for (auto r = r_begin; r < r_end; ++r) {
                const auto* a = full_prefix.get() + r * stride;
                const auto* b = full_prefix.get() + (r + ph) * stride;
                finalize_row(static_cast<int>(r), a, b, across.data());
            }
        });
    }
    return true;
}

namespace {
// Right-align shorter shapes so contiguous rows and slabs use one layout.
struct MatchGrid {
    std::array<std::size_t, 4> extent{1, 1, 1, 1}, stride{};
    std::size_t count = 1;

    explicit MatchGrid(std::span<const std::size_t> shape) {
        std::copy(shape.begin(), shape.end(), extent.end() - shape.size());
        for (auto d = extent.size(); d-- > 0;) {
            stride[d] = count;
            if (!extent[d] || count > std::size_t(PTRDIFF_MAX) / extent[d])
                throw std::invalid_argument("match_template requires positive, addressable extents");
            count *= extent[d];
        }
    }

    std::size_t width() const { return extent.back(); }
    std::size_t rows() const { return count / width(); }

    // Row-major row of this crop, expressed as an element offset in target.
    std::size_t row_offset(std::size_t row, const MatchGrid& target) const {
        const auto slab = row / extent[2];
        return (slab / extent[1]) * target.stride[0] + (slab % extent[1]) * target.stride[1] +
               (row % extent[2]) * target.stride[2];
    }
};

template<class T>
void pad_match_image(const T* image, const MatchGrid& src, const MatchGrid& patch,
                     const MatchGrid& dst, TemplatePadding mode, T constant, std::vector<T>& padded) {
    // Only the halo touched by a returned window is needed. Fill axes in
    // NumPy order so later statistical pads include the earlier ones.
    padded.assign(dst.count, mode == TemplatePadding::constant ? constant : T{0});
    std::size_t start = 0;
    for (int d = 0; d < 4; ++d) start += (patch.extent[d] / 2) * dst.stride[d];
    for (std::size_t row = 0; row < src.rows(); ++row)
        std::copy_n(image + row * src.width(), src.width(), padded.data() + start + src.row_offset(row, dst));
    if (mode == TemplatePadding::constant) return;

    std::vector<T> values;
    for (int d = 0; d < 4; ++d) {
        const auto n = src.extent[d], k = patch.extent[d], step = dst.stride[d];
        if (k == 1) continue;
        const auto left = k / 2, length = dst.extent[d];
        if (mode == TemplatePadding::median) values.resize(n);
        for (std::size_t block = 0; block < dst.count; block += length * step) {
            for (std::size_t j = 0; j < step; ++j) {
                T* line = padded.data() + block + j;
                const T* inner = line + left * step;
                T fill = inner[0];
                if (mode == TemplatePadding::mean) {
                    double total = 0;
                    for (std::size_t i = 0; i < n; ++i) total += inner[i * step];
                    fill = T(total / double(n));
                } else if (mode == TemplatePadding::minimum || mode == TemplatePadding::maximum) {
                    for (std::size_t i = 1; i < n; ++i) {
                        const auto value = inner[i * step];
                        fill = mode == TemplatePadding::minimum ? std::min(fill, value) : std::max(fill, value);
                    }
                } else if (mode == TemplatePadding::median) {
                    for (std::size_t i = 0; i < n; ++i) values[i] = inner[i * step];
                    const auto mid = values.begin() + n / 2;
                    std::nth_element(values.begin(), mid, values.end());
                    fill = n % 2 ? *mid : T(0.5 * *mid + 0.5 * *std::max_element(values.begin(), mid));
                }
                for (std::size_t i = 0; i < k - 1; ++i) {
                    const auto x = i < left ? i : i + n;
                    if (mode == TemplatePadding::linear_ramp) {
                        // The reference ramps to zero over a *full* template
                        // extent, then crops the unused portion of the ramp.
                        const auto distance = i < left ? left - i : i - left + 1;
                        const auto edge = i < left ? inner[0] : inner[(n - 1) * step];
                        fill = T(double(edge) * double(k - distance) / double(k));
                    } else if (mode <= TemplatePadding::wrap) {
                        const auto index = detail::map_border_index(std::ptrdiff_t(x) - std::ptrdiff_t(left), n, mode);
                        fill = inner[std::size_t(index) * step];
                    }
                    line[x * step] = fill;
                }
            }
        }
    }
}

template<class T>
struct CenteredPattern {
    const T* data;
    double origin, mean = 0, squares = 0;

    CenteredPattern(const T* values, std::size_t count) : data(values), origin(values[0]) {
        for (std::size_t i = 0; i < count; ++i) mean += double(data[i]) - origin;
        mean /= double(count);
        for (std::size_t i = 0; i < count; ++i) {
            const double v = (*this)[i];
            squares += v * v;
        }
    }

    double operator[](std::size_t i) const { return (double(data[i]) - origin) - mean; }
};

template<class T>
T match_window(const T* window, const MatchGrid& src, const CenteredPattern<T>& weights,
               const MatchGrid& patch) {
    // Remove the local DC component before forming either second moment.
    // A flat window then has exactly zero variance even far from zero.
    const double origin = window[0];
    double dot = 0, sum = 0, squares = 0;
    std::size_t index = 0;
    for (std::size_t a = 0; a < patch.extent[0]; ++a)
        for (std::size_t b = 0; b < patch.extent[1]; ++b)
            for (std::size_t c = 0; c < patch.extent[2]; ++c) {
                const T* row = window + a * src.stride[0] + b * src.stride[1] + c * src.stride[2];
                for (std::size_t x = 0; x < patch.width(); ++x) {
                    const double value = double(row[x]) - origin;
                    sum += value;
                    squares += value * value;
                    dot += value * weights[index++];
                }
            }
    const double variance = std::max(0., squares - sum * sum / double(patch.count));
    const double denom = std::sqrt(variance * weights.squares);
    return denom > std::numeric_limits<T>::epsilon() ? T(dot / denom) : T{0};
}

template<class T>
void match_fft(const T* image, const MatchGrid& src, double origin, const CenteredPattern<T>& weights,
               const MatchGrid& patch, const MatchGrid& result, std::size_t rank, int workers, T* output) {
    // Conjugation puts the valid crop at the origin. Wrapped samples affect
    // only the discarded tail, so no second template-width halo is needed.
    std::vector<std::size_t> dims(rank), axes(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        dims[d] = fast_extent(src.extent[4 - rank + d]);
        axes[d] = d;
    }
    const MatchGrid fft(dims);
    if (fft.count > std::size_t(PTRDIFF_MAX) / sizeof(std::complex<T>))
        throw std::overflow_error("match_template FFT shape is too large");
    std::vector<T> space(fft.count);
    const auto frequencies = fft.rows() * (fft.width() / 2 + 1);
    std::vector<std::complex<T>> spectrum(frequencies), kernel(frequencies);
    for (std::size_t r = 0; r < src.rows(); ++r) {
        auto* row = space.data() + src.row_offset(r, fft);
        for (std::size_t x = 0; x < src.width(); ++x)
            row[x] = T(double(image[r * src.width() + x]) - origin);
    }
    detail::fft_r2c(dims, axes, space.data(), spectrum.data(), workers);
    std::fill(space.begin(), space.end(), T{0});
    for (std::size_t r = 0; r < patch.rows(); ++r) {
        auto* row = space.data() + patch.row_offset(r, fft);
        for (std::size_t x = 0; x < patch.width(); ++x)
            row[x] = T(weights[r * patch.width() + x]);
    }
    detail::fft_r2c(dims, axes, space.data(), kernel.data(), workers);
    for (std::size_t i = 0; i < frequencies; ++i) spectrum[i] *= std::conj(kernel[i]);
    detail::fft_c2r(dims, axes, spectrum.data(), space.data(), workers);
    for (std::size_t r = 0; r < result.rows(); ++r)
        std::copy_n(space.data() + result.row_offset(r, fft), result.width(), output + r * result.width());
}

struct WindowMoments {
    double sum, squares;
};

// Each pass shortens one axis. Scan from the contiguous axis outwards and
// compact in place, retiring each sample before overwriting its old slot.
template<class T>
std::unique_ptr<WindowMoments[]> match_moments(const T* image, double origin, const MatchGrid& src,
                                               const MatchGrid& patch, const MatchGrid& result, int workers) {
    std::unique_ptr<WindowMoments[]> values(new WindowMoments[src.rows() * result.width()]);
    for (int d = 3; d >= 0; --d) {
        const auto k = patch.extent[d], step = result.stride[d];
        if (k == 1 && d != 3) continue;
        const auto blocks = src.count / (src.extent[d] * src.stride[d]);
        const auto total_lanes = blocks * step;
        detail::partition(total_lanes, workers, [&](auto begin, auto end, auto) {
            for (std::size_t item = begin; item < end; ++item) {
                const auto block = item / step;
                const auto lane = item % step;
                const auto read = [&](std::size_t i) {
                    const auto idx = (block * src.extent[d] + i) * step + lane;
                    if (d != 3) return values[idx];
                    const double v = double(image[idx]) - origin;
                    return WindowMoments{v, v * v};
                };
                WindowMoments running{};
                for (std::size_t i = 0; i < k; ++i) {
                    const auto sample = read(i);
                    running.sum += sample.sum;
                    running.squares += sample.squares;
                }
                for (std::size_t i = 0; i < result.extent[d]; ++i) {
                    const auto old = read(i);
                    values[(block * result.extent[d] + i) * step + lane] = running;
                    if (i + 1 == result.extent[d]) break;
                    const auto next = read(i + k);
                    running.sum += next.sum - old.sum;
                    running.squares += next.squares - old.squares;
                }
            }
        });
    }
    return values;
}
} // namespace

template<class T>
bool match_template_into(const T* image, const T* pattern, std::span<const std::size_t> shape,
                         std::span<const std::size_t> pattern_shape, bool pad, TemplatePadding mode,
                         double constant, T* output) {
    if (shape.empty() || shape.size() > 4 || shape.size() != pattern_shape.size())
        throw std::invalid_argument("match_template expects equal ranks from 1 to 4");
    const MatchGrid input(shape), patch(pattern_shape);
    std::array<std::size_t, 4> padded_shape, output_shape;
    for (int d = 0; d < 4; ++d) {
        if (patch.extent[d] > input.extent[d]) throw std::invalid_argument("Template is larger than image");
        padded_shape[d] = input.extent[d] + (pad ? patch.extent[d] - 1 : 0);
        output_shape[d] = padded_shape[d] - patch.extent[d] + 1;
    }
    const MatchGrid src(padded_shape), result(output_shape);
    if (src.count > std::size_t(PTRDIFF_MAX) / sizeof(T))
        throw std::overflow_error("match_template padded shape is too large");
    if (mode < TemplatePadding::constant || mode > TemplatePadding::median)
        throw std::invalid_argument("Unsupported match_template padding mode");
    const CenteredPattern<T> weights(pattern, patch.count);
    if (!std::isfinite(weights.squares)) return false;
    const double origin = image[0];
    double amplitude = 0;
    for (std::size_t i = 0; i < input.count; ++i) {
        if (!std::isfinite(image[i])) return false;
        amplitude = std::max(amplitude, std::abs(double(image[i]) - origin));
    }
    if (pad && mode == TemplatePadding::constant) {
        if (!std::isfinite(T(constant))) return false;
        amplitude = std::max(amplitude, std::abs(double(T(constant)) - origin));
    } else if (pad && mode == TemplatePadding::linear_ramp) {
        amplitude = std::max(amplitude, std::abs(origin));
    }
    if (weights.squares == 0 || amplitude == 0) {
        std::fill_n(output, result.count, T{0});
        return true;
    }
    std::vector<T> padded;
    if (pad) {
        pad_match_image(image, input, patch, src, mode, T(constant), padded);
        image = padded.data();
    }
    const int workers = detail::active_workers(src.count);
    std::unique_ptr<WindowMoments[]> moments;
    // A large template with only a few valid placements still favors a dot
    // product. Avoid both the transforms and the moment buffer in that case.
    if (double(patch.count) * double(result.count) > 96. * double(src.count)) {
        match_fft(image, src, origin, weights, patch, result, shape.size(), workers, output);
        moments = match_moments(image, origin, src, patch, result, workers);
    }
    // An earlier window, including one crossing a high-contrast halo, can
    // leave roundoff even when both local rolling moments should be zero.
    const double noise = 64 * std::numeric_limits<T>::epsilon() * double(patch.count) * amplitude * amplitude;
    detail::partition(result.count, workers, [&](auto begin, auto end, auto) {
        for (std::size_t i = begin; i < end;) {
            const auto row = i / result.width();
            const auto offset = result.row_offset(row, src);
            const auto stop = std::min(end, (row + 1) * result.width());
            for (; i < stop; ++i) {
                if (moments) {
                    const auto m = moments[i];
                    const double variance = m.squares - m.sum * m.sum / double(patch.count);
                    if (variance > noise) {
                        const double denom = std::sqrt(variance * weights.squares);
                        output[i] = denom > std::numeric_limits<T>::epsilon() ? T(output[i] / denom) : T{0};
                        continue;
                    }
                    // Recenter flat or poorly conditioned windows locally.
                }
                output[i] = match_window(image + offset + (i - row * result.width()), src, weights, patch);
            }
        }
    });
    return true;
}

template<class T>
void multiscale_basic_features_into(const T* image, const BasicFeatureOptions& o,
                                    const double* sigmas, int scales, float* output) {
    const auto count = std::size_t(o.rows) * o.cols;
    const int per_scale = int(o.intensity) + int(o.edges) + 2 * int(o.texture);
    const auto output_stride = std::size_t(o.channels) * scales * per_scale;
    const float scale = std::is_same_v<T, std::uint8_t> ? 1.0f / 255.0f : 1.0f;
    const bool use_channel_buffer = !std::is_same_v<T, float> || o.channels != 1;
    std::unique_ptr<float[]> channel(use_channel_buffer ? new float[count] : nullptr);
    std::unique_ptr<float[]> blurred(new float[count]);
    std::unique_ptr<float[]> edge(o.edges ? new float[count] : nullptr);
    std::unique_ptr<float[]> derivatives(o.texture && count ? new float[4 * std::size_t(o.cols)] : nullptr);
    for (int ch = 0; ch < o.channels; ++ch) {
        const float* input = channel.get();
        if constexpr (std::is_same_v<T, float>) {
            if (o.channels == 1) input = image;
        }
        if (use_channel_buffer) {
            for (std::size_t i = 0; i < count; ++i)
                channel[i] = static_cast<float>(image[i * o.channels + ch]) * scale;
        }
        for (int s = 0; s < scales; ++s) {
            gaussian_into(input, blurred.get(), o.rows, o.cols, sigmas[s]);
            if (o.edges) sobel_into(blurred.get(), edge.get(), o.rows, o.cols);
            const auto offset = (std::size_t(ch) * scales + s) * per_scale;
            if (!o.texture) {
                for (std::size_t i = 0; i < count; ++i) {
                    auto* dest = output + i * output_stride + offset;
                    if (o.intensity) *dest++ = blurred[i];
                    if (o.edges) *dest = edge[i];
                }
                continue;
            }
            if (!count) continue;

            const auto dy_row = [&](int r) { return derivatives.get() + std::size_t(r % 3) * o.cols; };
            auto* dx = derivatives.get() + 3 * std::size_t(o.cols);
            vertical_gradient_row(blurred.get(), o.rows, o.cols, 0, dy_row(0));
            for (int r = 0; r < o.rows; ++r) {
                if (r + 1 < o.rows) vertical_gradient_row(blurred.get(), o.rows, o.cols, r + 1, dy_row(r + 1));
                const auto* dy = dy_row(r);
                const auto* prev = r > 0 ? dy_row(r - 1) : dy;
                const auto* next = r + 1 < o.rows ? dy_row(r + 1) : dy;
                const float weight = r > 0 && r + 1 < o.rows ? 0.5f : 1.0f;
                const auto base = std::size_t(r) * o.cols;
                for (int c = 0; c < o.cols; ++c)
                    dx[c] = horizontal_difference(blurred.get() + base, o.cols, c);
                for (int c = 0; c < o.cols; ++c) {
                    const auto i = base + c;
                    auto* dest = output + i * output_stride + offset;
                    if (o.intensity) *dest++ = blurred[i];
                    if (o.edges) *dest++ = edge[i];
                    const float rr = (next[c] - prev[c]) * weight;
                    const float rc = horizontal_difference(dy, o.cols, c);
                    const float cc = horizontal_difference(dx, o.cols, c);
                    const float trace = (rr + cc) * 0.5f, diff = (rr - cc) * 0.5f;
                    const float term = std::sqrt(rc * rc + diff * diff);
                    dest[0] = trace + term;
                    dest[1] = trace - term;
                }
            }
        }
    }
}

template void hog_into(const std::uint8_t*, const HogOptions&, double*, double*);
template void hog_into(const float*, const HogOptions&, float*, float*);
template void hog_into(const double*, const HogOptions&, double*, double*);
template void daisy_into(const std::uint8_t*, const DaisyOptions&, const double*, const double*, double*);
template void daisy_into(const float*, const DaisyOptions&, const double*, const double*, float*);
template void daisy_into(const double*, const DaisyOptions&, const double*, const double*, double*);
template bool match_template_into(const float*, const float*, const TemplateMatchOptions&, float*);
template bool match_template_into(const double*, const double*, const TemplateMatchOptions&, double*);
template bool match_template_into(const float*, const float*, std::span<const std::size_t>,
                                  std::span<const std::size_t>, bool, TemplatePadding, double, float*);
template bool match_template_into(const double*, const double*, std::span<const std::size_t>,
                                  std::span<const std::size_t>, bool, TemplatePadding, double, double*);
template void multiscale_basic_features_into(const std::uint8_t*, const BasicFeatureOptions&, const double*, int, float*);
template void multiscale_basic_features_into(const float*, const BasicFeatureOptions&, const double*, int, float*);
template void multiscale_basic_features_into(const double*, const BasicFeatureOptions&, const double*, int, float*);

} // namespace slimcv
