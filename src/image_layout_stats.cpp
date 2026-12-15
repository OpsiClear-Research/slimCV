#include "slimcv/image_layout_stats.hpp"

#include "checked_math.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

using Byte = unsigned char;
constexpr auto size_limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());

std::size_t checked_product(std::size_t a, std::size_t b) {
    std::size_t result;
    if (!detail::try_multiply(a, b, size_limit, result)) {
        throw std::overflow_error("Image layout size exceeds ptrdiff_t");
    }
    return result;
}

std::size_t checked_sum(std::size_t a, std::size_t b) {
    std::size_t result;
    if (!detail::try_add(a, b, size_limit, result)) {
        throw std::overflow_error("Image layout size exceeds ptrdiff_t");
    }
    return result;
}

bool overlaps(const void* src, std::size_t src_bytes, const void* dst, std::size_t dst_bytes) {
    const auto s = reinterpret_cast<std::uintptr_t>(src);
    const auto d = reinterpret_cast<std::uintptr_t>(dst);
    return s <= d ? d - s < src_bytes : s - d < dst_bytes;
}

template<class F>
decltype(auto) dispatch_type(PixelType type, F run) {
    switch (type) {
        case PixelType::uint8: return run(std::uint8_t{});
        case PixelType::uint16: return run(std::uint16_t{});
        case PixelType::int32: return run(std::int32_t{});
        case PixelType::float32: return run(float{});
        case PixelType::float64: return run(double{});
        default: throw std::invalid_argument("Unsupported image layout statistics pixel type");
    }
}

template<std::size_t Bytes>
void copy_pixel(Byte* dst, const Byte* src, std::size_t pixel_bytes) {
    (void)pixel_bytes;
    if constexpr (Bytes == 0) {
        std::memcpy(dst, src, pixel_bytes);
    } else {
        // A fixed-width byte object can be inlined without alignment or aliasing assumptions.
        Byte pixel[Bytes];
        std::memcpy(pixel, src, sizeof(pixel));
        std::memcpy(dst, pixel, sizeof(pixel));
    }
}

template<std::size_t Bytes>
void orient(const Byte* src, Byte* dst, std::size_t height, std::size_t width,
            std::size_t pixel_bytes, DihedralOp op, int workers) {
    const auto step = Bytes == 0 ? pixel_bytes : Bytes;
    if (op < DihedralOp::transpose) {
        const bool flip_rows = op == DihedralOp::rotate_180 || op == DihedralOp::flip_v;
        const bool flip_cols = op == DihedralOp::flip_h || op == DihedralOp::rotate_180;
        const auto row_bytes = width * step;
        detail::partition(height, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (auto r = begin; r < end; ++r) {
                const auto* source = src + (flip_rows ? height - 1 - r : r) * row_bytes;
                auto* target = dst + r * row_bytes;
                if (!flip_cols) {
                    std::memcpy(target, source, row_bytes);
                } else {
                    for (std::size_t c = 0; c < width; ++c) {
                        copy_pixel<Bytes>(target + c * step, source + (width - 1 - c) * step, step);
                    }
                }
            }
        });
        return;
    }

    constexpr std::size_t tile = 32;
    const bool flip_rows = op == DihedralOp::transverse || op == DihedralOp::rotate_270_cw;
    const bool flip_cols = op == DihedralOp::rotate_90_cw || op == DihedralOp::transverse;
    // Partition across source column tiles so each worker owns complete destination rows.
    detail::partition((width - 1) / tile + 1, workers,
                      [&](std::size_t begin, std::size_t end, std::size_t) {
        for (auto block = begin; block < end; ++block) {
            const auto col = block * tile;
            const auto col_end = col + (std::min)(tile, width - col);
            for (std::size_t row = 0; row < height; row += tile) {
                const auto row_end = row + (std::min)(tile, height - row);
                for (auto c = col; c < col_end; ++c) {
                    const auto target_row = (flip_rows ? width - 1 - c : c) * height;
                    for (auto r = row; r < row_end; ++r) {
                        const auto target_col = flip_cols ? height - 1 - r : r;
                        copy_pixel<Bytes>(dst + (target_row + target_col) * step,
                                          src + (r * width + c) * step, step);
                    }
                }
            }
        }
    });
}

template<class T>
T read_value(const Byte* img, std::size_t index) {
    T value;
    std::memcpy(&value, img + index * sizeof(T), sizeof(T));
    return value;
}

struct CompensatedSum {
    double total = 0.0;
    double correction = 0.0;

    void add(double value) {
        const double next = total + value;
        if (std::isfinite(next)) {
            correction += std::abs(total) >= std::abs(value)
                ? (total - next) + value
                : (value - next) + total;
        } else {
            // Keep IEEE infinities/NaNs without introducing inf - inf in the correction.
            correction = 0.0;
        }
        total = next;
    }

    void merge(const CompensatedSum& other) {
        add(other.total);
        add(other.correction);
    }

    void rescale(double ratio) {
        total *= ratio;
        correction *= ratio;
    }

    double value() const { return total + correction; }
};

struct CenteredMoments {
    double origin = 0.0;
    double scale = 0.0;
    double mean = 0.0;
    double m2 = 0.0;

    void merge(const CenteredMoments& other, double na, double nb) {
        const double shift = other.origin - origin;
        constexpr double limit = (std::numeric_limits<double>::max)();
        const double shift_scale = std::isfinite(shift) ? std::abs(shift) : limit;
        const double common = (std::max)({scale, other.scale, shift_scale});
        if (common == 0.0) return;

        const double a_ratio = scale / common, b_ratio = other.scale / common;
        mean *= a_ratio;
        const double origin_delta = std::isfinite(shift) ? shift / common
                                                        : other.origin / common - origin / common;
        const double delta = (origin_delta - mean) + other.mean * b_ratio;
        const double wb = nb / (na + nb);
        mean += delta * wb;
        m2 = m2 * (a_ratio * a_ratio) + other.m2 * (b_ratio * b_ratio)
             + delta * (delta * (na * wb));
        scale = common;
    }

    double moment(double divisor) const { return scale * ((m2 / divisor) * scale); }
};

struct BandAccumulator {
    std::uint64_t count = 0;
    double min_val = 0.0;
    double max_val = 0.0;
    CenteredMoments centered;
    double scale = 0.0;
    double ssq = 0.0;
    CompensatedSum sum;
    CompensatedSum sum2;
    bool has_nan = false;

    void extend_range(double lo, double hi) {
        if (count == 0 || lo < min_val) min_val = lo;
        if (count == 0 || hi > max_val) max_val = hi;
    }

    void add(double value) {
        if (std::isnan(value)) {
            has_nan = true;
            ++count;
            return;
        }
        extend_range(value, value);
        ++count;
        if (!std::isfinite(value)) return;

        if (std::isfinite(min_val) && std::isfinite(max_val) && !has_nan) {
            if (count == 1) centered.origin = value;
            // Welford's update in coordinates relative to the first sample and a shared scale.
            else centered.merge(CenteredMoments{value, 0.0, 0.0, 0.0}, double(count - 1), 1.0);
        }

        const double magnitude = std::abs(value);
        if (magnitude > scale) {
            const double ratio = scale / magnitude;
            ssq = 1.0 + ssq * (ratio * ratio);
            scale = magnitude;
        } else if (magnitude > 0.0) {
            const double scaled = value / scale;
            ssq += scaled * scaled;
        }

        sum.add(value);
        sum2.add(value * value);
    }

    void merge(const BandAccumulator& other) {
        if (other.count == 0) return;
        if (count == 0) {
            *this = other;
            return;
        }
        extend_range(other.min_val, other.max_val);
        has_nan = has_nan || other.has_nan;
        const double na = double(count);
        count += other.count;
        if (has_nan || !std::isfinite(min_val) || !std::isfinite(max_val)) return;

        centered.merge(other.centered, na, double(other.count));

        if (other.scale > 0.0) {
            if (other.scale > scale) {
                const double ratio = scale / other.scale;
                ssq = other.ssq + ssq * (ratio * ratio);
                scale = other.scale;
            } else {
                const double ratio = other.scale / scale;
                ssq += other.ssq * (ratio * ratio);
            }
        }

        sum.merge(other.sum);
        sum2.merge(other.sum2);
    }

    BandStats finish() const {
        if (count == 0) return {};
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if (has_nan) return {count, nan, nan, nan, nan, nan, nan, nan, nan};

        const double inf = std::numeric_limits<double>::infinity();
        if (min_val == -inf || max_val == inf) {
            const double signed_inf = min_val == -inf ? (max_val == inf ? nan : -inf) : inf;
            return {count, min_val, max_val, signed_inf, inf, signed_inf, nan, inf, nan};
        }

        const double n = double(count);
        const double total = sum.value();
        // Every squared term is at most 1 after scaling. Allow for rounding during merges.
        const double rms = scale * std::sqrt((std::min)(ssq / n, 1.0));
        const double m2 = centered.moment(1.0);
        const double stddev = centered.scale * std::sqrt(centered.m2 / n);
        return {count, min_val, max_val, total, sum2.value(), total / n, m2, rms, stddev};
    }
};

constexpr std::size_t kStatsChunk = 4096;
// cnt * s2 and s1 * s1 are both bounded by (4096 * 65535)^2 < 2^56.
static_assert(kStatsChunk <= 4096);

template<class T>
BandAccumulator integer_chunk(const Byte* img, const std::uint8_t* mask, std::size_t first,
                              std::size_t last, std::size_t channel, std::size_t channels) {
    std::uint64_t cnt = 0, s1 = 0, s2 = 0;
    T mn = (std::numeric_limits<T>::max)(), mx = 0;
    for (auto p = first; p < last; ++p) {
        if (mask && mask[p] == 0) continue;
        const T value = read_value<T>(img, p * channels + channel);
        ++cnt;
        s1 += value;
        s2 += std::uint64_t(value) * value;
        mn = (std::min)(mn, value);
        mx = (std::max)(mx, value);
    }
    if (cnt == 0) return {};

    BandAccumulator result;
    result.count = cnt;
    result.min_val = double(mn);
    result.max_val = double(mx);
    result.centered.origin = double(mn);
    result.centered.scale = double(mx - mn);
    if (mx != mn) {
        const double range = result.centered.scale;
        result.centered.mean = double(s1 - cnt * mn) / (double(cnt) * range);
        result.centered.m2 = double(cnt * s2 - s1 * s1) / (double(cnt) * range * range);
    }
    result.sum.total = double(s1);
    result.sum2.total = double(s2);
    result.scale = double(mx);
    if (mx != 0) {
        result.ssq = double(s2) / (result.scale * result.scale);
    }
    return result;
}

template<class T>
void recover_overflowing_sum(const Byte* img, const std::uint8_t* mask, std::size_t pixels,
                             std::size_t channel, std::size_t channels, BandStats& stats) {
    // Power-of-two bins keep tiny terms separate until the largest bins have cancelled.
    constexpr int width = 64;
    constexpr int lowest = std::numeric_limits<double>::min_exponent
                           - std::numeric_limits<double>::digits + 1;
    constexpr int highest = std::numeric_limits<double>::max_exponent;
    std::array<CompensatedSum, (highest - lowest) / width + 1> bins{};
    for (std::size_t p = 0; p < pixels; ++p) {
        if (mask && mask[p] == 0) continue;
        const double value = read_value<T>(img, p * channels + channel);
        if (value == 0.0) continue;
        int exponent;
        const double fraction = std::frexp(value, &exponent);
        const int bin = (exponent - lowest) / width;
        bins[bin].add(std::ldexp(fraction, exponent - (lowest + bin * width)));
    }

    CompensatedSum total;
    int exponent = lowest;
    for (int bin = static_cast<int>(bins.size()) - 1; bin >= 0; --bin) {
        exponent = lowest + bin * width;
        total.rescale(0x1p64);
        total.merge(bins[bin]);
        // Each bin contains fewer than 2^64 terms of magnitude below 2^64.
        // At this magnitude the remaining bins cannot affect the rounded sum or mean.
        if (std::abs(total.value()) >= 0x1p192) break;
    }
    const double scaled = total.value();
    stats.sum = std::ldexp(scaled, exponent);
    stats.mean_val = std::isfinite(stats.sum)
        ? stats.sum / double(stats.count)
        : std::ldexp(scaled / double(stats.count), exponent);
}

template<class T>
void compute_stats(const Byte* img, const std::uint8_t* mask, std::size_t pixels,
                   std::size_t channels, std::size_t values, BandStats* out) {
    const auto chunks = (pixels - 1) / kStatsChunk + 1;
    const auto entries = checked_product(chunks, channels);
    checked_product(entries, sizeof(BandAccumulator));
    std::vector<BandAccumulator> partial(entries);
    detail::partition(chunks, detail::active_workers(values),
                      [&](std::size_t begin, std::size_t end, std::size_t) {
        for (auto chunk = begin; chunk < end; ++chunk) {
            const auto first = chunk * kStatsChunk;
            const auto last = first + (std::min)(kStatsChunk, pixels - first);
            auto* bands = partial.data() + chunk * channels;
            if constexpr (std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint16_t>) {
                for (std::size_t c = 0; c < channels; ++c) {
                    bands[c] = integer_chunk<T>(img, mask, first, last, c, channels);
                }
            } else {
                for (auto p = first; p < last; ++p) {
                    if (mask && mask[p] == 0) continue;
                    for (std::size_t c = 0; c < channels; ++c) {
                        bands[c].add(static_cast<double>(read_value<T>(img, p * channels + c)));
                    }
                }
            }
        }
    });

    // Merge fixed chunks by index independently of the execution partition.
    for (std::size_t c = 0; c < channels; ++c) {
        auto& result = partial[c];
        for (std::size_t chunk = 1; chunk < chunks; ++chunk) {
            result.merge(partial[chunk * channels + c]);
        }
        out[c] = result.finish();
        if constexpr (std::is_same_v<T, double>) {
            if (!std::isfinite(out[c].sum) && std::isfinite(result.min_val) &&
                std::isfinite(result.max_val) && !result.has_nan) {
                recover_overflowing_sum<T>(img, mask, pixels, c, channels, out[c]);
            }
        }
    }
}

template<class T>
bool contains_nonzero(const Byte* img, std::size_t first, std::size_t length) {
    for (std::size_t i = 0; i < length; ++i) {
        if (read_value<T>(img, first + i) != T(0)) return true;
    }
    return false;
}

template<class T>
BBox2D compute_bbox(const Byte* img, std::size_t height, std::size_t width,
                   std::size_t channels, std::size_t values) {
    const auto row_values = width * channels;
    std::size_t y0 = 0;
    while (y0 < height && !contains_nonzero<T>(img, y0 * row_values, row_values)) ++y0;
    if (y0 == height) return {};

    auto y1 = height;
    while (y1 > y0 + 1 && !contains_nonzero<T>(img, (y1 - 1) * row_values, row_values)) --y1;

    struct ColumnBounds { std::size_t lo, hi; };
    const auto rows = y1 - y0;
    const auto workers = static_cast<int>((std::min)(rows, std::size_t(detail::active_workers(values))));
    checked_product(std::size_t(workers), sizeof(ColumnBounds));
    std::vector<ColumnBounds> bounds(std::size_t(workers), ColumnBounds{width, 0});
    detail::partition(rows, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
        std::size_t lo = width;
        std::size_t hi = 0;
        for (auto r = y0 + begin; r < y0 + end && (lo > 0 || hi < width); ++r) {
            const auto first = r * row_values;
            for (std::size_t c = 0; c < lo; ++c) {
                if (contains_nonzero<T>(img, first + c * channels, channels)) {
                    lo = c;
                    hi = (std::max)(hi, c + 1);
                    break;
                }
            }
            for (auto c = width; c > hi; --c) {
                if (contains_nonzero<T>(img, first + (c - 1) * channels, channels)) {
                    hi = c;
                    break;
                }
            }
        }
        bounds[id] = {lo, hi};
    });

    BBox2D result{width, y0, 0, y1, false};
    for (const auto& bound : bounds) {
        result.x0 = (std::min)(result.x0, bound.lo);
        result.x1 = (std::max)(result.x1, bound.hi);
    }
    return result;
}

} // namespace

void orient_2d_into(const void* src, void* dst, std::size_t height, std::size_t width,
                    std::size_t pixel_bytes, DihedralOp op) {
    if (pixel_bytes == 0 || op < DihedralOp::identity || op > DihedralOp::rotate_270_cw) {
        throw std::invalid_argument("Invalid pixel size or orientation");
    }
    const auto bytes = checked_product(checked_product(height, width), pixel_bytes);
    if (bytes == 0) return;
    if (!src || !dst || overlaps(src, bytes, dst, bytes)) {
        throw std::invalid_argument("Orientation requires disjoint nonnull buffers");
    }

    const auto* input = static_cast<const Byte*>(src);
    auto* output = static_cast<Byte*>(dst);
    const auto workers = detail::active_workers(bytes);
    switch (pixel_bytes) {
        case 1: return orient<1>(input, output, height, width, pixel_bytes, op, workers);
        case 2: return orient<2>(input, output, height, width, pixel_bytes, op, workers);
        case 3: return orient<3>(input, output, height, width, pixel_bytes, op, workers);
        case 4: return orient<4>(input, output, height, width, pixel_bytes, op, workers);
        case 8: return orient<8>(input, output, height, width, pixel_bytes, op, workers);
        case 12: return orient<12>(input, output, height, width, pixel_bytes, op, workers);
        case 16: return orient<16>(input, output, height, width, pixel_bytes, op, workers);
        default: return orient<0>(input, output, height, width, pixel_bytes, op, workers);
    }
}

void pad_constant_into(const void* src, void* dst, std::size_t height, std::size_t width,
                       std::size_t pixel_bytes, std::size_t top, std::size_t bottom,
                       std::size_t left, std::size_t right, const void* fill_pixel) {
    if (pixel_bytes == 0 || !fill_pixel) {
        throw std::invalid_argument("Padding requires a nonnull fill pixel and positive pixel size");
    }
    const auto rows = checked_sum(checked_sum(height, top), bottom);
    const auto cols = checked_sum(checked_sum(width, left), right);
    if (rows == 0 || cols == 0) return;
    const auto row_bytes = checked_product(cols, pixel_bytes);
    const auto output_bytes = checked_product(rows, row_bytes);
    const bool empty_src = height == 0 || width == 0;
    const auto src_row_bytes = empty_src ? 0 : width * pixel_bytes;
    const auto src_bytes = height * src_row_bytes;
    if (!dst || (!empty_src && (!src || overlaps(src, src_bytes, dst, output_bytes)))) {
        throw std::invalid_argument("Padding requires disjoint nonnull nonempty buffers");
    }

    const auto fill_bytes = empty_src || top || bottom
        ? row_bytes : (std::max)(left, right) * pixel_bytes;
    std::vector<Byte> fill(fill_bytes);
    if (fill_bytes) {
        std::memcpy(fill.data(), fill_pixel, pixel_bytes);
        for (auto filled = pixel_bytes; filled < fill_bytes;) {
            const auto copy = (std::min)(filled, fill_bytes - filled);
            std::memcpy(fill.data() + filled, fill.data(), copy);
            filled += copy;
        }
    }

    const auto left_bytes = left * pixel_bytes;
    const auto right_bytes = right * pixel_bytes;
    const auto* input = static_cast<const Byte*>(src);
    auto* output = static_cast<Byte*>(dst);
    detail::partition(rows, detail::active_workers(output_bytes),
                      [&](std::size_t begin, std::size_t end, std::size_t) {
        for (auto r = begin; r < end; ++r) {
            auto* row = output + r * row_bytes;
            if (empty_src || r < top || r >= rows - bottom) {
                std::memcpy(row, fill.data(), row_bytes);
            } else {
                if (left_bytes) std::memcpy(row, fill.data(), left_bytes);
                std::memcpy(row + left_bytes, input + (r - top) * src_row_bytes, src_row_bytes);
                if (right_bytes) std::memcpy(row + left_bytes + src_row_bytes, fill.data(), right_bytes);
            }
        }
    });
}

void band_stats(const void* img, const std::uint8_t* mask, PixelType type, std::size_t pixels,
                std::size_t channels, BandStats* out_per_channel) {
    if (channels == 0 || !out_per_channel || (pixels && !img)) {
        throw std::invalid_argument("Band statistics require positive channels and nonnull buffers");
    }
    checked_product(channels, sizeof(BandStats));
    dispatch_type(type, [&](auto value) {
        using T = decltype(value);
        const auto values = checked_product(pixels, channels);
        checked_product(values, sizeof(T));
        if (pixels == 0) {
            std::fill_n(out_per_channel, channels, BandStats{});
            return;
        }
        compute_stats<T>(static_cast<const Byte*>(img), mask, pixels, channels, values, out_per_channel);
    });
}

BBox2D nonzero_bbox(const void* img, PixelType type, std::size_t height, std::size_t width,
                    std::size_t channels) {
    if (channels == 0) throw std::invalid_argument("Bounding box requires positive channels");
    return dispatch_type(type, [&](auto value) {
        using T = decltype(value);
        const auto pixels = checked_product(height, width);
        if (pixels == 0) return BBox2D{};
        if (!img) throw std::invalid_argument("Bounding box requires a nonnull image");
        const auto values = checked_product(pixels, channels);
        checked_product(values, sizeof(T));
        return compute_bbox<T>(static_cast<const Byte*>(img), height, width, channels, values);
    });
}

} // namespace slimcv
