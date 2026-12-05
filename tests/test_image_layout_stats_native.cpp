#include "slimcv/image_layout_stats.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace slimcv;
using Bytes = std::vector<unsigned char>;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

constexpr std::array<DihedralOp, 8> ops{
    DihedralOp::identity, DihedralOp::flip_h, DihedralOp::rotate_180, DihedralOp::flip_v,
    DihedralOp::transpose, DihedralOp::rotate_90_cw, DihedralOp::transverse, DihedralOp::rotate_270_cw
};

Bytes pattern(std::size_t size) {
    Bytes data(size);
    std::uint32_t state = 1;
    for (auto& byte : data) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<unsigned char>(state >> 24);
    }
    return data;
}

template<class Exception, class F>
void expect_error(F run) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Expected an image layout statistics validation error");
}

std::pair<std::size_t, std::size_t> source_position(
    DihedralOp op, std::size_t r, std::size_t c, std::size_t h, std::size_t w) {
    switch (op) {
        case DihedralOp::identity: return {r, c};
        case DihedralOp::flip_h: return {r, w - 1 - c};
        case DihedralOp::rotate_180: return {h - 1 - r, w - 1 - c};
        case DihedralOp::flip_v: return {h - 1 - r, c};
        case DihedralOp::transpose: return {c, r};
        case DihedralOp::rotate_90_cw: return {h - 1 - c, r};
        case DihedralOp::transverse: return {h - 1 - c, w - 1 - r};
        case DihedralOp::rotate_270_cw: return {c, w - 1 - r};
    }
    throw std::logic_error("Invalid test orientation");
}

void test_orientations() {
    constexpr std::size_t height = 37;
    constexpr std::size_t width = 53;
    const std::array<std::size_t, 8> inverse{0, 1, 2, 3, 4, 7, 6, 5};
    for (std::size_t b : {1u, 2u, 3u, 4u, 8u, 12u, 16u, 24u}) {
        const auto input = pattern(height * width * b);
        std::array<Bytes, 8> images;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            images[i].resize(input.size());
            orient_2d_into(input.data(), images[i].data(), height, width, b, ops[i]);
            const auto rows = i < 4 ? height : width;
            const auto cols = i < 4 ? width : height;
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < cols; ++c) {
                    const auto [sr, sc] = source_position(ops[i], r, c, height, width);
                    require(std::memcmp(images[i].data() + (r * cols + c) * b,
                                        input.data() + (sr * width + sc) * b, b) == 0,
                            "Orientation pixel differs from the source mapping");
                }
            }
        }
        Bytes composed(input.size());
        for (std::size_t i = 0; i < ops.size(); ++i) {
            for (std::size_t j = 0; j < ops.size(); ++j) {
                orient_2d_into(images[i].data(), composed.data(), i < 4 ? height : width,
                               i < 4 ? width : height, b, ops[j]);
                const auto first = images.begin() + ((i < 4) == (j < 4) ? 0 : 4);
                require(std::count(first, first + 4, composed) == 1, "Composition is outside D4");
                require((composed == input) == (j == inverse[i]), "Incorrect inverse orientation");
                if (i == 5 && j == 5) {
                    require(composed == images[2], "Two quarter-turns must make a half-turn");
                }
            }
        }
    }
}

void test_padding() {
    const std::array<unsigned char, 3> fill{10, 20, 30};
    const auto input = pattern(3 * 4 * fill.size());
    Bytes output(6 * 9 * fill.size());
    pad_constant_into(input.data(), output.data(), 3, 4, fill.size(), 1, 2, 3, 2, fill.data());
    for (std::size_t r = 0; r < 6; ++r) {
        for (std::size_t c = 0; c < 9; ++c) {
            const auto* expected = r >= 1 && r < 4 && c >= 3 && c < 7
                ? input.data() + ((r - 1) * 4 + c - 3) * fill.size() : fill.data();
            require(std::memcmp(output.data() + (r * 9 + c) * fill.size(), expected, fill.size()) == 0,
                    "Padded pixel differs from expected value");
        }
    }

    for (auto width : {0u, 4u}) {
        const std::size_t height = width == 0 ? 3 : 0;
        output.resize((height + 2) * (width + 1) * fill.size());
        pad_constant_into(nullptr, output.data(), height, width, fill.size(), 1, 1, 1, 0, fill.data());
        for (std::size_t i = 0; i < output.size(); ++i) {
            require(output[i] == fill[i % fill.size()], "Empty input should produce only fill pixels");
        }
    }

    output.resize(input.size());
    pad_constant_into(input.data(), output.data(), 3, 4, fill.size(), 0, 0, 0, 0, fill.data());
    require(input == output, "Zero padding should copy the input");
    pad_constant_into(nullptr, nullptr, 0, 4, fill.size(), 0, 0, 0, 3, fill.data());
}

bool close(double actual, double expected) {
    return std::abs(actual - expected) <= 1e-12 * (std::max)(1.0, std::abs(expected));
}

void assert_empty(const BandStats& b) {
    require(b.count == 0 && b.min_val == 0 && b.max_val == 0 && b.sum == 0 && b.sum2 == 0,
            "Empty band must have zero count, extrema and sums");
    require(b.mean_val == 0 && b.m2 == 0 && b.rms_val == 0,
            "Empty band must have zero cached statistics");
    require(b.mean() == 0 && b.rms() == 0 && b.var() == 0 && b.stddev() == 0,
            "Empty band accessors must return zero");
}

void assert_box(BBox2D b, std::size_t x0, std::size_t y0, std::size_t x1, std::size_t y1) {
    require(!b.empty && b.x0 == x0 && b.y0 == y0 && b.x1 == x1 && b.y1 == y1,
            "Incorrect nonzero bounding box");
}

void assert_empty_box(BBox2D b) {
    require(b.empty && b.x0 == 0 && b.y0 == 0 && b.x1 == 0 && b.y1 == 0,
            "Incorrect empty bounding box");
}

template<class T>
void test_numeric_type(PixelType type, double offset, double step) {
    constexpr std::array<std::uint8_t, 5> mask{0, 1, 0, 255, 0};
    constexpr std::array<std::uint8_t, 5> all_masked{};
    for (std::size_t channels : {1u, 3u, 4u}) {
        std::vector<T> input(mask.size() * channels);
        std::vector<BandStats> bands(channels);
        for (std::size_t p = 0; p < mask.size(); ++p) {
            for (std::size_t c = 0; c < channels; ++c) {
                input[p * channels + c] = static_cast<T>(offset + step * double(p) + double(c));
            }
        }
        for (const auto* selection : {static_cast<const std::uint8_t*>(nullptr), mask.data()}) {
            band_stats(input.data(), selection, type, mask.size(), channels, bands.data());
            for (std::size_t c = 0; c < channels; ++c) {
                const auto& b = bands[c];
                const auto first = offset + double(c);
                const auto mean = first + 2 * step;
                const auto variance = (selection ? 1.0 : 2.0) * step * step;
                const auto second_moment = variance + mean * mean;
                const double extent = (selection ? 1.0 : 2.0) * step;
                require(b.count == (selection ? 2u : 5u), "Incorrect selected pixel count");
                require(b.min_val == mean - extent && b.max_val == mean + extent,
                        "Incorrect numeric band extrema");
                require(b.sum == mean * double(b.count) && b.sum2 == second_moment * double(b.count),
                        "Incorrect numeric band sums");
                require(close(b.mean(), mean) && close(b.rms(), std::sqrt(second_moment)),
                        "Incorrect numeric band mean or RMS");
                require(close(b.var(), variance) && close(b.stddev(), std::sqrt(variance)),
                        "Incorrect numeric band variance or standard deviation");
            }
        }
        band_stats(input.data(), all_masked.data(), type, mask.size(), channels, bands.data());
        for (const auto& b : bands) assert_empty(b);
        bands.front().count = 100;
        band_stats(nullptr, nullptr, type, 0, channels, bands.data());
        for (const auto& b : bands) assert_empty(b);

        constexpr std::size_t h = 5;
        constexpr std::size_t w = 9;
        std::vector<T> image(h * w * channels, T(0));
        assert_empty_box(nonzero_bbox(image.data(), type, h, w, channels));
        image[(1 * w + 5) * channels + channels - 1] = T(1);
        assert_box(nonzero_bbox(image.data(), type, h, w, channels), 5, 1, 6, 2);
        image[(2 * w + 1) * channels] = T(2);
        image[(3 * w + 7) * channels + channels - 1] = T(3);
        assert_box(nonzero_bbox(image.data(), type, h, w, channels), 1, 1, 8, 4);
        assert_empty_box(nonzero_bbox(nullptr, type, 0, w, channels));
        assert_empty_box(nonzero_bbox(nullptr, type, h, 0, channels));
    }
}

template<class T>
void test_nonfinite(PixelType type) {
    const auto nan = std::numeric_limits<T>::quiet_NaN();
    const auto inf = std::numeric_limits<T>::infinity();
    const T image[] = {T(-0.0), T(3), inf, T(-1), T(4), -inf, nan, inf, inf};
    BandStats bands[3];
    band_stats(image, nullptr, type, 3, 3, bands);
    const auto& s = bands[0];
    require(s.count == 3 && std::isnan(s.sum) && std::isnan(s.sum2),
            "Selected NaN must be counted and propagate to sums");
    require(std::isnan(s.var()) && std::isnan(s.stddev()) && std::isnan(s.rms()) &&
            std::isnan(s.mean()) && std::isnan(s.min_val) && std::isnan(s.max_val),
            "Selected NaN must propagate to all numeric statistics");
    require(bands[1].min_val == 3 && bands[1].max_val == inf, "Incorrect positive-infinity extrema");
    require(bands[1].sum == inf && bands[1].sum2 == inf && bands[1].rms() == inf,
            "Positive infinity must propagate to both sums and RMS");
    require(bands[2].min_val == -inf && bands[2].max_val == inf, "Incorrect mixed-infinity extrema");
    require(std::isnan(bands[2].sum) && bands[2].sum2 == inf, "Incorrect mixed-infinity sums");

    const std::uint8_t mask[] = {1, 1, 0};
    band_stats(image, mask, type, 3, 3, bands);
    require(bands[0].count == 2 && bands[0].min_val == -1 && bands[0].max_val == 0,
            "Masked NaN must be excluded from count and extrema");
    require(bands[0].sum == -1 && bands[0].sum2 == 1, "Masked NaN must be excluded from sums");

    const T bbox_input[] = {T(-0.0), T(0), T(-0.0), nan, T(0), T(-0.0)};
    assert_box(nonzero_bbox(bbox_input, type, 2, 3, 1), 0, 1, 1, 2);
}

#ifdef _OPENMP
void require_same_band(const BandStats& a, const BandStats& b) {
    require(a.count == b.count, "Worker counts differ");
    const double serial[] = {a.min_val, a.max_val, a.sum, a.sum2, a.mean_val, a.m2, a.rms_val};
    const double parallel[] = {b.min_val, b.max_val, b.sum, b.sum2, b.mean_val, b.m2, b.rms_val};
    require(std::memcmp(serial, parallel, sizeof(serial)) == 0,
            "Band statistics differ bitwise between 1 and 4 workers");
}
#endif

template<class T>
void test_integer_chunks(PixelType type) {
    constexpr std::size_t pixels = 4096 * 32 + 19;
    constexpr std::size_t channels = 2;
    const auto max_value = (std::numeric_limits<T>::max)();
    std::vector<T> image(pixels * channels);
    std::vector<std::uint8_t> mask(pixels);
    for (std::size_t p = 0; p < pixels; ++p) {
        image[p * channels] = static_cast<T>((p * 31337) & max_value);
        image[p * channels + 1] = static_cast<T>(max_value - p % 3);
        // Leave one entire chunk empty and keep the partial final chunk.
        mask[p] = p / 4096 != 1 && p % 7 != 3 ? 255 : 0;
    }

    const std::uint8_t* selections[] = {nullptr, mask.data()};
    for (const auto* selection : selections) {
        std::array<BandStats, channels> bands;
        band_stats(image.data(), selection, type, pixels, channels, bands.data());
#ifdef _OPENMP
        std::array<BandStats, channels> parallel;
        set_num_threads(4);
        band_stats(image.data(), selection, type, pixels, channels, parallel.data());
        set_num_threads(1);
        for (std::size_t c = 0; c < channels; ++c) require_same_band(bands[c], parallel[c]);
#endif

        for (std::size_t c = 0; c < channels; ++c) {
            std::uint64_t count = 0;
            double sum = 0.0, sum2 = 0.0, lo = double(max_value), hi = 0.0;
            for (std::size_t p = 0; p < pixels; ++p) {
                if (selection && !selection[p]) continue;
                const double value = image[p * channels + c];
                ++count;
                sum += value;
                sum2 += value * value;
                lo = (std::min)(lo, value);
                hi = (std::max)(hi, value);
            }
            const double mean = sum / double(count);
            // Shift by an integer before summing so the reference's intermediate sums are exact.
            double shifted_sum = 0.0, shifted_sum2 = 0.0;
            for (std::size_t p = 0; p < pixels; ++p) {
                if (selection && !selection[p]) continue;
                const double shifted = double(image[p * channels + c]) - lo;
                shifted_sum += shifted;
                shifted_sum2 += shifted * shifted;
            }
            const double shifted_mean = shifted_sum / double(count);
            const double var = shifted_sum2 / double(count) - shifted_mean * shifted_mean;
            const auto& band = bands[c];
            require(band.count == count && band.min_val == lo && band.max_val == hi,
                    "Integer chunk count or extrema differ from reference");
            require(band.sum == sum && band.sum2 == sum2 && band.mean() == mean,
                    "Integer chunk sums or mean differ from exact reference");
            require(close(band.rms(), std::sqrt(sum2 / double(count))),
                    "Integer chunk RMS differs from reference");
            require(close(band.var(), var) && close(band.stddev(), std::sqrt(var)),
                    "Integer chunk variance or standard deviation differs from centered reference");
        }
    }
}

#ifdef _OPENMP
void test_parallel() {
    constexpr std::size_t h = 509;
    constexpr std::size_t w = 521;
    constexpr std::size_t b = 3;
    const auto input = pattern(h * w * b);
    Bytes serial(input.size()), parallel(input.size());
    for (auto op : ops) {
        set_num_threads(1);
        orient_2d_into(input.data(), serial.data(), h, w, b, op);
        set_num_threads(4);
        orient_2d_into(input.data(), parallel.data(), h, w, b, op);
        require(serial == parallel, "Parallel orientation differs from serial output");
    }

    const unsigned char fill[b] = {255, 5, 1};
    serial.resize((h + 7) * (w + 9) * b);
    parallel.resize(serial.size());
    set_num_threads(1);
    pad_constant_into(input.data(), serial.data(), h, w, b, 6, 1, 4, 5, fill);
    set_num_threads(4);
    pad_constant_into(input.data(), parallel.data(), h, w, b, 6, 1, 4, 5, fill);
    require(serial == parallel, "Parallel padding differs from serial output");

    constexpr std::size_t pixels = h * w;
    std::vector<double> numeric(pixels * b);
    std::vector<std::uint8_t> mask(pixels, 1);
    for (std::size_t p = 0; p < pixels; ++p) {
        mask[p] = static_cast<std::uint8_t>(p % 23 != 11);
        numeric[3 * p] = p % 3 == 0 ? 1e16 : (p % 3 == 1 ? 1.0 : -1e16);
        numeric[3 * p + 1] = double(p % 41) / 3.0;
        numeric[3 * p + 2] = -double(p % 29) / 7.0;
    }
    numeric[2] = std::numeric_limits<double>::quiet_NaN();
    std::array<BandStats, b> one, four;
    for (const auto* selection : {static_cast<const std::uint8_t*>(nullptr),
                                  static_cast<const std::uint8_t*>(mask.data())}) {
        set_num_threads(1);
        band_stats(numeric.data(), selection, PixelType::float64, pixels, b, one.data());
        set_num_threads(4);
        band_stats(numeric.data(), selection, PixelType::float64, pixels, b, four.data());
        for (std::size_t c = 0; c < b; ++c) {
            require_same_band(one[c], four[c]);
        }
    }

    std::fill(numeric.begin(), numeric.end(), 0.0);
    numeric[(3 * w + 17) * b] = 1;
    numeric[(250 * w + 5) * b + 1] = -1;
    numeric[((h - 4) * w + w - 6) * b + 2] = 4;
    for (int workers : {1, 4}) {
        set_num_threads(workers);
        assert_box(nonzero_bbox(numeric.data(), PixelType::float64, h, w, b), 5, 3, w - 5, h - 3);
    }
    set_num_threads(1);
}
#endif

void test_compensation() {
    // Cancellation across a chunk boundary retains the small term in the first chunk.
    std::vector<double> input(4097, 0.0);
    input[0] = 1e16;
    input[1] = 1.0;
    input.back() = -1e16;
    BandStats stats;
    band_stats(input.data(), nullptr, PixelType::float64, input.size(), 1, &stats);
    require(stats.sum == 1.0 && stats.sum2 == 2e32, "Compensated sum lost a cross-chunk term");
}

void test_floating_extremes() {
    const auto stats_for = [](const double* input, std::size_t size) {
        BandStats stats;
        band_stats(input, nullptr, PixelType::float64, size, 1, &stats);
        return stats;
    };

    const double offset[] = {100000000.0, 100000001.0};
    const auto centered = stats_for(offset, 2);
    require(std::abs(centered.var() - 0.25) < 1e-12 &&
            std::abs(centered.stddev() - 0.5) < 1e-12,
            "Large offset must preserve small variance");

    const double origin = 0x1p53;
    const double shifted[] = {origin, origin + 2, origin + 2};
    require(close(stats_for(shifted, 3).var(), 8.0 / 9.0),
            "Centred variance must preserve differences below the mean's resolution");

    const double wide[] = {-1e154, 1e154};
    const auto wide_stats = stats_for(wide, 2);
    static_assert(sizeof(BandStats) == 72);
    for (const double magnitude : {0x1p600, 0x1p-600}) {
        const double values[] = {magnitude, -magnitude};
        const auto stats = stats_for(values, 2);
        require(stats.stddev() == magnitude, "Scaled standard deviation must preserve extreme powers of two");
        require(magnitude > 1 ? std::isinf(stats.var()) : stats.var() == 0.0,
                "Extreme variance must round independently of standard deviation");
    }
    require(std::isinf(wide_stats.m2) && std::isfinite(wide_stats.var()) &&
            close(wide_stats.var(), 1e308) && close(wide_stats.stddev(), 1e154),
            "Population variance must survive overflow of the unnormalized second moment");

    const double large = 1e200;
    const auto rms = stats_for(&large, 1).rms();
    require(std::isfinite(rms) && std::abs(rms - large) / large < 1e-14,
            "Finite RMS must survive overflow in the sum of squares");

    const double max = (std::numeric_limits<double>::max)();
    const double cancellation[] = {max, max, -max};
    const auto recovered = stats_for(cancellation, 3);
    require(std::isfinite(recovered.sum) && recovered.sum == max,
            "Scaled sum must recover a representable total after intermediate overflow");
    require(recovered.rms() == max, "The RMS of equal magnitudes must equal their magnitude");
    const double multiscale[] = {max, max, -max, -max, 0x1p-60};
    require(stats_for(multiscale, 5).sum == 0x1p-60,
            "Overflow recovery must retain small terms after large terms cancel");
    const auto same_sign = stats_for(cancellation, 2);
    require(std::isinf(same_sign.sum) && same_sign.mean() == max && same_sign.var() == 0.0,
            "An overflowing sum must preserve the mean and variance of equal values");

    std::vector<double> cross_chunk(4097, 0.0);
    cross_chunk[0] = cross_chunk[1] = max;
    cross_chunk.back() = -max;
    require(stats_for(cross_chunk.data(), cross_chunk.size()).sum == max,
            "Scaled sum must recover across a chunk boundary");

    const double inf = std::numeric_limits<double>::infinity();
    const auto infinite = stats_for(&inf, 1);
    require(std::isinf(infinite.sum) && std::isinf(infinite.rms()),
            "Selected infinity must preserve an infinite sum and RMS");
}

void test_validation() {
    const auto limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());
    unsigned char src[4]{}, dst[4]{};
    const auto id = DihedralOp::identity;
    orient_2d_into(nullptr, nullptr, 0, 3, 1, id);
    orient_2d_into(nullptr, nullptr, 3, 0, 1, DihedralOp::rotate_90_cw);
    for (auto op : {0, 9, 255}) {
        expect_error<std::invalid_argument>([&] {
            orient_2d_into(nullptr, nullptr, 0, 0, 1, static_cast<DihedralOp>(op));
        });
    }
    expect_error<std::invalid_argument>([&] { orient_2d_into(nullptr, nullptr, 0, 0, 0, id); });
    expect_error<std::invalid_argument>([&] { orient_2d_into(nullptr, dst, 1, 1, 1, id); });
    expect_error<std::invalid_argument>([&] { orient_2d_into(src, nullptr, 1, 1, 1, id); });
    expect_error<std::invalid_argument>([&] { orient_2d_into(src, src + 1, 1, 2, 1, id); });
    expect_error<std::overflow_error>([&] { orient_2d_into(src, dst, 2, limit, 1, id); });
    expect_error<std::overflow_error>([&] { orient_2d_into(src, dst, 1, 2, limit, id); });

    expect_error<std::invalid_argument>([&] { pad_constant_into(src, dst, 0, 0, 1, 0, 0, 0, 0, nullptr); });
    expect_error<std::invalid_argument>([&] { pad_constant_into(src, dst, 0, 0, 0, 0, 0, 0, 0, src); });
    expect_error<std::invalid_argument>([&] { pad_constant_into(nullptr, dst, 1, 1, 1, 0, 0, 0, 0, src); });
    expect_error<std::invalid_argument>([&] { pad_constant_into(nullptr, nullptr, 0, 0, 1, 1, 0, 1, 0, src); });
    expect_error<std::invalid_argument>([&] { pad_constant_into(src, src, 1, 1, 1, 0, 0, 0, 0, dst); });
    expect_error<std::overflow_error>([&] { pad_constant_into(src, dst, 1, 1, 1, limit, 0, 0, 0, src); });
    expect_error<std::overflow_error>([&] { pad_constant_into(src, dst, 1, 1, 1, 0, 0, 0, limit, src); });
    expect_error<std::overflow_error>([&] { pad_constant_into(src, dst, 1, 2, limit, 0, 0, 0, 0, src); });
    expect_error<std::overflow_error>([&] { pad_constant_into(src, dst, 2, 1, limit, 0, 0, 0, 0, src); });

    BandStats band;
    const auto u8 = PixelType::uint8;
    const auto f64 = PixelType::float64;
    for (auto type : {PixelType::boolean, PixelType::int16, static_cast<PixelType>(-1)}) {
        expect_error<std::invalid_argument>([&] { band_stats(nullptr, nullptr, type, 0, 1, &band); });
        expect_error<std::invalid_argument>([&] { nonzero_bbox(nullptr, type, 0, 0, 1); });
    }
    expect_error<std::invalid_argument>([&] { band_stats(nullptr, nullptr, u8, 0, 0, &band); });
    expect_error<std::invalid_argument>([&] { band_stats(nullptr, nullptr, u8, 0, 1, nullptr); });
    expect_error<std::invalid_argument>([&] { band_stats(nullptr, nullptr, u8, 1, 1, &band); });
    expect_error<std::overflow_error>([&] { band_stats(nullptr, nullptr, u8, 0, limit, &band); });
    expect_error<std::overflow_error>([&] { band_stats(src, nullptr, u8, limit, 2, &band); });
    expect_error<std::overflow_error>([&] { band_stats(src, nullptr, f64, limit, 1, &band); });

    expect_error<std::invalid_argument>([&] { nonzero_bbox(nullptr, u8, 0, 0, 0); });
    expect_error<std::invalid_argument>([&] { nonzero_bbox(nullptr, u8, 1, 1, 1); });
    expect_error<std::overflow_error>([&] { nonzero_bbox(src, u8, limit, 2, 1); });
    expect_error<std::overflow_error>([&] { nonzero_bbox(src, u8, limit, 1, 2); });
    expect_error<std::overflow_error>([&] { nonzero_bbox(src, f64, 1, limit, 1); });
}

} // namespace

int main() try {
    require(slimcv::get_num_threads() == 1, "Default thread count must be one");
    test_orientations();
    test_padding();
    test_numeric_type<std::uint8_t>(slimcv::PixelType::uint8, 3.0, 2.0);
    test_numeric_type<std::uint16_t>(slimcv::PixelType::uint16, 300.0, 2.0);
    test_numeric_type<std::int32_t>(slimcv::PixelType::int32, -5.0, 2.0);
    test_numeric_type<float>(slimcv::PixelType::float32, -1.25, 0.5);
    test_numeric_type<double>(slimcv::PixelType::float64, 0.125, 0.25);
    test_integer_chunks<std::uint8_t>(slimcv::PixelType::uint8);
    test_integer_chunks<std::uint16_t>(slimcv::PixelType::uint16);
    test_nonfinite<float>(slimcv::PixelType::float32);
    test_nonfinite<double>(slimcv::PixelType::float64);
    test_compensation();
    test_floating_extremes();
#ifdef _OPENMP
    test_parallel();
#endif
    test_validation();
    std::cout << "PASS native image layout and statistics\n";
} catch (const std::exception& error) {
    std::cerr << "FAIL native image layout and statistics: " << error.what() << '\n';
    return 1;
}
