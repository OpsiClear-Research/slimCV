#include "slimcv/canny.hpp"

#include "execution.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>

namespace slimcv {
namespace {

template<class T> bool finite_image(const void* image, std::size_t size) {
    // Leave NumPy's floating overflow and nonfinite behavior to the provider.
    const auto* typed = static_cast<const T*>(image);
    const auto limit = std::sqrt(std::numeric_limits<T>::max()) / T(64);
    return std::all_of(typed, typed + size, [limit](T x) { return std::abs(x) <= limit; });
}

std::size_t compact_coordinate(std::size_t x, std::size_t extent,
                               std::size_t compact_extent, std::size_t radius) {
    if (extent == compact_extent || x < radius) return x;
    return x < extent - radius ? radius : compact_extent - (extent - x);
}

template<class T> void normalize(T* smooth, const std::uint8_t* mask, PixelType target,
                                 std::size_t rows, std::size_t cols, const CannyOptions& options,
                                 const std::vector<GaussianPass>& passes, int workers) {
    constexpr T epsilon = std::numeric_limits<T>::epsilon();
    const auto radius = options.weights.size() / 2;
    if (!mask && radius == 0) {
        detail::partition(rows * cols, workers, [&](auto begin, auto end, auto) {
            for (auto i = begin; i < end; ++i) smooth[i] /= T(1) + epsilon;
        });
        return;
    }

    // For an unmasked constant border, all samples farther than the kernel
    // radius from a side have the same Gaussian weight as the center.
    const auto bleed_rows = mask ? rows : std::min(rows, 2 * radius + 1);
    const auto bleed_cols = mask ? cols : std::min(cols, 2 * radius + 1);
    const auto bleed_size = bleed_rows * bleed_cols;
    std::unique_ptr<T[]> bleed(new T[bleed_size]);
    if (mask) {
        gaussian_nd_into(mask, bleed.get(), PixelType::boolean, target,
                         {bleed_rows, bleed_cols}, passes);
    } else {
        const std::vector<T> ones(bleed_size, T(1));
        gaussian_nd_into(ones.data(), bleed.get(), target, target,
                         {bleed_rows, bleed_cols}, passes);
    }
    for (std::size_t i = 0; i < bleed_size; ++i) bleed[i] += epsilon;
    if (mask) {
        detail::partition(rows * cols, workers, [&](auto begin, auto end, auto) {
            for (auto i = begin; i < end; ++i) smooth[i] /= bleed[i];
        });
    } else {
        detail::partition(rows, workers, [&](auto begin, auto end, auto) {
            const auto first = std::min(radius, cols);
            const auto last = cols - first;
            for (auto y = begin; y < end; ++y) {
                const auto row = compact_coordinate(y, rows, bleed_rows, radius);
                const auto* weights = bleed.get() + row * bleed_cols;
                auto* line = smooth + y * cols;
                std::size_t x = 0;
                for (; x < first; ++x) line[x] /= weights[x];
                for (; x < last; ++x) line[x] /= weights[radius];
                for (; x < cols; ++x) line[x] /= weights[compact_coordinate(x, cols, bleed_cols, radius)];
            }
        });
    }
}

template<class T> bool smooth_image(const void* image, PixelType type, T* smooth,
                                    const std::uint8_t* mask, std::size_t rows, std::size_t cols,
                                    const CannyOptions& options, int workers) {
    const auto count = rows * cols;
    constexpr auto target = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
    if (type == target && !finite_image<T>(image, count)) return false;
    const std::vector<std::size_t> shape{rows, cols};
    std::vector<GaussianPass> passes;
    if (!options.weights.empty()) {
        passes = {{0, options.weights, options.border, options.cval},
                  {1, options.weights, options.border, options.cval}};
    }
    if (mask) {
        std::unique_ptr<T[]> selected(new T[count]);
        gaussian_nd_into(image, selected.get(), type, target, shape, {});
        detail::partition(count, workers, [&](auto begin, auto end, auto) {
            for (auto i = begin; i < end; ++i) if (!mask[i]) selected[i] = T(0);
        });
        gaussian_nd_into(selected.get(), smooth, target, target, shape, passes);
    } else {
        gaussian_nd_into(image, smooth, type, target, shape, passes);
    }
    if (mask || options.constant_bleed) normalize(smooth, mask, target, rows, cols, options, passes, workers);
    return true;
}

template<class T> void sobel_sample(const T* above, const T* middle, const T* below,
                                    std::size_t x, std::size_t left, std::size_t right,
                                    T* vertical, T* horizontal, T* magnitude) {
    // Each derivative is rounded to the array dtype before the second
    // separable pass, whose three terms are accumulated in double precision.
    const auto vertical_difference = [&](std::size_t col) { return T(double(below[col]) - double(above[col])); };
    const auto horizontal_difference = [&](const T* row) { return T(double(row[right]) - double(row[left])); };
    const T v = T(2.0 * double(vertical_difference(x)) +
                  (double(vertical_difference(left)) + double(vertical_difference(right))));
    const T h = T(2.0 * double(horizontal_difference(middle)) +
                  (double(horizontal_difference(above)) + double(horizontal_difference(below))));
    vertical[x] = v;
    horizontal[x] = h;
    magnitude[x] = std::sqrt(T(v * v) + T(h * h));
}

template<class T> void sobel_row(const T* smooth, T* vertical, T* horizontal, T* magnitude,
                                 std::size_t y, std::size_t rows, std::size_t cols) {
    const auto* middle = smooth + y * cols;
    const auto* above = y ? middle - cols : middle;
    const auto* below = y + 1 < rows ? middle + cols : middle;
    sobel_sample(above, middle, below, 0, 0, 1, vertical, horizontal, magnitude);
    for (std::size_t x = 1; x + 1 < cols; ++x)
        sobel_sample(above, middle, below, x, x - 1, x + 1, vertical, horizontal, magnitude);
    sobel_sample(above, middle, below, cols - 1, cols - 2, cols - 1, vertical, horizontal, magnitude);
}

template<class T> double magnitude_quantile(T* ordered, std::size_t size, double fraction) {
    // NumPy computes q from percent, then uses separate interpolation forms
    // on each side of halfway. The difference keeps the input precision.
    const double position = double(size - 1) * ((100.0 * fraction) / 100.0);
    const auto rank = static_cast<std::size_t>(position);
    auto* const end = ordered + size;
    if (rank == size - 1) return double(*std::max_element(ordered, end));
    std::nth_element(ordered, ordered + rank, ordered + size);
    const auto lower = ordered[rank];
    const auto upper = *std::min_element(ordered + rank + 1, end);
    const double weight = position - double(rank);
    const double delta = double(T(upper - lower));
    return weight < 0.5 ? double(lower) + delta * weight : double(upper) - delta * (1.0 - weight);
}

bool eroded(const std::uint8_t* mask, std::size_t width) {
    return mask[-1] && mask[0] && mask[1] &&
           (mask - width)[-1] && (mask - width)[0] && (mask - width)[1] &&
           (mask + width)[-1] && (mask + width)[0] && (mask + width)[1];
}

template<class T> bool keep_peak(const T* above, const T* middle, const T* below, T dy, T dx) {
    const auto abs_y = std::abs(dy), abs_x = std::abs(dx);
    const bool same = (dy >= 0 && dx >= 0) || (dy <= 0 && dx <= 0);
    // Upstream chooses the vertical case for a tie only in the opposite-sign
    // quadrant. In either case the diagonal weight of a tie is one.
    const bool vertical = same ? abs_y > abs_x : abs_y >= abs_x;
    const auto* forward = same ? below : above;
    const auto* backward = same ? above : below;
    const auto w = vertical ? abs_x / abs_y : abs_y / abs_x;
    const auto center = *middle;
    const double rest = 1.0 - double(w);
    return double(T(forward[1] * w)) + double(vertical ? forward[0] : middle[1]) * rest <= center &&
           double(T(backward[-1] * w)) + double(vertical ? backward[0] : middle[-1]) * rest <= center;
}

template<class T> void classify_row(const T* above, const T* magnitude, const T* below,
                                    const T* vertical, const T* horizontal, const std::uint8_t* mask,
                                    std::size_t cols, float low, double high, std::uint8_t* output) {
    for (std::size_t x = 1; x + 1 < cols; ++x) {
        const T m = magnitude[x];
        if (!(m > 0 && m >= T(low)) || (mask && !eroded(mask + x, cols))) continue;
        if (keep_peak(above + x, magnitude + x, below + x, vertical[x], horizontal[x]))
            output[x] = double(m) >= high ? std::uint8_t(1) : std::uint8_t(2);
    }
}

template<class T> void classify_fixed(const T* smooth, const std::uint8_t* mask,
                                      std::size_t rows, std::size_t cols, int workers,
                                      float low, double high, std::uint8_t* output) {
    constexpr std::size_t scratch_rows = 9;
    // Keep the combined rings within one image when it can fit a full ring.
    const auto tile_count = std::min(std::max(std::size_t{1}, rows / scratch_rows),
                                     std::size_t(workers));
    const auto scratch_stride = scratch_rows * cols;
    std::unique_ptr<T[]> scratch(new T[tile_count * scratch_stride]);
    std::fill_n(output, rows * cols, std::uint8_t(0));
    detail::partition(rows - 2, static_cast<int>(tile_count), [&](auto begin, auto end, auto id) {
        auto* vertical = scratch.get() + id * scratch_stride;
        auto* horizontal = vertical + 3 * cols;
        auto* magnitude = horizontal + 3 * cols;
        const auto prepare = [&](std::size_t y) {
            const auto offset = (y % 3) * cols;
            sobel_row(smooth, vertical + offset, horizontal + offset, magnitude + offset, y, rows, cols);
        };
        prepare(begin);
        prepare(begin + 1);
        for (auto y = begin + 1; y <= end; ++y) {
            prepare(y + 1);
            const auto offset = (y % 3) * cols, base = y * cols;
            classify_row(magnitude + ((y - 1) % 3) * cols, magnitude + offset, magnitude + ((y + 1) % 3) * cols,
                         vertical + offset, horizontal + offset, mask ? mask + base : nullptr,
                         cols, low, high, output + base);
        }
    });
}

#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
constexpr bool canny_little_endian = true;
#else
constexpr bool canny_little_endian = false;
#endif

std::uint64_t low_bits(std::size_t length) {
    return length == 64 ? UINT64_MAX : (UINT64_C(1) << length) - 1;
}

void pack_canny_word(const std::uint8_t* input, std::size_t length,
                     std::uint64_t& weak, std::uint64_t& strong) {
    weak = 0;
    strong = 0;
    std::size_t i = 0;
    if constexpr (canny_little_endian) {
        constexpr std::uint64_t high = UINT64_C(0x8080808080808080);
        constexpr std::uint64_t low_bit = UINT64_C(0x0101010101010101);
        constexpr std::uint64_t magic = UINT64_C(0x0102040810204080);
        for (; i + 8 <= length; i += 8) {
            std::uint64_t bytes;
            std::memcpy(&bytes, input + i, 8);
            const auto nonzero = (((bytes & ~high) + ~high) | bytes) & high;
            weak |= (((nonzero >> 7) * magic) >> 56) << i;
            // Edge states are strictly 0 (none), 1 (strong), or 2 (weak).
            strong |= (((bytes & low_bit) * magic) >> 56) << i;
        }
    }
    for (; i < length; ++i) {
        const auto s = input[i];
        weak |= std::uint64_t(s != 0) << i;
        strong |= std::uint64_t(s == 1) << i;
    }
}

template<class Index>
struct EdgeRun {
    Index begin, end, parent;
};

template<class Index>
void connect_edges_typed(std::uint8_t* states, std::size_t rows, std::size_t cols, int workers) {
    const auto size = rows * cols;
    const auto strips = std::min(rows, static_cast<std::size_t>(workers));
    const int team = static_cast<int>(strips);
    const auto row_bound = [=](std::size_t strip) {
        return strip * (rows / strips) + std::min(strip, rows % strips);
    };

    std::vector<Index> offsets(strips + 1, 0);
    std::vector<unsigned char> strip_has_seed(strips, 0), strip_has_unseeded(strips, 0);
    detail::partition(strips, team, [&](auto first, auto last, auto) {
        for (auto strip = first; strip < last; ++strip) {
            Index count = 0;
            bool has_seed = false, has_unseeded = false;
            const auto end = row_bound(strip + 1);
            for (auto row = row_bound(strip); row < end; ++row) {
                std::uint64_t carry = 0;
                const auto* line = states + row * cols;
                for (std::size_t x = 0; x < cols; x += 64) {
                    const auto length = std::min<std::size_t>(64, cols - x);
                    std::uint64_t weak = 0, strong = 0;
                    pack_canny_word(line + x, length, weak, strong);
                    has_seed |= strong != 0;
                    has_unseeded |= (weak & ~strong) != 0;
                    count += static_cast<Index>(std::popcount(weak & ~((weak << 1) | carry)));
                    carry = weak >> 63;
                }
            }
            offsets[strip + 1] = count;
            strip_has_seed[strip] = has_seed;
            strip_has_unseeded[strip] = has_unseeded;
        }
    });

    bool any_seed = false, any_unseeded = false;
    for (std::size_t s = 0; s < strips; ++s) {
        any_seed |= strip_has_seed[s] != 0;
        any_unseeded |= strip_has_unseeded[s] != 0;
    }
    if (!any_seed) {
        detail::partition(size, workers, [&](auto begin, auto end, auto) {
            std::memset(states + begin, 0, end - begin);
        });
        return;
    }
    if (!any_unseeded) {
        detail::partition(size, workers, [&](auto begin, auto end, auto) {
            for (auto i = begin; i < end; ++i) states[i] &= 1;
        });
        return;
    }

    for (std::size_t i = 1; i <= strips; ++i) offsets[i] += offsets[i - 1];
    const auto run_count = offsets.back();
    auto runs = std::make_unique_for_overwrite<EdgeRun<Index>[]>(run_count);
    auto seeded = std::make_unique_for_overwrite<std::uint8_t[]>(run_count);
    auto row_starts = std::make_unique_for_overwrite<Index[]>(rows + 1);
    row_starts[rows] = run_count;

    const auto root = [&](Index id) {
        while (runs[id].parent != id) {
            runs[id].parent = runs[runs[id].parent].parent;
            id = runs[id].parent;
        }
        return id;
    };
    const auto connect_rows = [&](std::size_t row, Index end) {
        auto i = row_starts[row], j = row_starts[row - 1];
        const auto previous_end = row_starts[row];
        while (i < end && j < previous_end) {
            const auto stop = runs[j].end + static_cast<Index>(cols);
            if (stop + 1 <= runs[i].begin) {
                ++j;
            } else if (runs[i].end + 1 <= runs[j].begin + static_cast<Index>(cols)) {
                ++i;
            } else {
                const auto a = root(i), b = root(j);
                runs[std::max(a, b)].parent = std::min(a, b);
                const bool advance = runs[i].end <= stop;
                j += stop <= runs[i].end;
                i += advance;
            }
        }
    };

    detail::partition(strips, team, [&](auto first, auto last, auto) {
        for (auto strip = first; strip < last; ++strip) {
            auto next = offsets[strip];
            const auto begin = row_bound(strip), end = row_bound(strip + 1);
            for (auto row = begin; row < end; ++row) {
                row_starts[row] = next;
                const auto base = row * cols;
                const auto* line = states + base;
                std::size_t start = 0;
                bool carry = false, has_seed = false;
                const auto finish = [&](std::size_t stop) {
                    runs[next] = {static_cast<Index>(base + start),
                                  static_cast<Index>(base + stop), next};
                    seeded[next++] = has_seed;
                    carry = false;
                };
                for (std::size_t x = 0; x < cols; x += 64) {
                    const auto length = std::min<std::size_t>(64, cols - x);
                    std::uint64_t weak = 0, strong = 0;
                    pack_canny_word(line + x, length, weak, strong);
                    if (carry && !(weak & 1)) finish(x);
                    while (weak) {
                        const auto left = static_cast<std::size_t>(std::countr_zero(weak));
                        const auto right = left + static_cast<std::size_t>(std::countr_one(weak >> left));
                        if (!carry) {
                            start = x + left;
                            has_seed = false;
                        }
                        const auto interval = low_bits(right) & ~low_bits(left);
                        has_seed |= (strong & interval) != 0;
                        if (right == 64) {
                            carry = true;
                            break;
                        }
                        finish(x + right);
                        weak &= ~low_bits(right);
                    }
                }
                if (carry) finish(cols);
                if (row > begin && next != row_starts[row]) connect_rows(row, next);
            }
        }
    });

    for (std::size_t strip = 1; strip < strips; ++strip) {
        const auto row = row_bound(strip);
        if (row < rows && row_starts[row] != row_starts[row + 1])
            connect_rows(row, row_starts[row + 1]);
    }
    for (Index id = 0; id < run_count; ++id) {
        const auto parent = runs[id].parent;
        if (parent != id) runs[id].parent = runs[parent].parent;
        seeded[runs[id].parent] |= seeded[id];
    }
    detail::partition(rows, team, [&](auto first, auto last, auto) {
        auto position = first * cols;
        for (auto id = row_starts[first]; id < row_starts[last]; ++id) {
            const auto run = runs[id];
            std::memset(states + position, 0, run.begin - position);
            std::memset(states + run.begin, seeded[run.parent], run.end - run.begin);
            position = run.end;
        }
        std::memset(states + position, 0, last * cols - position);
    });
}

void connect_edges(std::uint8_t* states, std::size_t rows, std::size_t cols, int workers) {
    if (rows * cols < static_cast<std::size_t>(INT32_MAX))
        connect_edges_typed<std::uint32_t>(states, rows, cols, workers);
    else
        connect_edges_typed<std::size_t>(states, rows, cols, workers);
}

template<class T> bool detect(const void* image, PixelType type, const std::uint8_t* mask,
                              std::size_t rows, std::size_t cols, const CannyOptions& options,
                              std::uint8_t* output) {
    const auto size = rows * cols;
    if (rows < 3 || cols < 3) {
        if ((type == PixelType::float32 || type == PixelType::float64) && !finite_image<T>(image, size)) return false;
        std::fill_n(output, size, std::uint8_t(0));
        return true;
    }
    const int workers = detail::active_workers(size);
    std::unique_ptr<T[]> smooth(new T[size]);
    if (!smooth_image(image, type, smooth.get(), mask, rows, cols, options, workers)) return false;

    const auto cutoff = [](double low) { return float(low) == 0 ? 1e-14F : float(low); };
    if (!options.quantiles) {
        classify_fixed(smooth.get(), mask, rows, cols, workers, cutoff(options.low), double(T(options.high)), output);
        smooth.reset();
        connect_edges(output, rows, cols, workers);
        return true;
    }

    std::unique_ptr<T[]> gradients(new T[3 * size]);
    auto* vertical = gradients.get();
    auto* horizontal = vertical + size;
    auto* magnitude = horizontal + size;
    detail::partition(rows, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin; y < end; ++y) {
            const auto offset = y * cols;
            sobel_row(smooth.get(), vertical + offset, horizontal + offset, magnitude + offset, y, rows, cols);
        }
    });
    smooth.reset();

    double low, high;
    {
        std::unique_ptr<T[]> ordered(new T[size]);
        std::copy_n(magnitude, size, ordered.get());
        low = magnitude_quantile(ordered.get(), size, options.low);
        high = magnitude_quantile(ordered.get(), size, options.high);
    }
    const float low_cutoff = cutoff(low);
    if (!options.wide_quantile) high = double(T(high));
    std::fill_n(output, size, std::uint8_t(0));
    detail::partition(rows - 2, workers, [&](auto begin, auto end, auto) {
        for (auto y = begin + 1; y <= end; ++y) {
            const auto base = y * cols;
            classify_row(magnitude + base - cols, magnitude + base, magnitude + base + cols,
                         vertical + base, horizontal + base, mask ? mask + base : nullptr,
                         cols, low_cutoff, high, output + base);
        }
    });
    connect_edges(output, rows, cols, workers);
    return true;
}

}  // namespace

bool canny_into(const void* image, PixelType type, const std::uint8_t* mask,
                std::size_t rows, std::size_t cols, const CannyOptions& options,
                std::uint8_t* output) {
    if (!image || !output || rows == 0 || cols == 0 || rows > canny_max_pixels / cols ||
        type < PixelType::boolean || type > PixelType::float64 || type == PixelType::uint64 || type == PixelType::int64 ||
        options.border < GaussianBorder::reflect || options.border > GaussianBorder::wrap ||
        (options.constant_bleed && options.border != GaussianBorder::constant) ||
        !std::isfinite(options.cval) || (options.border == GaussianBorder::constant &&
            (options.cval < 0 || options.cval > 1)) ||
        !std::isfinite(options.low) || !std::isfinite(options.high) || options.low > options.high ||
        std::max(std::abs(options.low), std::abs(options.high)) > std::numeric_limits<float>::max() ||
        (options.quantiles && (options.low < 0 || options.high > 1))) return false;
    const auto& weights = options.weights;
    if (!weights.empty()) {
        if (weights.size() > 2 * canny_max_radius + 1 || weights.size() % 2 == 0 ||
            !std::equal(weights.begin(), weights.end(), weights.rbegin()) ||
            !std::all_of(weights.begin(), weights.end(), [](double w) { return w >= 0 && w <= 1; }) ||
            std::abs(std::accumulate(weights.begin(), weights.end(), 0.0) - 1.0) > 1e-12) return false;
    }
    if (std::fegetround() != FE_TONEAREST) return false;
    if (type == PixelType::float32) return detect<float>(image, type, mask, rows, cols, options, output);
    return detect<double>(image, type, mask, rows, cols, options, output);
}

}  // namespace slimcv
