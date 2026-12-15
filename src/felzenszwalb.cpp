#include "slimcv/felzenszwalb.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
extern std::ptrdiff_t felzenszwalb_rgb_cost_row(const double* a, const double* b,
                                              double* out, std::ptrdiff_t cols);
extern std::ptrdiff_t felzenszwalb_gray_cost_row(const double* a, const double* b,
                                               double* out, std::ptrdiff_t cols, bool paired);
}
#endif
namespace {

using Index = std::ptrdiff_t;

struct GridEdges {
    Index width;
    Index right;
    Index down_end;
    Index diagonal_end;
    Index count;
    std::uint64_t div_mul = 0;
    unsigned div_shift = 0;
    bool fast_div = false;

    GridEdges(Index height, Index w)
        : width(w), right(height * (w - 1)), down_end(right + (height - 1) * w),
          diagonal_end(down_end + (height - 1) * (w - 1)),
          count(diagonal_end + (height - 1) * (w - 1)) {
        if (w > 1 && right <= std::numeric_limits<std::int32_t>::max() &&
            w - 1 <= std::numeric_limits<std::int32_t>::max()) {
            const auto d = static_cast<std::uint32_t>(w - 1);
            const unsigned s = static_cast<unsigned>(std::bit_width(d - 1u));
            div_shift = 31u + s;
            div_mul = ((std::uint64_t{1} << div_shift) + d - 1u) / d;
            fast_div = true;
        }
    }

    Index origin_of(Index local) const {
        if (fast_div) {
            const auto row = static_cast<Index>(
                (static_cast<std::uint64_t>(local) * div_mul) >> div_shift);
            return local + row;
        }
        return local + local / (width - 1);
    }

    template<class Position>
    std::pair<Position, Position> endpoints(Index edge) const {
        if (edge < right) {
            const Index left = origin_of(edge);
            return {Position(left), Position(left + 1)};
        }
        if (edge < down_end) {
            const auto top = edge - right;
            return {Position(top), Position(top + width)};
        }
        if (edge < diagonal_end) {
            const Index top = origin_of(edge - down_end);
            return {Position(top), Position(top + width + 1)};
        }
        const Index top = origin_of(edge - diagonal_end);
        return {Position(top + 1), Position(top + width)};
    }
};

template<Index fixed_channels>
void fill_costs(const double* image, double* out, Index height, Index width, Index channels) {
#ifdef SLIMCV_AVX2
    const bool vectorized = fixed_channels && has_avx2();
#endif
    const auto fill_span = [&](const double* a, const double* b, double* dst, Index cols) {
        Index col = 0;
#ifdef SLIMCV_AVX2
        if constexpr (fixed_channels != 0) {
            if (vectorized && cols >= 4) {
                if constexpr (fixed_channels == 3)
                    col = simd::felzenszwalb_rgb_cost_row(a, b, dst, cols);
                else
                    col = simd::felzenszwalb_gray_cost_row(a, b, dst, cols, fixed_channels == 2);
                a += col * channels;
                b += col * channels;
                dst += col;
            }
        }
#endif
        if constexpr (fixed_channels == 1) {
            for (; col < cols; ++col, ++a, ++b) {
                const double difference = *a - *b;
                const double magnitude = std::fabs(difference);
                *dst++ = (magnitude == 0.0 || (magnitude >= 0x1p-511 && magnitude <= 0x1p511))
                    ? magnitude : std::sqrt(difference * difference);
            }
        } else {
            const auto count = fixed_channels ? fixed_channels : channels;
            for (; col < cols; ++col, a += channels, b += channels) {
                double squared = 0;
                for (Index channel = 0; channel < count; ++channel) {
                    const double difference = a[channel] - b[channel];
                    squared += difference * difference;
                }
                *dst++ = std::sqrt(squared);
            }
        }
    };
    const auto fill = [&](Index rows, Index cols, Index first, Index delta, double* dst_base) {
        if (rows <= 0 || cols <= 0) return;
        const std::size_t work = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)
            * static_cast<std::size_t>(channels);
        const int workers = detail::active_workers(work);
        if (rows == 1) {
            detail::partition(static_cast<std::size_t>(cols), workers,
                [&](std::size_t c_begin, std::size_t c_end, std::size_t) {
                    const auto* a = image + (first + static_cast<Index>(c_begin)) * channels;
                    const auto* b = a + delta * channels;
                    fill_span(a, b, dst_base + c_begin, static_cast<Index>(c_end - c_begin));
                });
            return;
        }
        detail::partition(static_cast<std::size_t>(rows), workers,
            [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
                for (Index row = static_cast<Index>(r_begin); row < static_cast<Index>(r_end); ++row) {
                    const auto* a = image + (row * width + first) * channels;
                    const auto* b = a + delta * channels;
                    fill_span(a, b, dst_base + row * cols, cols);
                }
            });
    };
    double* cursor = out;
    fill(height, width - 1, 0, 1, cursor);
    cursor += height * (width - 1);
    // Vertical edges form one contiguous span in both image streams.
    if (height > 1) {
        fill(1, (height - 1) * width, 0, width, cursor);
        cursor += (height - 1) * width;
    }
    fill(height - 1, width - 1, 0, width + 1, cursor);
    cursor += (height - 1) * (width - 1);
    fill(height - 1, width - 1, 1, width - 1, cursor);
}

template<class Position>
Position find_root(Position* parent, Position pixel) {
    auto next = parent[pixel];
    while (next != pixel) {
        const auto grandparent = parent[next];
        if (next == grandparent)
            return next;
        parent[pixel] = grandparent;
        pixel = grandparent;
        next = parent[pixel];
    }
    return pixel;
}

template<class Position, class EdgeIndex>
void label_components(const double* costs, const EdgeIndex* order, Index* labels,
                      Index height, Index width, double scale, Index min_size, Position* parent) {
    const GridEdges edges(height, width);
    const auto pixels = height * width;
    std::iota(parent, parent + pixels, Position{0});
    std::vector<Position> sizes(static_cast<std::size_t>(pixels), 1);
    scale /= 255;
    std::vector<float> thresholds(static_cast<std::size_t>(pixels), static_cast<float>(0.0 + scale));
    const auto join = [&](Position a, Position b) {
        const auto root = std::min(a, b);
        parent[std::max(a, b)] = root;
        sizes[root] = sizes[a] + sizes[b];
        return root;
    };

    std::vector<std::pair<Position, Position>> deferred;
    for (Index i = 0; i < edges.count; ++i) {
        const auto edge = static_cast<Index>(order[i]);
        const auto [first, second] = edges.template endpoints<Position>(edge);
        const auto a = find_root(parent, first);
        const auto b = find_root(parent, second);
        if (a == b) continue;
        const double cost = costs[edge];
        if (cost < std::min(thresholds[a], thresholds[b])) {
            const auto root = join(a, b);
            thresholds[root] = static_cast<float>(cost + scale / static_cast<double>(sizes[root]));
        } else if (min_size > 1 && (sizes[a] < min_size || sizes[b] < min_size)) {
            deferred.emplace_back(a, b);
        }
    }
    if (min_size > 1) {
        for (const auto& [u, v] : deferred) {
            const auto a = find_root(parent, u);
            const auto b = find_root(parent, v);
            if (a != b && (sizes[a] < min_size || sizes[b] < min_size)) join(a, b);
        }
    }

    // Each non-root parent has a smaller index, so its final label is ready.
    Index next = 0;
    for (Index pixel = 0; pixel < pixels; ++pixel) {
        const auto root = parent[pixel];
        labels[pixel] = root == pixel ? next++ : labels[root];
    }
}

} // namespace

Index felzenszwalb_edge_count(Index height, Index width) {
    return GridEdges(height, width).count;
}

bool felzenszwalb_byte_gray_has_ties(Index edge_count) {
    // Rounded float64 conversion can make equally spaced byte differences
    // unequal. Bound the costs by unordered distinct byte pairs plus zero.
    constexpr Index levels = 256;
    return edge_count > 1 + levels * (levels - 1) / 2;
}

void felzenszwalb_costs_into(const double* image, double* costs, Index height,
                             Index width, Index channels) {
    switch (channels) {
    case 1:
        fill_costs<1>(image, costs, height, width, channels);
        break;
    case 2:
        fill_costs<2>(image, costs, height, width, channels);
        break;
    case 3:
        fill_costs<3>(image, costs, height, width, channels);
        break;
    default:
        fill_costs<0>(image, costs, height, width, channels);
    }
}

template<class EdgeIndex>
static void labels_into(const double* costs, const EdgeIndex* order, Index* labels,
                        Index height, Index width, double scale, Index min_size) {
    const auto pixels = height * width;
    if (pixels <= std::numeric_limits<std::int32_t>::max()) {
        std::unique_ptr<std::int32_t[]> parent(new std::int32_t[pixels]);
        label_components(costs, order, labels, height, width, scale, min_size, parent.get());
    } else {
        label_components(costs, order, labels, height, width, scale, min_size, labels);
    }
}

void felzenszwalb_labels_into(const double* costs, const Index* order, Index* labels,
                             Index height, Index width, double scale, Index min_size) {
    labels_into(costs, order, labels, height, width, scale, min_size);
}

// Binding-only entry: the radix order has native 32-bit edge indices.
void felzenszwalb_labels_u32_into(const double* costs, const std::uint32_t* order, Index* labels,
                                 Index height, Index width, double scale, Index min_size) {
    labels_into(costs, order, labels, height, width, scale, min_size);
}

} // namespace slimcv
