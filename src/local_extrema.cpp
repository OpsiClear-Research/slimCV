#include "slimcv/local_extrema.hpp"
#include "slimcv/convert.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

struct Position {
    std::size_t row;
    std::size_t column;
};

constexpr std::uint8_t unseen = 0;
constexpr std::uint8_t extremum = 1;
constexpr std::uint8_t rejected = 2;
constexpr std::uint8_t visiting = 3;

template<bool Corners, class Visit>
bool any_neighbor(Position p, std::size_t rows, std::size_t columns, const Visit& visit) {
    const auto [y, x] = p;
    const bool up = y > 0;
    const bool down = y + 1 < rows;
    const bool left = x > 0;
    const bool right = x + 1 < columns;
    if ((left && visit(y, x - 1)) || (right && visit(y, x + 1)) ||
        (up && visit(y - 1, x)) || (down && visit(y + 1, x)))
        return true;
    if constexpr (Corners) {
        return (up && ((left && visit(y - 1, x - 1)) || (right && visit(y - 1, x + 1)))) ||
               (down && ((left && visit(y + 1, x - 1)) || (right && visit(y + 1, x + 1))));
    } else {
        return false;
    }
}

template<class T, bool Minima, bool Corners>
void mark_extrema(const T* image, std::size_t rows, std::size_t columns,
                  bool allow_borders, std::uint8_t* mask, std::size_t mask_stride) {
    const auto better = [](T value, T level) {
        if constexpr (Minima)
            return value < level;
        else
            return value > level;
    };
    const auto disallowed_border = [&](Position p) {
        return !allow_borders && (p.row == 0 || p.row + 1 == rows ||
                                  p.column == 0 || p.column + 1 == columns);
    };

    std::vector<Position> plateau;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            auto& initial = mask[row * mask_stride + column];
            if (initial != unseen)
                continue;

            const Position start{row, column};
            const T level = image[row * columns + column];
            bool tied = false;
            const bool inadmissible = disallowed_border(start) ||
                any_neighbor<Corners>(start, rows, columns, [&](auto y, auto x) {
                    const T value = image[y * columns + x];
                    if (better(value, level))
                        return true;
                    if (value != level)
                        return false;
                    tied = true;
                    return mask[y * mask_stride + x] == rejected;
                });
            if (inadmissible || !tied) {
                initial = inadmissible ? rejected : extremum;
                continue;
            }

            // A better neighbor or a previously rejected equal neighbor
            // disqualifies the entire plateau. Mark the visited subset and
            // let remaining equal pixels find that rejection in later scans.
            plateau.clear();
            plateau.push_back(start);
            initial = visiting;
            bool reject = false;
            bool has_strict_neighbor = false;
            for (std::size_t i = 0; i < plateau.size() && !reject; ++i) {
                const Position p = plateau[i];
                reject = disallowed_border(p) ||
                    any_neighbor<Corners>(p, rows, columns, [&](auto y, auto x) {
                        const T value = image[y * columns + x];
                        if (value != level) {
                            has_strict_neighbor = true;
                            return better(value, level);
                        }
                        auto& flag = mask[y * mask_stride + x];
                        if (flag == unseen) {
                            plateau.push_back({y, x});
                            flag = visiting;
                        }
                        return flag == rejected;
                    });
            }
            // No unequal neighbor can occur only for a constant image.
            const auto state = !reject && has_strict_neighbor ? extremum : rejected;
            for (const auto p : plateau)
                mask[p.row * mask_stride + p.column] = state;
        }
    }
}

using Index = std::ptrdiff_t;
struct Site { Index pixel, flag; };

// The horizontal candidate scan is important for unordered values. With a
// NaN anywhere, NumPy's padding level is NaN too: neither it nor a NaN at
// either end of a run can seed that run. An equal plateau may nevertheless
// be reached from a candidate on another row.
template<class T, bool Minima>
void standard_plateaus(const T* src, std::span<const Index> shape, int conn, bool borders,
                       std::uint8_t* flags, Index flag_count) {
    const auto better = [](T x, T y) { return Minima ? x < y : x > y; };
    const Index width = shape.back(), pad = borders ? 1 : 0;
    const auto rank = shape.size();
    std::vector<Site> strides(rank), neighbors;
    Site stride{1, 1};
    for (auto d = rank; d-- > 0;) {
        strides[d] = stride;
        stride.pixel *= shape[d];
        stride.flag *= shape[d] + 2 * pad;
    }
    const auto enumerate = [&](const auto& self, std::size_t d, int moved, Site step) -> void {
        if (d == rank) {
            if (moved) neighbors.push_back(step);
            return;
        }
        self(self, d + 1, moved, step);
        if (moved < conn)
            for (int sign : {-1, 1})
                self(self, d + 1, moved + 1, {step.pixel + sign * strides[d].pixel,
                                              step.flag + sign * strides[d].flag});
    };
    enumerate(enumerate, 0, 0, {0, 0});

    constexpr std::uint8_t candidate = 2, boundary = 3;
    std::fill_n(flags, flag_count, boundary);
    T outside = src[0];
    if (borders) {
        for (Index i = 1; i < stride.pixel; ++i) {
            if constexpr (std::is_floating_point_v<T>)
                if (std::isnan(src[i])) { outside = src[i]; break; }
            if (better(outside, src[i])) outside = src[i];
        }
    }
    // Map just the start of each scan line, not every neighbor coordinate.
    const auto scan = [&](auto visit) {
        for (Index p = 0; p < stride.pixel; p += width) {
            Index start = pad, row = p / width;
            bool edge = false;
            for (auto d = rank - 1; d-- > 0;) {
                const auto coordinate = row % shape[d];
                start += (coordinate + pad) * strides[d].flag;
                edge |= !borders && (coordinate == 0 || coordinate + 1 == shape[d]);
                row /= shape[d];
            }
            if (!edge) visit(p, start);
        }
    };
    scan([&](Index p, Index q) {
        const Index begin = borders ? 0 : 1, end = borders ? width : width - 1;
        std::fill(flags + q + begin, flags + q + end, std::uint8_t{0});
        for (Index first = begin, last; first < end; first = last) {
            const auto level = src[p + first];
            last = first + 1;
            while (last < end && src[p + last] == level) ++last;
            if (better(level, first ? src[p + first - 1] : outside) &&
                better(level, last == width ? outside : src[p + last])) flags[q + first] = candidate;
        }
    });
    std::vector<Site> plateau;
    scan([&](Index p, Index q) {
        for (Index x = 0; x < width; ++x) {
            if (flags[q + x] != candidate) continue;
            const T level = src[p + x];
            bool valid = true;
            flags[q + x] = 1;
            plateau.assign(1, Site{p + x, q + x});
            for (std::size_t i = 0; i < plateau.size(); ++i) {
                const auto site = plateau[i];
                for (auto step : neighbors) {
                    auto& flag = flags[site.flag + step.flag];
                    if (borders && flag == boundary) continue;
                    const auto pixel = site.pixel + step.pixel;
                    const T v = src[pixel];
                    if (v == level) {
                        if (flag == boundary) valid = false;
                        else if (flag != 1) {
                            flag = 1;
                            plateau.push_back({pixel, site.flag + step.flag});
                        }
                    } else if (better(v, level)) valid = false;
                }
            }
            if (!valid)
                for (auto s : plateau) flags[s.flag] = 0;
        }
    });
    if (!borders) std::replace(flags, flags + flag_count, boundary, std::uint8_t{0});
}

}  // namespace

template<class T>
void local_extrema_2d_into(const T* image, std::size_t image_count,
                           std::size_t rows, std::size_t columns,
                           LocalExtremaKind kind, LocalExtremaNeighbors neighbors,
                           bool allow_borders, std::uint8_t* mask,
                           std::size_t mask_count, std::size_t mask_stride) {
    const auto max = std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    if (!image || !mask || rows < 3 || columns < 3 || mask_stride < columns ||
        rows > max / columns || image_count < rows * columns ||
        mask_stride > (max - columns) / (rows - 1) ||
        mask_count < (rows - 1) * mask_stride + columns ||
        (kind != LocalExtremaKind::maxima && kind != LocalExtremaKind::minima) ||
        (neighbors != LocalExtremaNeighbors::four && neighbors != LocalExtremaNeighbors::eight)) {
        throw std::invalid_argument("Invalid local extrema image, mask or options");
    }

    const bool corners = neighbors == LocalExtremaNeighbors::eight;
    for (std::size_t row = 0; row < rows; ++row)
        std::fill_n(mask + row * mask_stride, columns, unseen);

    if (kind == LocalExtremaKind::minima) {
        if (corners)
            mark_extrema<T, true, true>(image, rows, columns, allow_borders, mask, mask_stride);
        else
            mark_extrema<T, true, false>(image, rows, columns, allow_borders, mask, mask_stride);
    } else if (corners) {
        mark_extrema<T, false, true>(image, rows, columns, allow_borders, mask, mask_stride);
    } else {
        mark_extrema<T, false, false>(image, rows, columns, allow_borders, mask, mask_stride);
    }
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column) {
            auto& flag = mask[row * mask_stride + column];
            flag = std::uint8_t(flag == extremum);
        }
}

#define SLIMCV_LOCAL_EXTREMA_INSTANTIATE(T) \
    template void local_extrema_2d_into<T>(const T*, std::size_t, std::size_t, std::size_t, \
                                           LocalExtremaKind, LocalExtremaNeighbors, bool, \
                                           std::uint8_t*, std::size_t, std::size_t)
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::uint8_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::int8_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::uint16_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::int16_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::uint32_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::int32_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::uint64_t);
SLIMCV_LOCAL_EXTREMA_INSTANTIATE(std::int64_t);
#undef SLIMCV_LOCAL_EXTREMA_INSTANTIATE

namespace detail {
void standard_extrema_into(const void* input, PixelType type, std::span<const Index> shape,
                           int connectivity, bool minima, bool borders, std::uint8_t* flags,
                           Index flag_count) {
    const auto run = [&]<class T>() {
        const auto* src = static_cast<const T*>(input);
        if (minima) standard_plateaus<T, true>(src, shape, connectivity, borders, flags, flag_count);
        else standard_plateaus<T, false>(src, shape, connectivity, borders, flags, flag_count);
    };
    switch (type) {
        case PixelType::int8: return run.template operator()<std::int8_t>();
        case PixelType::uint8: return run.template operator()<std::uint8_t>();
        case PixelType::int16: return run.template operator()<std::int16_t>();
        case PixelType::uint16: return run.template operator()<std::uint16_t>();
        case PixelType::int32: return run.template operator()<std::int32_t>();
        case PixelType::uint32: return run.template operator()<std::uint32_t>();
        case PixelType::int64: return run.template operator()<std::int64_t>();
        case PixelType::uint64: return run.template operator()<std::uint64_t>();
        case PixelType::float32: return run.template operator()<float>();
        case PixelType::float64: return run.template operator()<double>();
        default: throw std::invalid_argument("unsupported local extrema dtype");
    }
}
} // namespace detail

}  // namespace slimcv
