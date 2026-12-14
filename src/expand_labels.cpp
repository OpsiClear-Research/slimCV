#include "slimcv/expand_labels.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace slimcv {
namespace {

// Axis-ordered separable Euclidean feature transform. Store the original
// flat seed ID; recover only the earlier coordinates needed by each line.
// https://github.com/scipy/scipy/blob/v1.18.1/scipy/ndimage/src/ni_morphology.c
using Coordinate = std::int32_t;
using Seed = std::uint32_t;
constexpr Seed absent = std::numeric_limits<Seed>::max();

template<std::size_t Axes>
std::array<Coordinate, Axes> prefix_coordinates(std::size_t block, const std::size_t* shape) {
    std::array<Coordinate, Axes> point;
    for (std::size_t axis = Axes - 1; axis > 0; --axis) {
        point[axis] = static_cast<Coordinate>(block % shape[axis]);
        block /= shape[axis];
    }
    point[0] = static_cast<Coordinate>(block);
    return point;
}

inline double squared_offset(Coordinate site, Coordinate position, double spacing) {
    const double difference = double(site - position) * spacing;
    return difference * difference;
}

template<class T>
bool first_axis(const T* labels, std::size_t count, const std::size_t* shape,
                Seed* features, int workers) {
    const auto lines = count / shape[0];
    const auto length = static_cast<Coordinate>(shape[0]);
    std::atomic<bool> any_seed{false};
    const auto team = static_cast<int>(std::min<std::size_t>(lines, workers));
    detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t) {
        bool found = false;
        for (auto line = begin; line < end; ++line) {
            Coordinate previous = -1;
            Seed seed = absent;
            auto output = line;
            auto index = line;
            for (Coordinate pos = 0; pos < length; ++pos, index += lines) {
                if (!labels[index]) continue;
                if (previous >= 0) {
                    // At an integer midpoint retain the earlier seed.
                    const auto middle = previous + (pos - previous) / 2;
                    const auto last = line + static_cast<std::size_t>(middle) * lines;
                    for (; output <= last; output += lines) features[output] = seed;
                }
                seed = static_cast<Seed>(index);
                previous = pos;
            }
            for (; output < count; output += lines) features[output] = seed;
            found |= seed != absent;
        }
        if (found) any_seed.store(true, std::memory_order_relaxed);
    });
    return any_seed.load(std::memory_order_relaxed);
}

struct Site {
    Seed feature;
    Coordinate position;
    double orthogonal;
};

bool hidden(const Site& a, const Site& b, const Site& c, double spacing) {
    const double left = double(b.position - a.position) * spacing;
    const double right = double(c.position - b.position) * spacing;
    const double length = left + right;
    const double gap = length * b.orthogonal - right * a.orthogonal - left * c.orthogonal;
    return gap - left * right * length > 0.0;
}

template<std::size_t Axis, class T, std::size_t Rank>
void other_axis(const T* labels, std::size_t count, const std::size_t* shape,
                const double* sampling, double distance, Seed* features, int workers, T* result) {
    const auto length = static_cast<Coordinate>(shape[Axis]);
    const double spacing = sampling[Axis];
    std::size_t stride = 1;
    for (std::size_t later = Axis + 1; later < Rank; ++later)
        stride *= shape[later];
    const auto span = shape[Axis] * stride;
    const auto lines = count / shape[Axis];
    const auto team = static_cast<int>(std::min<std::size_t>(lines, workers));
    // Each line is independent, including when the intermediate feature
    // map is updated in place. The join between axis calls is the barrier.
    auto scratch = std::make_unique_for_overwrite<Site[]>(shape[Axis] * team);
    detail::partition(lines, team, [&](std::size_t begin, std::size_t end, std::size_t id) {
        auto* envelope = scratch.get() + id * shape[Axis];
        for (auto line = begin; line < end; ++line) {
            const auto block = line / stride;
            const auto start = block * span + line % stride;
            const auto fixed = prefix_coordinates<Axis>(block, shape);
            std::size_t sites = 0;
            auto index = start;
            for (Coordinate pos = 0; pos < length; ++pos, index += stride) {
                const Seed feature = features[index];
                if (feature == absent)
                    continue;
                double orthogonal = 0.0;
                const auto point = prefix_coordinates<Axis>(feature / span, shape);
                for (std::size_t earlier = 0; earlier < Axis; ++earlier)
                    orthogonal += squared_offset(point[earlier], fixed[earlier], sampling[earlier]);
                // The earlier sweeps have not moved the feature on this axis.
                const Site next{feature, pos, orthogonal};
                while (sites >= 2 && hidden(envelope[sites - 2], envelope[sites - 1], next, spacing))
                    --sites;
                envelope[sites++] = next;
            }
            if (!sites) {
                // No intermediate candidates means this line keeps its
                // absent features. The final sweep writes all outcomes.
                if constexpr (Axis + 1 == Rank)
                    std::fill_n(result + start, length, T(0));
                continue;
            }
            std::size_t site = 0;
            index = start;
            for (Coordinate pos = 0; pos < length; ++pos, index += stride) {
                const auto squared_distance = [&](const Site& candidate) {
                    return candidate.orthogonal + squared_offset(candidate.position, pos, spacing);
                };
                auto best = squared_distance(envelope[site]);
                while (site + 1 < sites) {
                    const auto next = squared_distance(envelope[site + 1]);
                    if (best <= next)
                        break;
                    best = next;
                    ++site;
                }
                const Seed feature = envelope[site].feature;
                if constexpr (Axis + 1 == Rank)
                    result[index] = std::sqrt(best) > distance ? T(0) : labels[feature];
                else
                    features[index] = feature;
            }
        }
    });
}

template<class T>
void expand_line(const T* labels, std::size_t count, double spacing, double distance, T* result) {
    const auto* first = std::find_if(labels, labels + count, [](T label) { return label != 0; });
    if (first == labels + count) {
        std::fill_n(result, count, T(0));
        return;
    }

    auto nearest = static_cast<Coordinate>(first - labels);
    Coordinate position = 0;
    const auto write_through = [&](Coordinate last) {
        const T label = labels[nearest];
        for (; position <= last; ++position) {
            const double squared = squared_offset(nearest, position, spacing);
            result[position] = std::sqrt(squared) > distance ? T(0) : label;
        }
    };
    for (auto next = nearest + 1; next < static_cast<Coordinate>(count); ++next) {
        if (labels[next] != 0) {
            // The midpoint belongs to the lower feature coordinate on a tie.
            write_through(nearest + (next - nearest) / 2);
            nearest = next;
        }
    }
    write_through(static_cast<Coordinate>(count - 1));
}

template<class T, std::size_t Rank>
void expand(const T* labels, std::size_t count, const std::size_t* shape,
            const double* sampling, double distance, T* result) {
    const int workers = detail::active_workers(count);
    auto features = std::make_unique_for_overwrite<Seed[]>(count);
    if (!first_axis(labels, count, shape, features.get(), workers)) {
        std::fill_n(result, count, T(0));
        return;
    }
    other_axis<1, T, Rank>(labels, count, shape, sampling, distance, features.get(), workers, result);
    if constexpr (Rank >= 3)
        other_axis<2, T, Rank>(labels, count, shape, sampling, distance, features.get(), workers, result);
    if constexpr (Rank == 4)
        other_axis<3, T, Rank>(labels, count, shape, sampling, distance, features.get(), workers, result);
}

template<class T>
void expand_unsigned(const T* labels, std::size_t label_count,
                     std::size_t rank, const std::size_t* shape,
                     const double* sampling, double distance,
                     T* result, std::size_t result_count) {
    if (!labels || !result || !shape || !sampling || rank < 1 || rank > 4)
        throw std::invalid_argument("expand_labels requires valid storage and rank 1 to 4");
    constexpr std::size_t max_elements = 64 * 1024 * 1024;
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto length = shape[axis];
        if (length == 0 || length > 65536 || count > max_elements / length ||
            !(sampling[axis] >= 1.0 / 65536.0 && sampling[axis] <= 65536.0))
            throw std::invalid_argument("expand_labels shape or spacing is outside the native domain");
        count *= length;
    }
    if (label_count < count || result_count < count)
        throw std::invalid_argument("expand_labels buffers have insufficient extent");
    if (!(distance >= 0)) {
        std::fill_n(result, count, T(0));
    } else if (distance == 0) {
        std::copy_n(labels, count, result);
    } else if (rank == 1) {
        expand_line(labels, count, sampling[0], distance, result);
    } else if (rank == 2) {
        expand<T, 2>(labels, count, shape, sampling, distance, result);
    } else if (rank == 3) {
        expand<T, 3>(labels, count, shape, sampling, distance, result);
    } else {
        expand<T, 4>(labels, count, shape, sampling, distance, result);
    }
}

}  // namespace

template<class T>
void expand_labels_into(const T* labels, std::size_t label_count,
                        std::size_t rank, const std::size_t* shape,
                        const double* sampling, double distance,
                        T* result, std::size_t result_count) {
    // Corresponding signed and unsigned types may alias. The transform only
    // tests for zero and copies labels, so their bit patterns are sufficient.
    using U = std::make_unsigned_t<T>;
    expand_unsigned(reinterpret_cast<const U*>(labels), label_count, rank, shape,
                    sampling, distance, reinterpret_cast<U*>(result), result_count);
}

#define SLIMCV_INSTANTIATE_EXPANSION(T) \
    template void expand_labels_into<T>(const T*, std::size_t, std::size_t, const std::size_t*, \
                                        const double*, double, T*, std::size_t)
SLIMCV_INSTANTIATE_EXPANSION(std::int8_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint8_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int16_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint16_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int32_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint32_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int64_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint64_t);
#undef SLIMCV_INSTANTIATE_EXPANSION

}  // namespace slimcv
