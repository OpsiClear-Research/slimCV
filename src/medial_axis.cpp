#include "slimcv/medial_axis.hpp"
#include "skeletonize_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <utility>

namespace slimcv {
namespace {

// Keep a foreground center if its removal changes 8-connectivity, or the
// three-by-three neighborhood has fewer than three foreground pixels.
constexpr std::array<std::uint8_t, 256> keep{
    1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

constexpr auto corner_scores() {
    std::array<std::uint8_t, 256> result{};
    for (unsigned code = 0; code < result.size(); ++code) {
        result[code] = 8;
        for (unsigned bits = code; bits; bits >>= 1) {
            result[code] -= bits & 1;
        }
    }
    return result;
}

constexpr auto corner = corner_scores();

unsigned neighborhood(const std::uint8_t* center, std::ptrdiff_t pitch) {
    const auto* top = center - pitch;
    const auto* bottom = center + pitch;
    return top[-1] | (top[0] << 1) | (top[1] << 2)
        | (center[-1] << 3) | (center[1] << 4)
        | (bottom[-1] << 5) | (bottom[0] << 6) | (bottom[1] << 7);
}

struct Site {
    double distance;
    std::size_t offset;
    std::uint8_t score;
};

template <class Visit>
bool sweep_buckets(const std::vector<Site>& ranked, Visit visit) {
    // An EDT squared-distance bucket must represent a single exact distance.
    // Never allocate a histogram proportional to an arbitrary provider value.
    constexpr std::size_t scores = 9;
    const auto limit = std::min<std::size_t>(ranked.size() / 2 + 4, 262144);
    double farthest = 0;
    for (const auto& site : ranked) {
        farthest = std::max(farthest, site.distance);
    }
    const auto bound = static_cast<double>(limit);
    if (farthest > bound || farthest * farthest + 0.5 >= bound) return false;
    const auto largest = static_cast<std::size_t>(farthest * farthest + 0.5);
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    std::vector<double> distances(largest + 1, -1.0);
    std::vector<std::size_t> heads((largest + 1) * scores, none), next(ranked.size());
    for (auto i = ranked.size(); i-- > 0;) {
        const auto& site = ranked[i];
        const auto squared = static_cast<std::size_t>(site.distance * site.distance + 0.5);
        auto& distance = distances[squared];
        if (distance >= 0 && distance != site.distance) return false;
        distance = site.distance;
        auto& head = heads[squared * scores + site.score];
        next[i] = head;
        head = i;
    }
    for (auto i : heads) {
        for (; i != none; i = next[i]) visit(ranked[i]);
    }
    return true;
}

// Sites start in RNG priority order. Stable LSD counting passes sort corner
// scores, then the bytes of the (nonnegative finite binary64) distance key.
// Equal keys, including +/-0, retain exactly that original priority order.
void radix_order(std::vector<Site>& sites) {
    std::vector<Site> tmp;
    const auto pass = [&](auto digit) {
        std::array<std::size_t, 256> offsets{};
        for (const auto& site : sites) ++offsets[digit(site)];
        std::size_t sum = 0;
        for (auto& slot : offsets) {
            if (slot == sites.size()) return;
            const auto count = slot;
            slot = sum;
            sum += count;
        }
        tmp.resize(sites.size());
        for (const auto& site : sites) tmp[offsets[digit(site)]++] = site;
        sites.swap(tmp);
    };
    pass([](const Site& site) { return site.score; });
    for (unsigned shift = 0; shift < 64; shift += 8)
        pass([shift](const Site& site) {
            const auto bits = std::bit_cast<std::uint64_t>(site.distance) & UINT64_C(0x7fffffffffffffff);
            return static_cast<std::uint8_t>(bits >> shift);
        });
}

}  // namespace

bool detail::medial_axis_ordered_into(
    const std::uint8_t* foreground, const double* distances, std::size_t distance_count,
    const std::int64_t* priorities, std::size_t priority_count, std::size_t rows,
    std::size_t columns, std::uint8_t* output, bool require_canonical) {
    if (!foreground || !distances || !output || !rows || !columns) return false;
    const auto padded_size = padded_plane_size(rows, columns);
    if (distance_count != rows * columns || priority_count > distance_count ||
        (priority_count && !priorities)) return false;
    const auto pitch = columns + 2;
    const auto signed_pitch = static_cast<std::ptrdiff_t>(pitch);
    std::vector<std::uint8_t> state(padded_size);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* first = foreground + row * columns;
        auto* dest = state.data() + (row + 1) * pitch + 1;
        if (require_canonical) {
            if (std::any_of(first, first + columns, [](auto v) { return v > 1; })) return false;
            std::copy_n(first, columns, dest);
        } else {
            std::transform(first, first + columns, dest, [](auto v) { return v != 0; });
        }
    }

    std::vector<Site> sites(priority_count);
    std::size_t count = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto row_offset = (row + 1) * pitch + 1;
        const auto* pixels = state.data() + row_offset;
        const auto* row_distances = distances + row * columns;
        for (std::size_t col = 0; col < columns; ++col) {
            if (!pixels[col]) {
                continue;
            }
            const auto distance = row_distances[col];
            if (count == priority_count || !std::isfinite(distance) || distance < 0) {
                return false;
            }
            const auto priority = priorities[count++];
            if (priority < 0 || static_cast<std::uint64_t>(priority) >= priority_count || sites[std::size_t(priority)].offset) {
                return false;
            }
            sites[std::size_t(priority)] = {
                distance, row_offset + col,
                corner[neighborhood(pixels + col, signed_pitch)]
            };
        }
    }
    if (count != priority_count) {
        return false;
    }
    // Scores and ranks are fixed before deletion. Each table lookup sees the
    // updates from all earlier sites, exactly once in that ordered pass.
    const auto visit = [&](const Site& site) {
        auto* pixel = state.data() + site.offset;
        *pixel = keep[neighborhood(pixel, signed_pitch)];
    };
    if (!sweep_buckets(sites, visit)) {
        radix_order(sites);
        for (const auto& site : sites) visit(site);
    }
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(state.data() + (row + 1) * pitch + 1, columns, output + row * columns);
    }
    return true;
}

bool medial_axis_ordered(
    const std::uint8_t* foreground, const double* distances, std::size_t distance_count,
    const std::int64_t* priorities, std::size_t priority_count,
    std::size_t rows, std::size_t columns, std::vector<std::uint8_t>& output) {
    if (!rows || !columns || rows > medial_axis_max_extent || columns > medial_axis_max_extent ||
        distance_count != rows * columns) return false;
    std::vector<std::uint8_t> result(distance_count);
    if (!detail::medial_axis_ordered_into(foreground, distances, distance_count, priorities, priority_count,
                                         rows, columns, result.data(), true)) return false;
    output = std::move(result);
    return true;
}

}  // namespace slimcv
