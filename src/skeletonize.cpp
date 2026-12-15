#include "skeletonize_internal.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <utility>

namespace slimcv {
namespace {

// scikit-image 0.26 Zhang class table, with neighbors NW,N,NE,E,SE,S,SW,W.
// A class is a mask of the phases in which this neighborhood is removed.
constexpr std::array<std::uint8_t, 256> classes{
    0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0,
    3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2, 0,
    0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0
};

static_assert([] {
    for (unsigned code = 0; code < classes.size(); ++code)
        if ((code & 0xaa) == 0xaa && classes[code]) return false;
    return true;
}());

unsigned neighborhood(const std::uint8_t* middle, std::ptrdiff_t pitch) {
    const auto* above = middle - pitch;
    const auto* below = middle + pitch;
    return above[-1] | (above[0] << 1) | (above[1] << 2)
        | (middle[1] << 3) | (below[1] << 4) | (below[0] << 5)
        | (below[-1] << 6) | (middle[-1] << 7);
}

using Frontier = std::array<std::vector<std::size_t>, 2>;

bool remove_phase(std::vector<std::uint8_t>& state, std::ptrdiff_t pitch, unsigned phase,
                  Frontier& frontier, std::vector<std::uint8_t>& pending,
                  std::vector<std::size_t>& removed, const std::array<std::uint8_t, 256>& table,
                  unsigned upcoming) {
    removed.clear();
    const auto mask = 1u << phase;
    for (auto index : frontier[phase]) {
        pending[index] &= static_cast<std::uint8_t>(~mask);
        if (state[index] && (table[neighborhood(state.data() + index, pitch)] & mask))
            removed.push_back(index);
    }
    frontier[phase].clear();

    // Apply the whole phase at once, then revisit only surviving centers
    // whose neighborhood changed since their last check in either phase.
    for (auto index : removed)
        state[index] = 0;
    if (!upcoming) return !removed.empty();
    const std::ptrdiff_t offsets[]{-pitch - 1, -pitch, -pitch + 1, -1,
                                    1, pitch - 1, pitch, pitch + 1};
    for (auto index : removed) {
        for (auto offset : offsets) {
            const auto neighbor = index + offset;
            const auto add = upcoming & ~pending[neighbor];
            if (!state[neighbor] || !add) continue;
            if (add & 1) frontier[0].push_back(neighbor);
            if (add & 2) frontier[1].push_back(neighbor);
            pending[neighbor] |= static_cast<std::uint8_t>(add);
        }
    }
    return !removed.empty();
}

}  // namespace

bool detail::thin_frontier_padded(
    const std::uint8_t* image, std::size_t rows, std::size_t columns, SkeletonizeInput kind,
    const std::array<std::uint8_t, 256>& table, std::size_t max_iterations,
    std::vector<std::uint8_t>& padded) {
    if (!image || !rows || !columns
        || (kind != SkeletonizeInput::boolean && kind != SkeletonizeInput::uint8)) {
        return false;
    }
    std::vector<std::uint8_t> state(padded_plane_size(rows, columns));
    const auto pitch = columns + 2;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* source = image + row * columns;
        auto* destination = state.data() + (row + 1) * pitch + 1;
        if (kind == SkeletonizeInput::boolean) {
            if (std::any_of(source, source + columns, [](auto value) { return value > 1; })) {
                return false;
            }
            std::copy_n(source, columns, destination);
        } else {
            std::transform(source, source + columns, destination, [](auto value) { return value != 0; });
        }
    }

    Frontier frontier;
    std::vector<std::uint8_t> pending(state.size());
    const auto stride = static_cast<std::ptrdiff_t>(pitch);
    for (std::size_t index = pitch + 1; index < state.size() - pitch; ++index) {
        const auto* pixel = state.data() + index;
        // No phase removes a center with all four cardinal neighbors set.
        if (!*pixel || (pixel[-1] & pixel[1] & pixel[-stride] & pixel[stride]))
            continue;
        const auto phases = table[neighborhood(pixel, stride)];
        if (phases & 1)
            frontier[0].push_back(index);
        if (phases & 2)
            frontier[1].push_back(index);
        pending[index] = phases;
    }
    std::vector<std::size_t> removed;
    for (std::size_t i = 0; !max_iterations || i < max_iterations; ++i) {
        const bool last = i + 1 == max_iterations;
        const bool first = remove_phase(state, stride, 0, frontier, pending, removed, table, last ? 2 : 3);
        const bool second = remove_phase(state, stride, 1, frontier, pending, removed, table, last ? 0 : 3);
        if (!first && !second) {
            break;
        }
    }
    padded = std::move(state);
    return true;
}

bool detail::skeletonize_zhang_padded(
    const std::uint8_t* image, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::vector<std::uint8_t>& padded) {
    return thin_frontier_padded(image, rows, columns, kind, classes, 0, padded);
}

void detail::copy_planar_interior(
    const std::vector<std::uint8_t>& padded, std::size_t rows, std::size_t columns,
    std::uint8_t* destination) {
    const auto pitch = columns + 2;
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(padded.data() + (row + 1) * pitch + 1, columns, destination + row * columns);
    }
}

bool skeletonize_zhang(
    const std::uint8_t* image, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::vector<std::uint8_t>& output) {
    if (rows > 512 || columns > 512) return false;
    std::vector<std::uint8_t> padded;
    if (!detail::skeletonize_zhang_padded(image, rows, columns, kind, padded)) {
        return false;
    }
    std::vector<std::uint8_t> result(rows * columns);
    detail::copy_planar_interior(padded, rows, columns, result.data());
    output = std::move(result);
    return true;
}

namespace {
using Mask = std::uint32_t;
constexpr Mask center_bit = Mask{1} << 13;

// Expand the connected foreground by one 26-neighbor step. Each of the
// three axis dilations masks its outgoing face before shifting to avoid wrap.
constexpr bool simple(Mask mask) {
    mask &= ~center_bit;
    if (!mask) return true;
    Mask seen = mask & (0u - mask);
    constexpr Mask x0 = 0x1249249u, y0 = 0x1c0e07u, z0 = 0x1ffu;
    do {
        Mask x = seen | ((seen & ~(x0 << 2)) << 1) | ((seen & ~x0) >> 1);
        Mask y = x | ((x & ~(y0 << 6)) << 3) | ((x & ~y0) >> 3);
        Mask next = mask & (y | ((y & ~(z0 << 18)) << 9) | ((y & ~z0) >> 9));
        if (next == seen) break;
        seen = next;
    } while (seen != mask);
    return seen == mask;
}

// Each octant contributes 1/8 of the center cube, 1/4 of each unshared
// face, 1/2 of each unshared edge and one unshared vertex (scaled by 8).
template<unsigned Octant>
constexpr auto octant_delta = [] {
    std::array<std::int8_t, 128> table{};
    constexpr unsigned center = 7 - Octant, below = (1u << center) - 1;
    for (unsigned k = 0; k < table.size(); ++k) {
        const unsigned bits = (k & below) | ((k & ~below) << 1);
        const auto occupied = [&](unsigned axes) { return (bits >> (center ^ axes)) & 1; };
        int delta = -1 + 8 * (k == 0);
        for (unsigned a : {1u, 2u, 4u}) {
            delta += 2 * !occupied(a);
            for (unsigned b = a << 1; b <= 4; b <<= 1)
                delta -= 4 * !(occupied(a) || occupied(b) || occupied(a | b));
        }
        table[k] = static_cast<std::int8_t>(delta);
    }
    return table;
}();
constexpr std::array euler_delta{octant_delta<0>, octant_delta<1>, octant_delta<2>, octant_delta<3>,
                                  octant_delta<4>, octant_delta<5>, octant_delta<6>, octant_delta<7>};

constexpr bool euler_invariant(Mask mask) {
    int delta = 0;
    for (unsigned o = 0; o < 8; ++o) {
        const unsigned base = (o & 1) + 3 * ((o >> 1) & 1) + 9 * (o >> 2);
        const auto m = mask >> base;
        const unsigned cube = (m & 3) | (((m >> 3) & 3) << 2) |
                              (((m >> 9) & 3) << 4) | (((m >> 12) & 3) << 6);
        const unsigned below = (1u << (7 - o)) - 1;
        delta += euler_delta[o][(cube & below) | ((cube >> 1) & ~below)];
    }
    return delta == 0;
}

const auto lee_planar = [] {
    std::array<std::uint8_t, 256> table{};
    constexpr unsigned positions[]{9, 10, 11, 14, 17, 16, 15, 12};
    for (unsigned code = 0; code < table.size(); ++code) {
        Mask mask = center_bit;
        for (unsigned i = 0; i < 8; ++i) mask |= ((code >> i) & 1u) << positions[i];
        if (simple(mask))
            table[code] = 1 | (unsigned(std::popcount(code) != 1 && euler_invariant(mask)) << 1);
    }
    return table;
}();

Mask packed_neighborhood(const std::uint8_t* p, std::ptrdiff_t pitch, std::ptrdiff_t plane) {
    Mask mask = 0;
    unsigned shift = 0;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y, shift += 3) {
            const auto* row = p + z * plane + y * pitch;
            mask |= (Mask(row[-1]) | (Mask(row[0]) << 1) | (Mask(row[1]) << 2)) << shift;
        }
    return mask;
}

template<bool Planar>
void lee(const std::uint8_t* input, std::size_t depth, std::size_t rows, std::size_t cols,
         std::span<std::uint8_t> work) {
    const auto plane_size = detail::padded_plane_size(rows, cols);
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (depth > limit - 2 || (!Planar && depth + 2 > limit / plane_size))
        throw std::length_error("padded Lee volume overflows");
    const auto plane = static_cast<std::ptrdiff_t>(plane_size);
    const auto pitch = static_cast<std::ptrdiff_t>(cols + 2);
    const auto origin = (Planar ? 0 : plane) + pitch + 1;
    if (work.size() != plane_size * (Planar ? 1 : depth + 2))
        throw std::invalid_argument("Lee workspace does not match padded geometry");
    std::fill(work.begin(), work.end(), std::uint8_t{0});
    for (std::size_t z = 0; z < depth; ++z)
        for (std::size_t y = 0; y < rows; ++y) {
            std::transform(input, input + cols, work.data() + origin + z * plane_size + y * pitch,
                           [](auto v) { return v != 0; });
            input += cols;
        }

    constexpr unsigned dirs = Planar ? 4 : 6;
    const std::ptrdiff_t steps[]{-pitch, pitch, 1, -1, plane, -plane};
    std::array<std::ptrdiff_t, Planar ? 8 : 26> adjacent{};
    unsigned n = 0;
    for (int z = Planar ? 0 : -1; z <= (Planar ? 0 : 1); ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x)
                if (z || y || x) adjacent[n++] = z * plane + y * pitch + x;
    std::array<std::vector<std::size_t>, dirs> dirty;
    std::vector<std::uint8_t> pending(work.size());
    const auto enqueue = [&](std::size_t p) {
        for (unsigned d = 0; d < dirs; ++d)
            if (!(pending[p] & (1u << d)) && !work[p + steps[d]]) {
                dirty[d].push_back(p);
                pending[p] |= static_cast<std::uint8_t>(1u << d);
            }
    };
    for (std::size_t i = 0; i < work.size(); ++i)
        if (work[i]) enqueue(i);

    std::vector<std::size_t> snapshot;
    bool changed;
    do {
        changed = false;
        for (unsigned d = 0; d < dirs; ++d) {
            snapshot.clear();
            snapshot.swap(dirty[d]);
            if (snapshot.empty()) continue;
            const auto workers = detail::active_workers(std::min(limit / 32, snapshot.size()) * 32);
            detail::partition(snapshot.size(), workers, [&](auto begin, auto end, auto) {
                for (auto i = begin; i < end; ++i) {
                    const auto p = snapshot[i];
                    pending[p] &= static_cast<std::uint8_t>(~(1u << d));
                    bool candidate = false;
                    if (work[p]) {
                        if constexpr (Planar) candidate = (lee_planar[neighborhood(work.data() + p, pitch)] & 2) != 0;
                        else {
                            const auto mask = packed_neighborhood(work.data() + p, pitch, plane);
                            candidate = std::popcount(mask) != 2 && euler_invariant(mask) && simple(mask);
                        }
                    }
                    if (!candidate) snapshot[i] = 0;
                }
            });
            std::erase(snapshot, std::size_t{0});
            // Discovery uses a fixed snapshot. Its raster order, not dirty-list
            // insertion or worker order, controls the sequential simplicity recheck.
            if (!std::is_sorted(snapshot.begin(), snapshot.end())) std::sort(snapshot.begin(), snapshot.end());
            for (auto p : snapshot) {
                bool remove;
                if constexpr (Planar) remove = (lee_planar[neighborhood(work.data() + p, pitch)] & 1) != 0;
                else remove = simple(packed_neighborhood(work.data() + p, pitch, plane));
                if (!remove) continue;
                work[p] = 0;
                changed = true;
                for (auto delta : adjacent)
                    if (work[p + delta]) enqueue(p + delta);
            }
        }
    } while (changed);
}
} // namespace

void detail::skeletonize_lee_padded(const std::uint8_t* input, std::size_t planes, std::size_t rows,
                                   std::size_t columns, std::span<std::uint8_t> work) {
    if (planes == 1) lee<true>(input, planes, rows, columns, work);
    else lee<false>(input, planes, rows, columns, work);
}

void skeletonize_lee_into(
    const std::uint8_t* image, std::size_t planes, std::size_t rows, std::size_t columns,
    SkeletonizeInput kind, std::uint8_t* output) {
    if (kind != SkeletonizeInput::boolean && kind != SkeletonizeInput::uint8) {
        throw std::invalid_argument("unsupported skeletonize input kind");
    }
    if (!planes || !rows || !columns) {
        return;
    }
    if (!image || !output) {
        throw std::invalid_argument("skeletonize_lee_into requires nonnull buffers");
    }
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    const auto plane_size = detail::padded_plane_size(rows, columns);
    if (planes > limit / rows || planes * rows > limit / columns) {
        throw std::length_error("skeletonize_lee_into input extent overflows");
    }
    const bool planar = (planes == 1);
    if (!planar && (planes > limit - 2 || planes + 2 > limit / plane_size)) {
        throw std::length_error("padded Lee volume overflows");
    }
    const std::size_t total = planes * rows * columns;
    if (kind == SkeletonizeInput::boolean) {
        if (std::any_of(image, image + total, [](std::uint8_t v) { return v > 1; })) {
            throw std::invalid_argument("skeletonize_lee_into boolean input must contain only 0 or 1");
        }
    }
    std::vector<std::uint8_t> work(plane_size * (planar ? std::size_t{1} : planes + 2));
    detail::skeletonize_lee_padded(image, planes, rows, columns, work);
    const auto pitch = columns + 2;
    const auto origin = (planar ? std::size_t{0} : plane_size) + pitch + 1;
    for (std::size_t z = 0; z < planes; ++z) {
        for (std::size_t y = 0; y < rows; ++y) {
            std::copy_n(work.data() + origin + z * plane_size + y * pitch,
                        columns, output + (z * rows + y) * columns);
        }
    }
}

}  // namespace slimcv
