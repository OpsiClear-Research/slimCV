#include "slimcv/graph_paths.hpp"
#include "execution.hpp"
#include "graph_paths_frontier.hpp"
#ifdef SLIMCV_AVX2
#include "simd_graph_paths_avx2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER)
#define SLIMCV_NOINLINE __declspec(noinline)
#define SLIMCV_FORCEINLINE __forceinline
#define SLIMCV_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define SLIMCV_NOINLINE __attribute__((noinline))
#define SLIMCV_FORCEINLINE __attribute__((always_inline)) inline
#define SLIMCV_RESTRICT __restrict__
#else
#define SLIMCV_NOINLINE
#define SLIMCV_FORCEINLINE inline
#define SLIMCV_RESTRICT
#endif

namespace slimcv::graph_paths {

namespace detail {
struct GridAccess {
    static const std::array<std::vector<std::uint64_t>, 3>& axis_moves(const Grid& g) { return g.axis_moves_; }
    static const std::array<std::uint32_t, 9>& reciprocals(const Grid& g) { return g.reciprocals_; }
    static const std::array<unsigned, 9>& shifts(const Grid& g) { return g.shifts_; }
    static const std::array<unsigned, 9>& storage_axes(const Grid& g) { return g.storage_axes_; }
};
} // namespace detail

namespace {

constexpr auto infinity = std::numeric_limits<double>::infinity();
constexpr auto max_finite = (std::numeric_limits<double>::max)();
constexpr auto max_size = (std::numeric_limits<Index>::max)() / 2;
using Slot = std::uint32_t;
constexpr auto absent = (std::numeric_limits<Slot>::max)();
constexpr std::size_t max_tls_scratch_bytes = 4 * 1024 * 1024;

inline unsigned countr_zero_u64(std::uint64_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

inline double abs_branchless(double d) {
    return d < 0.0 ? -d : d;
}

unsigned first_move(std::uint64_t mask) {
    return countr_zero_u64(mask);
}

struct BestChild {
    double value;
    std::uint32_t offset;
};

inline BestChild best_child_8_scalar(const double* v) {
    const unsigned a = v[0] <= v[1] ? 0u : 1u;
    const unsigned b = v[2] <= v[3] ? 2u : 3u;
    const unsigned c = v[4] <= v[5] ? 4u : 5u;
    const unsigned d = v[6] <= v[7] ? 6u : 7u;
    const unsigned ab = v[a] <= v[b] ? a : b;
    const unsigned cd = v[c] <= v[d] ? c : d;
    const unsigned best = v[ab] <= v[cd] ? ab : cd;
    return {v[best], best};
}

struct ScalarSelect8 {
    bool use_avx2 = false;

    BestChild operator()(const double* values) const {
#ifdef SLIMCV_AVX2
        if (use_avx2) {
            const auto r = slimcv::detail::best_child_8_avx2(values);
            return {r.value, r.offset};
        }
#endif
        return best_child_8_scalar(values);
    }
};

inline ScalarSelect8 default_scalar_select() {
#ifdef SLIMCV_AVX2
    return ScalarSelect8{slimcv::has_avx2()};
#else
    return ScalarSelect8{false};
#endif
}

using Frontier = slimcv::detail::TournamentTree<ScalarSelect8>;
using IndexedHeap8Scalar = slimcv::detail::IndexedHeap8<ScalarSelect8>;

struct PathScratch {
    std::vector<double> tentative;
    std::vector<Slot> slot;
    std::vector<Offset> predecessor;
    std::vector<std::uint64_t> settled;

    void prepare_lazy(std::size_t size, bool path_only = true) {
        tentative.resize(size);
        predecessor.resize(size);
        slot.resize(size);
        if (!path_only) {
            std::fill_n(tentative.data(), size, infinity);
            std::memset(predecessor.data(), 0xFF, size * sizeof(Offset));
        }
        std::memset(slot.data(), 0, size * sizeof(Slot));
    }

    void prepare(std::size_t size) {
        const std::size_t words = (size + 63) / 64;
        tentative.resize(size);
        predecessor.resize(size);
        settled.resize(words);
        slot.resize(size);
        std::fill_n(tentative.data(), size, infinity);
        std::memset(predecessor.data(), 0xFF, size * sizeof(Offset));
        std::fill_n(settled.data(), words, std::uint64_t{0});
        std::fill_n(slot.data(), size, absent);
    }
};

struct LazyTlsScratch {
    std::vector<Slot> slot;
    std::vector<double> keys;
    std::vector<std::uint32_t> nodes;
};

LazyTlsScratch& lazy_tls() {
    thread_local LazyTlsScratch tls;
    return tls;
}

std::size_t path_scratch_bytes(std::size_t size) {
    return size * (sizeof(double) + sizeof(Slot) + sizeof(Offset))
         + ((size + 63) / 64) * sizeof(std::uint64_t);
}

template<class Visit>
void visit_moves(const Grid& grid, const Index* point, const Visit& visit) {
    const auto count = grid.offsets().size();
    if (grid.has_move_masks()) {
        auto mask = grid.move_mask(point);
        if (mask == (~std::uint64_t{0} >> (64 - count))) {
            for (std::size_t move = 0; move < count; ++move) visit(move);
        } else {
            while (mask != 0) {
                visit(first_move(mask));
                mask &= mask - 1;
            }
        }
    } else {
        for (std::size_t move = 0; move < count; ++move) {
            if (grid.contains_move(point, move)) visit(move);
        }
    }
}

Shape trace_path(const Grid& grid, Index end, const Offset* predecessor) {
    Shape path;
    for (auto node = end; node >= 0 && node < grid.size();) {
        path.push_back(node);
        const auto move = predecessor[node];
        if (move == -1) {
            std::reverse(path.begin(), path.end());
            return path;
        }
        if (move < 0 || static_cast<std::size_t>(move) >= grid.offsets().size()
            || path.size() >= static_cast<std::size_t>(grid.size())) break;
        node -= grid.delta(static_cast<std::size_t>(move));
    }
    throw std::invalid_argument("invalid traceback offsets");
}

Index search_with_hooks(const Grid& grid, const double* costs, const Shape& starts,
                        const Shape& ends, const Search& options, double* distance,
                        Offset* predecessor, const Hooks& hooks, Shape* pending) {
    std::fill_n(distance, grid.size(), infinity);
    std::fill_n(predecessor, grid.size(), Offset{-2});
    Frontier queue(grid.size(), nullptr, default_scalar_select());
    if (pending) queue.reset_slots(std::move(*pending));
    Shape origins;
    if (hooks.connect) origins.resize(grid.size(), -1);
    const bool geometric = options.cost == Cost::geometric || options.cost == Cost::connect;
    const bool start_cost = options.cost == Cost::destination || options.cost == Cost::connect;
    std::array<double, 64> small_half_lengths;
    std::vector<double> large_half_lengths;
    double* half_lengths = small_half_lengths.data();
    if (geometric) {
        const auto count = grid.offsets().size();
        if (count > small_half_lengths.size()) {
            large_half_lengths.resize(count);
            half_lengths = large_half_lengths.data();
        }
        for (std::size_t move = 0; move < count; ++move) half_lengths[move] = grid.length(move) * 0.5;
    }
    std::vector<std::uint8_t> targets;
    if (ends.size() > 8) {
        targets.resize(grid.size());
        for (const auto end : ends) targets[end] = 1;
    }
    for (std::size_t i = 0; i < starts.size(); ++i) {
        const auto node = starts[i];
        predecessor[node] = -1;
        const auto initial = costs[node];
        if (std::isnan(initial)) continue;
        const auto value = start_cost ? initial : 0.0;
        queue.push_replace(value, node);
        if (hooks.connect) origins[node] = static_cast<Index>(i);
    }
    std::size_t found = 0;
    Index last_end = -1;
    std::array<Index, 9> point{};
    for (std::ptrdiff_t iteration = 0; iteration < options.max_visits && !queue.empty(); ++iteration) {
        const auto [node, cumulative] = queue.pop();
        if (node < 0) continue;
        distance[node] = cumulative;
        if (hooks.goal) {
            const auto goal = hooks.goal(node, cumulative);
            if (goal == 1) continue;
            if (goal > 1) break;
        }
        if (options.use_ends) {
            const bool reached = targets.empty()
                ? std::find(ends.begin(), ends.end(), node) != ends.end()
                : targets[node] != 0;
            if (reached) {
                ++found;
                last_end = node;
            }
            if ((found && !options.all_ends) || found == ends.size()) break;
        }
        grid.coordinates(node, point.data());
        visit_moves(grid, point.data(), [&](std::size_t move) {
            const auto next = node + grid.delta(move);
            if (distance[next] != infinity) {
                if (hooks.examine) hooks.examine(node, next, grid.length(move));
                if (hooks.connect && origins[node] >= 0 && origins[next] >= 0
                    && origins[node] != origins[next]) {
                    hooks.connect(origins[node], origins[next], node, next, cumulative, distance[next]);
                }
                return;
            }
            const auto destination = costs[next];
            if (!(destination >= 0.0 && destination < infinity && !(destination > options.step_cost))) return;
            double step = destination;
            switch (options.cost) {
            case Cost::geometric:
            case Cost::connect:
                step = half_lengths[move] * (costs[node] + destination);
                break;
            case Cost::difference:
                step = std::abs(costs[node] - destination);
                break;
            default:
                if (hooks.travel) step = hooks.travel(costs[node], destination, grid.length(move));
                break;
            }
            const auto candidate = cumulative + step;
            if (candidate < infinity && queue.push_checked(candidate, next)) {
                predecessor[next] = static_cast<Offset>(move);
                if (hooks.update) hooks.update(node, next, grid.length(move));
                if (hooks.connect) origins[next] = origins[node];
            }
        });
    }
    if (pending) *pending = queue.remaining_slots();
    return last_end;
}

void compute_2d_interior_bounds(const Grid& grid, unsigned minor_axis, unsigned major_axis,
                                Index& lo_major, Index& hi_major,
                                Index& lo_minor, Index& hi_minor) {
    const auto& shape = grid.shape();
    lo_major = 0;
    hi_major = shape[major_axis];
    lo_minor = 0;
    hi_minor = shape[minor_axis];
    for (const auto& off : grid.offsets()) {
        const auto dm = static_cast<std::int64_t>(off[major_axis]);
        const auto dr = static_cast<std::int64_t>(off[minor_axis]);
        lo_major = std::max(lo_major, static_cast<Index>(
            std::clamp<std::int64_t>(-dm, 0, shape[major_axis])));
        hi_major = std::min(hi_major, static_cast<Index>(
            std::clamp<std::int64_t>(shape[major_axis] - dm, 0, shape[major_axis])));
        lo_minor = std::max(lo_minor, static_cast<Index>(
            std::clamp<std::int64_t>(-dr, 0, shape[minor_axis])));
        hi_minor = std::min(hi_minor, static_cast<Index>(
            std::clamp<std::int64_t>(shape[minor_axis] - dr, 0, shape[minor_axis])));
    }
}

enum class LazyOutcome { ok, fallback, nan };

template<Cost cost_mode, bool path_only>
SLIMCV_FORCEINLINE LazyOutcome relax_lazy_move(
    std::size_t m, Index node, Index delta, double half_len,
    double current, double cumulative, double step_limit, bool reject_nan,
    const double* SLIMCV_RESTRICT costs, Slot* SLIMCV_RESTRICT slot,
    double* SLIMCV_RESTRICT tentative, Offset* SLIMCV_RESTRICT pred_buf,
    IndexedHeap8Scalar& heap) {
    const Index next = node + delta;
    const double destination = costs[next];
    if (!(destination >= 0.0 && destination <= step_limit)) {
        if (reject_nan && !(destination == destination)) return LazyOutcome::nan;
        return LazyOutcome::ok;
    }
    double step = destination;
    if constexpr (cost_mode == Cost::geometric) {
        step = half_len * (current + destination);
    } else if constexpr (cost_mode == Cost::difference) {
        step = abs_branchless(current - destination);
    }
    const double candidate = cumulative + step;
    const Slot s = slot[next];
    const double prev_tent = (path_only && s == 0u) ? infinity : tentative[next];
    if (candidate < prev_tent) {
        tentative[next] = candidate;
        pred_buf[next] = static_cast<Offset>(m);
        heap.push_or_decrease(candidate, static_cast<std::uint32_t>(next));
    } else if (candidate == prev_tent && candidate < infinity) [[unlikely]] {
        if (s != 1u) return LazyOutcome::fallback;
    }
    return LazyOutcome::ok;
}

template<Cost cost_mode, bool path_only>
LazyOutcome search_lazy_impl(const Grid& grid, const double* costs, const Shape& starts,
                             const Shape& ends, const Search& options, double* distance,
                             Offset* predecessor, Shape* pending, PathScratch* scratch,
                             int end_axis, bool include_start_cost, bool reject_nan,
                             bool track_pending, bool* stopped_early, Index& last_end) {
    const auto grid_size = grid.size();
    if (grid_size <= 0
        || static_cast<std::uint64_t>(grid_size) > (std::numeric_limits<std::uint32_t>::max)()) {
        return LazyOutcome::fallback;
    }
    if ((!path_only && pending && !pending->empty()) || options.max_visits <= 0 || starts.empty()) {
        return LazyOutcome::fallback;
    }

    const bool start_cost = cost_mode == Cost::destination || include_start_cost;
    for (const auto node : starts) {
        const double initial = costs[node];
        if (!(initial == initial)) {
            return reject_nan ? LazyOutcome::nan : LazyOutcome::fallback;
        }
        if (!(initial >= 0.0 && initial < infinity)) {
            return LazyOutcome::fallback;
        }
    }
    if (starts.size() > 1 && !start_cost) {
        return LazyOutcome::fallback;
    }

    const auto move_count = grid.offsets().size();
    std::array<double, 64> small_half_lengths;
    std::vector<double> large_half_lengths;
    double* half_lengths = small_half_lengths.data();
    if constexpr (cost_mode == Cost::geometric) {
        if (move_count > small_half_lengths.size()) {
            large_half_lengths.resize(move_count);
            half_lengths = large_half_lengths.data();
        }
        for (std::size_t m = 0; m < move_count; ++m) {
            const double len = grid.length(m);
            if (!(len >= 0.0 && len < infinity)) return LazyOutcome::fallback;
            half_lengths[m] = len * 0.5;
        }
    }

    auto& tls = lazy_tls();
    std::vector<Slot> local_slot;
    Slot* slot = nullptr;
    double* tentative = nullptr;
    Offset* pred_buf = nullptr;
    if constexpr (path_only) {
        scratch->prepare_lazy(static_cast<std::size_t>(grid_size), true);
        tentative = scratch->tentative.data();
        pred_buf = scratch->predecessor.data();
        slot = scratch->slot.data();
    } else {
        std::fill_n(distance, grid_size, infinity);
        std::fill_n(predecessor, grid_size, Offset{-2});
        tentative = distance;
        pred_buf = predecessor;
        const std::size_t slot_bytes = static_cast<std::size_t>(grid_size) * sizeof(Slot);
        if (slot_bytes <= max_tls_scratch_bytes) {
            tls.slot.resize(static_cast<std::size_t>(grid_size));
            slot = tls.slot.data();
        } else {
            local_slot.resize(static_cast<std::size_t>(grid_size));
            slot = local_slot.data();
        }
        std::memset(slot, 0, slot_bytes);
    }

    std::vector<double> local_keys;
    std::vector<std::uint32_t> local_nodes;
    const bool use_tls_heap = static_cast<std::size_t>(grid_size) <= 262144;
    const std::size_t init_cap = std::max<std::size_t>(
        256, std::min<std::size_t>(static_cast<std::size_t>(grid_size) / 8, 4096));
    IndexedHeap8Scalar heap;
    heap.init(init_cap, use_tls_heap ? tls.keys : local_keys,
              use_tls_heap ? tls.nodes : local_nodes, slot, default_scalar_select());

    std::vector<std::uint8_t> targets;
    if constexpr (!path_only) {
        if (options.use_ends && ends.size() > 8) {
            targets.resize(grid_size);
            for (const auto end : ends) targets[end] = 1;
        }
    }

    for (std::size_t i = 0; i < starts.size(); ++i) {
        const auto node = starts[i];
        if (slot[node] != 0u) {
            return LazyOutcome::fallback;
        }
        pred_buf[node] = -1;
        const double value = start_cost ? costs[node] : 0.0;
        tentative[node] = value;
        heap.push_or_decrease(value, static_cast<std::uint32_t>(node));
    }

    const double step_limit = (options.step_cost < max_finite) ? options.step_cost : max_finite;
    const Index single_end = (path_only && end_axis < 0 && !ends.empty()) ? ends.front() : -1;
    const Index end_extent = path_only && end_axis >= 0
        ? grid.shape()[static_cast<std::size_t>(end_axis)] - 1
        : 0;
    std::size_t found = 0;
    Index found_last_end = -1;
    std::ptrdiff_t iteration = 0;

    const auto check_stop = [&](Index node) -> bool {
        if constexpr (path_only) {
            if (end_axis < 0 && node == single_end) {
                found_last_end = node;
                return true;
            }
        } else if (options.use_ends) {
            const bool reached = targets.empty()
                ? std::find(ends.begin(), ends.end(), node) != ends.end()
                : targets[node] != 0;
            if (reached) {
                ++found;
                found_last_end = node;
            }
            if ((found && !options.all_ends) || found == ends.size()) return true;
        }
        return false;
    };

    const bool use_2d = grid.shape().size() == 2 && grid.has_move_masks() && move_count <= 8;
    if (use_2d) {
        Index deltas[8]{};
        double half_2d[8]{};
        for (std::size_t m = 0; m < move_count; ++m) {
            deltas[m] = grid.delta(m);
            if constexpr (cost_mode == Cost::geometric) {
                half_2d[m] = half_lengths[m];
            }
        }
        const auto& ga_axes = detail::GridAccess::storage_axes(grid);
        const auto& ga_recips = detail::GridAccess::reciprocals(grid);
        const auto& ga_shifts = detail::GridAccess::shifts(grid);
        const auto& ga_masks = detail::GridAccess::axis_moves(grid);
        const unsigned minor_axis = ga_axes[0];
        const unsigned major_axis = ga_axes[1];
        const Index major_stride = grid.strides()[major_axis];
        const std::uint32_t major_recip = ga_recips[major_axis];
        const unsigned major_shift = ga_shifts[major_axis];
        const std::uint64_t* moves_0 = ga_masks[0].data();
        const std::uint64_t* moves_1 = ga_masks[1].data();
        Index lo_major = 0, hi_major = 0, lo_minor = 0, hi_minor = 0;
        compute_2d_interior_bounds(grid, minor_axis, major_axis, lo_major, hi_major, lo_minor, hi_minor);
        const std::uint32_t span_major = (hi_major > lo_major) ? static_cast<std::uint32_t>(hi_major - lo_major) : 0u;
        const std::uint32_t span_minor = (hi_minor > lo_minor) ? static_cast<std::uint32_t>(hi_minor - lo_minor) : 0u;

        while (iteration < options.max_visits && !heap.empty()) {
            const double cumulative = heap.top_key();
            const Index node = static_cast<Index>(heap.top_node());
            heap.pop_settle();
            if (heap.top_key() == cumulative) [[unlikely]] {
                return LazyOutcome::fallback;
            }

            ++iteration;
            if (check_stop(node)) break;

            Index q = 0, r = 0;
            if (major_recip == 1u) {
                q = node >> major_shift;
                r = node & (major_stride - 1);
            } else {
                q = static_cast<Index>((static_cast<std::uint64_t>(node) * major_recip) >> major_shift);
                r = node - q * major_stride;
            }
            if (path_only && end_axis >= 0) {
                const Index end_coord = (end_axis == static_cast<int>(major_axis)) ? q : r;
                if (end_coord == end_extent) {
                    found_last_end = node;
                    break;
                }
            }

            const double current = costs[node];
            if (static_cast<std::uint32_t>(q - lo_major) < span_major &&
                static_cast<std::uint32_t>(r - lo_minor) < span_minor) {
                for (std::size_t m = 0; m < move_count; ++m) {
                    const auto res = relax_lazy_move<cost_mode, path_only>(
                        m, node, deltas[m], half_2d[m], current, cumulative, step_limit,
                        reject_nan, costs, slot, tentative, pred_buf, heap);
                    if (res != LazyOutcome::ok) return res;
                }
            } else {
                Index point[2];
                point[major_axis] = q;
                point[minor_axis] = r;
                auto rem = moves_0[point[0]] & moves_1[point[1]];
                while (rem != 0) {
                    const auto m = first_move(rem);
                    rem &= rem - 1;
                    const auto res = relax_lazy_move<cost_mode, path_only>(
                        m, node, deltas[m], half_2d[m], current, cumulative, step_limit,
                        reject_nan, costs, slot, tentative, pred_buf, heap);
                    if (res != LazyOutcome::ok) return res;
                }
            }
        }
    } else {
        std::array<Index, 9> point{};
        while (iteration < options.max_visits && !heap.empty()) {
            const double cumulative = heap.top_key();
            const Index node = static_cast<Index>(heap.top_node());
            heap.pop_settle();
            if (heap.top_key() == cumulative) [[unlikely]] {
                return LazyOutcome::fallback;
            }

            ++iteration;
            if (check_stop(node)) break;

            grid.coordinates(node, point.data());
            if (path_only && end_axis >= 0 && point[end_axis] == end_extent) {
                found_last_end = node;
                break;
            }

            const double current = costs[node];
            const auto relax_nd = [&](std::size_t m) -> LazyOutcome {
                const double hl = (cost_mode == Cost::geometric) ? half_lengths[m] : 0.0;
                return relax_lazy_move<cost_mode, path_only>(
                    m, node, grid.delta(m), hl, current, cumulative, step_limit,
                    reject_nan, costs, slot, tentative, pred_buf, heap);
            };
            if (grid.has_move_masks()) {
                auto mask = grid.move_mask(point.data());
                if (mask == (~std::uint64_t{0} >> (64 - move_count))) {
                    for (std::size_t m = 0; m < move_count; ++m) {
                        const auto res = relax_nd(m);
                        if (res != LazyOutcome::ok) return res;
                    }
                } else {
                    while (mask != 0) {
                        const auto res = relax_nd(first_move(mask));
                        if (res != LazyOutcome::ok) return res;
                        mask &= mask - 1;
                    }
                }
            } else {
                for (std::size_t m = 0; m < move_count; ++m) {
                    if (grid.contains_move(point.data(), m)) {
                        const auto res = relax_nd(m);
                        if (res != LazyOutcome::ok) return res;
                    }
                }
            }
        }
    }

    if constexpr (!path_only) {
        bool had_pending = false;
        if (!heap.empty()) {
            if (track_pending && pending) {
                return LazyOutcome::fallback;
            }
            for (std::size_t idx = 7; idx < heap.end(); ++idx) {
                const Index u = static_cast<Index>(heap.node_at(idx));
                distance[u] = infinity;
            }
            had_pending = true;
        }
        if (stopped_early) *stopped_early = had_pending;
    }
    last_end = found_last_end;
    return LazyOutcome::ok;
}

template<Cost cost_mode>
LazyOutcome search_lazy(const Grid& grid, const double* costs, const Shape& starts,
                        const Shape& ends, const Search& options, double* distance,
                        Offset* predecessor, Shape* pending, PathScratch* scratch,
                        int end_axis, bool include_start_cost, bool reject_nan,
                        bool path_only, bool track_pending, bool* stopped_early,
                        Index& last_end) {
    return path_only
        ? search_lazy_impl<cost_mode, true>(
              grid, costs, starts, ends, options, distance, predecessor, pending, scratch,
              end_axis, include_start_cost, reject_nan, track_pending, stopped_early, last_end)
        : search_lazy_impl<cost_mode, false>(
              grid, costs, starts, ends, options, distance, predecessor, pending, scratch,
              end_axis, include_start_cost, reject_nan, track_pending, stopped_early, last_end);
}

template<Cost cost_mode>
bool search_hookless(const Grid& grid, const double* costs, const Shape& starts,
                     const Shape& ends, const Search& options, double* distance,
                     Offset* predecessor, Shape* pending, PathScratch* scratch,
                     int end_axis, bool include_start_cost, bool reject_nan,
                     bool path_only, bool track_pending, bool* stopped_early,
                     Index& last_end, Shape* bidir_path = nullptr,
                     double* bidir_cost = nullptr) {
    if (reject_nan) {
        for (const auto node : starts) {
            const double c = costs[node];
            if (!(c == c)) return false;
        }
    }

    const auto grid_size = grid.size();
    const auto move_count = grid.offsets().size();
    const bool use_2d = grid.shape().size() == 2 && grid.has_move_masks() && move_count <= 8;

#ifdef SLIMCV_AVX2
    if (use_2d && slimcv::has_avx2()) {
        const auto& ga_axes = detail::GridAccess::storage_axes(grid);
        const auto& ga_recips = detail::GridAccess::reciprocals(grid);
        const auto& ga_shifts = detail::GridAccess::shifts(grid);
        const auto& ga_masks = detail::GridAccess::axis_moves(grid);
        slimcv::detail::GraphPaths2DParams params{};
        if constexpr (cost_mode == Cost::geometric) {
            params.cost_mode = 1;
            for (std::size_t m = 0; m < move_count; ++m) params.half_lengths[m] = grid.length(m) * 0.5;
        } else if constexpr (cost_mode == Cost::difference) {
            params.cost_mode = 2;
        } else {
            params.cost_mode = 0;
        }
        params.path_only = path_only;
        params.all_ends = options.all_ends;
        params.use_ends = options.use_ends;
        params.include_start_cost = include_start_cost;
        params.reject_nan = reject_nan;
        params.track_pending = track_pending;
        params.end_axis = end_axis;
        params.max_visits = options.max_visits;
        params.step_cost = options.step_cost;
        params.grid_size = grid_size;
        params.shape[0] = grid.shape()[0];
        params.shape[1] = grid.shape()[1];
        for (std::size_t m = 0; m < move_count; ++m) params.deltas[m] = grid.delta(m);
        params.move_count = move_count;
        params.minor_axis = ga_axes[0];
        params.major_axis = ga_axes[1];
        params.major_stride = grid.strides()[params.major_axis];
        params.major_recip = ga_recips[params.major_axis];
        params.major_shift = ga_shifts[params.major_axis];
        compute_2d_interior_bounds(grid, params.minor_axis, params.major_axis,
                                   params.lo_major, params.hi_major,
                                   params.lo_minor, params.hi_minor);
        params.moves_0 = ga_masks[0].data();
        params.moves_1 = ga_masks[1].data();
        params.costs = costs;
        params.starts = starts.data();
        params.start_count = starts.size();
        params.ends = ends.data();
        params.end_count = ends.size();
        if (path_only) {
            scratch->prepare_lazy(static_cast<std::size_t>(grid_size), true);
            params.tentative = scratch->tentative.data();
            params.pred_buf = scratch->predecessor.data();
            params.slot_buf = scratch->slot.data();
            params.pending = nullptr;
            params.bidir_path = bidir_path;
            params.bidir_cost = bidir_cost;
        } else {
            params.tentative = distance;
            params.pred_buf = predecessor;
            params.pending = pending;
        }
        params.last_end = &last_end;
        params.stopped_early = stopped_early;

        const int lazy_res = slimcv::detail::search_lazy_2d_avx2(params);
        if (lazy_res == 0) return true;
        if (lazy_res == 2) return false;
        if (path_only) {
            scratch->prepare(static_cast<std::size_t>(grid_size));
            params.tentative = scratch->tentative.data();
            params.pred_buf = scratch->predecessor.data();
            params.slot_buf = scratch->slot.data();
            params.settled_words = scratch->settled.data();
        }
        return slimcv::detail::search_hookless_2d_avx2(params);
    }
#endif
    (void)bidir_path;
    (void)bidir_cost;

    const LazyOutcome lazy_res = search_lazy<cost_mode>(
        grid, costs, starts, ends, options, distance, predecessor, pending, scratch,
        end_axis, include_start_cost, reject_nan, path_only, track_pending, stopped_early, last_end);
    if (lazy_res == LazyOutcome::ok) return true;
    if (lazy_res == LazyOutcome::nan) return false;

    if (path_only) {
        scratch->prepare(static_cast<std::size_t>(grid_size));
    }

    const std::size_t words = (static_cast<std::size_t>(grid_size) + 63) / 64;
    std::vector<std::uint64_t> owned_settled;
    std::uint64_t* settled_words = nullptr;
    double* tentative = nullptr;
    Offset* pred_buf = nullptr;
    Slot* slot_buf = nullptr;
    if (path_only) {
        tentative = scratch->tentative.data();
        pred_buf = scratch->predecessor.data();
        slot_buf = scratch->slot.data();
        settled_words = scratch->settled.data();
    } else {
        std::fill_n(distance, grid_size, infinity);
        std::fill_n(predecessor, grid_size, Offset{-2});
        tentative = distance;
        pred_buf = predecessor;
        owned_settled.assign(words, 0);
        settled_words = owned_settled.data();
    }

    const auto is_settled = [settled_words](Index node) {
        return ((settled_words[static_cast<std::size_t>(node) >> 6] >> (node & 63)) & 1u) != 0;
    };
    const auto set_settled = [settled_words](Index node) {
        settled_words[static_cast<std::size_t>(node) >> 6] |= (std::uint64_t{1} << (node & 63));
    };

    Frontier queue(grid_size, slot_buf, default_scalar_select());
    if (!path_only && pending && !pending->empty()) {
        queue.reset_slots(reject_nan ? Shape(*pending) : std::move(*pending));
    }

    std::array<double, 64> small_half_lengths;
    std::vector<double> large_half_lengths;
    double* half_lengths = small_half_lengths.data();
    if constexpr (cost_mode == Cost::geometric) {
        if (move_count > small_half_lengths.size()) {
            large_half_lengths.resize(move_count);
            half_lengths = large_half_lengths.data();
        }
        for (std::size_t m = 0; m < move_count; ++m) half_lengths[m] = grid.length(m) * 0.5;
    }

    std::vector<std::uint8_t> targets;
    if (!path_only && options.use_ends && ends.size() > 8) {
        targets.resize(grid_size);
        for (const auto end : ends) targets[end] = 1;
    }

    const bool start_cost = cost_mode == Cost::destination || include_start_cost;
    for (std::size_t i = 0; i < starts.size(); ++i) {
        const auto node = starts[i];
        pred_buf[node] = -1;
        const auto initial = costs[node];
        if (!(initial == initial)) {
            if (reject_nan) return false;
            continue;
        }
        const auto value = start_cost ? initial : 0.0;
        queue.push_replace(value, node);
        tentative[node] = value;
    }

    const double step_limit = (options.step_cost < max_finite) ? options.step_cost : max_finite;
    const Index single_end = (path_only && end_axis < 0 && !ends.empty()) ? ends.front() : -1;
    const Index end_extent = path_only && end_axis >= 0
        ? grid.shape()[static_cast<std::size_t>(end_axis)] - 1
        : 0;
    std::size_t found = 0;
    last_end = -1;

    Index deltas[8]{};
    unsigned minor_axis = 0;
    unsigned major_axis = 0;
    Index major_stride = 0;
    std::uint32_t major_recip = 0;
    unsigned major_shift = 0;
    const std::uint64_t* moves_0 = nullptr;
    const std::uint64_t* moves_1 = nullptr;
    Index lo_major = 0, hi_major = 0, lo_minor = 0, hi_minor = 0;
    if (use_2d) {
        for (std::size_t m = 0; m < move_count; ++m) deltas[m] = grid.delta(m);
        const auto& ga_axes = detail::GridAccess::storage_axes(grid);
        const auto& ga_recips = detail::GridAccess::reciprocals(grid);
        const auto& ga_shifts = detail::GridAccess::shifts(grid);
        const auto& ga_masks = detail::GridAccess::axis_moves(grid);
        minor_axis = ga_axes[0];
        major_axis = ga_axes[1];
        major_stride = grid.strides()[major_axis];
        major_recip = ga_recips[major_axis];
        major_shift = ga_shifts[major_axis];
        moves_0 = ga_masks[0].data();
        moves_1 = ga_masks[1].data();
        compute_2d_interior_bounds(grid, minor_axis, major_axis, lo_major, hi_major, lo_minor, hi_minor);
    }

    std::array<Index, 9> point{};
    for (std::ptrdiff_t iteration = 0; iteration < options.max_visits && !queue.empty(); ++iteration) {
        const auto [node, cumulative] = queue.pop();
        if (node < 0) continue;
        if (path_only) {
            if (cumulative == infinity) continue;
            set_settled(node);
            if (end_axis < 0 && node == single_end) {
                last_end = node;
                break;
            }
        } else {
            distance[node] = cumulative;
            if (cumulative != infinity) set_settled(node);
            if (options.use_ends) {
                const bool reached = targets.empty()
                    ? std::find(ends.begin(), ends.end(), node) != ends.end()
                    : targets[node] != 0;
                if (reached) {
                    ++found;
                    last_end = node;
                }
                if ((found && !options.all_ends) || found == ends.size()) break;
            }
            if (cumulative == infinity) continue;
        }

        const double current = costs[node];
        const auto relax_move = [&](std::size_t m, Index delta) -> bool {
            const Index next = node + delta;
            if (is_settled(next)) return true;
            const double destination = costs[next];
            if (!(destination >= 0.0 && destination <= step_limit)) {
                if (reject_nan && !(destination == destination)) return false;
                return true;
            }
            double step = destination;
            if constexpr (cost_mode == Cost::geometric) {
                step = half_lengths[m] * (current + destination);
            } else if constexpr (cost_mode == Cost::difference) {
                step = std::abs(current - destination);
            }
            const double candidate = cumulative + step;
            if (candidate < tentative[next]) {
                tentative[next] = candidate;
                pred_buf[next] = static_cast<Offset>(m);
                queue.push_tentative(candidate, next);
            }
            return true;
        };

        if (use_2d) {
            const Index q = static_cast<Index>((static_cast<std::uint64_t>(node) * major_recip) >> major_shift);
            const Index r = node - q * major_stride;
            if (path_only && end_axis >= 0) {
                const Index end_coord = (end_axis == static_cast<int>(major_axis)) ? q : r;
                if (end_coord == end_extent) {
                    last_end = node;
                    break;
                }
            }
            if (q >= lo_major && q < hi_major && r >= lo_minor && r < hi_minor) {
                for (std::size_t m = 0; m < move_count; ++m) {
                    if (!relax_move(m, deltas[m])) return false;
                }
            } else {
                Index pt[2];
                pt[major_axis] = q;
                pt[minor_axis] = r;
                auto rem = moves_0[pt[0]] & moves_1[pt[1]];
                while (rem != 0) {
                    const auto m = first_move(rem);
                    rem &= rem - 1;
                    if (!relax_move(m, deltas[m])) return false;
                }
            }
        } else {
            grid.coordinates(node, point.data());
            if (path_only && end_axis >= 0 && point[end_axis] == end_extent) {
                last_end = node;
                break;
            }
            bool ok = true;
            visit_moves(grid, point.data(), [&](std::size_t m) {
                if (ok && !relax_move(m, grid.delta(m))) ok = false;
            });
            if (!ok) return false;
        }
    }

    if (!path_only) {
        for (const auto node : queue.nodes()) {
            if (node >= 0 && !is_settled(node)) {
                distance[node] = infinity;
            }
        }
        if (pending) *pending = queue.remaining_slots();
        if (stopped_early) *stopped_early = false;
    }
    return true;
}

template<Cost cost_mode>
bool path_search(const Grid& grid, const double* costs, const Shape& starts,
                 const Shape& ends, int end_axis, bool reject_nan,
                 std::pair<Shape, double>& out) {
    if (end_axis < 0 && starts.size() == 1 && ends.size() == 1 && starts[0] == ends[0]) {
        const Index s = starts[0];
        const double c = costs[s];
        if (!(c == c)) {
            if (reject_nan) return false;
        } else if (c >= 0.0 && c < infinity) {
            if constexpr (cost_mode == Cost::geometric) {
                out = {{s}, 0.0};
                return true;
            } else if constexpr (cost_mode == Cost::destination) {
                out = {{s}, c};
                return true;
            }
        }
    }
    const auto size = static_cast<std::size_t>(grid.size());
    const auto run = [&](PathScratch& scratch) -> bool {
        Index end = -1;
        Shape bidir_path;
        double bidir_cost = infinity;
        if (!search_hookless<cost_mode>(grid, costs, starts, ends, Search{},
                                        nullptr, nullptr, nullptr, &scratch,
                                        end_axis, false, reject_nan, true, false, nullptr, end,
                                        &bidir_path, &bidir_cost)) {
            return false;
        }
        if (!bidir_path.empty()) {
            out = {std::move(bidir_path), bidir_cost};
            return true;
        }
        if (end < 0 || scratch.tentative[end] == infinity) {
            throw std::invalid_argument("no minimum-cost path was found to the specified end point");
        }
        out = {trace_path(grid, end, scratch.predecessor.data()), scratch.tentative[end]};
        return true;
    };
    if (path_scratch_bytes(size) <= max_tls_scratch_bytes) {
        thread_local PathScratch tls_scratch;
        return run(tls_scratch);
    }
    PathScratch local_scratch;
    return run(local_scratch);
}

bool find_costs_impl(const Grid& grid, const double* costs, const Shape& starts,
                     const Shape& ends, const Search& options, double* distance,
                     Offset* predecessor, const Hooks& hooks, Shape* pending,
                     bool reject_nan, bool track_pending, bool* stopped_early, Index& last_end) {
    if (stopped_early) *stopped_early = false;
    if (hooks.goal || hooks.travel || hooks.examine || hooks.update || hooks.connect) {
        last_end = search_with_hooks(grid, costs, starts, ends, options, distance, predecessor, hooks, pending);
        return true;
    }
    switch (options.cost) {
    case Cost::geometric:
        return search_hookless<Cost::geometric>(grid, costs, starts, ends, options, distance,
                                                predecessor, pending, nullptr, -1, false,
                                                reject_nan, false, track_pending, stopped_early, last_end);
    case Cost::connect:
        return search_hookless<Cost::geometric>(grid, costs, starts, ends, options, distance,
                                                predecessor, pending, nullptr, -1, true,
                                                reject_nan, false, track_pending, stopped_early, last_end);
    case Cost::difference:
        return search_hookless<Cost::difference>(grid, costs, starts, ends, options, distance,
                                                 predecessor, pending, nullptr, -1, false,
                                                 reject_nan, false, track_pending, stopped_early, last_end);
    default:
        return search_hookless<Cost::destination>(grid, costs, starts, ends, options, distance,
                                                  predecessor, pending, nullptr, -1, true,
                                                  reject_nan, false, track_pending, stopped_early, last_end);
    }
}

Shape build_shortest_starts(const Grid& grid, int axis) {
    const auto rank = grid.shape().size();
    const auto count = grid.size() / grid.shape()[static_cast<std::size_t>(axis)];
    Shape starts;
    starts.reserve(count);
    std::array<Index, 9> point{};
    Index start = 0;
    // Enumerate the start face in Fortran non-axis order regardless of
    // the storage order of the costs.
    for (Index i = 0; i < count; ++i) {
        starts.push_back(start);
        for (std::size_t dim = 0; dim < rank; ++dim) {
            if (dim == static_cast<std::size_t>(axis)) continue;
            const auto stride = grid.strides()[dim];
            if (++point[dim] < grid.shape()[dim]) {
                start += stride;
                break;
            }
            start -= (point[dim] - 1) * stride;
            point[dim] = 0;
        }
    }
    return starts;
}

bool shortest_path_viterbi(const Grid& grid, const double* costs, int axis,
                           bool reject_nan, std::pair<Shape, double>& out) {
    const auto& shape = grid.shape();
    const auto rank = shape.size();
    if (axis < 0 || static_cast<std::size_t>(axis) >= rank) {
        throw std::invalid_argument("graph axis out of bounds");
    }
    const auto axis_u = static_cast<std::size_t>(axis);
    const Index L = shape[axis_u];
    if (L < 2) {
        return path_search<Cost::difference>(grid, costs, build_shortest_starts(grid, axis),
                                             {}, axis, reject_nan, out);
    }
    for (const auto& off : grid.offsets()) {
        if (off[axis_u] != 1) {
            return path_search<Cost::difference>(grid, costs, build_shortest_starts(grid, axis),
                                                 {}, axis, reject_nan, out);
        }
    }

    const Index M = grid.size() / L;
    const Index axis_stride = grid.strides()[axis_u];
    const std::size_t move_count = grid.offsets().size();
    const std::size_t non_rank = rank - 1;

    // Order non-axis dimensions by storage order so contiguous slices map directly.
    std::array<std::size_t, 8> non_axis_dims{};
    std::array<Index, 8> s{};
    std::array<Index, 8> st{};
    std::array<std::int64_t, 8> slice_st{};
    const auto& storage_axes = detail::GridAccess::storage_axes(grid);
    std::size_t nr = 0;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto d = static_cast<std::size_t>(storage_axes[i]);
        if (d != axis_u) {
            non_axis_dims[nr] = d;
            s[nr] = shape[d];
            st[nr] = grid.strides()[d];
            slice_st[nr] = nr == 0 ? std::int64_t{1} : slice_st[nr - 1] * s[nr - 1];
            ++nr;
        }
    }
    const bool contiguous_slice = (axis_stride == M);

    std::vector<std::int64_t> slice_deltas(move_count);
    std::vector<std::uint16_t> valid_moves;
    valid_moves.reserve(move_count);
    std::array<std::int64_t, 8> lower{};
    std::array<std::int64_t, 8> upper{};
    for (std::size_t j = 0; j < non_rank; ++j) upper[j] = s[j];
    for (std::size_t m = 0; m < move_count; ++m) {
        std::int64_t sd = 0;
        bool valid = true;
        for (std::size_t j = 0; j < non_rank; ++j) {
            const auto d = static_cast<std::int64_t>(grid.offsets()[m][non_axis_dims[j]]);
            const auto sj = static_cast<std::int64_t>(s[j]);
            if (d <= -sj || d >= sj) {
                valid = false;
                break;
            }
            sd += d * slice_st[j];
        }
        if (!valid) continue;
        valid_moves.push_back(static_cast<std::uint16_t>(m));
        slice_deltas[m] = sd;
        for (std::size_t j = 0; j < non_rank; ++j) {
            const auto d = static_cast<std::int64_t>(grid.offsets()[m][non_axis_dims[j]]);
            const auto sj = static_cast<std::int64_t>(s[j]);
            // Need 0 <= c[j] - d < s[j]  =>  d <= c[j] < s[j] + d
            lower[j] = std::max<std::int64_t>(lower[j], std::clamp<std::int64_t>(d, 0, sj));
            upper[j] = std::min<std::int64_t>(upper[j], std::clamp<std::int64_t>(sj + d, 0, sj));
        }
    }

    std::vector<double> dp_prev(static_cast<std::size_t>(M));
    std::vector<double> dp_curr(static_cast<std::size_t>(M));
    std::vector<std::uint16_t> pred_tied(
        static_cast<std::size_t>(L - 1) * static_cast<std::size_t>(M));

    const std::size_t work_per_slice = static_cast<std::size_t>(M) * valid_moves.size();
    const int workers = (M >= 4096 && work_per_slice >= 65536)
        ? std::min<int>(get_num_threads(), static_cast<int>(M / 2048))
        : 1;

    bool viterbi_done = false;
#ifdef SLIMCV_AVX2
    if (slimcv::has_avx2()) {
        std::vector<std::int32_t> non_axis_move_offsets(move_count * non_rank);
        for (std::size_t m = 0; m < move_count; ++m) {
            for (std::size_t j = 0; j < non_rank; ++j) {
                non_axis_move_offsets[m * non_rank + j] = grid.offsets()[m][non_axis_dims[j]];
            }
        }
        if (!slimcv::detail::shortest_path_viterbi_avx2(
                costs, L, M, rank, static_cast<std::size_t>(axis_stride),
                s.data(), st.data(), slice_st.data(), lower.data(), upper.data(),
                move_count, valid_moves.data(), valid_moves.size(),
                slice_deltas.data(), non_axis_move_offsets.data(),
                reject_nan, workers,
                dp_prev.data(), dp_curr.data(), pred_tied.data())) {
            return false;
        }
        if (((L - 1) & 1) != 0) dp_prev.swap(dp_curr);
        viterbi_done = true;
    }
#endif

    if (!viterbi_done) {
        std::vector<double> cost_prev;
        std::vector<double> cost_curr;
        if (!contiguous_slice) {
            cost_prev.resize(static_cast<std::size_t>(M));
            cost_curr.resize(static_cast<std::size_t>(M));
        }

        // Slice k = 0 initialization
        if (rank == 2) {
            const Index other_stride = st[0];
            if (contiguous_slice) {
                for (Index idx = 0; idx < M; ++idx) {
                    const double c = costs[idx];
                    if (reject_nan && !(c == c)) return false;
                    dp_prev[idx] = (c > -infinity && c < infinity) ? 0.0 : infinity;
                }
            } else {
                for (Index idx = 0; idx < M; ++idx) {
                    const double c = costs[static_cast<std::size_t>(idx) * static_cast<std::size_t>(other_stride)];
                    if (reject_nan && !(c == c)) return false;
                    cost_prev[idx] = c;
                    dp_prev[idx] = (c > -infinity && c < infinity) ? 0.0 : infinity;
                }
            }
        } else if (contiguous_slice) {
            for (Index idx = 0; idx < M; ++idx) {
                const double c = costs[idx];
                if (reject_nan && !(c == c)) return false;
                dp_prev[idx] = (c > -infinity && c < infinity) ? 0.0 : infinity;
            }
        } else {
            std::array<Index, 8> c{};
            Index node = 0;
            for (Index idx = 0; idx < M; ++idx) {
                const double val = costs[node];
                if (reject_nan && !(val == val)) return false;
                cost_prev[idx] = val;
                dp_prev[idx] = (val > -infinity && val < infinity) ? 0.0 : infinity;
                for (std::size_t j = 0; j < non_rank; ++j) {
                    if (++c[j] < s[j]) {
                        node += st[j];
                        break;
                    }
                    node -= (c[j] - 1) * st[j];
                    c[j] = 0;
                }
            }
        }

        std::atomic<bool> had_nan{false};
        for (Index k = 1; k < L; ++k) {
            const double* prev_costs_ptr = contiguous_slice
                ? (costs + static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(axis_stride))
                : cost_prev.data();
            const double* dp_prev_ptr = dp_prev.data();
            double* dp_curr_ptr = dp_curr.data();
            double* cost_curr_ptr = contiguous_slice ? nullptr : cost_curr.data();
            std::uint16_t* slice_pred = pred_tied.data()
                + static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(M);
            const std::size_t slice_base = static_cast<std::size_t>(k) * static_cast<std::size_t>(axis_stride);

            if (rank == 2) {
                const Index lo = static_cast<Index>(lower[0]);
                const Index hi = std::max(lo, static_cast<Index>(upper[0]));
                const Index other_stride = st[0];
                const std::int64_t* d_other = slice_deltas.data();
                const std::uint16_t* vm_ptr = valid_moves.data();
                const std::size_t vm_count = valid_moves.size();

                slimcv::detail::partition(static_cast<std::size_t>(M), workers,
                    [&](std::size_t begin, std::size_t end, std::size_t) {
                        const double* SLIMCV_RESTRICT costs_r = costs;
                        const double* SLIMCV_RESTRICT prev_c_r = prev_costs_ptr;
                        const double* SLIMCV_RESTRICT dp_p_r = dp_prev_ptr;
                        double* SLIMCV_RESTRICT dp_c_r = dp_curr_ptr;
                        double* SLIMCV_RESTRICT cost_c_r = cost_curr_ptr;
                        std::uint16_t* SLIMCV_RESTRICT slice_pred_r = slice_pred;
                        const std::int64_t* SLIMCV_RESTRICT d_other_r = d_other;
                        const std::uint16_t* SLIMCV_RESTRICT vm_r = vm_ptr;

                        const auto idx_begin = static_cast<Index>(begin);
                        const auto idx_end = static_cast<Index>(end);
                        const auto eval_row = [&](Index idx, bool check_bounds) -> bool {
                            const double cur_cost = contiguous_slice
                                ? costs_r[slice_base + static_cast<std::size_t>(idx)]
                                : costs_r[slice_base + static_cast<std::size_t>(idx) * static_cast<std::size_t>(other_stride)];
                            if (!contiguous_slice) cost_c_r[idx] = cur_cost;
                            if (!(cur_cost >= 0.0 && cur_cost <= max_finite)) {
                                if (reject_nan && !(cur_cost == cur_cost)) {
                                    had_nan.store(true, std::memory_order_relaxed);
                                    return false;
                                }
                                dp_c_r[idx] = infinity;
                                return true;
                            }
                            double best_cost = infinity;
                            double best_prev_dp = infinity;
                            std::uint16_t best_move = 0;
                            bool is_tied = false;
                            for (std::size_t vi = 0; vi < vm_count; ++vi) {
                                const auto m = vm_r[vi];
                                const std::int64_t u64 = static_cast<std::int64_t>(idx) - d_other_r[m];
                                if (check_bounds && (u64 < 0 || u64 >= M)) continue;
                                const auto u = static_cast<std::size_t>(u64);
                                const double prev_dp = dp_p_r[u];
                                if (prev_dp < infinity) {
                                    const double cand = prev_dp + abs_branchless(prev_c_r[u] - cur_cost);
                                    if (cand < best_cost || (cand == best_cost && prev_dp < best_prev_dp)) {
                                        best_cost = cand;
                                        best_prev_dp = prev_dp;
                                        best_move = m;
                                        is_tied = false;
                                    } else if (cand == best_cost && prev_dp == best_prev_dp) {
                                        is_tied = true;
                                    }
                                }
                            }
                            dp_c_r[idx] = best_cost;
                            if (best_cost < infinity) {
                                slice_pred_r[idx] = static_cast<std::uint16_t>(best_move | (is_tied ? 0x8000u : 0u));
                            }
                            return true;
                        };

                        const Index left_end = std::min(idx_end, lo);
                        for (Index idx = idx_begin; idx < left_end; ++idx) {
                            if (!eval_row(idx, true)) return;
                        }
                        const Index mid_begin = std::max(idx_begin, lo);
                        const Index mid_end = std::min(idx_end, hi);
                        for (Index idx = mid_begin; idx < mid_end; ++idx) {
                            if (!eval_row(idx, false)) return;
                        }
                        const Index right_begin = std::max(idx_begin, hi);
                        for (Index idx = right_begin; idx < idx_end; ++idx) {
                            if (!eval_row(idx, true)) return;
                        }
                    });
            } else {
                const Index s0 = s[0];
                const Index st0 = st[0];
                const Index lo0 = static_cast<Index>(lower[0]);
                const Index hi0 = std::max(lo0, static_cast<Index>(upper[0]));
                const std::int64_t* sd = slice_deltas.data();
                const std::uint16_t* vm_ptr = valid_moves.data();
                const std::size_t vm_count = valid_moves.size();

                slimcv::detail::partition(static_cast<std::size_t>(M), workers,
                    [&](std::size_t begin, std::size_t end, std::size_t) {
                        const double* SLIMCV_RESTRICT costs_r = costs;
                        const double* SLIMCV_RESTRICT prev_c_r = prev_costs_ptr;
                        const double* SLIMCV_RESTRICT dp_p_r = dp_prev_ptr;
                        double* SLIMCV_RESTRICT dp_c_r = dp_curr_ptr;
                        double* SLIMCV_RESTRICT cost_c_r = cost_curr_ptr;
                        std::uint16_t* SLIMCV_RESTRICT slice_pred_r = slice_pred;
                        const std::int64_t* SLIMCV_RESTRICT sd_r = sd;
                        const std::uint16_t* SLIMCV_RESTRICT vm_r = vm_ptr;

                        std::array<Index, 8> coords{};
                        Index rem_idx = static_cast<Index>(begin);
                        std::size_t node_off = slice_base;
                        for (std::size_t j = 0; j < non_rank; ++j) {
                            coords[j] = rem_idx % s[j];
                            rem_idx /= s[j];
                            node_off += static_cast<std::size_t>(coords[j]) * static_cast<std::size_t>(st[j]);
                        }
                        std::uint16_t outer_moves_stack[64];
                        std::vector<std::uint16_t> outer_moves_heap;
                        std::uint16_t* outer_buf = outer_moves_stack;
                        if (vm_count > 64) {
                            outer_moves_heap.resize(vm_count);
                            outer_buf = outer_moves_heap.data();
                        }
                        const std::uint16_t* outer_ptr = vm_r;
                        std::size_t outer_count = vm_count;

                        Index idx = static_cast<Index>(begin);
                        const Index idx_end = static_cast<Index>(end);
                        while (idx < idx_end) {
                            const Index c0_start = coords[0];
                            const Index run_len = std::min(s0 - c0_start, idx_end - idx);
                            const Index c0_end = c0_start + run_len;
                            bool outer_interior = true;
                            for (std::size_t j = 1; j < non_rank; ++j) {
                                outer_interior &= (static_cast<std::int64_t>(coords[j]) >= lower[j]
                                                && static_cast<std::int64_t>(coords[j]) < upper[j]);
                            }
                            if (outer_interior && lo0 < hi0) {
                                outer_ptr = vm_r;
                                outer_count = vm_count;
                            } else {
                                outer_count = 0;
                                for (std::size_t vi = 0; vi < vm_count; ++vi) {
                                    const auto m = vm_r[vi];
                                    bool ok = true;
                                    for (std::size_t j = 1; j < non_rank; ++j) {
                                        const std::int64_t u = static_cast<std::int64_t>(coords[j])
                                            - grid.offsets()[m][non_axis_dims[j]];
                                        if (u < 0 || u >= s[j]) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if (ok) outer_buf[outer_count++] = m;
                                }
                                outer_ptr = outer_buf;
                            }

                            const auto eval_nd = [&](Index c0, Index cur_idx, std::size_t cur_node,
                                                     bool check_c0, const std::uint16_t* moves_p,
                                                     std::size_t moves_n) -> bool {
                                const double cur_cost = costs_r[cur_node];
                                if (!contiguous_slice) cost_c_r[cur_idx] = cur_cost;
                                if (!(cur_cost >= 0.0 && cur_cost <= max_finite)) {
                                    if (reject_nan && !(cur_cost == cur_cost)) {
                                        had_nan.store(true, std::memory_order_relaxed);
                                        return false;
                                    }
                                    dp_c_r[cur_idx] = infinity;
                                    return true;
                                }
                                double best_cost = infinity;
                                double best_prev_dp = infinity;
                                std::uint16_t best_move = 0;
                                bool is_tied = false;
                                for (std::size_t om = 0; om < moves_n; ++om) {
                                    const auto m = moves_p[om];
                                    if (check_c0) {
                                        const std::int64_t uc0 = static_cast<std::int64_t>(c0)
                                            - grid.offsets()[m][non_axis_dims[0]];
                                        if (uc0 < 0 || uc0 >= s0) continue;
                                    }
                                    const auto u = static_cast<std::size_t>(static_cast<std::int64_t>(cur_idx) - sd_r[m]);
                                    const double prev_dp = dp_p_r[u];
                                    if (prev_dp < infinity) {
                                        const double cand = prev_dp + abs_branchless(prev_c_r[u] - cur_cost);
                                        if (cand < best_cost || (cand == best_cost && prev_dp < best_prev_dp)) {
                                            best_cost = cand;
                                            best_prev_dp = prev_dp;
                                            best_move = m;
                                            is_tied = false;
                                        } else if (cand == best_cost && prev_dp == best_prev_dp) {
                                            is_tied = true;
                                        }
                                    }
                                }
                                dp_c_r[cur_idx] = best_cost;
                                if (best_cost < infinity) {
                                    slice_pred_r[cur_idx] = static_cast<std::uint16_t>(best_move | (is_tied ? 0x8000u : 0u));
                                }
                                return true;
                            };

                            if (outer_interior && lo0 < hi0) {
                                const Index left_end = std::min(c0_end, lo0);
                                Index c0 = c0_start;
                                for (; c0 < left_end; ++c0, ++idx, node_off += static_cast<std::size_t>(st0)) {
                                    if (!eval_nd(c0, idx, node_off, true, outer_ptr, outer_count)) return;
                                }
                                const Index mid_end = std::min(c0_end, hi0);
                                for (; c0 < mid_end; ++c0, ++idx, node_off += static_cast<std::size_t>(st0)) {
                                    if (!eval_nd(c0, idx, node_off, false, vm_r, vm_count)) return;
                                }
                                for (; c0 < c0_end; ++c0, ++idx, node_off += static_cast<std::size_t>(st0)) {
                                    if (!eval_nd(c0, idx, node_off, true, outer_ptr, outer_count)) return;
                                }
                            } else {
                                for (Index c0 = c0_start; c0 < c0_end; ++c0, ++idx, node_off += static_cast<std::size_t>(st0)) {
                                    if (!eval_nd(c0, idx, node_off, true, outer_ptr, outer_count)) return;
                                }
                            }

                            if (c0_end == s0 && idx < idx_end) {
                                coords[0] = 0;
                                node_off -= static_cast<std::size_t>(s0) * static_cast<std::size_t>(st0);
                                for (std::size_t j = 1; j < non_rank; ++j) {
                                    if (++coords[j] < s[j]) {
                                        node_off += static_cast<std::size_t>(st[j]);
                                        break;
                                    }
                                    node_off -= static_cast<std::size_t>(coords[j] - 1) * static_cast<std::size_t>(st[j]);
                                    coords[j] = 0;
                                }
                            } else {
                                coords[0] = c0_end;
                            }
                        }
                    });
            }
            if (had_nan.load(std::memory_order_relaxed)) return false;
            std::swap(dp_prev, dp_curr);
            if (!contiguous_slice) std::swap(cost_prev, cost_curr);
        }
    }

    double min_cost = infinity;
    Index best_end = -1;
    std::size_t min_count = 0;
    for (Index idx = 0; idx < M; ++idx) {
        const double val = dp_prev[idx];
        if (val < min_cost) {
            min_cost = val;
            best_end = idx;
            min_count = 1;
        } else if (val == min_cost && val < infinity) {
            ++min_count;
        }
    }
    if (min_cost == infinity) {
        throw std::invalid_argument("no minimum-cost path was found to the specified end point");
    }
    if (min_count == 1) {
        Index end_node = static_cast<Index>(static_cast<std::int64_t>(L - 1) * axis_stride);
        if (rank == 2) {
            end_node += best_end * st[0];
        } else {
            Index rem = best_end;
            for (std::size_t j = 0; j < non_rank; ++j) {
                end_node += (rem % s[j]) * st[j];
                rem /= s[j];
            }
        }
        Shape path(static_cast<std::size_t>(L));
        std::int64_t cur_idx = best_end;
        Index cur_node = end_node;
        path[static_cast<std::size_t>(L - 1)] = cur_node;
        bool unique = true;
        for (Index k = L - 1; k >= 1; --k) {
            const auto entry = pred_tied[static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(M)
                                       + static_cast<std::size_t>(cur_idx)];
            if (entry & 0x8000u) {
                unique = false;
                break;
            }
            const auto move = static_cast<std::size_t>(entry & 0x7FFFu);
            cur_node -= grid.delta(move);
            cur_idx -= slice_deltas[move];
            path[static_cast<std::size_t>(k - 1)] = cur_node;
        }
        if (unique) {
            out = {std::move(path), min_cost};
            return true;
        }
    }
    return path_search<Cost::difference>(grid, costs, build_shortest_starts(grid, axis),
                                         {}, axis, reject_nan, out);
}

} // namespace

Grid::Grid(Shape shape, Offsets offsets, std::vector<double> lengths, bool row_major)
    : shape_(std::move(shape)), strides_(shape_.size()), offsets_(std::move(offsets)),
      lengths_(std::move(lengths)) {
    if (shape_.empty() || shape_.size() > 9 || offsets_.empty() || offsets_.size() != lengths_.size()
        || offsets_.size() > static_cast<std::size_t>((std::numeric_limits<Offset>::max)())) {
        throw std::invalid_argument("invalid grid dimensionality or offsets");
    }
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        const auto axis = row_major ? shape_.size() - 1 - i : i;
        const auto extent = shape_[axis];
        if (extent <= 0 || size_ > max_size / extent) throw std::invalid_argument("invalid grid extent");
        strides_[axis] = size_;
        storage_axes_[i] = static_cast<unsigned>(axis);
        unsigned exponent = 0;
        for (auto bits = static_cast<std::uint32_t>(size_ - 1); bits != 0; bits >>= 1) ++exponent;
        if ((size_ & (size_ - 1)) == 0) {
            reciprocals_[axis] = 1;
            shifts_[axis] = exponent;
        } else {
            // With index < 2^30, rounding the reciprocal up at this scale
            // changes the quotient by less than 1 / stride.
            const auto shift = 30 + exponent;
            const auto scale = std::uint64_t{1} << shift;
            reciprocals_[axis] = static_cast<std::uint32_t>((scale + size_ - 1) / size_);
            shifts_[axis] = shift;
        }
        size_ *= extent;
    }
    for (const auto& offset : offsets_) {
        if (offset.size() != shape_.size()) throw std::invalid_argument("invalid offset dimensionality");
        std::int64_t delta = 0;
        bool usable = true;
        for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
            const auto component = offset[axis];
            if (component <= -shape_[axis] || component >= shape_[axis]) {
                usable = false;
                break;
            }
            delta += static_cast<std::int64_t>(component) * strides_[axis];
        }
        deltas_.push_back(usable ? static_cast<Index>(delta) : 0);
    }
    if ((shape_.size() == 2 || shape_.size() == 3) && offsets_.size() <= 64
        && std::all_of(shape_.begin(), shape_.end(), [](Index extent) { return extent <= 32768; })) {
        for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
            auto& masks = axis_moves_[axis];
            masks.resize(shape_[axis]);
            for (std::size_t move = 0; move < offsets_.size(); ++move) {
                const auto component = offsets_[move][axis];
                if (component >= shape_[axis] || component <= -shape_[axis]) continue;
                const auto begin = std::max(Index{0}, -component);
                const auto end = shape_[axis] - std::max(Index{0}, component);
                const auto bit = std::uint64_t{1} << move;
                for (auto i = begin; i < end; ++i) masks[i] |= bit;
            }
        }
    }
}

Shape Grid::coordinates(Index index) const {
    Shape point(shape_.size());
    coordinates(index, point.data());
    return point;
}

void Grid::coordinates(Index index, Index* point) const {
    auto rank = shape_.size();
    const auto decode = [&](std::size_t position) {
        const auto axis = storage_axes_[position];
        const auto quotient = divide(index, axis);
        point[axis] = quotient;
        index -= quotient * strides_[axis];
    };
    while (rank > 3) decode(--rank);
    if (rank == 3) decode(2);
    if (rank >= 2) decode(1);
    point[storage_axes_[0]] = index;
}

Index Grid::divide(Index index, std::size_t axis) const {
    return static_cast<Index>((static_cast<std::uint64_t>(index) * reciprocals_[axis]) >> shifts_[axis]);
}

std::uint64_t Grid::move_mask(const Index* point) const {
    auto mask = axis_moves_[0][point[0]] & axis_moves_[1][point[1]];
    if (shape_.size() == 3) mask &= axis_moves_[2][point[2]];
    return mask;
}

bool Grid::contains_move(const Index* point, std::size_t move) const {
    for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
        const auto coordinate = static_cast<std::int64_t>(point[axis]) + offsets_[move][axis];
        if (coordinate < 0 || coordinate >= shape_[axis]) return false;
    }
    return true;
}

Offsets lattice_offsets(std::size_t dimensions, int connectivity) {
    if (dimensions == 0 || dimensions > 9) throw std::invalid_argument("unsupported lattice dimensionality");
    Offsets offsets;
    Shape component(dimensions, -1);
    for (;;) {
        const auto steps = std::count_if(component.begin(), component.end(), [](Index i) { return i != 0; });
        if (steps > 0 && steps <= connectivity) offsets.push_back(component);
        auto axis = dimensions;
        while (axis != 0 && component[axis - 1] == 1) component[--axis] = -1;
        if (axis == 0) break;
        ++component[axis - 1];
    }
    return offsets;
}

Index find_costs(const Grid& grid, const double* costs, const Shape& starts,
                 const Shape& ends, const Search& options, double* distance,
                 Offset* predecessor, const Hooks& hooks, Shape* pending) {
    Index last_end = -1;
    find_costs_impl(grid, costs, starts, ends, options, distance, predecessor, hooks, pending,
                    false, pending != nullptr, nullptr, last_end);
    return last_end;
}

Shape traceback(const Grid& grid, const double* distance, const Offset* predecessor, Index end) {
    if (end < 0 || end >= grid.size()) throw std::invalid_argument("graph index out of bounds");
    if (distance[end] == infinity) {
        throw std::invalid_argument("no minimum-cost path was found to the specified end point");
    }
    return trace_path(grid, end, predecessor);
}

std::pair<Shape, double> route_path(const Grid& grid, const double* costs, Index start, Index end,
                                    bool geometric) {
    std::pair<Shape, double> out;
    if (geometric) path_search<Cost::geometric>(grid, costs, {start}, {end}, -1, false, out);
    else path_search<Cost::destination>(grid, costs, {start}, {end}, -1, false, out);
    return out;
}

std::pair<Shape, double> shortest_path(const Grid& grid, const double* costs, int axis) {
    std::pair<Shape, double> out;
    shortest_path_viterbi(grid, costs, axis, false, out);
    return out;
}

namespace detail {

bool find_costs_checked(const Grid& grid, const double* costs, const Shape& starts,
                        const Shape& ends, const Search& options, double* distance,
                        Offset* predecessor, Shape* pending, bool reject_nan,
                        bool track_pending, bool* stopped_early) {
    Index last_end = -1;
    return find_costs_impl(grid, costs, starts, ends, options, distance, predecessor,
                           {}, pending, reject_nan, track_pending, stopped_early, last_end);
}

bool route_path_checked(const Grid& grid, const double* costs, Index start, Index end,
                        bool geometric, bool reject_nan, std::pair<Shape, double>& out) {
    return geometric ? path_search<Cost::geometric>(grid, costs, {start}, {end}, -1, reject_nan, out)
                     : path_search<Cost::destination>(grid, costs, {start}, {end}, -1, reject_nan, out);
}

bool shortest_path_checked(const Grid& grid, const double* costs, int axis,
                           bool reject_nan, std::pair<Shape, double>& out) {
    return shortest_path_viterbi(grid, costs, axis, reject_nan, out);
}

} // namespace detail

namespace {

std::size_t pixel_rows(const Grid& grid) {
    const auto rank = grid.shape().size();
    return rank == 2 || rank == 3 ? grid.size() / grid.shape().back() : grid.size();
}

struct PixelRowSpan {
    Index node;
    Index x_begin;
    Index x_end;
    bool interior;
};

void visit_pixel_rows_raw(const Grid& grid, const Index* ids, std::size_t begin, std::size_t end,
                          void (*visit)(void*, const PixelRowSpan&, Index*), void* ctx) {
    const auto& shape = grid.shape();
    const auto rank = shape.size();
    std::array<Index, 9> point{};
    if (rank != 2 && rank != 3) {
        const auto x_axis = rank - 1;
        for (auto node = static_cast<Index>(begin); node < static_cast<Index>(end); ++node) {
            if (ids && ids[node] < 0) continue;
            grid.coordinates(node, point.data());
            const auto x = point[x_axis];
            const PixelRowSpan span{node, x, x + 1, false};
            visit(ctx, span, point.data());
        }
        return;
    }
    std::array<Index, 3> lower{};
    std::array<Index, 3> upper{};
    for (std::size_t axis = 0; axis < rank; ++axis) {
        upper[axis] = shape[axis];
        for (const auto& offset : grid.offsets()) {
            const auto component = static_cast<std::int64_t>(offset[axis]);
            lower[axis] = std::max(lower[axis], static_cast<Index>(
                std::clamp(-component, std::int64_t{0}, static_cast<std::int64_t>(shape[axis]))));
            upper[axis] = std::min(upper[axis], static_cast<Index>(
                std::clamp(shape[axis] - component, std::int64_t{0}, static_cast<std::int64_t>(shape[axis]))));
        }
    }
    const auto x_axis = rank - 1;
    const auto width = shape[x_axis];
    const auto height = shape[rank - 2];
    auto y = static_cast<Index>(rank == 3 ? begin % static_cast<std::size_t>(height) : begin);
    auto z = static_cast<Index>(rank == 3 ? begin / static_cast<std::size_t>(height) : 0);
    auto node = static_cast<Index>(begin * static_cast<std::size_t>(width));
    for (auto row = begin; row < end; ++row) {
        point[rank - 2] = y;
        if (rank == 3) point[0] = z;
        const bool middle = y >= lower[rank - 2] && y < upper[rank - 2]
                         && (rank == 2 || (z >= lower[0] && z < upper[0]));
        if (middle && lower[x_axis] < upper[x_axis]) {
            if (lower[x_axis] > 0) {
                const PixelRowSpan s0{node, 0, lower[x_axis], false};
                visit(ctx, s0, point.data());
            }
            const PixelRowSpan s1{node + lower[x_axis], lower[x_axis], upper[x_axis], true};
            visit(ctx, s1, point.data());
            if (upper[x_axis] < width) {
                const PixelRowSpan s2{node + upper[x_axis], upper[x_axis], width, false};
                visit(ctx, s2, point.data());
            }
        } else {
            const PixelRowSpan s0{node, 0, width, false};
            visit(ctx, s0, point.data());
        }
        node += width;
        if (++y == height) {
            y = 0;
            ++z;
        }
    }
}

template<class Fn>
inline void visit_pixel_rows(const Grid& grid, const Index* ids, std::size_t begin, std::size_t end,
                             Fn&& visit) {
    visit_pixel_rows_raw(
        grid, ids, begin, end,
        [](void* ctx, const PixelRowSpan& span, Index* point) {
            (*static_cast<std::remove_reference_t<Fn>*>(ctx))(span, point);
        },
        std::addressof(visit));
}

#ifdef SLIMCV_AVX2
inline bool check_3x3_2d_deltas(const Index* deltas, Index row_stride, bool& canonical) {
    canonical = false;
    if (row_stride < 3) return false;
    const Index expected[8]{
        -row_stride - 1, -row_stride, -row_stride + 1,
        -1, +1,
        row_stride - 1, row_stride, row_stride + 1
    };
    unsigned seen = 0;
    bool exact = true;
    for (int i = 0; i < 8; ++i) {
        const Index d = deltas[i];
        if (d != expected[i]) exact = false;
        bool matched = false;
        for (int j = 0; j < 8; ++j) {
            if (d == expected[j] && ((seen >> j) & 1u) == 0) {
                seen |= (1u << j);
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    canonical = exact;
    return seen == 0xFFu;
}
#endif

template<class CsIdx>
CsIdx count_pixel_edges(const Grid& grid, const Shape& ids, Index count, CsIdx* indptr) {
    if (count == 0) {
        indptr[0] = 0;
        return 0;
    }
    const Index* ids_ptr = ids.empty() ? nullptr : ids.data();
    const auto rows = pixel_rows(grid);
    const auto est_edges = static_cast<std::size_t>(grid.size()) * grid.offsets().size();
    const auto workers = std::min<std::size_t>(rows, slimcv::detail::active_workers(est_edges));
    const auto x_axis = grid.shape().size() - 1;
    const auto move_count = grid.offsets().size();

    std::array<Index, 64> small_deltas{};
    std::vector<Index> large_deltas;
    Index* deltas_ptr = small_deltas.data();
    if (move_count > 64) {
        large_deltas.resize(move_count);
        deltas_ptr = large_deltas.data();
    }
    for (std::size_t m = 0; m < move_count; ++m) deltas_ptr[m] = grid.delta(m);

#ifdef SLIMCV_AVX2
    const auto rank = grid.shape().size();
    const Index row_stride = (rank == 2 || rank == 3) ? grid.shape().back() : 1;
    const bool has_avx2_isa = slimcv::has_avx2();
    bool dummy_canonical = false;
    const bool use_masked_2d_avx2 =
        ids_ptr && move_count == 8 && (rank == 2 || rank == 3)
        && has_avx2_isa && check_3x3_2d_deltas(deltas_ptr, row_stride, dummy_canonical);
#endif

    const auto count_span = [&](const PixelRowSpan& span, Index* point,
                                bool store_prefix, CsIdx& edges,
                                Index& first_id, Index& last_id) {
        const Index* SLIMCV_RESTRICT ids_r = ids_ptr;
        CsIdx* SLIMCV_RESTRICT indptr_r = indptr;
        const Index* SLIMCV_RESTRICT deltas_r = deltas_ptr;
        Index node = span.node;
        const Index x_begin = span.x_begin;
        const Index x_end = span.x_end;
        if (span.interior && !ids_r) {
            const Index width = x_end - x_begin;
#ifdef SLIMCV_AVX2
            if (has_avx2_isa) {
                slimcv::detail::count_pixel_edges_unmasked_interior_avx2(
                    node, width, move_count, store_prefix,
                    indptr_r, edges, first_id, last_id);
                return;
            }
#endif
            if (store_prefix) {
                for (Index x = x_begin; x < x_end; ++x, ++node) {
                    indptr_r[node] = edges;
                    edges += static_cast<CsIdx>(move_count);
                }
            } else {
                first_id = std::min(first_id, node);
                last_id = std::max(last_id, node + width);
                const auto deg = static_cast<CsIdx>(move_count);
                for (Index x = x_begin; x < x_end; ++x, ++node) {
                    indptr_r[node] = deg;
                }
                edges += static_cast<CsIdx>(width) * static_cast<CsIdx>(move_count);
            }
            return;
        }
#ifdef SLIMCV_AVX2
        if (span.interior && use_masked_2d_avx2) {
            slimcv::detail::count_pixel_edges_masked_2d_avx2(
                node, x_end - x_begin, row_stride, ids_r, store_prefix,
                indptr_r, edges, first_id, last_id);
            return;
        }
#endif
        if (span.interior && ids_r && move_count == 8) {
            const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
            const Index d4 = deltas_r[4], d5 = deltas_r[5], d6 = deltas_r[6], d7 = deltas_r[7];
            for (Index x = x_begin; x < x_end; ++x, ++node) {
                const Index id = ids_r[node];
                if (id < 0) continue;
                const CsIdx deg = static_cast<CsIdx>(
                    (ids_r[node + d0] >= 0) + (ids_r[node + d1] >= 0)
                    + (ids_r[node + d2] >= 0) + (ids_r[node + d3] >= 0)
                    + (ids_r[node + d4] >= 0) + (ids_r[node + d5] >= 0)
                    + (ids_r[node + d6] >= 0) + (ids_r[node + d7] >= 0));
                if (store_prefix) {
                    indptr_r[id] = edges;
                } else {
                    first_id = std::min(first_id, id);
                    last_id = std::max(last_id, id + 1);
                    indptr_r[id] = deg;
                }
                edges += deg;
            }
            return;
        }
        if (span.interior && ids_r && move_count == 4) {
            const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
            for (Index x = x_begin; x < x_end; ++x, ++node) {
                const Index id = ids_r[node];
                if (id < 0) continue;
                const CsIdx deg = static_cast<CsIdx>(
                    (ids_r[node + d0] >= 0) + (ids_r[node + d1] >= 0)
                    + (ids_r[node + d2] >= 0) + (ids_r[node + d3] >= 0));
                if (store_prefix) {
                    indptr_r[id] = edges;
                } else {
                    first_id = std::min(first_id, id);
                    last_id = std::max(last_id, id + 1);
                    indptr_r[id] = deg;
                }
                edges += deg;
            }
            return;
        }
        for (Index x = x_begin; x < x_end; ++x, ++node) {
            const Index id = ids_r ? ids_r[node] : node;
            if (id < 0) continue;
            CsIdx deg = 0;
            if (span.interior) {
                for (std::size_t m = 0; m < move_count; ++m) {
                    deg += (ids_r[node + deltas_r[m]] >= 0);
                }
            } else {
                point[x_axis] = x;
                visit_moves(grid, point, [&](std::size_t m) {
                    const Index next = node + deltas_r[m];
                    if (!ids_r || ids_r[next] >= 0) ++deg;
                });
            }
            if (store_prefix) {
                indptr_r[id] = edges;
            } else {
                first_id = std::min(first_id, id);
                last_id = std::max(last_id, id + 1);
                indptr_r[id] = deg;
            }
            edges += deg;
        }
    };

    if (workers <= 1) {
        CsIdx edges = 0;
        Index dummy_first = count;
        Index dummy_last = 0;
        visit_pixel_rows(grid, ids_ptr, 0, rows,
            [&](const PixelRowSpan& span, Index* point) {
                count_span(span, point, true, edges, dummy_first, dummy_last);
            });
        indptr[count] = edges;
        return edges;
    }

    std::vector<Index> first_ids(workers, count);
    std::vector<Index> last_ids(workers, 0);
    std::vector<CsIdx> chunk_edges(workers, 0);
    slimcv::detail::partition(rows, static_cast<int>(workers),
        [&](std::size_t begin, std::size_t end, std::size_t tid) {
            Index first_id = count;
            Index last_id = 0;
            CsIdx edges = 0;
            visit_pixel_rows(grid, ids_ptr, begin, end,
                [&](const PixelRowSpan& span, Index* point) {
                    count_span(span, point, false, edges, first_id, last_id);
                });
            first_ids[tid] = first_id;
            last_ids[tid] = last_id;
            chunk_edges[tid] = edges;
        });

    std::vector<CsIdx> chunk_bases(workers, 0);
    CsIdx total = 0;
    for (std::size_t w = 0; w < workers; ++w) {
        chunk_bases[w] = total;
        total += chunk_edges[w];
    }
    slimcv::detail::partition(workers, static_cast<int>(workers),
        [&](std::size_t w_begin, std::size_t w_end, std::size_t) {
            CsIdx* SLIMCV_RESTRICT indptr_r = indptr;
            for (auto w = w_begin; w < w_end; ++w) {
                if (first_ids[w] >= last_ids[w]) continue;
                CsIdx acc = chunk_bases[w];
                for (Index id = first_ids[w]; id < last_ids[w]; ++id) {
                    const CsIdx deg = indptr_r[id];
                    indptr_r[id] = acc;
                    acc += deg;
                }
            }
        });
    indptr[count] = total;
    return total;
}

template<class T>
T pixel_difference(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        // NumPy subtracts and takes the absolute value *in the image dtype*.
        // In particular unsigned differences wrap, and abs(INT_MIN) is INT_MIN.
        using U = std::make_unsigned_t<T>;
        U delta = static_cast<U>(static_cast<U>(a) - static_cast<U>(b));
        if constexpr (std::is_signed_v<T>) {
            if (std::bit_cast<T>(delta) < 0) delta = static_cast<U>(U{0} - delta);
            return std::bit_cast<T>(delta);
        }
        return static_cast<T>(delta);
    } else {
        return std::abs(T(a - b));
    }
}

// NumPy can produce long-double or complex lengths from spacing. Do not
// narrow them or a 64-bit difference through the Grid's double length field.
// Exceptional products take the ordinary fenv replay path.
struct TypedLengths {
    const void* lengths;
    void* output;
    void (*store)(const TypedLengths&, std::size_t, std::size_t, std::uint64_t);
};

template<class Real, bool Complex, bool Signed>
void store_typed_length(const TypedLengths& buffer, std::size_t edge, std::size_t move,
                        std::uint64_t difference) {
    const Real value = Signed ? static_cast<Real>(std::bit_cast<std::int64_t>(difference))
                              : static_cast<Real>(difference);
    const auto* lengths = static_cast<const Real*>(buffer.lengths);
    auto* output = static_cast<Real*>(buffer.output);
    if constexpr (Complex) {
        const Real re = lengths[2 * move], im = lengths[2 * move + 1];
        output[2 * edge] = value * re - Real{0} * im;
        output[2 * edge + 1] = value * im + Real{0} * re;
    } else {
        output[edge] = value * lengths[move];
    }
}

template<class T, class CsIdx>
SLIMCV_FORCEINLINE void write_masked_step_weighted(
    CsIdx& output, CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data,
    Index nb, T center, T neighbor_val, double len) {
    indices[output] = static_cast<CsIdx>(nb);
    const bool active = nb >= 0;
    const T a = active ? center : T(0);
    const T b = active ? neighbor_val : T(0);
    const double w = active ? len : 0.0;
    data[output] = static_cast<double>(std::abs(T(a - b))) * w;
    output += static_cast<CsIdx>(active);
}

template<class CsIdx>
SLIMCV_FORCEINLINE void write_masked_step_unweighted(
    CsIdx& output, CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data,
    Index nb, double len) {
    indices[output] = static_cast<CsIdx>(nb);
    data[output] = len;
    output += static_cast<CsIdx>(nb >= 0);
}

template<class T, class CsIdx>
bool fill_pixel_edges(const Grid& grid, const Shape& ids, const CsIdx* indptr,
                      void* nodes, bool ptrdiff_nodes, CsIdx* indices, double* data,
                      const T* image, const TypedLengths* typed = nullptr) {
    std::atomic<bool> supported{true};
    const auto rows = pixel_rows(grid);
    const auto est_edges = static_cast<std::size_t>(grid.size()) * grid.offsets().size();
    const auto workers = std::min<std::size_t>(rows, slimcv::detail::active_workers(est_edges));
    const auto rounding = !std::is_void_v<T> && workers > 1 ? std::fegetround() : FE_TONEAREST;
    const Index* ids_ptr = ids.empty() ? nullptr : ids.data();
    const auto x_axis = grid.shape().size() - 1;
    const auto move_count = grid.offsets().size();
    const auto rank = grid.shape().size();
    const std::size_t row_stride = (rank == 2 || rank == 3)
        ? static_cast<std::size_t>(grid.shape().back())
        : 1;

    std::array<Index, 64> small_deltas{};
    std::array<double, 64> small_lengths{};
    std::vector<Index> large_deltas;
    std::vector<double> large_lengths;
    Index* deltas_ptr = small_deltas.data();
    double* lengths_ptr = small_lengths.data();
    if (move_count > 64) {
        large_deltas.resize(move_count);
        large_lengths.resize(move_count);
        deltas_ptr = large_deltas.data();
        lengths_ptr = large_lengths.data();
    }
    for (std::size_t m = 0; m < move_count; ++m) {
        deltas_ptr[m] = grid.delta(m);
        lengths_ptr[m] = grid.length(m);
    }

#ifdef SLIMCV_AVX2
    const bool has_avx2_isa = !std::is_integral_v<T> && slimcv::has_avx2();
    const bool use_avx2 = !std::is_void_v<T> && has_avx2_isa;
    const bool use_masked_8_avx2 = ids_ptr && move_count == 8 && has_avx2_isa;
    bool canonical_3x3 = false;
    alignas(32) double masked_len_lut[256][8];
    if (use_masked_8_avx2) {
        check_3x3_2d_deltas(deltas_ptr, static_cast<Index>(row_stride), canonical_3x3);
        slimcv::detail::build_masked_len_lut_8_avx2(lengths_ptr, masked_len_lut);
    }
#endif

    const auto write_node = [nodes, ptrdiff_nodes](Index id, Index node) {
        if (ptrdiff_nodes) static_cast<std::ptrdiff_t*>(nodes)[id] = node;
        else static_cast<Index*>(nodes)[id] = node;
    };

    slimcv::detail::partition(rows, static_cast<int>(workers),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            std::fenv_t previous;
            if constexpr (!std::is_void_v<T>) {
                if (std::feholdexcept(&previous) != 0) {
                    supported.store(false, std::memory_order_relaxed);
                    return;
                }
                if (workers > 1 && std::fesetround(rounding) != 0) {
                    std::fesetenv(&previous);
                    supported.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            const Index* SLIMCV_RESTRICT ids_r = ids_ptr;
            const CsIdx* SLIMCV_RESTRICT indptr_r = indptr;
            CsIdx* SLIMCV_RESTRICT indices_r = indices;
            double* SLIMCV_RESTRICT data_r = data;
            const Index* SLIMCV_RESTRICT deltas_r = deltas_ptr;
            const double* SLIMCV_RESTRICT lengths_r = lengths_ptr;
            const T* SLIMCV_RESTRICT image_r = image;

            CsIdx chunk_end = 0;
            if (ids_r && !std::is_integral_v<T>) {
                const std::size_t first_node = begin * row_stride;
                const std::size_t last_node = end * row_stride;
                for (std::size_t k = last_node; k > first_node;) {
                    --k;
                    const Index last_id = ids_r[k];
                    if (last_id >= 0) {
                        chunk_end = indptr_r[last_id + 1];
                        break;
                    }
                }
            }
            auto scalar_span = [&](const PixelRowSpan& span, Index* point) {
                auto node = span.node;
                for (auto x = span.x_begin; x < span.x_end; ++x, ++node) {
                    const Index id = ids_r ? ids_r[node] : node;
                    if (id < 0) continue;
                    write_node(id, node);
                    auto output = indptr_r[id];
                    const auto emit = [&](std::size_t m) {
                        const auto next = node + deltas_r[m];
                        const auto neighbor = ids_r ? ids_r[next] : next;
                        if (neighbor < 0) return;
                        indices_r[output] = static_cast<CsIdx>(neighbor);
                        if constexpr (std::is_void_v<T>) data_r[output] = lengths_r[m];
                        else if constexpr (std::is_integral_v<T>) {
                            const T difference = pixel_difference(image_r[node], image_r[next]);
                            if (typed) typed->store(*typed, static_cast<std::size_t>(output), m,
                                                   static_cast<std::uint64_t>(difference));
                            else data_r[output] = static_cast<double>(difference) * lengths_r[m];
                        } else data_r[output] = static_cast<double>(pixel_difference(image_r[node], image_r[next])) * lengths_r[m];
                        ++output;
                    };
                    if (span.interior) {
                        for (std::size_t m = 0; m < move_count; ++m) emit(m);
                    } else {
                        point[x_axis] = x;
                        visit_moves(grid, point, emit);
                    }
                }
            };
            if constexpr (std::is_integral_v<T>) {
                visit_pixel_rows(grid, ids_r, begin, end, scalar_span);
            } else visit_pixel_rows(grid, ids_r, begin, end,
                [&](const PixelRowSpan& span, Index* point) {
                    Index node = span.node;
                    const Index x_begin = span.x_begin;
                    const Index x_end = span.x_end;
                    if (span.interior && !ids_r) {
                        auto output = indptr_r[node];
                        const Index width = x_end - x_begin;
                        if (move_count == 8) {
#ifdef SLIMCV_AVX2
                            if constexpr (!std::is_void_v<T>) {
                                if (use_avx2 && ptrdiff_nodes) {
                                    auto* ptrdiff_nodes_ptr = static_cast<std::ptrdiff_t*>(nodes);
                                    if constexpr (std::is_same_v<T, float>) {
                                        slimcv::detail::pixel_fill_interior_8_f32_avx2(
                                            node, width, deltas_r, lengths_r, image_r,
                                            static_cast<std::int64_t>(output), ptrdiff_nodes_ptr,
                                            indices_r, sizeof(CsIdx) == 8, data_r);
                                    } else {
                                        slimcv::detail::pixel_fill_interior_8_f64_avx2(
                                            node, width, deltas_r, lengths_r, image_r,
                                            static_cast<std::int64_t>(output), ptrdiff_nodes_ptr,
                                            indices_r, sizeof(CsIdx) == 8, data_r);
                                    }
                                    return;
                                }
                            }
#endif
                            const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
                            const Index d4 = deltas_r[4], d5 = deltas_r[5], d6 = deltas_r[6], d7 = deltas_r[7];
                            const double l0 = lengths_r[0], l1 = lengths_r[1], l2 = lengths_r[2], l3 = lengths_r[3];
                            const double l4 = lengths_r[4], l5 = lengths_r[5], l6 = lengths_r[6], l7 = lengths_r[7];
                            for (Index k = 0; k < width; ++k, ++node, output += 8) {
                                write_node(node, node);
                                const Index n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
                                const Index n4 = node + d4, n5 = node + d5, n6 = node + d6, n7 = node + d7;
                                indices_r[output + 0] = static_cast<CsIdx>(n0);
                                indices_r[output + 1] = static_cast<CsIdx>(n1);
                                indices_r[output + 2] = static_cast<CsIdx>(n2);
                                indices_r[output + 3] = static_cast<CsIdx>(n3);
                                indices_r[output + 4] = static_cast<CsIdx>(n4);
                                indices_r[output + 5] = static_cast<CsIdx>(n5);
                                indices_r[output + 6] = static_cast<CsIdx>(n6);
                                indices_r[output + 7] = static_cast<CsIdx>(n7);
                                if constexpr (!std::is_void_v<T>) {
                                    // Preserve float32 subtraction/abs before promotion for multiplication.
                                    const T center = image_r[node];
                                    data_r[output + 0] = static_cast<double>(std::abs(T(center - image_r[n0]))) * l0;
                                    data_r[output + 1] = static_cast<double>(std::abs(T(center - image_r[n1]))) * l1;
                                    data_r[output + 2] = static_cast<double>(std::abs(T(center - image_r[n2]))) * l2;
                                    data_r[output + 3] = static_cast<double>(std::abs(T(center - image_r[n3]))) * l3;
                                    data_r[output + 4] = static_cast<double>(std::abs(T(center - image_r[n4]))) * l4;
                                    data_r[output + 5] = static_cast<double>(std::abs(T(center - image_r[n5]))) * l5;
                                    data_r[output + 6] = static_cast<double>(std::abs(T(center - image_r[n6]))) * l6;
                                    data_r[output + 7] = static_cast<double>(std::abs(T(center - image_r[n7]))) * l7;
                                } else {
                                    data_r[output + 0] = l0;
                                    data_r[output + 1] = l1;
                                    data_r[output + 2] = l2;
                                    data_r[output + 3] = l3;
                                    data_r[output + 4] = l4;
                                    data_r[output + 5] = l5;
                                    data_r[output + 6] = l6;
                                    data_r[output + 7] = l7;
                                }
                            }
                            return;
                        }
                        if (move_count == 4) {
#ifdef SLIMCV_AVX2
                            if constexpr (!std::is_void_v<T>) {
                                if (use_avx2 && ptrdiff_nodes) {
                                    auto* ptrdiff_nodes_ptr = static_cast<std::ptrdiff_t*>(nodes);
                                    if constexpr (std::is_same_v<T, float>) {
                                        slimcv::detail::pixel_fill_interior_4_f32_avx2(
                                            node, width, deltas_r, lengths_r, image_r,
                                            static_cast<std::int64_t>(output), ptrdiff_nodes_ptr,
                                            indices_r, sizeof(CsIdx) == 8, data_r);
                                    } else {
                                        slimcv::detail::pixel_fill_interior_4_f64_avx2(
                                            node, width, deltas_r, lengths_r, image_r,
                                            static_cast<std::int64_t>(output), ptrdiff_nodes_ptr,
                                            indices_r, sizeof(CsIdx) == 8, data_r);
                                    }
                                    return;
                                }
                            }
#endif
                            const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
                            const double l0 = lengths_r[0], l1 = lengths_r[1], l2 = lengths_r[2], l3 = lengths_r[3];
                            for (Index k = 0; k < width; ++k, ++node, output += 4) {
                                write_node(node, node);
                                const Index n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
                                indices_r[output + 0] = static_cast<CsIdx>(n0);
                                indices_r[output + 1] = static_cast<CsIdx>(n1);
                                indices_r[output + 2] = static_cast<CsIdx>(n2);
                                indices_r[output + 3] = static_cast<CsIdx>(n3);
                                if constexpr (!std::is_void_v<T>) {
                                    const T center = image_r[node];
                                    data_r[output + 0] = static_cast<double>(std::abs(T(center - image_r[n0]))) * l0;
                                    data_r[output + 1] = static_cast<double>(std::abs(T(center - image_r[n1]))) * l1;
                                    data_r[output + 2] = static_cast<double>(std::abs(T(center - image_r[n2]))) * l2;
                                    data_r[output + 3] = static_cast<double>(std::abs(T(center - image_r[n3]))) * l3;
                                } else {
                                    data_r[output + 0] = l0;
                                    data_r[output + 1] = l1;
                                    data_r[output + 2] = l2;
                                    data_r[output + 3] = l3;
                                }
                            }
                            return;
                        }
                        for (Index k = 0; k < width; ++k, ++node, output += static_cast<CsIdx>(move_count)) {
                            write_node(node, node);
                            if constexpr (!std::is_void_v<T>) {
                                const T center = image_r[node];
                                for (std::size_t m = 0; m < move_count; ++m) {
                                    const Index next = node + deltas_r[m];
                                    indices_r[output + m] = static_cast<CsIdx>(next);
                                    data_r[output + m] = static_cast<double>(std::abs(T(center - image_r[next]))) * lengths_r[m];
                                }
                            } else {
                                for (std::size_t m = 0; m < move_count; ++m) {
                                    indices_r[output + m] = static_cast<CsIdx>(node + deltas_r[m]);
                                    data_r[output + m] = lengths_r[m];
                                }
                            }
                        }
                        return;
                    }

#ifdef SLIMCV_AVX2
                    if (span.interior && use_masked_8_avx2) {
                        if constexpr (std::is_void_v<T>) {
                            slimcv::detail::fill_pixel_edges_masked_8_avx2(
                                node, x_end - x_begin, static_cast<Index>(row_stride),
                                canonical_3x3, deltas_r, lengths_r, masked_len_lut,
                                ids_r, indptr_r, sizeof(CsIdx) == 8,
                                static_cast<std::int64_t>(chunk_end), nodes, ptrdiff_nodes,
                                indices_r, data_r);
                        } else if constexpr (std::is_same_v<T, float>) {
                            slimcv::detail::fill_pixel_edges_masked_8_f32_avx2(
                                node, x_end - x_begin, static_cast<Index>(row_stride),
                                canonical_3x3, deltas_r, lengths_r, masked_len_lut,
                                ids_r, indptr_r, sizeof(CsIdx) == 8,
                                static_cast<std::int64_t>(chunk_end), nodes, ptrdiff_nodes,
                                indices_r, data_r, image_r);
                        } else {
                            slimcv::detail::fill_pixel_edges_masked_8_f64_avx2(
                                node, x_end - x_begin, static_cast<Index>(row_stride),
                                canonical_3x3, deltas_r, lengths_r, masked_len_lut,
                                ids_r, indptr_r, sizeof(CsIdx) == 8,
                                static_cast<std::int64_t>(chunk_end), nodes, ptrdiff_nodes,
                                indices_r, data_r, image_r);
                        }
                        return;
                    }
#endif

                    if (span.interior && ids_r && move_count == 8) {
                        const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
                        const Index d4 = deltas_r[4], d5 = deltas_r[5], d6 = deltas_r[6], d7 = deltas_r[7];
                        const double l0 = lengths_r[0], l1 = lengths_r[1], l2 = lengths_r[2], l3 = lengths_r[3];
                        const double l4 = lengths_r[4], l5 = lengths_r[5], l6 = lengths_r[6], l7 = lengths_r[7];
                        for (Index x = x_begin; x < x_end; ++x, ++node) {
                            const Index id = ids_r[node];
                            if (id < 0) continue;
                            write_node(id, node);
                            auto output = indptr_r[id];
                            const Index n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
                            const Index n4 = node + d4, n5 = node + d5, n6 = node + d6, n7 = node + d7;
                            const Index nb0 = ids_r[n0], nb1 = ids_r[n1], nb2 = ids_r[n2], nb3 = ids_r[n3];
                            const Index nb4 = ids_r[n4], nb5 = ids_r[n5], nb6 = ids_r[n6], nb7 = ids_r[n7];
                            if (output + 8 <= chunk_end) {
                                if constexpr (!std::is_void_v<T>) {
                                    const T center = image_r[node];
                                    write_masked_step_weighted(output, indices_r, data_r, nb0, center, image_r[n0], l0);
                                    write_masked_step_weighted(output, indices_r, data_r, nb1, center, image_r[n1], l1);
                                    write_masked_step_weighted(output, indices_r, data_r, nb2, center, image_r[n2], l2);
                                    write_masked_step_weighted(output, indices_r, data_r, nb3, center, image_r[n3], l3);
                                    write_masked_step_weighted(output, indices_r, data_r, nb4, center, image_r[n4], l4);
                                    write_masked_step_weighted(output, indices_r, data_r, nb5, center, image_r[n5], l5);
                                    write_masked_step_weighted(output, indices_r, data_r, nb6, center, image_r[n6], l6);
                                    write_masked_step_weighted(output, indices_r, data_r, nb7, center, image_r[n7], l7);
                                } else {
                                    write_masked_step_unweighted(output, indices_r, data_r, nb0, l0);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb1, l1);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb2, l2);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb3, l3);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb4, l4);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb5, l5);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb6, l6);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb7, l7);
                                }
                            } else {
                                const Index nbs[8]{nb0, nb1, nb2, nb3, nb4, nb5, nb6, nb7};
                                const Index ns[8]{n0, n1, n2, n3, n4, n5, n6, n7};
                                for (std::size_t m = 0; m < 8; ++m) {
                                    if (nbs[m] >= 0) {
                                        indices_r[output] = static_cast<CsIdx>(nbs[m]);
                                        if constexpr (!std::is_void_v<T>) {
                                            data_r[output] = static_cast<double>(std::abs(T(image_r[node] - image_r[ns[m]]))) * lengths_r[m];
                                        } else {
                                            data_r[output] = lengths_r[m];
                                        }
                                        ++output;
                                    }
                                }
                            }
                        }
                        return;
                    }

                    if (span.interior && ids_r && move_count == 4) {
                        const Index d0 = deltas_r[0], d1 = deltas_r[1], d2 = deltas_r[2], d3 = deltas_r[3];
                        const double l0 = lengths_r[0], l1 = lengths_r[1], l2 = lengths_r[2], l3 = lengths_r[3];
                        for (Index x = x_begin; x < x_end; ++x, ++node) {
                            const Index id = ids_r[node];
                            if (id < 0) continue;
                            write_node(id, node);
                            auto output = indptr_r[id];
                            const Index n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
                            const Index nb0 = ids_r[n0], nb1 = ids_r[n1], nb2 = ids_r[n2], nb3 = ids_r[n3];
                            if (output + 4 <= chunk_end) {
                                if constexpr (!std::is_void_v<T>) {
                                    const T center = image_r[node];
                                    write_masked_step_weighted(output, indices_r, data_r, nb0, center, image_r[n0], l0);
                                    write_masked_step_weighted(output, indices_r, data_r, nb1, center, image_r[n1], l1);
                                    write_masked_step_weighted(output, indices_r, data_r, nb2, center, image_r[n2], l2);
                                    write_masked_step_weighted(output, indices_r, data_r, nb3, center, image_r[n3], l3);
                                } else {
                                    write_masked_step_unweighted(output, indices_r, data_r, nb0, l0);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb1, l1);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb2, l2);
                                    write_masked_step_unweighted(output, indices_r, data_r, nb3, l3);
                                }
                            } else {
                                const Index nbs[4]{nb0, nb1, nb2, nb3};
                                const Index ns[4]{n0, n1, n2, n3};
                                for (std::size_t m = 0; m < 4; ++m) {
                                    if (nbs[m] >= 0) {
                                        indices_r[output] = static_cast<CsIdx>(nbs[m]);
                                        if constexpr (!std::is_void_v<T>) {
                                            data_r[output] = static_cast<double>(std::abs(T(image_r[node] - image_r[ns[m]]))) * lengths_r[m];
                                        } else {
                                            data_r[output] = lengths_r[m];
                                        }
                                        ++output;
                                    }
                                }
                            }
                        }
                        return;
                    }

                    scalar_span(span, point);
                });
            if constexpr (!std::is_void_v<T>) {
                const auto flags = std::fetestexcept(FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW);
                std::fesetenv(&previous);
                // Replay exceptional arithmetic through NumPy, which owns the
                // caller's seterr policy and warning semantics.
                if (flags != 0) supported.store(false, std::memory_order_relaxed);
            }
        });
    return supported.load(std::memory_order_relaxed);
}

void check_pixel_indptr_args(const Grid& grid, const Shape& ids, Index count, const void* indptr) {
    if (!indptr) {
        throw std::invalid_argument("invalid pixel indptr buffer");
    }
    if (count < 0 || count > grid.size()) {
        throw std::invalid_argument("invalid pixel node count");
    }
    if (!ids.empty() && ids.size() != static_cast<std::size_t>(grid.size())) {
        throw std::invalid_argument("invalid pixel id map");
    }
    if (ids.empty() && count != grid.size()) {
        throw std::invalid_argument("invalid pixel node count");
    }
    if (static_cast<std::size_t>(count) > static_cast<std::size_t>(max_size) / grid.offsets().size()) {
        throw std::invalid_argument("pixel graph is too large");
    }
}

template<class CsIdx>
void check_pixel_fill_args(const Grid& grid, const Shape& ids, const CsIdx* indptr,
                           const void* nodes, const CsIdx* indices, const double* data,
                           bool has_image, const void* image) {
    if (!indptr) {
        throw std::invalid_argument("invalid pixel indptr buffer");
    }
    if (!ids.empty() && ids.size() != static_cast<std::size_t>(grid.size())) {
        throw std::invalid_argument("invalid pixel id map");
    }
    if (has_image && !image) {
        throw std::invalid_argument("invalid pixel image buffer");
    }
    if (ids.empty()) {
        if (static_cast<std::size_t>(grid.size()) > static_cast<std::size_t>(max_size) / grid.offsets().size()) {
            throw std::invalid_argument("pixel graph is too large");
        }
        if (!nodes || (indptr[grid.size()] > 0 && (!indices || !data))) {
            throw std::invalid_argument("invalid pixel edge output buffers");
        }
    }
}

} // namespace

namespace detail {
// Binding-only entry: the installed float/geometry SDK symbols remain unchanged.
bool pixel_fill_integer(const Grid& grid, const Shape& ids, const void* indptr,
                        std::ptrdiff_t* nodes, void* indices, void* data, const void* image,
                        bool wide_indices, unsigned bytes, bool signed_values, const void* lengths,
                        bool complex_lengths, bool long_precision) {
    const auto writer = [&]<class Real, bool Complex>() {
        return signed_values ? &store_typed_length<Real, Complex, true> : &store_typed_length<Real, Complex, false>;
    };
    const TypedLengths typed{lengths, data, !lengths ? nullptr : complex_lengths
        ? (long_precision ? writer.template operator()<long double, true>() : writer.template operator()<double, true>())
        : writer.template operator()<long double, false>()};
    auto* const doubles = static_cast<double*>(data);
    const auto dispatch = [&]<class CsIdx>() {
        const auto* offsets = static_cast<const CsIdx*>(indptr);
        auto* columns = static_cast<CsIdx*>(indices);
        check_pixel_fill_args(grid, ids, offsets, nodes, columns, doubles, true, image);
        const auto fill = [&]<class U>() {
            if (signed_values)
                return fill_pixel_edges(grid, ids, offsets, nodes, true, columns, doubles,
                                        static_cast<const std::make_signed_t<U>*>(image), lengths ? &typed : nullptr);
            return fill_pixel_edges(grid, ids, offsets, nodes, true, columns, doubles,
                                    static_cast<const U*>(image), lengths ? &typed : nullptr);
        };
        switch (bytes) {
            case 1: return fill.template operator()<std::uint8_t>();
            case 2: return fill.template operator()<std::uint16_t>();
            case 4: return fill.template operator()<std::uint32_t>();
            case 8: return fill.template operator()<std::uint64_t>();
            default: throw std::invalid_argument("invalid pixel integer width");
        }
    };
    return wide_indices ? dispatch.template operator()<std::int64_t>() : dispatch.template operator()<Index>();
}
} // namespace detail

Shape pixel_ids(const Grid& grid, const std::uint8_t* mask, Index& count) {
    Shape ids;
    count = grid.size();
    if (mask) {
        const auto n = grid.size();
        ids.resize(n);
        const auto est_edges = static_cast<std::size_t>(n) * grid.offsets().size();
        const int workers = std::min<int>(
            slimcv::detail::active_workers(est_edges),
            static_cast<int>(std::max<Index>(1, n / 4096)));
        if (workers <= 1) {
            const std::uint8_t* SLIMCV_RESTRICT mask_r = mask;
            Index* SLIMCV_RESTRICT ids_r = ids.data();
            Index cur = 0;
            for (Index i = 0; i < n; ++i) {
                const Index keep = mask_r[i] != 0;
                ids_r[i] = keep ? cur : -1;
                cur += keep;
            }
            count = cur;
        } else {
            std::vector<Index> chunk_counts(static_cast<std::size_t>(workers), 0);
            slimcv::detail::partition(static_cast<std::size_t>(n), workers,
                [&](std::size_t begin, std::size_t end, std::size_t tid) {
                    const std::uint8_t* SLIMCV_RESTRICT mask_r = mask;
                    Index local = 0;
                    for (auto i = begin; i < end; ++i) {
                        local += (mask_r[i] != 0);
                    }
                    chunk_counts[tid] = local;
                });
            std::vector<Index> chunk_offsets(static_cast<std::size_t>(workers), 0);
            Index total = 0;
            for (int w = 0; w < workers; ++w) {
                chunk_offsets[w] = total;
                total += chunk_counts[w];
            }
            count = total;
            slimcv::detail::partition(static_cast<std::size_t>(n), workers,
                [&](std::size_t begin, std::size_t end, std::size_t tid) {
                    const std::uint8_t* SLIMCV_RESTRICT mask_r = mask;
                    Index* SLIMCV_RESTRICT ids_r = ids.data();
                    Index cur = chunk_offsets[tid];
                    for (auto i = begin; i < end; ++i) {
                        const Index keep = mask_r[i] != 0;
                        ids_r[i] = keep ? cur : -1;
                        cur += keep;
                    }
                });
        }
        if (count == n) ids.clear();
    }
    if (static_cast<std::size_t>(count) > static_cast<std::size_t>(max_size) / grid.offsets().size()) {
        throw std::invalid_argument("pixel graph is too large");
    }
    return ids;
}

Index pixel_indptr(const Grid& grid, const Shape& ids, Index count, Index* indptr) {
    check_pixel_indptr_args(grid, ids, count, indptr);
    return count_pixel_edges<Index>(grid, ids, count, indptr);
}

void pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, false, nullptr);
    fill_pixel_edges<void, Index>(grid, ids, indptr, nodes, true, indices, data, nullptr);
}

bool pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data, const float* image) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, true, image);
    return fill_pixel_edges<float, Index>(grid, ids, indptr, nodes, true, indices, data, image);
}

bool pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data, const double* image) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, true, image);
    return fill_pixel_edges<double, Index>(grid, ids, indptr, nodes, true, indices, data, image);
}

std::int64_t pixel_indptr(const Grid& grid, const Shape& ids, Index count, std::int64_t* indptr) {
    check_pixel_indptr_args(grid, ids, count, indptr);
    return count_pixel_edges<std::int64_t>(grid, ids, count, indptr);
}

void pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, false, nullptr);
    fill_pixel_edges<void, std::int64_t>(grid, ids, indptr, nodes, true, indices, data, nullptr);
}

bool pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data, const float* image) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, true, image);
    return fill_pixel_edges<float, std::int64_t>(grid, ids, indptr, nodes, true, indices, data, image);
}

bool pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data, const double* image) {
    check_pixel_fill_args(grid, ids, indptr, nodes, indices, data, true, image);
    return fill_pixel_edges<double, std::int64_t>(grid, ids, indptr, nodes, true, indices, data, image);
}

PixelEdges pixel_edges(const Grid& grid, const std::uint8_t* mask) {
    Index count;
    const auto ids = pixel_ids(grid, mask, count);
    PixelEdges result;
    result.nodes.resize(count);
    result.indptr.resize(static_cast<std::size_t>(count) + 1);
    const auto edges = pixel_indptr(grid, ids, count, result.indptr.data());
    result.indices.resize(edges);
    result.distances.resize(edges);
    fill_pixel_edges<void, Index>(grid, ids, result.indptr.data(), result.nodes.data(), false,
                                  result.indices.data(), result.distances.data(), nullptr);
    return result;
}

} // namespace slimcv::graph_paths
