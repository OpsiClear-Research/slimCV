#include "simd_graph_paths_avx2.hpp"
#include "execution.hpp"
#include "graph_paths_frontier.hpp"
#ifdef SLIMCV_AVX2
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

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

namespace slimcv::detail {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kMaxFinite = (std::numeric_limits<double>::max)();
constexpr std::size_t kMaxTlsScratchBytes = 4 * 1024 * 1024;

inline unsigned countr_zero_u64(std::uint64_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

inline unsigned countr_zero_u32(std::uint32_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

inline double abs_branchless(double d) {
    return d < 0.0 ? -d : d;
}

inline GraphPathsBestChild best_child_8_inline(const double* values) {
    const __m256d lo = _mm256_load_pd(values);
    const __m256d hi = _mm256_load_pd(values + 4);
    if (_mm256_movemask_pd(_mm256_cmp_pd(lo, hi, _CMP_UNORD_Q)) != 0) [[unlikely]] {
        const unsigned a = values[0] <= values[1] ? 0u : 1u;
        const unsigned b = values[2] <= values[3] ? 2u : 3u;
        const unsigned c = values[4] <= values[5] ? 4u : 5u;
        const unsigned d = values[6] <= values[7] ? 6u : 7u;
        const unsigned ab = values[a] <= values[b] ? a : b;
        const unsigned cd = values[c] <= values[d] ? c : d;
        const unsigned best = values[ab] <= values[cd] ? ab : cd;
        return {values[best], static_cast<std::uint32_t>(best)};
    }
    const __m256d m4 = _mm256_min_pd(lo, hi);
    const __m256d m2 = _mm256_min_pd(m4, _mm256_permute_pd(m4, 0x5));
    const __m256d m1 = _mm256_min_pd(m2, _mm256_permute2f128_pd(m2, m2, 0x01));
    const unsigned mask = static_cast<unsigned>(
        _mm256_movemask_pd(_mm256_cmp_pd(lo, m1, _CMP_EQ_OQ)) |
        (_mm256_movemask_pd(_mm256_cmp_pd(hi, m1, _CMP_EQ_OQ)) << 4));
    return {_mm256_cvtsd_f64(m1), static_cast<std::uint32_t>(countr_zero_u32(mask))};
}

SLIMCV_FORCEINLINE GraphPathsBestChild best_child_8_no_nan_inline(const double* values) {
    const __m256d lo = _mm256_load_pd(values);
    const __m256d hi = _mm256_load_pd(values + 4);
    const __m256d m4 = _mm256_min_pd(lo, hi);
    const __m256d m2 = _mm256_min_pd(m4, _mm256_permute_pd(m4, 0x5));
    const __m256d m1 = _mm256_min_pd(m2, _mm256_permute2f128_pd(m2, m2, 0x01));
    const unsigned mask = static_cast<unsigned>(
        _mm256_movemask_pd(_mm256_cmp_pd(lo, m1, _CMP_EQ_OQ)) |
        (_mm256_movemask_pd(_mm256_cmp_pd(hi, m1, _CMP_EQ_OQ)) << 4));
    return {_mm256_cvtsd_f64(m1), static_cast<std::uint32_t>(countr_zero_u32(mask))};
}

struct Avx2Select8 {
    GraphPathsBestChild operator()(const double* values) const {
        return best_child_8_inline(values);
    }
};

struct Avx2Select8NoNan {
    SLIMCV_FORCEINLINE GraphPathsBestChild operator()(const double* values) const {
        return best_child_8_no_nan_inline(values);
    }
};

struct LazyTlsAvx2Scratch {
    std::vector<std::uint32_t> slot;
    std::vector<double> keys;
    std::vector<std::uint32_t> nodes;
    std::vector<double> bidir_g;
    std::vector<std::int16_t> bidir_pred;
    std::vector<std::uint32_t> bidir_slot;
    std::vector<double> bidir_keys;
    std::vector<std::uint32_t> bidir_nodes;
};

LazyTlsAvx2Scratch& lazy_avx2_tls() {
    thread_local LazyTlsAvx2Scratch tls;
    return tls;
}

inline bool map_3x3_deltas(const std::int32_t* deltas, std::int32_t S,
                           std::int16_t* spatial_to_move) {
    if (S < 3) return false;
    const std::int32_t expected[8]{
        -S - 1, -S, -S + 1,
        -1, +1,
        S - 1, S, S + 1
    };
    unsigned seen = 0;
    for (int s = 0; s < 8; ++s) {
        const std::int32_t want = expected[s];
        bool matched = false;
        for (int m = 0; m < 8; ++m) {
            if (deltas[m] == want && ((seen >> m) & 1u) == 0) {
                seen |= (1u << m);
                spatial_to_move[s] = static_cast<std::int16_t>(m);
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return seen == 0xFFu;
}

inline bool map_4conn_deltas(const std::int32_t* deltas, std::int32_t S,
                             std::int16_t* spatial_to_move) {
    if (S < 3) return false;
    const std::int32_t expected[4]{-S, -1, +1, +S};
    unsigned seen = 0;
    for (int s = 0; s < 4; ++s) {
        const std::int32_t want = expected[s];
        bool matched = false;
        for (int m = 0; m < 4; ++m) {
            if (deltas[m] == want && ((seen >> m) & 1u) == 0) {
                seen |= (1u << m);
                spatial_to_move[s] = static_cast<std::int16_t>(m);
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return seen == 0xFu;
}

template<int cost_mode, bool path_only>
SLIMCV_FORCEINLINE int relax_indexed_move_avx2(
    std::size_t m, std::int32_t node, std::int32_t delta, double half_len,
    double current, double cumulative, double step_limit, bool reject_nan,
    const double* SLIMCV_RESTRICT costs, std::uint32_t* SLIMCV_RESTRICT slot,
    double* SLIMCV_RESTRICT tentative, std::int16_t* SLIMCV_RESTRICT pred_buf,
    IndexedHeap8<Avx2Select8NoNan>& heap) {
    const std::int32_t next = node + delta;
    const double destination = costs[next];
    if (!(destination >= 0.0 && destination <= step_limit)) {
        if (reject_nan && !(destination == destination)) return 2;
        return 0;
    }
    double step = destination;
    if constexpr (cost_mode == 1) {
        step = half_len * (current + destination);
    } else if constexpr (cost_mode == 2) {
        step = abs_branchless(current - destination);
    }
    const double candidate = cumulative + step;
    const std::uint32_t s = slot[next];
    const double prev_tent = (path_only && s == 0u) ? kInfinity : tentative[next];
    if (candidate < prev_tent) {
        tentative[next] = candidate;
        pred_buf[next] = static_cast<std::int16_t>(m);
        heap.push_or_decrease(candidate, static_cast<std::uint32_t>(next));
    } else if (candidate == prev_tent && candidate < kInfinity) [[unlikely]] {
        if (s != 1u) return 1;
    }
    return 0;
}

template<int cost_mode>
int run_bidir_2d_avx2(const GraphPaths2DParams& p) {
    const std::int32_t grid_size = p.grid_size;
    const std::int32_t start = p.starts[0];
    const std::int32_t end = p.ends[0];
    if (start == end) return -1;
    const double* SLIMCV_RESTRICT costs = p.costs;
    const double c_start = costs[start];
    const double c_end = costs[end];
    if (!(c_start == c_start) || !(c_end == c_end)) {
        return p.reject_nan ? 2 : 1;
    }
    if (!(c_start >= 0.0 && c_start < kInfinity) || !(c_end >= 0.0 && c_end < kInfinity)) {
        return 1;
    }

    const std::size_t mc = p.move_count;
    const std::int32_t S = p.major_stride;
    std::int16_t sp_moves[8]{};
    const bool is_3x3 = mc == 8 && map_3x3_deltas(p.deltas, S, sp_moves);
    if (!is_3x3 && (mc != 4 || !map_4conn_deltas(p.deltas, S, sp_moves))) {
        return -1;
    }

    std::size_t rev_move[8]{};
    double half_2d[8]{};
    for (std::size_t m = 0; m < mc; ++m) {
        if constexpr (cost_mode == 1) {
            const double half = p.half_lengths[m];
            if (!(half >= 0.0 && half < kInfinity)) return -1;
            half_2d[m] = half;
        }
        bool found_rev = false;
        for (std::size_t k = 0; k < mc; ++k) {
            if (p.deltas[k] == -p.deltas[m]) {
                if constexpr (cost_mode == 1) {
                    if (p.half_lengths[k] != p.half_lengths[m]) continue;
                }
                rev_move[m] = k;
                found_rev = true;
                break;
            }
        }
        if (!found_rev) return -1;
    }

    // Sequential AVX2 prescan of costs[0..N-1] for has_nan and c_min.
    bool has_nan = false;
    bool has_neg = false;
    double c_min = kInfinity;
    {
        const __m256d v_zero = _mm256_setzero_pd();
        __m256d v_nan_acc = v_zero;
        __m256d v_neg_acc = v_zero;
        __m256d v_min0 = _mm256_set1_pd(kInfinity);
        __m256d v_min1 = _mm256_set1_pd(kInfinity);
        std::int32_t i = 0;
        for (; i + 8 <= grid_size; i += 8) {
            const __m256d v0 = _mm256_loadu_pd(costs + i);
            const __m256d v1 = _mm256_loadu_pd(costs + i + 4);
            v_nan_acc = _mm256_or_pd(v_nan_acc,
                _mm256_or_pd(_mm256_cmp_pd(v0, v0, _CMP_UNORD_Q),
                             _mm256_cmp_pd(v1, v1, _CMP_UNORD_Q)));
            v_neg_acc = _mm256_or_pd(v_neg_acc,
                _mm256_or_pd(_mm256_cmp_pd(v0, v_zero, _CMP_LT_OQ),
                             _mm256_cmp_pd(v1, v_zero, _CMP_LT_OQ)));
            v_min0 = _mm256_min_pd(v_min0, v0);
            v_min1 = _mm256_min_pd(v_min1, v1);
        }
        has_nan = (_mm256_movemask_pd(v_nan_acc) != 0);
        has_neg = (_mm256_movemask_pd(v_neg_acc) != 0);
        const __m256d m4 = _mm256_min_pd(v_min0, v_min1);
        const __m256d m2 = _mm256_min_pd(m4, _mm256_permute_pd(m4, 0x5));
        const __m256d m1 = _mm256_min_pd(m2, _mm256_permute2f128_pd(m2, m2, 0x01));
        c_min = _mm256_cvtsd_f64(m1);
        for (; i < grid_size; ++i) {
            const double c = costs[i];
            if (!(c == c)) {
                has_nan = true;
            } else {
                if (c < 0.0) has_neg = true;
                if (c < c_min) c_min = c;
            }
        }
    }
    // Skip BiDir/A* when any NaN exists so NaN-visitation parity matches stock skimage.
    if (has_nan) return -1;
    if (has_neg || !(c_min > 0.0 && c_min < kInfinity)) c_min = 0.0;

    const unsigned minor_axis = p.minor_axis;
    const unsigned major_axis = p.major_axis;
    const std::int32_t major_stride = p.major_stride;
    const std::uint32_t major_recip = p.major_recip;
    const unsigned major_shift = p.major_shift;
    const auto decode_qr = [&](std::int32_t n, std::int32_t& q, std::int32_t& r) {
        if (major_recip == 1u) {
            q = n >> major_shift;
            r = n & (major_stride - 1);
        } else {
            q = static_cast<std::int32_t>((static_cast<std::uint64_t>(n) * major_recip) >> major_shift);
            r = n - q * major_stride;
        }
    };

    std::int32_t q_s = 0, r_s = 0, q_t = 0, r_t = 0;
    decode_qr(start, q_s, r_s);
    decode_qr(end, q_t, r_t);

    // Safe admissible A* potential when c_min > 0.
    // astar_mode: 0 = none, 1 = Chebyshev * scale, 2 = Manhattan * scale, 3 = Octile * scale.
    int astar_mode = 0;
    double astar_scale = 0.0;
    if (c_min > 0.0) {
        const double c_min_safe = c_min * (1.0 - 1e-12);
        const double max_span = static_cast<double>(p.shape[0]) + static_cast<double>(p.shape[1]);
        if (cost_mode == 0) {
            if (c_min_safe * max_span < kMaxFinite * 0.25) {
                astar_mode = is_3x3 ? 1 : 2;
                astar_scale = c_min_safe;
            }
        } else {
            if (is_3x3) {
                const double h_ax = 0.5;
                const double h_diag = 0.5 * 1.41421356237309504880;
                const bool is_diag[8]{true, false, true, false, false, true, false, true};
                bool std_euclid = true;
                double min_step = kInfinity;
                for (int s = 0; s < 8; ++s) {
                    const double h = half_2d[sp_moves[s]];
                    if (2.0 * h < min_step) min_step = 2.0 * h;
                    const double target = is_diag[s] ? h_diag : h_ax;
                    if (abs_branchless(h - target) > 1e-12) std_euclid = false;
                }
                if (std_euclid && c_min_safe * 2.0 * max_span < kMaxFinite * 0.25) {
                    astar_mode = 3;
                    astar_scale = c_min_safe;
                } else if (min_step > 0.0 && c_min_safe * min_step * max_span < kMaxFinite * 0.25) {
                    astar_mode = 1;
                    astar_scale = c_min_safe * min_step;
                }
            } else {
                bool std_unit = true;
                double min_step = kInfinity;
                for (std::size_t m = 0; m < mc; ++m) {
                    const double h = half_2d[m];
                    if (2.0 * h < min_step) min_step = 2.0 * h;
                    if (abs_branchless(h - 0.5) > 1e-12) std_unit = false;
                }
                if (std_unit && c_min_safe * max_span < kMaxFinite * 0.25) {
                    astar_mode = 2;
                    astar_scale = c_min_safe;
                } else if (min_step > 0.0 && c_min_safe * min_step * max_span < kMaxFinite * 0.25) {
                    astar_mode = 1;
                    astar_scale = c_min_safe * min_step;
                }
            }
        }
    }

    constexpr double kSqrt2Minus1 = 0.41421356237309504880;
    const auto heuristic_mode = [astar_scale](auto mode_tag,
        std::int32_t q1, std::int32_t r1, std::int32_t q2, std::int32_t r2) -> double {
        constexpr int mode = decltype(mode_tag)::value;
        if constexpr (mode == 0) {
            (void)q1; (void)r1; (void)q2; (void)r2;
            return 0.0;
        } else {
            const std::int32_t dq = q1 >= q2 ? (q1 - q2) : (q2 - q1);
            const std::int32_t dr = r1 >= r2 ? (r1 - r2) : (r2 - r1);
            if constexpr (mode == 1) {
                return astar_scale * static_cast<double>(dq > dr ? dq : dr);
            } else if constexpr (mode == 2) {
                return astar_scale * static_cast<double>(dq + dr);
            } else {
                const std::int32_t mn = dq < dr ? dq : dr;
                const std::int32_t mx = dq > dr ? dq : dr;
                return astar_scale * (kSqrt2Minus1 * static_cast<double>(mn) + static_cast<double>(mx));
            }
        }
    };
    const auto init_heuristic = [&](std::int32_t q1, std::int32_t r1, std::int32_t q2, std::int32_t r2) -> double {
        switch (astar_mode) {
            case 0: return 0.0;
            case 1: return heuristic_mode(std::integral_constant<int, 1>{}, q1, r1, q2, r2);
            case 2: return heuristic_mode(std::integral_constant<int, 2>{}, q1, r1, q2, r2);
            default: return heuristic_mode(std::integral_constant<int, 3>{}, q1, r1, q2, r2);
        }
    };
    const double init_pot_F = astar_mode == 0 ? 0.0 : 0.5 * (init_heuristic(q_s, r_s, q_t, r_t) - init_heuristic(q_s, r_s, q_s, r_s));
    const double init_pot_B = astar_mode == 0 ? 0.0 : 0.5 * (init_heuristic(q_t, r_t, q_s, r_s) - init_heuristic(q_t, r_t, q_t, r_t));

    auto& tls = lazy_avx2_tls();
    const bool use_tls = static_cast<std::size_t>(grid_size) <= 262144;
    std::vector<double> local_g_b, local_keys_f, local_keys_b;
    std::vector<std::int16_t> local_pred_b;
    std::vector<std::uint32_t> local_slot_b, local_nodes_f, local_nodes_b;

    double* SLIMCV_RESTRICT g_F = p.tentative;
    std::int16_t* SLIMCV_RESTRICT pred_F = p.pred_buf;
    std::uint32_t* SLIMCV_RESTRICT slot_F = p.slot_buf;

    double* SLIMCV_RESTRICT g_B = nullptr;
    std::int16_t* SLIMCV_RESTRICT pred_B = nullptr;
    std::uint32_t* SLIMCV_RESTRICT slot_B = nullptr;
    if (use_tls) {
        tls.bidir_g.resize(static_cast<std::size_t>(grid_size));
        tls.bidir_pred.resize(static_cast<std::size_t>(grid_size));
        tls.bidir_slot.resize(static_cast<std::size_t>(grid_size));
        g_B = tls.bidir_g.data();
        pred_B = tls.bidir_pred.data();
        slot_B = tls.bidir_slot.data();
    } else {
        local_g_b.resize(static_cast<std::size_t>(grid_size));
        local_pred_b.resize(static_cast<std::size_t>(grid_size));
        local_slot_b.resize(static_cast<std::size_t>(grid_size));
        g_B = local_g_b.data();
        pred_B = local_pred_b.data();
        slot_B = local_slot_b.data();
    }
    std::memset(slot_B, 0, static_cast<std::size_t>(grid_size) * sizeof(std::uint32_t));

    const std::size_t init_cap = std::max<std::size_t>(
        256, std::min<std::size_t>(static_cast<std::size_t>(grid_size) / 8, 4096));
    IndexedHeap8<Avx2Select8NoNan> heap_F;
    IndexedHeap8<Avx2Select8NoNan> heap_B;
    heap_F.init(init_cap, use_tls ? tls.keys : local_keys_f,
                use_tls ? tls.nodes : local_nodes_f, slot_F);
    heap_B.init(init_cap, use_tls ? tls.bidir_keys : local_keys_b,
                use_tls ? tls.bidir_nodes : local_nodes_b, slot_B);

    pred_F[start] = -1;
    g_F[start] = (cost_mode == 0) ? c_start : 0.0;
    heap_F.push_or_decrease(g_F[start] + init_pot_F, static_cast<std::uint32_t>(start));

    pred_B[end] = -1;
    g_B[end] = 0.0;
    heap_B.push_or_decrease(init_pot_B, static_cast<std::uint32_t>(end));

    const double tol = 4.0 * static_cast<double>(grid_size) * std::numeric_limits<double>::epsilon();
    const double one_plus_tol = 1.0 + tol;
    double best_mu = kInfinity;
    std::int32_t best_u = -1;
    std::int32_t best_v = -1;
    std::int16_t best_move = -1;
    struct Crossing {
        std::int32_t u;
        std::int32_t v;
        double cost;
    };
    std::vector<Crossing> near_crossings;

    const std::int32_t sp_deltas[8]{-S - 1, -S, -S + 1, -1, +1, S - 1, S, S + 1};
    const std::int32_t sp_dq[8]{-1, -1, -1, 0, 0, +1, +1, +1};
    const std::int32_t sp_dr[8]{-1, 0, +1, -1, +1, -1, 0, +1};
    double sp_half[8]{};
    if constexpr (cost_mode == 1) {
        if (is_3x3) {
            for (int s = 0; s < 8; ++s) sp_half[s] = half_2d[sp_moves[s]];
        }
    }
    const __m256d v_sp_half_lo = _mm256_loadu_pd(sp_half);
    const __m256d v_sp_half_hi = _mm256_loadu_pd(sp_half + 4);
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_inf = _mm256_set1_pd(kInfinity);
    const __m256d v_one_plus_tol = _mm256_set1_pd(one_plus_tol);

    const std::int32_t lo_major = p.lo_major;
    const std::int32_t hi_major = p.hi_major;
    const std::int32_t lo_minor = p.lo_minor;
    const std::int32_t hi_minor = p.hi_minor;
    const std::uint32_t span_major = (hi_major > lo_major) ? static_cast<std::uint32_t>(hi_major - lo_major) : 0u;
    const std::uint32_t span_minor = (hi_minor > lo_minor) ? static_cast<std::uint32_t>(hi_minor - lo_minor) : 0u;
    const std::uint64_t* SLIMCV_RESTRICT moves_0 = p.moves_0;
    const std::uint64_t* SLIMCV_RESTRICT moves_1 = p.moves_1;

    std::int32_t move_dq[8]{};
    std::int32_t move_dr[8]{};
    for (std::size_t m = 0; m < mc; ++m) {
        if (is_3x3) {
            for (int s = 0; s < 8; ++s) {
                if (sp_moves[s] == static_cast<std::int16_t>(m)) {
                    move_dq[m] = sp_dq[s];
                    move_dr[m] = sp_dr[s];
                    break;
                }
            }
        } else {
            const std::int32_t d = p.deltas[m];
            if (d == -S) { move_dq[m] = -1; move_dr[m] = 0; }
            else if (d == S) { move_dq[m] = +1; move_dr[m] = 0; }
            else if (d == -1) { move_dq[m] = 0; move_dr[m] = -1; }
            else { move_dq[m] = 0; move_dr[m] = +1; }
        }
    }

    const auto record_crossing = [&](std::int32_t u, std::int32_t v, std::int16_t fwd_m, double cross_cost) {
        if (cross_cost < best_mu) {
            best_mu = cross_cost;
            best_u = u;
            best_v = v;
            best_move = fwd_m;
        }
        if (cross_cost <= best_mu * one_plus_tol) {
            near_crossings.push_back({u, v, cross_cost});
        }
    };

    auto run_search_loop = [&](auto mode_tag) {
        const auto pot_F = [&](std::int32_t q, std::int32_t r) -> double {
            double result = 0.0;
            if constexpr (decltype(mode_tag)::value != 0) {
                result = 0.5 * (heuristic_mode(mode_tag, q, r, q_t, r_t) - heuristic_mode(mode_tag, q, r, q_s, r_s));
            } else {
                (void)q; (void)r;
            }
            return result;
        };
        const auto pot_B = [&](std::int32_t q, std::int32_t r) -> double {
            double result = 0.0;
            if constexpr (decltype(mode_tag)::value != 0) {
                result = 0.5 * (heuristic_mode(mode_tag, q, r, q_s, r_s) - heuristic_mode(mode_tag, q, r, q_t, r_t));
            } else {
                (void)q; (void)r;
            }
            return result;
        };
    while (!heap_F.empty() && !heap_B.empty()) {
        const double top_F = heap_F.top_key();
        const double top_B = heap_B.top_key();
        if (top_F + top_B > best_mu * one_plus_tol) break;

        if (heap_F.size() <= heap_B.size()) {
            const auto node = static_cast<std::int32_t>(heap_F.top_node());
            heap_F.pop_settle();
            const double cum_g = g_F[node];
            const double current = costs[node];
            const std::int32_t parent_F = (node == start)
                ? -1
                : (node - p.deltas[pred_F[node] & 0x3FFF]);
            std::int32_t q = 0, r = 0;
            decode_qr(node, q, r);

            if (is_3x3 &&
                static_cast<std::uint32_t>(q - lo_major) < span_major &&
                static_cast<std::uint32_t>(r - lo_minor) < span_minor) {
                const __m256d c_top = _mm256_loadu_pd(costs + node - S - 1);
                const __m256d c_bot = _mm256_loadu_pd(costs + node + S - 2);
                const __m256d c_lo = _mm256_blend_pd(c_top, _mm256_set1_pd(costs[node - 1]), 0x8);
                const __m256d c_hi = _mm256_blend_pd(c_bot, _mm256_set1_pd(costs[node + 1]), 0x1);
                const __m256d valid_lo = _mm256_and_pd(
                    _mm256_cmp_pd(c_lo, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_lo, v_inf, _CMP_LT_OQ));
                const __m256d valid_hi = _mm256_and_pd(
                    _mm256_cmp_pd(c_hi, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_hi, v_inf, _CMP_LT_OQ));

                const __m256d v_cum = _mm256_set1_pd(cum_g);
                __m256d cand_lo, cand_hi;
                if constexpr (cost_mode == 1) {
                    const __m256d v_cur = _mm256_set1_pd(current);
                    cand_lo = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_lo, _mm256_add_pd(v_cur, c_lo)));
                    cand_hi = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_hi, _mm256_add_pd(v_cur, c_hi)));
                } else {
                    cand_lo = _mm256_add_pd(v_cum, c_lo);
                    cand_hi = _mm256_add_pd(v_cum, c_hi);
                }
                const __m256d cand_fin_lo = _mm256_and_pd(valid_lo, _mm256_cmp_pd(cand_lo, v_inf, _CMP_LT_OQ));
                const __m256d cand_fin_hi = _mm256_and_pd(valid_hi, _mm256_cmp_pd(cand_hi, v_inf, _CMP_LT_OQ));

                const __m128i s_top = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_F + node - S - 1));
                const __m128i s_bot = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_F + node + S - 2));
                const __m128i s_lo_i = _mm_insert_epi32(s_top, static_cast<int>(slot_F[node - 1]), 3);
                const __m128i s_hi_i = _mm_insert_epi32(s_bot, static_cast<int>(slot_F[node + 1]), 0);
                const __m256i zero_i = _mm256_setzero_si256();
                const __m256i unvis_lo_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_lo_i), zero_i);
                const __m256i unvis_hi_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_hi_i), zero_i);

                const __m256d g_top = _mm256_loadu_pd(g_F + node - S - 1);
                const __m256d g_bot = _mm256_loadu_pd(g_F + node + S - 2);
                const __m256d g_lo = _mm256_blendv_pd(
                    _mm256_blend_pd(g_top, _mm256_set1_pd(g_F[node - 1]), 0x8),
                    v_inf, _mm256_castsi256_pd(unvis_lo_i));
                const __m256d g_hi = _mm256_blendv_pd(
                    _mm256_blend_pd(g_bot, _mm256_set1_pd(g_F[node + 1]), 0x1),
                    v_inf, _mm256_castsi256_pd(unvis_hi_i));

                const __m256d imp_lo = _mm256_and_pd(cand_fin_lo, _mm256_cmp_pd(cand_lo, g_lo, _CMP_LT_OQ));
                const __m256d imp_hi = _mm256_and_pd(cand_fin_hi, _mm256_cmp_pd(cand_hi, g_hi, _CMP_LT_OQ));
                unsigned imp_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(imp_lo) | (_mm256_movemask_pd(imp_hi) << 4));

                const __m256d tie_nonimp_lo = _mm256_andnot_pd(
                    _mm256_or_pd(imp_lo, _mm256_castsi256_pd(unvis_lo_i)),
                    _mm256_and_pd(cand_fin_lo, _mm256_cmp_pd(cand_lo, _mm256_mul_pd(g_lo, v_one_plus_tol), _CMP_LE_OQ)));
                const __m256d tie_nonimp_hi = _mm256_andnot_pd(
                    _mm256_or_pd(imp_hi, _mm256_castsi256_pd(unvis_hi_i)),
                    _mm256_and_pd(cand_fin_hi, _mm256_cmp_pd(cand_hi, _mm256_mul_pd(g_hi, v_one_plus_tol), _CMP_LE_OQ)));
                unsigned tie_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(tie_nonimp_lo) | (_mm256_movemask_pd(tie_nonimp_hi) << 4));

                const __m128i one_128 = _mm_set1_epi32(1);
                const __m128i sb_top = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_B + node - S - 1));
                const __m128i sb_bot = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_B + node + S - 2));
                const __m128i sb_lo = _mm_cmpeq_epi32(_mm_insert_epi32(sb_top, static_cast<int>(slot_B[node - 1]), 3), one_128);
                const __m128i sb_hi = _mm_cmpeq_epi32(_mm_insert_epi32(sb_bot, static_cast<int>(slot_B[node + 1]), 0), one_128);
                const unsigned sb_mask = static_cast<unsigned>(
                    _mm_movemask_ps(_mm_castsi128_ps(sb_lo)) |
                    (_mm_movemask_ps(_mm_castsi128_ps(sb_hi)) << 4));
                const unsigned valid_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(cand_fin_lo) | (_mm256_movemask_pd(cand_fin_hi) << 4));
                unsigned cross_mask = sb_mask & valid_mask;

                if ((imp_mask | tie_mask | cross_mask) != 0) {
                    alignas(32) double cand_arr[8];
                    _mm256_store_pd(cand_arr, cand_lo);
                    _mm256_store_pd(cand_arr + 4, cand_hi);
                    if (tie_mask != 0) [[unlikely]] {
                        unsigned rem = tie_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            if (slot_F[next] != 1u || next != parent_F) {
                                pred_F[next] = static_cast<std::int16_t>(pred_F[next] | 0x4000);
                            }
                        } while (rem != 0);
                    }
                    if (cross_mask != 0) [[unlikely]] {
                        unsigned rem = cross_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            record_crossing(node, next, sp_moves[s], cand_arr[s] + g_B[next]);
                        } while (rem != 0);
                    }
                    if (imp_mask != 0) {
                        unsigned rem = imp_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            const double cand = cand_arr[s];
                            const bool was_vis = (slot_F[next] != 0u);
                            const std::int16_t tie_flag = (was_vis && g_F[next] <= cand * one_plus_tol)
                                ? std::int16_t{0x4000} : std::int16_t{0};
                            g_F[next] = cand;
                            pred_F[next] = static_cast<std::int16_t>(sp_moves[s] | tie_flag);
                            heap_F.push_or_decrease(
                                cand + pot_F(q + sp_dq[s], r + sp_dr[s]),
                                static_cast<std::uint32_t>(next));
                        } while (rem != 0);
                    }
                }
            } else {
                std::int32_t pt[2];
                pt[major_axis] = q;
                pt[minor_axis] = r;
                auto rem = moves_0[pt[0]] & moves_1[pt[1]];
                while (rem != 0) {
                    const auto m = countr_zero_u64(rem);
                    rem &= rem - 1;
                    const std::int32_t next = node + p.deltas[m];
                    const double dest = costs[next];
                    if (!(dest >= 0.0 && dest < kInfinity)) continue;
                    const double step = (cost_mode == 1) ? half_2d[m] * (current + dest) : dest;
                    const double cand = cum_g + step;
                    if (!(cand < kInfinity)) continue;
                    const std::uint32_t sf = slot_F[next];
                    if (sf == 0u) {
                        g_F[next] = cand;
                        pred_F[next] = static_cast<std::int16_t>(m);
                        heap_F.push_or_decrease(
                            cand + pot_F(q + move_dq[m], r + move_dr[m]),
                            static_cast<std::uint32_t>(next));
                    } else {
                        const double old_g = g_F[next];
                        if (cand < old_g) {
                            const std::int16_t tie_flag = (old_g <= cand * one_plus_tol)
                                ? std::int16_t{0x4000} : std::int16_t{0};
                            g_F[next] = cand;
                            pred_F[next] = static_cast<std::int16_t>(m | tie_flag);
                            heap_F.push_or_decrease(
                                cand + pot_F(q + move_dq[m], r + move_dr[m]),
                                static_cast<std::uint32_t>(next));
                        } else if (cand <= old_g * one_plus_tol) {
                            if (sf != 1u || next != parent_F) {
                                pred_F[next] = static_cast<std::int16_t>(pred_F[next] | 0x4000);
                            }
                        }
                    }
                    if (slot_B[next] == 1u) [[unlikely]] {
                        record_crossing(node, next, static_cast<std::int16_t>(m), cand + g_B[next]);
                    }
                }
            }
        } else {
            const auto node = static_cast<std::int32_t>(heap_B.top_node());
            heap_B.pop_settle();
            const double cum_g = g_B[node];
            const double current = costs[node];
            const std::int32_t parent_B = (node == end)
                ? -1
                : (node - p.deltas[pred_B[node] & 0x3FFF]);
            std::int32_t q = 0, r = 0;
            decode_qr(node, q, r);

            if (is_3x3 &&
                static_cast<std::uint32_t>(q - lo_major) < span_major &&
                static_cast<std::uint32_t>(r - lo_minor) < span_minor) {
                const __m256d c_top = _mm256_loadu_pd(costs + node - S - 1);
                const __m256d c_bot = _mm256_loadu_pd(costs + node + S - 2);
                const __m256d c_lo = _mm256_blend_pd(c_top, _mm256_set1_pd(costs[node - 1]), 0x8);
                const __m256d c_hi = _mm256_blend_pd(c_bot, _mm256_set1_pd(costs[node + 1]), 0x1);
                const __m256d valid_lo = _mm256_and_pd(
                    _mm256_cmp_pd(c_lo, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_lo, v_inf, _CMP_LT_OQ));
                const __m256d valid_hi = _mm256_and_pd(
                    _mm256_cmp_pd(c_hi, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_hi, v_inf, _CMP_LT_OQ));

                const __m256d v_cum = _mm256_set1_pd(cum_g);
                const __m256d v_cur = _mm256_set1_pd(current);
                __m256d cand_lo, cand_hi;
                if constexpr (cost_mode == 1) {
                    cand_lo = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_lo, _mm256_add_pd(v_cur, c_lo)));
                    cand_hi = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_hi, _mm256_add_pd(v_cur, c_hi)));
                } else {
                    const __m256d v_cand_const = _mm256_add_pd(v_cum, v_cur);
                    cand_lo = v_cand_const;
                    cand_hi = v_cand_const;
                }
                const __m256d cand_fin_lo = _mm256_and_pd(valid_lo, _mm256_cmp_pd(cand_lo, v_inf, _CMP_LT_OQ));
                const __m256d cand_fin_hi = _mm256_and_pd(valid_hi, _mm256_cmp_pd(cand_hi, v_inf, _CMP_LT_OQ));

                const __m128i s_top = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_B + node - S - 1));
                const __m128i s_bot = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_B + node + S - 2));
                const __m128i s_lo_i = _mm_insert_epi32(s_top, static_cast<int>(slot_B[node - 1]), 3);
                const __m128i s_hi_i = _mm_insert_epi32(s_bot, static_cast<int>(slot_B[node + 1]), 0);
                const __m256i zero_i = _mm256_setzero_si256();
                const __m256i unvis_lo_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_lo_i), zero_i);
                const __m256i unvis_hi_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_hi_i), zero_i);

                const __m256d g_top = _mm256_loadu_pd(g_B + node - S - 1);
                const __m256d g_bot = _mm256_loadu_pd(g_B + node + S - 2);
                const __m256d g_lo = _mm256_blendv_pd(
                    _mm256_blend_pd(g_top, _mm256_set1_pd(g_B[node - 1]), 0x8),
                    v_inf, _mm256_castsi256_pd(unvis_lo_i));
                const __m256d g_hi = _mm256_blendv_pd(
                    _mm256_blend_pd(g_bot, _mm256_set1_pd(g_B[node + 1]), 0x1),
                    v_inf, _mm256_castsi256_pd(unvis_hi_i));

                const __m256d imp_lo = _mm256_and_pd(cand_fin_lo, _mm256_cmp_pd(cand_lo, g_lo, _CMP_LT_OQ));
                const __m256d imp_hi = _mm256_and_pd(cand_fin_hi, _mm256_cmp_pd(cand_hi, g_hi, _CMP_LT_OQ));
                unsigned imp_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(imp_lo) | (_mm256_movemask_pd(imp_hi) << 4));

                const __m256d tie_nonimp_lo = _mm256_andnot_pd(
                    _mm256_or_pd(imp_lo, _mm256_castsi256_pd(unvis_lo_i)),
                    _mm256_and_pd(cand_fin_lo, _mm256_cmp_pd(cand_lo, _mm256_mul_pd(g_lo, v_one_plus_tol), _CMP_LE_OQ)));
                const __m256d tie_nonimp_hi = _mm256_andnot_pd(
                    _mm256_or_pd(imp_hi, _mm256_castsi256_pd(unvis_hi_i)),
                    _mm256_and_pd(cand_fin_hi, _mm256_cmp_pd(cand_hi, _mm256_mul_pd(g_hi, v_one_plus_tol), _CMP_LE_OQ)));
                unsigned tie_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(tie_nonimp_lo) | (_mm256_movemask_pd(tie_nonimp_hi) << 4));

                const __m128i one_128 = _mm_set1_epi32(1);
                const __m128i sf_top = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_F + node - S - 1));
                const __m128i sf_bot = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot_F + node + S - 2));
                const __m128i sf_lo = _mm_cmpeq_epi32(_mm_insert_epi32(sf_top, static_cast<int>(slot_F[node - 1]), 3), one_128);
                const __m128i sf_hi = _mm_cmpeq_epi32(_mm_insert_epi32(sf_bot, static_cast<int>(slot_F[node + 1]), 0), one_128);
                const unsigned sf_mask = static_cast<unsigned>(
                    _mm_movemask_ps(_mm_castsi128_ps(sf_lo)) |
                    (_mm_movemask_ps(_mm_castsi128_ps(sf_hi)) << 4));
                const unsigned valid_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(cand_fin_lo) | (_mm256_movemask_pd(cand_fin_hi) << 4));
                unsigned cross_mask = sf_mask & valid_mask;

                if ((imp_mask | tie_mask | cross_mask) != 0) {
                    alignas(32) double cand_arr[8];
                    _mm256_store_pd(cand_arr, cand_lo);
                    _mm256_store_pd(cand_arr + 4, cand_hi);
                    if (tie_mask != 0) [[unlikely]] {
                        unsigned rem = tie_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            if (slot_B[next] != 1u || next != parent_B) {
                                pred_B[next] = static_cast<std::int16_t>(pred_B[next] | 0x4000);
                            }
                        } while (rem != 0);
                    }
                    if (cross_mask != 0) [[unlikely]] {
                        unsigned rem = cross_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            const std::int16_t fwd_m = static_cast<std::int16_t>(rev_move[sp_moves[s]]);
                            record_crossing(next, node, fwd_m, g_F[next] + cand_arr[s]);
                        } while (rem != 0);
                    }
                    if (imp_mask != 0) {
                        unsigned rem = imp_mask;
                        do {
                            const unsigned s = countr_zero_u32(rem);
                            rem &= rem - 1u;
                            const std::int32_t next = node + sp_deltas[s];
                            const double cand = cand_arr[s];
                            const bool was_vis = (slot_B[next] != 0u);
                            const std::int16_t tie_flag = (was_vis && g_B[next] <= cand * one_plus_tol)
                                ? std::int16_t{0x4000} : std::int16_t{0};
                            g_B[next] = cand;
                            pred_B[next] = static_cast<std::int16_t>(sp_moves[s] | tie_flag);
                            heap_B.push_or_decrease(
                                cand + pot_B(q + sp_dq[s], r + sp_dr[s]),
                                static_cast<std::uint32_t>(next));
                        } while (rem != 0);
                    }
                }
            } else {
                std::int32_t pt[2];
                pt[major_axis] = q;
                pt[minor_axis] = r;
                auto rem = moves_0[pt[0]] & moves_1[pt[1]];
                while (rem != 0) {
                    const auto m = countr_zero_u64(rem);
                    rem &= rem - 1;
                    const std::int32_t next = node + p.deltas[m];
                    const double dest = costs[next];
                    if (!(dest >= 0.0 && dest < kInfinity)) continue;
                    const double step = (cost_mode == 1) ? half_2d[m] * (current + dest) : current;
                    const double cand = cum_g + step;
                    if (!(cand < kInfinity)) continue;
                    const std::uint32_t sb = slot_B[next];
                    if (sb == 0u) {
                        g_B[next] = cand;
                        pred_B[next] = static_cast<std::int16_t>(m);
                        heap_B.push_or_decrease(
                            cand + pot_B(q + move_dq[m], r + move_dr[m]),
                            static_cast<std::uint32_t>(next));
                    } else {
                        const double old_g = g_B[next];
                        if (cand < old_g) {
                            const std::int16_t tie_flag = (old_g <= cand * one_plus_tol)
                                ? std::int16_t{0x4000} : std::int16_t{0};
                            g_B[next] = cand;
                            pred_B[next] = static_cast<std::int16_t>(m | tie_flag);
                            heap_B.push_or_decrease(
                                cand + pot_B(q + move_dq[m], r + move_dr[m]),
                                static_cast<std::uint32_t>(next));
                        } else if (cand <= old_g * one_plus_tol) {
                            if (sb != 1u || next != parent_B) {
                                pred_B[next] = static_cast<std::int16_t>(pred_B[next] | 0x4000);
                            }
                        }
                    }
                    if (slot_F[next] == 1u) [[unlikely]] {
                        record_crossing(next, node, static_cast<std::int16_t>(rev_move[m]), g_F[next] + cand);
                    }
                }
            }
        }
    }
    };
    switch (astar_mode) {
        case 0: run_search_loop(std::integral_constant<int, 0>{}); break;
        case 1: run_search_loop(std::integral_constant<int, 1>{}); break;
        case 2: run_search_loop(std::integral_constant<int, 2>{}); break;
        default: run_search_loop(std::integral_constant<int, 3>{}); break;
    }

    if (best_u < 0 || best_v < 0 || !(best_mu < kInfinity)) {
        return 1;
    }

    // Trace forward half best_u -> ... -> start and check near_tied_F.
    std::vector<std::int32_t> path;
    for (std::int32_t cur = best_u;;) {
        path.push_back(cur);
        if (cur == start) break;
        const std::int16_t pm = pred_F[cur];
        if (pm < 0 || (pm & 0x4000) != 0 || path.size() >= static_cast<std::size_t>(grid_size)) {
            return 1;
        }
        cur -= p.deltas[pm & 0x3FFF];
    }
    std::reverse(path.begin(), path.end());
    const std::size_t fwd_len = path.size();

    // Trace backward half best_v -> ... -> end and check near_tied_B.
    for (std::int32_t cur = best_v;;) {
        path.push_back(cur);
        if (cur == end) break;
        const std::int16_t pm = pred_B[cur];
        if (pm < 0 || (pm & 0x4000) != 0 || path.size() >= static_cast<std::size_t>(grid_size)) {
            return 1;
        }
        cur -= p.deltas[pm & 0x3FFF];
    }

    // Mark vertices of P in slot_F (bit 31 unused because grid_size <= max_size < 2^30)
    // and verify every near-optimal crossing edge lies consecutively on P.
    for (std::size_t i = 0; i < path.size(); ++i) {
        slot_F[path[i]] = 0x80000000u | static_cast<std::uint32_t>(i);
    }
    const double cross_thresh = best_mu * one_plus_tol;
    for (const auto& c : near_crossings) {
        if (c.cost <= cross_thresh) {
            const std::uint32_t pu = slot_F[c.u];
            const std::uint32_t pv = slot_F[c.v];
            if ((pu & 0x80000000u) == 0 || (pv & 0x80000000u) == 0 ||
                (pv & 0x7FFFFFFFu) != (pu & 0x7FFFFFFFu) + 1u) {
                return 1;
            }
        }
    }

    // Recompute final scalar double path cost left-to-right along P.
    double total_cost = 0.0;
    if constexpr (cost_mode == 0) {
        total_cost = costs[path[0]];
        for (std::size_t i = 1; i < path.size(); ++i) {
            total_cost += costs[path[i]];
        }
    } else {
        for (std::size_t i = 1; i < fwd_len; ++i) {
            const std::int16_t m = pred_F[path[i]] & 0x3FFF;
            total_cost += half_2d[m] * (costs[path[i - 1]] + costs[path[i]]);
        }
        total_cost += half_2d[best_move] * (costs[best_u] + costs[best_v]);
        for (std::size_t i = fwd_len + 1; i < path.size(); ++i) {
            const std::int16_t m_b = pred_B[path[i - 1]] & 0x3FFF;
            total_cost += half_2d[m_b] * (costs[path[i - 1]] + costs[path[i]]);
        }
    }

    *p.bidir_path = std::move(path);
    *p.bidir_cost = total_cost;
    *p.last_end = end;
    return 0;
}

template<int cost_mode, bool path_only>
int run_lazy_2d_avx2_impl(const GraphPaths2DParams& p) {
    const std::int32_t grid_size = p.grid_size;
    if (grid_size <= 0
        || static_cast<std::uint64_t>(grid_size) > (std::numeric_limits<std::uint32_t>::max)()) {
        return 1;
    }
    if ((!path_only && p.pending && !p.pending->empty()) || p.max_visits <= 0 || p.start_count == 0) {
        return 1;
    }

    const double* SLIMCV_RESTRICT costs = p.costs;
    const bool start_cost = (cost_mode == 0) || p.include_start_cost;
    for (std::size_t i = 0; i < p.start_count; ++i) {
        const double initial = costs[p.starts[i]];
        if (!(initial == initial)) {
            return p.reject_nan ? 2 : 1;
        }
        if (!(initial >= 0.0 && initial < kInfinity)) {
            return 1;
        }
    }
    if (p.start_count > 1 && !start_cost) {
        return 1;
    }

    const std::size_t mc = p.move_count;
    double half_2d[8]{};
    if constexpr (cost_mode == 1) {
        for (std::size_t m = 0; m < mc; ++m) {
            const double half = p.half_lengths[m];
            if (!(half >= 0.0 && half < kInfinity)) return 1;
            half_2d[m] = half;
        }
    }

    if constexpr (path_only && (cost_mode == 0 || cost_mode == 1)) {
        if (p.start_count == 1 && p.end_count == 1 && p.end_axis < 0 &&
            p.max_visits >= grid_size && p.step_cost >= kMaxFinite &&
            p.bidir_path != nullptr && p.bidir_cost != nullptr &&
            grid_size >= 128 && p.shape[0] >= 3 && p.shape[1] >= 3 && p.major_stride >= 3) {
            const int bidir_res = run_bidir_2d_avx2<cost_mode>(p);
            if (bidir_res >= 0) return bidir_res;
            // bidir_res == -1 falls through to forward IndexedHeap8; note p.slot_buf
            // has not been touched before bidir_res == -1.
        }
    }

    auto& tls = lazy_avx2_tls();
    std::vector<std::uint32_t> local_slot;
    std::uint32_t* SLIMCV_RESTRICT slot = p.slot_buf;
    double* SLIMCV_RESTRICT tentative = p.tentative;
    std::int16_t* SLIMCV_RESTRICT pred_buf = p.pred_buf;
    if constexpr (!path_only) {
        std::fill_n(tentative, grid_size, kInfinity);
        std::fill_n(pred_buf, grid_size, std::int16_t{-2});
        const std::size_t slot_bytes = static_cast<std::size_t>(grid_size) * sizeof(std::uint32_t);
        if (slot_bytes <= kMaxTlsScratchBytes) {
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
    IndexedHeap8<Avx2Select8NoNan> heap;
    heap.init(init_cap, use_tls_heap ? tls.keys : local_keys,
              use_tls_heap ? tls.nodes : local_nodes, slot);

    std::vector<std::uint8_t> targets;
    if constexpr (!path_only) {
        if (p.use_ends && p.end_count > 8) {
            targets.resize(static_cast<std::size_t>(grid_size), 0);
            for (std::size_t i = 0; i < p.end_count; ++i) targets[p.ends[i]] = 1;
        }
    }

    for (std::size_t i = 0; i < p.start_count; ++i) {
        const auto node = p.starts[i];
        if (slot[node] != 0u) return 1;
        pred_buf[node] = -1;
        const double value = start_cost ? costs[node] : 0.0;
        tentative[node] = value;
        heap.push_or_decrease(value, static_cast<std::uint32_t>(node));
    }

    const double step_limit = (p.step_cost < kMaxFinite) ? p.step_cost : kMaxFinite;
    const std::int32_t single_end = (path_only && p.end_axis < 0 && p.end_count > 0) ? p.ends[0] : -1;
    const std::int32_t end_extent = path_only && p.end_axis >= 0 ? p.shape[p.end_axis] - 1 : 0;
    std::size_t found = 0;
    std::int32_t found_last_end = -1;
    std::ptrdiff_t iteration = 0;

    const unsigned minor_axis = p.minor_axis;
    const unsigned major_axis = p.major_axis;
    const std::int32_t major_stride = p.major_stride;
    const std::uint32_t major_recip = p.major_recip;
    const unsigned major_shift = p.major_shift;
    const std::int32_t lo_major = p.lo_major;
    const std::int32_t hi_major = p.hi_major;
    const std::int32_t lo_minor = p.lo_minor;
    const std::int32_t hi_minor = p.hi_minor;
    const std::uint32_t span_major = (hi_major > lo_major) ? static_cast<std::uint32_t>(hi_major - lo_major) : 0u;
    const std::uint32_t span_minor = (hi_minor > lo_minor) ? static_cast<std::uint32_t>(hi_minor - lo_minor) : 0u;
    const std::uint64_t* SLIMCV_RESTRICT moves_0 = p.moves_0;
    const std::uint64_t* SLIMCV_RESTRICT moves_1 = p.moves_1;
    const bool reject_nan = p.reject_nan;

    std::int16_t sp_moves[8]{};
    const bool is_3x3 = (mc == 8) && map_3x3_deltas(p.deltas, major_stride, sp_moves);
    const std::int32_t S = major_stride;
    const std::int32_t sp_deltas[8]{-S - 1, -S, -S + 1, -1, +1, S - 1, S, S + 1};
    double sp_half[8]{};
    if constexpr (cost_mode == 1) {
        if (is_3x3) {
            for (int s = 0; s < 8; ++s) sp_half[s] = half_2d[sp_moves[s]];
        }
    }
    const __m256d v_sp_half_lo = _mm256_loadu_pd(sp_half);
    const __m256d v_sp_half_hi = _mm256_loadu_pd(sp_half + 4);
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_step_limit = _mm256_set1_pd(step_limit);
    const __m256d v_inf = _mm256_set1_pd(kInfinity);
    const __m256d v_abs_mask = _mm256_set1_pd(-0.0);

    while (iteration < p.max_visits && !heap.empty()) {
        const double cumulative = heap.top_key();
        const auto node = static_cast<std::int32_t>(heap.top_node());
        heap.pop_settle();
        if (heap.top_key() == cumulative) [[unlikely]] {
            return 1;
        }

        ++iteration;
        if constexpr (path_only) {
            if (p.end_axis < 0 && node == single_end) {
                found_last_end = node;
                break;
            }
        } else if (p.use_ends) {
            const bool reached = targets.empty()
                ? std::find(p.ends, p.ends + p.end_count, node) != (p.ends + p.end_count)
                : targets[node] != 0;
            if (reached) {
                ++found;
                found_last_end = node;
            }
            if ((found && !p.all_ends) || found == p.end_count) break;
        }

        std::int32_t q = 0, r = 0;
        if (major_recip == 1u) {
            q = node >> major_shift;
            r = node & (major_stride - 1);
        } else {
            q = static_cast<std::int32_t>((static_cast<std::uint64_t>(node) * major_recip) >> major_shift);
            r = node - q * major_stride;
        }
        if constexpr (path_only) {
            if (p.end_axis >= 0) {
                const std::int32_t end_coord = (p.end_axis == static_cast<int>(major_axis)) ? q : r;
                if (end_coord == end_extent) {
                    found_last_end = node;
                    break;
                }
            }
        }

        const double current = costs[node];
        if (static_cast<std::uint32_t>(q - lo_major) < span_major &&
            static_cast<std::uint32_t>(r - lo_minor) < span_minor) {
            if (is_3x3) {
                const __m256d c_top = _mm256_loadu_pd(costs + node - S - 1);
                const __m256d c_bot = _mm256_loadu_pd(costs + node + S - 2);
                const __m256d c_lo = _mm256_blend_pd(c_top, _mm256_set1_pd(costs[node - 1]), 0x8);
                const __m256d c_hi = _mm256_blend_pd(c_bot, _mm256_set1_pd(costs[node + 1]), 0x1);
                if (reject_nan) {
                    const unsigned nan_lo = static_cast<unsigned>(
                        _mm256_movemask_pd(_mm256_cmp_pd(c_lo, c_lo, _CMP_UNORD_Q)));
                    const unsigned nan_hi = static_cast<unsigned>(
                        _mm256_movemask_pd(_mm256_cmp_pd(c_hi, c_hi, _CMP_UNORD_Q)));
                    if ((nan_lo | nan_hi) != 0) [[unlikely]] return 2;
                }
                const __m256d valid_lo = _mm256_and_pd(
                    _mm256_cmp_pd(c_lo, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_lo, v_step_limit, _CMP_LE_OQ));
                const __m256d valid_hi = _mm256_and_pd(
                    _mm256_cmp_pd(c_hi, v_zero, _CMP_GE_OQ),
                    _mm256_cmp_pd(c_hi, v_step_limit, _CMP_LE_OQ));

                const __m256d v_cum = _mm256_set1_pd(cumulative);
                __m256d cand_lo, cand_hi;
                if constexpr (cost_mode == 1) {
                    const __m256d v_cur = _mm256_set1_pd(current);
                    cand_lo = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_lo, _mm256_add_pd(v_cur, c_lo)));
                    cand_hi = _mm256_add_pd(v_cum, _mm256_mul_pd(v_sp_half_hi, _mm256_add_pd(v_cur, c_hi)));
                } else if constexpr (cost_mode == 2) {
                    const __m256d v_cur = _mm256_set1_pd(current);
                    cand_lo = _mm256_add_pd(v_cum, _mm256_andnot_pd(v_abs_mask, _mm256_sub_pd(v_cur, c_lo)));
                    cand_hi = _mm256_add_pd(v_cum, _mm256_andnot_pd(v_abs_mask, _mm256_sub_pd(v_cur, c_hi)));
                } else {
                    cand_lo = _mm256_add_pd(v_cum, c_lo);
                    cand_hi = _mm256_add_pd(v_cum, c_hi);
                }

                const __m256d t_top = _mm256_loadu_pd(tentative + node - S - 1);
                const __m256d t_bot = _mm256_loadu_pd(tentative + node + S - 2);
                __m256d t_lo = _mm256_blend_pd(t_top, _mm256_set1_pd(tentative[node - 1]), 0x8);
                __m256d t_hi = _mm256_blend_pd(t_bot, _mm256_set1_pd(tentative[node + 1]), 0x1);
                if constexpr (path_only) {
                    const __m128i s_top = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot + node - S - 1));
                    const __m128i s_bot = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot + node + S - 2));
                    const __m128i s_lo_i = _mm_insert_epi32(s_top, static_cast<int>(slot[node - 1]), 3);
                    const __m128i s_hi_i = _mm_insert_epi32(s_bot, static_cast<int>(slot[node + 1]), 0);
                    const __m256i zero_i = _mm256_setzero_si256();
                    const __m256i unvis_lo_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_lo_i), zero_i);
                    const __m256i unvis_hi_i = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(s_hi_i), zero_i);
                    t_lo = _mm256_blendv_pd(t_lo, v_inf, _mm256_castsi256_pd(unvis_lo_i));
                    t_hi = _mm256_blendv_pd(t_hi, v_inf, _mm256_castsi256_pd(unvis_hi_i));
                }

                const __m256d tie_lo = _mm256_and_pd(
                    valid_lo,
                    _mm256_and_pd(_mm256_cmp_pd(cand_lo, t_lo, _CMP_EQ_OQ),
                                  _mm256_cmp_pd(cand_lo, v_inf, _CMP_LT_OQ)));
                const __m256d tie_hi = _mm256_and_pd(
                    valid_hi,
                    _mm256_and_pd(_mm256_cmp_pd(cand_hi, t_hi, _CMP_EQ_OQ),
                                  _mm256_cmp_pd(cand_hi, v_inf, _CMP_LT_OQ)));
                unsigned tie_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(tie_lo) | (_mm256_movemask_pd(tie_hi) << 4));
                if (tie_mask != 0) [[unlikely]] {
                    do {
                        const unsigned s = countr_zero_u32(tie_mask);
                        tie_mask &= tie_mask - 1u;
                        if (slot[node + sp_deltas[s]] != 1u) return 1;
                    } while (tie_mask != 0);
                }

                const __m256d imp_lo = _mm256_and_pd(valid_lo, _mm256_cmp_pd(cand_lo, t_lo, _CMP_LT_OQ));
                const __m256d imp_hi = _mm256_and_pd(valid_hi, _mm256_cmp_pd(cand_hi, t_hi, _CMP_LT_OQ));
                unsigned imp_mask = static_cast<unsigned>(
                    _mm256_movemask_pd(imp_lo) | (_mm256_movemask_pd(imp_hi) << 4));
                if (imp_mask != 0) {
                    alignas(32) double cand_arr[8];
                    _mm256_store_pd(cand_arr, cand_lo);
                    _mm256_store_pd(cand_arr + 4, cand_hi);
                    do {
                        const unsigned s = countr_zero_u32(imp_mask);
                        imp_mask &= imp_mask - 1u;
                        const std::int32_t next = node + sp_deltas[s];
                        const double cand = cand_arr[s];
                        tentative[next] = cand;
                        pred_buf[next] = sp_moves[s];
                        heap.push_or_decrease(cand, static_cast<std::uint32_t>(next));
                    } while (imp_mask != 0);
                }
            } else {
                for (std::size_t m = 0; m < mc; ++m) {
                    const int res = relax_indexed_move_avx2<cost_mode, path_only>(
                        m, node, p.deltas[m], half_2d[m], current, cumulative, step_limit,
                        reject_nan, costs, slot, tentative, pred_buf, heap);
                    if (res != 0) return res;
                }
            }
        } else {
            std::int32_t point[2];
            point[major_axis] = q;
            point[minor_axis] = r;
            auto rem = moves_0[point[0]] & moves_1[point[1]];
            while (rem != 0) {
                const auto m = countr_zero_u64(rem);
                rem &= rem - 1;
                const int res = relax_indexed_move_avx2<cost_mode, path_only>(
                    m, node, p.deltas[m], half_2d[m], current, cumulative, step_limit,
                    reject_nan, costs, slot, tentative, pred_buf, heap);
                if (res != 0) return res;
            }
        }
    }

    if constexpr (!path_only) {
        bool had_pending = false;
        if (!heap.empty()) {
            if (p.track_pending && p.pending) {
                return 1;
            }
            for (std::size_t idx = 7; idx < heap.end(); ++idx) {
                const auto u = static_cast<std::int32_t>(heap.node_at(idx));
                tentative[u] = kInfinity;
            }
            had_pending = true;
        }
        if (p.stopped_early) *p.stopped_early = had_pending;
    }
    *p.last_end = found_last_end;
    return 0;
}

template<int cost_mode>
int run_lazy_2d_avx2(const GraphPaths2DParams& p) {
    return p.path_only
        ? run_lazy_2d_avx2_impl<cost_mode, true>(p)
        : run_lazy_2d_avx2_impl<cost_mode, false>(p);
}

template<int cost_mode>
bool run_2d_avx2(const GraphPaths2DParams& p) {
    const std::int32_t grid_size = p.grid_size;
    const bool path_only = p.path_only;
    const double* costs = p.costs;
    if (p.reject_nan) {
        for (std::size_t i = 0; i < p.start_count; ++i) {
            const double c = costs[p.starts[i]];
            if (!(c == c)) return false;
        }
    }

    std::vector<std::uint64_t> owned_settled;
    std::uint64_t* settled_words = p.settled_words;
    double* tentative = p.tentative;
    std::int16_t* pred_buf = p.pred_buf;
    if (!path_only) {
        std::fill_n(tentative, grid_size, kInfinity);
        std::fill_n(pred_buf, grid_size, std::int16_t{-2});
        const std::size_t words = (static_cast<std::size_t>(grid_size) + 63) / 64;
        owned_settled.assign(words, 0);
        settled_words = owned_settled.data();
    }

    const auto is_settled = [settled_words](std::int32_t node) {
        return ((settled_words[static_cast<std::size_t>(node) >> 6] >> (node & 63)) & 1u) != 0;
    };
    const auto set_settled = [settled_words](std::int32_t node) {
        settled_words[static_cast<std::size_t>(node) >> 6] |= (std::uint64_t{1} << (node & 63));
    };

    TournamentTree<Avx2Select8> queue(grid_size, path_only ? p.slot_buf : nullptr);
    if (!path_only && p.pending && !p.pending->empty()) {
        queue.reset_slots(p.reject_nan ? std::vector<std::int32_t>(*p.pending)
                                       : std::move(*p.pending));
    }

    std::vector<std::uint8_t> targets;
    if (!path_only && p.use_ends && p.end_count > 8) {
        targets.resize(static_cast<std::size_t>(grid_size), 0);
        for (std::size_t i = 0; i < p.end_count; ++i) targets[p.ends[i]] = 1;
    }

    const bool start_cost = (cost_mode == 0) || p.include_start_cost;
    for (std::size_t i = 0; i < p.start_count; ++i) {
        const auto node = p.starts[i];
        pred_buf[node] = -1;
        const auto initial = costs[node];
        if (!(initial == initial)) {
            if (p.reject_nan) return false;
            continue;
        }
        const auto value = start_cost ? initial : 0.0;
        queue.push_replace(value, node);
        tentative[node] = value;
    }

    const double step_limit = (p.step_cost < kMaxFinite) ? p.step_cost : kMaxFinite;
    const std::int32_t single_end = (path_only && p.end_axis < 0 && p.end_count > 0) ? p.ends[0] : -1;
    const std::int32_t end_extent = path_only && p.end_axis >= 0 ? p.shape[p.end_axis] - 1 : 0;
    std::size_t found = 0;
    *p.last_end = -1;

    const std::size_t mc = p.move_count;
    std::int32_t deltas[8]{};
    double half_2d[8]{};
    for (std::size_t m = 0; m < mc; ++m) {
        deltas[m] = p.deltas[m];
        if constexpr (cost_mode == 1) {
            half_2d[m] = p.half_lengths[m];
        }
    }
    const unsigned minor_axis = p.minor_axis;
    const unsigned major_axis = p.major_axis;
    const std::int32_t major_stride = p.major_stride;
    const std::uint32_t major_recip = p.major_recip;
    const unsigned major_shift = p.major_shift;
    const std::int32_t lo_major = p.lo_major;
    const std::int32_t hi_major = p.hi_major;
    const std::int32_t lo_minor = p.lo_minor;
    const std::int32_t hi_minor = p.hi_minor;
    const std::uint64_t* moves_0 = p.moves_0;
    const std::uint64_t* moves_1 = p.moves_1;
    const bool reject_nan = p.reject_nan;

    for (std::ptrdiff_t iteration = 0; iteration < p.max_visits && !queue.empty(); ++iteration) {
        const auto popped = queue.pop();
        const std::int32_t node = popped.first;
        const double cumulative = popped.second;
        if (node < 0) continue;
        if (path_only) {
            if (cumulative == kInfinity) continue;
            set_settled(node);
            if (p.end_axis < 0 && node == single_end) {
                *p.last_end = node;
                break;
            }
        } else {
            tentative[node] = cumulative;
            if (cumulative != kInfinity) set_settled(node);
            if (p.use_ends) {
                const bool reached = targets.empty()
                    ? std::find(p.ends, p.ends + p.end_count, node) != (p.ends + p.end_count)
                    : targets[node] != 0;
                if (reached) {
                    ++found;
                    *p.last_end = node;
                }
                if ((found && !p.all_ends) || found == p.end_count) break;
            }
            if (cumulative == kInfinity) continue;
        }

        const std::int32_t q = static_cast<std::int32_t>(
            (static_cast<std::uint64_t>(node) * major_recip) >> major_shift);
        const std::int32_t r = node - q * major_stride;
        if (path_only && p.end_axis >= 0) {
            const std::int32_t end_coord = (p.end_axis == static_cast<int>(major_axis)) ? q : r;
            if (end_coord == end_extent) {
                *p.last_end = node;
                break;
            }
        }

        const double current = costs[node];
        const auto relax = [&](std::size_t m) -> bool {
            const std::int32_t next = node + deltas[m];
            if (is_settled(next)) return true;
            const double destination = costs[next];
            if (!(destination >= 0.0 && destination <= step_limit)) {
                if (reject_nan && !(destination == destination)) return false;
                return true;
            }
            double step = destination;
            if constexpr (cost_mode == 1) {
                step = half_2d[m] * (current + destination);
            } else if constexpr (cost_mode == 2) {
                step = abs_branchless(current - destination);
            }
            const double candidate = cumulative + step;
            if (candidate < tentative[next]) {
                tentative[next] = candidate;
                pred_buf[next] = static_cast<std::int16_t>(m);
                queue.push_tentative(candidate, next);
            }
            return true;
        };

        if (q >= lo_major && q < hi_major && r >= lo_minor && r < hi_minor) {
            for (std::size_t m = 0; m < mc; ++m) {
                if (!relax(m)) return false;
            }
        } else {
            std::int32_t point[2];
            point[major_axis] = q;
            point[minor_axis] = r;
            auto rem = moves_0[point[0]] & moves_1[point[1]];
            while (rem != 0) {
                const auto m = countr_zero_u64(rem);
                rem &= rem - 1;
                if (!relax(m)) return false;
            }
        }
    }

    if (!path_only) {
        for (const auto node : queue.nodes()) {
            if (node >= 0 && !is_settled(node)) {
                tentative[node] = kInfinity;
            }
        }
        if (p.pending) *p.pending = queue.remaining_slots();
        if (p.stopped_early) *p.stopped_early = false;
    }
    return true;
}

template<class CsIdx>
SLIMCV_FORCEINLINE void store_4_indices_avx2(CsIdx* dst, const __m128i n_vec) {
    if constexpr (sizeof(CsIdx) == 4) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), n_vec);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_cvtepi32_epi64(n_vec));
    }
}

template<class CsIdx>
SLIMCV_FORCEINLINE void store_8_indices_avx2(CsIdx* dst, const __m256i n_vec) {
    if constexpr (sizeof(CsIdx) == 4) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), n_vec);
    } else {
        const __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(n_vec));
        const __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(n_vec, 1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4), hi);
    }
}

SLIMCV_FORCEINLINE void transpose_4x4_f32_regs(
    __m128& r0, __m128& r1, __m128& r2, __m128& r3) {
    const __m128 t0 = _mm_unpacklo_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3);
    const __m128 t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t3 = _mm_unpackhi_ps(r2, r3);
    r0 = _mm_movelh_ps(t0, t2);
    r1 = _mm_movehl_ps(t2, t0);
    r2 = _mm_movelh_ps(t1, t3);
    r3 = _mm_movehl_ps(t3, t1);
}

SLIMCV_FORCEINLINE void transpose_4x4_f64_regs(
    const __m256d r0, const __m256d r1, const __m256d r2, const __m256d r3,
    double* dst0, double* dst1, double* dst2, double* dst3) {
    const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    _mm256_storeu_pd(dst0, _mm256_permute2f128_pd(t0, t2, 0x20));
    _mm256_storeu_pd(dst1, _mm256_permute2f128_pd(t1, t3, 0x20));
    _mm256_storeu_pd(dst2, _mm256_permute2f128_pd(t0, t2, 0x31));
    _mm256_storeu_pd(dst3, _mm256_permute2f128_pd(t1, t3, 0x31));
}

SLIMCV_FORCEINLINE void transpose_4x4_f64(
    const double* src0, const double* src1, const double* src2, const double* src3,
    double* dst0, double* dst1, double* dst2, double* dst3) {
    transpose_4x4_f64_regs(
        _mm256_loadu_pd(src0), _mm256_loadu_pd(src1),
        _mm256_loadu_pd(src2), _mm256_loadu_pd(src3),
        dst0, dst1, dst2, dst3);
}

template<class CsIdx>
void pixel_fill_interior_4_f32_impl(
    std::int32_t node, std::int32_t span, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const float* SLIMCV_RESTRICT image,
    std::int64_t output, std::ptrdiff_t* SLIMCV_RESTRICT nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const double l0 = lengths[0], l1 = lengths[1], l2 = lengths[2], l3 = lengths[3];
    const __m128i d_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(deltas));
    const __m128i ones = _mm_set1_epi32(1);
    const __m256d len_vec = _mm256_loadu_pd(lengths);
    const __m128 abs_mask = _mm_set1_ps(-0.0f);
    std::int32_t k = 0;
    for (; k + 4 <= span; k += 4, node += 4, output += 16) {
        nodes[node + 0] = static_cast<std::ptrdiff_t>(node + 0);
        nodes[node + 1] = static_cast<std::ptrdiff_t>(node + 1);
        nodes[node + 2] = static_cast<std::ptrdiff_t>(node + 2);
        nodes[node + 3] = static_cast<std::ptrdiff_t>(node + 3);
        const __m128i n0 = _mm_add_epi32(_mm_set1_epi32(node), d_vec);
        const __m128i n1 = _mm_add_epi32(n0, ones);
        const __m128i n2 = _mm_add_epi32(n1, ones);
        const __m128i n3 = _mm_add_epi32(n2, ones);
        store_4_indices_avx2(indices + output + 0, n0);
        store_4_indices_avx2(indices + output + 4, n1);
        store_4_indices_avx2(indices + output + 8, n2);
        store_4_indices_avx2(indices + output + 12, n3);

        const __m128 c = _mm_loadu_ps(image + node);
        __m128 r0 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d0)));
        __m128 r1 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d1)));
        __m128 r2 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d2)));
        __m128 r3 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d3)));
        transpose_4x4_f32_regs(r0, r1, r2, r3);
        _mm256_storeu_pd(data + output + 0, _mm256_mul_pd(_mm256_cvtps_pd(r0), len_vec));
        _mm256_storeu_pd(data + output + 4, _mm256_mul_pd(_mm256_cvtps_pd(r1), len_vec));
        _mm256_storeu_pd(data + output + 8, _mm256_mul_pd(_mm256_cvtps_pd(r2), len_vec));
        _mm256_storeu_pd(data + output + 12, _mm256_mul_pd(_mm256_cvtps_pd(r3), len_vec));
    }
    for (; k < span; ++k, ++node, output += 4) {
        nodes[node] = static_cast<std::ptrdiff_t>(node);
        const std::int32_t n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
        indices[output + 0] = static_cast<CsIdx>(n0);
        indices[output + 1] = static_cast<CsIdx>(n1);
        indices[output + 2] = static_cast<CsIdx>(n2);
        indices[output + 3] = static_cast<CsIdx>(n3);
        const float center = image[node];
        data[output + 0] = static_cast<double>(std::abs(float(center - image[n0]))) * l0;
        data[output + 1] = static_cast<double>(std::abs(float(center - image[n1]))) * l1;
        data[output + 2] = static_cast<double>(std::abs(float(center - image[n2]))) * l2;
        data[output + 3] = static_cast<double>(std::abs(float(center - image[n3]))) * l3;
    }
}

template<class CsIdx>
void pixel_fill_interior_4_f64_impl(
    std::int32_t node, std::int32_t span, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const double* SLIMCV_RESTRICT image,
    std::int64_t output, std::ptrdiff_t* SLIMCV_RESTRICT nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const double l0 = lengths[0], l1 = lengths[1], l2 = lengths[2], l3 = lengths[3];
    const __m128i d_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(deltas));
    const __m128i ones = _mm_set1_epi32(1);
    const __m256d vl0 = _mm256_set1_pd(l0);
    const __m256d vl1 = _mm256_set1_pd(l1);
    const __m256d vl2 = _mm256_set1_pd(l2);
    const __m256d vl3 = _mm256_set1_pd(l3);
    const __m256d abs_mask = _mm256_set1_pd(-0.0);
    std::int32_t k = 0;
    for (; k + 4 <= span; k += 4, node += 4, output += 16) {
        nodes[node + 0] = static_cast<std::ptrdiff_t>(node + 0);
        nodes[node + 1] = static_cast<std::ptrdiff_t>(node + 1);
        nodes[node + 2] = static_cast<std::ptrdiff_t>(node + 2);
        nodes[node + 3] = static_cast<std::ptrdiff_t>(node + 3);
        const __m128i n0 = _mm_add_epi32(_mm_set1_epi32(node), d_vec);
        const __m128i n1 = _mm_add_epi32(n0, ones);
        const __m128i n2 = _mm_add_epi32(n1, ones);
        const __m128i n3 = _mm_add_epi32(n2, ones);
        store_4_indices_avx2(indices + output + 0, n0);
        store_4_indices_avx2(indices + output + 4, n1);
        store_4_indices_avx2(indices + output + 8, n2);
        store_4_indices_avx2(indices + output + 12, n3);

        const __m256d c = _mm256_loadu_pd(image + node);
        const __m256d w0 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d0))), vl0);
        const __m256d w1 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d1))), vl1);
        const __m256d w2 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d2))), vl2);
        const __m256d w3 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d3))), vl3);
        transpose_4x4_f64_regs(
            w0, w1, w2, w3,
            data + output + 0, data + output + 4, data + output + 8, data + output + 12);
    }
    for (; k < span; ++k, ++node, output += 4) {
        nodes[node] = static_cast<std::ptrdiff_t>(node);
        const std::int32_t n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
        indices[output + 0] = static_cast<CsIdx>(n0);
        indices[output + 1] = static_cast<CsIdx>(n1);
        indices[output + 2] = static_cast<CsIdx>(n2);
        indices[output + 3] = static_cast<CsIdx>(n3);
        const double center = image[node];
        data[output + 0] = abs_branchless(center - image[n0]) * l0;
        data[output + 1] = abs_branchless(center - image[n1]) * l1;
        data[output + 2] = abs_branchless(center - image[n2]) * l2;
        data[output + 3] = abs_branchless(center - image[n3]) * l3;
    }
}

template<class CsIdx>
void pixel_fill_interior_8_f32_impl(
    std::int32_t node, std::int32_t span, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const float* SLIMCV_RESTRICT image,
    std::int64_t output, std::ptrdiff_t* SLIMCV_RESTRICT nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const std::int32_t d4 = deltas[4], d5 = deltas[5], d6 = deltas[6], d7 = deltas[7];
    const double l0 = lengths[0], l1 = lengths[1], l2 = lengths[2], l3 = lengths[3];
    const double l4 = lengths[4], l5 = lengths[5], l6 = lengths[6], l7 = lengths[7];
    const __m256i d_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(deltas));
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256d len_lo = _mm256_loadu_pd(lengths);
    const __m256d len_hi = _mm256_loadu_pd(lengths + 4);
    const __m128 abs_mask = _mm_set1_ps(-0.0f);
    std::int32_t k = 0;
    for (; k + 4 <= span; k += 4, node += 4, output += 32) {
        nodes[node + 0] = static_cast<std::ptrdiff_t>(node + 0);
        nodes[node + 1] = static_cast<std::ptrdiff_t>(node + 1);
        nodes[node + 2] = static_cast<std::ptrdiff_t>(node + 2);
        nodes[node + 3] = static_cast<std::ptrdiff_t>(node + 3);
        const __m256i n0 = _mm256_add_epi32(_mm256_set1_epi32(node), d_vec);
        const __m256i n1 = _mm256_add_epi32(n0, ones);
        const __m256i n2 = _mm256_add_epi32(n1, ones);
        const __m256i n3 = _mm256_add_epi32(n2, ones);
        store_8_indices_avx2(indices + output + 0, n0);
        store_8_indices_avx2(indices + output + 8, n1);
        store_8_indices_avx2(indices + output + 16, n2);
        store_8_indices_avx2(indices + output + 24, n3);

        const __m128 c = _mm_loadu_ps(image + node);
        __m128 r0 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d0)));
        __m128 r1 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d1)));
        __m128 r2 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d2)));
        __m128 r3 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d3)));
        transpose_4x4_f32_regs(r0, r1, r2, r3);
        _mm256_storeu_pd(data + output + 0, _mm256_mul_pd(_mm256_cvtps_pd(r0), len_lo));
        _mm256_storeu_pd(data + output + 8, _mm256_mul_pd(_mm256_cvtps_pd(r1), len_lo));
        _mm256_storeu_pd(data + output + 16, _mm256_mul_pd(_mm256_cvtps_pd(r2), len_lo));
        _mm256_storeu_pd(data + output + 24, _mm256_mul_pd(_mm256_cvtps_pd(r3), len_lo));

        __m128 r4 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d4)));
        __m128 r5 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d5)));
        __m128 r6 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d6)));
        __m128 r7 = _mm_andnot_ps(abs_mask, _mm_sub_ps(c, _mm_loadu_ps(image + node + d7)));
        transpose_4x4_f32_regs(r4, r5, r6, r7);
        _mm256_storeu_pd(data + output + 4, _mm256_mul_pd(_mm256_cvtps_pd(r4), len_hi));
        _mm256_storeu_pd(data + output + 12, _mm256_mul_pd(_mm256_cvtps_pd(r5), len_hi));
        _mm256_storeu_pd(data + output + 20, _mm256_mul_pd(_mm256_cvtps_pd(r6), len_hi));
        _mm256_storeu_pd(data + output + 28, _mm256_mul_pd(_mm256_cvtps_pd(r7), len_hi));
    }
    for (; k < span; ++k, ++node, output += 8) {
        nodes[node] = static_cast<std::ptrdiff_t>(node);
        const std::int32_t n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
        const std::int32_t n4 = node + d4, n5 = node + d5, n6 = node + d6, n7 = node + d7;
        indices[output + 0] = static_cast<CsIdx>(n0);
        indices[output + 1] = static_cast<CsIdx>(n1);
        indices[output + 2] = static_cast<CsIdx>(n2);
        indices[output + 3] = static_cast<CsIdx>(n3);
        indices[output + 4] = static_cast<CsIdx>(n4);
        indices[output + 5] = static_cast<CsIdx>(n5);
        indices[output + 6] = static_cast<CsIdx>(n6);
        indices[output + 7] = static_cast<CsIdx>(n7);
        const float center = image[node];
        data[output + 0] = static_cast<double>(std::abs(float(center - image[n0]))) * l0;
        data[output + 1] = static_cast<double>(std::abs(float(center - image[n1]))) * l1;
        data[output + 2] = static_cast<double>(std::abs(float(center - image[n2]))) * l2;
        data[output + 3] = static_cast<double>(std::abs(float(center - image[n3]))) * l3;
        data[output + 4] = static_cast<double>(std::abs(float(center - image[n4]))) * l4;
        data[output + 5] = static_cast<double>(std::abs(float(center - image[n5]))) * l5;
        data[output + 6] = static_cast<double>(std::abs(float(center - image[n6]))) * l6;
        data[output + 7] = static_cast<double>(std::abs(float(center - image[n7]))) * l7;
    }
}

template<class CsIdx>
void pixel_fill_interior_8_f64_impl(
    std::int32_t node, std::int32_t span, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const double* SLIMCV_RESTRICT image,
    std::int64_t output, std::ptrdiff_t* SLIMCV_RESTRICT nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const std::int32_t d4 = deltas[4], d5 = deltas[5], d6 = deltas[6], d7 = deltas[7];
    const double l0 = lengths[0], l1 = lengths[1], l2 = lengths[2], l3 = lengths[3];
    const double l4 = lengths[4], l5 = lengths[5], l6 = lengths[6], l7 = lengths[7];
    const __m256i d_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(deltas));
    const __m256i ones = _mm256_set1_epi32(1);
    const __m256d vl0 = _mm256_set1_pd(l0), vl1 = _mm256_set1_pd(l1);
    const __m256d vl2 = _mm256_set1_pd(l2), vl3 = _mm256_set1_pd(l3);
    const __m256d vl4 = _mm256_set1_pd(l4), vl5 = _mm256_set1_pd(l5);
    const __m256d vl6 = _mm256_set1_pd(l6), vl7 = _mm256_set1_pd(l7);
    const __m256d abs_mask = _mm256_set1_pd(-0.0);
    std::int32_t k = 0;
    for (; k + 4 <= span; k += 4, node += 4, output += 32) {
        nodes[node + 0] = static_cast<std::ptrdiff_t>(node + 0);
        nodes[node + 1] = static_cast<std::ptrdiff_t>(node + 1);
        nodes[node + 2] = static_cast<std::ptrdiff_t>(node + 2);
        nodes[node + 3] = static_cast<std::ptrdiff_t>(node + 3);
        const __m256i n0 = _mm256_add_epi32(_mm256_set1_epi32(node), d_vec);
        const __m256i n1 = _mm256_add_epi32(n0, ones);
        const __m256i n2 = _mm256_add_epi32(n1, ones);
        const __m256i n3 = _mm256_add_epi32(n2, ones);
        store_8_indices_avx2(indices + output + 0, n0);
        store_8_indices_avx2(indices + output + 8, n1);
        store_8_indices_avx2(indices + output + 16, n2);
        store_8_indices_avx2(indices + output + 24, n3);

        const __m256d c = _mm256_loadu_pd(image + node);
        const __m256d w0 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d0))), vl0);
        const __m256d w1 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d1))), vl1);
        const __m256d w2 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d2))), vl2);
        const __m256d w3 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d3))), vl3);
        transpose_4x4_f64_regs(
            w0, w1, w2, w3,
            data + output + 0, data + output + 8, data + output + 16, data + output + 24);

        const __m256d w4 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d4))), vl4);
        const __m256d w5 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d5))), vl5);
        const __m256d w6 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d6))), vl6);
        const __m256d w7 = _mm256_mul_pd(_mm256_andnot_pd(abs_mask, _mm256_sub_pd(c, _mm256_loadu_pd(image + node + d7))), vl7);
        transpose_4x4_f64_regs(
            w4, w5, w6, w7,
            data + output + 4, data + output + 12, data + output + 20, data + output + 28);
    }
    for (; k < span; ++k, ++node, output += 8) {
        nodes[node] = static_cast<std::ptrdiff_t>(node);
        const std::int32_t n0 = node + d0, n1 = node + d1, n2 = node + d2, n3 = node + d3;
        const std::int32_t n4 = node + d4, n5 = node + d5, n6 = node + d6, n7 = node + d7;
        indices[output + 0] = static_cast<CsIdx>(n0);
        indices[output + 1] = static_cast<CsIdx>(n1);
        indices[output + 2] = static_cast<CsIdx>(n2);
        indices[output + 3] = static_cast<CsIdx>(n3);
        indices[output + 4] = static_cast<CsIdx>(n4);
        indices[output + 5] = static_cast<CsIdx>(n5);
        indices[output + 6] = static_cast<CsIdx>(n6);
        indices[output + 7] = static_cast<CsIdx>(n7);
        const double center = image[node];
        data[output + 0] = abs_branchless(center - image[n0]) * l0;
        data[output + 1] = abs_branchless(center - image[n1]) * l1;
        data[output + 2] = abs_branchless(center - image[n2]) * l2;
        data[output + 3] = abs_branchless(center - image[n3]) * l3;
        data[output + 4] = abs_branchless(center - image[n4]) * l4;
        data[output + 5] = abs_branchless(center - image[n5]) * l5;
        data[output + 6] = abs_branchless(center - image[n6]) * l6;
        data[output + 7] = abs_branchless(center - image[n7]) * l7;
    }
}

template<class CsIdx, bool StorePrefix>
void count_pixel_edges_unmasked_interior_impl(
    std::int32_t node, std::int32_t width, std::size_t move_count,
    CsIdx* SLIMCV_RESTRICT indptr, CsIdx& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    const CsIdx deg = static_cast<CsIdx>(move_count);
    if constexpr (StorePrefix) {
        if constexpr (sizeof(CsIdx) == 4) {
            const std::int32_t d = static_cast<std::int32_t>(deg);
            __m256i v_cur = _mm256_add_epi32(
                _mm256_set1_epi32(edges),
                _mm256_setr_epi32(0, d, 2 * d, 3 * d, 4 * d, 5 * d, 6 * d, 7 * d));
            const __m256i v_step = _mm256_set1_epi32(8 * d);
            std::int32_t k = 0;
            for (; k + 8 <= width; k += 8, node += 8) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(indptr + node), v_cur);
                v_cur = _mm256_add_epi32(v_cur, v_step);
                edges += static_cast<CsIdx>(8) * deg;
            }
            for (; k < width; ++k, ++node) {
                indptr[node] = edges;
                edges += deg;
            }
        } else {
            const std::int64_t d = static_cast<std::int64_t>(deg);
            __m256i v_cur = _mm256_add_epi64(
                _mm256_set1_epi64x(edges),
                _mm256_setr_epi64x(0, d, 2 * d, 3 * d));
            const __m256i v_step = _mm256_set1_epi64x(4 * d);
            std::int32_t k = 0;
            for (; k + 4 <= width; k += 4, node += 4) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(indptr + node), v_cur);
                v_cur = _mm256_add_epi64(v_cur, v_step);
                edges += static_cast<CsIdx>(4) * deg;
            }
            for (; k < width; ++k, ++node) {
                indptr[node] = edges;
                edges += deg;
            }
        }
    } else {
        if (node < first_id) first_id = node;
        if (node + width > last_id) last_id = node + width;
        if constexpr (sizeof(CsIdx) == 4) {
            const __m256i v_deg = _mm256_set1_epi32(static_cast<std::int32_t>(deg));
            std::int32_t k = 0;
            for (; k + 8 <= width; k += 8, node += 8) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(indptr + node), v_deg);
            }
            for (; k < width; ++k, ++node) indptr[node] = deg;
        } else {
            const __m256i v_deg = _mm256_set1_epi64x(static_cast<std::int64_t>(deg));
            std::int32_t k = 0;
            for (; k + 4 <= width; k += 4, node += 4) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(indptr + node), v_deg);
            }
            for (; k < width; ++k, ++node) indptr[node] = deg;
        }
        edges += static_cast<CsIdx>(width) * deg;
    }
}

template<class CsIdx, bool StorePrefix>
void count_pixel_edges_masked_2d_impl(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    const std::int32_t* SLIMCV_RESTRICT ids,
    CsIdx* SLIMCV_RESTRICT indptr, CsIdx& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    const std::int32_t* SLIMCV_RESTRICT top = ids + node - row_stride;
    const std::int32_t* SLIMCV_RESTRICT mid = ids + node;
    const std::int32_t* SLIMCV_RESTRICT bot = ids + node + row_stride;
    const __m256i all_ones = _mm256_set1_epi32(-1);
    std::int32_t k = 0;
    for (; k + 8 <= width; k += 8) {
        const __m256i c_mid = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mid + k));
        unsigned active = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(c_mid))) ^ 0xFFu;
        if (active == 0) continue;

        const auto active01 = [all_ones](const std::int32_t* ptr) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
            return _mm256_srli_epi32(_mm256_xor_si256(v, all_ones), 31);
        };
        __m256i deg = active01(top + k - 1);
        deg = _mm256_add_epi32(deg, active01(top + k));
        deg = _mm256_add_epi32(deg, active01(top + k + 1));
        deg = _mm256_add_epi32(deg, active01(mid + k - 1));
        deg = _mm256_add_epi32(deg, active01(mid + k + 1));
        deg = _mm256_add_epi32(deg, active01(bot + k - 1));
        deg = _mm256_add_epi32(deg, active01(bot + k));
        deg = _mm256_add_epi32(deg, active01(bot + k + 1));

        alignas(32) std::int32_t deg_arr[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(deg_arr), deg);
        if constexpr (!StorePrefix) {
            if (active == 0xFFu) {
                const std::int32_t id0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(c_mid));
                if (id0 < first_id) first_id = id0;
                if (id0 + 8 > last_id) last_id = id0 + 8;
                store_8_indices_avx2(indptr + id0, deg);
                edges += static_cast<CsIdx>(
                    deg_arr[0] + deg_arr[1] + deg_arr[2] + deg_arr[3]
                    + deg_arr[4] + deg_arr[5] + deg_arr[6] + deg_arr[7]);
                continue;
            }
        }
        do {
            const unsigned lane = countr_zero_u32(active);
            active &= active - 1u;
            const std::int32_t id = mid[k + static_cast<std::int32_t>(lane)];
            const CsIdx d = static_cast<CsIdx>(deg_arr[lane]);
            if constexpr (StorePrefix) {
                indptr[id] = edges;
            } else {
                if (id < first_id) first_id = id;
                if (id + 1 > last_id) last_id = id + 1;
                indptr[id] = d;
            }
            edges += d;
        } while (active != 0);
    }
    for (; k < width; ++k) {
        const std::int32_t id = mid[k];
        if (id < 0) continue;
        const CsIdx d = static_cast<CsIdx>(
            (top[k - 1] >= 0) + (top[k] >= 0) + (top[k + 1] >= 0)
            + (mid[k - 1] >= 0) + (mid[k + 1] >= 0)
            + (bot[k - 1] >= 0) + (bot[k] >= 0) + (bot[k + 1] >= 0));
        if constexpr (StorePrefix) {
            indptr[id] = edges;
        } else {
            if (id < first_id) first_id = id;
            if (id + 1 > last_id) last_id = id + 1;
            indptr[id] = d;
        }
        edges += d;
    }
}

struct Masked8Luts {
    alignas(32) std::int32_t perm[256][8]{};
    alignas(32) std::int32_t count_mask[9][8]{};
    std::uint8_t popcnt[256]{};
};

constexpr Masked8Luts make_masked8_luts() {
    Masked8Luts luts{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        std::uint8_t count = 0;
        for (std::int32_t lane = 0; lane < 8; ++lane) {
            if ((mask >> lane) & 1u) {
                luts.perm[mask][count++] = lane;
            }
        }
        luts.popcnt[mask] = count;
    }
    for (std::int32_t c = 0; c <= 8; ++c) {
        for (std::int32_t lane = 0; lane < 8; ++lane) {
            luts.count_mask[c][lane] = (lane < c) ? -1 : 0;
        }
    }
    return luts;
}

alignas(32) constexpr Masked8Luts kMasked8Luts = make_masked8_luts();

template<class CsIdx>
void fill_pixel_edges_masked_8_impl(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const double (* SLIMCV_RESTRICT len_lut)[8],
    const std::int32_t* SLIMCV_RESTRICT ids, const CsIdx* SLIMCV_RESTRICT indptr,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const std::int32_t d4 = deltas[4], d5 = deltas[5], d6 = deltas[6], d7 = deltas[7];
    const auto write_node = [nodes, ptrdiff_nodes](std::int32_t id, std::int32_t pos) {
        if (ptrdiff_nodes) static_cast<std::ptrdiff_t*>(nodes)[id] = static_cast<std::ptrdiff_t>(pos);
        else static_cast<std::int32_t*>(nodes)[id] = pos;
    };
    const auto fill_scalar = [&](std::int32_t pos, std::int32_t id) {
        write_node(id, pos);
        std::int64_t out = static_cast<std::int64_t>(indptr[id]);
        for (std::size_t m = 0; m < 8; ++m) {
            const std::int32_t nb = ids[pos + deltas[m]];
            if (nb >= 0) {
                indices[out] = static_cast<CsIdx>(nb);
                data[out] = lengths[m];
                ++out;
            }
        }
    };
    std::int32_t k = 0;
    for (; k + 8 <= width; k += 8) {
        const __m256i c_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + node + k));
        unsigned active = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(c_vec))) ^ 0xFFu;
        while (active != 0) {
            const unsigned lane = countr_zero_u32(active);
            active &= active - 1u;
            const std::int32_t pos = node + k + static_cast<std::int32_t>(lane);
            const std::int32_t id = ids[pos];
            const std::int64_t out = static_cast<std::int64_t>(indptr[id]);
            if (out + 8 <= chunk_end) {
                write_node(id, pos);
                __m256i nbs;
                if (canonical_3x3) {
                    const __m128i lo = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos - row_stride - 1)),
                        ids[pos - 1], 3);
                    const __m128i hi = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos + row_stride - 2)),
                        ids[pos + 1], 0);
                    nbs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                } else {
                    nbs = _mm256_set_epi32(
                        ids[pos + d7], ids[pos + d6], ids[pos + d5], ids[pos + d4],
                        ids[pos + d3], ids[pos + d2], ids[pos + d1], ids[pos + d0]);
                }
                const unsigned nb_mask = static_cast<unsigned>(
                    _mm256_movemask_ps(_mm256_castsi256_ps(nbs))) ^ 0xFFu;
                const __m256i perm = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kMasked8Luts.perm[nb_mask]));
                const __m256i compacted = _mm256_permutevar8x32_epi32(nbs, perm);
                store_8_indices_avx2(indices + out, compacted);
                _mm256_storeu_pd(data + out, _mm256_loadu_pd(len_lut[nb_mask]));
                _mm256_storeu_pd(data + out + 4, _mm256_loadu_pd(len_lut[nb_mask] + 4));
            } else {
                fill_scalar(pos, id);
            }
        }
    }
    for (; k < width; ++k) {
        const std::int32_t pos = node + k;
        const std::int32_t id = ids[pos];
        if (id >= 0) fill_scalar(pos, id);
    }
}

template<class CsIdx>
void fill_pixel_edges_masked_8_f32_impl(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const double (* SLIMCV_RESTRICT len_lut)[8],
    const std::int32_t* SLIMCV_RESTRICT ids, const CsIdx* SLIMCV_RESTRICT indptr,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data,
    const float* SLIMCV_RESTRICT image) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const std::int32_t d4 = deltas[4], d5 = deltas[5], d6 = deltas[6], d7 = deltas[7];
    const __m256 abs_mask_ps = _mm256_set1_ps(-0.0f);
    const __m256i minus_one = _mm256_set1_epi32(-1);
    const auto write_node = [nodes, ptrdiff_nodes](std::int32_t id, std::int32_t pos) {
        if (ptrdiff_nodes) static_cast<std::ptrdiff_t*>(nodes)[id] = static_cast<std::ptrdiff_t>(pos);
        else static_cast<std::int32_t*>(nodes)[id] = pos;
    };
    const auto fill_scalar = [&](std::int32_t pos, std::int32_t id) {
        write_node(id, pos);
        std::int64_t out = static_cast<std::int64_t>(indptr[id]);
        const float center = image[pos];
        for (std::size_t m = 0; m < 8; ++m) {
            const std::int32_t next = pos + deltas[m];
            const std::int32_t nb = ids[next];
            if (nb >= 0) {
                indices[out] = static_cast<CsIdx>(nb);
                data[out] = static_cast<double>(std::abs(float(center - image[next]))) * lengths[m];
                ++out;
            }
        }
    };
    std::int32_t k = 0;
    for (; k + 8 <= width; k += 8) {
        const __m256i c_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + node + k));
        unsigned active = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(c_vec))) ^ 0xFFu;
        while (active != 0) {
            const unsigned lane = countr_zero_u32(active);
            active &= active - 1u;
            const std::int32_t pos = node + k + static_cast<std::int32_t>(lane);
            const std::int32_t id = ids[pos];
            const std::int64_t out = static_cast<std::int64_t>(indptr[id]);
            if (out + 8 <= chunk_end) {
                write_node(id, pos);
                __m256i nbs;
                __m256 nb_vals;
                if (canonical_3x3) {
                    const __m128i lo_i = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos - row_stride - 1)),
                        ids[pos - 1], 3);
                    const __m128i hi_i = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos + row_stride - 2)),
                        ids[pos + 1], 0);
                    nbs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_i), hi_i, 1);

                    const __m128 lo_f = _mm_insert_ps(
                        _mm_loadu_ps(image + pos - row_stride - 1), _mm_load_ss(image + pos - 1), 0x30);
                    const __m128 hi_f = _mm_insert_ps(
                        _mm_loadu_ps(image + pos + row_stride - 2), _mm_load_ss(image + pos + 1), 0x00);
                    nb_vals = _mm256_insertf128_ps(_mm256_castps128_ps256(lo_f), hi_f, 1);
                } else {
                    nbs = _mm256_set_epi32(
                        ids[pos + d7], ids[pos + d6], ids[pos + d5], ids[pos + d4],
                        ids[pos + d3], ids[pos + d2], ids[pos + d1], ids[pos + d0]);
                    nb_vals = _mm256_set_ps(
                        image[pos + d7], image[pos + d6], image[pos + d5], image[pos + d4],
                        image[pos + d3], image[pos + d2], image[pos + d1], image[pos + d0]);
                }
                const __m256 active_ps = _mm256_castsi256_ps(_mm256_cmpgt_epi32(nbs, minus_one));
                const __m256 c_masked = _mm256_and_ps(_mm256_set1_ps(image[pos]), active_ps);
                const __m256 nb_masked = _mm256_and_ps(nb_vals, active_ps);
                const __m256 diff = _mm256_andnot_ps(abs_mask_ps, _mm256_sub_ps(c_masked, nb_masked));

                const unsigned nb_mask = static_cast<unsigned>(
                    _mm256_movemask_ps(_mm256_castsi256_ps(nbs))) ^ 0xFFu;
                const __m256i perm = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(kMasked8Luts.perm[nb_mask]));
                store_8_indices_avx2(indices + out, _mm256_permutevar8x32_epi32(nbs, perm));

                const unsigned popcnt = kMasked8Luts.popcnt[nb_mask];
                const __m256 keep_mask = _mm256_load_ps(
                    reinterpret_cast<const float*>(kMasked8Luts.count_mask[popcnt]));
                const __m256 diff_comp = _mm256_and_ps(_mm256_permutevar8x32_ps(diff, perm), keep_mask);
                const __m256d diff_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(diff_comp));
                const __m256d diff_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(diff_comp, 1));
                _mm256_storeu_pd(data + out, _mm256_mul_pd(diff_lo, _mm256_loadu_pd(len_lut[nb_mask])));
                _mm256_storeu_pd(data + out + 4, _mm256_mul_pd(diff_hi, _mm256_loadu_pd(len_lut[nb_mask] + 4)));
            } else {
                fill_scalar(pos, id);
            }
        }
    }
    for (; k < width; ++k) {
        const std::int32_t pos = node + k;
        const std::int32_t id = ids[pos];
        if (id >= 0) fill_scalar(pos, id);
    }
}

template<class CsIdx>
void fill_pixel_edges_masked_8_f64_impl(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* SLIMCV_RESTRICT deltas,
    const double* SLIMCV_RESTRICT lengths, const double (* SLIMCV_RESTRICT len_lut)[8],
    const std::int32_t* SLIMCV_RESTRICT ids, const CsIdx* SLIMCV_RESTRICT indptr,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    CsIdx* SLIMCV_RESTRICT indices, double* SLIMCV_RESTRICT data,
    const double* SLIMCV_RESTRICT image) {
    const std::int32_t d0 = deltas[0], d1 = deltas[1], d2 = deltas[2], d3 = deltas[3];
    const std::int32_t d4 = deltas[4], d5 = deltas[5], d6 = deltas[6], d7 = deltas[7];
    const __m256d abs_mask_pd = _mm256_set1_pd(-0.0);
    const __m256i minus_one = _mm256_set1_epi32(-1);
    const auto write_node = [nodes, ptrdiff_nodes](std::int32_t id, std::int32_t pos) {
        if (ptrdiff_nodes) static_cast<std::ptrdiff_t*>(nodes)[id] = static_cast<std::ptrdiff_t>(pos);
        else static_cast<std::int32_t*>(nodes)[id] = pos;
    };
    const auto fill_scalar = [&](std::int32_t pos, std::int32_t id) {
        write_node(id, pos);
        std::int64_t out = static_cast<std::int64_t>(indptr[id]);
        const double center = image[pos];
        for (std::size_t m = 0; m < 8; ++m) {
            const std::int32_t next = pos + deltas[m];
            const std::int32_t nb = ids[next];
            if (nb >= 0) {
                indices[out] = static_cast<CsIdx>(nb);
                data[out] = abs_branchless(center - image[next]) * lengths[m];
                ++out;
            }
        }
    };
    std::int32_t k = 0;
    for (; k + 8 <= width; k += 8) {
        const __m256i c_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + node + k));
        unsigned active = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(c_vec))) ^ 0xFFu;
        while (active != 0) {
            const unsigned lane = countr_zero_u32(active);
            active &= active - 1u;
            const std::int32_t pos = node + k + static_cast<std::int32_t>(lane);
            const std::int32_t id = ids[pos];
            const std::int64_t out = static_cast<std::int64_t>(indptr[id]);
            if (out + 8 <= chunk_end) {
                write_node(id, pos);
                __m256i nbs;
                __m256d nb_lo, nb_hi;
                if (canonical_3x3) {
                    const __m128i lo_i = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos - row_stride - 1)),
                        ids[pos - 1], 3);
                    const __m128i hi_i = _mm_insert_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + pos + row_stride - 2)),
                        ids[pos + 1], 0);
                    nbs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_i), hi_i, 1);

                    nb_lo = _mm256_blend_pd(
                        _mm256_loadu_pd(image + pos - row_stride - 1),
                        _mm256_set1_pd(image[pos - 1]), 0x8);
                    nb_hi = _mm256_blend_pd(
                        _mm256_loadu_pd(image + pos + row_stride - 2),
                        _mm256_set1_pd(image[pos + 1]), 0x1);
                } else {
                    nbs = _mm256_set_epi32(
                        ids[pos + d7], ids[pos + d6], ids[pos + d5], ids[pos + d4],
                        ids[pos + d3], ids[pos + d2], ids[pos + d1], ids[pos + d0]);
                    nb_lo = _mm256_set_pd(
                        image[pos + d3], image[pos + d2], image[pos + d1], image[pos + d0]);
                    nb_hi = _mm256_set_pd(
                        image[pos + d7], image[pos + d6], image[pos + d5], image[pos + d4]);
                }

                const __m256i active_32 = _mm256_cmpgt_epi32(nbs, minus_one);
                const __m256d active_lo = _mm256_castsi256_pd(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(active_32)));
                const __m256d active_hi = _mm256_castsi256_pd(
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256(active_32, 1)));
                const __m256d c_pd = _mm256_set1_pd(image[pos]);
                const __m256d diff_lo = _mm256_andnot_pd(
                    abs_mask_pd,
                    _mm256_sub_pd(_mm256_and_pd(c_pd, active_lo), _mm256_and_pd(nb_lo, active_lo)));
                const __m256d diff_hi = _mm256_andnot_pd(
                    abs_mask_pd,
                    _mm256_sub_pd(_mm256_and_pd(c_pd, active_hi), _mm256_and_pd(nb_hi, active_hi)));

                const unsigned nb_mask = static_cast<unsigned>(
                    _mm256_movemask_ps(_mm256_castsi256_ps(nbs))) ^ 0xFFu;
                if (nb_mask == 0xFFu) [[likely]] {
                    store_8_indices_avx2(indices + out, nbs);
                    _mm256_storeu_pd(data + out, _mm256_mul_pd(diff_lo, _mm256_loadu_pd(lengths)));
                    _mm256_storeu_pd(data + out + 4, _mm256_mul_pd(diff_hi, _mm256_loadu_pd(lengths + 4)));
                } else {
                    const __m256i perm = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(kMasked8Luts.perm[nb_mask]));
                    store_8_indices_avx2(indices + out, _mm256_permutevar8x32_epi32(nbs, perm));
                    alignas(32) double diffs[8];
                    _mm256_store_pd(diffs, diff_lo);
                    _mm256_store_pd(diffs + 4, diff_hi);
                    const unsigned popcnt = kMasked8Luts.popcnt[nb_mask];
                    const std::int32_t* pm = kMasked8Luts.perm[nb_mask];
                    for (unsigned i = 0; i < popcnt; ++i) {
                        data[out + i] = diffs[pm[i]] * len_lut[nb_mask][i];
                    }
                }
            } else {
                fill_scalar(pos, id);
            }
        }
    }
    for (; k < width; ++k) {
        const std::int32_t pos = node + k;
        const std::int32_t id = ids[pos];
        if (id >= 0) fill_scalar(pos, id);
    }
}

template<bool PrevAllFinite, bool StridedPrevCost>
void run_viterbi_row_avx2(
    std::int32_t c0_lo, std::int32_t c0_hi,
    const double* SLIMCV_RESTRICT cur_c_row,
    const double* SLIMCV_RESTRICT prev_c_base,
    const double* SLIMCV_RESTRICT dp_p_r,
    double* SLIMCV_RESTRICT dp_c_row,
    std::uint16_t* SLIMCV_RESTRICT pred_row,
    const std::uint16_t* SLIMCV_RESTRICT moves_p, std::size_t moves_n,
    const std::int64_t* SLIMCV_RESTRICT dp_base_offs,
    const std::int64_t* SLIMCV_RESTRICT cost_base_offs,
    bool reject_nan, std::atomic<bool>& had_nan, bool& local_all_finite) {
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_max_finite = _mm256_set1_pd(kMaxFinite);
    const __m256d v_inf = _mm256_set1_pd(kInfinity);
    const __m256d v_abs_mask = _mm256_set1_pd(-0.0);
    const __m256i v_tie_bit = _mm256_set1_epi64x(0x8000);
    const __m128i v_pack16_mask = _mm_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);

    std::int32_t c0 = c0_lo;
    for (; c0 + 4 <= c0_hi; c0 += 4) {
        const __m256d v_cur = _mm256_loadu_pd(cur_c_row + c0);
        if (reject_nan && _mm256_movemask_pd(_mm256_cmp_pd(v_cur, v_cur, _CMP_UNORD_Q)) != 0) {
            had_nan.store(true, std::memory_order_relaxed);
            return;
        }
        const __m256d v_valid_cur = _mm256_and_pd(
            _mm256_cmp_pd(v_cur, v_zero, _CMP_GE_OQ),
            _mm256_cmp_pd(v_cur, v_max_finite, _CMP_LE_OQ));
        const unsigned valid_cur_mask = static_cast<unsigned>(_mm256_movemask_pd(v_valid_cur));
        if (valid_cur_mask == 0) {
            _mm256_storeu_pd(dp_c_row + c0, v_inf);
            local_all_finite = false;
            continue;
        }

        __m256d v_best_cost = v_inf;
        __m256d v_best_prev = v_inf;
        __m256d v_best_move = v_zero;
        __m256d v_tied = v_zero;

        for (std::size_t vi = 0; vi < moves_n; ++vi) {
            const std::uint16_t m = moves_p[vi];
            const std::ptrdiff_t dp_off = static_cast<std::ptrdiff_t>(dp_base_offs[vi]) + c0;
            const __m256d v_prev_dp = _mm256_loadu_pd(dp_p_r + dp_off);
            const std::ptrdiff_t c_off = StridedPrevCost
                ? (static_cast<std::ptrdiff_t>(cost_base_offs[vi]) + c0)
                : dp_off;

            if constexpr (PrevAllFinite) {
                const __m256d v_prev_c = _mm256_loadu_pd(prev_c_base + c_off);
                const __m256d v_diff = _mm256_andnot_pd(v_abs_mask, _mm256_sub_pd(v_prev_c, v_cur));
                const __m256d v_cand = _mm256_add_pd(v_prev_dp, v_diff);
                const __m256d v_lt_cost = _mm256_cmp_pd(v_cand, v_best_cost, _CMP_LT_OQ);
                const __m256d v_eq_cost = _mm256_cmp_pd(v_cand, v_best_cost, _CMP_EQ_OQ);
                const __m256d v_lt_prev = _mm256_cmp_pd(v_prev_dp, v_best_prev, _CMP_LT_OQ);
                const __m256d v_eq_prev = _mm256_cmp_pd(v_prev_dp, v_best_prev, _CMP_EQ_OQ);
                const __m256d v_better = _mm256_or_pd(v_lt_cost, _mm256_and_pd(v_eq_cost, v_lt_prev));
                const __m256d v_tie_now = _mm256_and_pd(v_eq_cost, v_eq_prev);
                const __m256d v_m = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<std::int64_t>(m)));
                v_best_cost = _mm256_blendv_pd(v_best_cost, v_cand, v_better);
                v_best_prev = _mm256_blendv_pd(v_best_prev, v_prev_dp, v_better);
                v_best_move = _mm256_blendv_pd(v_best_move, v_m, v_better);
                v_tied = _mm256_or_pd(_mm256_andnot_pd(v_better, v_tied), v_tie_now);
            } else {
                const __m256d v_prev_valid = _mm256_cmp_pd(v_prev_dp, v_inf, _CMP_LT_OQ);
                if (_mm256_movemask_pd(v_prev_valid) == 0) continue;
                const __m256d v_prev_c = _mm256_loadu_pd(prev_c_base + c_off);
                const __m256d v_diff = _mm256_andnot_pd(v_abs_mask, _mm256_sub_pd(v_prev_c, v_cur));
                const __m256d v_cand = _mm256_add_pd(v_prev_dp, v_diff);
                const __m256d v_lt_cost = _mm256_and_pd(v_prev_valid, _mm256_cmp_pd(v_cand, v_best_cost, _CMP_LT_OQ));
                const __m256d v_eq_cost = _mm256_and_pd(v_prev_valid, _mm256_cmp_pd(v_cand, v_best_cost, _CMP_EQ_OQ));
                const __m256d v_lt_prev = _mm256_cmp_pd(v_prev_dp, v_best_prev, _CMP_LT_OQ);
                const __m256d v_eq_prev = _mm256_cmp_pd(v_prev_dp, v_best_prev, _CMP_EQ_OQ);
                const __m256d v_better = _mm256_or_pd(v_lt_cost, _mm256_and_pd(v_eq_cost, v_lt_prev));
                const __m256d v_tie_now = _mm256_and_pd(v_eq_cost, v_eq_prev);
                const __m256d v_m = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<std::int64_t>(m)));
                v_best_cost = _mm256_blendv_pd(v_best_cost, v_cand, v_better);
                v_best_prev = _mm256_blendv_pd(v_best_prev, v_prev_dp, v_better);
                v_best_move = _mm256_blendv_pd(v_best_move, v_m, v_better);
                v_tied = _mm256_or_pd(_mm256_andnot_pd(v_better, v_tied), v_tie_now);
            }
        }

        if (valid_cur_mask != 0xFu) {
            v_best_cost = _mm256_blendv_pd(v_inf, v_best_cost, v_valid_cur);
        }
        _mm256_storeu_pd(dp_c_row + c0, v_best_cost);
        unsigned has_best = static_cast<unsigned>(
            _mm256_movemask_pd(_mm256_cmp_pd(v_best_cost, v_inf, _CMP_LT_OQ)));
        if (has_best != 0xFu) local_all_finite = false;

        if (has_best != 0) {
            const __m256i v_packed64 = _mm256_or_si256(
                _mm256_castpd_si256(v_best_move),
                _mm256_and_si256(_mm256_castpd_si256(v_tied), v_tie_bit));
            const __m128i p32 = _mm_packus_epi32(
                _mm256_castsi256_si128(v_packed64),
                _mm256_extracti128_si256(v_packed64, 1));
            const __m128i p16 = _mm_shuffle_epi8(p32, v_pack16_mask);
            if (has_best == 0xFu) {
                _mm_storel_epi64(reinterpret_cast<__m128i*>(pred_row + c0), p16);
            } else {
                std::uint64_t packed = static_cast<std::uint64_t>(_mm_cvtsi128_si64(p16));
                do {
                    const unsigned lane = countr_zero_u32(has_best);
                    has_best &= has_best - 1u;
                    pred_row[c0 + lane] = static_cast<std::uint16_t>(packed >> (lane * 16));
                } while (has_best != 0);
            }
        }
    }

    for (; c0 < c0_hi; ++c0) {
        const double cur_cost = cur_c_row[c0];
        if (!(cur_cost >= 0.0 && cur_cost <= kMaxFinite)) {
            if (reject_nan && !(cur_cost == cur_cost)) {
                had_nan.store(true, std::memory_order_relaxed);
                return;
            }
            dp_c_row[c0] = kInfinity;
            local_all_finite = false;
            continue;
        }
        double best_cost = kInfinity;
        double best_prev_dp = kInfinity;
        std::uint16_t best_move = 0;
        bool is_tied = false;
        for (std::size_t vi = 0; vi < moves_n; ++vi) {
            const std::uint16_t m = moves_p[vi];
            const std::ptrdiff_t dp_off = static_cast<std::ptrdiff_t>(dp_base_offs[vi]) + c0;
            const double prev_dp = dp_p_r[dp_off];
            if (PrevAllFinite || prev_dp < kInfinity) {
                const std::ptrdiff_t c_off = StridedPrevCost
                    ? (static_cast<std::ptrdiff_t>(cost_base_offs[vi]) + c0)
                    : dp_off;
                const double cand = prev_dp + abs_branchless(prev_c_base[c_off] - cur_cost);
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
        dp_c_row[c0] = best_cost;
        if (best_cost < kInfinity) {
            pred_row[c0] = static_cast<std::uint16_t>(best_move | (is_tied ? 0x8000u : 0u));
        } else {
            local_all_finite = false;
        }
    }
}

} // namespace

GraphPathsBestChild best_child_8_avx2(const double* values) {
    return best_child_8_inline(values);
}

int search_lazy_2d_avx2(const GraphPaths2DParams& params) {
    switch (params.cost_mode) {
    case 1:  return run_lazy_2d_avx2<1>(params);
    case 2:  return run_lazy_2d_avx2<2>(params);
    default: return run_lazy_2d_avx2<0>(params);
    }
}

bool search_hookless_2d_avx2(const GraphPaths2DParams& params) {
    switch (params.cost_mode) {
    case 1:  return run_2d_avx2<1>(params);
    case 2:  return run_2d_avx2<2>(params);
    default: return run_2d_avx2<0>(params);
    }
}

void pixel_fill_interior_4_f32_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const float* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data) {
    if (i64_indices) {
        pixel_fill_interior_4_f32_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int64_t*>(indices), data);
    } else {
        pixel_fill_interior_4_f32_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int32_t*>(indices), data);
    }
}

void pixel_fill_interior_4_f64_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const double* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data) {
    if (i64_indices) {
        pixel_fill_interior_4_f64_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int64_t*>(indices), data);
    } else {
        pixel_fill_interior_4_f64_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int32_t*>(indices), data);
    }
}

void pixel_fill_interior_8_f32_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const float* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data) {
    if (i64_indices) {
        pixel_fill_interior_8_f32_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int64_t*>(indices), data);
    } else {
        pixel_fill_interior_8_f32_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int32_t*>(indices), data);
    }
}

void pixel_fill_interior_8_f64_avx2(
    std::int32_t node, std::int32_t span, const std::int32_t* deltas,
    const double* lengths, const double* image, std::int64_t output,
    std::ptrdiff_t* nodes, void* indices, bool i64_indices, double* data) {
    if (i64_indices) {
        pixel_fill_interior_8_f64_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int64_t*>(indices), data);
    } else {
        pixel_fill_interior_8_f64_impl(
            node, span, deltas, lengths, image, output,
            nodes, static_cast<std::int32_t*>(indices), data);
    }
}

void count_pixel_edges_unmasked_interior_avx2(
    std::int32_t node, std::int32_t width, std::size_t move_count,
    bool store_prefix, std::int32_t* indptr, std::int32_t& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    if (store_prefix) {
        count_pixel_edges_unmasked_interior_impl<std::int32_t, true>(
            node, width, move_count, indptr, edges, first_id, last_id);
    } else {
        count_pixel_edges_unmasked_interior_impl<std::int32_t, false>(
            node, width, move_count, indptr, edges, first_id, last_id);
    }
}

void count_pixel_edges_unmasked_interior_avx2(
    std::int32_t node, std::int32_t width, std::size_t move_count,
    bool store_prefix, std::int64_t* indptr, std::int64_t& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    if (store_prefix) {
        count_pixel_edges_unmasked_interior_impl<std::int64_t, true>(
            node, width, move_count, indptr, edges, first_id, last_id);
    } else {
        count_pixel_edges_unmasked_interior_impl<std::int64_t, false>(
            node, width, move_count, indptr, edges, first_id, last_id);
    }
}

void count_pixel_edges_masked_2d_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    const std::int32_t* ids, bool store_prefix,
    std::int32_t* indptr, std::int32_t& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    if (store_prefix) {
        count_pixel_edges_masked_2d_impl<std::int32_t, true>(
            node, width, row_stride, ids, indptr, edges, first_id, last_id);
    } else {
        count_pixel_edges_masked_2d_impl<std::int32_t, false>(
            node, width, row_stride, ids, indptr, edges, first_id, last_id);
    }
}

void count_pixel_edges_masked_2d_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    const std::int32_t* ids, bool store_prefix,
    std::int64_t* indptr, std::int64_t& edges,
    std::int32_t& first_id, std::int32_t& last_id) {
    if (store_prefix) {
        count_pixel_edges_masked_2d_impl<std::int64_t, true>(
            node, width, row_stride, ids, indptr, edges, first_id, last_id);
    } else {
        count_pixel_edges_masked_2d_impl<std::int64_t, false>(
            node, width, row_stride, ids, indptr, edges, first_id, last_id);
    }
}

void build_masked_len_lut_8_avx2(const double* lengths, double (*len_lut)[8]) {
    for (unsigned mask = 0; mask < 256; ++mask) {
        unsigned out = 0;
        unsigned rem = mask;
        while (rem != 0) {
            const unsigned bit = countr_zero_u32(rem);
            rem &= rem - 1u;
            len_lut[mask][out++] = lengths[bit];
        }
        for (; out < 8; ++out) len_lut[mask][out] = 0.0;
    }
}

void fill_pixel_edges_masked_8_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data) {
    if (i64_indices) {
        fill_pixel_edges_masked_8_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int64_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int64_t*>(indices), data);
    } else {
        fill_pixel_edges_masked_8_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int32_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int32_t*>(indices), data);
    }
}

void fill_pixel_edges_masked_8_f32_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data, const float* image) {
    if (i64_indices) {
        fill_pixel_edges_masked_8_f32_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int64_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int64_t*>(indices), data, image);
    } else {
        fill_pixel_edges_masked_8_f32_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int32_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int32_t*>(indices), data, image);
    }
}

void fill_pixel_edges_masked_8_f64_avx2(
    std::int32_t node, std::int32_t width, std::int32_t row_stride,
    bool canonical_3x3, const std::int32_t* deltas,
    const double* lengths, const double (*len_lut)[8],
    const std::int32_t* ids, const void* indptr, bool i64_indices,
    std::int64_t chunk_end, void* nodes, bool ptrdiff_nodes,
    void* indices, double* data, const double* image) {
    if (i64_indices) {
        fill_pixel_edges_masked_8_f64_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int64_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int64_t*>(indices), data, image);
    } else {
        fill_pixel_edges_masked_8_f64_impl(
            node, width, row_stride, canonical_3x3, deltas, lengths, len_lut, ids,
            static_cast<const std::int32_t*>(indptr), chunk_end, nodes, ptrdiff_nodes,
            static_cast<std::int32_t*>(indices), data, image);
    }
}

bool shortest_path_viterbi_avx2(
    const double* costs, std::int32_t L, std::int32_t M, std::size_t rank,
    std::size_t axis_stride, const std::int32_t* s, const std::int32_t* st,
    const std::int64_t* slice_st, const std::int64_t* lower, const std::int64_t* upper,
    std::size_t move_count, const std::uint16_t* valid_moves, std::size_t valid_move_count,
    const std::int64_t* slice_deltas, const std::int32_t* non_axis_move_offsets,
    bool reject_nan, int workers,
    double* dp_prev, double* dp_curr, std::uint16_t* pred_tied) {
    const std::size_t M_u = static_cast<std::size_t>(M);
    const std::size_t L_u = static_cast<std::size_t>(L);
    const std::size_t non_rank = rank - 1;
    const bool contiguous_slice = (axis_stride == M_u);
    const bool inner_contiguous = (!contiguous_slice && st[0] == 1);
    const std::size_t strip_cap = (L_u < 8) ? L_u : 8;
    // Pad each strip buffer by +8 doubles (64B) to avoid power-of-2 L1/L2 set conflicts.
    const std::size_t M_stride = M_u + 8;
    const std::size_t strip_elems = (strip_cap + 1) * M_stride;
    constexpr std::size_t kMaxStripBytes = 64u * 1024u * 1024u;
    const bool use_strip_transpose =
        !contiguous_slice && !inner_contiguous && axis_stride == 1 &&
        strip_elems * sizeof(double) <= kMaxStripBytes;

    std::vector<double> local_buf;
    thread_local std::vector<double> tls_buf;
    double* strip_ptrs[8]{};
    double* spare_ptr = nullptr;
    if (!contiguous_slice && !inner_contiguous) {
        const std::size_t needed = use_strip_transpose ? strip_elems : (2 * M_u);
        double* base = nullptr;
        if (needed * sizeof(double) <= kMaxTlsScratchBytes) {
            tls_buf.resize(needed);
            base = tls_buf.data();
        } else {
            local_buf.resize(needed);
            base = local_buf.data();
        }
        if (use_strip_transpose) {
            for (std::size_t i = 0; i < strip_cap; ++i) {
                strip_ptrs[i] = base + i * M_stride;
            }
            spare_ptr = base + strip_cap * M_stride;
        } else {
            strip_ptrs[0] = base;
            spare_ptr = base + M_u;
        }
    }

    auto init_dp0_span = [&](const double* SLIMCV_RESTRICT src,
                             double* SLIMCV_RESTRICT dst,
                             std::int32_t len, bool& all_finite) -> bool {
        const __m256d v_inf = _mm256_set1_pd(kInfinity);
        const __m256d v_neg_inf = _mm256_set1_pd(-kInfinity);
        const __m256d v_zero = _mm256_setzero_pd();
        std::int32_t idx = 0;
        for (; idx + 4 <= len; idx += 4) {
            const __m256d c = _mm256_loadu_pd(src + idx);
            if (reject_nan && _mm256_movemask_pd(_mm256_cmp_pd(c, c, _CMP_UNORD_Q)) != 0) {
                return false;
            }
            const __m256d finite_mask = _mm256_and_pd(
                _mm256_cmp_pd(c, v_neg_inf, _CMP_GT_OQ),
                _mm256_cmp_pd(c, v_inf, _CMP_LT_OQ));
            if (_mm256_movemask_pd(finite_mask) != 0xF) all_finite = false;
            _mm256_storeu_pd(dst + idx, _mm256_blendv_pd(v_inf, v_zero, finite_mask));
        }
        for (; idx < len; ++idx) {
            const double c = src[idx];
            if (reject_nan && !(c == c)) return false;
            const bool fin = (c > -kInfinity && c < kInfinity);
            if (!fin) all_finite = false;
            dst[idx] = fin ? 0.0 : kInfinity;
        }
        return true;
    };

    auto init_dp0_inner_contiguous = [&](bool& all_finite) -> bool {
        const std::int32_t s0 = s[0];
        std::array<std::int32_t, 8> coords{};
        std::size_t cost_off = 0;
        for (std::int32_t row_idx = 0; row_idx < M; row_idx += s0) {
            if (!init_dp0_span(costs + cost_off, dp_prev + row_idx, s0, all_finite)) {
                return false;
            }
            for (std::size_t j = 1; j < non_rank; ++j) {
                if (++coords[j] < s[j]) {
                    cost_off += static_cast<std::size_t>(st[j]);
                    break;
                }
                cost_off -= static_cast<std::size_t>(coords[j] - 1) * static_cast<std::size_t>(st[j]);
                coords[j] = 0;
            }
        }
        return true;
    };

    auto init_dp0_gather = [&](bool& all_finite) -> bool {
        double* prev_c = spare_ptr;
        if (axis_stride == 1) {
            for (std::int32_t idx = 0; idx < M; ++idx) {
                prev_c[idx] = costs[static_cast<std::size_t>(idx) * L_u];
            }
        } else {
            std::array<std::int32_t, 8> coords{};
            std::size_t node = 0;
            for (std::int32_t idx = 0; idx < M; ++idx) {
                prev_c[idx] = costs[node];
                for (std::size_t j = 0; j < non_rank; ++j) {
                    if (++coords[j] < s[j]) {
                        node += static_cast<std::size_t>(st[j]);
                        break;
                    }
                    node -= static_cast<std::size_t>(coords[j] - 1) * static_cast<std::size_t>(st[j]);
                    coords[j] = 0;
                }
            }
        }
        return init_dp0_span(prev_c, dp_prev, M, all_finite);
    };

    auto transpose_strip = [&](std::int32_t k_base, std::int32_t strip_len) {
        auto do_range = [&](std::size_t begin, std::size_t end) {
            const double* SLIMCV_RESTRICT c_base = costs + static_cast<std::size_t>(k_base);
            constexpr std::int32_t kMBlock = 4096;
            const std::int32_t r_begin = static_cast<std::int32_t>(begin);
            const std::int32_t r_end = static_cast<std::int32_t>(end);
            for (std::int32_t r_block = r_begin; r_block < r_end; r_block += kMBlock) {
                const std::int32_t b_end = std::min(r_block + kMBlock, r_end);
                std::int32_t r = r_block;
                if (strip_len == 8) {
                    double* SLIMCV_RESTRICT p0 = strip_ptrs[0];
                    double* SLIMCV_RESTRICT p1 = strip_ptrs[1];
                    double* SLIMCV_RESTRICT p2 = strip_ptrs[2];
                    double* SLIMCV_RESTRICT p3 = strip_ptrs[3];
                    double* SLIMCV_RESTRICT p4 = strip_ptrs[4];
                    double* SLIMCV_RESTRICT p5 = strip_ptrs[5];
                    double* SLIMCV_RESTRICT p6 = strip_ptrs[6];
                    double* SLIMCV_RESTRICT p7 = strip_ptrs[7];
                    for (; r + 8 <= b_end; r += 8) {
                        const double* s0 = c_base + static_cast<std::size_t>(r) * L_u;
                        const double* s1 = s0 + L_u;
                        const double* s2 = s1 + L_u;
                        const double* s3 = s2 + L_u;
                        const double* s4 = s3 + L_u;
                        const double* s5 = s4 + L_u;
                        const double* s6 = s5 + L_u;
                        const double* s7 = s6 + L_u;
                        transpose_4x4_f64(s0, s1, s2, s3, p0 + r, p1 + r, p2 + r, p3 + r);
                        transpose_4x4_f64(s0 + 4, s1 + 4, s2 + 4, s3 + 4, p4 + r, p5 + r, p6 + r, p7 + r);
                        transpose_4x4_f64(s4, s5, s6, s7, p0 + r + 4, p1 + r + 4, p2 + r + 4, p3 + r + 4);
                        transpose_4x4_f64(s4 + 4, s5 + 4, s6 + 4, s7 + 4, p4 + r + 4, p5 + r + 4, p6 + r + 4, p7 + r + 4);
                    }
                }
                for (; r < b_end; ++r) {
                    const double* src = c_base + static_cast<std::size_t>(r) * L_u;
                    for (std::int32_t j = 0; j < strip_len; ++j) {
                        strip_ptrs[j][r] = src[j];
                    }
                }
            }
        };
        if (workers <= 1) {
            do_range(0, M_u);
        } else {
            slimcv::detail::partition(M_u, workers,
                [&](std::size_t begin, std::size_t end, std::size_t) { do_range(begin, end); });
        }
    };

    std::atomic<bool> had_nan{false};
    auto run_slice = [&](std::int32_t k, const double* prev_costs_ptr,
                         const double* cur_costs_ptr, const double* dp_prev_ptr,
                         double* dp_curr_ptr, std::uint16_t* slice_pred,
                         bool prev_all_finite, bool& next_all_finite) -> bool {
        std::atomic<bool> curr_all_finite{true};
        const std::size_t slice_base = static_cast<std::size_t>(k) * axis_stride;
        const std::size_t prev_slice_base = static_cast<std::size_t>(k - 1) * axis_stride;

        auto process_chunk = [&](std::size_t begin, std::size_t end) {
            const double* SLIMCV_RESTRICT prev_c_r = inner_contiguous ? costs : prev_costs_ptr;
            const double* SLIMCV_RESTRICT cur_c_r = inner_contiguous ? costs : cur_costs_ptr;
            const double* SLIMCV_RESTRICT dp_p_r = dp_prev_ptr;
            double* SLIMCV_RESTRICT dp_c_r = dp_curr_ptr;
            std::uint16_t* SLIMCV_RESTRICT slice_pred_r = slice_pred;
            const std::uint16_t* SLIMCV_RESTRICT vm_r = valid_moves;
            const std::int64_t* SLIMCV_RESTRICT sd_r = slice_deltas;
            bool local_all_finite = true;

            if (rank == 2) {
                const std::int32_t lo = static_cast<std::int32_t>(lower[0]);
                const std::int32_t hi = std::max(lo, static_cast<std::int32_t>(upper[0]));
                const std::int32_t idx_begin = static_cast<std::int32_t>(begin);
                const std::int32_t idx_end = static_cast<std::int32_t>(end);

                const auto eval_boundary_2d = [&](std::int32_t idx) -> bool {
                    const double cur_cost = cur_c_r[idx];
                    if (!(cur_cost >= 0.0 && cur_cost <= kMaxFinite)) {
                        if (reject_nan && !(cur_cost == cur_cost)) {
                            had_nan.store(true, std::memory_order_relaxed);
                            return false;
                        }
                        dp_c_r[idx] = kInfinity;
                        local_all_finite = false;
                        return true;
                    }
                    double best_cost = kInfinity;
                    double best_prev_dp = kInfinity;
                    std::uint16_t best_move = 0;
                    bool is_tied = false;
                    for (std::size_t vi = 0; vi < valid_move_count; ++vi) {
                        const std::uint16_t m = vm_r[vi];
                        const std::int64_t u64 = static_cast<std::int64_t>(idx) - sd_r[m];
                        if (u64 < 0 || u64 >= M) continue;
                        const auto u = static_cast<std::size_t>(u64);
                        const double prev_dp = dp_p_r[u];
                        if (prev_dp < kInfinity) {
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
                    if (best_cost < kInfinity) {
                        slice_pred_r[idx] = static_cast<std::uint16_t>(best_move | (is_tied ? 0x8000u : 0u));
                    } else {
                        local_all_finite = false;
                    }
                    return true;
                };

                const std::int32_t left_end = (idx_end < lo) ? idx_end : lo;
                for (std::int32_t idx = idx_begin; idx < left_end; ++idx) {
                    if (!eval_boundary_2d(idx)) return;
                }

                const std::int32_t mid_begin = (idx_begin > lo) ? idx_begin : lo;
                const std::int32_t mid_end = (idx_end < hi) ? idx_end : hi;
                if (mid_begin < mid_end) {
                    std::int64_t dp_offs_stack[64];
                    std::vector<std::int64_t> dp_offs_heap;
                    std::int64_t* dp_offs = dp_offs_stack;
                    if (valid_move_count > 64) {
                        dp_offs_heap.resize(valid_move_count);
                        dp_offs = dp_offs_heap.data();
                    }
                    for (std::size_t vi = 0; vi < valid_move_count; ++vi) {
                        dp_offs[vi] = -sd_r[vm_r[vi]];
                    }
                    if (prev_all_finite) {
                        run_viterbi_row_avx2<true, false>(
                            mid_begin, mid_end, cur_c_r, prev_c_r, dp_p_r, dp_c_r, slice_pred_r,
                            vm_r, valid_move_count, dp_offs, nullptr,
                            reject_nan, had_nan, local_all_finite);
                    } else {
                        run_viterbi_row_avx2<false, false>(
                            mid_begin, mid_end, cur_c_r, prev_c_r, dp_p_r, dp_c_r, slice_pred_r,
                            vm_r, valid_move_count, dp_offs, nullptr,
                            reject_nan, had_nan, local_all_finite);
                    }
                    if (had_nan.load(std::memory_order_relaxed)) return;
                }

                const std::int32_t right_begin = (idx_begin > hi) ? idx_begin : hi;
                for (std::int32_t idx = right_begin; idx < idx_end; ++idx) {
                    if (!eval_boundary_2d(idx)) return;
                }
            } else {
                const std::int32_t s0 = s[0];
                const std::int32_t lo0 = static_cast<std::int32_t>(lower[0]);
                const std::int32_t hi0 = std::max(lo0, static_cast<std::int32_t>(upper[0]));

                std::array<std::int32_t, 8> coords{};
                std::int32_t rem_idx = static_cast<std::int32_t>(begin);
                std::size_t outer_cost_off = 0;
                for (std::size_t j = 0; j < non_rank; ++j) {
                    coords[j] = rem_idx % s[j];
                    rem_idx /= s[j];
                    if (j > 0 && inner_contiguous) {
                        outer_cost_off += static_cast<std::size_t>(coords[j]) * static_cast<std::size_t>(st[j]);
                    }
                }

                std::uint16_t outer_moves_stack[64];
                std::int64_t dp_offs_stack[64];
                std::int64_t cost_offs_stack[64];
                std::vector<std::uint16_t> outer_moves_heap;
                std::vector<std::int64_t> dp_offs_heap, cost_offs_heap;
                std::uint16_t* outer_buf = outer_moves_stack;
                std::int64_t* dp_offs = dp_offs_stack;
                std::int64_t* cost_offs = cost_offs_stack;
                if (valid_move_count > 64) {
                    outer_moves_heap.resize(valid_move_count);
                    dp_offs_heap.resize(valid_move_count);
                    cost_offs_heap.resize(valid_move_count);
                    outer_buf = outer_moves_heap.data();
                    dp_offs = dp_offs_heap.data();
                    cost_offs = cost_offs_heap.data();
                }

                std::int32_t idx = static_cast<std::int32_t>(begin);
                const std::int32_t idx_end = static_cast<std::int32_t>(end);
                while (idx < idx_end) {
                    const std::int32_t c0_start = coords[0];
                    const std::int32_t run_len = std::min(s0 - c0_start, idx_end - idx);
                    const std::int32_t c0_end = c0_start + run_len;
                    const std::int32_t row_idx = idx - c0_start;

                    bool outer_interior = true;
                    for (std::size_t j = 1; j < non_rank; ++j) {
                        outer_interior &= (static_cast<std::int64_t>(coords[j]) >= lower[j]
                                        && static_cast<std::int64_t>(coords[j]) < upper[j]);
                    }
                    const std::uint16_t* outer_ptr = vm_r;
                    std::size_t outer_count = valid_move_count;
                    if (!outer_interior || lo0 >= hi0) {
                        outer_count = 0;
                        for (std::size_t vi = 0; vi < valid_move_count; ++vi) {
                            const std::uint16_t m = vm_r[vi];
                            bool ok = true;
                            for (std::size_t j = 1; j < non_rank; ++j) {
                                const std::int64_t u = static_cast<std::int64_t>(coords[j])
                                    - non_axis_move_offsets[static_cast<std::size_t>(m) * non_rank + j];
                                if (u < 0 || u >= s[j]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) outer_buf[outer_count++] = m;
                        }
                        outer_ptr = outer_buf;
                    }

                    const double* cur_c_row = inner_contiguous
                        ? (costs + slice_base + outer_cost_off)
                        : (cur_c_r + row_idx);
                    const double* prev_c_row_base = inner_contiguous
                        ? costs
                        : (prev_c_r + row_idx);

                    for (std::size_t vi = 0; vi < outer_count; ++vi) {
                        const std::uint16_t m = outer_ptr[vi];
                        dp_offs[vi] = static_cast<std::int64_t>(row_idx) - sd_r[m];
                        if (inner_contiguous) {
                            std::int64_t c_off = static_cast<std::int64_t>(prev_slice_base + outer_cost_off)
                                - static_cast<std::int64_t>(non_axis_move_offsets[static_cast<std::size_t>(m) * non_rank]);
                            for (std::size_t j = 1; j < non_rank; ++j) {
                                c_off -= static_cast<std::int64_t>(
                                    non_axis_move_offsets[static_cast<std::size_t>(m) * non_rank + j])
                                    * static_cast<std::int64_t>(st[j]);
                            }
                            cost_offs[vi] = c_off;
                        }
                    }

                    const auto eval_nd_boundary = [&](std::int32_t c0) -> bool {
                        const std::int32_t cur_idx = row_idx + c0;
                        const double cur_cost = cur_c_row[c0];
                        if (!(cur_cost >= 0.0 && cur_cost <= kMaxFinite)) {
                            if (reject_nan && !(cur_cost == cur_cost)) {
                                had_nan.store(true, std::memory_order_relaxed);
                                return false;
                            }
                            dp_c_r[cur_idx] = kInfinity;
                            local_all_finite = false;
                            return true;
                        }
                        double best_cost = kInfinity;
                        double best_prev_dp = kInfinity;
                        std::uint16_t best_move = 0;
                        bool is_tied = false;
                        for (std::size_t om = 0; om < outer_count; ++om) {
                            const std::uint16_t m = outer_ptr[om];
                            const std::int64_t uc0 = static_cast<std::int64_t>(c0)
                                - non_axis_move_offsets[static_cast<std::size_t>(m) * non_rank];
                            if (uc0 < 0 || uc0 >= s0) continue;
                            const std::ptrdiff_t dp_off = static_cast<std::ptrdiff_t>(dp_offs[om]) + c0;
                            const double prev_dp = dp_p_r[dp_off];
                            if (prev_dp < kInfinity) {
                                const std::ptrdiff_t c_off = inner_contiguous
                                    ? (static_cast<std::ptrdiff_t>(cost_offs[om]) + c0)
                                    : (static_cast<std::ptrdiff_t>(c0) - static_cast<std::ptrdiff_t>(sd_r[m]));
                                const double cand = prev_dp + abs_branchless(prev_c_row_base[c_off] - cur_cost);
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
                        if (best_cost < kInfinity) {
                            slice_pred_r[cur_idx] = static_cast<std::uint16_t>(best_move | (is_tied ? 0x8000u : 0u));
                        } else {
                            local_all_finite = false;
                        }
                        return true;
                    };

                    if (lo0 < hi0) {
                        const std::int32_t left_end = std::min(c0_end, lo0);
                        std::int32_t c0 = c0_start;
                        for (; c0 < left_end; ++c0) {
                            if (!eval_nd_boundary(c0)) return;
                        }
                        const std::int32_t mid_end = std::min(c0_end, hi0);
                        if (c0 < mid_end) {
                            if (inner_contiguous) {
                                if (prev_all_finite) {
                                    run_viterbi_row_avx2<true, true>(
                                        c0, mid_end, cur_c_row, prev_c_row_base, dp_p_r,
                                        dp_c_r + row_idx, slice_pred_r + row_idx,
                                        outer_ptr, outer_count, dp_offs, cost_offs,
                                        reject_nan, had_nan, local_all_finite);
                                } else {
                                    run_viterbi_row_avx2<false, true>(
                                        c0, mid_end, cur_c_row, prev_c_row_base, dp_p_r,
                                        dp_c_r + row_idx, slice_pred_r + row_idx,
                                        outer_ptr, outer_count, dp_offs, cost_offs,
                                        reject_nan, had_nan, local_all_finite);
                                }
                            } else {
                                if (prev_all_finite) {
                                    run_viterbi_row_avx2<true, false>(
                                        c0, mid_end, cur_c_row, prev_c_r, dp_p_r,
                                        dp_c_r + row_idx, slice_pred_r + row_idx,
                                        outer_ptr, outer_count, dp_offs, cost_offs,
                                        reject_nan, had_nan, local_all_finite);
                                } else {
                                    run_viterbi_row_avx2<false, false>(
                                        c0, mid_end, cur_c_row, prev_c_r, dp_p_r,
                                        dp_c_r + row_idx, slice_pred_r + row_idx,
                                        outer_ptr, outer_count, dp_offs, cost_offs,
                                        reject_nan, had_nan, local_all_finite);
                                }
                            }
                            if (had_nan.load(std::memory_order_relaxed)) return;
                            c0 = mid_end;
                        }
                        for (; c0 < c0_end; ++c0) {
                            if (!eval_nd_boundary(c0)) return;
                        }
                    } else {
                        for (std::int32_t c0 = c0_start; c0 < c0_end; ++c0) {
                            if (!eval_nd_boundary(c0)) return;
                        }
                    }

                    idx += run_len;
                    if (c0_end == s0 && idx < idx_end) {
                        coords[0] = 0;
                        for (std::size_t j = 1; j < non_rank; ++j) {
                            if (++coords[j] < s[j]) {
                                if (inner_contiguous) outer_cost_off += static_cast<std::size_t>(st[j]);
                                break;
                            }
                            if (inner_contiguous) {
                                outer_cost_off -= static_cast<std::size_t>(coords[j] - 1) * static_cast<std::size_t>(st[j]);
                            }
                            coords[j] = 0;
                        }
                    } else {
                        coords[0] = c0_end;
                    }
                }
            }

            if (!local_all_finite) curr_all_finite.store(false, std::memory_order_relaxed);
        };

        if (workers <= 1) {
            process_chunk(0, M_u);
        } else {
            slimcv::detail::partition(M_u, workers,
                [&](std::size_t begin, std::size_t end, std::size_t) { process_chunk(begin, end); });
        }
        next_all_finite = curr_all_finite.load(std::memory_order_relaxed);
        return !had_nan.load(std::memory_order_relaxed);
    };

    double* cur_dp_prev = dp_prev;
    double* cur_dp_curr = dp_curr;
    bool prev_all_finite = true;
    (void)move_count;
    (void)slice_st;

    if (contiguous_slice) {
        if (!init_dp0_span(costs, dp_prev, M, prev_all_finite)) return false;
        for (std::int32_t k = 1; k < L; ++k) {
            const double* prev_c = costs + static_cast<std::size_t>(k - 1) * axis_stride;
            const double* cur_c = costs + static_cast<std::size_t>(k) * axis_stride;
            std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(k - 1) * M_u;
            bool next_all_finite = true;
            if (!run_slice(k, prev_c, cur_c, cur_dp_prev, cur_dp_curr, slice_pred,
                           prev_all_finite, next_all_finite)) {
                return false;
            }
            prev_all_finite = next_all_finite;
            std::swap(cur_dp_prev, cur_dp_curr);
        }
        return true;
    }

    if (inner_contiguous) {
        if (!init_dp0_inner_contiguous(prev_all_finite)) return false;
        for (std::int32_t k = 1; k < L; ++k) {
            std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(k - 1) * M_u;
            bool next_all_finite = true;
            if (!run_slice(k, nullptr, nullptr, cur_dp_prev, cur_dp_curr, slice_pred,
                           prev_all_finite, next_all_finite)) {
                return false;
            }
            prev_all_finite = next_all_finite;
            std::swap(cur_dp_prev, cur_dp_curr);
        }
        return true;
    }

    if (use_strip_transpose) {
        for (std::int32_t k_base = 0; k_base < L; k_base += 8) {
            const std::int32_t strip_len = (L - k_base < 8) ? (L - k_base) : 8;
            transpose_strip(k_base, strip_len);
            if (k_base == 0) {
                if (!init_dp0_span(strip_ptrs[0], dp_prev, M, prev_all_finite)) return false;
                for (std::int32_t j = 1; j < strip_len; ++j) {
                    std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(j - 1) * M_u;
                    bool next_all_finite = true;
                    if (!run_slice(j, strip_ptrs[j - 1], strip_ptrs[j],
                                   cur_dp_prev, cur_dp_curr, slice_pred,
                                   prev_all_finite, next_all_finite)) {
                        return false;
                    }
                    prev_all_finite = next_all_finite;
                    std::swap(cur_dp_prev, cur_dp_curr);
                }
            } else {
                {
                    std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(k_base - 1) * M_u;
                    bool next_all_finite = true;
                    if (!run_slice(k_base, spare_ptr, strip_ptrs[0],
                                   cur_dp_prev, cur_dp_curr, slice_pred,
                                   prev_all_finite, next_all_finite)) {
                        return false;
                    }
                    prev_all_finite = next_all_finite;
                    std::swap(cur_dp_prev, cur_dp_curr);
                }
                for (std::int32_t j = 1; j < strip_len; ++j) {
                    const std::int32_t k = k_base + j;
                    std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(k - 1) * M_u;
                    bool next_all_finite = true;
                    if (!run_slice(k, strip_ptrs[j - 1], strip_ptrs[j],
                                   cur_dp_prev, cur_dp_curr, slice_pred,
                                   prev_all_finite, next_all_finite)) {
                        return false;
                    }
                    prev_all_finite = next_all_finite;
                    std::swap(cur_dp_prev, cur_dp_curr);
                }
            }
            std::swap(spare_ptr, strip_ptrs[strip_len - 1]);
        }
        return true;
    }

    // Large M (> 64MB strip budget) or general strided fallback: gather 1 slice at a time and run AVX2 DP.
    if (!init_dp0_gather(prev_all_finite)) return false;
    double* prev_c = spare_ptr;
    double* cur_c = strip_ptrs[0];
    for (std::int32_t k = 1; k < L; ++k) {
        const std::size_t slice_base = static_cast<std::size_t>(k) * axis_stride;
        if (axis_stride == 1) {
            for (std::int32_t idx = 0; idx < M; ++idx) {
                cur_c[idx] = costs[slice_base + static_cast<std::size_t>(idx) * L_u];
            }
        } else {
            std::array<std::int32_t, 8> coords{};
            std::size_t node = slice_base;
            for (std::int32_t idx = 0; idx < M; ++idx) {
                cur_c[idx] = costs[node];
                for (std::size_t j = 0; j < non_rank; ++j) {
                    if (++coords[j] < s[j]) {
                        node += static_cast<std::size_t>(st[j]);
                        break;
                    }
                    node -= static_cast<std::size_t>(coords[j] - 1) * static_cast<std::size_t>(st[j]);
                    coords[j] = 0;
                }
            }
        }
        std::uint16_t* slice_pred = pred_tied + static_cast<std::size_t>(k - 1) * M_u;
        bool next_all_finite = true;
        if (!run_slice(k, prev_c, cur_c, cur_dp_prev, cur_dp_curr, slice_pred,
                       prev_all_finite, next_all_finite)) {
            return false;
        }
        prev_all_finite = next_all_finite;
        std::swap(cur_dp_prev, cur_dp_curr);
        std::swap(prev_c, cur_c);
    }
    return true;
}

} // namespace slimcv::detail
#endif
