#pragma once

#include "slimcv/graph_rag.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace slimcv::graph_rag {

struct CompactBoundarySample {
    std::uint32_t first;
    std::uint32_t second;
    std::uint32_t pixel;
};

struct BoundaryCsrSamples {
    std::vector<BoundarySample> lo_samples;
    std::vector<BoundarySample> hi_samples;
    std::vector<CompactBoundarySample> lo_compact;
    std::vector<CompactBoundarySample> hi_compact;
    std::vector<std::size_t> lo_counts;
    std::vector<std::size_t> hi_counts;
    Label max_high = 0;
    std::size_t label_bound = std::size_t{1} << 24;
    bool compact = false;
    bool has_samples = false;
    bool has_negative = false;
    bool exceeds_bound = false;
    bool overflows_max = false;
};

// Compile this helper separately in the scalar and AVX2 translation units.
static inline bool record_csr_sample(std::int64_t f, std::int64_t s, std::size_t pixel,
                                     bool is_hi, BoundaryCsrSamples& state) {
    if (f < 0 || s < 0) [[unlikely]] {
        state.has_negative = true;
        return false;
    }
    constexpr auto max_label = std::numeric_limits<std::int64_t>::max();
    if (f == max_label || s == max_label) [[unlikely]] {
        state.overflows_max = true;
        return false;
    }
    const auto bound = static_cast<std::int64_t>(state.label_bound);
    if (f >= bound || s >= bound) [[unlikely]] {
        state.exceeds_bound = true;
        return false;
    }

    const auto row = static_cast<std::size_t>(f);
    auto& counts = is_hi ? state.hi_counts : state.lo_counts;
    if (row >= counts.size()) {
        const auto cap = std::min(state.label_bound,
                                  std::max(row + 1, std::max(state.lo_counts.size(),
                                                             state.hi_counts.size()) * 2));
        state.lo_counts.resize(cap, 0);
        state.hi_counts.resize(cap, 0);
    }
    ++counts[row];
    if (!state.has_samples || s > state.max_high) {
        state.max_high = s;
        state.has_samples = true;
    }
    if (state.compact) {
        auto& samples = is_hi ? state.hi_compact : state.lo_compact;
        samples.push_back(CompactBoundarySample{
            static_cast<std::uint32_t>(f),
            static_cast<std::uint32_t>(s),
            static_cast<std::uint32_t>(pixel)});
    } else {
        auto& samples = is_hi ? state.hi_samples : state.lo_samples;
        samples.push_back(BoundarySample{{f, s}, pixel});
    }
    return true;
}

} // namespace slimcv::graph_rag
