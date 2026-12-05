#pragma once

#include "slimcv/graph_rag.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace slimcv::graph_rag {

inline bool edge_equal(const Edge& a, const Edge& b) {
    return a.first == b.first && a.second == b.second;
}

inline std::size_t edge_hash(const Edge& edge) {
    const auto a = std::hash<Label>{}(edge.first);
    const auto b = std::hash<Label>{}(edge.second);
    return a ^ (b + std::size_t{0x9e3779b9} + (a << 6) + (a >> 2));
}

inline Edge ordered_edge(Label a, Label b) {
    return {std::min(a, b), std::max(a, b)};
}

struct EdgeSet {
    std::vector<Edge> edges;
    std::vector<std::size_t> table;
    Edge last{0, 0};

    EdgeSet() : table(64, 0) {}

    std::size_t slot_for(const Edge& key) const {
        auto hash = static_cast<std::uint64_t>(edge_hash(key));
        hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
        std::size_t slot = (hash ^ (hash >> 31)) & (table.size() - 1);
        while (table[slot]) {
            const auto& edge = edges[table[slot] - 1];
            if (edge_equal(key, ordered_edge(edge.first, edge.second))) break;
            slot = (slot + 1) & (table.size() - 1);
        }
        return slot;
    }

    void add(Label a, Label b) {
        if (a == b) return;
        const auto key = ordered_edge(a, b);
        if (edge_equal(key, last)) return;
        last = key;
        if (edges.size() == table.size() / 2) {
            table.assign(table.size() * 2, 0);
            for (std::size_t n = 0; n < edges.size(); ++n) {
                table[slot_for(ordered_edge(edges[n].first, edges[n].second))] = n + 1;
            }
        }
        const auto slot = slot_for(key);
        if (!table[slot]) {
            edges.push_back({a, b});
            table[slot] = edges.size();
        }
    }
};

inline bool valid_csc(std::size_t nodes, const std::int32_t* offsets, const std::int32_t* indices) {
    if (offsets[0] != 0) return false;
    for (std::size_t col = 0; col < nodes; ++col) {
        if (offsets[col] > offsets[col + 1]) return false;
        for (auto k = offsets[col]; k < offsets[col + 1]; ++k) {
            if (indices[k] < 0 || static_cast<std::size_t>(indices[k]) >= nodes) return false;
        }
    }
    return true;
}

std::vector<std::size_t> component_order(const std::vector<Label>& components);

bool build_normalized_laplacian(std::size_t nodes,
                                const std::int32_t* w_offsets,
                                const std::int32_t* w_indices,
                                const double* w_weights,
                                std::vector<double>& degrees,
                                std::vector<std::int32_t>& lap_offsets,
                                std::vector<std::int32_t>& lap_indices,
                                std::vector<double>& lap_values);

bool fiedler_or_component_cut(std::size_t nodes,
                              const std::int32_t* lap_offsets,
                              const std::int32_t* lap_indices,
                              const double* lap_values,
                              const std::int32_t* w_offsets,
                              const std::int32_t* w_indices,
                              const double* w_weights,
                              const double* degrees,
                              const double* v0,
                              std::size_t cuts,
                              double thresh,
                              SpectralCut& cut);

} // namespace slimcv::graph_rag
