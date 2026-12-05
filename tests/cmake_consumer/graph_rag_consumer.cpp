#include <slimcv/graph_rag.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace slimcv::graph_rag;
    const Label labels[]{2, 2, 0, 1, 1, 0};
    const auto edges = adjacency(labels, {2, 3}, 1);
    if (edges.size() != 3 || edges[0].first != 2 || edges[0].second != 1 ||
        edges[1].first != 2 || edges[1].second != 0 ||
        edges[2].first != 1 || edges[2].second != 0) {
        return 1;
    }
    const double rgb[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 1, 1, 2, 2, 2, 3, 4, 5};
    const auto regions = region_colors(labels, rgb, 6, 3);
    if (regions[0].count != 2 || regions[0].total != std::array<double, 3>{10, 12, 14} ||
        regions[2].total != std::array<double, 3>{5, 7, 9}) {
        return 2;
    }
    const double weights[]{1, 2, 3, 4, 5, 6};
    const auto border = boundary(labels, weights, {2, 3}, 1, false);
    if (border.size() != 3 || border[0].edge.first != 0 || border[0].edge.second != 1 ||
        border[0].count != 2 || border[0].total != 11) {
        return 3;
    }

    const std::vector<std::size_t> shape{2, 3};
    const auto counts = boundary_sample_counts(labels, shape, 1);
    if (counts != std::array<std::size_t, 2>{3, 4}) {
        return 7;
    }
    std::array<std::int64_t, 7> first{}, second{};
    std::array<double, 7> samples{};
    write_boundary_values(labels, weights, shape, 1, counts, first.data(), second.data(),
                          samples.data(), true);
    if (first != std::array<std::int64_t, 7>{1, 0, 0, 0, 1, 1, 0} ||
        second != std::array<std::int64_t, 7>{2, 2, 1, 2, 2, 2, 1} ||
        samples != std::array<double, 7>{1, 2, 5, 3, 4, 5, 6}) {
        return 8;
    }
    const BoundaryExtract extracted = extract_boundary_values(labels, shape, 1);
    if (extracted.extent != 3 ||
        extracted.lo_first != std::vector<Label>{1, 0, 0} ||
        extracted.lo_second != std::vector<Label>{2, 2, 1} ||
        extracted.lo_pixels != std::vector<std::size_t>{0, 1, 4} ||
        extracted.hi_first != std::vector<Label>{0, 1, 1, 0} ||
        extracted.hi_second != std::vector<Label>{2, 2, 2, 1} ||
        extracted.hi_pixels != std::vector<std::size_t>{2, 3, 4, 5} ||
        extracted.edge_first != std::vector<Label>{0, 0, 1} ||
        extracted.edge_second != std::vector<Label>{1, 2, 2} ||
        extracted.edge_counts != std::vector<std::size_t>{2, 2, 3}) {
        return 9;
    }

    const auto check_csr = [&](const auto* ids, auto expected_indices, bool wide) {
        auto layout = boundary_csr_counts(ids, shape, 1);
        if (layout.total != 7 || layout.extent != 3 ||
            layout.indptr != std::vector<std::size_t>{0, 4, 7, 7} ||
            layout.lo_cursor != std::vector<std::size_t>{0, 4, 7} ||
            layout.hi_cursor != std::vector<std::size_t>{2, 5, 7}) {
            return false;
        }
        decltype(expected_indices) csr_indices{};
        std::array<double, 7> csr_values{};
        fill_boundary_csr(ids, weights, shape, 1, layout, sizeof(double), wide,
                          csr_indices.data(), csr_values.data());
        return csr_indices == expected_indices &&
               csr_values == std::array<double, 7>{2, 5, 3, 6, 1, 4, 5};
    };
    const std::uint16_t narrow_labels[]{2, 2, 0, 1, 1, 0};
    if (!check_csr(narrow_labels, std::array<std::int32_t, 7>{2, 1, 2, 1, 2, 2, 2}, false) ||
        !check_csr(labels, std::array<std::int64_t, 7>{2, 1, 2, 1, 2, 2, 2}, true)) {
        return 10;
    }

    const auto centers = centroids(labels, 2, 3, 3);
    if (centers != std::vector<std::array<Label, 2>>{{1, 0}, {0, 0}} ||
        components(5, {{2, 3}, {1, 2}}) != std::vector<Label>{0, 1, 1, 1, 2}) {
        return 4;
    }
    const std::int32_t offsets[]{0, 1, 1, 2};
    const std::int32_t indices[]{1, 1};
    const double costs[]{2, 3};
    if (central_distances(3, offsets, indices, costs, 2) != std::vector<double>{7, 5, 8}) {
        return 5;
    }
    const double eig[]{-1, 0, 1};
    const double degrees[]{2, 3, 2};
    const std::int32_t columns[]{0, 2, 5, 7};
    const std::int32_t rows[]{0, 1, 0, 1, 2, 1, 2};
    const double similarity[]{1, 1, 1, 1, 1, 1, 1};
    const auto cut = spectral_cut(eig, degrees, 3, columns, rows, similarity, 2);
    if (cut.mask != std::vector<std::uint8_t>{0, 1, 1} || cut.cost != 0.7) {
        return 6;
    }

    const Label huge_labels[]{0, Label{1} << 25, 0, 0};
    bool threw_csr_bound = false;
    try {
        (void)boundary_csr_counts(huge_labels, {2, 2}, 1);
    } catch (const std::invalid_argument&) {
        threw_csr_bound = true;
    }
    if (!threw_csr_bound) {
        return 11;
    }
    const std::int32_t bad_columns[]{0, 2, 5, 7};
    const std::int32_t bad_rows[]{0, 99, 0, 1, 2, 1, 2};
    const auto bad_cut = spectral_cut(eig, degrees, 3, bad_columns, bad_rows, similarity, 2);
    if (!std::isinf(bad_cut.cost)) {
        return 12;
    }
    std::cout << "graph_rag consumer passed\n";
}
