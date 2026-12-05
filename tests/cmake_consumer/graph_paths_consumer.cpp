#include <slimcv/graph_paths.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main() {
    namespace graph = slimcv::graph_paths;
    const std::array<double, 6> image{1, 100, 2, 100, 3, 4};
    const auto offsets = graph::lattice_offsets(2, 1);
    const graph::Grid grid({2, 3}, offsets, {1, 2, 2, 1});
    std::array<double, 6> distance{};
    std::array<graph::Offset, 6> predecessor{};
    const graph::Search geometric{graph::Cost::geometric, true, true};
    auto end = graph::find_costs(grid, image.data(), {0}, {5}, geometric, distance.data(),
                                 predecessor.data());
    if (end != 5 || distance[5] != 11.5 ||
        graph::traceback(grid, distance.data(), predecessor.data(), end) != graph::Shape{0, 2, 4, 5}) {
        return 1;
    }
    graph::Hooks hooks;
    int meetings = 0;
    hooks.connect = [&](graph::Index left, graph::Index right, graph::Index,
                        graph::Index, double, double) {
        if (left != right) ++meetings;
    };
    const graph::Search connect{graph::Cost::connect};
    graph::find_costs(grid, image.data(), {0, 5}, {}, connect, distance.data(),
                      predecessor.data(), hooks);
    if (meetings == 0 || distance[0] != 1 || distance[5] != 4) return 2;

    const graph::Grid directed({2, 3}, {{0, 1}}, {1});
    const auto path = graph::shortest_path(directed, image.data(), 1);
    if (path.first != graph::Shape{0, 2, 4} || path.second != 2) return 3;

    const graph::Grid pixels({2, 3}, offsets, {1, 2, 2, 1}, true);
    const std::uint8_t mask[]{1, 1, 0, 1, 0, 2};
    const auto edges = graph::pixel_edges(pixels, mask);
    if (edges.nodes != graph::Shape{0, 1, 3, 5} ||
        edges.indptr != graph::Shape{0, 2, 3, 4, 4} ||
        edges.indices != graph::Shape{1, 2, 0, 0} ||
        edges.distances != std::vector<double>{2, 1, 2, 1}) {
        return 4;
    }

    const graph::Shape expected_route{0, 2, 4, 5};
    const auto lazy = graph::route_path(grid, image.data(), 0, 5, false);
    if (lazy.first != expected_route || lazy.second != 10.0) return 5;

    // Both neighbors of node 0 have cost 2. The minimum route to node 5 is unique.
    const std::array<double, 6> tied_image{-0.0, 2, 2, 8, 3, 4};
    const auto tied = graph::route_path(grid, tied_image.data(), 0, 5, false);
    if (tied.first != expected_route || tied.second != 9.0) return 6;

    if (graph::route_path(grid, image.data(), 0, 5, false) != lazy) return 7;

    // O(1) start == end checks for both geometric and destination modes.
    const auto self_dest = graph::route_path(grid, image.data(), 0, 0, false);
    if (self_dest.first != graph::Shape{0} || self_dest.second != 1.0) return 8;
    const auto self_geom = graph::route_path(grid, image.data(), 0, 0, true);
    if (self_geom.first != graph::Shape{0} || self_geom.second != 0.0) return 9;

    // Direct C++ SDK bounds checks in pixel_indptr and pixel_fill.
    std::array<graph::Index, 7> bad_indptr{};
    try {
        graph::pixel_indptr(pixels, {}, 5, bad_indptr.data());
        return 10;
    } catch (const std::invalid_argument&) {}
    try {
        const graph::Shape bad_ids{0, 1};
        graph::pixel_indptr(pixels, bad_ids, 2, bad_indptr.data());
        return 11;
    } catch (const std::invalid_argument&) {}
    try {
        graph::pixel_indptr(pixels, {}, 6, static_cast<graph::Index*>(nullptr));
        return 12;
    } catch (const std::invalid_argument&) {}
    try {
        graph::pixel_fill(pixels, {}, bad_indptr.data(), nullptr, bad_indptr.data(), nullptr);
        return 13;
    } catch (const std::invalid_argument&) {}
}
