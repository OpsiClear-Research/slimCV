#include "slimcv/remove_objects_by_distance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

using Coordinates = std::array<std::size_t, object_distance_max_rank>;

struct Layout {
    const std::size_t* shape;
    Coordinates stride{};
};

// Links are one-based point indices; even a boundary at every site fits.
static_assert(object_distance_max_elements <= std::numeric_limits<std::uint32_t>::max());

struct Object {
    std::size_t count = 0;
    std::uint32_t first = 0;
    bool removed = false;
};

struct Point {
    std::array<double, object_distance_max_rank> coordinates{};
    std::uint32_t next = 0;
    std::uint32_t label = 0;
};

// Among pairs attaining the minimum distance between two labels, choose
// one with fewest grid steps. Moving either endpoint one axis step toward
// the other cannot increase any supported weighted norm. Its label must
// therefore change, even for Chebyshev ties: both endpoints are face sites.
template<class T>
bool is_boundary(const T* labels, std::size_t index, const Coordinates& where,
                 const Layout& layout, std::size_t rank) {
    const T label = labels[index];
    for (std::size_t axis = 0; axis < rank; ++axis) {
        if ((where[axis] && labels[index - layout.stride[axis]] != label) ||
            (where[axis] + 1 < layout.shape[axis] && labels[index + layout.stride[axis]] != label))
            return true;
    }
    return false;
}

// Median partitioning stores the spatial tree in the point vector itself.
// Each leaf is a small contiguous neighborhood.
constexpr std::ptrdiff_t leaf_size = 16;

using Points = std::vector<Point>;

constexpr std::uint32_t mixed_labels = std::numeric_limits<std::uint32_t>::max();

struct TreeNode {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::size_t mid = 0;
    std::size_t left = 0;
    std::size_t right = 0;
    // 0: all objects in subtree removed; >0 && <mixed_labels: single active label; mixed_labels: >=2 labels.
    std::uint32_t state = 0;
};

std::uint32_t combine_state(std::uint32_t a, std::uint32_t b) {
    if (a == 0) return b;
    if (b == 0) return a;
    return a == b ? a : mixed_labels;
}

std::size_t build_tree(Points& points, std::vector<TreeNode>& nodes,
                       std::size_t first, std::size_t last, std::size_t axis, std::size_t rank) {
    const auto id = nodes.size();
    nodes.emplace_back();
    const auto size = last - first;
    if (size <= static_cast<std::size_t>(leaf_size)) {
        std::uint32_t state = 0;
        for (std::size_t i = first; i < last; ++i)
            state = combine_state(state, points[i].label);
        nodes[id] = {first, last, 0, 0, 0, state};
        return id;
    }
    const auto mid = first + size / 2;
    std::nth_element(points.begin() + static_cast<std::ptrdiff_t>(first),
                     points.begin() + static_cast<std::ptrdiff_t>(mid),
                     points.begin() + static_cast<std::ptrdiff_t>(last),
                     [axis](const Point& a, const Point& b) {
                         return a.coordinates[axis] < b.coordinates[axis];
                     });
    const auto next_axis = axis + 1 == rank ? std::size_t{0} : axis + 1;
    const auto left = build_tree(points, nodes, first, mid, next_axis, rank);
    const auto right = build_tree(points, nodes, mid + 1, last, next_axis, rank);
    const auto state = combine_state(combine_state(nodes[left].state, nodes[right].state),
                                     points[mid].label);
    nodes[id] = {first, last, mid, left, right, state};
    return id;
}

template<std::size_t Rank, ObjectDistanceNorm Norm>
struct Neighborhood {
    double radius;
    double cutoff;
    const Points& points;
    std::vector<TreeNode>& nodes;
    std::vector<Object>& objects;
    std::size_t remaining;

    bool contains(const Point& center, const Point& neighbor) const {
        double d = 0;
        for (std::size_t axis = 0; axis < Rank; ++axis) {
            const double delta = std::abs(center.coordinates[axis] - neighbor.coordinates[axis]);
            if constexpr (Norm == ObjectDistanceNorm::manhattan)
                d += delta;
            else if constexpr (Norm == ObjectDistanceNorm::euclidean)
                d += delta * delta;
            else
                d = std::max(d, delta);
        }
        return d <= cutoff;
    }

    void consider(const Point& center, const Point& neighbor) {
        auto& candidate = objects[neighbor.label];
        if (neighbor.label != center.label && !candidate.removed && contains(center, neighbor)) {
            candidate.removed = true;
            --remaining;
        }
    }

    void remove_neighbors(const Point& center, std::size_t node_id, std::size_t axis) {
        if (remaining <= 1)
            return;
        auto& node = nodes[node_id];
        if (node.state == 0)
            return;
        if (node.state != mixed_labels) {
            if (objects[node.state].removed) {
                node.state = 0;
                return;
            }
            if (node.state == center.label)
                return;
        }
        if (node.left == 0) {
            std::uint32_t live = 0;
            bool mixed = false;
            for (std::size_t i = node.begin; i < node.end; ++i) {
                const auto& pt = points[i];
                auto& cand = objects[pt.label];
                if (cand.removed)
                    continue;
                if (pt.label != center.label && contains(center, pt)) {
                    cand.removed = true;
                    --remaining;
                    if (node.state != mixed_labels) {
                        node.state = 0;
                        return;
                    }
                    if (remaining <= 1)
                        return;
                    continue;
                }
                if (live == 0) live = pt.label;
                else if (live != pt.label) mixed = true;
            }
            node.state = mixed ? mixed_labels : live;
            return;
        }

        const auto& mid_pt = points[node.mid];
        const double delta = center.coordinates[axis] - mid_pt.coordinates[axis];
        const std::size_t next_axis = (axis + 1 == Rank) ? 0 : axis + 1;
        if (std::abs(delta) <= radius)
            consider(center, mid_pt);
        if (delta <= radius)
            remove_neighbors(center, node.left, next_axis);
        if (delta >= -radius)
            remove_neighbors(center, node.right, next_axis);
        const auto ls = nodes[node.left].state;
        const auto rs = nodes[node.right].state;
        const auto ms = objects[mid_pt.label].removed ? std::uint32_t{0} : mid_pt.label;
        node.state = combine_state(combine_state(ls, rs), ms);
    }

    void run(const std::vector<std::uint32_t>& order) {
        for (const auto label : order) {
            if (remaining <= 1)
                break;
            const auto& object = objects[label];
            if (!object.removed) {
                for (auto next = object.first; next && remaining > 1;) {
                    const auto& point = points[next - 1];
                    remove_neighbors(point, 0, 0);
                    next = point.next;
                }
            }
        }
    }
};

template<std::size_t Rank>
void dispatch_norm(ObjectDistanceNorm norm, double min_distance, const Points& points,
                   std::vector<TreeNode>& nodes, std::vector<Object>& objects,
                   const std::vector<std::uint32_t>& order) {
    switch (norm) {
    case ObjectDistanceNorm::manhattan:
        Neighborhood<Rank, ObjectDistanceNorm::manhattan>{
            min_distance, min_distance, points, nodes, objects, order.size()}.run(order);
        break;
    case ObjectDistanceNorm::euclidean:
        Neighborhood<Rank, ObjectDistanceNorm::euclidean>{
            min_distance, min_distance * min_distance, points, nodes, objects, order.size()}.run(order);
        break;
    case ObjectDistanceNorm::chebyshev:
        Neighborhood<Rank, ObjectDistanceNorm::chebyshev>{
            min_distance, min_distance, points, nodes, objects, order.size()}.run(order);
        break;
    }
}

}  // namespace

template<class T>
bool remove_objects_by_distance_into(
    const T* labels, std::size_t label_count, std::size_t rank,
    const std::size_t* shape, const double* spacing, double min_distance,
    ObjectDistanceNorm norm, const double* priority, std::size_t priority_count,
    T* output, std::size_t output_count) {
    if (!labels || !shape || !spacing || !output || rank == 0 || rank > object_distance_max_rank ||
        label_count != output_count || label_count > object_distance_max_elements ||
        !(0 <= min_distance && min_distance <= 1048576) ||
        (!priority && priority_count != 0) ||
        (norm != ObjectDistanceNorm::manhattan && norm != ObjectDistanceNorm::euclidean &&
         norm != ObjectDistanceNorm::chebyshev))
        throw std::invalid_argument("invalid object distance descriptor");

    Layout layout{shape};
    std::size_t size = 1;
    for (std::size_t axis = rank; axis-- > 0;) {
        if (shape[axis] == 0 || shape[axis] > object_distance_max_extent ||
            size > object_distance_max_elements / shape[axis])
            throw std::invalid_argument("unsupported object distance shape");
        const double factor = spacing[axis];
        if (!(1.0 / 16 <= factor && factor <= 16) || std::trunc(factor * 16) != factor * 16)
            throw std::invalid_argument("unsupported object distance spacing");
        layout.stride[axis] = size;
        size *= shape[axis];
    }
    if (size != label_count)
        throw std::invalid_argument("object distance span does not match shape");

    std::size_t max_label = 0;
    for (std::size_t index = 0; index < size; ++index) {
        const T label = labels[index];
        if constexpr (std::is_signed_v<T>) {
            if (label < 0)
                return false;
        }
        if (static_cast<std::uint64_t>(label) > object_distance_max_label)
            return false;
        max_label = std::max(max_label, static_cast<std::size_t>(label));
    }
    if (max_label <= 1 && !priority) {
        std::copy_n(labels, size, output);
        return true;
    }

    std::vector<Object> objects(max_label + 1);
    Points points;
    Coordinates where{};
    Point site;
    const std::size_t last = rank - 1;
    for (std::size_t index = 0; index < size;) {
        for (where[last] = 0; where[last] < shape[last]; ++where[last], ++index) {
            const auto label = static_cast<std::uint32_t>(labels[index]);
            if (!label)
                continue;
            auto& object = objects[label];
            if (priority && !object.count &&
                (label >= priority_count || !std::isfinite(priority[label])))
                return false;
            ++object.count;
            if (!is_boundary(labels, index, where, layout, rank))
                continue;
            site.label = label;
            site.coordinates[last] = static_cast<double>(where[last]) * spacing[last];
            points.push_back(site);
        }
        // Advance the outer coordinates once per contiguous line. All sites
        // share one spatial tree, including sites on different outer planes.
        for (std::size_t axis = last; axis > 0;) {
            --axis;
            if (++where[axis] < shape[axis]) {
                site.coordinates[axis] = static_cast<double>(where[axis]) * spacing[axis];
                break;
            }
            where[axis] = 0;
            site.coordinates[axis] = 0;
        }
    }
    if (points.empty()) {
        std::copy_n(labels, size, output);
        return true;
    }

    std::vector<TreeNode> nodes;
    nodes.reserve((points.size() / static_cast<std::size_t>(leaf_size) + 2) * 2);
    build_tree(points, nodes, 0, points.size(), 0, rank);
    std::vector<std::uint32_t> order;
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto& point = points[i];
        auto& object = objects[point.label];
        if (object.first == 0)
            order.push_back(point.label);
        point.next = object.first;
        object.first = static_cast<std::uint32_t>(i + 1);
    }
    const auto score = [&](std::uint32_t id) {
        return priority ? priority[id] : static_cast<double>(objects[id].count);
    };
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        const double left = score(a), right = score(b);
        return left == right ? a > b : left > right;
    });

    if (rank == 1) dispatch_norm<1>(norm, min_distance, points, nodes, objects, order);
    else if (rank == 2) dispatch_norm<2>(norm, min_distance, points, nodes, objects, order);
    else if (rank == 3) dispatch_norm<3>(norm, min_distance, points, nodes, objects, order);
    else dispatch_norm<4>(norm, min_distance, points, nodes, objects, order);
    for (std::size_t index = 0; index < size; ++index) {
        const T label = labels[index];
        output[index] = objects[static_cast<std::size_t>(label)].removed ? T(0) : label;
    }
    return true;
}

#define SLIMCV_DISTANCE_INSTANTIATE(T)                                                    \
    template bool remove_objects_by_distance_into(                                          \
        const T*, std::size_t, std::size_t, const std::size_t*, const double*, double,        \
        ObjectDistanceNorm, const double*, std::size_t, T*, std::size_t)
SLIMCV_DISTANCE_INSTANTIATE(std::int8_t);
SLIMCV_DISTANCE_INSTANTIATE(std::uint8_t);
SLIMCV_DISTANCE_INSTANTIATE(std::int16_t);
SLIMCV_DISTANCE_INSTANTIATE(std::uint16_t);
SLIMCV_DISTANCE_INSTANTIATE(std::int32_t);
SLIMCV_DISTANCE_INSTANTIATE(std::uint32_t);
SLIMCV_DISTANCE_INSTANTIATE(std::int64_t);
SLIMCV_DISTANCE_INSTANTIATE(std::uint64_t);
#undef SLIMCV_DISTANCE_INSTANTIATE

}  // namespace slimcv
