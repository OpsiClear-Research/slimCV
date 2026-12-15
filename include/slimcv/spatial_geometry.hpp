#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv::spatial {

// Shewchuk adaptive exact geometric predicates.
// For finite binary64 coordinates (round-to-nearest, gradual underflow),
// orient2d is positive for counter-clockwise (pa, pb, pc), negative for
// clockwise, and zero exactly for collinear points. Only the sign is exact;
// a nonzero magnitude outside binary64 range saturates to denorm_min or max.
double orient2d(const double* pa, const double* pb, const double* pc) noexcept;

// incircle > 0 iff pd lies strictly inside circumcircle(pa, pb, pc) when (pa, pb, pc) is CCW.
double incircle(const double* pa, const double* pb, const double* pc, const double* pd) noexcept;

// orient3d < 0 iff pd lies on the positive normal side ((pb-pa) x (pc-pa)) of plane (pa, pb, pc).
double orient3d(const double* pa, const double* pb, const double* pc, const double* pd) noexcept;

// Fast O(K log K) 2D Delaunay triangulation returning CCW vertex index triples.
// Returns empty vector if points are invalid, < 3, or collinear.
std::vector<std::array<std::int32_t, 3>> delaunay_2d_fast(
    const double* points,
    std::size_t num_points);

class Delaunay2D {
public:
    Delaunay2D(const double* points, std::size_t num_points);

    std::size_t num_points() const noexcept { return num_points_; }
    std::size_t num_simplices() const noexcept { return simplices_.size() / 3; }

    const std::vector<double>& points() const noexcept { return points_; }
    const std::vector<std::int64_t>& simplices() const noexcept { return simplices_; }
    const std::vector<std::int64_t>& neighbors() const noexcept { return neighbors_; }

    std::int64_t find_simplex_one(double x, double y) const noexcept;
    void find_simplex(const double* queries, std::size_t num_queries, std::int64_t* out_simplices) const;

private:
    struct BVHNode {
        double min_x = 0.0;
        double min_y = 0.0;
        double max_x = 0.0;
        double max_y = 0.0;
        std::int32_t left = -1;
        std::int32_t right = -1;
        std::uint32_t start = 0;
        std::uint32_t count = 0;
    };

    void build_bvh();

    std::size_t num_points_ = 0;
    std::vector<double> points_;
    std::vector<std::int64_t> simplices_;
    std::vector<std::int64_t> neighbors_;
    std::vector<std::int64_t> bvh_tri_ids_;
    std::vector<BVHNode> bvh_nodes_;
};

class Voronoi2D {
public:
    Voronoi2D(const double* points, std::size_t num_points);

    std::size_t num_points() const noexcept { return num_points_; }
    std::size_t num_vertices() const noexcept { return vertices_.size() / 2; }
    std::size_t num_ridges() const noexcept { return ridge_vertices_.size(); }

    const std::vector<double>& points() const noexcept { return points_; }
    const std::vector<double>& vertices() const noexcept { return vertices_; }
    const std::vector<std::vector<std::int64_t>>& regions() const noexcept { return regions_; }
    const std::vector<std::int64_t>& ridge_points() const noexcept { return ridge_points_; }
    const std::vector<std::array<std::int64_t, 2>>& ridge_vertices() const noexcept { return ridge_vertices_; }

private:
    std::size_t num_points_ = 0;
    std::vector<double> points_;
    std::vector<double> vertices_;
    std::vector<std::vector<std::int64_t>> regions_;
    std::vector<std::int64_t> ridge_points_;
    std::vector<std::array<std::int64_t, 2>> ridge_vertices_;
};

class ConvexHullND {
public:
    ConvexHullND(const double* points, std::size_t num_points, std::size_t dim);

    std::size_t dim() const noexcept { return dim_; }
    std::size_t num_points() const noexcept { return num_points_; }
    std::size_t num_simplices() const noexcept { return dim_ ? (simplices_.size() / dim_) : 0; }

    const std::vector<double>& points() const noexcept { return points_; }
    const std::vector<std::int64_t>& vertices() const noexcept { return vertices_; }
    const std::vector<std::int64_t>& simplices() const noexcept { return simplices_; }

    double area() const noexcept { return area_; }
    double volume() const noexcept { return volume_; }

private:
    void build_2d();
    void build_3d();

    std::size_t num_points_ = 0;
    std::size_t dim_ = 0;
    std::vector<double> points_;
    std::vector<std::int64_t> vertices_;
    std::vector<std::int64_t> simplices_;
    double area_ = 0.0;
    double volume_ = 0.0;
};

} // namespace slimcv::spatial
