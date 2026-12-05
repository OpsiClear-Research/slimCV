#pragma once

#include "slimcv/image.hpp"

#include <functional>
#include <limits>

namespace slimcv::graph_paths {

namespace detail {
struct GridAccess;
}

using Index = std::int32_t;
using Offset = std::int16_t;
using Shape = std::vector<Index>;
using Offsets = std::vector<Shape>;

// The grid uses Fortran-order indices by default, including in callbacks.
class Grid {
public:
    Grid(Shape shape, Offsets offsets, std::vector<double> lengths, bool row_major = false);

    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }
    const Offsets& offsets() const { return offsets_; }
    Index size() const { return size_; }
    Shape coordinates(Index index) const;
    void coordinates(Index index, Index* point) const;
    Index delta(std::size_t move) const { return deltas_[move]; }
    double length(std::size_t move) const { return lengths_[move]; }
    std::uint64_t moves_2d(Index x, Index y) const { return axis_moves_[0][x] & axis_moves_[1][y]; }
    std::uint64_t move_mask(const Index* point) const;
    bool has_move_masks() const { return !axis_moves_[0].empty(); }
    bool contains_move(const Index* point, std::size_t move) const;

private:
    friend struct detail::GridAccess;
    Index divide(Index index, std::size_t axis) const;

    Shape shape_, strides_, deltas_;
    Offsets offsets_;
    std::vector<double> lengths_;
    Index size_ = 1;
    std::array<std::vector<std::uint64_t>, 3> axis_moves_;
    std::array<std::uint32_t, 9> reciprocals_;
    std::array<unsigned, 9> shifts_, storage_axes_;
};

Offsets lattice_offsets(std::size_t dimensions, int connectivity);

enum class Cost { destination, geometric, connect, difference };

struct Hooks {
    std::function<int(Index, double)> goal;
    std::function<double(double, double, double)> travel;
    std::function<void(Index, Index, double)> examine;
    std::function<void(Index, Index, double)> update;
    std::function<void(Index, Index, Index, Index, double, double)> connect;
};

struct Search {
    Cost cost = Cost::destination;
    bool all_ends = true;
    bool use_ends = false;
    std::ptrdiff_t max_visits = std::numeric_limits<std::ptrdiff_t>::max();
    double step_cost = std::numeric_limits<double>::infinity();
};

// Buffers have grid.size() elements and must not overlap. Returns the last
// matched end index, or -1. The caller supplies initialized grid coordinates
// as bounded flat indices.
Index find_costs(const Grid& grid, const double* costs, const Shape& starts,
                 const Shape& ends, const Search& options, double* distance,
                 Offset* predecessor, const Hooks& hooks = {}, Shape* pending = nullptr);
Shape traceback(const Grid& grid, const double* distance, const Offset* predecessor, Index end);
std::pair<Shape, double> route_path(const Grid& grid, const double* costs, Index start, Index end,
                                  bool geometric);
std::pair<Shape, double> shortest_path(const Grid& grid, const double* costs, int axis);

struct PixelEdges {
    Shape nodes, indptr, indices;
    std::vector<double> distances;
};

// The grid and byte mask use C-order indices. Pass null for a full lattice.
PixelEdges pixel_edges(const Grid& grid, const std::uint8_t* mask);

// Two-pass CSR assembly for C-order grids into caller-owned buffers. An empty
// ids vector denotes the full lattice. Otherwise it maps each lattice node to
// its CSR row or -1. Pass pixel_ids' count to pixel_indptr, then allocate edge
// buffers of its returned size. Weighted fill returns false if it encounters
// a floating-point exception that the caller needs to handle.
Shape pixel_ids(const Grid& grid, const std::uint8_t* mask, Index& count);
Index pixel_indptr(const Grid& grid, const Shape& ids, Index count, Index* indptr);
void pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data);
bool pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data, const float* image);
bool pixel_fill(const Grid& grid, const Shape& ids, const Index* indptr,
                std::ptrdiff_t* nodes, Index* indices, double* data, const double* image);

std::int64_t pixel_indptr(const Grid& grid, const Shape& ids, Index count, std::int64_t* indptr);
void pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data);
bool pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data, const float* image);
bool pixel_fill(const Grid& grid, const Shape& ids, const std::int64_t* indptr,
                std::ptrdiff_t* nodes, std::int64_t* indices, double* data, const double* image);

namespace detail {
bool find_costs_checked(const Grid& grid, const double* costs, const Shape& starts,
                        const Shape& ends, const Search& options, double* distance,
                        Offset* predecessor, Shape* pending, bool reject_nan,
                        bool track_pending = true, bool* stopped_early = nullptr);
bool route_path_checked(const Grid& grid, const double* costs, Index start, Index end,
                        bool geometric, bool reject_nan, std::pair<Shape, double>& out);
bool shortest_path_checked(const Grid& grid, const double* costs, int axis,
                           bool reject_nan, std::pair<Shape, double>& out);
} // namespace detail

} // namespace slimcv::graph_paths
