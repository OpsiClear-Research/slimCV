#include "wasm_ndarray.hpp"
#include "slimcv/graph_paths.hpp"
#include "slimcv/graph_rag.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::graph_paths {
std::pair<Shape, double> route_path(const Grid& grid, const double* costs, Index start, Index end,
                                  bool geometric);
}

namespace slimcv::wasm::graph {

using namespace slimcv::graph_paths;
using namespace slimcv::graph_rag;

struct GraphSolveResult {
    WasmArray distance;
    WasmArray predecessor;
    std::vector<int> pending;
};

struct GraphPathResult {
    WasmArray path;
    double cost = 0.0;
};

struct GraphPixelResult {
    WasmArray nodes;
    WasmArray indptr;
    WasmArray indices;
    WasmArray weights;
    WasmArray distances;
};

struct GraphRagColorsResult {
    WasmArray labels;
    WasmArray counts;
    WasmArray totals;
};

struct GraphRagBoundaryResult {
    WasmArray first;
    WasmArray second;
    WasmArray counts;
    WasmArray totals;
};

struct GraphSpectralCutResult {
    WasmArray mask;
    double cost = 0.0;
};

static std::vector<std::size_t> to_size_shape(const Shape& sh) {
    std::vector<std::size_t> out(sh.size());
    for (std::size_t i = 0; i < sh.size(); ++i) {
        out[i] = static_cast<std::size_t>(sh[i]);
    }
    return out;
}

static std::vector<std::size_t> compute_f_strides(const Shape& sh) {
    std::vector<std::size_t> strides(sh.size(), 1);
    for (std::size_t i = 1; i < sh.size(); ++i) {
        strides[i] = strides[i - 1] * static_cast<std::size_t>(sh[i - 1]);
    }
    return strides;
}

template <typename T>
static void copy_c_to_f(const T* src, T* dst, const Shape& sh) {
    const std::size_t ndim = sh.size();
    std::size_t total = 1;
    for (auto d : sh) total *= static_cast<std::size_t>(d);
    if (total == 0) return;
    if (ndim == 1) {
        std::memcpy(dst, src, total * sizeof(T));
        return;
    }
    if (ndim == 2) {
        const std::size_t rows = static_cast<std::size_t>(sh[0]);
        const std::size_t cols = static_cast<std::size_t>(sh[1]);
        constexpr std::size_t kTile = 32;
        for (std::size_t r0 = 0; r0 < rows; r0 += kTile) {
            const std::size_t r_end = std::min(r0 + kTile, rows);
            for (std::size_t c0 = 0; c0 < cols; c0 += kTile) {
                const std::size_t c_end = std::min(c0 + kTile, cols);
                for (std::size_t r = r0; r < r_end; ++r) {
                    const T* srow = src + r * cols;
                    for (std::size_t c = c0; c < c_end; ++c) {
                        dst[c * rows + r] = srow[c];
                    }
                }
            }
        }
        return;
    }
    const auto f_strides = compute_f_strides(sh);
    std::vector<std::size_t> coords(ndim, 0);
    for (std::size_t c_idx = 0; c_idx < total; ++c_idx) {
        std::size_t f_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            f_idx += coords[d] * f_strides[d];
        }
        dst[f_idx] = src[c_idx];
        for (std::size_t d = ndim; d-- > 0;) {
            if (++coords[d] < static_cast<std::size_t>(sh[d])) break;
            coords[d] = 0;
        }
    }
}

template <typename T>
static void copy_f_to_c(const T* src, T* dst, const Shape& sh) {
    const std::size_t ndim = sh.size();
    std::size_t total = 1;
    for (auto d : sh) total *= static_cast<std::size_t>(d);
    if (total == 0) return;
    if (ndim == 1) {
        std::memcpy(dst, src, total * sizeof(T));
        return;
    }
    if (ndim == 2) {
        const std::size_t rows = static_cast<std::size_t>(sh[0]);
        const std::size_t cols = static_cast<std::size_t>(sh[1]);
        constexpr std::size_t kTile = 32;
        for (std::size_t c0 = 0; c0 < cols; c0 += kTile) {
            const std::size_t c_end = std::min(c0 + kTile, cols);
            for (std::size_t r0 = 0; r0 < rows; r0 += kTile) {
                const std::size_t r_end = std::min(r0 + kTile, rows);
                for (std::size_t c = c0; c < c_end; ++c) {
                    const T* scol = src + c * rows;
                    for (std::size_t r = r0; r < r_end; ++r) {
                        dst[r * cols + c] = scol[r];
                    }
                }
            }
        }
        return;
    }
    const auto f_strides = compute_f_strides(sh);
    std::vector<std::size_t> coords(ndim, 0);
    for (std::size_t c_idx = 0; c_idx < total; ++c_idx) {
        std::size_t f_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            f_idx += coords[d] * f_strides[d];
        }
        dst[c_idx] = src[f_idx];
        for (std::size_t d = ndim; d-- > 0;) {
            if (++coords[d] < static_cast<std::size_t>(sh[d])) break;
            coords[d] = 0;
        }
    }
}

static Index to_flat_index(const std::vector<int>& coord, const Shape& sh, bool row_major) {
    if (coord.size() != sh.size()) {
        throw std::invalid_argument("Coordinate dimensionality mismatch");
    }
    const std::size_t ndim = sh.size();
    std::size_t flat = 0;
    std::size_t stride = 1;
    if (row_major) {
        for (std::size_t i = ndim; i-- > 0;) {
            int c = coord[i];
            if (c < 0) c += sh[i];
            if (c < 0 || c >= sh[i]) throw std::out_of_range("Coordinate out of bounds");
            flat += static_cast<std::size_t>(c) * stride;
            stride *= static_cast<std::size_t>(sh[i]);
        }
    } else {
        for (std::size_t i = 0; i < ndim; ++i) {
            int c = coord[i];
            if (c < 0) c += sh[i];
            if (c < 0 || c >= sh[i]) throw std::out_of_range("Coordinate out of bounds");
            flat += static_cast<std::size_t>(c) * stride;
            stride *= static_cast<std::size_t>(sh[i]);
        }
    }
    return static_cast<Index>(flat);
}

static Offsets unflatten_offsets(const std::vector<int>& flat, int ndim) {
    if (ndim <= 0 || flat.empty() || flat.size() % static_cast<std::size_t>(ndim) != 0) {
        throw std::invalid_argument("Invalid flattened offsets");
    }
    const std::size_t count = flat.size() / static_cast<std::size_t>(ndim);
    Offsets out(count, Shape(static_cast<std::size_t>(ndim)));
    for (std::size_t i = 0; i < count; ++i) {
        for (int d = 0; d < ndim; ++d) {
            out[i][static_cast<std::size_t>(d)] = static_cast<Index>(flat[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(d)]);
        }
    }
    return out;
}

static WasmArray points_to_array(const Grid& grid, const Shape& path) {
    const std::size_t ndim = grid.shape().size();
    WasmArray arr = WasmArray::create<std::int32_t>({path.size(), ndim});
    auto* dst = arr.mut_ptr<std::int32_t>();
    std::array<Index, 9> coords{};
    for (std::size_t i = 0; i < path.size(); ++i) {
        grid.coordinates(path[i], coords.data());
        for (std::size_t d = 0; d < ndim; ++d) {
            dst[i * ndim + d] = static_cast<std::int32_t>(coords[d]);
        }
    }
    return arr;
}

class GraphGridWrapper {
public:
    GraphGridWrapper(const std::vector<int>& shape, const std::vector<int>& offsets_flat,
                     int ndim, const std::vector<double>& lengths, bool row_major)
        : row_major_(row_major),
          grid_(Shape(shape.begin(), shape.end()), unflatten_offsets(offsets_flat, ndim), lengths, row_major) {}

    std::vector<int> coordinates(int index) const {
        auto c = grid_.coordinates(static_cast<Index>(index));
        return std::vector<int>(c.begin(), c.end());
    }

    int size() const { return static_cast<int>(grid_.size()); }

    GraphSolveResult solve(std::uintptr_t costs_ptr, int costs_dtype, const std::vector<double>& costs_shape,
                           const std::vector<int>& starts_in, const std::vector<int>& ends_in,
                           int mode, bool all_ends, bool use_ends, double max_visits_d, double max_step,
                           emscripten::val callbacks, const std::vector<int>& pending_in) const {
        auto view = WasmInputView::from_wasm_heap(costs_ptr, costs_dtype, costs_shape);
        const std::size_t grid_size = static_cast<std::size_t>(grid_.size());
        if (view.n != grid_size) {
            throw std::invalid_argument("costs size does not match grid size");
        }
        auto costs_c = view_as_const<double>(view);
        for (std::size_t i = 0; i < grid_size; ++i) {
            if (std::isnan(costs_c[i])) {
                throw std::invalid_argument("costs array cannot contain NaNs");
            }
        }
        std::vector<double> costs_f;
        const double* costs_grid_ptr = nullptr;
        if (row_major_) {
            costs_grid_ptr = costs_c.data();
        } else {
            costs_f.resize(grid_size);
            copy_c_to_f(costs_c.data(), costs_f.data(), grid_.shape());
            costs_grid_ptr = costs_f.data();
        }

        Shape starts(starts_in.begin(), starts_in.end());
        Shape ends(ends_in.begin(), ends_in.end());
        Shape pending(pending_in.begin(), pending_in.end());
        for (auto s : starts) {
            if (s < 0 || s >= grid_.size()) throw std::out_of_range("start index out of bounds");
        }
        for (auto e : ends) {
            if (e < 0 || e >= grid_.size()) throw std::out_of_range("end index out of bounds");
        }
        for (auto p : pending) {
            if (p < 0 || p >= grid_.size()) throw std::out_of_range("pending index out of bounds");
        }

        std::ptrdiff_t max_visits = std::numeric_limits<std::ptrdiff_t>::max();
        if (std::isfinite(max_visits_d) && max_visits_d < static_cast<double>(max_visits)) {
            max_visits = static_cast<std::ptrdiff_t>(std::max(0.0, max_visits_d));
        }

        const Search options{static_cast<Cost>(mode), all_ends, use_ends, max_visits, max_step};

        Hooks hooks;
        if (!callbacks.isNull() && !callbacks.isUndefined()) {
            if (callbacks.hasOwnProperty("goal") && !callbacks["goal"].isNull() && !callbacks["goal"].isUndefined()) {
                emscripten::val goal_fn = callbacks["goal"];
                hooks.goal = [goal_fn](Index node, double cost) -> int {
                    return goal_fn(static_cast<int>(node), cost).as<int>();
                };
            }
            if (callbacks.hasOwnProperty("travel") && !callbacks["travel"].isNull() && !callbacks["travel"].isUndefined()) {
                emscripten::val travel_fn = callbacks["travel"];
                hooks.travel = [travel_fn](double old_cost, double new_cost, double length) -> double {
                    return travel_fn(old_cost, new_cost, length).as<double>();
                };
            }
            if (callbacks.hasOwnProperty("examine") && !callbacks["examine"].isNull() && !callbacks["examine"].isUndefined()) {
                emscripten::val examine_fn = callbacks["examine"];
                hooks.examine = [examine_fn](Index node, Index next, double length) {
                    examine_fn(static_cast<int>(node), static_cast<int>(next), length);
                };
            }
            if (callbacks.hasOwnProperty("update") && !callbacks["update"].isNull() && !callbacks["update"].isUndefined()) {
                emscripten::val update_fn = callbacks["update"];
                hooks.update = [update_fn](Index node, Index next, double length) {
                    update_fn(static_cast<int>(node), static_cast<int>(next), length);
                };
            }
            if (callbacks.hasOwnProperty("connect") && !callbacks["connect"].isNull() && !callbacks["connect"].isUndefined()) {
                emscripten::val connect_fn = callbacks["connect"];
                hooks.connect = [this, connect_fn](Index id1, Index id2, Index node, Index next,
                                                   double cost1, double cost2) {
                    auto c1 = grid_.coordinates(node);
                    auto c2 = grid_.coordinates(next);
                    emscripten::val tb1 = emscripten::val::array();
                    emscripten::val tb2 = emscripten::val::array();
                    for (std::size_t i = 0; i < c1.size(); ++i) {
                        tb1.set(i, static_cast<int>(c1[i]));
                        tb2.set(i, static_cast<int>(c2[i]));
                    }
                    connect_fn(static_cast<int>(id1), static_cast<int>(id2), tb1, tb2, cost1, cost2);
                };
            }
        }

        const auto out_shape = to_size_shape(grid_.shape());
        WasmArray dist_out = WasmArray::create<double>(out_shape);
        WasmArray pred_out = WasmArray::create<std::int16_t>(out_shape);
        if (row_major_) {
            find_costs(grid_, costs_grid_ptr, starts, ends, options,
                       dist_out.mut_ptr<double>(), pred_out.mut_ptr<std::int16_t>(), hooks, &pending);
        } else {
            std::vector<double> dist_grid(grid_size);
            std::vector<Offset> pred_grid(grid_size);
            find_costs(grid_, costs_grid_ptr, starts, ends, options,
                       dist_grid.data(), pred_grid.data(), hooks, &pending);
            copy_f_to_c(dist_grid.data(), dist_out.mut_ptr<double>(), grid_.shape());
            copy_f_to_c(pred_grid.data(), pred_out.mut_ptr<std::int16_t>(), grid_.shape());
        }

        GraphSolveResult res;
        res.distance = std::move(dist_out);
        res.predecessor = std::move(pred_out);
        res.pending.assign(pending.begin(), pending.end());
        return res;
    }

    WasmArray trace(std::uintptr_t dist_ptr, int dist_dtype, const std::vector<double>& dist_shape,
                    std::uintptr_t pred_ptr, int pred_dtype, const std::vector<double>& pred_shape,
                    int end_idx) const {
        auto dv = WasmInputView::from_wasm_heap(dist_ptr, dist_dtype, dist_shape);
        auto pv = WasmInputView::from_wasm_heap(pred_ptr, pred_dtype, pred_shape);
        const std::size_t grid_size = static_cast<std::size_t>(grid_.size());
        if (dv.n != grid_size || pv.n != grid_size) {
            throw std::invalid_argument("distance/predecessor buffer size mismatch");
        }
        auto d_c = view_as_const<double>(dv);
        auto p_c = view_as_const<Offset>(pv);
        if (row_major_) {
            auto path = traceback(grid_, d_c.data(), p_c.data(), static_cast<Index>(end_idx));
            return points_to_array(grid_, path);
        }
        std::vector<double> d_grid(grid_size);
        std::vector<Offset> p_grid(grid_size);
        copy_c_to_f(d_c.data(), d_grid.data(), grid_.shape());
        copy_c_to_f(p_c.data(), p_grid.data(), grid_.shape());
        auto path = traceback(grid_, d_grid.data(), p_grid.data(), static_cast<Index>(end_idx));
        return points_to_array(grid_, path);
    }

private:
    bool row_major_;
    Grid grid_;
};

WasmArray graph_lattice_offsets(int ndim, int connectivity) {
    const auto offsets = lattice_offsets(static_cast<std::size_t>(ndim), connectivity);
    const auto dimensions = static_cast<std::size_t>(ndim);
    WasmArray out = WasmArray::create<std::int32_t>({offsets.size(), dimensions});
    auto* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        for (std::size_t d = 0; d < dimensions; ++d) {
            dst[i * dimensions + d] = static_cast<std::int32_t>(offsets[i][d]);
        }
    }
    return out;
}

struct GraphRouteLattice {
    Offsets offsets;
    std::vector<double> lengths;
};

static const GraphRouteLattice& graph_route_lattice(std::size_t ndim, bool fully_connected) {
    thread_local GraphRouteLattice cache[9][2];
    const bool use_diagonals = fully_connected && ndim > 1;
    auto& entry = cache[ndim - 1][use_diagonals];
    if (entry.offsets.empty()) {
        auto offsets = lattice_offsets(ndim, use_diagonals ? static_cast<int>(ndim) : 1);
        std::vector<double> lengths(offsets.size());
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            double squared_length = 0.0;
            for (std::size_t d = 0; d < ndim; ++d) {
                const double step = static_cast<double>(offsets[i][d]);
                squared_length += step * step;
            }
            lengths[i] = std::sqrt(squared_length);
        }
        entry = {std::move(offsets), std::move(lengths)};
    }
    return entry;
}

GraphPathResult graph_route_through_array(std::uintptr_t ptr, int dtype_code,
                                          const std::vector<double>& shape_js,
                                          const std::vector<int>& start_coord,
                                          const std::vector<int>& end_coord,
                                          bool fully_connected, bool geometric) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    const std::size_t ndim = view.shape.size();
    if (ndim == 0 || ndim > 9) {
        throw std::invalid_argument("route_through_array requires 1D to 9D array");
    }

    Shape sh(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        sh[d] = static_cast<Index>(view.shape[d]);
    }

    const auto route_c_order = [&](const double* costs) -> GraphPathResult {
        for (std::size_t i = 0; i < view.n; ++i) {
            if (std::isnan(costs[i])) {
                throw std::invalid_argument("costs array cannot contain NaNs");
            }
        }

        const auto& lattice = graph_route_lattice(ndim, fully_connected);
        Grid grid(sh, lattice.offsets, lattice.lengths, true);
        const Index start_idx = to_flat_index(start_coord, sh, true);
        const Index end_idx = to_flat_index(end_coord, sh, true);
        auto res = route_path(grid, costs, start_idx, end_idx, geometric);
        if (ndim != 2) {
            return {points_to_array(grid, res.first), res.second};
        }

        const Index cols = sh[1];
        WasmArray path = WasmArray::create<std::int32_t>({res.first.size(), 2});
        auto* dst = path.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < res.first.size(); ++i) {
            const Index node = res.first[i];
            dst[2 * i] = static_cast<std::int32_t>(node / cols);
            dst[2 * i + 1] = static_cast<std::int32_t>(node % cols);
        }
        return {std::move(path), res.second};
    };

    if (view.dtype == WasmDType::Float64) {
        const auto costs = view.as_typed<double>();
        return route_c_order(view.n == 0 ? nullptr : &costs[0]);
    }

    const auto costs = view_as_const<double>(view);
    return route_c_order(costs.data());
}

GraphPathResult graph_shortest_path(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                                    int reach, int axis, bool output_indexlist) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() < 2 || view.shape.size() > 9) {
        throw std::invalid_argument("shortest_path requires 2D to 9D array");
    }
    const int ndim = static_cast<int>(view.shape.size());
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
        throw std::invalid_argument("axis out of bounds");
    }
    if (reach < 0 || reach > 127) {
        throw std::invalid_argument("reach must be between 0 and 127");
    }
    Shape sh(static_cast<std::size_t>(ndim));
    for (int i = 0; i < ndim; ++i) {
        sh[static_cast<std::size_t>(i)] = static_cast<Index>(view.shape[static_cast<std::size_t>(i)]);
    }
    auto costs_c = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        if (std::isnan(costs_c[i])) throw std::invalid_argument("arr cannot contain NaNs");
    }
    std::vector<double> costs_f(view.n);
    copy_c_to_f(costs_c.data(), costs_f.data(), sh);

    Shape move(static_cast<std::size_t>(ndim), static_cast<Index>(-reach));
    move[static_cast<std::size_t>(axis)] = 1;
    Offsets offsets;
    for (;;) {
        if (offsets.size() >= 32767) {
            throw std::invalid_argument("Too many offsets for reach");
        }
        offsets.push_back(move);
        int i = 0;
        for (; i < ndim; ++i) {
            if (i == axis) continue;
            if (move[static_cast<std::size_t>(i)] < reach) {
                ++move[static_cast<std::size_t>(i)];
                break;
            }
            move[static_cast<std::size_t>(i)] = static_cast<Index>(-reach);
        }
        if (i == ndim) break;
    }
    const std::size_t count = offsets.size();
    Grid grid(sh, std::move(offsets), std::vector<double>(count, 1.0), false);
    auto res = slimcv::graph_paths::shortest_path(grid, costs_f.data(), axis);
    if (output_indexlist) {
        return {points_to_array(grid, res.first), res.second};
    }
    const std::size_t out_dims = static_cast<std::size_t>(ndim - 1);
    std::vector<std::size_t> out_shape = out_dims == 1
        ? std::vector<std::size_t>{res.first.size()}
        : std::vector<std::size_t>{res.first.size(), out_dims};
    WasmArray out = WasmArray::create<std::int32_t>(out_shape);
    auto* dst = out.mut_ptr<std::int32_t>();
    std::array<Index, 9> coords{};
    for (const auto node : res.first) {
        grid.coordinates(node, coords.data());
        for (int d = 0; d < ndim; ++d) {
            if (d != axis) {
                *dst++ = static_cast<std::int32_t>(coords[static_cast<std::size_t>(d)]);
            }
        }
    }
    return {std::move(out), res.second};
}

GraphPixelResult graph_pixel_graph(std::uintptr_t image_ptr, int image_dtype, const std::vector<double>& image_shape,
                                   std::uintptr_t mask_ptr, int mask_dtype, const std::vector<double>& mask_shape,
                                   const std::vector<int>& offsets_flat, const std::vector<double>& lengths,
                                   bool compute_weights) {
    auto img = WasmInputView::from_wasm_heap(image_ptr, image_dtype, image_shape);
    if (img.shape.empty() || img.shape.size() > 9) {
        throw std::invalid_argument("pixel_graph requires 1D to 9D image");
    }
    Shape sh(img.shape.size());
    for (std::size_t i = 0; i < img.shape.size(); ++i) sh[i] = static_cast<Index>(img.shape[i]);
    Grid grid(sh, unflatten_offsets(offsets_flat, static_cast<int>(img.shape.size())), lengths, true);

    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_bytes = nullptr;
    if (mask_ptr != 0 && mask_dtype >= 0) {
        auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype, mask_shape);
        if (mv.shape != img.shape) throw std::invalid_argument("mask shape must match image shape");
        if (mv.dtype == WasmDType::Bool || mv.dtype == WasmDType::UInt8) {
            mask_bytes = mv.as_typed<std::uint8_t>();
        } else {
            mask_view = view_as_const<std::uint8_t>(mv);
            mask_bytes = mask_view.data();
        }
    } else if (img.dtype == WasmDType::Bool) {
        mask_bytes = img.as_typed<std::uint8_t>();
    }

    auto edges = pixel_edges(grid, mask_bytes);
    const std::size_t n_nodes = edges.nodes.size();
    const std::size_t n_edges = edges.indices.size();

    WasmArray nodes_arr = WasmArray::from_vector(edges.nodes, {n_nodes});
    WasmArray indptr_arr = WasmArray::from_vector(edges.indptr, {n_nodes + 1});
    WasmArray indices_arr = WasmArray::from_vector(edges.indices, {n_edges});
    WasmArray distances_arr = WasmArray::from_vector(edges.distances, {n_edges});
    WasmArray weights_arr = WasmArray::create<double>({n_edges});

    if (compute_weights) {
        auto* w_ptr = weights_arr.mut_ptr<double>();
        if (img.dtype == WasmDType::Bool) {
            if (!edges.distances.empty()) {
                std::memcpy(w_ptr, edges.distances.data(), n_edges * sizeof(double));
            }
        } else {
            auto img_vals = view_as_const<double>(img);
            for (std::size_t u = 0; u < n_nodes; ++u) {
                const double src_val = img_vals[static_cast<std::size_t>(edges.nodes[u])];
                for (Index k = edges.indptr[u]; k < edges.indptr[u + 1]; ++k) {
                    const std::size_t v = static_cast<std::size_t>(edges.indices[static_cast<std::size_t>(k)]);
                    const double dst_val = img_vals[static_cast<std::size_t>(edges.nodes[v])];
                    w_ptr[static_cast<std::size_t>(k)] =
                        std::abs(src_val - dst_val) * edges.distances[static_cast<std::size_t>(k)];
                }
            }
        }
    }

    return {std::move(nodes_arr), std::move(indptr_arr), std::move(indices_arr),
            std::move(weights_arr), std::move(distances_arr)};
}

WasmArray graph_rag_adjacency(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js, int connectivity) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    auto labels = view_as_const<Label>(view);
    auto edges = adjacency(labels.data(), view.shape, connectivity);
    WasmArray out = WasmArray::create<double>({edges.size(), 2});
    auto* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < edges.size(); ++i) {
        dst[2 * i] = static_cast<double>(edges[i].first);
        dst[2 * i + 1] = static_cast<double>(edges[i].second);
    }
    return out;
}

GraphRagColorsResult graph_rag_region_colors(std::uintptr_t labels_ptr, int labels_dtype, const std::vector<double>& labels_shape,
                                             std::uintptr_t rgb_ptr, int rgb_dtype, const std::vector<double>& rgb_shape,
                                             double label_count_d) {
    auto lv = WasmInputView::from_wasm_heap(labels_ptr, labels_dtype, labels_shape);
    auto rv = WasmInputView::from_wasm_heap(rgb_ptr, rgb_dtype, rgb_shape);
    if (rv.n != lv.n * 3) {
        throw std::invalid_argument("RAG RGB image and labels differ in size");
    }
    auto labels = view_as_const<Label>(lv);
    auto rgb = view_as_const<double>(rv);
    const std::size_t label_count = static_cast<std::size_t>(label_count_d);
    auto regions = region_colors(labels.data(), rgb.data(), lv.n, label_count);

    std::size_t active = 0;
    for (const auto& r : regions) {
        if (r.count > 0) ++active;
    }
    WasmArray lbl_arr = WasmArray::create<double>({active});
    WasmArray cnt_arr = WasmArray::create<double>({active});
    WasmArray tot_arr = WasmArray::create<double>({active, 3});
    auto* l_ptr = lbl_arr.mut_ptr<double>();
    auto* c_ptr = cnt_arr.mut_ptr<double>();
    auto* t_ptr = tot_arr.mut_ptr<double>();
    std::size_t idx = 0;
    for (const auto& r : regions) {
        if (r.count > 0) {
            l_ptr[idx] = static_cast<double>(r.label);
            c_ptr[idx] = static_cast<double>(r.count);
            t_ptr[3 * idx] = r.total[0];
            t_ptr[3 * idx + 1] = r.total[1];
            t_ptr[3 * idx + 2] = r.total[2];
            ++idx;
        }
    }
    return {std::move(lbl_arr), std::move(cnt_arr), std::move(tot_arr)};
}

GraphRagBoundaryResult graph_rag_boundary(std::uintptr_t labels_ptr, int labels_dtype, const std::vector<double>& labels_shape,
                                          std::uintptr_t edge_ptr, int edge_dtype, const std::vector<double>& edge_shape,
                                          int connectivity) {
    auto lv = WasmInputView::from_wasm_heap(labels_ptr, labels_dtype, labels_shape);
    auto ev = WasmInputView::from_wasm_heap(edge_ptr, edge_dtype, edge_shape);
    if (lv.shape != ev.shape) {
        throw std::invalid_argument("RAG edge map and labels differ in shape");
    }
    auto labels = view_as_const<Label>(lv);
    auto values = view_as_const<double>(ev);
    const bool single_precision = ev.dtype == WasmDType::Float32;
    auto edges = boundary(labels.data(), values.data(), lv.shape, connectivity, single_precision);
    const std::size_t n = edges.size();
    WasmArray f_arr = WasmArray::create<double>({n});
    WasmArray s_arr = WasmArray::create<double>({n});
    WasmArray c_arr = WasmArray::create<double>({n});
    WasmArray t_arr = WasmArray::create<double>({n});
    auto* fp = f_arr.mut_ptr<double>();
    auto* sp = s_arr.mut_ptr<double>();
    auto* cp = c_arr.mut_ptr<double>();
    auto* tp = t_arr.mut_ptr<double>();
    for (std::size_t i = 0; i < n; ++i) {
        fp[i] = static_cast<double>(edges[i].edge.first);
        sp[i] = static_cast<double>(edges[i].edge.second);
        cp[i] = static_cast<double>(edges[i].count);
        tp[i] = edges[i].total;
    }
    return {std::move(f_arr), std::move(s_arr), std::move(c_arr), std::move(t_arr)};
}

WasmArray graph_rag_centroids(std::uintptr_t labels_ptr, int labels_dtype, const std::vector<double>& labels_shape,
                              double label_count_d) {
    auto lv = WasmInputView::from_wasm_heap(labels_ptr, labels_dtype, labels_shape);
    if (lv.shape.size() != 2) {
        throw std::invalid_argument("RAG centroids require a 2D label array");
    }
    auto labels = view_as_const<Label>(lv);
    auto centers = centroids(labels.data(), lv.shape[0], lv.shape[1], static_cast<std::size_t>(label_count_d));
    WasmArray out = WasmArray::create<double>({centers.size(), 2});
    auto* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < centers.size(); ++i) {
        dst[2 * i] = static_cast<double>(centers[i][0]);
        dst[2 * i + 1] = static_cast<double>(centers[i][1]);
    }
    return out;
}

WasmArray graph_rag_components(int node_count, std::uintptr_t edges_ptr, int edges_dtype, const std::vector<double>& edges_shape) {
    auto ev = WasmInputView::from_wasm_heap(edges_ptr, edges_dtype, edges_shape);
    if (ev.shape.size() != 2 || ev.shape[1] != 2) {
        throw std::invalid_argument("edges must have shape (E, 2)");
    }
    const std::size_t n_edges = ev.shape[0];
    auto flat = view_as_const<Label>(ev);
    std::vector<Edge> edges(n_edges);
    for (std::size_t i = 0; i < n_edges; ++i) {
        edges[i] = {flat[2 * i], flat[2 * i + 1]};
    }
    auto comps = components(static_cast<std::size_t>(node_count), edges);
    WasmArray out = WasmArray::create<std::int32_t>({static_cast<std::size_t>(node_count)});
    auto* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < comps.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(comps[i]);
    }
    return out;
}

WasmArray graph_rag_central_distances(int nodes_i,
                                      std::uintptr_t rows_ptr, int rows_dtype, const std::vector<double>& rows_shape,
                                      std::uintptr_t cols_ptr, int cols_dtype, const std::vector<double>& cols_shape,
                                      std::uintptr_t weights_ptr, int weights_dtype, const std::vector<double>& weights_shape) {
    const std::size_t nodes = static_cast<std::size_t>(nodes_i);
    auto rv = WasmInputView::from_wasm_heap(rows_ptr, rows_dtype, rows_shape);
    auto cv = WasmInputView::from_wasm_heap(cols_ptr, cols_dtype, cols_shape);
    auto wv = WasmInputView::from_wasm_heap(weights_ptr, weights_dtype, weights_shape);
    auto rows = view_as_const<std::int32_t>(rv);
    auto cols = view_as_const<std::int32_t>(cv);
    auto weights = view_as_const<double>(wv);

    auto totals = central_distances(nodes, rows.data(), cols.data(), weights.data(), weights.size());
    if (!totals.empty()) {
        return WasmArray::from_vector(totals, {nodes});
    }
    // General weighted Dijkstra APSP for float/asymmetric/unbounded-weight graphs
    if (nodes == 0 || rows.size() != nodes + 1 || cols.size() != weights.size()) {
        throw std::invalid_argument("Invalid CSR graph for central_pixel");
    }
    totals.assign(nodes, 0.0);
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dist(nodes);
    using Cand = std::pair<double, std::size_t>;
    for (std::size_t src = 0; src < nodes; ++src) {
        std::fill(dist.begin(), dist.end(), inf);
        dist[src] = 0.0;
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        pq.emplace(0.0, src);
        while (!pq.empty()) {
            const auto [d, u] = pq.top();
            pq.pop();
            if (d > dist[u]) continue;
            for (auto k = rows[u]; k < rows[u + 1]; ++k) {
                const auto v = static_cast<std::size_t>(cols[k]);
                const double w = weights[k];
                if (w < 0.0 || !std::isfinite(w)) {
                    throw std::invalid_argument("Graph edge weights must be non-negative and finite");
                }
                const double nd = d + w;
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.emplace(nd, v);
                }
            }
        }
        double sum = 0.0;
        for (std::size_t j = 0; j < nodes; ++j) {
            if (!std::isfinite(dist[j])) {
                throw std::invalid_argument("Disconnected graph in central_pixel");
            }
            sum += dist[j];
        }
        totals[src] = sum;
    }
    return WasmArray::from_vector(totals, {nodes});
}

// Compute the 2nd smallest eigenvector (Fiedler vector) of symmetric normalized Laplacian
// L = I - D^{-1/2} W D^{-1/2} via Jacobi (n <= 180) or Lanczos with deflation against D^{1/2}*1.
static std::vector<double> fiedler_eigenvector(std::size_t n, const std::int32_t* col_ptr,
                                               const std::int32_t* row_idx, const double* weights,
                                               const double* degrees) {
    std::vector<double> inv_sqrt_d(n);
    std::vector<double> v0(n);
    double v0_norm2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        inv_sqrt_d[i] = degrees[i] > 0.0 ? 1.0 / std::sqrt(degrees[i]) : 0.0;
        v0[i] = std::sqrt(std::max(0.0, degrees[i]));
        v0_norm2 += v0[i] * v0[i];
    }
    const double v0_norm = v0_norm2 > 0.0 ? std::sqrt(v0_norm2) : 1.0;
    for (std::size_t i = 0; i < n; ++i) v0[i] /= v0_norm;

    if (n <= 180) {
        // Dense symmetric Jacobi eigensolver
        std::vector<double> A(n * n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            A[j * n + j] = 1.0;
            for (auto k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                const auto i = static_cast<std::size_t>(row_idx[k]);
                const double val = weights[k] * inv_sqrt_d[i] * inv_sqrt_d[j];
                A[i * n + j] -= val;
            }
        }
        // Symmetrize defensively
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const double s = 0.5 * (A[i * n + j] + A[j * n + i]);
                A[i * n + j] = s;
                A[j * n + i] = s;
            }
        }
        std::vector<double> V(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;

        const std::size_t max_sweeps = 64;
        for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
            double off_norm = 0.0;
            for (std::size_t p = 0; p < n; ++p) {
                for (std::size_t q = p + 1; q < n; ++q) {
                    off_norm += std::abs(A[p * n + q]);
                }
            }
            if (off_norm <= 1e-13 * static_cast<double>(n)) break;
            for (std::size_t p = 0; p < n; ++p) {
                for (std::size_t q = p + 1; q < n; ++q) {
                    const double apq = A[p * n + q];
                    if (std::abs(apq) <= 1e-15) continue;
                    const double app = A[p * n + p];
                    const double aqq = A[q * n + q];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = tau >= 0.0
                        ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;
                    A[p * n + p] = app - t * apq;
                    A[q * n + q] = aqq + t * apq;
                    A[p * n + q] = 0.0;
                    A[q * n + p] = 0.0;
                    for (std::size_t r = 0; r < n; ++r) {
                        if (r != p && r != q) {
                            const double arp = A[r * n + p];
                            const double arq = A[r * n + q];
                            A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                            A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                        }
                        const double vrp = V[r * n + p];
                        const double vrq = V[r * n + q];
                        V[r * n + p] = c * vrp - s * vrq;
                        V[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        std::vector<std::pair<double, std::size_t>> evals(n);
        for (std::size_t i = 0; i < n; ++i) evals[i] = {A[i * n + i], i};
        std::sort(evals.begin(), evals.end());
        const std::size_t col = evals[1].second;
        std::vector<double> fiedler(n);
        for (std::size_t i = 0; i < n; ++i) fiedler[i] = V[i * n + col];
        return fiedler;
    }

    // Large n: Lanczos on shifted matrix (2I - L) deflated orthogonal to v0, finding largest Ritz value
    // Wait: smallest eigenvalue of L in subspace orthogonal to v0 is largest eigenvalue of (2I - L)!
    // Applying M = 2I - L = I + D^{-1/2} W D^{-1/2}:
    auto matvec = [&](const std::vector<double>& x, std::vector<double>& y) {
        std::fill(y.begin(), y.end(), 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const double xj = x[j] * inv_sqrt_d[j];
            for (auto k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                const auto i = static_cast<std::size_t>(row_idx[k]);
                y[i] += weights[k] * inv_sqrt_d[i] * xj;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            y[i] = x[i] + y[i]; // (I + D^{-1/2} W D^{-1/2}) x = (2I - L) x
        }
        // Deflate v0
        double dot0 = 0.0;
        for (std::size_t i = 0; i < n; ++i) dot0 += v0[i] * y[i];
        for (std::size_t i = 0; i < n; ++i) y[i] -= dot0 * v0[i];
    };

    const std::size_t m = std::min<std::size_t>(n - 1, 80);
    std::vector<std::vector<double>> Q(m, std::vector<double>(n, 0.0));
    // Deterministic starting vector orthogonal to v0
    std::uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
    for (std::size_t i = 0; i < n; ++i) {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        double u = static_cast<double>(rng_state & 0xFFFFFFFFULL) / 4294967296.0 - 0.5;
        Q[0][i] = u;
    }
    double dot0 = 0.0;
    for (std::size_t i = 0; i < n; ++i) dot0 += v0[i] * Q[0][i];
    double norm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        Q[0][i] -= dot0 * v0[i];
        norm += Q[0][i] * Q[0][i];
    }
    norm = std::sqrt(norm);
    if (norm == 0.0) {
        return std::vector<double>(n, 0.0);
    }
    for (std::size_t i = 0; i < n; ++i) Q[0][i] /= norm;

    std::vector<double> alpha(m, 0.0), beta(m, 0.0), w(n, 0.0);
    std::size_t actual_m = 0;
    for (std::size_t k = 0; k < m; ++k) {
        matvec(Q[k], w);
        double a = 0.0;
        for (std::size_t i = 0; i < n; ++i) a += Q[k][i] * w[i];
        alpha[k] = a;
        // Full reorthogonalization against v0 and Q[0..k]
        for (std::size_t pass = 0; pass < 2; ++pass) {
            double d0 = 0.0;
            for (std::size_t i = 0; i < n; ++i) d0 += v0[i] * w[i];
            for (std::size_t i = 0; i < n; ++i) w[i] -= d0 * v0[i];
            for (std::size_t j = 0; j <= k; ++j) {
                double dj = 0.0;
                for (std::size_t i = 0; i < n; ++i) dj += Q[j][i] * w[i];
                for (std::size_t i = 0; i < n; ++i) w[i] -= dj * Q[j][i];
            }
        }
        double b = 0.0;
        for (std::size_t i = 0; i < n; ++i) b += w[i] * w[i];
        b = std::sqrt(b);
        actual_m = k + 1;
        if (k + 1 < m && b > 1e-12) {
            beta[k] = b;
            for (std::size_t i = 0; i < n; ++i) Q[k + 1][i] = w[i] / b;
        } else {
            break;
        }
    }

    // Jacobi on small actual_m x actual_m tridiagonal T
    std::vector<double> T(actual_m * actual_m, 0.0), Z(actual_m * actual_m, 0.0);
    for (std::size_t i = 0; i < actual_m; ++i) {
        T[i * actual_m + i] = alpha[i];
        Z[i * actual_m + i] = 1.0;
        if (i + 1 < actual_m) {
            T[i * actual_m + (i + 1)] = T[(i + 1) * actual_m + i] = beta[i];
        }
    }
    for (std::size_t sweep = 0; sweep < 48; ++sweep) {
        for (std::size_t p = 0; p < actual_m; ++p) {
            for (std::size_t q = p + 1; q < actual_m; ++q) {
                const double apq = T[p * actual_m + q];
                if (std::abs(apq) <= 1e-15) continue;
                const double app = T[p * actual_m + p];
                const double aqq = T[q * actual_m + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = tau >= 0.0
                    ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                    : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                T[p * actual_m + p] = app - t * apq;
                T[q * actual_m + q] = aqq + t * apq;
                T[p * actual_m + q] = T[q * actual_m + p] = 0.0;
                for (std::size_t r = 0; r < actual_m; ++r) {
                    if (r != p && r != q) {
                        const double arp = T[r * actual_m + p];
                        const double arq = T[r * actual_m + q];
                        T[r * actual_m + p] = T[p * actual_m + r] = c * arp - s * arq;
                        T[r * actual_m + q] = T[q * actual_m + r] = s * arp + c * arq;
                    }
                    const double zrp = Z[r * actual_m + p];
                    const double zrq = Z[r * actual_m + q];
                    Z[r * actual_m + p] = c * zrp - s * zrq;
                    Z[r * actual_m + q] = s * zrp + c * zrq;
                }
            }
        }
    }
    std::size_t best_col = 0;
    double best_val = T[0];
    for (std::size_t i = 1; i < actual_m; ++i) {
        if (T[i * actual_m + i] > best_val) {
            best_val = T[i * actual_m + i];
            best_col = i;
        }
    }
    std::vector<double> fiedler(n, 0.0);
    for (std::size_t j = 0; j < actual_m; ++j) {
        const double coef = Z[j * actual_m + best_col];
        for (std::size_t i = 0; i < n; ++i) {
            fiedler[i] += coef * Q[j][i];
        }
    }
    return fiedler;
}

GraphSpectralCutResult graph_rag_spectral_cut(int nodes_i,
                                              std::uintptr_t cols_ptr, int cols_dtype, const std::vector<double>& cols_shape,
                                              std::uintptr_t rows_ptr, int rows_dtype, const std::vector<double>& rows_shape,
                                              std::uintptr_t weights_ptr, int weights_dtype, const std::vector<double>& weights_shape,
                                              int cuts) {
    const std::size_t n = static_cast<std::size_t>(nodes_i);
    if (n <= 2) {
        return {WasmArray::create<std::uint8_t>({n}), std::numeric_limits<double>::infinity()};
    }
    auto cv = WasmInputView::from_wasm_heap(cols_ptr, cols_dtype, cols_shape);
    auto rv = WasmInputView::from_wasm_heap(rows_ptr, rows_dtype, rows_shape);
    auto wv = WasmInputView::from_wasm_heap(weights_ptr, weights_dtype, weights_shape);
    auto col_ptr = view_as_const<std::int32_t>(cv);
    auto row_idx = view_as_const<std::int32_t>(rv);
    auto weights = view_as_const<double>(wv);

    if (col_ptr.size() != n + 1 || row_idx.size() != weights.size()) {
        throw std::invalid_argument("Invalid CSC buffers for spectral_cut");
    }

    std::vector<double> degrees(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        double deg = 0.0;
        for (auto k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
            deg += weights[static_cast<std::size_t>(k)];
        }
        degrees[j] = deg;
    }

    auto eigenvector = fiedler_eigenvector(n, col_ptr.data(), row_idx.data(), weights.data(), degrees.data());
    auto res = spectral_cut(eigenvector.data(), degrees.data(), n,
                            col_ptr.data(), row_idx.data(), weights.data(),
                            static_cast<std::size_t>(cuts));
    return {WasmArray::from_vector(res.mask, {n}), res.cost};
}

} // namespace slimcv::wasm::graph

EMSCRIPTEN_BINDINGS(slimcv_graph) {
    using namespace emscripten;
    using namespace slimcv::wasm::graph;

    value_object<GraphSolveResult>("graph_SolveResult")
        .field("distance", &GraphSolveResult::distance)
        .field("predecessor", &GraphSolveResult::predecessor)
        .field("pending", &GraphSolveResult::pending);

    value_object<GraphPathResult>("graph_PathResult")
        .field("path", &GraphPathResult::path)
        .field("cost", &GraphPathResult::cost);

    value_object<GraphPixelResult>("graph_PixelResult")
        .field("nodes", &GraphPixelResult::nodes)
        .field("indptr", &GraphPixelResult::indptr)
        .field("indices", &GraphPixelResult::indices)
        .field("weights", &GraphPixelResult::weights)
        .field("distances", &GraphPixelResult::distances);

    value_object<GraphRagColorsResult>("graph_RagColorsResult")
        .field("labels", &GraphRagColorsResult::labels)
        .field("counts", &GraphRagColorsResult::counts)
        .field("totals", &GraphRagColorsResult::totals);

    value_object<GraphRagBoundaryResult>("graph_RagBoundaryResult")
        .field("first", &GraphRagBoundaryResult::first)
        .field("second", &GraphRagBoundaryResult::second)
        .field("counts", &GraphRagBoundaryResult::counts)
        .field("totals", &GraphRagBoundaryResult::totals);

    value_object<GraphSpectralCutResult>("graph_SpectralCutResult")
        .field("mask", &GraphSpectralCutResult::mask)
        .field("cost", &GraphSpectralCutResult::cost);

    class_<GraphGridWrapper>("graph_Grid")
        .constructor<std::vector<int>, std::vector<int>, int, std::vector<double>, bool>()
        .function("coordinates", &GraphGridWrapper::coordinates)
        .function("size", &GraphGridWrapper::size)
        .function("solve", &GraphGridWrapper::solve)
        .function("trace", &GraphGridWrapper::trace);

    function("graph_lattice_offsets", &graph_lattice_offsets);
    function("graph_route_through_array", &graph_route_through_array);
    function("graph_shortest_path", &graph_shortest_path);
    function("graph_pixel_graph", &graph_pixel_graph);
    function("graph_rag_adjacency", &graph_rag_adjacency);
    function("graph_rag_region_colors", &graph_rag_region_colors);
    function("graph_rag_boundary", &graph_rag_boundary);
    function("graph_rag_centroids", &graph_rag_centroids);
    function("graph_rag_components", &graph_rag_components);
    function("graph_rag_central_distances", &graph_rag_central_distances);
    function("graph_rag_spectral_cut", &graph_rag_spectral_cut);
}
