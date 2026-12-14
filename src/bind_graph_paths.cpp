#ifdef SLIMCV_GRAPH_PATHS_PRIVATE_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/array.h>
#include "slimcv/graph_paths.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace slimcv::graph_paths::detail {
bool pixel_fill_integer(const Grid&, const Shape&, const void* indptr, std::ptrdiff_t* nodes,
                        void* indices, void* data, const void* image, bool wide_indices,
                        unsigned bytes, bool signed_values, const void* lengths,
                        bool complex_lengths, bool long_precision);
}

namespace nb = nanobind;
namespace graph = slimcv::graph_paths;
namespace bindings = slimcv::bindings;

#if defined(_MSC_VER)
#define SLIMCV_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SLIMCV_NOINLINE __attribute__((noinline))
#else
#define SLIMCV_NOINLINE
#endif

namespace {

constexpr auto flat_buffer_error = "graph paths requires aligned flat buffers of the grid size";

bool is_flat_size(const bindings::array& array, Py_ssize_t size) {
    return bindings::array::check_(array) && array.ndim() == 1 && array.size() == size;
}

void check_flat_size(const bindings::array& array, Py_ssize_t size) {
    if (!is_flat_size(array, size)) throw nb::value_error(flat_buffer_error);
}

void check_flat(const bindings::array& array, int type_num, graph::Index size) {
    bindings::check_array_storage_with_buffers(array);
    check_flat_size(array, size);
    const auto dtype = array.dtype();
    if (dtype.num() != type_num || !bindings::is_aligned_c(array) ||
        !bindings::is_native_byteorder(dtype)) {
        throw nb::value_error(flat_buffer_error);
    }
}

void check_search_buffers(const bindings::array& costs, const bindings::array& distance,
                          const bindings::array& predecessor, int double_num, int offset_num,
                          graph::Index grid_size) {
    check_flat(costs, double_num, grid_size);
    check_flat(distance, double_num, grid_size);
    check_flat(predecessor, offset_num, grid_size);
}

template<class T>
T* mutable_flat_data(const slimcv::bindings::array& array) {
    if (!array.writeable()) {
        throw nb::value_error("graph output buffer is not writeable");
    }
    return static_cast<T*>(const_cast<void*>(array.data()));
}

SLIMCV_NOINLINE void validate_callback_views(
    const slimcv::bindings::array& costs, const slimcv::bindings::array& distance, const slimcv::bindings::array& predecessor,
    int double_num, int offset_num, graph::Index grid_size,
    const double* cost_data, const double* distance_data,
    const graph::Offset* predecessor_data) {
    check_search_buffers(costs, distance, predecessor, double_num, offset_num, grid_size);
    if (static_cast<const double*>(costs.data()) != cost_data
        || mutable_flat_data<double>(distance) != distance_data
        || mutable_flat_data<graph::Offset>(predecessor) != predecessor_data) {
        throw nb::value_error("graph buffers changed during a callback");
    }
}

long long as_long_long(PyObject* item) {
    const auto value = PyLong_AsLongLong(item);
    if (value == -1 && PyErr_Occurred()) throw nb::python_error();
    return value;
}

graph::Index to_graph_index_exact_long(PyObject* item) {
    const auto val = as_long_long(item);
    if (val < std::numeric_limits<graph::Index>::min()
        || val > std::numeric_limits<graph::Index>::max()) {
        PyErr_SetString(PyExc_OverflowError, "integer out of range for graph index");
        throw nb::python_error();
    }
    return static_cast<graph::Index>(val);
}

graph::Index to_graph_index(PyObject* item) {
    if (PyLong_CheckExact(item)) return to_graph_index_exact_long(item);
    auto idx_obj = nb::steal<nb::object>(PyNumber_Index(item));
    if (!idx_obj) throw nb::python_error();
    return to_graph_index_exact_long(idx_obj.ptr());
}

template<class T, class IsPrimitive, class Convert>
std::vector<T> parse_numeric_sequence(nb::handle sequence, const char* message,
                                      IsPrimitive is_primitive, Convert convert) {
    std::vector<T> out;
    Py_ssize_t i = 0;
    if (PyList_CheckExact(sequence.ptr())) {
        const Py_ssize_t n = PyList_GET_SIZE(sequence.ptr());
        out.reserve(static_cast<std::size_t>(n));
        for (; i < n; ++i) {
            auto* item = PyList_GET_ITEM(sequence.ptr(), i);
            if (!is_primitive(item)) [[unlikely]] break;
            out.push_back(convert(item));
        }
        if (i == n) return out;
    }
    // Further conversions can call __float__ or __index__ and mutate a list.
    const auto snapshot = bindings::snapshot_sequence_tuple(sequence, message);
    const Py_ssize_t n = PyTuple_GET_SIZE(snapshot.ptr());
    out.reserve(static_cast<std::size_t>(n));
    for (; i < n; ++i) {
        out.push_back(convert(PyTuple_GET_ITEM(snapshot.ptr(), i)));
    }
    return out;
}

graph::Shape parse_shape(nb::handle obj) {
    return parse_numeric_sequence<graph::Index>(obj, "expected a sequence of integers",
        [](PyObject* item) { return PyLong_CheckExact(item); }, to_graph_index);
}

graph::Offsets parse_offsets(nb::handle obj) {
    const auto snapshot = bindings::snapshot_sequence_tuple(obj, "expected a sequence of offsets");
    const Py_ssize_t n = PyTuple_GET_SIZE(snapshot.ptr());
    graph::Offsets out;
    out.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        out.push_back(parse_shape(PyTuple_GET_ITEM(snapshot.ptr(), i)));
    }
    return out;
}

double to_double(PyObject* item) {
    if (PyFloat_CheckExact(item)) return PyFloat_AS_DOUBLE(item);
    const double val = PyLong_CheckExact(item) ? PyLong_AsDouble(item) : PyFloat_AsDouble(item);
    if (val == -1.0 && PyErr_Occurred()) throw nb::python_error();
    return val;
}

std::vector<double> parse_doubles(nb::handle obj) {
    return parse_numeric_sequence<double>(obj, "expected a sequence of numbers",
        [](PyObject* item) { return PyFloat_CheckExact(item) || PyLong_CheckExact(item); }, to_double);
}

nb::list shape_to_list(const graph::Shape& values) {
    auto result = bindings::sized_list(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        bindings::list_set_item(result, i, nb::int_(values[i]));
    return result;
}

nb::list offsets_to_list(const graph::Offsets& offsets) {
    auto result = bindings::sized_list(offsets.size());
    for (std::size_t i = 0; i < offsets.size(); ++i)
        bindings::list_set_item(result, i, shape_to_list(offsets[i]));
    return result;
}

bool supported_costs(const double* values, graph::Index size) {
    return std::none_of(values, values + size, [](double value) { return std::isnan(value); });
}

nb::tuple point(const graph::Grid& grid, graph::Index node) {
    std::array<graph::Index, 9> coordinates;
    grid.coordinates(node, coordinates.data());
    const auto dimensions = grid.shape().size();
    auto result = bindings::sized_tuple(dimensions);
    for (std::size_t i = 0; i < dimensions; ++i)
        bindings::tuple_set_item(result, i, nb::int_(coordinates[i]));
    return result;
}

nb::list points(const graph::Grid& grid, const graph::Shape& path) {
    auto result = bindings::sized_list(path.size());
    for (std::size_t i = 0; i < path.size(); ++i)
        bindings::list_set_item(result, i, point(grid, path[i]));
    return result;
}

void check_indices(const graph::Shape& indices, graph::Index size, graph::Index minimum = 0) {
    for (const auto index : indices) {
        if (index < minimum || index >= size) throw nb::value_error("graph index out of bounds");
    }
}

nb::object solve(const graph::Grid& grid, const slimcv::bindings::array& costs, const graph::Shape& starts,
                 const graph::Shape& ends, int mode, bool all_ends, bool use_ends,
                 std::ptrdiff_t max_visits, double max_step, const slimcv::bindings::array& distance,
                 const slimcv::bindings::array& predecessor, const nb::tuple& callbacks,
                 graph::Shape pending, bool scan_costs, bool track_pending,
                 const nb::module_& numpy) {
    const auto double_dtype = bindings::dtype::of<double>();
    const auto offset_dtype = bindings::dtype::of<graph::Offset>();
    const int double_num = double_dtype.num();
    const int offset_num = offset_dtype.num();
    check_search_buffers(costs, distance, predecessor, double_num, offset_num, grid.size());
#ifdef SLIMCV_GRAPH_PATHS_PRIVATE_MODULE
    const auto numpy_overlap = numpy.attr("may_share_memory");
    const auto spans_overlap = [&](const slimcv::bindings::array& a, const slimcv::bindings::array& b) {
        return nb::cast<bool>(numpy_overlap(a, b));
    };
#else
    using bindings::spans_overlap;
#endif
    if (spans_overlap(distance, predecessor) || spans_overlap(distance, costs)
        || spans_overlap(predecessor, costs))
        throw nb::value_error("graph output buffers overlap");
    check_indices(starts, grid.size());
    check_indices(ends, grid.size());
    check_indices(pending, grid.size(), 0);
    if (mode < 0 || mode > 3) throw nb::value_error("invalid graph search mode");
    const graph::Search options{static_cast<graph::Cost>(mode), all_ends, use_ends, max_visits, max_step};
    if (callbacks.empty()) {
        const bindings::ValidatedView costs_view(costs, double_dtype, flat_buffer_error);
        const bindings::ValidatedView distance_view(distance, double_dtype, flat_buffer_error,
                                                    {.writeable = true});
        const bindings::ValidatedView predecessor_view(predecessor, offset_dtype, flat_buffer_error,
                                                       {.writeable = true});
        bool stopped_early = false;
        const bool supported = bindings::ValidatedView::with_gil_released<const double, double, graph::Offset>(
            [&](std::span<const double> cost_span, std::span<double> dist_span,
                std::span<graph::Offset> pred_span) {
                return graph::detail::find_costs_checked(
                    grid, cost_span.data(), starts, ends, options,
                    dist_span.data(), pred_span.data(),
                    &pending, scan_costs, track_pending, &stopped_early);
            },
            costs_view, distance_view, predecessor_view);
        if (!supported) return nb::none();
        return nb::make_tuple(shape_to_list(pending), stopped_early);
    }
    const auto* cost_data = static_cast<const double*>(costs.data());
    if (callbacks.size() != 5) throw nb::value_error("expected five graph callback slots");
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = !scan_costs || supported_costs(cost_data, grid.size());
    }
    if (!supported) return nb::none();
    graph::Hooks hooks;
    const auto goal = callbacks[0];
    const auto travel = callbacks[1];
    const auto examine = callbacks[2];
    const auto update = callbacks[3];
    const auto connect = callbacks[4];
    auto* distance_data = mutable_flat_data<double>(distance);
    auto* predecessor_data = mutable_flat_data<graph::Offset>(predecessor);
    // Hooks observe previous result views and may edit the original costs.
    // Validate the spans again when Python returns before using them in C++.
    const auto check_views = [&] {
        validate_callback_views(costs, distance, predecessor, double_num, offset_num,
                                grid.size(), cost_data, distance_data, predecessor_data);
    };
    if (!goal.is_none()) {
        hooks.goal = [&](graph::Index node, double cost) {
            auto result = goal(node, cost);
            if (!PyNumber_Check(result.ptr())) throw nb::type_error("an integer is required");
            auto integer = nb::steal<nb::object>(PyNumber_Long(result.ptr()));
            if (!integer) throw nb::python_error();
            const auto flag = as_long_long(integer.ptr());
            if (flag < std::numeric_limits<int>::min() || flag > std::numeric_limits<int>::max()) {
                PyErr_SetString(PyExc_OverflowError, "value too large to convert to int");
                throw nb::python_error();
            }
            result = nb::object();
            check_views();
            return static_cast<int>(flag);
        };
    }
    if (!travel.is_none()) {
        hooks.travel = [&](double old_cost, double new_cost, double length) {
            auto result = travel(old_cost, new_cost, length);
            const auto step = to_double(result.ptr());
            result = nb::object();
            check_views();
            return step;
        };
    }
    if (!examine.is_none()) {
        hooks.examine = [&](graph::Index node, graph::Index next, double length) {
            try { examine(node, next, length); }
            catch (nb::python_error& error) { error.discard_as_unraisable(examine); }
            check_views();
        };
    }
    if (!update.is_none()) {
        hooks.update = [&](graph::Index node, graph::Index next, double length) {
            try { update(node, next, length); }
            catch (nb::python_error& error) { error.discard_as_unraisable(update); }
            check_views();
        };
    }
    nb::object numpy_index;
    if (!connect.is_none()) {
        numpy_index = numpy.attr("intp");
        hooks.connect = [&](graph::Index first, graph::Index second, graph::Index node,
                            graph::Index next, double cost, double next_cost) {
            auto connection_point = [&](graph::Index position) {
                std::array<graph::Index, 9> coordinates;
                grid.coordinates(position, coordinates.data());
                const auto rank = grid.shape().size();
                auto result = bindings::sized_tuple(rank);
                for (std::size_t i = 0; i < rank; ++i)
                    bindings::tuple_set_item(result, i, numpy_index(coordinates[i]));
                return result;
            };
            try { connect(first, second, connection_point(node), connection_point(next), cost, next_cost); }
            catch (nb::python_error& error) { error.discard_as_unraisable(connect); }
            check_views();
        };
    }
    check_views();
    graph::find_costs(grid, cost_data, starts, ends, options,
                      distance_data, predecessor_data, hooks, &pending);
    return nb::make_tuple(shape_to_list(pending), false);
}

nb::list trace(const graph::Grid& grid, const slimcv::bindings::array& distance,
               const slimcv::bindings::array& predecessor, graph::Index end) {
    check_flat_size(distance, grid.size());
    check_flat_size(predecessor, grid.size());
    if (end < 0 || end >= grid.size()) throw nb::value_error("graph index out of bounds");
    const bindings::ValidatedView distance_view(
        distance, slimcv::bindings::dtype::of<double>(),
        flat_buffer_error);
    const bindings::ValidatedView predecessor_view(
        predecessor, slimcv::bindings::dtype::of<graph::Offset>(),
        flat_buffer_error);
    const graph::Shape path = bindings::ValidatedView::with_gil_released<const double, const graph::Offset>(
        [&](std::span<const double> dist_span, std::span<const graph::Offset> pred_span) {
            return graph::traceback(grid, dist_span.data(), pred_span.data(), end);
        },
        distance_view, predecessor_view);
    return points(grid, path);
}

nb::object route(const graph::Grid& grid, const slimcv::bindings::array& costs, graph::Index start,
                 graph::Index end, bool geometric, bool scan_costs) {
    const auto size = grid.size();
    check_flat_size(costs, size);
    if (start < 0 || start >= size || end < 0 || end >= size) {
        throw nb::value_error("graph index out of bounds");
    }
    const bindings::ValidatedView costs_view(
        costs, slimcv::bindings::dtype::of<double>(),
        flat_buffer_error);
    std::pair<graph::Shape, double> result;
    const bool supported = bindings::ValidatedView::with_gil_released<const double>(
        [&](std::span<const double> cost_span) {
            return graph::detail::route_path_checked(
                grid, cost_span.data(), start, end, geometric, scan_costs, result);
        },
        costs_view);
    if (!supported) return nb::none();
    return nb::make_tuple(points(grid, result.first), result.second);
}

nb::object shortest(const slimcv::bindings::array& costs, nb::handle shape_obj, int reach,
                    int axis, bool output_indexlist, bool row_major, bool scan_costs) {
    const graph::Shape shape = parse_shape(shape_obj);
    if (shape.size() < 2 || axis < 0 || static_cast<std::size_t>(axis) >= shape.size()
        || reach < 0 || reach > 127) return nb::none();
    graph::Shape move(shape.size(), -reach);
    move[axis] = 1;
    graph::Offsets offsets;
    for (;;) {
        if (offsets.size() == 32767) return nb::none();
        offsets.push_back(move);
        std::size_t i = 0;
        for (; i < shape.size(); ++i) {
            if (i == static_cast<std::size_t>(axis)) continue;
            if (move[i] < reach) {
                ++move[i];
                break;
            }
            move[i] = -reach;
        }
        if (i == shape.size()) break;
    }
    const auto count = offsets.size();
    const graph::Grid grid(shape, std::move(offsets), std::vector<double>(count, 1), row_major);
    check_flat_size(costs, grid.size());
    const bindings::ValidatedView costs_view(
        costs, slimcv::bindings::dtype::of<double>(),
        flat_buffer_error);
    std::pair<graph::Shape, double> result;
    const bool supported = bindings::ValidatedView::with_gil_released<const double>(
        [&](std::span<const double> cost_span) {
            return graph::detail::shortest_path_checked(
                grid, cost_span.data(), axis, scan_costs, result);
        },
        costs_view);
    if (!supported) return nb::none();
    if (output_indexlist) return nb::make_tuple(points(grid, result.first), result.second);
    const auto dimensions = static_cast<Py_ssize_t>(shape.size()) - 1;
    const Py_ssize_t output_shape[]{static_cast<Py_ssize_t>(result.first.size()), dimensions};
    auto path = slimcv::bindings::empty_c_array<Py_ssize_t>(output_shape);
    auto* out = path.mutable_data();
    std::array<graph::Index, 9> coordinates;
    for (const auto node : result.first) {
        grid.coordinates(node, coordinates.data());
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i != static_cast<std::size_t>(axis)) *out++ = coordinates[i];
        }
    }
    return nb::make_tuple(path.attr("squeeze")(), result.second);
}

nb::object pixel(const graph::Grid& grid, const nb::object& mask, const nb::object& image,
                 int index_bytes, const nb::object& lengths) {
    if (index_bytes != 4 && index_bytes != 8) {
        throw nb::value_error("invalid CSR index width");
    }
    graph::Shape ids;
    graph::Index node_count = 0;
    if (!mask.is_none()) {
        const auto bool_dtype = bindings::dtype::of<bool>();
        if (!slimcv::bindings::array::check_(mask)) throw nb::value_error("expected a contiguous boolean mask");
        const auto mask_array = nb::borrow<slimcv::bindings::array>(mask);
        if (!bindings::is_c_contiguous(mask_array) || mask_array.dtype().num() != bool_dtype.num()) {
            throw nb::value_error("expected a contiguous boolean mask");
        }
        check_flat_size(mask_array, grid.size());
        const bindings::ValidatedView mask_view(mask_array, bool_dtype, flat_buffer_error);
        ids = bindings::ValidatedView::with_gil_released<const std::uint8_t>(
            [&](std::span<const std::uint8_t> mask_span) {
                return graph::pixel_ids(grid, mask_span.data(), node_count);
            },
            mask_view);
    } else {
        nb::gil_scoped_release release;
        ids = graph::pixel_ids(grid, nullptr, node_count);
    }

    const bool i64 = (index_bytes == 8);
    const Py_ssize_t node_len = static_cast<Py_ssize_t>(node_count);
    const Py_ssize_t indptr_len = node_len + 1;
    const auto idx_dtype = i64 ? bindings::dtype::of<std::int64_t>() : bindings::dtype::of<graph::Index>();
    const auto node_dtype = bindings::dtype::of<std::ptrdiff_t>();
    auto weight_dtype = bindings::dtype::of<double>();
    std::optional<bindings::ValidatedView> length_view;
    if (!lengths.is_none()) {
        if (!bindings::array::check_(lengths)) throw nb::value_error("expected typed move lengths");
        const auto array = nb::borrow<bindings::array>(lengths);
        check_flat_size(array, static_cast<Py_ssize_t>(grid.offsets().size()));
        weight_dtype = array.dtype();
        if (weight_dtype.num() != NPY_LONGDOUBLE && weight_dtype.num() != NPY_CDOUBLE &&
            weight_dtype.num() != NPY_CLONGDOUBLE) throw nb::value_error("unsupported move lengths dtype");
        length_view.emplace(array, weight_dtype, "invalid move length buffer");
    }
    auto nodes = bindings::empty_c_array(node_dtype, &node_len, 1);
    auto indptr = bindings::empty_c_array(idx_dtype, &indptr_len, 1);
    check_flat_size(indptr, indptr_len);
    const bindings::ValidatedView indptr_view(indptr, idx_dtype, flat_buffer_error,
                                              {.writeable = true, .match_data = true});
    const auto build_indptr = [&]<class IndexT>() {
        return bindings::ValidatedView::with_gil_released<IndexT>(
            [&](std::span<IndexT> offsets) {
                return static_cast<std::int64_t>(graph::pixel_indptr(grid, ids, node_count, offsets.data()));
            }, indptr_view);
    };
    const auto edge_count = i64 ? build_indptr.template operator()<std::int64_t>()
                                : build_indptr.template operator()<graph::Index>();
    const auto edge_len = static_cast<Py_ssize_t>(edge_count);
    auto indices = bindings::empty_c_array(idx_dtype, &edge_len, 1);
    auto data = bindings::empty_c_array(weight_dtype, &edge_len, 1);
    check_flat_size(nodes, node_len);
    check_flat_size(indices, edge_len);
    check_flat_size(data, edge_len);
    const bindings::ValidatedView nodes_view(nodes, node_dtype, flat_buffer_error, {.writeable = true});
    const bindings::ValidatedView indices_view(indices, idx_dtype, flat_buffer_error, {.writeable = true});
    const bindings::ValidatedView data_view(data, weight_dtype, flat_buffer_error, {.writeable = true});

    // NumPy allocation hooks can call Python, so inspect the image after allocating outputs.
    const auto fill = [&]<class IndexT>(const bindings::ValidatedView* image_view) {
        const auto write = [&](auto nodes_out, auto offsets, auto cols, auto weights, auto... pixels) {
            return graph::pixel_fill(grid, ids, offsets.data(), nodes_out.data(),
                                     cols.data(), weights.data(), pixels.data()...);
        };
        if (!image_view) {
            if (length_view) throw nb::value_error("typed move lengths require an integer image");
            bindings::ValidatedView::with_gil_released<std::ptrdiff_t, const IndexT, IndexT, double>(
                write, nodes_view, indptr_view, indices_view, data_view);
            return true;
        }
        const auto dtype = image_view->dtype();
        if (PyTypeNum_ISINTEGER(dtype.num())) {
            const auto bytes = static_cast<unsigned>(dtype.itemsize());
            const bool is_signed = dtype.kind() == 'i';
            const bool complex_lengths = weight_dtype.kind() == 'c';
            const bool long_precision = weight_dtype.num() != NPY_CDOUBLE;
            const auto emit = [&](auto nodes_out, auto offsets, auto cols, auto weights, auto pixels, auto... lens) {
                const void* move_lengths = nullptr;
                ((move_lengths = lens.data()), ...);
                return graph::detail::pixel_fill_integer(grid, ids, offsets.data(), nodes_out.data(),
                    cols.data(), weights.data(), pixels.data(), i64, bytes, is_signed, move_lengths,
                    complex_lengths, long_precision);
            };
            if (length_view)
                return bindings::ValidatedView::with_gil_released<std::ptrdiff_t, const IndexT, IndexT,
                    std::byte, const std::byte, const std::byte>(
                        emit, nodes_view, indptr_view, indices_view, data_view, *image_view, *length_view);
            return bindings::ValidatedView::with_gil_released<std::ptrdiff_t, const IndexT, IndexT, double, const std::byte>(
                emit, nodes_view, indptr_view, indices_view, data_view, *image_view);
        }
        if (length_view) throw nb::value_error("typed move lengths require an integer image");
        if (dtype.num() == NPY_FLOAT) {
            return bindings::ValidatedView::with_gil_released<std::ptrdiff_t, const IndexT, IndexT, double, const float>(
                write, nodes_view, indptr_view, indices_view, data_view, *image_view);
        }
        return bindings::ValidatedView::with_gil_released<std::ptrdiff_t, const IndexT, IndexT, double, const double>(
            write, nodes_view, indptr_view, indices_view, data_view, *image_view);
    };
    bool supported;
    if (image.is_none()) {
        supported = i64 ? fill.template operator()<std::int64_t>(nullptr)
                        : fill.template operator()<graph::Index>(nullptr);
    } else {
        constexpr auto image_error = "expected contiguous integer, float32 or float64 pixel values";
        if (!bindings::array::check_(image)) throw nb::value_error(image_error);
        const auto values = nb::borrow<bindings::array>(image);
        const auto dtype = values.dtype();
        if (!bindings::is_c_contiguous(values) ||
            (!PyTypeNum_ISINTEGER(dtype.num()) && dtype.num() != NPY_FLOAT && dtype.num() != NPY_DOUBLE)) {
            throw nb::value_error(image_error);
        }
        check_flat_size(values, grid.size());
        if (!PyTypeNum_ISINTEGER(dtype.num()) && bindings::has_metadata(dtype)) return nb::none();
        const bindings::ValidatedView image_view(values, dtype, flat_buffer_error);
        supported = i64 ? fill.template operator()<std::int64_t>(&image_view)
                        : fill.template operator()<graph::Index>(&image_view);
    }
    if (!supported) return nb::none();
    return nb::make_tuple(std::move(nodes), std::move(indptr), std::move(indices), std::move(data));
}

} // namespace

void bind_graph_paths(nb::module_& module) {
    const auto numpy = nb::module_::import_("numpy");
    nb::class_<graph::Grid>(module, "GraphPathsGrid")
        .def(nb::new_([](nb::handle shape, nb::handle offsets, nb::handle lengths, bool row_major) {
            return graph::Grid(
                parse_shape(shape), parse_offsets(offsets), parse_doubles(lengths), row_major);
        }))
        .def("solve", [numpy](const graph::Grid& grid, const slimcv::bindings::array& costs,
             nb::handle starts, nb::handle ends, int mode, bool all_ends,
             bool use_ends, std::ptrdiff_t max_visits, double max_step, const slimcv::bindings::array& distance,
             const slimcv::bindings::array& predecessor, const nb::tuple& callbacks, nb::handle pending,
             bool scan_costs, bool track_pending) {
                return solve(grid, costs, parse_shape(starts), parse_shape(ends), mode, all_ends,
                             use_ends, max_visits, max_step, distance, predecessor, callbacks,
                             parse_shape(pending), scan_costs, track_pending, numpy);
             }, nb::arg("costs").noconvert(), nb::arg("starts"), nb::arg("ends"),
             nb::arg("mode"), nb::arg("all_ends"), nb::arg("use_ends"), nb::arg("max_visits"),
             nb::arg("max_step"), nb::arg("distance").noconvert(), nb::arg("predecessor").noconvert(),
             nb::arg("callbacks"), nb::arg("pending"), nb::arg("scan_costs") = true,
             nb::arg("track_pending") = true)
        .def("trace", &trace, nb::arg("distance").noconvert(), nb::arg("predecessor").noconvert(),
             nb::arg("end"));
    module.def("graph_paths_offsets", [](std::size_t dimensions, int connectivity) {
        return offsets_to_list(graph::lattice_offsets(dimensions, connectivity));
    });
    module.def("graph_paths_check_storage", &bindings::check_array_storage_with_buffers,
               nb::arg("array").noconvert());
    module.def("graph_paths_route", &route, nb::arg("grid"), nb::arg("costs").noconvert(),
               nb::arg("start"), nb::arg("end"), nb::arg("geometric"), nb::arg("scan_costs") = true);
    module.def("graph_paths_shortest", &shortest, nb::arg("costs").noconvert(), nb::arg("shape"),
               nb::arg("reach"), nb::arg("axis"), nb::arg("output_indexlist"),
               nb::arg("row_major") = false, nb::arg("scan_costs") = true);
    module.def("graph_paths_pixel", &pixel, nb::arg("grid"), nb::arg("mask"),
               nb::arg("image") = nb::none(),
               nb::arg("index_bytes") = static_cast<int>(sizeof(graph::Index)), nb::arg("lengths") = nb::none());
}

#ifdef SLIMCV_GRAPH_PATHS_PRIVATE_MODULE
NB_MODULE(_graph_paths_probe, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_graph_paths(module);
}
#endif
