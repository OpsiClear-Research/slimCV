// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include <iterator>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {
using Obj = nb::object;
using Shape = std::vector<Py_ssize_t>;
auto np() { return nb::module_::import_("numpy"); }
auto core() { return nb::module_::import_("slimcv._core"); }
Shape shape(nb::handle a) { return nb::cast<Shape>(a.attr("shape")); }
[[noreturn]] void unsupported(const char* api) {
    PyErr_Format(PyExc_NotImplementedError, "%s does not support these inputs", api);
    throw nb::python_error();
}
Obj checked(Obj result, const char* api) {
    if (result.is_none())
        unsupported(api);
    return result;
}

Obj array_input(Obj input) {
    auto a = b::as_array(input);
    b::check_array_storage_with_buffers(a);
    if (a.ndim() < 1 || a.ndim() > 9 || a.size() == 0 || a.size() > INT_MAX / 2)
        unsupported("graph lattice");
    return a;
}
Obj cost_buffer(Obj a, bool row_major) {
    if (!nb::cast<bool>(np().attr("can_cast")(a.attr("dtype"), "d")))
        throw nb::type_error("cannot cast costs array to <class 'numpy.float64'>");
    return np().attr("require")(a.attr("astype")("d", "copy"_a = false).attr("ravel")(row_major ? "C" : "F"),
                                "requirements"_a = "A");
}
Obj lengths(Obj moves, Obj spacing) {
    auto n = np();
    auto scaled = moves * n.attr("asarray")(spacing.is_none() ? Obj(nb::float_(1.)) : spacing);
    return n.attr("sqrt")(n.attr("sum")(scaled * scaled, 1));
}
Obj grid(Shape dims, Obj moves, Obj lens, bool row_major) {
    return core().attr("GraphPathsGrid")(dims, moves.attr("tolist")(), lens.attr("tolist")(), row_major);
}
Py_ssize_t flat_index(nb::handle point, const Shape& dims, bool row_major, const char* error) {
    auto coords = nb::cast<Shape>(point);
    if (coords.size() != dims.size())
        throw nb::value_error(error);
    Py_ssize_t flat = 0;
    for (size_t axis = 0; axis < dims.size(); ++axis) {
        auto d = row_major ? axis : dims.size() - axis - 1;
        auto x = coords[d];
        if (x < 0)
            x += dims[d];
        if (x < 0 || x >= dims[d])
            throw nb::value_error(error);
        flat = flat * dims[d] + x;
    }
    return flat;
}
struct MCP {
    Obj costs, offsets, original, geometry, distance, predecessor, pending;
    Shape dims, starts;
    bool ready = false, busy = false, has_starts = false;
    virtual int mode() const { return 0; }
    virtual ~MCP() = default;
    MCP(Obj image, Obj moves, bool connected, Obj sampling) {
        image = array_input(image);
        dims = shape(image);
        costs = cost_buffer(image, false);
        if (!sampling.is_none() && !PyList_Check(sampling.ptr()) && !PyTuple_Check(sampling.ptr()))
            throw nb::value_error(
                ("Invalid type for sampling: " + nb::cast<std::string>(nb::repr(sampling.type())) + ".")
                    .c_str());
        if (!sampling.is_none() && nb::len(sampling) != dims.size())
            throw nb::value_error("Need one sampling element per dimension.");
        auto n = np();
        if (moves.is_none())
            moves = core().attr("graph_paths_offsets")(dims.size(), connected ? int(dims.size()) : 1);
        offsets = n.attr("array")(moves, "b");
        auto s = shape(offsets);
        if (s.size() != 2 || !s[0] || s[1] != std::ssize(dims))
            throw nb::value_error("invalid offsets shape");
        original = offsets.attr("copy")();
        geometry = grid(dims, offsets, lengths(offsets, sampling), false);
        Obj size = costs.attr("size");
        distance = n.attr("empty")(size, "d");
        predecessor = n.attr("empty")(size, "int16");
        pending = nb::list();
    }
    void reset() {
        if (busy)
            throw std::runtime_error("cannot reset MCP while find_costs() is in progress");
        ready = false;
        distance.attr("fill")(np().attr("inf"));
        predecessor.attr("fill")(-2);
        if (!has_starts)
            throw nb::type_error("'NoneType' object is not iterable");
        predecessor[nb::cast(starts)] = nb::int_(-1);
        for (auto s : starts)
            pending.attr("append")(s);
    }
    Obj find(Obj seeds, Obj goals, bool all, double coverage, Obj cumulative, Obj old, Obj step) {
        if (busy)
            throw std::runtime_error("re-entrant find_costs() is not allowed");
        if (!cumulative.is(nb::ellipsis()) &&
            PyErr_WarnEx(PyExc_FutureWarning,
                         "Parameter `max_cumulative_cost` is deprecated since version 0.26 and will be removed "
                         "in 0.28 (or later). To avoid this warning, please do not use the parameter "
                         "`max_cumulative_cost`. For more details, see the documentation of `MCP.find_costs`.",
                         1) < 0)
            throw nb::python_error();
        if (!old.is(nb::ellipsis())) {
            if (PyErr_WarnEx(PyExc_FutureWarning,
                             "Parameter `max_cost` is deprecated since version 0.26 and will be removed in "
                             "0.28 (or later). To avoid this warning, please use the parameter `max_step_cost` "
                             "instead. For more details, see the documentation of `MCP.find_costs`.",
                             1) < 0)
                throw nb::python_error();
            if (!step.is(nb::ellipsis()))
                throw nb::value_error("Both deprecated parameter `max_cost` and new parameter `max_step_cost` "
                                      "are used. Use only the latter to avoid conflicting values.");
            step = old;
        }
        Shape flat, ends;
        for (auto p : seeds)
            flat.push_back(flat_index(p, dims, false, "start points must all be within the costs array"));
        if (flat.empty())
            throw nb::value_error("no valid start points to start frontpropagation");
        if (!goals.is_none())
            for (auto p : goals)
                ends.push_back(flat_index(p, dims, false, "end points must all be within the costs array"));
        auto self = nb::find(this);
        Obj g = core().attr("graph");
        nb::list callbacks;
        bool hooks = false;
        for (const char* name :
             {"goal_reached", "travel_cost", "examine_neighbor", "update_node", "create_connection"}) {
            auto cls = g.attr(name == std::string("goal_reached")        ? "MCP"
                              : name == std::string("create_connection") ? "MCP_Connect"
                                                                         : "MCP_Flexible");
            Obj cb = nb::none();
            if (nb::hasattr(self, name) && !nb::getattr(self.type(), name).is(cls.attr(name))) {
                cb = self.attr(name);
                hooks = true;
            }
            callbacks.append(cb);
        }
        if (!nb::cast<bool>(np().attr("array_equal")(offsets, original)))
            unsupported("MCP.find_costs modified offsets");
        starts = flat;
        has_starts = true;
        ready = false;
        auto visits = nb::int_(nb::float_(coverage) * costs.attr("size"));
        double limit = step.is_none() || step.is(nb::ellipsis()) ? std::numeric_limits<double>::infinity()
                                                                 : nb::cast<double>(step);
        struct Guard {
            bool& flag;
            ~Guard() { flag = false; }
        } guard{busy};
        busy = true;
        auto solved = checked(geometry.attr("solve")(
                                  costs, flat, ends, mode(), all, !goals.is_none(), visits, limit, distance,
                                  predecessor, hooks ? nb::tuple(callbacks) : nb::tuple(), pending, true, true),
                              "MCP.find_costs");
        pending = solved[0];
        ready = true;
        return nb::make_tuple(distance.attr("reshape")(dims, "order"_a = "F"),
                              predecessor.attr("reshape")(dims, "order"_a = "F"));
    }
    Obj trace(Obj end) {
        if (!ready)
            throw std::runtime_error("find_costs() must be run before traceback()");
        auto path = geometry.attr("trace")(
            distance, predecessor,
            flat_index(end, dims, false, "the specified end point must be within the costs array"));
        if (nb::cast<bool>(np().attr("array_equal")(offsets, original)))
            return path;
        if (offsets.is_none() || shape(offsets) != shape(original))
            throw nb::value_error("invalid traceback offsets");
        auto trace = predecessor.attr("reshape")(dims, "order"_a = "F");
        nb::list adjusted;
        Obj point = np().attr("array")(path[nb::len(path) - 1]);
        adjusted.append(nb::tuple(point));
        for (auto i = nb::len(path) - 1; i > 0; --i) {
            point = point - offsets[trace[path[i]]];
            adjusted.append(nb::tuple(point));
        }
        adjusted.attr("reverse")();
        return adjusted;
    }
};
struct Geometric : MCP {
    Geometric(Obj a, Obj moves, bool connected, Obj sample) : MCP(a, moves, connected, sample) {
        if (np().attr("abs")(offsets).attr("max")() > nb::int_(1))
            throw nb::value_error("all offset components must be 0, 1, or -1");
    }
    int mode() const override { return 1; }
};
struct Connect : MCP {
    using MCP::MCP;
    int mode() const override { return 2; }
};
struct Flexible : MCP {
    using MCP::MCP;
};
Obj route_through_array(Obj image, Obj start, Obj end, bool connected, bool geometric) {
    image = array_input(image);
    auto dims = shape(image);
    bool row = b::is_c_contiguous(b::as_array(image));
    auto moves =
        np().attr("array")(core().attr("graph_paths_offsets")(dims.size(), connected ? dims.size() : 1), "b");
    auto geometry = grid(dims, moves, lengths(moves, nb::none()), row);
    auto result = checked(core().attr("graph_paths_route")(geometry, cost_buffer(image, row),
                                                           flat_index(start, dims, row, "invalid start point"),
                                                           flat_index(end, dims, row, "invalid end point"),
                                                           geometric, true),
                          "route_through_array");
    return nb::make_tuple(result[0], np().attr("float64")(result[1]));
}
Obj shortest_path(Obj image, int reach, int axis, bool list) {
    image = array_input(image);
    auto dims = shape(image);
    bool row = b::is_c_contiguous(b::as_array(image));
    auto result =
        checked(core().attr("graph_paths_shortest")(cost_buffer(image, row), dims, reach,
                                                    b::normalize_axis(axis, dims.size()), list, row, true),
                "shortest_path");
    return nb::make_tuple(result[0], np().attr("float64")(result[1]));
}
struct CSR {
    Obj data, indices, indptr, shape;
    CSR copy() const { return {data.attr("copy")(), indices.attr("copy")(), indptr.attr("copy")(), shape}; }
    Obj item(Obj key) const {
        if (PyTuple_Check(key.ptr()) && nb::len(key) == 2 && PyIndex_Check(key[0].ptr()) &&
            PyIndex_Check(key[1].ptr())) {
            auto row = nb::cast<Py_ssize_t>(key[0]), col = nb::cast<Py_ssize_t>(key[1]);
            auto size = nb::cast<Py_ssize_t>(shape[0]);
            if (row < 0)
                row += size;
            if (col < 0)
                col += size;
            if (row < 0 || col < 0 || row >= size || col >= size)
                throw nb::index_error("CSR index out of range");
            auto start = nb::cast<Py_ssize_t>(indptr[row]), stop = nb::cast<Py_ssize_t>(indptr[row + 1]);
            Obj columns = indices[nb::slice(start, stop)];
            auto pos = nb::cast<Py_ssize_t>(np().attr("searchsorted")(columns, col));
            if (pos < stop - start && indices[start + pos].equal(nb::int_(col)))
                return data[start + pos];
            return data.attr("dtype").attr("type")(0);
        }
        unsupported("CSR slicing");
    }
    Obj dense() const {
        auto n = np();
        auto out = n.attr("zeros")(shape, data.attr("dtype"));
        auto rows = n.attr("repeat")(n.attr("arange")(shape[0]), n.attr("diff")(indptr));
        n.attr("add").attr("at")(out, nb::make_tuple(rows, indices), data);
        return out;
    }
};
struct CSRMatrix : CSR {};
Obj sort_callback_rows(const b::array& offsets, const b::array& columns, b::array values,
                       std::size_t count, std::size_t max_degree) {
    // Only the callback result is gathered: it may be strided, read-only,
    // or retained by the callback. The private column array can be sorted in place.
    const auto index_type = b::dtype::of<Py_ssize_t>();
    const auto edges = columns.size();
    if (values.ndim() != 1 || values.size() != edges)
        throw nb::value_error("edge_function must return one value per edge");
    if (!PyTypeNum_ISNUMBER(values.dtype().num()) || values.dtype().num() == NPY_HALF)
        throw nb::value_error("unsupported sparse graph data dtype");
    if (!b::is_native_byteorder(values.dtype()))
        values = b::as_array(values.attr("astype")(values.dtype().attr("newbyteorder")("=")));
    if (offsets.ndim() != 1 || columns.ndim() != 1 ||
        static_cast<std::size_t>(offsets.size()) != count + 1)
        throw nb::value_error("invalid CSR buffers");
    const b::ValidatedView row_view(offsets, index_type, "invalid CSR offsets");
    const b::ValidatedView col_view(columns, index_type, "invalid CSR columns", {.writeable = true});
    const auto dtype = values.dtype();
    const b::ValidatedView value_view(values, dtype, "invalid edge_function result",
        {.match_strides = true, .require_c_style = false, .require_aligned = false});
    auto sorted = b::empty_c_array(dtype, &edges, 1, true);
    row_view.validate();
    col_view.validate();
    value_view.validate();
    const auto* rows = static_cast<const Py_ssize_t*>(offsets.data());
    auto* cols = static_cast<Py_ssize_t*>(columns.mutable_data());
    const auto* src = static_cast<const char*>(values.data());
    auto* dst = static_cast<char*>(sorted.mutable_data());
    const auto stride = values.strides(0), bytes = dtype.itemsize();
    {
        nb::gil_scoped_release release;
        std::vector<std::pair<Py_ssize_t, Py_ssize_t>> row;
        row.reserve(std::min(max_degree, static_cast<std::size_t>(edges)));
        if (rows[0] != 0 || rows[count] != edges) throw std::invalid_argument("invalid CSR offsets");
        for (std::size_t i = 0; i < count; ++i) {
            const auto start = rows[i], stop = rows[i + 1];
            if (stop < start || stop > edges) throw std::invalid_argument("invalid CSR offsets");
            if (start == stop) continue;
            if (std::is_sorted(cols + start, cols + stop)) {
                if (stride == bytes)
                    std::memcpy(dst + start * bytes, src + start * stride, (stop - start) * bytes);
                else for (auto j = start; j < stop; ++j)
                    std::memcpy(dst + j * bytes, src + j * stride, bytes);
                continue;
            }
            row.clear();
            for (auto j = start; j < stop; ++j) row.emplace_back(cols[j], j);
            std::sort(row.begin(), row.end());
            auto j = start;
            for (const auto& [col, from] : row) {
                cols[j] = col;
                std::memcpy(dst + j * bytes, src + from * stride, bytes);
                ++j;
            }
        }
    }
    return sorted;
}

Obj pixel_graph(Obj image, Obj mask, Obj edge, int connectivity, Obj spacing, const std::string& type) {
    if (type != "array" && type != "matrix")
        throw nb::value_error(("`sparse_type` must be 'array' or 'matrix', got " + type).c_str());
    image = array_input(image);
    auto dims = shape(image);
    int rank = int(dims.size());
    auto n = np();
    auto c = core();
    if (!mask.is_none() && (shape(mask) != dims || b::as_array(mask).dtype().num() != NPY_BOOL))
        throw nb::value_error("mask must be a boolean array matching image shape");
    auto offsets =
        nb::cast<std::vector<Shape>>(c.attr("graph_paths_offsets")(rank, std::clamp(connectivity, 1, rank)));
    offsets.emplace_back(rank, 0);
    std::sort(offsets.begin(), offsets.end());
    auto moves = n.attr("array")(offsets, "intp"), lens = lengths(moves, spacing);
    Obj order = n.attr("argsort")(lens, "kind"_a = "stable")[nb::slice(nb::int_(1), nb::none(), nb::int_(1))];
    if (edge.is_none())
        order.attr("sort")();
    Obj move_lengths = lens[order];
    const auto length_num = b::as_array(move_lengths).dtype().num();
    const bool direct = length_num == NPY_DOUBLE;
    // For other spacing dtypes carry exact (small) move indices in a grid,
    // not lossy double conversions of its lengths.
    auto geometry = grid(dims, moves[order], direct ? move_lengths : n.attr("arange")(nb::len(order)), true);
    bool binary = b::as_array(image).dtype().num() == NPY_BOOL;
    Obj selected = mask.is_none() && binary ? image : mask;
    Obj flat = image.attr("ravel")();
    if (!selected.is_none())
        selected = selected.attr("ravel")();
    Obj buffers = nb::none();
    auto pixels = b::as_array(flat);
    if (edge.is_none() && !binary) {
        if (PyTypeNum_ISINTEGER(pixels.dtype().num()) &&
            (direct || length_num == NPY_LONGDOUBLE || length_num == NPY_CDOUBLE || length_num == NPY_CLONGDOUBLE)) {
            // A byte-swapped/unaligned image needs at most one image-sized
            // conversion, never a pair of edge-sized gathers.
            if (!b::is_native_byteorder(pixels.dtype()) || !b::is_aligned_c(pixels))
                flat = n.attr("require")(flat, pixels.dtype().attr("newbyteorder")("="), "requirements"_a = "A");
            buffers = c.attr("graph_paths_pixel")(geometry, selected, flat, sizeof(Py_ssize_t),
                                                  direct ? nb::none() : move_lengths);
        } else if (direct && b::is_native_byteorder(pixels.dtype()) && b::is_aligned_c(pixels) &&
                   (pixels.dtype().num() == NPY_FLOAT || pixels.dtype().num() == NPY_DOUBLE)) {
            buffers = c.attr("graph_paths_pixel")(geometry, selected, flat, sizeof(Py_ssize_t));
        }
    }
    bool weighted = !buffers.is_none();
    if (!weighted)
        buffers = c.attr("graph_paths_pixel")(geometry, selected, nb::none(), sizeof(Py_ssize_t));
    Obj nodes = buffers[0], indptr = buffers[1], indices = buffers[2], data = buffers[3];
    if (!weighted && !direct) data = move_lengths[data.attr("astype")("intp")];
    size_t count = nb::len(nodes);
    if (!edge.is_none() || (!binary && !weighted)) {
        Obj values = count == nb::len(flat) ? flat : Obj(flat[nodes]);
        Obj left = n.attr("repeat")(values, n.attr("diff")(indptr));
        Obj right = values[indices];
        if (edge.is_none()) {
            // NumPy handles other dtypes and replays exceptional arithmetic
            // under the caller's warning policy.
            data = n.attr("abs")(left - right) * data;
        } else {
            auto returned = b::as_array(n.attr("asarray")(edge(left, right, data)));
            data = sort_callback_rows(b::as_array(indptr), b::as_array(indices),
                                      std::move(returned), count, offsets.size() - 1);
        }
    }
    CSR graph{data, indices, indptr, nb::make_tuple(count, count)};
    return nb::make_tuple(type == "matrix" ? nb::cast(CSRMatrix{graph}) : nb::cast(graph), nodes);
}
} // namespace
void bind_graph_rag_api(nb::module_&);
void bind_api_graph(nb::module_& m) {
    auto sub = m.def_submodule("graph");
    nb::class_<CSR>(sub, "csr_array")
        .def_rw("data", &CSR::data)
        .def_rw("indptr", &CSR::indptr)
        .def_rw("indices", &CSR::indices)
        .def_ro("shape", &CSR::shape)
        .def_prop_ro("dtype", [](CSR& s) -> Obj { return s.data.attr("dtype"); })
        .def_prop_ro("nnz", [](CSR& s) { return nb::len(s.data); })
        .def_prop_ro("has_sorted_indices", [](CSR&) { return true; })
        .def_prop_ro("has_canonical_format", [](CSR&) { return true; })
        .def("toarray", &CSR::dense)
        .def("__getitem__", &CSR::item)
        .def("copy", &CSR::copy)
        .def_prop_ro("format", [](CSR&) { return "csr"; });
    nb::class_<CSRMatrix, CSR>(sub, "csr_matrix");
    using Constructor = nb::init<Obj, Obj, bool, Obj>;
    nb::class_<MCP>(sub, "MCP")
        .def(Constructor(), "costs"_a, "offsets"_a = nb::none(), "fully_connected"_a = true,
             "sampling"_a = nb::none())
        .def_prop_rw(
            "offsets",
            [](MCP& self) { return self.offsets.is_none() ? self.offsets : self.offsets.attr("view")(); },
            [](MCP& self, Obj x) {
                if (!x.is_none() && (shape(x).size() != 2 || b::as_array(x).dtype().num() != NPY_INT8))
                    throw nb::value_error("expected a two-dimensional signed byte buffer");
                self.offsets = x;
            })
        .def(
            "goal_reached", [](MCP&, Py_ssize_t, double) { return 0; }, "index"_a, "cumcost"_a)
        .def("find_costs", &MCP::find, "starts"_a, "ends"_a = nb::none(), "find_all_ends"_a = true,
             "max_coverage"_a = 1., "max_cumulative_cost"_a.none().sig("<DEPRECATED>") = nb::ellipsis(),
             "max_cost"_a.none().sig("<DEPRECATED>") = nb::ellipsis(), nb::kw_only(),
             "max_step_cost"_a.none().sig("None") = nb::ellipsis())
        .def("_reset", &MCP::reset)
        .def("traceback", &MCP::trace, "end"_a);
    nb::class_<Geometric, MCP>(sub, "MCP_Geometric")
        .def(Constructor(), "costs"_a, "offsets"_a = nb::none(), "fully_connected"_a = true,
             "sampling"_a = nb::none());
    nb::class_<Connect, MCP>(sub, "MCP_Connect")
        .def(Constructor(), "costs"_a, "offsets"_a = nb::none(), "fully_connected"_a = true,
             "sampling"_a = nb::none())
        .def(
            "create_connection", [](Connect&, int, int, Obj, Obj, double, double) {}, "id1"_a, "id2"_a, "tb1"_a,
            "tb2"_a, "cost1"_a, "cost2"_a);
    nb::class_<Flexible, MCP>(sub, "MCP_Flexible")
        .def(Constructor(), "costs"_a, "offsets"_a = nb::none(), "fully_connected"_a = true,
             "sampling"_a = nb::none())
        .def(
            "travel_cost", [](Flexible&, double, double cost, double) { return cost; }, "old_cost"_a,
            "new_cost"_a, "offset_length"_a)
        .def(
            "examine_neighbor", [](Flexible&, int, int, double) {}, "index"_a, "new_index"_a, "offset_length"_a)
        .def("update_node", [](Flexible&, int, int, double) {}, "index"_a, "new_index"_a, "offset_length"_a);
    sub.def("route_through_array", &route_through_array, "array"_a, "start"_a, "end"_a,
            "fully_connected"_a = true, "geometric"_a = true);
    sub.def("shortest_path", &shortest_path, "arr"_a, "reach"_a = 1, "axis"_a = -1,
            "output_indexlist"_a = false);
    sub.def("pixel_graph", &pixel_graph, "image"_a, nb::kw_only(), "mask"_a = nb::none(),
            "edge_function"_a = nb::none(), "connectivity"_a = 1, "spacing"_a = nb::none(),
            "sparse_type"_a = "matrix");
    bind_graph_rag_api(sub);
    nb::list names;
    for (const char* name : {"MCP", "MCP_Connect", "MCP_Flexible", "MCP_Geometric", "RAG", "central_pixel",
                             "cut_normalized", "cut_threshold", "merge_hierarchical", "pixel_graph",
                             "rag_boundary", "rag_mean_color", "route_through_array", "shortest_path"})
        names.append(name);
    bind_graph_ext(sub, names);
    sub.attr("__all__") = names;
}
