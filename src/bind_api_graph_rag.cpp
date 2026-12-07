// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include <iterator>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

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

Obj label_buffer(Obj labels) {
    auto a = b::as_array(labels);
    b::check_array_storage_with_buffers(a);
    if (a.dtype().kind() != 'i' && a.dtype().kind() != 'u')
        unsupported("RAG labels");
    if (!a.ndim() || !a.size())
        unsupported("empty RAG labels");
    Obj dtype = a.attr("dtype").attr("newbyteorder")("=");
    if ((a.dtype().kind() == 'i' && a.itemsize() == 1) || (a.dtype().kind() == 'u' && a.itemsize() >= 4))
        dtype = np().attr("dtype")("int64");
    return np().attr("require")(a, dtype, nb::make_tuple("C", "A"));
}
size_t slots(Obj prepared, bool bound = true) {
    auto count = nb::cast<size_t>(core().attr("graph_rag_label_slots")(prepared, bound));
    if (!count)
        unsupported("RAG label range");
    return count;
}
nb::dict attrs(Obj d, const nb::kwargs& kw) {
    if (d.is_none())
        return kw;
    d.attr("update")(kw);
    return nb::cast<nb::dict>(d);
}
struct NodeView {
    nb::dict nodes;
    Obj call(Obj data, Obj def) const {
        if (data.is(nb::bool_(false)))
            return nodes.attr("keys")();
        if (data.is(nb::bool_(true)))
            return nodes.attr("items")();
        nb::list pairs;
        for (auto [n, a] : nodes)
            pairs.append(nb::make_tuple(n, a.attr("get")(data, def)));
        return pairs;
    }
};
struct EdgeView {
    nb::dict adj;
    nb::list list(Obj data, Obj def, Obj subset) const {
        nb::list edges;
        nb::set seen;
        Obj nodes = subset.is_none() ? adj.attr("keys")() : subset;
        if (!subset.is_none() && !PyList_Check(subset.ptr()) && !PyTuple_Check(subset.ptr()) &&
            PyLong_Check(subset.ptr()))
            nodes = nb::make_tuple(subset);
        for (auto u : nodes) {
            if (!adj.contains(u))
                continue;
            for (auto [v, a] : nb::cast<nb::dict>(adj[u])) {
                if (seen.contains(v))
                    continue;
                if (data.is(nb::bool_(false)))
                    edges.append(nb::make_tuple(u, v));
                else
                    edges.append(nb::make_tuple(
                        u, v, data.is(nb::bool_(true)) ? nb::borrow<Obj>(a) : a.attr("get")(data, def)));
            }
            seen.add(u);
        }
        return edges;
    }
    Obj item(Obj edge) const { return adj[edge[0]][edge[1]]; }
};
struct RAG {
    nb::dict nodes, adj, graph;
    Obj max_id = nb::int_(0);
    void ensure(nb::handle node) {
        if (!nodes.contains(node)) {
            nodes[node] = nb::dict();
            adj[node] = nb::dict();
        }
    }
    void update_max(nb::handle n) {
        if (n > max_id)
            max_id = nb::borrow<Obj>(n);
    }
    void edge(nb::handle u, nb::handle v, const nb::dict& attributes) {
        ensure(u);
        ensure(v);
        auto neighbors = nb::cast<nb::dict>(adj[u]);
        if (!neighbors.contains(v)) {
            nb::dict entry;
            neighbors[v] = entry;
            adj[v][u] = entry;
        }
        neighbors[v].attr("update")(attributes);
        update_max(u);
        update_max(v);
    }
    void edges_from(Obj edges, nb::dict shared, Obj weight = nb::none()) {
        for (auto pair : edges) {
            nb::dict d = nb::cast<nb::dict>(shared.attr("copy")());
            if (!weight.is_none())
                d[weight] = pair[2];
            else if (nb::len(pair) == 3)
                d.attr("update")(pair[2]);
            edge(pair[0], pair[1], d);
        }
    }
    void remove(nb::handle n) {
        auto neighbors = nb::list(Obj(adj[n]));
        for (auto v : neighbors) {
            nb::del(adj[v][n]);
        }
        nb::del(adj[n]);
        nb::del(nodes[n]);
    }
    size_t count_edges(Obj u, Obj v) const {
        if (!u.is_none()) {
            if (!adj.contains(u))
                return 0;
            return nb::cast<nb::dict>(adj[u]).contains(v);
        }
        size_t total = 0, loops = 0;
        for (auto [n, neighbors] : adj) {
            total += nb::len(neighbors);
            loops += nb::cast<nb::dict>(neighbors).contains(n);
        }
        return (total + loops) / 2;
    }
    void remove_edge(nb::handle u, nb::handle v) {
        nb::del(adj[u][v]);
        if (!u.equal(v))
            nb::del(adj[v][u]);
    }
    RAG copy() const {
        RAG result;
        result.graph = nb::cast<nb::dict>(graph.attr("copy")());
        for (auto [n, a] : nodes) {
            result.nodes[n] = a.attr("copy")();
            result.adj[n] = nb::dict();
        }
        for (auto [u, neighbors] : adj)
            for (auto [v, a] : nb::cast<nb::dict>(neighbors))
                if (!nb::cast<nb::dict>(result.adj[u]).contains(v))
                    result.edge(u, v, nb::cast<nb::dict>(a));
        result.max_id = max_id;
        return result;
    }
    void nodes_from(Obj input, const nb::dict& shared) {
        for (auto value : input) {
            auto d = nb::cast<nb::dict>(shared.attr("copy")());
            Obj n = nb::borrow<Obj>(value);
            if (PyTuple_Check(n.ptr()) && nb::len(n) == 2 && nb::isinstance<nb::dict>(n[1])) {
                d.attr("update")(n[1]);
                n = n[0];
            }
            ensure(n);
            nodes[n].attr("update")(d);
            update_max(n);
        }
    }
    Obj degree(Obj n, Obj weight) const {
        Obj result = nb::int_(0);
        for (auto [v, a] : nb::cast<nb::dict>(adj[n])) {
            Obj w = weight.is_none() ? Obj(nb::int_(1)) : a.attr("get")(weight, 1);
            result = result + w;
            if (v.equal(n))
                result = result + w;
        }
        return result;
    }
    Obj merge(Obj src, Obj dst, Obj weight, bool inplace, Obj args, Obj kw) {
        auto builtins = nb::module_::import_("builtins");
        auto neighbors = builtins.attr("set")(adj[src]) | builtins.attr("set")(adj[dst]);
        neighbors.attr("discard")(src);
        neighbors.attr("discard")(dst);
        Obj merged = inplace ? dst : max_id + nb::int_(1);
        if (!inplace) {
            ensure(merged);
            update_max(merged);
        }
        auto self = nb::find(this);
        nb::tuple extra = args.is_none() ? nb::tuple() : nb::tuple(args);
        auto options = kw.is_none() ? nb::dict() : nb::cast<nb::dict>(kw);
        for (auto n : neighbors) {
            nb::dict a;
            if (weight.is_none()) {
                nb::dict empty;
                empty["weight"] = np().attr("inf");
                Obj e1 = adj[n].attr("get")(src, empty), e2 = adj[n].attr("get")(dst, empty);
                a["weight"] = builtins.attr("min")(e1["weight"], e2["weight"]);
            } else
                a = nb::cast<nb::dict>(weight(self, src, dst, n, *extra, **options));
            edge(n, merged, a);
        }
        nodes[merged]["labels"] = nodes[src]["labels"] + nodes[dst]["labels"];
        remove(src);
        if (!inplace)
            remove(dst);
        return merged;
    }
};
struct DegreeView {
    Obj graph;
    Obj get(Obj n) const { return nb::cast<RAG&>(graph).degree(n, nb::none()); }
    Obj call(Obj nodes, Obj weight) const {
        auto& rag = nb::cast<RAG&>(graph);
        if (PyIndex_Check(nodes.ptr()))
            return rag.degree(nodes, weight);
        nb::list result;
        for (auto n : (nodes.is_none() ? Obj(rag.nodes) : nodes))
            result.append(nb::make_tuple(n, rag.degree(nb::borrow<Obj>(n), weight)));
        return result;
    }
};
RAG rag_mean_color(Obj image, Obj labels, int conn, const std::string& mode, double sigma) {
    auto prepared = label_buffer(labels);
    auto dims = shape(labels);
    dims.push_back(3);
    if (shape(image) != dims)
        unsupported("rag_mean_color");
    if (mode != "distance" && mode != "similarity")
        throw nb::value_error(("The mode '" + mode + "' is not recognised").c_str());
    b::check_array_storage_with_buffers(b::as_array(image));
    auto rgb = np().attr("ascontiguousarray")(image, b::as_array(image).dtype().num() == NPY_UINT8   ? "B"
                                                     : b::as_array(image).dtype().num() == NPY_FLOAT ? "f"
                                                                                                     : "d");
    auto data = checked(core().attr("graph_rag_color_graph")(prepared, rgb, slots(prepared, false),
                                                             std::clamp(conn, 1, int(dims.size() - 1)),
                                                             mode == "similarity", sigma),
                        "rag_mean_color");
    RAG g;
    g.nodes = nb::cast<nb::dict>(data[0]);
    g.adj = nb::cast<nb::dict>(data[1]);
    g.max_id = data[2];
    return g;
}
// Accumulation is order-dependent for duplicate floating-point edge weights.
// Reproduce the median-of-three row partition and 16-element insertion finish
// used by the reference sparse CSR sort. Sort a permutation to retain the
// original precision (and payload) of every weight.
using Columns = std::vector<std::pair<Py_ssize_t, Py_ssize_t>>;
void partition_columns(Columns& entries, size_t lo, size_t hi, unsigned depth) {
    auto less = [](const auto& a, const auto& b) { return a.first < b.first; };
    while (hi - lo > 16) {
        if (!depth--) {
            std::partial_sort(entries.begin() + lo, entries.begin() + hi, entries.begin() + hi, less);
            return;
        }
        size_t a = lo + 1, b = lo + (hi - lo) / 2, c = hi - 1;
        size_t median;
        if (less(entries[a], entries[b]))
            median = less(entries[b], entries[c]) ? b : less(entries[a], entries[c]) ? c : a;
        else
            median = less(entries[a], entries[c]) ? a : less(entries[b], entries[c]) ? c : b;
        std::swap(entries[lo], entries[median]);
        auto pivot = entries[lo].first;
        size_t left = lo + 1, right = hi;
        for (;;) {
            while (entries[left].first < pivot)
                ++left;
            do {
                --right;
            } while (pivot < entries[right].first);
            if (left >= right)
                break;
            std::swap(entries[left++], entries[right]);
        }
        partition_columns(entries, left, hi, depth);
        hi = left;
    }
}
Shape column_order(Obj columns) {
    auto indices = nb::cast<Shape>(columns.attr("tolist")());
    Columns entries;
    entries.reserve(indices.size());
    for (Py_ssize_t i = 0; i < Py_ssize_t(indices.size()); ++i)
        entries.emplace_back(indices[i], i);
    unsigned depth = 0;
    for (size_t n = entries.size(); n > 1; n /= 2)
        depth += 2;
    partition_columns(entries, 0, entries.size(), depth);
    for (size_t i = 1; i < entries.size(); ++i) {
        auto value = entries[i];
        size_t j = i;
        while (j && entries[j - 1].first > value.first) {
            entries[j] = entries[j - 1];
            --j;
        }
        entries[j] = value;
    }
    for (size_t i = 0; i < entries.size(); ++i)
        indices[i] = entries[i].second;
    return indices;
}
RAG rag_boundary(Obj labels, Obj edge, int connectivity) {
    auto prepared = label_buffer(labels);
    auto a = b::as_array(edge);
    b::check_array_storage_with_buffers(a);
    if (shape(labels) != shape(edge) || a.dtype().kind() != 'f' || (a.itemsize() != 4 && a.itemsize() != 8))
        unsupported("rag_boundary");
    auto values = np().attr("ascontiguousarray")(edge, a.itemsize() == 4 ? "f" : "d");
    auto c = core();
    int conn = std::clamp(connectivity, 1, int(shape(labels).size()));
    bool wide = b::as_array(labels).itemsize() == 8;
    size_t count = slots(prepared);
    auto data = c.attr("graph_rag_boundary_graph")(prepared, values, conn, wide);
    if (data.is_none()) {
        auto csr = checked(c.attr("graph_rag_boundary_csr_build")(prepared, values, conn, wide, count),
                           "rag_boundary");
        Obj ptr = csr[0], idx = csr[1], weights = csr[2];
        auto rows = nb::cast<Shape>(ptr.attr("tolist")());
        for (size_t i = 1; i < rows.size(); ++i) {
            auto slice = nb::slice(rows[i - 1], rows[i]);
            Obj columns = idx[slice];
            auto order = nb::cast(column_order(columns));
            idx[slice] = columns[order];
            weights[slice] = weights[slice][order];
        }
        data = c.attr("graph_rag_boundary_csr_collapse")(ptr, idx, weights);
    }
    if (!nb::len(Obj(data[0])))
        unsupported("rag_boundary");
    RAG g;
    g.nodes = nb::cast<nb::dict>(data[0]);
    g.adj = nb::cast<nb::dict>(data[1]);
    return g;
}
// The core fast path handles exactly summable integral weights. For a
// floating graph keep only one Dijkstra row in memory at a time.
Obj weighted_distance_sums(Obj ptr, Obj idx, Obj weights, size_t count) {
    auto rows = nb::cast<Shape>(ptr.attr("tolist")());
    auto indices = nb::cast<Shape>(idx.attr("tolist")());
    auto data = nb::cast<std::vector<double>>(weights.attr("tolist")());
    if (rows.size() != count + 1 || rows.front() != 0 || rows.back() != std::ssize(indices) ||
        indices.size() != data.size() || !std::is_sorted(rows.begin(), rows.end()))
        throw nb::value_error("invalid CSR arrays");
    using Neighbor = std::pair<double, size_t>;
    std::vector<std::vector<Neighbor>> adjacency(count);
    for (size_t i = 0; i < count; ++i)
        for (auto j = rows[i]; j < rows[i + 1]; ++j) {
            auto other = indices[j];
            if (other < 0 || size_t(other) >= count)
                throw nb::value_error("CSR column out of bounds");
            if (data[j] < 0 || std::isnan(data[j]))
                unsupported("central_pixel negative or NaN edge weight");
            adjacency[i].emplace_back(data[j], other);
            adjacency[other].emplace_back(data[j], i);
        }
    auto distance = b::alloc_c_array<double>({Py_ssize_t(count)}),
         sums = b::alloc_c_array<double>({Py_ssize_t(count)});
    auto* dist = distance.mutable_data();
    for (size_t i = 0; i < count; ++i) {
        {
            nb::gil_scoped_release release;
            std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<>> queue;
            std::fill_n(dist, count, std::numeric_limits<double>::infinity());
            dist[i] = 0;
            queue.emplace(0, i);
            while (!queue.empty()) {
                auto [cost, node] = queue.top();
                queue.pop();
                if (cost != dist[node])
                    continue;
                for (auto [weight, next] : adjacency[node]) {
                    auto alternative = cost + weight;
                    if (alternative < dist[next]) {
                        dist[next] = alternative;
                        queue.emplace(alternative, next);
                    }
                }
            }
            for (size_t j = 0; j < count; ++j)
                if (std::isinf(dist[j]))
                    dist[j] = std::numeric_limits<double>::max();
        }
        sums.mutable_data()[i] = nb::cast<double>(distance.attr("sum")());
    }
    return sums;
}
Obj central_pixel(Obj graph, Obj nodes, Obj dims, Obj partition) {
    auto n = np();
    auto s = shape(graph);
    if (s.size() != 2 || s[0] != s[1] || (!partition.is_none() && nb::cast<int>(partition) <= 0))
        unsupported("central_pixel");
    auto ptr = n.attr("ascontiguousarray")(graph.attr("indptr"), "i"),
         idx = n.attr("ascontiguousarray")(graph.attr("indices"), "i");
    auto weights = n.attr("ascontiguousarray")(graph.attr("data"), "d");
    auto totals = core().attr("graph_rag_central")(ptr, idx, weights);
    if (nb::len(ptr) != size_t(s[0] + 1))
        throw nb::value_error("invalid CSR graph shape");
    if (!nb::len(totals))
        totals = weighted_distance_sums(ptr, idx, weights, s[0]);
    auto nonzero = n.attr("flatnonzero")(totals);
    Obj center = nonzero[totals[nonzero].attr("argmin")()];
    if (!nodes.is_none())
        center = nodes[center];
    if (!dims.is_none())
        center = n.attr("unravel_index")(center, dims);
    return nb::make_tuple(center, totals);
}
Obj cut_threshold(Obj labels, RAG& rag, Obj threshold, bool inplace) {
    auto prepared = label_buffer(labels);
    auto c = core();
    auto count = slots(prepared);
    auto result = checked(c.attr("graph_rag_apply_threshold")(rag.adj, rag.nodes, threshold, count, inplace),
                          "cut_threshold");
    Obj assignments = result[1], map = np().attr("arange")(count, "dtype"_a = labels.attr("dtype"));
    if (inplace)
        for (auto pair : result[0])
            rag.remove_edge(pair[0], pair[1]);
    if (PyArray_Check(assignments.ptr()))
        map[nb::ellipsis()] = assignments;
    else
        for (auto pair : assignments)
            map[rag.nodes[pair[0]]["labels"]] = pair[1];
    return c.attr("graph_rag_gather")(prepared, map);
}
Obj eigenvector(Obj data, Obj rows, Obj offsets, int size, Obj, Obj) {
    if (size > 4096)
        unsupported("cut_normalized dense eigensolver");
    auto n = np();
    auto matrix = n.attr("zeros")(nb::make_tuple(size, size), "d");
    auto cols = n.attr("repeat")(n.attr("arange")(size), n.attr("diff")(offsets));
    matrix[nb::make_tuple(rows, cols)] = data;
    auto pair = n.attr("linalg").attr("eigh")(matrix);
    return n.attr("ascontiguousarray")(pair[1][nb::make_tuple(nb::ellipsis(), size == 3 ? 0 : 1)]);
}
Obj cut_normalized(Obj labels, RAG& rag, double thresh, int cuts, bool inplace, double max_edge, Obj rng) {
    auto prepared = label_buffer(labels);
    auto n = np();
    auto c = core();
    if (cuts < 0 || cuts > 10000 || !(max_edge > 0))
        unsupported("cut_normalized");
    auto map = n.attr("zeros")(slots(prepared), labels.attr("dtype"));
    auto generator = n.attr("random").attr("default_rng")(rng);
    if (!nb::cast<bool>(c.attr("graph_rag_cut_normalized")(nb::find(&rag), thresh, cuts, inplace, max_edge,
                                                           generator, map,
                                                           c.attr("graph").attr("_eigenvector"))))
        unsupported("cut_normalized");
    return c.attr("graph_rag_gather")(prepared, map);
}
Obj merge_hierarchical(Obj labels, Obj rag, double threshold, bool copy, bool inplace, Obj merge, Obj weight) {
    auto prepared = label_buffer(labels);
    auto c = core();
    if (copy)
        rag = rag.attr("copy")();
    Obj heapify = nb::module_::import_("heapq").attr("heapify");
    if (!nb::cast<bool>(c.attr("graph_rag_merge_hierarchical")(rag, threshold, inplace, merge, weight,
                                                               nb::none(), nb::none(), heapify, nb::none(),
                                                               nb::none(), copy)))
        unsupported("merge_hierarchical");
    auto mapping = np().attr("arange")(slots(prepared));
    int index = 0;
    for (auto pair : rag.attr("nodes")("data"_a = true))
        mapping[pair[1]["labels"]] = nb::int_(index++);
    return c.attr("graph_rag_gather")(prepared, mapping);
}
} // namespace
void bind_graph_rag_api(nb::module_& sub) {
    nb::class_<DegreeView>(sub, "DegreeView")
        .def("__getitem__", &DegreeView::get)
        .def("__iter__", [](DegreeView& v) { return v.call(nb::none(), nb::none()).attr("__iter__")(); })
        .def("__call__", &DegreeView::call, "nbunch"_a = nb::none(), "weight"_a = nb::none());
    nb::class_<NodeView>(sub, "NodeView")
        .def("__iter__", [](NodeView& v) { return v.nodes.attr("__iter__")(); })
        .def("__len__", [](NodeView& v) { return nb::len(v.nodes); })
        .def("__getitem__", [](NodeView& v, Obj n) -> Obj { return v.nodes[n]; })
        .def("__contains__", [](NodeView& v, Obj n) { return v.nodes.contains(n); })
        .def("keys", [](NodeView& v) { return v.nodes.attr("keys")(); })
        .def("values", [](NodeView& v) { return v.nodes.attr("values")(); })
        .def("items", [](NodeView& v) { return v.nodes.attr("items")(); })
        .def("data", &NodeView::call, "data"_a = true, "default"_a = nb::none())
        .def("__call__", &NodeView::call, "data"_a = false, "default"_a = nb::none());
    nb::class_<EdgeView>(sub, "EdgeView")
        .def("__getitem__", &EdgeView::item)
        .def("__len__", [](EdgeView& v) { return nb::len(v.list(nb::bool_(false), nb::none(), nb::none())); })
        .def("__iter__",
             [](EdgeView& v) { return v.list(nb::bool_(false), nb::none(), nb::none()).attr("__iter__")(); })
        .def(
            "__call__", [](EdgeView& v, Obj subset, Obj data, Obj def) { return v.list(data, def, subset); },
            "nbunch"_a = nb::none(), "data"_a = false, "default"_a = nb::none());
    nb::class_<RAG>(sub, "RAG", nb::dynamic_attr())
        .def(
            "__init__",
            [](RAG* self, Obj labels, int conn, Obj data, nb::kwargs kw) {
                RAG g;
                g.graph = kw;
                if (nb::isinstance<RAG>(data)) {
                    g = nb::cast<RAG&>(data).copy();
                    g.graph.attr("update")(kw);
                } else if (nb::isinstance<nb::dict>(data)) {
                    for (auto [u, neighbors] : nb::cast<nb::dict>(data)) {
                        g.ensure(u);
                        g.update_max(u);
                        for (auto v : nb::borrow<Obj>(neighbors)) {
                            Obj attributes =
                                nb::isinstance<nb::dict>(neighbors) ? Obj(neighbors[v]) : nb::dict();
                            g.edge(u, v,
                                   nb::isinstance<nb::dict>(attributes) ? nb::cast<nb::dict>(attributes)
                                                                        : nb::dict());
                        }
                    }
                } else if (!data.is_none())
                    g.edges_from(data, nb::dict());
                if (!labels.is_none()) {
                    auto a = label_buffer(labels);
                    auto edges =
                        core().attr("graph_rag_adjacency")(a, std::clamp(conn, 1, int(shape(a).size())));
                    Obj integer = np().attr("int_");
                    for (auto pair : edges)
                        g.edge(integer(pair[0]), integer(pair[1]), nb::dict());
                }
                new (self) RAG(std::move(g));
            },
            "label_image"_a = nb::none(), "connectivity"_a = 1, "data"_a = nb::none(), "attr"_a)
        .def_rw("_node", &RAG::nodes)
        .def_rw("_adj", &RAG::adj)
        .def_rw("graph", &RAG::graph)
        .def_rw("max_id", &RAG::max_id)
        .def_prop_ro("nodes", [](RAG& g) { return NodeView{g.nodes}; })
        .def_prop_ro("edges", [](RAG& g) { return EdgeView{g.adj}; })
        .def_ro("adj", &RAG::adj)
        .def("__len__", [](RAG& g) { return nb::len(g.nodes); })
        .def("number_of_nodes", [](RAG& g) { return nb::len(g.nodes); })
        .def("number_of_edges", &RAG::count_edges, "u"_a = nb::none(), "v"_a = nb::none())
        .def("__iter__", [](RAG& g) { return g.nodes.attr("__iter__")(); })
        .def("__getitem__", [](RAG& g, Obj n) -> Obj { return g.adj[n]; })
        .def("__contains__", [](RAG& g, Obj n) { return g.nodes.contains(n); })
        .def("has_node", [](RAG& g, Obj n) { return g.nodes.contains(n); })
        .def("has_edge",
             [](RAG& g, Obj u, Obj v) { return g.adj.contains(u) && nb::cast<nb::dict>(g.adj[u]).contains(v); })
        .def("neighbors", [](RAG& g, Obj n) { return g.adj[n].attr("__iter__")(); })
        .def(
            "get_edge_data",
            [](RAG& g, Obj u, Obj v, Obj def) {
                return g.adj.contains(u) ? g.adj[u].attr("get")(v, def) : def;
            },
            "u"_a, "v"_a, "default"_a = nb::none())
        .def(
            "add_node",
            [](RAG& g, Obj n, Obj d, nb::kwargs kw) {
                g.ensure(n);
                g.nodes[n].attr("update")(attrs(d, kw));
                g.update_max(n);
            },
            "n"_a, "attr_dict"_a = nb::none(), "attr"_a)
        .def(
            "add_edge", [](RAG& g, Obj u, Obj v, Obj d, nb::kwargs kw) { g.edge(u, v, attrs(d, kw)); }, "u"_a,
            "v"_a, "attr_dict"_a = nb::none(), "attr"_a)
        .def("add_nodes_from", [](RAG& g, Obj nodes, nb::kwargs kw) { g.nodes_from(nodes, kw); })
        .def("remove_nodes_from",
             [](RAG& g, Obj nodes) {
                 for (auto n : nb::list(nodes))
                     if (g.nodes.contains(n))
                         g.remove(n);
             })
        .def("adjacency", [](RAG& g) { return g.adj.attr("items")().attr("__iter__")(); })
        .def("is_directed", [](RAG&) { return false; })
        .def("is_multigraph", [](RAG&) { return false; })
        .def("order", [](RAG& g) { return nb::len(g.nodes); })
        .def_prop_ro("degree", [](RAG& g) { return DegreeView{nb::find(&g)}; })
        .def(
            "size",
            [](RAG& g, Obj weight) -> Obj {
                if (weight.is_none())
                    return nb::int_(g.count_edges(nb::none(), nb::none()));
                Obj sum = nb::int_(0);
                for (auto [n, attrs] : g.nodes)
                    sum += g.degree(nb::borrow<Obj>(n), weight);
                return sum / nb::int_(2);
            },
            "weight"_a = nb::none())
        .def("add_edges_from", [](RAG& g, Obj edges, nb::kwargs kw) { g.edges_from(edges, kw); })
        .def(
            "add_weighted_edges_from",
            [](RAG& g, Obj edges, Obj weight, nb::kwargs kw) { g.edges_from(edges, kw, weight); },
            "ebunch_to_add"_a, "weight"_a = "weight", "attr"_a)
        .def("_add_node_silent", &RAG::ensure)
        .def("remove_node", &RAG::remove)
        .def("remove_edge", &RAG::remove_edge)
        .def("remove_edges_from",
             [](RAG& g, Obj edges) {
                 for (auto e : edges)
                     if (g.adj.contains(e[0]) && nb::cast<nb::dict>(g.adj[e[0]]).contains(e[1]))
                         g.remove_edge(e[0], e[1]);
             })
        .def("copy", &RAG::copy)
        .def("__deepcopy__",
             [](const RAG& g, Obj memo) {
                 auto dc = nb::module_::import_("copy").attr("deepcopy");
                 RAG out;
                 out.max_id = dc(g.max_id, memo);
                 out.graph = nb::cast<nb::dict>(dc(g.graph, memo));
                 out.nodes = nb::cast<nb::dict>(dc(g.nodes, memo));
                 out.adj = nb::cast<nb::dict>(dc(g.adj, memo));
                 return out;
             })
        .def("fresh_copy", [](RAG&) { return RAG(); })
        .def("next_id", [](RAG& g) { return g.max_id + nb::int_(1); })
        .def("merge_nodes", &RAG::merge, "src"_a, "dst"_a, "weight_func"_a = nb::none(), "in_place"_a = true,
             "extra_arguments"_a = nb::none(), "extra_keywords"_a = nb::none());
    sub.def("_eigenvector", &eigenvector);
    sub.def("rag_mean_color", &rag_mean_color, "image"_a, "labels"_a, "connectivity"_a = 2,
            "mode"_a = "distance", "sigma"_a = 255.);
    sub.def("rag_boundary", &rag_boundary, "labels"_a, "edge_map"_a, "connectivity"_a = 2);
    sub.def("central_pixel", &central_pixel, "graph"_a, "nodes"_a = nb::none(), "shape"_a = nb::none(),
            "partition_size"_a.none() = 100);
    sub.def("cut_threshold", &cut_threshold, "labels"_a, "rag"_a, "thresh"_a, "in_place"_a = true);
    sub.def("cut_normalized", &cut_normalized, "labels"_a, "rag"_a, "thresh"_a = .001, "num_cuts"_a = 10,
            "in_place"_a = true, "max_edge"_a = 1., nb::kw_only(), "rng"_a = nb::none());
    sub.def("merge_hierarchical", &merge_hierarchical, "labels"_a, "rag"_a, "thresh"_a, "rag_copy"_a,
            "in_place_merge"_a, "merge_func"_a, "weight_func"_a);
}
