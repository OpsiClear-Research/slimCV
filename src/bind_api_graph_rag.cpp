// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include <numpy/ufuncobject.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <utility>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace slimcv::graph_rag {
bool sparse_cut_eigenvector(std::span<const std::int32_t>, std::span<const std::int32_t>,
                            std::span<const double>, std::span<const double>, std::span<double>);
}
namespace slimcv::bindings {
void register_plain_rag(nb::handle, nb::object (*)(nb::handle, nb::handle, nb::handle, nb::handle));
bool is_plain_rag(nb::handle graph);
bool plain_rag_integer(nb::handle key);
nb::object plain_rag_copy_data(const nb::dict& nodes, const nb::dict& adjacency);
}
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
void check_keyword_keys(const nb::dict& data) {
    for (auto [key, value] : data) {
        (void)value;
        if (!PyUnicode_Check(key.ptr())) throw nb::type_error("keywords must be strings");
    }
}
nb::dict attrs(Obj d, const nb::kwargs& kw) {
    if (d.is_none())
        return kw;
    d.attr("update")(kw);
    if (PyDict_CheckExact(d.ptr())) {
        auto result = nb::borrow<nb::dict>(d);
        check_keyword_keys(result);
        return result;
    }
    nb::dict result;
    result.update(d);
    check_keyword_keys(result);
    return result;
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
    void edge(nb::handle u, nb::handle v, const nb::dict& attributes, bool adopt = false) {
        ensure(u);
        ensure(v);
        auto neighbors = nb::cast<nb::dict>(adj[u]);
        if (!neighbors.contains(v)) {
            nb::dict entry = adopt ? attributes : nb::dict();
            if (!adopt) entry.update(attributes);
            neighbors[v] = entry;
            adj[v][u] = entry;
        } else {
            Obj entry = neighbors[v];
            if (PyDict_CheckExact(entry.ptr()) && PyDict_CheckExact(attributes.ptr())) {
                if (PyDict_Update(entry.ptr(), attributes.ptr()) < 0) throw nb::python_error();
            } else {
                entry.attr("update")(attributes);
            }
        }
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
    void remove(nb::handle n, const nb::list& neighbors) {
        nb::del(nodes[n]);
        for (auto v : neighbors) {
            nb::del(adj[v][n]);
        }
        nb::del(adj[n]);
    }
    void remove(nb::handle n) { remove(n, nb::list(Obj(adj[n]))); }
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
        Obj copied = b::plain_rag_copy_data(nodes, adj);
        if (!copied.is_none()) {
            result.nodes = nb::cast<nb::dict>(copied[0]);
            result.adj = nb::cast<nb::dict>(copied[1]);
            result.max_id = max_id;
            return result;
        }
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
    Obj copy_python() {
        Obj self = nb::find(this);
        if (b::is_plain_rag(self)) return nb::cast(copy());
        // Graph.copy constructs the actual class and passes lazy streams to
        // its bulk methods. In particular a subclass retains its overrides
        // when merge_hierarchical requests a copy.
        Obj result = self.attr("__class__")();
        result.attr("graph").attr("update")(self.attr("graph"));
        Obj map = nb::module_::import_("builtins").attr("map");
        auto node_item = nb::cpp_function([](Obj item) {
            return nb::make_tuple(item[0], item[1].attr("copy")());
        });
        result.attr("add_nodes_from")(map(node_item, self.attr("_node").attr("items")()));
        auto row_items = nb::cpp_function([map](Obj row) {
            Obj key = row[0];
            auto edge_item = nb::cpp_function([key](Obj item) {
                return nb::make_tuple(key, item[0], item[1].attr("copy")());
            });
            return map(edge_item, row[1].attr("items")());
        });
        auto chain = nb::module_::import_("itertools").attr("chain");
        result.attr("add_edges_from")(chain.attr("from_iterable")(map(row_items, self.attr("_adj").attr("items")())));
        result.attr("max_id") = self.attr("max_id");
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
        Obj self = nb::find(this);
        const auto plain = [&] {
            return b::is_plain_rag(self) && b::plain_rag_integer(max_id) &&
                   PyDict_CheckExact(nodes.ptr()) && PyDict_CheckExact(adj.ptr());
        };
        auto neighbors_of = [&](nb::handle u) -> nb::set {
            // Inserting a dict iterator into a set, rather than the dict
            // itself, also matches Python's table sizing and iteration order.
            Obj iter = plain() ? adj[u].attr("__iter__")() : self.attr("neighbors")(u);
            return nb::set(iter);
        };
        const auto left = neighbors_of(src);
        const auto right = neighbors_of(dst);
        nb::set excluded;
        excluded.add(src);
        excluded.add(dst);
        Obj neighbors = (left | right) - excluded;
        Obj merged = dst;
        if (!inplace) {
            merged = plain() ? max_id + nb::int_(1) : self.attr("next_id")();
            if (plain()) { ensure(merged); update_max(merged); }
            else self.attr("add_node")(merged);
        }
        const nb::str weight_key("weight");
        Obj infinity = weight.is_none() ? Obj(nb::float_(std::numeric_limits<double>::infinity())) : Obj();
        for (auto n : neighbors) {
            Obj a;
            if (weight.is_none()) {
                if ((!args.is_none() && nb::len(nb::tuple(args))) || (!kw.is_none() && nb::len(kw)))
                    throw nb::type_error("min_weight takes only graph, src, dst and neighbor");
                Obj missing;
                const auto score = [&](nb::handle other) -> Obj {
                    Obj row = plain() ? Obj(adj[n]) : Obj(self[n]);
                    if (PyDict_CheckExact(row.ptr()) && b::plain_rag_integer(other)) {
                        auto* entry = PyDict_GetItemWithError(row.ptr(), other.ptr());
                        if (!entry && PyErr_Occurred()) throw nb::python_error();
                        return entry ? Obj(nb::borrow<Obj>(entry)[weight_key]) : infinity;
                    }
                    if (!missing) { missing = nb::dict(); missing[weight_key] = infinity; }
                    return row.attr("get")(other, missing)[weight_key];
                };
                Obj w1 = score(src), w2 = score(dst);
                nb::dict result;
                result[weight_key] = w2 < w1 ? w2 : w1;
                a = std::move(result);
            } else if (args.is_none() && kw.is_none()) {
                a = weight(self, src, dst, n);
            } else {
                // *args is evaluated separately on each call: a callback
                // may mutate a list or consume the remaining iterator.
                auto extra = args.is_none() ? nb::tuple() : nb::tuple(args);
                nb::dict options;
                if (!kw.is_none()) { options.update(kw); check_keyword_keys(options); }
                a = weight(self, src, dst, n, *extra, **options);
            }
            // A weight callback can replace the adjacency, descriptors or
            // add_edge itself. Decide after the callback, not at loop entry.
            if (plain() && PyDict_CheckExact(a.ptr())) {
                auto attributes = nb::borrow<nb::dict>(a);
                if (!weight.is_none()) check_keyword_keys(attributes);
                edge(n, merged, attributes, weight.is_none());
            } else self.attr("add_edge")(n, merged, "attr_dict"_a = a);
        }
        const nb::str key("labels");
        const auto finish = [&](const Obj& first, const Obj& second) {
            Obj combined = first + second;
            self.attr("nodes")[merged][key] = combined;
            self.attr("remove_node")(src);
            if (!inplace) self.attr("remove_node")(dst);
            return merged;
        };
        if (plain() && b::plain_rag_integer(src) && b::plain_rag_integer(dst) &&
            b::plain_rag_integer(merged)) {
            Obj src_attrs = nodes[src], dst_attrs = nodes[dst], new_attrs = nodes[merged];
            if (PyDict_CheckExact(src_attrs.ptr()) && PyDict_CheckExact(dst_attrs.ptr()) &&
                PyDict_CheckExact(new_attrs.ptr())) {
                Obj first = src_attrs[key], second = dst_attrs[key];
                if (!PyList_CheckExact(first.ptr()) || !PyList_CheckExact(second.ptr())) return finish(first, second);
                Obj src_neighbors = adj[src];
                if (!PyDict_CheckExact(src_neighbors.ptr())) return finish(first, second);
                nb::list outgoing{src_neighbors};
                nb::list combined;
#if !defined(PYPY_VERSION) && !defined(Py_GIL_DISABLED)
                // A retired node/list must still be exclusively owned after
                // allocations. Transfer its capacity to a *new* list so an
                // observed identity never changes meaning. Appending to a
                // growing source is amortized; a growing destination needs
                // only a pointer memmove, not a copy and refcount per item.
                const auto unique = [&](const Obj& node, const Obj& attrs, const Obj& list) {
                    return Py_REFCNT(attrs.ptr()) == (attrs.is(new_attrs) ? 3 : 2) &&
                           Py_REFCNT(list.ptr()) == 2 && PyDict_GetItem(nodes.ptr(), node.ptr()) == attrs.ptr() &&
                           PyDict_GetItem(attrs.ptr(), key.ptr()) == list.ptr();
                };
                const bool can_move = plain() && !src_attrs.is(dst_attrs);
                const bool from_src = can_move && unique(src, src_attrs, first);
                const bool from_dst = can_move && unique(dst, dst_attrs, second);
                if (from_src || from_dst) {
                    const bool append = from_src && (!from_dst || PyList_GET_SIZE(first.ptr()) >= PyList_GET_SIZE(second.ptr()));
                    const Obj& donor = append ? first : second;
                    const auto at = append ? PyList_GET_SIZE(donor.ptr()) : 0;
                    if (PyList_SetSlice(donor.ptr(), at, at, (append ? second : first).ptr()) < 0) throw nb::python_error();
                    auto* from = reinterpret_cast<PyListObject*>(donor.ptr());
                    auto* to = reinterpret_cast<PyListObject*>(combined.ptr());
                    std::swap(from->ob_item, to->ob_item);
                    std::swap(from->allocated, to->allocated);
                    Py_SET_SIZE(combined.ptr(), Py_SIZE(donor.ptr()));
                    Py_SET_SIZE(donor.ptr(), 0);
                } else
#endif
                {
                    combined = nb::steal<nb::list>(PySequence_Concat(first.ptr(), second.ptr()));
                    if (!combined) throw nb::python_error();
                }
                new_attrs[key] = combined;
                remove(src, outgoing);
                if (!inplace) remove(dst);
                return merged;
            }
        }
        // Preserve user-defined __add__, graph views, and removal methods.
        Obj first = self.attr("nodes")[src][key], second = self.attr("nodes")[dst][key];
        return finish(first, second);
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
        data = c.attr("graph_rag_boundary_csr_collapse")(csr[0], csr[1], csr[2], true);
    }
    if (!nb::len(Obj(data[0])))
        unsupported("rag_boundary");
    RAG g;
    g.nodes = nb::cast<nb::dict>(data[0]);
    g.adj = nb::cast<nb::dict>(data[1]);
    return g;
}
b::array csr_array(Obj input) {
    auto a = b::as_array(input);
    b::check_array_storage_with_buffers(a);
    if (!PyArray_CheckExact(a.ptr())) {
        auto* base = PyArray_FromArray(reinterpret_cast<PyArrayObject*>(a.ptr()), nullptr, NPY_ARRAY_ENSUREARRAY);
        if (!base) throw nb::python_error();
        a = nb::steal<b::array>(base);
    }
    return a;
}
Obj csr_indices(Obj input) {
    const auto a = csr_array(input);
    const auto kind = a.dtype().kind();
    if (a.ndim() != 1 || (kind != 'i' && kind != 'u')) throw nb::value_error("invalid CSR arrays");
    // Never let an int64 column or offset silently wrap into another valid
    // int32 index. The usual signed-int32 CSR needs no conversion or scan.
    if (a.size() && (a.itemsize() > 4 || (kind == 'u' && a.itemsize() == 4))) {
        const nb::int_ limit(std::numeric_limits<std::int32_t>::max());
        if (a.attr("max")() > limit || (kind == 'i' && a.attr("min")() < nb::int_(0)))
            throw nb::value_error("CSR index values too large for csgraph");
    }
    return b::as_c_array<std::int32_t>(a);
}

// Report sum overflow through NumPy's active policy, once per reference
// partition, without calling a Python reduction for each distance row.
void report_sum_overflow() {
    if (PyArray_GetNDArrayCFeatureVersion() >= 0x12) {
        auto report = reinterpret_cast<int (*)(const char*, int)>(PyUFunc_API[46]);
        if (report("reduce", NPY_FPE_OVERFLOW) < 0) throw nb::python_error();
    } else {
        auto policy = reinterpret_cast<int (*)(char*, int*, int*, PyObject**)>(PyUFunc_API[25]);
        auto report = reinterpret_cast<int (*)(int, PyObject*, int, int*)>(PyUFunc_API[29]);
        int buffer, mask, first = 1;
        PyObject* raw = nullptr;
        if (policy(const_cast<char*>("reduce"), &buffer, &mask, &raw) < 0) throw nb::python_error();
        auto state = nb::steal<Obj>(raw);
        if (report(mask, raw, NPY_FPE_OVERFLOW, &first) < 0) throw nb::python_error();
    }
}
Obj central_pixel(Obj graph, Obj nodes, Obj dims, Obj partition) {
    auto n = np();
    auto s = shape(graph);
    const auto part = partition.is_none() ? 0 : nb::cast<Py_ssize_t>(partition);
    if (s.size() != 2 || s[0] != s[1] || s[0] < 0 || (!partition.is_none() && part <= 0))
        unsupported("central_pixel");
    auto ptr = csr_indices(graph.attr("indptr")), idx = csr_indices(graph.attr("indices"));
    auto weights = b::as_c_array<double>(csr_array(graph.attr("data")));
    const auto count = static_cast<std::size_t>(s[0]);
    if (nb::len(ptr) != count + 1)
        throw nb::value_error("invalid CSR graph shape");
    Obj totals = core().attr("graph_rag_central")(ptr, idx, weights, true);
    const auto splits = part ? std::max<std::size_t>(2, count / static_cast<std::size_t>(part)) : 1;
    const auto row_sums = b::as_c_array<double>(totals);
    if (row_sums.ndim() != 1 || std::cmp_not_equal(row_sums.size(), count))
        throw nb::value_error("invalid central_pixel row sums");
    std::size_t overflowing = 0;
    const double* values = row_sums.data();
    for (std::size_t start = 0, p = 0; start < count; ++p) {
        const auto stop = start + count / splits + (p < count % splits);
        overflowing += std::find(values + start, values + stop, std::numeric_limits<double>::infinity())
                       != values + stop;
        start = stop;
    }
    for (std::size_t i = 0; i < overflowing; ++i) report_sum_overflow();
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
    Obj assignments = result[1], dtype = labels.attr("dtype"), map;
    if (inplace)
        for (auto pair : result[0])
            rag.remove_edge(pair[0], pair[1]);
    if (PyArray_Check(assignments.ptr())) {
        const auto dt = b::as_array(labels).dtype();
        const char kind = dt.kind();
        if (kind == 'i' || kind == 'u') {
            const auto arr = b::as_c_array<std::int64_t>(assignments);
            std::int64_t lo = 0, hi = std::numeric_limits<std::int64_t>::max();
            if (kind == 'i') {
                const int bits = int(dt.itemsize()) * 8;
                if (bits < 64) {
                    lo = -(std::int64_t{1} << (bits - 1));
                    hi = (std::int64_t{1} << (bits - 1)) - 1;
                } else {
                    lo = std::numeric_limits<std::int64_t>::min();
                }
            } else if (dt.itemsize() < 8) {
                hi = (std::int64_t{1} << (int(dt.itemsize()) * 8)) - 1;
            }
            const auto* data = arr.data();
            const std::size_t n = std::size_t(arr.size());
            for (std::size_t i = 0; i < n; ++i) {
                if (data[i] < lo || data[i] > hi) {
                    PyErr_Format(PyExc_OverflowError,
                                 "Python integer %lld out of bounds for label dtype",
                                 static_cast<long long>(data[i]));
                    throw nb::python_error();
                }
            }
        }
        map = assignments.attr("astype")(dtype, "copy"_a = false);
    } else {
        map = np().attr("arange")(count, "dtype"_a = dtype);
        for (auto pair : assignments)
            map[rag.nodes[pair[0]]["labels"]] = pair[1];
    }
    return c.attr("graph_rag_gather")(prepared, map);
}
Obj eigenvector(Obj data, Obj rows, Obj offsets, int size, Obj, Obj start) {
    if (size > 4096) {
        const auto ptr = b::as_c_array<std::int32_t>(offsets), idx = b::as_c_array<std::int32_t>(rows);
        const auto weights = b::as_c_array<double>(data), seed = b::as_c_array<double>(start);
        if (ptr.ndim() != 1 || idx.ndim() != 1 || weights.ndim() != 1 || seed.ndim() != 1 ||
            ptr.size() - 1 != size || seed.size() != size) throw nb::value_error("invalid RAG sparse eigensystem");
        constexpr auto changed = "RAG eigenvector buffers changed during allocation";
        const b::ValidatedView p(ptr, ptr.dtype(), changed), i(idx, idx.dtype(), changed);
        const b::ValidatedView w(weights, weights.dtype(), changed), s(seed, seed.dtype(), changed);
        b::array_t<double> vec(size);
        const b::ValidatedView out(vec, vec.dtype(), changed, {.writeable = true});
        const bool ok = b::ValidatedView::with_gil_released<
            const std::int32_t, const std::int32_t, const double, const double, double>(
            slimcv::graph_rag::sparse_cut_eigenvector, p, i, w, s, out);
        if (!ok) {
            PyErr_SetString(np().attr("linalg").attr("LinAlgError").ptr(), "sparse RAG eigensolver did not converge");
            throw nb::python_error();
        }
        return vec;
    }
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
    const auto count = slots(prepared);
    Obj mapping = b::is_plain_rag(rag)
        ? c.attr("graph_rag_merge_mapping")(rag.attr("_node"), count) : nb::none();
    if (mapping.is_none()) {
        mapping = np().attr("arange")(count);
        Py_ssize_t index = 0;
        for (auto pair : rag.attr("nodes")("data"_a = true))
            mapping[pair[1]["labels"]] = nb::int_(index++);
    } else {
        mapping = mapping.attr("astype")(np().attr("int_"), "copy"_a = false);
    }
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
        .def("remove_node", [](RAG& g, Obj n) { g.remove(n); })
        .def("remove_edge", &RAG::remove_edge)
        .def("remove_edges_from",
             [](RAG& g, Obj edges) {
                 for (auto e : edges)
                     if (g.adj.contains(e[0]) && nb::cast<nb::dict>(g.adj[e[0]]).contains(e[1]))
                         g.remove_edge(e[0], e[1]);
             })
        .def("copy", &RAG::copy_python)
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
    b::register_plain_rag(nb::type<RAG>(), [](nb::handle graph, nb::handle src, nb::handle dst, nb::handle weight) {
        return nb::cast<RAG&>(graph).merge(nb::borrow<Obj>(src), nb::borrow<Obj>(dst),
                                           nb::borrow<Obj>(weight), true, nb::none(), nb::none());
    });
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
