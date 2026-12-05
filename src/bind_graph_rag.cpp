#ifdef SLIMCV_GRAPH_RAG_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif
#include "bind_numpy.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "graph_rag_internal.hpp"
#include "numpy_pairwise.hpp"
#include "simd_graph_rag_avx2.hpp"
#include "slimcv/graph_rag.hpp"
#include "slimcv/runtime.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/unordered_map.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace rag = slimcv::graph_rag;
namespace bindings = slimcv::bindings;

namespace {

void check_array(const slimcv::bindings::array& array, bool native = true) {
    bindings::check_array_storage_with_buffers(array);
    if (!bindings::is_exact_ndarray(array) || !bindings::is_aligned(array) ||
        !(array.flags() & slimcv::bindings::array::c_style) ||
        (native && !bindings::is_native_byteorder(array.dtype()))) {
        throw nb::value_error("RAG requires a contiguous aligned native array");
    }
}

template<class T>
const T* check_typed(const slimcv::bindings::array& array) {
    check_array(array);
    const auto dtype = array.dtype();
    const char kind = dtype.kind();
    const auto width = dtype.itemsize();
    bool match = false;
    if constexpr (std::is_same_v<T, std::uint8_t>) match = (kind == 'u' && width == 1);
    else if constexpr (std::is_same_v<T, std::int32_t>) match = (kind == 'i' && width == 4);
    else if constexpr (std::is_same_v<T, std::int64_t>) match = (kind == 'i' && width == 8);
    else if constexpr (std::is_same_v<T, double>) match = (kind == 'f' && width == 8);
    else static_assert(!sizeof(T*), "unsupported RAG typed array");
    if (!match) {
        throw nb::type_error("unexpected RAG array dtype");
    }
    return static_cast<const T*>(array.data());
}

std::vector<std::size_t> shape(const slimcv::bindings::array& labels) {
    return {labels.shape(), labels.shape() + labels.ndim()};
}

using rag::LabelKind;
enum class PixelKind { u8, f32, f64 };

LabelKind label_kind_of(const slimcv::bindings::dtype& dtype) {
    // NumPy may assign different type numbers to equal-width C integer types.
    const auto kind = dtype.kind();
    const auto width = dtype.itemsize();
    if (kind == 'u' && width == 1) return LabelKind::u8;
    if (kind == 'i' && width == 2) return LabelKind::i16;
    if (kind == 'u' && width == 2) return LabelKind::u16;
    if (kind == 'i' && width == 4) return LabelKind::i32;
    if (kind == 'i' && width == 8) return LabelKind::i64;
    throw nb::type_error("unsupported RAG label dtype");
}

PixelKind pixel_kind_of(const slimcv::bindings::dtype& dtype) {
    const auto kind = dtype.kind();
    const auto width = dtype.itemsize();
    if (kind == 'u' && width == 1) return PixelKind::u8;
    if (kind == 'f' && width == 4) return PixelKind::f32;
    if (kind == 'f' && width == 8) return PixelKind::f64;
    throw nb::type_error("unsupported RAG pixel dtype");
}

template<class Function>
auto with_label_type(LabelKind kind, Function&& use) {
    switch (kind) {
        case LabelKind::u8: return use(std::type_identity<std::uint8_t>{});
        case LabelKind::i16: return use(std::type_identity<std::int16_t>{});
        case LabelKind::u16: return use(std::type_identity<std::uint16_t>{});
        case LabelKind::i32: return use(std::type_identity<std::int32_t>{});
        case LabelKind::i64: return use(std::type_identity<std::int64_t>{});
    }
    throw nb::type_error("unsupported RAG label dtype");
}

template<class Function>
auto with_labels(const slimcv::bindings::array& labels, Function&& use) {
    check_array(labels);
    return with_label_type(label_kind_of(labels.dtype()), [&](auto type) {
        using T = typename decltype(type)::type;
        return use(static_cast<const T*>(labels.data()));
    });
}

template<class LabelT>
std::vector<rag::RegionColor> compute_colors_for_label(
    const LabelT* ids, const std::byte* rgb_raw, PixelKind pkind,
    std::size_t size, std::size_t slots,
    std::vector<rag::Edge>* edges, const std::vector<std::size_t>* extents, int connectivity) {
    std::vector<rag::RegionColor> regions;
    switch (pkind) {
        case PixelKind::u8:
            regions = rag::region_colors(ids, reinterpret_cast<const std::uint8_t*>(rgb_raw), size, slots);
            break;
        case PixelKind::f32:
            regions = rag::region_colors(ids, reinterpret_cast<const float*>(rgb_raw), size, slots);
            break;
        case PixelKind::f64:
            regions = rag::region_colors(ids, reinterpret_cast<const double*>(rgb_raw), size, slots);
            break;
    }
    if (edges && extents) {
        *edges = rag::adjacency(ids, *extents, connectivity);
    }
    return regions;
}

std::vector<rag::RegionColor> compute_region_colors(
    const slimcv::bindings::array& labels, const slimcv::bindings::array& rgb, std::size_t slots,
    std::vector<rag::Edge>* edges = nullptr,
    const std::vector<std::size_t>* extents = nullptr, int connectivity = 0) {
    check_array(labels);
    check_array(rgb);
    const auto lkind = label_kind_of(labels.dtype());
    const auto pkind = pixel_kind_of(rgb.dtype());
    const auto size = static_cast<std::size_t>(labels.size());
    constexpr auto changed = "RAG color input changed during execution";
    const bindings::ValidatedView label_view(labels, labels.dtype(), changed);
    const bindings::ValidatedView rgb_view(rgb, rgb.dtype(), changed);
    return bindings::ValidatedView::with_gil_released<const std::byte, const std::byte>(
        [&](auto ids_span, auto rgb_span) {
            return with_label_type(lkind, [&](auto type) {
                using T = typename decltype(type)::type;
                return compute_colors_for_label(reinterpret_cast<const T*>(ids_span.data()),
                                                rgb_span.data(), pkind, size, slots, edges, extents, connectivity);
            });
        }, label_view, rgb_view);
}

template<class T>
slimcv::bindings::array to_array(const std::vector<T>& values) {
    const Py_ssize_t out_shape[] = {static_cast<Py_ssize_t>(values.size())};
    auto output = bindings::empty_c_array(slimcv::bindings::dtype::of<T>(), out_shape, 1);
    if (!values.empty()) {
        std::memcpy(output.mutable_data(), values.data(), values.size() * sizeof(T));
    }
    return output;
}

void check_csr(const slimcv::bindings::array& offsets, const slimcv::bindings::array& indices, const slimcv::bindings::array& weights) {
    check_typed<std::int32_t>(offsets);
    check_typed<std::int32_t>(indices);
    check_typed<double>(weights);
    if (offsets.ndim() != 1 || offsets.size() < 1 || indices.ndim() != 1 ||
        weights.ndim() != 1 || indices.size() != weights.size()) {
        throw nb::value_error("invalid RAG sparse buffers");
    }
}

struct NumpyScalarTypes {
    nb::object intp;
    nb::object default_int;
    nb::object int32;
    nb::object int64;
    nb::object uint32;
    nb::object uint64;
    nb::object float32;
    nb::object float64;
    slimcv::bindings::dtype intp_dtype;
    slimcv::bindings::dtype int32_dtype;
    slimcv::bindings::dtype int64_dtype;
    slimcv::bindings::dtype float32_dtype;
    slimcv::bindings::dtype float64_dtype;
    slimcv::bindings::dtype count_dtype;
    nb::tuple threshold_integers;
    nb::tuple threshold_scalars;
    nb::tuple merge_integers;
};

struct MergeNames {
    nb::str heap_item{"heap item"};
    nb::str weight{"weight"};
    nb::str labels{"labels"};
    nb::str ncut_label{"ncut label"};
    nb::str adjacency{"adj"};
    nb::str atlas{"_atlas"};
    nb::str values{"values"};
    nb::str items{"items"};
    nb::str priv_adj{"_adj"};
    nb::str priv_node{"_node"};
    nb::str priv_nodes{"_nodes"};
    nb::str max_id{"max_id"};
    nb::str cache{"_cache"};
    nb::str merge_nodes{"merge_nodes"};
    nb::str add_edge{"add_edge"};
    nb::str add_node{"add_node"};
    nb::str remove_node{"remove_node"};
    nb::str neighbors{"neighbors"};
    nb::str next_id{"next_id"};
    nb::str add_node_silent{"_add_node_silent"};
    nb::str adj_prop{"adj"};
    nb::str nodes_prop{"nodes"};
    nb::str dict_attr{"__dict__"};
    nb::str random{"random"};
    nb::int_ valid{3};
    nb::int_ one{1};
    nb::float_ infinity{std::numeric_limits<double>::infinity()};
};

struct GraphRagModuleState {
    NumpyScalarTypes types;
    MergeNames names;
};

GraphRagModuleState* g_module_state = nullptr;

const GraphRagModuleState& module_state() {
    if (!g_module_state) {
        throw std::runtime_error("graph_rag module state not initialized");
    }
    return *g_module_state;
}

PyObject* dict_item(PyObject* dict, PyObject* key) {
    auto* result = PyDict_GetItemWithError(dict, key);
    if (!result && PyErr_Occurred()) {
        throw nb::python_error();
    }
    return result;
}

PyObject* plain_dict_item(PyObject* dict, PyObject* key) {
    auto* item = dict_item(dict, key);
    return item && PyDict_CheckExact(item) ? item : nullptr;
}

template<class Object>
Object checked_python_result(PyObject* result) {
    if (!result) throw nb::python_error();
    return nb::steal<Object>(result);
}

bool exact_type(PyObject* object, nb::handle type) {
    return PyType_Check(type.ptr()) && reinterpret_cast<PyObject*>(Py_TYPE(object)) == type.ptr();
}

bool integer_node(PyObject* node, const nb::tuple& types) {
    return PyLong_CheckExact(node) ||
        std::any_of(types.begin(), types.end(), [&](auto type) { return exact_type(node, type); });
}

bool extract_int64(PyObject* obj, const nb::tuple& integer_types, std::int64_t& out,
                   const NumpyScalarTypes* types = nullptr) {
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const auto val = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (PyErr_Occurred()) throw nb::python_error();
        if (overflow) return false;
        out = static_cast<std::int64_t>(val);
        return true;
    }
    if (!integer_node(obj, integer_types)) return false;
    if (types) {
        PyObject* tp = reinterpret_cast<PyObject*>(Py_TYPE(obj));
        if (tp == types->int64.ptr() ||
            (tp == types->intp.ptr() && types->intp_dtype.itemsize() == 8)) {
            std::int64_t val = 0;
            PyArray_ScalarAsCtype(obj, &val);
            out = val;
            return true;
        }
        if (tp == types->int32.ptr() ||
            (tp == types->intp.ptr() && types->intp_dtype.itemsize() == 4)) {
            std::int32_t val = 0;
            PyArray_ScalarAsCtype(obj, &val);
            out = static_cast<std::int64_t>(val);
            return true;
        }
        if (tp == types->uint32.ptr()) {
            std::uint32_t val = 0;
            PyArray_ScalarAsCtype(obj, &val);
            out = static_cast<std::int64_t>(val);
            return true;
        }
        if (tp == types->uint64.ptr()) {
            std::uint64_t val = 0;
            PyArray_ScalarAsCtype(obj, &val);
            if (val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return false;
            }
            out = static_cast<std::int64_t>(val);
            return true;
        }
    }
    auto holder = nb::steal<nb::object>(PyNumber_Index(obj));
    if (!holder) throw nb::python_error();
    int overflow = 0;
    const auto val = PyLong_AsLongLongAndOverflow(holder.ptr(), &overflow);
    if (PyErr_Occurred()) throw nb::python_error();
    if (overflow) return false;
    out = static_cast<std::int64_t>(val);
    return true;
}

std::size_t bounded_index(PyObject* value, std::size_t slots, const nb::tuple& types,
                          const NumpyScalarTypes* scalar_types = nullptr) {
    std::int64_t number = 0;
    if (!extract_int64(value, types, number, scalar_types)) {
        return slots;
    }
    return number >= 0 && static_cast<unsigned long long>(number) < slots
        ? static_cast<std::size_t>(number) : slots;
}

void set_dict_item(PyObject* dict, PyObject* key, PyObject* value) {
    if (PyDict_SetItem(dict, key, value) < 0) {
        throw nb::python_error();
    }
}

nb::dict new_presized_dict(Py_ssize_t minused) {
    return checked_python_result<nb::dict>(minused > 0 ? _PyDict_NewPresized(minused) : PyDict_New());
}

nb::dict copy_dict(PyObject* source) {
    return checked_python_result<nb::dict>(PyDict_Copy(source));
}

std::pair<PyObject*, PyObject*> item_pair(nb::handle item) {
    return {PyTuple_GET_ITEM(item.ptr(), 0), PyTuple_GET_ITEM(item.ptr(), 1)};
}

bool is_builtin_int_scalar(PyObject* obj, const NumpyScalarTypes* types) {
    if (PyLong_CheckExact(obj)) return true;
    if (!types) return false;
    PyObject* tp = reinterpret_cast<PyObject*>(Py_TYPE(obj));
    return tp == types->intp.ptr() || tp == types->int32.ptr() || tp == types->int64.ptr() ||
           tp == types->uint32.ptr() || tp == types->uint64.ptr();
}

nb::object copy_graph_data(const nb::dict& nodes, const nb::dict& adjacency,
                           const nb::tuple& integer_types,
                           const NumpyScalarTypes* types = nullptr) {
    const Py_ssize_t n_nodes = PyDict_GET_SIZE(nodes.ptr());
    const Py_ssize_t n_adj = PyDict_GET_SIZE(adjacency.ptr());
    nb::dict node_copy = new_presized_dict(n_nodes);
    nb::dict adjacency_copy = new_presized_dict(n_adj);
    // A supplied scalar type may run Python while hashing or comparing keys.
    {
        Py_ssize_t pos = 0;
        PyObject* node = nullptr;
        PyObject* attrs = nullptr;
        while (PyDict_Next(nodes.ptr(), &pos, &node, &attrs)) {
            if (!integer_node(node, integer_types) || !PyDict_CheckExact(attrs)) {
                return nb::none();
            }
            const bool safe_key = is_builtin_int_scalar(node, types);
            auto node_owner = safe_key ? nb::object() : nb::borrow<nb::object>(node);
            auto attrs_owner = safe_key ? nb::object() : nb::borrow<nb::object>(attrs);
            set_dict_item(node_copy.ptr(), node, copy_dict(attrs).ptr());
            set_dict_item(adjacency_copy.ptr(), node, nb::dict().ptr());
            if (!safe_key && PyDict_GET_SIZE(nodes.ptr()) != n_nodes) {
                return nb::none();
            }
        }
    }
    {
        Py_ssize_t pos = 0;
        PyObject* node = nullptr;
        PyObject* neighbors = nullptr;
        while (PyDict_Next(adjacency.ptr(), &pos, &node, &neighbors)) {
            if (!integer_node(node, integer_types) || !PyDict_CheckExact(neighbors)) {
                return nb::none();
            }
            const bool safe_node = is_builtin_int_scalar(node, types);
            auto node_owner = safe_node ? nb::object() : nb::borrow<nb::object>(node);
            auto nbrs_owner = nb::borrow<nb::object>(neighbors);
            auto* target = dict_item(adjacency_copy.ptr(), node);
            if (!target || (!safe_node && PyDict_GET_SIZE(adjacency.ptr()) != n_adj)) {
                return nb::none();
            }
            const Py_ssize_t n_nbrs = PyDict_GET_SIZE(neighbors);
            Py_ssize_t npos = 0;
            PyObject* neighbor = nullptr;
            PyObject* attrs = nullptr;
            while (PyDict_Next(neighbors, &npos, &neighbor, &attrs)) {
                if (!integer_node(neighbor, integer_types) || !PyDict_CheckExact(attrs)) {
                    return nb::none();
                }
                const bool safe_nbr = is_builtin_int_scalar(neighbor, types);
                auto nbr_owner = safe_nbr ? nb::object() : nb::borrow<nb::object>(neighbor);
                auto attrs_owner = safe_nbr ? nb::object() : nb::borrow<nb::object>(attrs);
                if (dict_item(target, neighbor)) {
                    continue;
                }
                auto* reverse = dict_item(adjacency_copy.ptr(), neighbor);
                if (!reverse) {
                    return nb::none();
                }
                const auto data = copy_dict(attrs);
                set_dict_item(target, neighbor, data.ptr());
                set_dict_item(reverse, node, data.ptr());
                if ((!safe_node || !safe_nbr) &&
                    (PyDict_GET_SIZE(adjacency.ptr()) != n_adj || PyDict_GET_SIZE(neighbors) != n_nbrs)) {
                    return nb::none();
                }
            }
        }
    }
    return nb::make_tuple(node_copy, adjacency_copy);
}

template<class T>
std::size_t label_slots(const slimcv::bindings::array& labels, const T* data, bool require_max_plus_one = true) {
    const auto size = static_cast<std::size_t>(labels.size());
    if (!size || size > (std::size_t{1} << 30)) {
        return 0;
    }
    const auto scan = [&]() -> std::size_t {
        const auto limit = 4 * std::clamp(size, std::size_t{16384}, std::size_t{1} << 18);
        T low = data[0];
        T high = low;
#ifdef SLIMCV_AVX2
        if (slimcv::has_avx2()) {
            rag::minmax_avx2(data, size, low, high);
        } else
#endif
        {
            for (std::size_t i = 1; i < size; ++i) {
                low = std::min(low, data[i]);
                high = std::max(high, data[i]);
            }
        }
        const bool overflow = require_max_plus_one && high == std::numeric_limits<T>::max();
        return low < 0 || overflow || static_cast<std::uint64_t>(high) >= limit
            ? 0 : static_cast<std::size_t>(high) + 1;
    };
    if (size < 65536) {
        return scan();
    }
    nb::gil_scoped_release release;
    return scan();
}

nb::object merge_mapping(const nb::dict& nodes, std::size_t slots,
                         const nb::tuple& integer_types,
                         const NumpyScalarTypes* types = nullptr) {
    if (slots > (std::size_t{1} << 30)) {
        throw nb::value_error("RAG mapping slots exceed bound");
    }
    const Py_ssize_t map_shape[] = {static_cast<Py_ssize_t>(slots)};
    auto mapping = bindings::empty_c_array(slimcv::bindings::dtype::of<Py_ssize_t>(), map_shape, 1);
    auto* output = static_cast<Py_ssize_t*>(mapping.mutable_data());
    std::iota(output, output + slots, Py_ssize_t{0});
    const nb::str labels("labels");
    Py_ssize_t region = 0;
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* attrs = nullptr;
    while (PyDict_Next(nodes.ptr(), &pos, &key, &attrs)) {
        auto* values = PyDict_CheckExact(attrs) ? dict_item(attrs, labels.ptr()) : nullptr;
        if (!values || !PyList_CheckExact(values)) {
            return nb::none();
        }
        const Py_ssize_t len = PyList_GET_SIZE(values);
        for (Py_ssize_t i = 0; i < len; ++i) {
            const auto id = bounded_index(PyList_GET_ITEM(values, i), slots, integer_types, types);
            if (PyList_GET_SIZE(values) != len || id == slots) {
                return nb::none();
            }
            output[id] = region;
        }
        ++region;
    }
    return std::move(mapping);
}

nb::list heap_entry(PyObject* weight, PyObject* first, PyObject* second) {
    auto entry = bindings::sized_list(4);
    bindings::list_set_item(entry, 0, weight);
    bindings::list_set_item(entry, 1, first);
    bindings::list_set_item(entry, 2, second);
    bindings::list_set_item(entry, 3, Py_True);
    return entry;
}

bool invalidate_entry_list(PyObject* attrs, const nb::str& heap_item,
                           const nb::int_& valid, bool allow_python) {
    auto* item = dict_item(attrs, heap_item.ptr());
    if (!item) return true;
    if (PyList_CheckExact(item) && PyList_GET_SIZE(item) > 3 &&
        PyBool_Check(PyList_GET_ITEM(item, 3))) {
        if (PyList_SetItem(item, 3, Py_NewRef(Py_False)) < 0) {
            throw nb::python_error();
        }
        return true;
    }
    if (!allow_python) return false;
    auto old_obj = nb::borrow<nb::object>(item);
    old_obj[valid] = nb::bool_(false);
    return true;
}

void invalidate_heap(nb::handle graph, nb::handle src, nb::handle dst, nb::handle atlas_type,
                     const nb::str& heap_item, const nb::int_& valid, const nb::str& adjacency,
                     const nb::str& atlas, const nb::str& values) {
    for (auto node : {src, dst}) {
        nb::object neighbors = graph.attr(adjacency)[node];
        if (exact_type(neighbors.ptr(), atlas_type)) {
            const nb::object backing = neighbors.attr(atlas);
            if (PyDict_CheckExact(backing.ptr())) {
                neighbors = backing;
            }
        }
        // Use the dict's iterator so custom attribute objects can still run
        // Python and have size-changing mutations detected.
        for (auto attrs : neighbors.attr(values)()) {
            if (PyDict_CheckExact(attrs.ptr())) {
                invalidate_entry_list(attrs.ptr(), heap_item, valid, true);
            } else {
                attrs[heap_item][valid] = nb::bool_(false);
            }
        }
    }
}

bool extract_threshold_double(PyObject* obj, nb::handle float64, double& out) {
    if (PyFloat_CheckExact(obj) || (exact_type(obj, float64) && PyFloat_Check(obj))) {
        out = PyFloat_AS_DOUBLE(obj);
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const auto val = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (PyErr_Occurred()) throw nb::python_error();
        if (!overflow && val >= -(1LL << 53) && val <= (1LL << 53)) {
            out = static_cast<double>(val);
            return true;
        }
    }
    return false;
}

bool extract_exact_float32(PyObject* obj, nb::handle float32, float& out) {
    if (exact_type(obj, float32)) {
        PyArray_ScalarAsCtype(obj, &out);
        return true;
    }
    return false;
}

nb::object threshold_graph(const nb::dict& adjacency, const nb::dict& node_data,
                           const nb::object& threshold, const nb::tuple& integer_types,
                           const nb::tuple& scalar_types, nb::handle float32, nb::handle float64,
                           std::size_t slots, bool apply = false, bool mutate = true,
                           const NumpyScalarTypes* types = nullptr) {
    if (!PyDict_CheckExact(adjacency.ptr())) return nb::none();
    const auto count = static_cast<std::size_t>(PyDict_GET_SIZE(adjacency.ptr()));
    std::vector<nb::handle> nodes;
    std::vector<PyObject*> nbr_dicts;
    nodes.reserve(count);
    nbr_dicts.reserve(count);
    auto scalar = [&](PyObject* value) {
        if (PyLong_CheckExact(value) || PyFloat_CheckExact(value)) {
            return true;
        }
        for (auto type : scalar_types) {
            if (exact_type(value, type)) {
                return true;
            }
        }
        return false;
    };
    {
        Py_ssize_t pos = 0;
        PyObject* node = nullptr;
        PyObject* neighbors = nullptr;
        while (PyDict_Next(adjacency.ptr(), &pos, &node, &neighbors)) {
            if (!scalar(node) || !PyDict_CheckExact(neighbors)) {
                return nb::none();
            }
            nodes.emplace_back(node);
            nbr_dicts.push_back(neighbors);
        }
    }
    std::vector<std::size_t> ids;
    if (slots && count <= slots && slots <= std::max<std::size_t>(64, 4 * count)) {
        ids.reserve(count);
        for (auto key : nodes) {
            const auto id = bounded_index(key.ptr(), slots, integer_types, types);
            if (id == slots) {
                ids.clear();
                break;
            }
            ids.push_back(id);
        }
    }
    const bool dense = !ids.empty();
    std::vector<std::size_t> dense_positions;
    nb::object positions;
    if (dense) {
        dense_positions.assign(slots, count);
        for (std::size_t i = 0; i < count; ++i) {
            dense_positions[ids[i]] = i;
        }
    }
    const auto position_of = [&](PyObject* key) {
        if (dense) {
            const auto id = bounded_index(key, slots, integer_types, types);
            if (id != slots && dense_positions[id] != count) {
                return dense_positions[id];
            }
        }
        if (!scalar(key)) {
            return count;
        }
        // NetworkX may retain a neighbor key such as 1.0 for an
        // integer node 1. Resolve these aliases with Python equality.
        if (!positions) {
            positions = nb::dict();
            for (std::size_t i = 0; i < count; ++i) {
                positions[nodes[i]] = nb::int_(i);
            }
        }
        auto* position = dict_item(positions.ptr(), key);
        return position ? static_cast<std::size_t>(PyLong_AsSsize_t(position)) : count;
    };
    const nb::str weight("weight");
    if (!scalar(threshold.ptr())) return nb::none();
    double thresh_val = 0.0;
    float thresh_f32 = 0.0f;
    const bool thresh_is_double = extract_threshold_double(threshold.ptr(), float64, thresh_val);
    const bool thresh_is_f32 = !thresh_is_double && extract_exact_float32(threshold.ptr(), float32, thresh_f32);
    const bool fast = apply && (thresh_is_double || thresh_is_f32);
    std::vector<std::pair<PyObject*, PyObject*>> removed_pairs;
    std::vector<rag::Edge> kept;
    kept.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        PyObject* node = nodes[i].ptr();
        PyObject* neighbors = nbr_dicts[i];
        auto nbr_owner = nb::borrow<nb::object>(neighbors);
        bool ran_python = false;
        const auto visit = [&](PyObject* other, PyObject* data) {
            if (!PyDict_CheckExact(data)) {
                return false;
            }
            const auto j = position_of(other);
            if (j == count) {
                return false;
            }
            if (j < i) {
                return true;
            }
            auto* value = PyDict_GetItemWithError(data, weight.ptr());
            if (!value) {
                if (!PyErr_Occurred()) {
                    PyErr_SetObject(PyExc_KeyError, weight.ptr());
                }
                throw nb::python_error();
            }
            int compare;
            double val = 0.0;
            float val_f32 = 0.0f;
            if (thresh_is_double && extract_threshold_double(value, float64, val)) {
                compare = (val >= thresh_val) ? 1 : 0;
            } else if (thresh_is_f32 && extract_exact_float32(value, float32, val_f32)) {
                compare = (val_f32 >= thresh_f32) ? 1 : 0;
            } else {
                if (!scalar(value)) return false;
                ran_python = true;
                const auto owner = nb::borrow<nb::object>(value);
                compare = PyObject_RichCompareBool(owner.ptr(), threshold.ptr(), Py_GE);
            }
            if (compare < 0) {
                throw nb::python_error();
            }
            if (compare) {
                if (mutate) {
                    removed_pairs.emplace_back(node, other);
                }
            } else if (i != j) {
                kept.push_back({static_cast<rag::Label>(i), static_cast<rag::Label>(j)});
            }
            return true;
        };
        Py_ssize_t cursor = 0;
        PyObject* other = nullptr;
        PyObject* data = nullptr;
        while (PyDict_Next(neighbors, &cursor, &other, &data)) {
            const bool safe_key = is_builtin_int_scalar(other, types) ||
                PyFloat_CheckExact(other) || exact_type(other, float64) || exact_type(other, float32);
            auto key_owner = (safe_key && fast) ? nb::object() : nb::borrow<nb::object>(other);
            auto data_owner = (safe_key && fast) ? nb::object() : nb::borrow<nb::object>(data);
            const auto length = PyDict_GET_SIZE(neighbors);
            ran_python = false;
            if (!visit(other, data)) return nb::none();
            if ((!safe_key || !fast || ran_python) &&
                (PyDict_GET_SIZE(neighbors) != length ||
                 PyDict_GET_SIZE(adjacency.ptr()) != static_cast<Py_ssize_t>(count) ||
                 dict_item(adjacency.ptr(), node) != neighbors)) {
                return nb::none();
            }
        }
    }
    std::vector<rag::Label> components;
    {
        nb::gil_scoped_release release;
        components = rag::components(count, kept);
    }
    const auto removed_edges = [&]() -> nb::list {
        if (!mutate || removed_pairs.empty()) return nb::list();
        auto materialize = [&]() -> nb::list {
            auto out = bindings::sized_list(removed_pairs.size());
            for (std::size_t idx = 0; idx < removed_pairs.size(); ++idx) {
                bindings::list_set_item(out, idx, nb::make_tuple(nb::handle(removed_pairs[idx].first),
                                                                 nb::handle(removed_pairs[idx].second)));
            }
            return out;
        };
        if (!(apply && dense)) return materialize();
        struct Removal {
            nb::object first, second, forward, reverse;
        };
        std::vector<Removal> targets;
        targets.reserve(removed_pairs.size());
        for (const auto& [a, b] : removed_pairs) {
            auto* first = dict_item(adjacency.ptr(), a);
            auto* second = dict_item(adjacency.ptr(), b);
            if (!first || !second || !PyDict_CheckExact(first) || !PyDict_CheckExact(second)) {
                return materialize();
            }
            auto first_owner = nb::borrow<nb::object>(first);
            auto second_owner = nb::borrow<nb::object>(second);
            auto forward = nb::borrow<nb::object>(dict_item(first, b));
            auto reverse = nb::borrow<nb::object>(dict_item(second, a));
            if (!forward || !reverse) return materialize();
            targets.push_back({std::move(first_owner), std::move(second_owner),
                               std::move(forward), std::move(reverse)});
        }
        std::size_t index = 0;
        for (const auto& [a, b] : removed_pairs) {
            const auto& target = targets[index++];
            auto* first = target.first.ptr();
            auto* second = target.second.ptr();
            if (PyDict_DelItem(first, b) < 0 || (first != second && PyDict_DelItem(second, a) < 0)) {
                throw nb::python_error();
            }
        }
        return nb::list();
    };
    if (dense) {
        const nb::str labels("labels");
        std::size_t singletons = 0;
        for (; singletons < count; ++singletons) {
            auto key = nodes[singletons];
            auto* attrs = dict_item(node_data.ptr(), key.ptr());
            auto* values = attrs && PyDict_CheckExact(attrs) ? dict_item(attrs, labels.ptr()) : nullptr;
            if (!values || !PyList_CheckExact(values) || PyList_GET_SIZE(values) != 1) {
                break;
            }
            auto* value = PyList_GET_ITEM(values, 0);
            if (value != key.ptr() && bounded_index(value, slots, integer_types, types) != ids[singletons]) {
                break;
            }
        }
        if (singletons == count) {
            if (slots > (std::size_t{1} << 30)) {
                throw nb::value_error("RAG threshold slots exceed bound");
            }
            const Py_ssize_t map_shape[] = {static_cast<Py_ssize_t>(slots)};
            auto mapping = bindings::empty_c_array(slimcv::bindings::dtype::of<rag::Label>(), map_shape, 1);
            auto* destination = static_cast<rag::Label*>(mapping.mutable_data());
            std::iota(destination, destination + slots, rag::Label{0});
            for (std::size_t i = 0; i < count; ++i) {
                destination[ids[i]] = components[i];
            }
            return nb::make_tuple(removed_edges(), std::move(mapping));
        }
    }
    auto assignments = bindings::sized_list(count);
    std::size_t next = 0;
    for (auto index : rag::component_order(components)) {
        bindings::list_set_item(assignments, next++, nb::make_tuple(nodes[index], components[index]));
    }
    return nb::make_tuple(removed_edges(), assignments);
}


nb::object vectorcall(nb::handle callable, std::initializer_list<PyObject*> args) {
    return checked_python_result<nb::object>(
        PyObject_Vectorcall(callable.ptr(), args.begin(), args.size(), nullptr));
}

template<class T>
nb::object numpy_scalar(T value, const bindings::dtype& dtype) {
    return checked_python_result<nb::object>(PyArray_Scalar(&value, dtype.descr(), nullptr));
}

nb::object make_int_scalar(std::int64_t val, const bindings::dtype& dtype, nb::handle type_obj) {
    if (dtype.itemsize() == 8) return numpy_scalar(val, dtype);
    if (dtype.itemsize() == 4 && std::in_range<std::int32_t>(val)) {
        return numpy_scalar(static_cast<std::int32_t>(val), dtype);
    }
    const nb::int_ py_val(val);
    return vectorcall(type_obj, {py_val.ptr()});
}

nb::object make_count_scalar(std::size_t count, const bindings::dtype& dtype, nb::handle type_obj) {
    if (std::in_range<std::int64_t>(count)) {
        return make_int_scalar(static_cast<std::int64_t>(count), dtype, type_obj);
    }
    const nb::int_ py_count(count);
    return vectorcall(type_obj, {py_count.ptr()});
}

nb::object make_float_scalar(double val, const bindings::dtype& dtype) {
    if (dtype.itemsize() == 4) return numpy_scalar(static_cast<float>(val), dtype);
    return numpy_scalar(val, dtype);
}

struct GraphData {
    nb::dict nodes, adjacency;
    nb::str labels{"labels"};

    void add_node(nb::handle node, nb::dict attrs) {
        nb::list membership;
        membership.append(node);
        set_dict_item(attrs.ptr(), labels.ptr(), membership.ptr());
        set_dict_item(nodes.ptr(), node.ptr(), attrs.ptr());
        set_dict_item(adjacency.ptr(), node.ptr(), nb::dict().ptr());
    }

    void add_edge(nb::handle first, nb::handle second, const nb::dict& attrs) {
        auto* adj_first = dict_item(adjacency.ptr(), first.ptr());
        auto* adj_second = dict_item(adjacency.ptr(), second.ptr());
        if (!adj_first || !adj_second) {
            throw nb::value_error("missing RAG node in adjacency dict");
        }
        auto first_owner = nb::borrow<nb::object>(adj_first);
        auto second_owner = nb::borrow<nb::object>(adj_second);
        set_dict_item(first_owner.ptr(), second.ptr(), attrs.ptr());
        set_dict_item(second_owner.ptr(), first.ptr(), attrs.ptr());
    }
};

nb::object color_graph(const slimcv::bindings::array& labels, const slimcv::bindings::array& rgb, std::size_t slots,
                       int connectivity, bool similarity, const nb::object& sigma,
                       const NumpyScalarTypes& types) {
    check_array(labels);
    check_array(rgb);
    if (slots > (std::size_t{1} << 28)) {
        throw nb::value_error("RAG color slots exceed bound");
    }
    if (rgb.size() % 3 || rgb.size() / 3 != labels.size()) {
        throw nb::value_error("RAG RGB image and labels differ in size");
    }
    const auto extents = shape(labels);
    std::vector<rag::Edge> edges;
    const std::vector<rag::RegionColor> regions =
        compute_region_colors(labels, rgb, slots, &edges, &extents, connectivity);
    // A region invisible to RAG's adjacency has historically been handled by
    // the provider. A finite bound also keeps subtraction and norm squaring safe.
    std::size_t active_regions = 0;
    for (const auto& region : regions) {
        if (region.count) {
            for (auto value : region.total) {
                if (!(std::abs(value) <= 1e140)) return nb::none();
            }
            ++active_regions;
        }
    }
    std::vector<std::uint32_t> deg(slots, 0);
    for (const auto& edge : edges) {
        const auto a = static_cast<std::size_t>(edge.first);
        const auto b = static_cast<std::size_t>(edge.second);
        if (a >= slots || b >= slots || !regions[a].count || !regions[b].count) return nb::none();
        ++deg[a];
        ++deg[b];
    }

    std::vector<nb::object> keys(slots);
    std::vector<PyObject*> adj_ptrs(slots, nullptr);
    std::vector<std::array<double, 3>> means(slots);
    nb::dict nodes = new_presized_dict(static_cast<Py_ssize_t>(active_regions));
    nb::dict adjacency = new_presized_dict(static_cast<Py_ssize_t>(active_regions));
    const nb::str labels_key("labels");
    const nb::str count_key("pixel count"), total_key("total color"), mean_key("mean color");
    const nb::str weight_key("weight");
    const auto& intp_dtype = types.count_dtype;
    const auto& float64_dtype = types.float64_dtype;
    const Py_ssize_t vec3_shape[] = {3};
    std::size_t found = 0;
    std::int64_t maximum = 0;
    const auto add = [&](std::size_t id) {
        if (adj_ptrs[id]) return;
        const auto& region = regions[id];
        keys[id] = make_int_scalar(static_cast<std::int64_t>(id), intp_dtype, types.default_int);
        ++found;
        maximum = std::max(maximum, static_cast<std::int64_t>(id));
        auto total = bindings::empty_c_array(float64_dtype, vec3_shape, 1);
        auto mean = bindings::empty_c_array(float64_dtype, vec3_shape, 1);
        std::copy(region.total.begin(), region.total.end(), static_cast<double*>(total.mutable_data()));
        for (std::size_t i = 0; i < 3; ++i) {
            means[id][i] = region.total[i] / static_cast<double>(region.count);
        }
        std::copy(means[id].begin(), means[id].end(), static_cast<double*>(mean.mutable_data()));
        nb::dict attrs = new_presized_dict(4);
        auto membership = bindings::sized_list(1);
        bindings::list_set_item(membership, 0, keys[id]);
        nb::int_ count_obj(region.count);
        set_dict_item(attrs.ptr(), count_key.ptr(), count_obj.ptr());
        set_dict_item(attrs.ptr(), total_key.ptr(), total.ptr());
        set_dict_item(attrs.ptr(), mean_key.ptr(), mean.ptr());
        set_dict_item(attrs.ptr(), labels_key.ptr(), membership.ptr());
        set_dict_item(nodes.ptr(), keys[id].ptr(), attrs.ptr());
        nb::dict nbr_dict = new_presized_dict(static_cast<Py_ssize_t>(deg[id]));
        set_dict_item(adjacency.ptr(), keys[id].ptr(), nbr_dict.ptr());
        adj_ptrs[id] = nbr_dict.ptr();
    };

    static bool dot_probed = false;
    static bool dot_is_sequential = false;
    slimcv::bindings::array delta;
    nb::object dot;
    double* difference = nullptr;
    auto ensure_delta = [&]() {
        if (!difference) {
            delta = bindings::empty_c_array(float64_dtype, vec3_shape, 1);
            dot = delta.attr("dot");
            difference = static_cast<double*>(delta.mutable_data());
        }
    };
    if (!dot_probed) {
        dot_probed = true;
        ensure_delta();
        constexpr double triplets[4][3] = {
            {1.0, 1.0 + 0x1p-26 - 0x1p-52, 0.0},
            {1.0 + 0x1p-26 + 0x1p-52, 0x1p-27, 0x1p-27},
            {0x1p-27, 1.0 + 0x1p-26 + 0x1p-52, 0x1p-27},
            {0x1p-27, 0x1p-27, 1.0 + 0x1p-26 + 0x1p-52},
        };
        bool match = true;
        for (const auto& t : triplets) {
            difference[0] = t[0];
            difference[1] = t[1];
            difference[2] = t[2];
            const double expected = rag::sequential_dot3(t[0], t[1], t[2]);
            const double got = nb::cast<double>(vectorcall(dot, {delta.ptr()}));
            if (std::memcmp(&expected, &got, sizeof(double)) != 0) {
                match = false;
                break;
            }
        }
        dot_is_sequential = match;
    }
    if (!dot_is_sequential && !edges.empty()) {
        ensure_delta();
    }

    const nb::float_ e(2.718281828459045);
    const nb::int_ two(2);
    double sigma_d = 0.0;
    const bool sigma_is_double = similarity &&
        (PyFloat_CheckExact(sigma.ptr()) || (exact_type(sigma.ptr(), types.float64) && PyFloat_Check(sigma.ptr()))) &&
        ((sigma_d = PyFloat_AS_DOUBLE(sigma.ptr())) > 0.0 && std::isfinite(sigma_d));
    for (const auto& edge : edges) {
        const auto a = static_cast<std::size_t>(edge.first);
        const auto b = static_cast<std::size_t>(edge.second);
        add(a);
        add(b);
        const double d0 = means[a][0] - means[b][0];
        const double d1 = means[a][1] - means[b][1];
        const double d2 = means[a][2] - means[b][2];
        double square;
        if (dot_is_sequential) {
            square = rag::sequential_dot3(d0, d1, d2);
        } else {
            const double diff[3]{d0, d1, d2};
            bool exact = true;
            for (std::size_t i = 0; i < 3; ++i) {
                difference[i] = diff[i];
                const auto scaled = 0x1p17 * diff[i];
                exact = exact && std::abs(scaled) <= 0x1p25 && scaled == std::trunc(scaled);
            }
            square = exact ? rag::sequential_dot3(d0, d1, d2) : nb::cast<double>(vectorcall(dot, {delta.ptr()}));
        }
        nb::object weight;
        const double dist = std::sqrt(square);
        if (similarity) {
            if (sigma_is_double) {
                const double exp_val = -(dist * dist) / sigma_d;
                auto exp_scalar = make_float_scalar(exp_val, float64_dtype);
                weight = nb::steal<nb::object>(PyNumber_Power(e.ptr(), exp_scalar.ptr(), Py_None));
                if (!weight) throw nb::python_error();
            } else {
                weight = make_float_scalar(dist, float64_dtype);
                weight = nb::steal<nb::object>(PyNumber_Power(weight.ptr(), two.ptr(), Py_None));
                if (!weight) throw nb::python_error();
                auto negative = nb::steal<nb::object>(PyNumber_Negative(weight.ptr()));
                if (!negative) throw nb::python_error();
                auto exponent = nb::steal<nb::object>(PyNumber_TrueDivide(negative.ptr(), sigma.ptr()));
                if (!exponent) throw nb::python_error();
                weight = nb::steal<nb::object>(PyNumber_Power(e.ptr(), exponent.ptr(), Py_None));
                if (!weight) throw nb::python_error();
            }
        } else {
            weight = make_float_scalar(dist, float64_dtype);
        }
        nb::dict attrs = new_presized_dict(1);
        set_dict_item(attrs.ptr(), weight_key.ptr(), weight.ptr());
        set_dict_item(adj_ptrs[a], keys[b].ptr(), attrs.ptr());
        set_dict_item(adj_ptrs[b], keys[a].ptr(), attrs.ptr());
    }
    if (found != active_regions) {
        return nb::none();
    }
    return nb::make_tuple(nodes, adjacency, make_int_scalar(maximum, intp_dtype, types.default_int));
}

nb::tuple boundary_graph_data(const std::vector<rag::BoundaryEdge>& edges, bool totals,
                              nb::handle index, nb::handle scalar, nb::handle count_type) {
    GraphData graph;
    const nb::str weight_key("weight"), count_key("count");
    rag::Label max_node = -1;
    bool dense_cache = !edges.empty();
    for (const auto& edge : edges) {
        if (edge.edge.first < 0 || edge.edge.second < 0) {
            dense_cache = false;
            break;
        }
        max_node = std::max(max_node, std::max(edge.edge.first, edge.edge.second));
    }
    if (max_node > (rag::Label{1} << 22)) dense_cache = false;

    const auto index_dtype = slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(index));
    const auto scalar_dtype = slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(scalar));
    const auto count_dtype = slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(count_type));
    const std::size_t cache_size = dense_cache ? static_cast<std::size_t>(max_node) + 1 : 0;
    std::vector<nb::object> first_cache(cache_size);
    std::vector<nb::object> second_cache(cache_size);
    std::vector<std::uint32_t> node_deg(cache_size, 0);
    std::vector<PyObject*> adj_ptrs(cache_size, nullptr);
    std::unordered_map<rag::Label, nb::object> first_map, second_map;
    std::array<nb::object, 65> count_cache;

    if (dense_cache) {
        std::size_t unique_nodes = 0;
        for (const auto& edge : edges) {
            const auto u = static_cast<std::size_t>(edge.edge.first);
            const auto v = static_cast<std::size_t>(edge.edge.second);
            if (node_deg[u]++ == 0) ++unique_nodes;
            if (node_deg[v]++ == 0) ++unique_nodes;
        }
        graph.nodes = new_presized_dict(static_cast<Py_ssize_t>(unique_nodes));
        graph.adjacency = new_presized_dict(static_cast<Py_ssize_t>(unique_nodes));
    }

    auto get_first = [&](rag::Label id) -> nb::handle {
        if (dense_cache) {
            auto& entry = first_cache[static_cast<std::size_t>(id)];
            if (!entry) entry = nb::int_(id);
            return entry;
        }
        auto& entry = first_map[id];
        if (!entry) entry = nb::int_(id);
        return entry;
    };
    auto get_second = [&](rag::Label id) -> nb::handle {
        if (dense_cache) {
            auto& entry = second_cache[static_cast<std::size_t>(id)];
            if (!entry) entry = make_int_scalar(id, index_dtype, index);
            return entry;
        }
        auto& entry = second_map[id];
        if (!entry) entry = make_int_scalar(id, index_dtype, index);
        return entry;
    };

    auto ensure_dense_node = [&](std::size_t idx, nb::handle key) -> PyObject* {
        if (adj_ptrs[idx]) return adj_ptrs[idx];
        nb::dict node_attrs = new_presized_dict(1);
        auto membership = bindings::sized_list(1);
        bindings::list_set_item(membership, 0, key);
        set_dict_item(node_attrs.ptr(), graph.labels.ptr(), membership.ptr());
        set_dict_item(graph.nodes.ptr(), key.ptr(), node_attrs.ptr());
        nb::dict nbr_dict = new_presized_dict(static_cast<Py_ssize_t>(node_deg[idx]));
        set_dict_item(graph.adjacency.ptr(), key.ptr(), nbr_dict.ptr());
        adj_ptrs[idx] = nbr_dict.ptr();
        return adj_ptrs[idx];
    };

    for (const auto& edge : edges) {
        const auto u = edge.edge.first;
        const auto v = edge.edge.second;
        const auto first = get_first(u);
        const auto second = get_second(v);
        const double w = totals ? edge.total / static_cast<double>(edge.count) : edge.total;
        nb::object weight_obj = make_float_scalar(w, scalar_dtype);
        nb::object count_holder;
        PyObject* count_ptr = nullptr;
        if (edge.count >= 1 && edge.count <= 64) {
            auto& cached = count_cache[edge.count];
            if (!cached) {
                cached = make_count_scalar(edge.count, count_dtype, count_type);
            }
            count_ptr = cached.ptr();
        } else {
            count_holder = make_count_scalar(edge.count, count_dtype, count_type);
            count_ptr = count_holder.ptr();
        }
        nb::dict attrs = new_presized_dict(2);
        set_dict_item(attrs.ptr(), weight_key.ptr(), weight_obj.ptr());
        set_dict_item(attrs.ptr(), count_key.ptr(), count_ptr);
        if (dense_cache) {
            PyObject* adj_u = ensure_dense_node(static_cast<std::size_t>(u), first);
            PyObject* adj_v = ensure_dense_node(static_cast<std::size_t>(v), second);
            set_dict_item(adj_u, second.ptr(), attrs.ptr());
            set_dict_item(adj_v, first.ptr(), attrs.ptr());
        } else {
            if (!dict_item(graph.nodes.ptr(), first.ptr())) graph.add_node(first, nb::dict());
            if (!dict_item(graph.nodes.ptr(), second.ptr())) graph.add_node(second, nb::dict());
            graph.add_edge(first, second, attrs);
        }
    }
    return nb::make_tuple(graph.nodes, graph.adjacency);
}

nb::object boundary_graph(const slimcv::bindings::array& labels, const slimcv::bindings::array& values,
                          int connectivity, nb::handle index, nb::handle float32,
                          nb::handle float64, nb::handle count_type) {
    check_array(labels);
    check_array(values);
    if (labels.size() != values.size()) {
        throw nb::value_error("RAG edge map and labels differ in size");
    }
    const auto vdtype = values.dtype();
    const char vkind = vdtype.kind();
    const auto vwidth = vdtype.itemsize();
    if (vkind == 'u' && vwidth == 1) {
        return nb::none();
    }
    if (vkind != 'f' || (vwidth != 4 && vwidth != 8)) {
        throw nb::type_error("unsupported RAG pixel dtype");
    }
    const void* vdata = values.data();
    if (values.size() > 0) {
        const double limit = vwidth == 4 ? 0x1p16 : 0x1p45;
        const double v0 = vwidth == 4
            ? static_cast<double>(static_cast<const float*>(vdata)[0])
            : static_cast<const double*>(vdata)[0];
        if (!(std::abs(v0) < limit) || std::trunc(256.0 * v0) != 256.0 * v0) {
            return nb::none();
        }
    }
    const auto extents = shape(labels);
    const auto scalar = vwidth == 4 ? float32 : float64;
    std::vector<rag::BoundaryEdge> edges;
    const bool exact = with_labels(labels, [&](auto* ids) {
        nb::gil_scoped_release release;
        if (vwidth == 4) {
            return rag::boundary_exact(ids, static_cast<const float*>(vdata), extents, connectivity, edges);
        }
        return rag::boundary_exact(ids, static_cast<const double*>(vdata), extents, connectivity, edges);
    });
    if (!exact) return nb::none();
    return boundary_graph_data(edges, true, index, scalar, count_type);
}

nb::object boundary_csr_build(const slimcv::bindings::array& labels, const slimcv::bindings::array& values,
                              int connectivity, bool wide, std::size_t slots = 0) {
    check_array(labels);
    check_array(values);
    if (labels.size() != values.size()) {
        throw nb::value_error("RAG edge map and labels differ in size");
    }
    constexpr auto changed = "RAG boundary input changed during allocation";
    const auto extents = shape(labels);
    const auto label_dtype = labels.dtype();
    const auto value_dtype = values.dtype();
    const auto value_kind = value_dtype.kind();
    const auto elem_size = static_cast<std::size_t>(value_dtype.itemsize());
    if (!((value_kind == 'u' && elem_size == 1) ||
          (value_kind == 'f' && (elem_size == 4 || elem_size == 8)))) {
        throw nb::type_error("unsupported RAG pixel dtype");
    }
    rag::BoundaryCsrStrips strips = with_label_type(label_kind_of(label_dtype), [&](auto type) {
        using T = typename decltype(type)::type;
        const bindings::ValidatedView label_view(labels, label_dtype, changed);
        return bindings::ValidatedView::with_gil_released<const T>([&](auto ids) {
            return rag::extract_boundary_csr_strips(ids.data(), extents, connectivity, slots);
        }, label_view);
    });
    if (strips.exceeds_bound || !strips.layout.total) {
        return nb::none();
    }
    if (strips.layout.extent > (std::size_t{1} << 28) ||
        (!wide && (strips.layout.extent > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
                   strips.layout.total > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())))) {
        return nb::none();
    }
    const Py_ssize_t ptr_shape[] = {static_cast<Py_ssize_t>(strips.layout.extent + 1)};
    const Py_ssize_t data_shape[] = {static_cast<Py_ssize_t>(strips.layout.total)};
    const auto idx_dtype = wide ? slimcv::bindings::dtype::of<std::int64_t>() : slimcv::bindings::dtype::of<std::int32_t>();
    constexpr auto output_changed = "RAG boundary output changed during allocation";
    const bindings::ViewRequirements writable{.writeable = true};
    auto indptr = bindings::empty_c_array(idx_dtype, ptr_shape, 1);
    const bindings::ValidatedView ptr_view(indptr, idx_dtype, output_changed, writable);
    auto indices = bindings::empty_c_array(idx_dtype, data_shape, 1);
    const bindings::ValidatedView idx_view(indices, idx_dtype, output_changed, writable);
    auto data = bindings::empty_c_array(value_dtype, data_shape, 1);
    const bindings::ValidatedView data_view(data, value_dtype, output_changed, writable);

    check_array(labels);
    check_array(values);
    if (shape(labels) != extents || labels.size() != values.size() ||
        labels.dtype().num() != label_dtype.num() || values.dtype().num() != value_dtype.num()) {
        throw nb::value_error(changed);
    }
    // Scatter indexes the flat edge map. Its shape may differ from the labels
    // as long as the current element count and dtype still match the contract.
    const bindings::ValidatedView value_view(values, values.dtype(), changed);
    bindings::ValidatedView::with_gil_released<const std::byte, std::byte, std::byte, std::byte>(
        [&](auto val_src, auto ptr_out, auto idx_out, auto data_out) {
            rag::scatter_boundary_csr_strips(strips, val_src.data(), elem_size, wide,
                ptr_out.data(), idx_out.data(), data_out.data());
        }, value_view, ptr_view, idx_view, data_view);
    return nb::make_tuple(indptr, indices, data, strips.layout.extent);
}

rag::SparseIndices csr_indices(std::span<const std::byte> bytes, bool narrow) {
    if (narrow) {
        return std::span{reinterpret_cast<const std::int32_t*>(bytes.data()),
                         bytes.size() / sizeof(std::int32_t)};
    }
    return std::span{reinterpret_cast<const std::int64_t*>(bytes.data()),
                     bytes.size() / sizeof(std::int64_t)};
}

nb::tuple boundary_csr_collapse(const bindings::array& indptr, const bindings::array& indices,
                                const bindings::array& data, nb::handle int32, nb::handle int64,
                                nb::handle float32, nb::handle float64, nb::handle count_type) {
    const auto check_csr_int = [](const bindings::array& buffer) {
        check_array(buffer);
        const auto dtype = buffer.dtype();
        if (buffer.ndim() != 1 || dtype.kind() != 'i' ||
            (dtype.itemsize() != 4 && dtype.itemsize() != 8)) {
            throw nb::value_error("invalid RAG boundary CSR buffer");
        }
    };
    check_csr_int(indptr);
    check_csr_int(indices);
    check_array(data);
    if (!indptr.size() || data.ndim() != 1 || data.size() != indices.size()) {
        throw nb::value_error("invalid RAG boundary CSR shape");
    }
    const auto dtype = data.dtype();
    const auto dwidth = dtype.itemsize();
    if (dtype.kind() != 'f' || (dwidth != 4 && dwidth != 8)) {
        throw nb::type_error("unsupported RAG boundary data dtype");
    }
    const bool narrow_offsets = indptr.itemsize() == 4;
    const bool narrow_columns = indices.itemsize() == 4;
    constexpr auto changed = "RAG boundary CSR input changed during execution";
    const bindings::ValidatedView offsets_view(indptr, indptr.dtype(), changed);
    const bindings::ValidatedView columns_view(indices, indices.dtype(), changed);
    const bindings::ValidatedView values_view(data, dtype, changed);
    const auto edges = bindings::ValidatedView::with_gil_released<const std::byte, const std::byte, const std::byte>(
        [&](auto offsets, auto columns, auto values) {
            rag::BoundaryValues weights;
            if (dwidth == 4) {
                weights = std::span{reinterpret_cast<const float*>(values.data()),
                                    values.size() / sizeof(float)};
            } else {
                weights = std::span{reinterpret_cast<const double*>(values.data()),
                                    values.size() / sizeof(double)};
            }
            return rag::collapse_boundary_csr(csr_indices(offsets, narrow_offsets),
                                              csr_indices(columns, narrow_columns), weights);
        }, offsets_view, columns_view, values_view);
    return boundary_graph_data(edges, false, narrow_columns ? int32 : int64,
                               dwidth == 4 ? float32 : float64, count_type);
}

bool integer_kind(char kind) {
    return kind == 'i' || kind == 'u';
}

bool mapping_width(std::size_t width) {
    return width == 1 || width == 2 || width == 4 || width == 8;
}

bindings::array empty_like_shape(const bindings::ValidatedView& model, const bindings::dtype& dtype,
                                 const char* changed) {
    const auto ndim = static_cast<int>(model.ndim());
    auto result = bindings::empty_c_array(dtype, model.shape_data(), ndim);
    if (!bindings::shapes_equal(result, model.shape_data(), ndim)) {
        throw nb::value_error(changed);
    }
    return result;
}

bindings::array gather_labels(const bindings::array& labels, const bindings::array& mapping) {
    check_array(labels);
    check_array(mapping, false);
    const auto dtype = mapping.dtype();
    if (mapping.ndim() != 1 || !integer_kind(dtype.kind())) {
        throw nb::type_error("RAG mapping must be a one-dimensional integer array");
    }
    const auto width = static_cast<std::size_t>(dtype.itemsize());
    if (!mapping_width(width)) {
        throw std::invalid_argument("unsupported RAG mapping itemsize");
    }
    const auto kind = label_kind_of(labels.dtype());
    constexpr auto changed = "RAG gather input changed during allocation";
    const bindings::ValidatedView label_view(labels, labels.dtype(), changed);
    const bindings::ValidatedView map_view(mapping, dtype, changed, {.require_native = false});
    auto output = empty_like_shape(label_view, dtype, changed);
    const bindings::ValidatedView out_view(output, dtype, changed,
                                           {.writeable = true, .require_native = false});
    bindings::ValidatedView::with_gil_released<const std::byte, const std::byte, std::byte>(
        [&](auto ids, auto values, auto out) {
            rag::gather_labels(kind, ids, values, out, width);
        }, label_view, map_view, out_view);
    return output;
}

nb::tuple mapped_centroids(const bindings::array& labels, const bindings::array& mapping,
                           std::size_t slots, bool draw_boundaries) {
    check_array(labels);
    check_typed<rag::Label>(mapping);
    if (labels.ndim() != 2 || mapping.ndim() != 1 || slots > (std::size_t{1} << 27)) {
        throw nb::value_error("RAG centroids require a bounded two-dimensional array");
    }
    const auto kind = label_kind_of(labels.dtype());
    constexpr auto changed = "RAG centroid input changed during allocation";
    const bindings::ValidatedView label_view(labels, labels.dtype(), changed);
    const bindings::ValidatedView map_view(mapping, mapping.dtype(), changed);
    const auto height = static_cast<std::size_t>(labels.shape(0));
    const auto width = static_cast<std::size_t>(labels.shape(1));
    const auto run = [&](std::span<const std::byte> ids, std::span<const rag::Label> map,
                         std::span<rag::Label> out = {}) {
        return rag::mapped_centroids(kind, ids, map, height, width, slots, out);
    };
    nb::object regions = nb::none();
    std::vector<std::array<rag::Label, 2>> positions;
    if (draw_boundaries) {
        const auto dtype = bindings::dtype::of<rag::Label>();
        auto image = empty_like_shape(label_view, dtype, changed);
        const bindings::ValidatedView out_view(image, dtype, changed, {.writeable = true});
        positions = bindings::ValidatedView::with_gil_released<const std::byte, const rag::Label, rag::Label>(
            run, label_view, map_view, out_view);
        regions = std::move(image);
    } else {
        positions = bindings::ValidatedView::with_gil_released<const std::byte, const rag::Label>(
            run, label_view, map_view);
    }
    auto centers = bindings::sized_list(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto& [row, column] = positions[i];
        bindings::list_set_item(centers, i, nb::make_tuple(row, column));
    }
    return nb::make_tuple(regions, centers);
}

void validate_sparse(const slimcv::bindings::array& offsets, const slimcv::bindings::array& indices, const slimcv::bindings::array& weights) {
    check_csr(offsets, indices, weights);
    const auto nodes = offsets.size() - 1;
    const auto* rows = static_cast<const std::int32_t*>(offsets.data());
    const auto* columns = static_cast<const std::int32_t*>(indices.data());
    if (rows[0] != 0 || rows[nodes] != weights.size() ||
        !std::is_sorted(rows, rows + nodes + 1) ||
        std::any_of(columns, columns + indices.size(), [&](auto index) {
            return index < 0 || index >= nodes;
        })) throw nb::value_error("invalid RAG sparse indices");
}

bool less_than(nb::handle a, nb::handle b) {
    const int result = PyObject_RichCompareBool(a.ptr(), b.ptr(), Py_LT);
    if (result < 0) throw nb::python_error();
    return result != 0;
}

bool extract_double(PyObject* obj, nb::handle float64, double& out) {
    if (PyFloat_CheckExact(obj) || (exact_type(obj, float64) && PyFloat_Check(obj))) {
        const double val = PyFloat_AS_DOUBLE(obj);
        if (std::isnan(val)) return false;
        out = val;
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const auto val = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (PyErr_Occurred()) throw nb::python_error();
        if (!overflow && val >= -(1LL << 53) && val <= (1LL << 53)) {
            out = static_cast<double>(val);
            return true;
        }
    }
    return false;
}

// Reproduce heapq's right-child tie handling for callback-provided weights.
class MergeHeap {
public:
    struct HeapEntry {
        double weight = 0.0;
        std::int64_t u = 0;
        std::int64_t v = 0;
        bool fast_key = false;
        nb::object item;
    };

    MergeHeap(const nb::tuple& integer_types, nb::handle float64,
              const NumpyScalarTypes* types = nullptr)
        : integer_types_(integer_types), float64_(float64), types_(types) {}

    bool init_from_adjacency(PyObject* adj, const MergeNames& names) {
        const auto n_nodes = static_cast<std::size_t>(PyDict_GET_SIZE(adj));
        std::int64_t min_id = std::numeric_limits<std::int64_t>::max();
        std::int64_t max_id = std::numeric_limits<std::int64_t>::min();
        {
            Py_ssize_t pos = 0;
            PyObject* node = nullptr;
            PyObject* neighbors = nullptr;
            while (PyDict_Next(adj, &pos, &node, &neighbors)) {
                std::int64_t u_id = 0;
                if (!PyDict_CheckExact(neighbors) ||
                    !extract_int64(node, integer_types_, u_id, types_)) {
                    return false;
                }
                min_id = std::min(min_id, u_id);
                max_id = std::max(max_id, u_id);
            }
        }
        const bool use_dense = n_nodes > 0 && min_id >= 0 &&
            max_id <= std::max<std::int64_t>(4096, 8 * static_cast<std::int64_t>(n_nodes)) &&
            max_id < (std::int64_t{1} << 24);
        std::vector<std::uint8_t> seen_dense(use_dense ? static_cast<std::size_t>(max_id) + 1 : 0, 0);
        std::unordered_set<std::int64_t> seen_sparse;
        if (!use_dense && n_nodes > 0) seen_sparse.reserve(n_nodes);

        std::vector<PyObject*> attrs_to_tag;
        entries_.clear();
        entries_.reserve(n_nodes * 4);
        attrs_to_tag.reserve(n_nodes * 4);

        Py_ssize_t pos = 0;
        PyObject* node = nullptr;
        PyObject* neighbors = nullptr;
        while (PyDict_Next(adj, &pos, &node, &neighbors)) {
            std::int64_t u_id = 0;
            if (!extract_int64(node, integer_types_, u_id, types_)) {
                entries_.clear();
                return false;
            }
            Py_ssize_t npos = 0;
            PyObject* neighbor = nullptr;
            PyObject* attrs = nullptr;
            while (PyDict_Next(neighbors, &npos, &neighbor, &attrs)) {
                std::int64_t v_id = 0;
                if (!PyDict_CheckExact(attrs) ||
                    !extract_int64(neighbor, integer_types_, v_id, types_)) {
                    entries_.clear();
                    return false;
                }
                bool is_seen = false;
                if (use_dense) {
                    if (v_id >= 0 && v_id <= max_id) {
                        is_seen = seen_dense[static_cast<std::size_t>(v_id)] != 0;
                    }
                } else {
                    is_seen = seen_sparse.find(v_id) != seen_sparse.end();
                }
                if (is_seen) continue;
                auto* value = dict_item(attrs, names.weight.ptr());
                if (!value || (!PyFloat_CheckExact(value) &&
                    !(exact_type(value, float64_) && PyFloat_Check(value))) ||
                    std::isnan(PyFloat_AS_DOUBLE(value))) {
                    entries_.clear();
                    return false;
                }
                const double w = PyFloat_AS_DOUBLE(value);
                nb::list entry = heap_entry(value, node, neighbor);
                attrs_to_tag.push_back(attrs);
                entries_.push_back(HeapEntry{w, u_id, v_id, true, std::move(entry)});
            }
            if (use_dense) {
                seen_dense[static_cast<std::size_t>(u_id)] = 1;
            } else {
                seen_sparse.insert(u_id);
            }
        }
        for (std::size_t i = 0; i < attrs_to_tag.size(); ++i) {
            if (PyDict_SetItem(attrs_to_tag[i], names.heap_item.ptr(), entries_[i].item.ptr()) < 0) {
                throw nb::python_error();
            }
        }
        for (std::size_t i = entries_.size() / 2; i-- > 0;) {
            sift_up(i);
        }
        return true;
    }

    bool empty() const { return entries_.empty(); }
    const HeapEntry& top_entry() const { return entries_.front(); }

    void push(nb::object item) {
        entries_.push_back(make_entry(std::move(item)));
        sift_to_root(0, entries_.size() - 1);
    }

    void push_fast(double weight, std::int64_t u, std::int64_t v, nb::object item) {
        entries_.push_back(HeapEntry{weight, u, v, true, std::move(item)});
        sift_to_root(0, entries_.size() - 1);
    }

    nb::object pop() {
        auto last = std::move(entries_.back());
        entries_.pop_back();
        if (entries_.empty()) return std::move(last.item);
        auto result = std::move(entries_[0].item);
        entries_[0] = std::move(last);
        sift_up(0);
        return result;
    }

private:
    HeapEntry make_entry(nb::object item) const {
        HeapEntry entry;
        if (PyList_CheckExact(item.ptr()) && PyList_GET_SIZE(item.ptr()) == 4) {
            double w = 0.0;
            std::int64_t u = 0;
            std::int64_t v = 0;
            if (extract_double(PyList_GET_ITEM(item.ptr(), 0), float64_, w) &&
                extract_int64(PyList_GET_ITEM(item.ptr(), 1), integer_types_, u, types_) &&
                extract_int64(PyList_GET_ITEM(item.ptr(), 2), integer_types_, v, types_)) {
                entry.weight = w;
                entry.u = u;
                entry.v = v;
                entry.fast_key = true;
            }
        }
        entry.item = std::move(item);
        return entry;
    }

    static bool entry_less(const HeapEntry& a, const HeapEntry& b) {
        if (a.fast_key && b.fast_key) {
            if (a.weight != b.weight) return a.weight < b.weight;
            if (a.u != b.u) return a.u < b.u;
            if (a.v != b.v) return a.v < b.v;
        }
        return less_than(a.item, b.item);
    }

    void sift_up(std::size_t pos) {
        const std::size_t start = pos;
        auto item = std::move(entries_[pos]);
        for (std::size_t child = 2 * pos + 1; child < entries_.size(); child = 2 * pos + 1) {
            const auto right = child + 1;
            if (right < entries_.size() && !entry_less(entries_[child], entries_[right])) child = right;
            entries_[pos] = std::move(entries_[child]);
            pos = child;
        }
        entries_[pos] = std::move(item);
        sift_to_root(start, pos);
    }

    void sift_to_root(std::size_t start, std::size_t pos) {
        auto item = std::move(entries_[pos]);
        while (pos > start) {
            const auto parent = (pos - 1) / 2;
            if (!entry_less(item, entries_[parent])) break;
            entries_[pos] = std::move(entries_[parent]);
            pos = parent;
        }
        entries_[pos] = std::move(item);
    }

    nb::tuple integer_types_;
    nb::handle float64_;
    const NumpyScalarTypes* types_ = nullptr;
    std::vector<HeapEntry> entries_;
};

struct CloneEdge {
    nb::object neighbor;
    nb::object weight;
    nb::object nbr_adj;
};

struct SrcMergeEntry {
    nb::object node;
    nb::object w1;
    nb::object nbr_adj;
    PyObject* e2 = nullptr;
    bool update_e2 = false;
};

struct MergeScratch {
    std::vector<nb::object> rm_neighbors;
    std::vector<nb::object> rm_target_adjs;
    std::vector<std::pair<nb::object, nb::object>> refresh_entries;
    std::vector<SrcMergeEntry> src_entries;
    std::vector<CloneEdge> clone_edges;
};

nb::object get_graph_dict(nb::handle graph, const nb::str& dict_attr) {
#if !defined(PYPY_VERSION) && PY_VERSION_HEX < 0x030e0000
    if (PyObject** dptr = _PyObject_GetDictPtr(graph.ptr())) {
        if (*dptr) {
            return nb::borrow<nb::object>(*dptr);
        }
    }
#endif
    auto* d = PyObject_GetAttr(graph.ptr(), dict_attr.ptr());
    if (!d) throw nb::python_error();
    return nb::steal<nb::object>(d);
}

PyObject* fast_dict_ptr_borrowed(nb::handle graph, const nb::str& dict_attr, nb::object& holder) {
#if !defined(PYPY_VERSION) && PY_VERSION_HEX < 0x030e0000
    if (PyObject** dptr = _PyObject_GetDictPtr(graph.ptr())) {
        if (*dptr) return *dptr;
    }
#endif
    auto* d = PyObject_GetAttr(graph.ptr(), dict_attr.ptr());
    if (!d) throw nb::python_error();
    holder = nb::steal<nb::object>(d);
    return holder.ptr();
}

nb::object get_view_attr(PyObject* view, PyObject* attr_name) {
    if (Py_TYPE(view)->tp_dictoffset != 0) {
        if (PyObject* view_dict = PyObject_GenericGetDict(view, nullptr)) {
            auto dict_owner = nb::steal<nb::object>(view_dict);
            if (PyDict_CheckExact(dict_owner.ptr())) {
                if (auto* val = dict_item(dict_owner.ptr(), attr_name)) {
                    return nb::borrow<nb::object>(val);
                }
            }
        } else {
            PyErr_Clear();
        }
    }
    auto* raw_ref = PyObject_GetAttr(view, attr_name);
    if (!raw_ref) {
        PyErr_Clear();
        return nb::object();
    }
    return nb::steal<nb::object>(raw_ref);
}

bool has_no_overrides(PyObject* overrides, PyObject* adj_obj, PyObject* nodes_obj,
                      const MergeNames& names, PyObject* node_view_type, PyObject* adj_view_type) {
    if (!overrides || !PyDict_CheckExact(overrides)) return false;
    const nb::str* blocked[] = {
        &names.merge_nodes, &names.add_edge, &names.add_node, &names.remove_node,
        &names.neighbors, &names.next_id, &names.add_node_silent
    };
    for (const auto* key : blocked) {
        if (dict_item(overrides, key->ptr())) return false;
    }
    if (auto* cached_nodes = dict_item(overrides, names.nodes_prop.ptr())) {
        if (!node_view_type || !PyType_Check(node_view_type) ||
            Py_TYPE(cached_nodes) != reinterpret_cast<PyTypeObject*>(node_view_type)) {
            return false;
        }
        auto ref_owner = get_view_attr(cached_nodes, names.priv_nodes.ptr());
        if (ref_owner.ptr() != nodes_obj) return false;
    }
    if (auto* cached_adj = dict_item(overrides, names.adj_prop.ptr())) {
        if (!adj_view_type || !PyType_Check(adj_view_type) ||
            Py_TYPE(cached_adj) != reinterpret_cast<PyTypeObject*>(adj_view_type)) {
            return false;
        }
        auto ref_owner = get_view_attr(cached_adj, names.atlas.ptr());
        if (ref_owner.ptr() != adj_obj) return false;
    }
    return true;
}

void clear_nx_cache(PyObject* overrides, const nb::str& cache_key) {
    auto* cache = dict_item(overrides, cache_key.ptr());
    if (!cache) return;
    if (PyDict_CheckExact(cache)) {
        PyDict_Clear(cache);
    } else {
        nb::handle(cache).attr("clear")();
    }
}

void update_max_id(PyObject* overrides, const nb::str& max_id_key, PyObject* candidate,
                   nb::object& max_id, bool& has_max_id, std::int64_t& max_id_val,
                   const nb::tuple& integer_types, const NumpyScalarTypes* types = nullptr) {
    std::int64_t cand = 0;
    if (has_max_id && extract_int64(candidate, integer_types, cand, types)) {
        if (cand > max_id_val) {
            max_id_val = cand;
            max_id = nb::borrow<nb::object>(candidate);
            set_dict_item(overrides, max_id_key.ptr(), max_id.ptr());
        }
        return;
    }
    if (less_than(max_id, candidate)) {
        max_id = nb::borrow<nb::object>(candidate);
        set_dict_item(overrides, max_id_key.ptr(), max_id.ptr());
        has_max_id = extract_int64(max_id.ptr(), integer_types, max_id_val, types);
    }
}

bool check_plain_rag_invariants(PyObject* overrides, nb::object& adj_obj, nb::object& nodes_obj,
                                nb::object& max_id_obj, bool& has_max_id, std::int64_t& max_id_val,
                                const MergeNames& names, PyObject* node_view_type, PyObject* adj_view_type,
                                const nb::tuple& integer_types, const NumpyScalarTypes* types = nullptr) {
    if (!overrides || !PyDict_CheckExact(overrides)) return false;
    auto* raw_adj = dict_item(overrides, names.priv_adj.ptr());
    auto* raw_nodes = dict_item(overrides, names.priv_node.ptr());
    auto* raw_max = dict_item(overrides, names.max_id.ptr());
    if (!raw_adj || !raw_nodes || !raw_max ||
        !PyDict_CheckExact(raw_adj) || !PyDict_CheckExact(raw_nodes)) {
        return false;
    }
    if (!has_no_overrides(overrides, raw_adj, raw_nodes, names, node_view_type, adj_view_type)) {
        return false;
    }
    adj_obj = nb::borrow<nb::object>(raw_adj);
    nodes_obj = nb::borrow<nb::object>(raw_nodes);
    max_id_obj = nb::borrow<nb::object>(raw_max);
    has_max_id = extract_int64(max_id_obj.ptr(), integer_types, max_id_val, types);
    return true;
}

bool invalidate_neighbors_fast(PyObject* neighbors, const MergeNames& names) {
    if (!neighbors || !PyDict_CheckExact(neighbors)) return false;
    Py_ssize_t pos = 0;
    PyObject* nbr = nullptr;
    PyObject* attrs = nullptr;
    while (PyDict_Next(neighbors, &pos, &nbr, &attrs)) {
        if (!PyDict_CheckExact(attrs)) return false;
        if (!invalidate_entry_list(attrs, names.heap_item, names.valid, false)) return false;
    }
    return true;
}

bool remove_plain_node(PyObject* adj_dict, PyObject* nodes_dict, PyObject* node,
                       MergeScratch& scratch) {
    auto* raw_nbrs = dict_item(adj_dict, node);
    auto* raw_node = dict_item(nodes_dict, node);
    if (!raw_nbrs || !PyDict_CheckExact(raw_nbrs) || !raw_node) return false;
    auto nbrs_owner = nb::borrow<nb::object>(raw_nbrs);
    auto node_owner = nb::borrow<nb::object>(raw_node);
    scratch.rm_neighbors.clear();
    scratch.rm_target_adjs.clear();
    Py_ssize_t pos = 0;
    PyObject* nbr = nullptr;
    PyObject* data = nullptr;
    while (PyDict_Next(raw_nbrs, &pos, &nbr, &data)) {
        scratch.rm_neighbors.push_back(nb::borrow<nb::object>(nbr));
    }
    for (const auto& target : scratch.rm_neighbors) {
        auto* target_adj = dict_item(adj_dict, target.ptr());
        if (!target_adj || !PyDict_CheckExact(target_adj)) {
            scratch.rm_neighbors.clear();
            scratch.rm_target_adjs.clear();
            return false;
        }
        if (target_adj == raw_nbrs) continue;
        if (!dict_item(target_adj, node)) {
            scratch.rm_neighbors.clear();
            scratch.rm_target_adjs.clear();
            return false;
        }
        scratch.rm_target_adjs.push_back(nb::borrow<nb::object>(target_adj));
    }
    for (const auto& target_adj : scratch.rm_target_adjs) {
        if (PyDict_DelItem(target_adj.ptr(), node) < 0) throw nb::python_error();
    }
    scratch.rm_neighbors.clear();
    scratch.rm_target_adjs.clear();
    if (PyDict_DelItem(adj_dict, node) < 0) throw nb::python_error();
    if (PyDict_DelItem(nodes_dict, node) < 0) throw nb::python_error();
    return true;
}

bool dict_has_all_unicode_keys(PyObject* dict) {
    Py_ssize_t pos = 0;
    PyObject* k = nullptr;
    PyObject* v = nullptr;
    while (PyDict_Next(dict, &pos, &k, &v)) {
        if (!PyUnicode_CheckExact(k)) return false;
        const auto len = PyUnicode_GET_LENGTH(k);
        if ((len == 4 && PyUnicode_CompareWithASCIIString(k, "self") == 0) ||
            (len == 9 && (PyUnicode_CompareWithASCIIString(k, "u_of_edge") == 0 ||
                          PyUnicode_CompareWithASCIIString(k, "v_of_edge") == 0))) {
            return false;
        }
    }
    return true;
}

nb::object merge_nodes_fast(nb::handle graph, nb::object& overrides,
                            nb::object& adj_obj, nb::object& nodes_obj,
                            nb::object& max_id, bool& has_max_id, std::int64_t& max_id_val,
                            nb::handle src, nb::handle dst,
                            nb::handle weight, bool is_min_weight, bool rag_copy,
                            const MergeNames& names, PyObject* node_view_type, PyObject* adj_view_type,
                            const nb::tuple& integer_types, nb::handle float64,
                            MergeScratch& scratch, bool& plain_fast, bool& ok,
                            const NumpyScalarTypes* types = nullptr) {
    ok = false;
    auto* raw_adj_src = dict_item(adj_obj.ptr(), src.ptr());
    auto* raw_adj_dst = dict_item(adj_obj.ptr(), dst.ptr());
    auto* raw_node_src = dict_item(nodes_obj.ptr(), src.ptr());
    auto* raw_node_dst = dict_item(nodes_obj.ptr(), dst.ptr());
    if (!raw_adj_src || !raw_adj_dst || !raw_node_src || !raw_node_dst ||
        !PyDict_CheckExact(raw_adj_src) || !PyDict_CheckExact(raw_adj_dst) ||
        !PyDict_CheckExact(raw_node_src) || !PyDict_CheckExact(raw_node_dst)) {
        return nb::none();
    }
    auto adj_src_owner = nb::borrow<nb::object>(raw_adj_src);
    auto adj_dst_owner = nb::borrow<nb::object>(raw_adj_dst);
    auto node_src_owner = nb::borrow<nb::object>(raw_node_src);
    auto node_dst_owner = nb::borrow<nb::object>(raw_node_dst);

    const auto refresh_after_python = [&]() {
        overrides = get_graph_dict(graph, names.dict_attr);
        plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id,
                                                has_max_id, max_id_val, names,
                                                node_view_type, adj_view_type, integer_types, types);
        if (plain_fast) {
            auto* raw_dst = dict_item(adj_obj.ptr(), dst.ptr());
            if (raw_dst && PyDict_CheckExact(raw_dst)) {
                adj_dst_owner = nb::borrow<nb::object>(raw_dst);
            } else {
                plain_fast = false;
                adj_dst_owner = nb::object();
            }
        } else {
            adj_dst_owner = nb::object();
        }
    };

    const auto reverify_edge_targets = [&](PyObject* node_ptr, PyObject*& out_adj_node,
                                           PyObject*& out_adj_dst) -> bool {
        if (node_ptr == Py_None || dst.ptr() == Py_None) return false;
        nb::object dict_holder;
        PyObject* cur_overrides = fast_dict_ptr_borrowed(graph, names.dict_attr, dict_holder);
        if (!plain_fast || cur_overrides != overrides.ptr() ||
            dict_item(overrides.ptr(), names.priv_adj.ptr()) != adj_obj.ptr() ||
            dict_item(overrides.ptr(), names.priv_node.ptr()) != nodes_obj.ptr() ||
            !has_no_overrides(overrides.ptr(), adj_obj.ptr(), nodes_obj.ptr(),
                              names, node_view_type, adj_view_type)) {
            return false;
        }
        if (!dict_item(nodes_obj.ptr(), node_ptr) || !dict_item(nodes_obj.ptr(), dst.ptr())) {
            return false;
        }
        out_adj_node = dict_item(adj_obj.ptr(), node_ptr);
        out_adj_dst = dict_item(adj_obj.ptr(), dst.ptr());
        return out_adj_node && out_adj_dst &&
            PyDict_CheckExact(out_adj_node) && PyDict_CheckExact(out_adj_dst);
    };

    const auto process_node = [&](nb::handle node) {
        if (is_min_weight) {
            auto* raw_adj_node = plain_fast ? dict_item(adj_obj.ptr(), node.ptr()) : nullptr;
            if (!raw_adj_node || !PyDict_CheckExact(raw_adj_node)) {
                nb::object attrs = vectorcall(weight, {graph.ptr(), src.ptr(), dst.ptr(), node.ptr()});
                vectorcall(graph.attr(names.add_edge), {node.ptr(), dst.ptr(), attrs.ptr()});
                refresh_after_python();
                return;
            }
            auto adj_node_owner = nb::borrow<nb::object>(raw_adj_node);
            auto* e1 = dict_item(raw_adj_node, src.ptr());
            auto e1_owner = e1 ? nb::borrow<nb::object>(e1) : nb::object();
            auto* e2 = dict_item(raw_adj_node, dst.ptr());
            auto e2_owner = e2 ? nb::borrow<nb::object>(e2) : nb::object();
            PyObject* w1 = names.infinity.ptr();
            PyObject* w2 = names.infinity.ptr();
            if (e1) {
                if (!PyDict_CheckExact(e1)) throw nb::value_error("invalid edge dict during RAG merge");
                w1 = dict_item(e1, names.weight.ptr());
                if (!w1) {
                    PyErr_SetObject(PyExc_KeyError, names.weight.ptr());
                    throw nb::python_error();
                }
            }
            if (e2) {
                if (!PyDict_CheckExact(e2)) throw nb::value_error("invalid edge dict during RAG merge");
                w2 = dict_item(e2, names.weight.ptr());
                if (!w2) {
                    PyErr_SetObject(PyExc_KeyError, names.weight.ptr());
                    throw nb::python_error();
                }
            }
            auto w1_owner = nb::borrow<nb::object>(w1);
            auto w2_owner = nb::borrow<nb::object>(w2);
            double d1 = 0.0, d2 = 0.0;
            bool pick_second = false;
            bool ran_python = false;
            if (extract_double(w1, float64, d1) && extract_double(w2, float64, d2)) {
                pick_second = d2 < d1;
            } else {
                ran_python = true;
                pick_second = less_than(w2_owner, w1_owner);
            }
            const nb::object& best_w = pick_second ? w2_owner : w1_owner;
            PyObject* cur_adj_node = raw_adj_node;
            PyObject* cur_adj_dst = adj_dst_owner.ptr();
            const bool targets_ok = !ran_python
                ? (node.ptr() != Py_None && dst.ptr() != Py_None)
                : reverify_edge_targets(node.ptr(), cur_adj_node, cur_adj_dst);
            if (targets_ok) {
                auto cur_adj_node_owner = nb::borrow<nb::object>(cur_adj_node);
                auto cur_adj_dst_owner = nb::borrow<nb::object>(cur_adj_dst);
                if (e2_owner && PyDict_CheckExact(e2_owner.ptr()) &&
                    dict_item(cur_adj_dst, node.ptr()) == e2_owner.ptr() &&
                    (!ran_python || dict_item(cur_adj_node, dst.ptr()) == e2_owner.ptr())) {
                    set_dict_item(e2_owner.ptr(), names.weight.ptr(), best_w.ptr());
                } else {
                    nb::dict attrs;
                    set_dict_item(attrs.ptr(), names.weight.ptr(), best_w.ptr());
                    set_dict_item(cur_adj_node_owner.ptr(), dst.ptr(), attrs.ptr());
                    set_dict_item(cur_adj_dst_owner.ptr(), node.ptr(), attrs.ptr());
                }
                update_max_id(overrides.ptr(), names.max_id, node.ptr(), max_id,
                              has_max_id, max_id_val, integer_types, types);
                update_max_id(overrides.ptr(), names.max_id, dst.ptr(), max_id,
                              has_max_id, max_id_val, integer_types, types);
                if (ran_python) {
                    adj_dst_owner = std::move(cur_adj_dst_owner);
                    clear_nx_cache(overrides.ptr(), names.cache);
                }
            } else {
                nb::dict attrs;
                set_dict_item(attrs.ptr(), names.weight.ptr(), best_w.ptr());
                vectorcall(graph.attr(names.add_edge), {node.ptr(), dst.ptr(), attrs.ptr()});
                refresh_after_python();
            }
        } else {
            nb::object attrs = vectorcall(weight, {graph.ptr(), src.ptr(), dst.ptr(), node.ptr()});
            PyObject* cur_adj_node = nullptr;
            PyObject* cur_adj_dst = nullptr;
            if (PyDict_CheckExact(attrs.ptr()) && dict_has_all_unicode_keys(attrs.ptr()) &&
                reverify_edge_targets(node.ptr(), cur_adj_node, cur_adj_dst)) {
                auto cur_adj_node_owner = nb::borrow<nb::object>(cur_adj_node);
                auto cur_adj_dst_owner = nb::borrow<nb::object>(cur_adj_dst);
                auto* existing = dict_item(cur_adj_node, dst.ptr());
                if (existing && PyDict_CheckExact(existing) &&
                    dict_item(cur_adj_dst, node.ptr()) == existing) {
                    auto existing_owner = nb::borrow<nb::object>(existing);
                    if (PyDict_Update(existing_owner.ptr(), attrs.ptr()) < 0) {
                        throw nb::python_error();
                    }
                } else {
                    auto edge_dict = copy_dict(attrs.ptr());
                    set_dict_item(cur_adj_node_owner.ptr(), dst.ptr(), edge_dict.ptr());
                    set_dict_item(cur_adj_dst_owner.ptr(), node.ptr(), edge_dict.ptr());
                }
                adj_dst_owner = std::move(cur_adj_dst_owner);
                update_max_id(overrides.ptr(), names.max_id, node.ptr(), max_id,
                              has_max_id, max_id_val, integer_types, types);
                update_max_id(overrides.ptr(), names.max_id, dst.ptr(), max_id,
                              has_max_id, max_id_val, integer_types, types);
                clear_nx_cache(overrides.ptr(), names.cache);
            } else {
                vectorcall(graph.attr(names.add_edge), {node.ptr(), dst.ptr(), attrs.ptr()});
                refresh_after_python();
            }
        }
    };

    bool handled_fast_min = false;
    std::size_t new_in_dst = 0;
    std::int64_t src_id = 0, dst_id = 0;
    if (is_min_weight && has_max_id &&
        extract_int64(src.ptr(), integer_types, src_id, types) &&
        extract_int64(dst.ptr(), integer_types, dst_id, types) &&
        dst_id <= max_id_val) {
        scratch.src_entries.clear();
        bool src_ok = true;
        Py_ssize_t pos = 0;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        while (PyDict_Next(raw_adj_src, &pos, &k, &v)) {
            std::int64_t k_id = 0;
            if (!extract_int64(k, integer_types, k_id, types)) {
                src_ok = false;
                break;
            }
            if (k_id == src_id || k_id == dst_id) continue;
            if (k == Py_None || k_id > max_id_val || !PyDict_CheckExact(v)) {
                src_ok = false;
                break;
            }
            auto* w1 = dict_item(v, names.weight.ptr());
            double d1 = 0.0;
            if (!w1 || !extract_double(w1, float64, d1) ||
                !(d1 < std::numeric_limits<double>::infinity())) {
                src_ok = false;
                break;
            }
            auto* nbr_adj = dict_item(adj_obj.ptr(), k);
            if (!nbr_adj || !PyDict_CheckExact(nbr_adj) || dict_item(nbr_adj, src.ptr()) != v) {
                src_ok = false;
                break;
            }
            auto* e2 = dict_item(raw_adj_dst, k);
            bool update_e2 = false;
            if (e2) {
                if (!PyDict_CheckExact(e2) || dict_item(nbr_adj, dst.ptr()) != e2) {
                    src_ok = false;
                    break;
                }
                auto* w2 = dict_item(e2, names.weight.ptr());
                double d2 = 0.0;
                if (!w2 || !extract_double(w2, float64, d2)) {
                    src_ok = false;
                    break;
                }
                update_e2 = d1 < d2;
            } else {
                ++new_in_dst;
            }
            scratch.src_entries.push_back({
                nb::borrow<nb::object>(k),
                nb::borrow<nb::object>(w1),
                nb::borrow<nb::object>(nbr_adj),
                e2,
                update_e2
            });
        }
        if (src_ok) {
            bool dst_all_safe = true;
            pos = 0;
            while (PyDict_Next(raw_adj_dst, &pos, &k, &v)) {
                std::int64_t k_id = 0;
                if (!extract_int64(k, integer_types, k_id, types)) {
                    dst_all_safe = false;
                    break;
                }
                if (k_id == src_id || k_id == dst_id) continue;
                if (k == Py_None || k_id > max_id_val || !PyDict_CheckExact(v)) {
                    dst_all_safe = false;
                    break;
                }
                auto* w2 = dict_item(v, names.weight.ptr());
                double d2 = 0.0;
                if (!w2 || !extract_double(w2, float64, d2) ||
                    !(d2 < std::numeric_limits<double>::infinity())) {
                    dst_all_safe = false;
                    break;
                }
                auto* nbr_adj = dict_item(adj_obj.ptr(), k);
                if (!nbr_adj || !PyDict_CheckExact(nbr_adj) || dict_item(nbr_adj, dst.ptr()) != v) {
                    dst_all_safe = false;
                    break;
                }
            }
            if (dst_all_safe) {
                handled_fast_min = true;
            } else {
                scratch.src_entries.clear();
            }
        } else {
            scratch.src_entries.clear();
        }
    }

    if (handled_fast_min) {
        if (rag_copy || new_in_dst <= 1) {
            for (const auto& entry : scratch.src_entries) {
                if (entry.e2) {
                    if (entry.update_e2) {
                        set_dict_item(entry.e2, names.weight.ptr(), entry.w1.ptr());
                    }
                } else {
                    nb::dict attrs;
                    set_dict_item(attrs.ptr(), names.weight.ptr(), entry.w1.ptr());
                    set_dict_item(entry.nbr_adj.ptr(), dst.ptr(), attrs.ptr());
                    set_dict_item(raw_adj_dst, entry.node.ptr(), attrs.ptr());
                }
            }
        } else {
            for (const auto& entry : scratch.src_entries) {
                if (entry.e2 && entry.update_e2) {
                    set_dict_item(entry.e2, names.weight.ptr(), entry.w1.ptr());
                }
            }
            auto first = nb::steal<nb::set>(PySet_New(raw_adj_src));
            if (!first) throw nb::python_error();
            const auto second = nb::steal<nb::set>(PySet_New(raw_adj_dst));
            if (!second) throw nb::python_error();
            auto joined = nb::steal<nb::set>(PyNumber_InPlaceOr(first.ptr(), second.ptr()));
            if (!joined) throw nb::python_error();
            if (PySet_Discard(joined.ptr(), src.ptr()) < 0 ||
                PySet_Discard(joined.ptr(), dst.ptr()) < 0) {
                throw nb::python_error();
            }
            for (auto node : joined) {
                if (dict_item(raw_adj_dst, node.ptr())) continue;
                auto* e1 = dict_item(raw_adj_src, node.ptr());
                auto* w1 = dict_item(e1, names.weight.ptr());
                auto* nbr_adj = dict_item(adj_obj.ptr(), node.ptr());
                nb::dict attrs;
                set_dict_item(attrs.ptr(), names.weight.ptr(), w1);
                set_dict_item(nbr_adj, dst.ptr(), attrs.ptr());
                set_dict_item(raw_adj_dst, node.ptr(), attrs.ptr());
            }
        }
        scratch.src_entries.clear();
    } else {
        auto first = nb::steal<nb::set>(PySet_New(raw_adj_src));
        if (!first) throw nb::python_error();
        const auto second = nb::steal<nb::set>(PySet_New(raw_adj_dst));
        if (!second) throw nb::python_error();
        auto joined = nb::steal<nb::set>(PyNumber_InPlaceOr(first.ptr(), second.ptr()));
        if (!joined) throw nb::python_error();
        nb::object adjacent;
        if (is_min_weight || PySet_GET_SIZE(joined.ptr()) > 8) {
            if (PySet_Discard(joined.ptr(), src.ptr()) < 0 ||
                PySet_Discard(joined.ptr(), dst.ptr()) < 0) {
                throw nb::python_error();
            }
            adjacent = std::move(joined);
        } else {
            nb::set filtered;
            for (auto item : joined) {
                const int is_src = PyObject_RichCompareBool(item.ptr(), src.ptr(), Py_EQ);
                if (is_src < 0) throw nb::python_error();
                if (is_src) continue;
                const int is_dst = PyObject_RichCompareBool(item.ptr(), dst.ptr(), Py_EQ);
                if (is_dst < 0) throw nb::python_error();
                if (is_dst) continue;
                if (PySet_Add(filtered.ptr(), item.ptr()) < 0) throw nb::python_error();
            }
            adjacent = std::move(filtered);
        }
        for (auto node : adjacent) {
            process_node(node);
        }
    }

    auto* cur_node_src = plain_fast ? dict_item(nodes_obj.ptr(), src.ptr()) : nullptr;
    auto* cur_node_dst = plain_fast ? dict_item(nodes_obj.ptr(), dst.ptr()) : nullptr;
    auto cur_node_src_owner = cur_node_src ? nb::borrow<nb::object>(cur_node_src) : nb::object();
    auto cur_node_dst_owner = cur_node_dst ? nb::borrow<nb::object>(cur_node_dst) : nb::object();
    PyObject* raw_old_labels = (plain_fast && cur_node_src && cur_node_dst &&
                                PyDict_CheckExact(cur_node_src) && PyDict_CheckExact(cur_node_dst))
        ? dict_item(cur_node_src, names.labels.ptr()) : nullptr;
    PyObject* raw_cur_labels = raw_old_labels ? dict_item(cur_node_dst, names.labels.ptr()) : nullptr;
    if (raw_old_labels && raw_cur_labels &&
        PyList_CheckExact(raw_old_labels) && PyList_CheckExact(raw_cur_labels)) {
        auto old_labels = nb::borrow<nb::object>(raw_old_labels);
        auto cur_labels = nb::borrow<nb::object>(raw_cur_labels);
        auto new_labels = nb::steal<nb::object>(PySequence_Concat(old_labels.ptr(), cur_labels.ptr()));
        if (!new_labels) throw nb::python_error();
        set_dict_item(cur_node_dst_owner.ptr(), names.labels.ptr(), new_labels.ptr());

        if (!remove_plain_node(adj_obj.ptr(), nodes_obj.ptr(), src.ptr(), scratch)) {
            vectorcall(graph.attr(names.remove_node), {src.ptr()});
            overrides = get_graph_dict(graph, names.dict_attr);
            plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id,
                                                    has_max_id, max_id_val, names,
                                                    node_view_type, adj_view_type, integer_types, types);
        } else {
            clear_nx_cache(overrides.ptr(), names.cache);
        }
    } else {
        const auto nodes_view = graph.attr(names.nodes_prop);
        const nb::object old_labels = nodes_view[src][names.labels];
        const nb::object cur_labels = nodes_view[dst][names.labels];
        auto new_labels = nb::steal<nb::object>(PyNumber_Add(old_labels.ptr(), cur_labels.ptr()));
        if (!new_labels) throw nb::python_error();
        nodes_view[dst][names.labels] = new_labels;
        vectorcall(graph.attr(names.remove_node), {src.ptr()});
        overrides = get_graph_dict(graph, names.dict_attr);
        plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id,
                                                has_max_id, max_id_val, names,
                                                node_view_type, adj_view_type, integer_types, types);
    }
    ok = true;
    return nb::borrow<nb::object>(dst);
}

bool merge_hierarchical_native(nb::handle graph, const nb::object& threshold,
                               bool rag_copy, bool in_place, nb::handle merge, nb::handle weight,
                               nb::handle min_weight, nb::handle atlas_type,
                               nb::handle node_view_type, nb::handle adj_view_type,
                               const GraphRagModuleState& state) {
    const auto& types = state.types;
    const auto& names = state.names;
    const auto& integer_types = types.merge_integers;
    nb::handle float64 = types.float64;
    PyObject* const nv_type = node_view_type.is_none() ? nullptr : node_view_type.ptr();
    PyObject* const av_type = adj_view_type.is_none() ? nullptr : adj_view_type.ptr();

    const nb::object backing = graph.attr(names.priv_adj);
    if (!PyDict_CheckExact(backing.ptr())) return false;
    MergeHeap heap(integer_types, float64, &types);
    if (!heap.init_from_adjacency(backing.ptr(), names)) return false;

    double thresh_d = 0.0;
    const bool thresh_is_double = extract_double(threshold.ptr(), float64, thresh_d);
    const auto top_below_threshold = [&]() -> bool {
        const auto& top = heap.top_entry();
        if (!PyList_Check(top.item.ptr()) || PyList_GET_SIZE(top.item.ptr()) != 4) {
            throw nb::value_error("invalid RAG heap item");
        }
        if (top.fast_key && thresh_is_double) {
            return top.weight < thresh_d;
        }
        auto* first = PyList_GET_ITEM(top.item.ptr(), 0);
        return less_than(nb::borrow<nb::object>(first), threshold);
    };

    nb::object overrides = get_graph_dict(graph, names.dict_attr);
    nb::object adj_obj, nodes_obj, max_id_obj;
    bool has_max_id_val = false;
    std::int64_t max_id_val = 0;
    bool plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id_obj,
                                                 has_max_id_val, max_id_val, names,
                                                 nv_type, av_type, integer_types, &types);
    MergeScratch scratch;

    while (!heap.empty()) {
        if (!top_below_threshold()) break;
        const auto entry = heap.pop();
        if (!PyList_Check(entry.ptr()) || PyList_GET_SIZE(entry.ptr()) != 4) {
            throw nb::value_error("invalid RAG heap item");
        }
        auto flag = nb::borrow<nb::object>(PyList_GET_ITEM(entry.ptr(), 3));
        auto src = nb::borrow<nb::object>(PyList_GET_ITEM(entry.ptr(), 1));
        auto dst = nb::borrow<nb::object>(PyList_GET_ITEM(entry.ptr(), 2));
        const int valid_flag = PyObject_IsTrue(flag.ptr());
        if (valid_flag < 0) throw nb::python_error();
        if (!valid_flag) continue;

        if (!(plain_fast &&
              invalidate_neighbors_fast(dict_item(adj_obj.ptr(), src.ptr()), names) &&
              invalidate_neighbors_fast(dict_item(adj_obj.ptr(), dst.ptr()), names))) {
            invalidate_heap(graph, src, dst, atlas_type, names.heap_item, names.valid,
                            names.adjacency, names.atlas, names.values);
        }

        if (!in_place) {
            bool did_fast_clone = false;
            if (plain_fast) {
                nb::object next;
                bool next_is_fast_int = false;
                std::int64_t next_val = 0;
                if (has_max_id_val) {
                    if (exact_type(max_id_obj.ptr(), types.int64) &&
                        max_id_val < std::numeric_limits<std::int64_t>::max()) {
                        next_val = max_id_val + 1;
                        next = make_int_scalar(next_val, types.int64_dtype, types.int64);
                        next_is_fast_int = true;
                    } else if (exact_type(max_id_obj.ptr(), types.intp) &&
                               max_id_val < (types.intp_dtype.itemsize() == 8
                                   ? std::numeric_limits<std::int64_t>::max()
                                   : static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()))) {
                        next_val = max_id_val + 1;
                        next = make_int_scalar(next_val, types.intp_dtype, types.intp);
                        next_is_fast_int = true;
                    }
                }
                if (!next_is_fast_int) {
                    next = nb::steal<nb::object>(PyNumber_Add(max_id_obj.ptr(), names.one.ptr()));
                    if (!next) throw nb::python_error();
                    if (!PyLong_CheckExact(max_id_obj.ptr())) {
                        overrides = get_graph_dict(graph, names.dict_attr);
                        plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id_obj,
                                                                has_max_id_val, max_id_val, names,
                                                                nv_type, av_type, integer_types, &types);
                    }
                }
                auto* raw_dst_node = plain_fast ? dict_item(nodes_obj.ptr(), dst.ptr()) : nullptr;
                auto* raw_dst_adj = plain_fast ? dict_item(adj_obj.ptr(), dst.ptr()) : nullptr;
                if (plain_fast && next.ptr() != Py_None && raw_dst_node && raw_dst_adj &&
                    PyDict_CheckExact(raw_dst_node) && PyDict_CheckExact(raw_dst_adj) &&
                    !dict_item(nodes_obj.ptr(), next.ptr()) &&
                    !dict_item(adj_obj.ptr(), next.ptr())) {
                    auto dst_node_owner = nb::borrow<nb::object>(raw_dst_node);
                    auto dst_adj_owner = nb::borrow<nb::object>(raw_dst_adj);
                    scratch.clone_edges.clear();
                    bool clone_valid = true;
                    bool all_nbrs_le_max = has_max_id_val && next_is_fast_int;
                    Py_ssize_t cpos = 0;
                    PyObject* neighbor = nullptr;
                    PyObject* edge_attrs = nullptr;
                    while (PyDict_Next(raw_dst_adj, &cpos, &neighbor, &edge_attrs)) {
                        if (!PyDict_CheckExact(edge_attrs)) {
                            clone_valid = false;
                            break;
                        }
                        auto* w_obj = dict_item(edge_attrs, names.weight.ptr());
                        auto* nbr_adj = dict_item(adj_obj.ptr(), neighbor);
                        if (!w_obj || !nbr_adj || !PyDict_CheckExact(nbr_adj) ||
                            (nbr_adj != raw_dst_adj && !dict_item(nbr_adj, dst.ptr()))) {
                            clone_valid = false;
                            break;
                        }
                        if (all_nbrs_le_max) {
                            std::int64_t nbr_id = 0;
                            if (!extract_int64(neighbor, integer_types, nbr_id, &types) ||
                                nbr_id > max_id_val) {
                                all_nbrs_le_max = false;
                            }
                        }
                        scratch.clone_edges.push_back({
                            nb::borrow<nb::object>(neighbor),
                            nb::borrow<nb::object>(w_obj),
                            nb::borrow<nb::object>(nbr_adj)
                        });
                    }
                    if (clone_valid) {
                        nb::dict new_node_attrs, new_adj;
                        if (PyDict_Update(new_node_attrs.ptr(), raw_dst_node) < 0) {
                            throw nb::python_error();
                        }
                        set_dict_item(nodes_obj.ptr(), next.ptr(), new_node_attrs.ptr());
                        set_dict_item(adj_obj.ptr(), next.ptr(), new_adj.ptr());
                        for (const auto& ce : scratch.clone_edges) {
                            nb::dict edge;
                            set_dict_item(edge.ptr(), names.weight.ptr(), ce.weight.ptr());
                            set_dict_item(ce.nbr_adj.ptr(), next.ptr(), edge.ptr());
                            set_dict_item(new_adj.ptr(), ce.neighbor.ptr(), edge.ptr());
                        }
                        if (all_nbrs_le_max) {
                            max_id_val = next_val;
                            max_id_obj = next;
                            set_dict_item(overrides.ptr(), names.max_id.ptr(), max_id_obj.ptr());
                        } else {
                            for (const auto& ce : scratch.clone_edges) {
                                update_max_id(overrides.ptr(), names.max_id, ce.neighbor.ptr(),
                                              max_id_obj, has_max_id_val, max_id_val, integer_types, &types);
                            }
                            update_max_id(overrides.ptr(), names.max_id, next.ptr(),
                                          max_id_obj, has_max_id_val, max_id_val, integer_types, &types);
                        }
                        scratch.clone_edges.clear();
                        if (!remove_plain_node(adj_obj.ptr(), nodes_obj.ptr(), dst.ptr(), scratch)) {
                            throw nb::value_error("invalid neighbor dict removing dst RAG node");
                        }
                        clear_nx_cache(overrides.ptr(), names.cache);
                        dst = std::move(next);
                        did_fast_clone = true;
                    }
                    scratch.clone_edges.clear();
                }
            }
            if (!did_fast_clone) {
                auto next = vectorcall(graph.attr(names.next_id), {});
                vectorcall(graph.attr(names.add_node_silent), {next.ptr()});
                const auto nodes = graph.attr(names.nodes_prop);
                const nb::object attrs = nodes[dst];
                vectorcall(nodes[next].attr("update"), {attrs.ptr()});
                for (auto neighbor : vectorcall(graph.attr(names.neighbors), {dst.ptr()})) {
                    nb::dict edge;
                    edge[names.weight] = graph[dst][neighbor][names.weight];
                    vectorcall(graph.attr(names.add_edge), {neighbor.ptr(), next.ptr(), edge.ptr()});
                }
                vectorcall(graph.attr(names.remove_node), {dst.ptr()});
                dst = std::move(next);
                overrides = get_graph_dict(graph, names.dict_attr);
                plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id_obj,
                                                        has_max_id_val, max_id_val, names,
                                                        nv_type, av_type, integer_types, &types);
            }
        }

        vectorcall(merge, {graph.ptr(), src.ptr(), dst.ptr()});
        overrides = get_graph_dict(graph, names.dict_attr);
        plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id_obj,
                                                has_max_id_val, max_id_val, names,
                                                nv_type, av_type, integer_types, &types);

        const bool is_min_weight = weight.is(min_weight);
        nb::object merged;
        bool merged_fast = false;
        if (plain_fast) {
            merged = merge_nodes_fast(graph, overrides, adj_obj, nodes_obj, max_id_obj,
                                      has_max_id_val, max_id_val,
                                      src, dst, weight, is_min_weight, rag_copy, names,
                                      nv_type, av_type, integer_types,
                                      float64, scratch, plain_fast, merged_fast, &types);
        }
        if (!merged_fast) {
            merged = vectorcall(graph.attr(names.merge_nodes), {src.ptr(), dst.ptr(), weight.ptr()});
            overrides = get_graph_dict(graph, names.dict_attr);
            plain_fast = check_plain_rag_invariants(overrides.ptr(), adj_obj, nodes_obj, max_id_obj,
                                                    has_max_id_val, max_id_val, names,
                                                    nv_type, av_type, integer_types, &types);
        }

        bool refreshed_fast = false;
        if (plain_fast) {
            auto* raw_adj_merged = dict_item(adj_obj.ptr(), merged.ptr());
            if (raw_adj_merged && PyDict_CheckExact(raw_adj_merged)) {
                auto adj_merged_owner = nb::borrow<nb::object>(raw_adj_merged);
                scratch.refresh_entries.clear();
                bool all_plain = true;
                Py_ssize_t pos = 0;
                PyObject* nbr = nullptr;
                PyObject* attrs = nullptr;
                while (PyDict_Next(raw_adj_merged, &pos, &nbr, &attrs)) {
                    if (!PyDict_CheckExact(attrs)) {
                        all_plain = false;
                        break;
                    }
                    scratch.refresh_entries.emplace_back(
                        nb::borrow<nb::object>(nbr),
                        nb::borrow<nb::object>(attrs));
                }
                if (all_plain) {
                    std::int64_t merged_id = 0;
                    const bool has_merged_id = extract_int64(merged.ptr(), integer_types, merged_id, &types);
                    for (const auto& [nbr_obj, attrs_obj] : scratch.refresh_entries) {
                        invalidate_entry_list(attrs_obj.ptr(), names.heap_item, names.valid, true);
                        auto* value = dict_item(attrs_obj.ptr(), names.weight.ptr());
                        if (!value) {
                            PyErr_SetObject(PyExc_KeyError, names.weight.ptr());
                            throw nb::python_error();
                        }
                        auto value_owner = nb::borrow<nb::object>(value);
                        auto item = heap_entry(value_owner.ptr(), merged.ptr(), nbr_obj.ptr());
                        set_dict_item(attrs_obj.ptr(), names.heap_item.ptr(), item.ptr());
                        double w_val = 0.0;
                        std::int64_t nbr_id = 0;
                        if (has_merged_id &&
                            extract_double(value_owner.ptr(), float64, w_val) &&
                            extract_int64(nbr_obj.ptr(), integer_types, nbr_id, &types)) {
                            heap.push_fast(w_val, merged_id, nbr_id, std::move(item));
                        } else {
                            heap.push(std::move(item));
                        }
                    }
                    refreshed_fast = true;
                }
                scratch.refresh_entries.clear();
            }
        }
        if (!refreshed_fast) {
            const nb::object neighbors = graph.attr(names.adjacency)[merged];
            for (auto pair : vectorcall(neighbors.attr(names.items), {})) {
                if (!PyTuple_Check(pair.ptr()) || PyTuple_GET_SIZE(pair.ptr()) != 2) {
                    throw nb::value_error("invalid RAG neighbor item");
                }
                const auto [neighbor, attrs] = item_pair(pair);
                const nb::handle data(attrs);
                const int contains = PySequence_Contains(data.ptr(), names.heap_item.ptr());
                if (contains < 0) throw nb::python_error();
                if (contains) data[names.heap_item][names.valid] = nb::bool_(false);
                const nb::object value = data[names.weight];
                auto item = heap_entry(value.ptr(), merged.ptr(), neighbor);
                data[names.heap_item] = item;
                heap.push(std::move(item));
            }
        }
    }
    return true;
}

bool cut_normalized_native(nb::handle rag_obj, const nb::object& thresh_obj,
                           std::size_t num_cuts, bool in_place, double max_edge,
                           nb::handle rng_obj, slimcv::bindings::array mapping, nb::handle eigsh_cb,
                           const GraphRagModuleState& state) {
    const auto& types = state.types;
    const auto& names = state.names;

    double thresh = 0.0;
    float thresh_f32 = 0.0f;
    std::int64_t thresh_i64 = 0;
    if (extract_threshold_double(thresh_obj.ptr(), types.float64, thresh)) {
    } else if (extract_exact_float32(thresh_obj.ptr(), types.float32, thresh_f32)) {
        thresh = static_cast<double>(thresh_f32);
    } else if (extract_int64(thresh_obj.ptr(), types.merge_integers, thresh_i64, &types)) {
        thresh = static_cast<double>(thresh_i64);
    } else {
        return false;
    }

    nb::object adj_obj = rag_obj.attr(names.priv_adj);
    nb::object nodes_obj = rag_obj.attr(names.priv_node);
    if (!PyDict_CheckExact(adj_obj.ptr()) || !PyDict_CheckExact(nodes_obj.ptr())) {
        return false;
    }
    constexpr std::size_t limit = std::size_t{1} << 30;
    const auto root_size = static_cast<std::size_t>(PyDict_GET_SIZE(adj_obj.ptr()));
    if (root_size == 0 || root_size >= limit) return false;

    check_array(mapping, false);
    if (!mapping.writeable() || mapping.ndim() != 1) return false;
    const auto slots = static_cast<std::size_t>(mapping.size());
    const auto map_dtype = mapping.dtype();
    const char map_kind = map_dtype.kind();
    const auto map_width = static_cast<std::size_t>(map_dtype.itemsize());
    const bool map_native_int = bindings::is_native_byteorder(map_dtype) &&
        integer_kind(map_kind) && mapping_width(map_width);
    std::optional<bindings::ValidatedView> map_view;
    if (map_native_int) {
        map_view.emplace(mapping, map_dtype, "RAG mapping changed during normalized cut",
                         bindings::ViewRequirements{.writeable = true});
    }

    std::vector<nb::object> root_keys;
    std::vector<PyObject*> root_adj_dicts;
    std::vector<nb::object> root_node_attrs;
    std::vector<nb::object> root_label0;
    std::vector<nb::object> root_labels_obj;
    std::vector<std::int64_t> root_node_ids;
    std::vector<std::int64_t> root_ncut_vals;
    std::vector<bool> root_ncut_is_int;
    std::vector<std::vector<std::size_t>> root_labels;
    root_keys.reserve(root_size);
    root_adj_dicts.reserve(root_size);
    if (in_place) root_node_attrs.reserve(root_size);
    root_label0.reserve(root_size);
    root_labels_obj.reserve(root_size);
    root_node_ids.reserve(root_size);
    root_ncut_vals.reserve(root_size);
    root_ncut_is_int.reserve(root_size);
    root_labels.reserve(root_size);

    bool has_custom_labels = false;
    std::int64_t min_id = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_id = std::numeric_limits<std::int64_t>::min();
    std::size_t max_node_idx = 0;

    {
        Py_ssize_t pos = 0;
        PyObject* node = nullptr;
        PyObject* neighbors = nullptr;
        while (PyDict_Next(adj_obj.ptr(), &pos, &node, &neighbors)) {
            std::int64_t id = 0;
            if (!PyDict_CheckExact(neighbors) ||
                !extract_int64(node, types.threshold_integers, id, &types)) {
                return false;
            }
            auto* nattrs = plain_dict_item(nodes_obj.ptr(), node);
            if (!nattrs) return false;
            auto* lbls = dict_item(nattrs, names.labels.ptr());
            if (!lbls || !PyList_CheckExact(lbls) || PyList_GET_SIZE(lbls) == 0) return false;
            PyObject* lbl0 = PyList_GET_ITEM(lbls, 0);

            const std::size_t idx = root_keys.size();
            root_keys.push_back(nb::borrow<nb::object>(node));
            root_adj_dicts.push_back(neighbors);
            // RNG and eigensolver callbacks can replace entries in the node dict.
            if (in_place) root_node_attrs.push_back(nb::borrow<nb::object>(nattrs));
            root_label0.push_back(nb::borrow<nb::object>(lbl0));
            root_labels_obj.push_back(nb::borrow<nb::object>(lbls));
            root_node_ids.push_back(id);

            std::int64_t ncut_v = 0;
            const bool ncut_ok = extract_int64(lbl0, types.threshold_integers, ncut_v, &types);
            root_ncut_vals.push_back(ncut_v);
            root_ncut_is_int.push_back(ncut_ok);
            if (!ncut_ok) has_custom_labels = true;

            const Py_ssize_t len = PyList_GET_SIZE(lbls);
            std::vector<std::size_t> lbl_vec;
            lbl_vec.reserve(static_cast<std::size_t>(len));
            for (Py_ssize_t j = 0; j < len; ++j) {
                const auto label = bounded_index(PyList_GET_ITEM(lbls, j), slots,
                                                 types.threshold_integers, &types);
                if (label == slots) {
                    has_custom_labels = true;
                    lbl_vec.clear();
                    break;
                }
                lbl_vec.push_back(label);
            }
            root_labels.push_back(std::move(lbl_vec));

            if (id < min_id) min_id = id;
            if (id > max_id) {
                max_id = id;
                max_node_idx = idx;
            }
        }
    }
    if (root_keys.size() != root_size) return false;

    const bool use_dense = min_id >= 0 &&
        max_id <= std::max<std::int64_t>(4096, 8 * static_cast<std::int64_t>(root_size)) &&
        max_id < (std::int64_t{1} << 24);
    std::vector<std::int32_t> dense_pos;
    std::unordered_map<std::int64_t, std::int32_t> sparse_pos;
    if (use_dense) {
        dense_pos.assign(static_cast<std::size_t>(max_id) + 1, -1);
        for (std::size_t i = 0; i < root_size; ++i) {
            dense_pos[static_cast<std::size_t>(root_node_ids[i])] = static_cast<std::int32_t>(i);
        }
    } else {
        sparse_pos.reserve(root_size);
        for (std::size_t i = 0; i < root_size; ++i) {
            sparse_pos.emplace(root_node_ids[i], static_cast<std::int32_t>(i));
        }
    }

    std::vector<std::int32_t> root_off{0};
    std::vector<std::int32_t> root_idx;
    std::vector<double> root_val;
    std::vector<std::pair<std::int32_t, double>> column;
    bool root_has_off_diag = false;
    root_off.reserve(root_size + 1);
    for (std::size_t index = 0; index < root_size; ++index) {
        PyObject* neighbors = root_adj_dicts[index];
        column.clear();
        column.emplace_back(static_cast<std::int32_t>(index), max_edge);
        Py_ssize_t npos = 0;
        PyObject* neighbor = nullptr;
        PyObject* attrs = nullptr;
        while (PyDict_Next(neighbors, &npos, &neighbor, &attrs)) {
            std::int64_t nbr_id = 0;
            if (!PyDict_CheckExact(attrs) ||
                !extract_int64(neighbor, types.threshold_integers, nbr_id, &types)) {
                return false;
            }
            std::int32_t row = -1;
            if (use_dense) {
                if (nbr_id >= 0 && nbr_id <= max_id) {
                    row = dense_pos[static_cast<std::size_t>(nbr_id)];
                }
            } else {
                const auto it = sparse_pos.find(nbr_id);
                if (it != sparse_pos.end()) row = it->second;
            }
            if (row < 0) return false;
            auto* value = dict_item(attrs, names.weight.ptr());
            double number = 1.0;
            if (value) {
                if (PyFloat_CheckExact(value) || (exact_type(value, types.float64) && PyFloat_Check(value))) {
                    number = PyFloat_AS_DOUBLE(value);
                } else if (exact_type(value, types.float32)) {
                    float f32 = 0.0f;
                    PyArray_ScalarAsCtype(value, &f32);
                    number = static_cast<double>(f32);
                } else {
                    return false;
                }
                if (!(0.0 <= number && number <= 1e100)) return false;
            }
            if (row != static_cast<std::int32_t>(index)) {
                column.emplace_back(row, number);
                root_has_off_diag |= number != 0.0;
            }
        }
        if (column.size() >= limit - root_val.size()) return false;
        std::sort(column.begin(), column.end());
        for (const auto& [row, val] : column) {
            root_idx.push_back(row);
            root_val.push_back(val);
        }
        root_off.push_back(static_cast<std::int32_t>(root_val.size()));
    }

    if (in_place) {
        const nb::float_ max_edge_obj(max_edge);
        for (std::size_t i = 0; i < root_size; ++i) {
            PyObject* node = root_keys[i].ptr();
            PyObject* nbrs = root_adj_dicts[i];
            auto* existing = dict_item(nbrs, node);
            if (existing) {
                if (!PyDict_CheckExact(existing)) {
                    throw nb::value_error("expected plain dict edge attributes");
                }
                set_dict_item(existing, names.weight.ptr(), max_edge_obj.ptr());
            } else {
                nb::dict edge;
                set_dict_item(edge.ptr(), names.weight.ptr(), max_edge_obj.ptr());
                set_dict_item(nbrs, node, edge.ptr());
            }
        }
        nb::object overrides = get_graph_dict(rag_obj, names.dict_attr);
        if (PyDict_CheckExact(overrides.ptr())) {
            auto* cur_max_obj = dict_item(overrides.ptr(), names.max_id.ptr());
            if (cur_max_obj) {
                std::int64_t cur_max_val = 0;
                if (extract_int64(cur_max_obj, types.merge_integers, cur_max_val, &types)) {
                    if (max_id > cur_max_val) {
                        set_dict_item(overrides.ptr(), names.max_id.ptr(), root_keys[max_node_idx].ptr());
                    }
                } else if (less_than(nb::handle(cur_max_obj), root_keys[max_node_idx])) {
                    set_dict_item(overrides.ptr(), names.max_id.ptr(), root_keys[max_node_idx].ptr());
                }
            } else {
                set_dict_item(overrides.ptr(), names.max_id.ptr(), root_keys[max_node_idx].ptr());
            }
            clear_nx_cache(overrides.ptr(), names.cache);
        }
    }

    nb::object rng_random = rng_obj.attr(names.random);

    auto step = [&](auto& self,
                    std::vector<std::int32_t>& order,
                    std::vector<std::int32_t>& w_off,
                    std::vector<std::int32_t>& w_idx,
                    std::vector<double>& w_val,
                    bool has_off_diag) -> void {
        const std::size_t m = order.size();
        if (m > 2 && has_off_diag) {
            nb::int_ py_m(m);
            auto start_arr = nb::cast<bindings::array>(vectorcall(rng_random, {py_m.ptr()}));
            check_typed<double>(start_arr);
            if (start_arr.ndim() != 1 || static_cast<std::size_t>(start_arr.size()) != m) {
                throw nb::value_error("RNG returned invalid starting vector");
            }
            const bindings::ValidatedView start_view(start_arr, start_arr.dtype(),
                                                     "RAG RNG start vector changed");
            std::vector<double> degrees;
            std::vector<std::int32_t> lap_off;
            std::vector<std::int32_t> lap_idx;
            std::vector<double> lap_val;
            rag::SpectralCut cut;
            bool solved = false;
            bindings::ValidatedView::with_gil_released<const double>(
                [&](auto start_s) {
                    if (rag::build_normalized_laplacian(m, w_off.data(), w_idx.data(), w_val.data(),
                                                        degrees, lap_off, lap_idx, lap_val)) {
                        solved = rag::fiedler_or_component_cut(
                            m, lap_off.data(), lap_idx.data(), lap_val.data(),
                            w_off.data(), w_idx.data(), w_val.data(),
                            degrees.data(), start_s.data(), num_cuts, thresh, cut);
                    } else {
                        throw std::invalid_argument("RAG normalized matrix requires positive finite degrees");
                    }
                }, start_view);

            if (!solved) {
                if (2 * m < root_size) {
                    nb::list selected;
                    std::unordered_map<PyObject*, std::int32_t> previous;
                    previous.reserve(m);
                    for (std::size_t pos_i = 0; pos_i < m; ++pos_i) {
                        PyObject* key = root_keys[order[pos_i]].ptr();
                        selected.append(nb::handle(key));
                        previous.emplace(key, static_cast<std::int32_t>(pos_i));
                    }
                    const nb::set membership(selected);
                    if (static_cast<std::size_t>(membership.size()) != m) {
                        throw nb::value_error("duplicate keys in RAG normalized split");
                    }
                    std::vector<std::int32_t> perm_local;
                    perm_local.reserve(m);
                    for (auto node : membership) {
                        const auto it = previous.find(node.ptr());
                        if (it == previous.end()) {
                            throw nb::value_error("invalid key in RAG normalized split");
                        }
                        perm_local.push_back(it->second);
                    }
                    std::vector<std::int32_t> new_order(m);
                    std::vector<double> new_deg(m);
                    for (std::size_t i = 0; i < m; ++i) {
                        new_order[i] = order[perm_local[i]];
                        new_deg[i] = degrees[perm_local[i]];
                    }
                    std::vector<std::int32_t> nw_off, nw_idx, nlap_off, nlap_idx;
                    std::vector<double> nw_val, nlap_val;
                    {
                        nb::gil_scoped_release release;
                        rag::extract_induced_csc(w_off, w_idx, w_val, perm_local, nw_off, nw_idx, nw_val);
                        rag::extract_induced_csc(lap_off, lap_idx, lap_val, perm_local,
                                                 nlap_off, nlap_idx, nlap_val);
                    }
                    order = std::move(new_order);
                    degrees = std::move(new_deg);
                    w_off = std::move(nw_off);
                    w_idx = std::move(nw_idx);
                    w_val = std::move(nw_val);
                    lap_off = std::move(nlap_off);
                    lap_idx = std::move(nlap_idx);
                    lap_val = std::move(nlap_val);
                }

                auto vec_arr = nb::cast<bindings::array>(vectorcall(
                    eigsh_cb,
                    {to_array(lap_val).ptr(), to_array(lap_idx).ptr(), to_array(lap_off).ptr(),
                     py_m.ptr(), rng_obj.ptr(), start_arr.ptr()}));
                check_typed<double>(vec_arr);
                if (vec_arr.ndim() != 1 || static_cast<std::size_t>(vec_arr.size()) != m) {
                    throw nb::value_error("RAG eigsh returned invalid eigenvector");
                }
                const bindings::ValidatedView vec_view(vec_arr, vec_arr.dtype(),
                                                       "RAG eigsh eigenvector changed");
                bindings::ValidatedView::with_gil_released<const double>(
                    [&](auto vec_s) {
                        cut = rag::spectral_cut(vec_s.data(), degrees.data(), m,
                                                w_off.data(), w_idx.data(), w_val.data(),
                                                num_cuts, true);
                    }, vec_view);
            }

            if (cut.cost < thresh) {
                std::vector<std::int32_t> left_local, right_local;
                left_local.reserve(m);
                right_local.reserve(m);
                for (std::size_t i = 0; i < m; ++i) {
                    (cut.mask[i] ? left_local : right_local).push_back(static_cast<std::int32_t>(i));
                }
                auto run_child = [&](const std::vector<std::int32_t>& local_part) {
                    const std::size_t cm = local_part.size();
                    std::vector<std::int32_t> child_order(cm);
                    for (std::size_t i = 0; i < cm; ++i) child_order[i] = order[local_part[i]];
                    std::vector<std::int32_t> cw_off, cw_idx;
                    std::vector<double> cw_val;
                    bool child_nz = false;
                    if (cm > 2) {
                        nb::gil_scoped_release release;
                        child_nz = rag::extract_induced_csc(w_off, w_idx, w_val, local_part,
                                                             cw_off, cw_idx, cw_val);
                    }
                    self(self, child_order, cw_off, cw_idx, cw_val, child_nz);
                };
                run_child(left_local);
                run_child(right_local);
                return;
            }
        }

        std::int32_t min_root_idx = order[0];
        std::int64_t min_node_val = root_node_ids[min_root_idx];
        for (std::size_t k = 1; k < m; ++k) {
            const std::int32_t ridx = order[k];
            if (root_node_ids[ridx] < min_node_val) {
                min_node_val = root_node_ids[ridx];
                min_root_idx = ridx;
            }
        }
        PyObject* label_obj = root_label0[min_root_idx].ptr();
        if (in_place) {
            for (const auto ridx : order) {
                set_dict_item(root_node_attrs[ridx].ptr(), names.ncut_label.ptr(), label_obj);
            }
        }
        const bool fast_leaf = map_native_int && !has_custom_labels &&
            root_ncut_is_int[min_root_idx] &&
            rag::fits_integer_dtype(root_ncut_vals[min_root_idx], map_kind == 'u', map_width);
        if (fast_leaf) {
            map_view->validate();
            auto* out = static_cast<std::byte*>(map_view->mutable_data());
            const std::span bytes(out, slots * map_width);
            const auto ncut_val = root_ncut_vals[min_root_idx];
            for (const auto ridx : order) {
                rag::scatter_ncut(bytes, map_width, root_labels[ridx], ncut_val);
            }
        } else {
            for (const auto ridx : order) {
                if (PyObject_SetItem(mapping.ptr(), root_labels_obj[ridx].ptr(), label_obj) < 0) {
                    throw nb::python_error();
                }
            }
        }
    };

    std::vector<std::int32_t> root_order(root_size);
    std::iota(root_order.begin(), root_order.end(), std::int32_t{0});
    step(step, root_order, root_off, root_idx, root_val, root_has_off_diag);
    return true;
}

nb::object fiedler_graph(const slimcv::bindings::array& lap_offsets, const slimcv::bindings::array& lap_indices,
                         const slimcv::bindings::array& lap_values,
                         const slimcv::bindings::array& w_offsets, const slimcv::bindings::array& w_indices,
                         const slimcv::bindings::array& w_weights,
                         const slimcv::bindings::array& degrees, const slimcv::bindings::array& v0, std::size_t cuts) {
    validate_sparse(lap_offsets, lap_indices, lap_values);
    validate_sparse(w_offsets, w_indices, w_weights);
    const auto* deg = check_typed<double>(degrees);
    const auto* start = check_typed<double>(v0);
    const auto size = lap_offsets.size() - 1;
    if (size <= 2 || w_offsets.size() - 1 != size ||
        degrees.ndim() != 1 || degrees.size() != size ||
        v0.ndim() != 1 || v0.size() != size) {
        throw nb::value_error("RAG Fiedler inputs differ in size");
    }
    const auto* l_off = static_cast<const std::int32_t*>(lap_offsets.data());
    const auto* l_idx = static_cast<const std::int32_t*>(lap_indices.data());
    const auto* l_val = static_cast<const double*>(lap_values.data());
    const auto* w_off = static_cast<const std::int32_t*>(w_offsets.data());
    const auto* w_idx = static_cast<const std::int32_t*>(w_indices.data());
    const auto* w_val = static_cast<const double*>(w_weights.data());
    rag::SpectralCut cut;
    bool converged = false;
    {
        nb::gil_scoped_release release;
        converged = rag::fiedler_cut(
            static_cast<std::size_t>(size), l_off, l_idx, l_val,
            w_off, w_idx, w_val, deg, start, cuts, cut);
    }
    if (!converged) return nb::none();
    return nb::make_tuple(to_array(cut.mask), cut.cost);
}

nb::tuple spectral_graph(const slimcv::bindings::array& vector, const slimcv::bindings::array& degrees,
                         const slimcv::bindings::array& offsets, const slimcv::bindings::array& indices,
                         const slimcv::bindings::array& weights, std::size_t cuts, bool symmetric) {
    const auto* eigenvector = check_typed<double>(vector);
    const auto* diagonal = check_typed<double>(degrees);
    validate_sparse(offsets, indices, weights);
    if (vector.ndim() != 1 || degrees.ndim() != 1 || vector.size() != degrees.size() ||
        vector.size() != offsets.size() - 1) {
        throw nb::value_error("RAG spectrum and graph differ in size");
    }
    const auto size = vector.size();
    const auto* rows = static_cast<const std::int32_t*>(offsets.data());
    const auto* columns = static_cast<const std::int32_t*>(indices.data());
    const auto* data = static_cast<const double*>(weights.data());
    rag::SpectralCut result;
    {
        nb::gil_scoped_release release;
        result = rag::spectral_cut(eigenvector, diagonal, static_cast<std::size_t>(size),
                                   rows, columns, data, cuts, symmetric);
    }
    return nb::make_tuple(to_array(result.mask), result.cost);
}

nb::object py_color_graph(const slimcv::bindings::array& labels, const slimcv::bindings::array& rgb, std::size_t slots,
                          int connectivity, bool similarity, const nb::object& sigma) {
    return color_graph(labels, rgb, slots, connectivity, similarity, sigma, module_state().types);
}

nb::object py_boundary_graph(const slimcv::bindings::array& labels, const slimcv::bindings::array& values,
                             int connectivity, bool wide) {
    const auto& types = module_state().types;
    return boundary_graph(labels, values, connectivity, wide ? types.int64 : types.int32,
                          types.float32, types.float64, types.default_int);
}

nb::tuple py_boundary_csr_collapse(const slimcv::bindings::array& indptr, const slimcv::bindings::array& indices,
                                   const slimcv::bindings::array& data) {
    const auto& types = module_state().types;
    return boundary_csr_collapse(indptr, indices, data, types.int32, types.int64,
                                 types.float32, types.float64, types.default_int);
}

bool py_merge_hierarchical(nb::handle graph, const nb::object& threshold, bool in_place,
                           nb::handle merge, nb::handle weight, nb::handle min_weight,
                           nb::handle atlas_type, const nb::callable& heapify,
                           nb::handle node_view_type, nb::handle adj_view_type,
                           bool rag_copy) {
    (void)heapify;
    return merge_hierarchical_native(graph, threshold, rag_copy, in_place, merge, weight, min_weight,
                                     atlas_type, node_view_type, adj_view_type, module_state());
}

bool py_cut_normalized(nb::handle rag, const nb::object& thresh, std::size_t num_cuts,
                       bool in_place, double max_edge, nb::handle rng,
                       slimcv::bindings::array mapping, nb::handle eigsh_cb) {
    return cut_normalized_native(rag, thresh, num_cuts, in_place, max_edge, rng,
                                 std::move(mapping), eigsh_cb, module_state());
}

nb::object py_copy_graph_data(const nb::dict& nodes, const nb::dict& adjacency,
                              const nb::tuple& integer_types) {
    return copy_graph_data(nodes, adjacency, integer_types, &module_state().types);
}

nb::object py_merge_mapping(const nb::dict& nodes, std::size_t slots,
                            const nb::tuple& integer_types) {
    return merge_mapping(nodes, slots, integer_types, &module_state().types);
}

std::size_t py_label_slots(const slimcv::bindings::array& labels, bool require_max_plus_one) {
    return with_labels(labels, [&](auto* ids) { return label_slots(labels, ids, require_max_plus_one); });
}

nb::list py_adjacency(const slimcv::bindings::array& labels, int connectivity) {
    check_array(labels);
    const auto extents = shape(labels);
    const auto edges = with_labels(labels, [&](auto* ids) {
        nb::gil_scoped_release release;
        return rag::adjacency(ids, extents, connectivity);
    });
    nb::list result;
    for (const auto& edge : edges) {
        result.append(nb::make_tuple(edge.first, edge.second));
    }
    return result;
}

nb::dict py_colors(const slimcv::bindings::array& labels, const slimcv::bindings::array& rgb, std::size_t label_count) {
    check_array(labels);
    check_array(rgb);
    if (label_count > (std::size_t{1} << 28)) {
        throw nb::value_error("RAG label_count exceeds bound");
    }
    if (rgb.size() % 3 || rgb.size() / 3 != labels.size()) {
        throw nb::value_error("RAG RGB image and labels differ in size");
    }
    const auto regions = compute_region_colors(labels, rgb, label_count);
    nb::dict result;
    const Py_ssize_t total_shape[] = {3};
    for (const auto& region : regions) {
        if (region.count) {
            auto total = bindings::empty_c_array(slimcv::bindings::dtype::of<double>(), total_shape, 1);
            std::copy(region.total.begin(), region.total.end(), static_cast<double*>(total.mutable_data()));
            result[nb::int_(region.label)] = nb::make_tuple(region.count, std::move(total));
        }
    }
    return result;
}

nb::object py_threshold_graph(const nb::dict& adjacency, const nb::dict& nodes,
                              const nb::object& threshold, const nb::tuple& integers,
                              const nb::tuple& scalars, std::size_t slots) {
    const auto& types = module_state().types;
    return threshold_graph(adjacency, nodes, threshold, integers, scalars,
                           types.float32, types.float64, slots, false, true, &types);
}

nb::object py_apply_threshold(const nb::dict& adjacency, const nb::dict& nodes,
                              const nb::object& threshold, std::size_t slots, bool mutate) {
    const auto& types = module_state().types;
    return threshold_graph(adjacency, nodes, threshold, types.threshold_integers,
                           types.threshold_scalars, types.float32, types.float64,
                           slots, true, mutate, &types);
}

slimcv::bindings::array py_central(const slimcv::bindings::array& offsets, const slimcv::bindings::array& indices, const slimcv::bindings::array& weights) {
    check_csr(offsets, indices, weights);
    const auto size = static_cast<std::size_t>(offsets.size() - 1);
    const Py_ssize_t empty_shape[] = {0};
    if (size < 2 || size > 10000) {
        return bindings::empty_c_array(slimcv::bindings::dtype::of<double>(), empty_shape, 1);
    }
    const Py_ssize_t out_shape[] = {static_cast<Py_ssize_t>(size)};
    auto result = bindings::empty_c_array(slimcv::bindings::dtype::of<double>(), out_shape, 1);
    auto* totals = static_cast<double*>(result.mutable_data());
    check_csr(offsets, indices, weights);
    if (static_cast<std::size_t>(offsets.size() - 1) != size) {
        throw nb::value_error("RAG CSR size changed during allocation");
    }
    const auto entries = static_cast<std::size_t>(weights.size());
    const auto* rows = static_cast<const std::int32_t*>(offsets.data());
    const auto* columns = static_cast<const std::int32_t*>(indices.data());
    const auto* data = static_cast<const double*>(weights.data());
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = rag::central_distances_into(size, rows, columns, data, entries, totals);
    }
    return supported ? result : bindings::empty_c_array(slimcv::bindings::dtype::of<double>(), empty_shape, 1);
}

} // namespace

void bind_graph_rag(nb::module_& module) {
    const auto numpy = nb::module_::import_("numpy");
    auto state = std::make_unique<GraphRagModuleState>();
    auto& types = state->types;
    types.intp = numpy.attr("intp");
    types.default_int = numpy.attr("int_");
    types.int32 = numpy.attr("int32");
    types.int64 = numpy.attr("int64");
    types.uint32 = numpy.attr("uint32");
    types.uint64 = numpy.attr("uint64");
    types.float32 = numpy.attr("float32");
    types.float64 = numpy.attr("float64");
    types.intp_dtype = slimcv::bindings::dtype::from_args(types.intp);
    types.int32_dtype = slimcv::bindings::dtype::from_args(types.int32);
    types.int64_dtype = slimcv::bindings::dtype::from_args(types.int64);
    types.float32_dtype = slimcv::bindings::dtype::from_args(types.float32);
    types.float64_dtype = slimcv::bindings::dtype::from_args(types.float64);
    types.count_dtype = slimcv::bindings::dtype::from_args(types.default_int);
    types.threshold_integers = nb::make_tuple(
        types.intp, types.int32, types.uint32, types.uint64);
    types.threshold_scalars = nb::make_tuple(
        types.intp, types.int32, types.uint32, types.uint64,
        types.float32, types.float64, types.int64);
    types.merge_integers = nb::make_tuple(
        types.intp, types.int32, types.int64, types.uint32, types.uint64);

    GraphRagModuleState* raw_state = state.get();
    nb::capsule state_capsule(raw_state, [](void* ptr) noexcept {
        if (g_module_state == ptr) g_module_state = nullptr;
        delete static_cast<GraphRagModuleState*>(ptr);
    });
    state.release();
    module.attr("_graph_rag_state") = state_capsule;
    g_module_state = raw_state;

    module.def("graph_rag_color_graph", &py_color_graph);
    module.def("graph_rag_boundary_graph", &py_boundary_graph);
    module.def("graph_rag_boundary_csr_build", &boundary_csr_build,
               nb::arg("labels"), nb::arg("values"), nb::arg("connectivity"), nb::arg("wide"),
               nb::arg("slots") = 0);
    module.def("graph_rag_boundary_csr_collapse", &py_boundary_csr_collapse);
    module.def("graph_rag_gather", &gather_labels);
    module.def("graph_rag_mapped_centroids", &mapped_centroids);
    module.def("graph_rag_fiedler", &fiedler_graph);
    module.def("graph_rag_cut_normalized", &py_cut_normalized);
    module.def("graph_rag_merge_hierarchical", &py_merge_hierarchical,
               nb::arg("graph"), nb::arg("threshold"), nb::arg("in_place"), nb::arg("merge"),
               nb::arg("weight"), nb::arg("min_weight"), nb::arg("atlas_type"), nb::arg("heapify"),
               nb::arg("node_view_type") = nb::none(), nb::arg("adj_view_type") = nb::none(),
               nb::arg("rag_copy") = false);
    module.def("graph_rag_copy_data", &py_copy_graph_data);
    module.def("graph_rag_merge_mapping", &py_merge_mapping);
    module.def("graph_rag_label_slots", &py_label_slots,
               nb::arg("labels"), nb::arg("require_max_plus_one") = true);
    module.def("graph_rag_check", &bindings::check_array_storage_with_buffers);
    module.def("graph_rag_adjacency", &py_adjacency);
    module.def("graph_rag_colors", &py_colors);
    module.def("graph_rag_threshold", &py_threshold_graph);
    module.def("graph_rag_apply_threshold", &py_apply_threshold,
               nb::arg("adjacency"), nb::arg("nodes"), nb::arg("threshold"), nb::arg("slots"),
               nb::arg("mutate") = true);
    module.def("graph_rag_central", &py_central);
    module.def("graph_rag_spectral", &spectral_graph,
               nb::arg("vector"), nb::arg("degrees"), nb::arg("offsets"),
               nb::arg("indices"), nb::arg("weights"), nb::arg("cuts"),
               nb::arg("symmetric") = false);

}

#ifdef SLIMCV_GRAPH_RAG_STANDALONE
NB_MODULE(_graph_rag_native, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_graph_rag(module);
}
#endif
