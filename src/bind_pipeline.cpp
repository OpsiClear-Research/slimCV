#include "bind_api_common.hpp"
#include "bind_threshold_mean.hpp"
#include "image_gaussian.hpp"
#include "pipeline_dense.hpp"
#include "slimcv/pipeline.hpp"
#include "slimcv/pipeline_cost.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/pipeline_ir.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/worker_scope.hpp"
#include "slimcv_gaussian_build.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace pipeline = slimcv::pipeline;

namespace {
using pipeline::BinaryOp;
using pipeline::DType;
using pipeline::DeviceImage;
using pipeline::GaussianPrecision;
using pipeline::ImageEngine;
using pipeline::InputRule;
using pipeline::Node;
using pipeline::Op;
using pipeline::Transform;
using Graph = pipeline::Pipeline<nb::object>;
using Plan = pipeline::Plan<nb::object>;
using Function = pipeline::Fn<nb::object>;
using Values = std::span<const nb::object* const>;

nb::tuple take_tuple(std::vector<nb::object>& values) {
    auto result = bindings::sized_tuple(static_cast<Py_ssize_t>(values.size()));
    for (std::size_t i = 0; i < values.size(); ++i)
        PyTuple_SET_ITEM(result.ptr(), i, values[i].release().ptr());
    return result;
}

Node as_node(nb::handle value) {
    if (!nb::isinstance<Node>(value) || !nb::inst_ready(value))
        throw nb::type_error("expected a pipeline Node");
    return *nb::inst_ptr<Node>(value);
}

// Bind argument locations once. Only containers with node references are rebuilt
// per run; opaque objects and ordinary mutable arguments retain their identity.
struct Slot {
    enum Source { literal, dependency, container } source;
    std::size_t index;
};

struct Container {
    enum Kind { tuple, list, dict, set, frozen_set, slice } kind;
    std::vector<Slot> items;

    template<class Resolve>
    nb::object build(Resolve resolve) const {
        const auto count = static_cast<Py_ssize_t>(items.size());
        if (kind == tuple) {
            auto result = bindings::sized_tuple(count);
            for (Py_ssize_t i = 0; i < count; ++i)
                bindings::tuple_set_item(result, i, resolve(items[i]));
            return result;
        }
        if (kind == list) {
            auto result = bindings::sized_list(count);
            for (Py_ssize_t i = 0; i < count; ++i)
                bindings::list_set_item(result, i, resolve(items[i]));
            return result;
        }
        if (kind == dict) {
            nb::dict result;
            if (!result) throw nb::python_error();
            for (Py_ssize_t i = 0; i < count; i += 2)
                if (PyDict_SetItem(result.ptr(), resolve(items[i]), resolve(items[i + 1])) < 0)
                    throw nb::python_error();
            return result;
        }
        if (kind == slice)
            return nb::slice(resolve(items[0]), resolve(items[1]), resolve(items[2]));
        auto result = nb::steal(kind == set ? PySet_New(nullptr) : PyFrozenSet_New(nullptr));
        if (!result) throw nb::python_error();
        for (auto item : items)
            if (PySet_Add(result.ptr(), resolve(item)) < 0) throw nb::python_error();
        return result;
    }
};

struct Layout {
    std::size_t positional;
    std::vector<Slot> arguments;
    std::vector<Container> containers; // children precede their parents
};

struct PythonCall {
    nb::object target, literals, keywords;
    std::shared_ptr<const Layout> layout;

    nb::object operator()(Values inputs) const {
        PyObject* callable = target ? target.ptr() : inputs.front()->ptr();
        if (layout->positional == 1 && !keywords && layout->arguments.front().source == Slot::dependency) {
            auto* result = PyObject_CallOneArg(callable, inputs[layout->arguments.front().index]->ptr());
            if (!result) throw nb::python_error();
            return nb::steal(result);
        }
        std::vector<nb::object> built;
        built.reserve(layout->containers.size());
        auto resolve = [&](Slot slot) -> PyObject* {
            if (slot.source == Slot::dependency) return inputs[slot.index]->ptr();
            if (slot.source == Slot::container) return built[slot.index].ptr();
            return PyTuple_GET_ITEM(literals.ptr(), slot.index);
        };
        for (const auto& container : layout->containers)
            built.push_back(container.build(resolve));

        // Leave a spare slot for bound methods. Do not share a mutable argument
        // buffer between reentrant calls or runs that overlap while the GIL is free.
        constexpr std::size_t local_count = 12;
        PyObject* local[local_count + 1];
        std::unique_ptr<PyObject*[]> large;
        const auto count = layout->arguments.size();
        if (count > local_count) large.reset(new PyObject*[count + 1]);
        auto** args = large ? large.get() : local;
        args[0] = nullptr;
        for (std::size_t i = 0; i < count; ++i) args[i + 1] = resolve(layout->arguments[i]);
        auto* result = PyObject_Vectorcall(callable, args + 1,
            layout->positional | PY_VECTORCALL_ARGUMENTS_OFFSET, keywords.ptr());
        if (!result) throw nb::python_error();
        return nb::steal(result);
    }

    int traverse(visitproc visit, void* arg) const {
        Py_VISIT(target.ptr());
        Py_VISIT(literals.ptr());
        Py_VISIT(keywords.ptr());
        return 0;
    }
};

struct RecursionGuard {
    RecursionGuard() {
        if (Py_EnterRecursiveCall(" while capturing pipeline arguments")) throw nb::python_error();
    }
    ~RecursionGuard() { Py_LeaveRecursiveCall(); }
};

struct Capture {
    std::vector<Node> dependencies;
    std::vector<nb::object> literals;
    std::shared_ptr<Layout> layout = std::make_shared<Layout>();
    std::unordered_map<PyObject*, std::size_t> seen;

    Slot literal(nb::handle value) {
        literals.push_back(nb::borrow(value));
        return {Slot::literal, literals.size() - 1};
    }

    Slot capture(nb::handle value) {
        if (nb::isinstance<Node>(value)) {
            dependencies.push_back(as_node(value));
            return {Slot::dependency, dependencies.size() - 1};
        }
        auto* obj = value.ptr();
        Container group;
        if (PyTuple_CheckExact(obj)) group.kind = Container::tuple;
        else if (PyList_CheckExact(obj)) group.kind = Container::list;
        else if (PyDict_CheckExact(obj)) group.kind = Container::dict;
        else if (PySet_CheckExact(obj)) group.kind = Container::set;
        else if (PyFrozenSet_CheckExact(obj)) group.kind = Container::frozen_set;
        else if (PySlice_Check(obj)) group.kind = Container::slice;
        else return literal(value);

        constexpr auto pending = std::size_t(-1), constant = std::size_t(-2);
        auto [entry, fresh] = seen.emplace(obj, pending);
        auto& index = entry->second;
        if (!fresh) {
            if (index == pending) throw nb::value_error("cyclic pipeline argument container");
            if (index == constant) return literal(value);
            return {Slot::container, index};
        }
        RecursionGuard guard;
        const auto start = literals.size();
        bool dynamic = false;
        auto append = [&](nb::handle item) {
            auto slot = capture(item);
            dynamic |= slot.source != Slot::literal;
            group.items.push_back(slot);
        };
        if (group.kind == Container::dict) {
            for (auto [key, item] : nb::borrow<nb::dict>(value)) {
                append(key);
                append(item);
            }
        } else if (group.kind == Container::slice) {
            const auto* slice = reinterpret_cast<const PySliceObject*>(obj);
            append(slice->start);
            append(slice->stop);
            append(slice->step);
        } else {
            for (auto item : nb::borrow<nb::object>(value)) append(item);
        }
        if (!dynamic) {
            index = constant;
            literals.resize(start);
            return literal(value);
        }
        index = layout->containers.size();
        layout->containers.push_back(std::move(group));
        return {Slot::container, index};
    }

    PythonCall bind(const nb::args& args, const nb::kwargs& kwargs) {
        layout->positional = args.size();
        layout->arguments.reserve(args.size() + kwargs.size());
        for (auto arg : args) layout->arguments.push_back(capture(arg));
        nb::object names;
        if (kwargs.size()) {
            auto keys = bindings::sized_tuple(static_cast<Py_ssize_t>(kwargs.size()));
            Py_ssize_t i = 0;
            for (auto [key, value] : kwargs) {
                bindings::tuple_set_item(keys, i++, key);
                layout->arguments.push_back(capture(value));
            }
            names = std::move(keys);
        }
        return {{}, take_tuple(literals), std::move(names), std::move(layout)};
    }
};

// Python closures can hold their graph or plan. Expose exactly the references
// owned by live callbacks, not those of the other snapshots of the same graph.
template<class T>
int traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    int result = 0;
    if (nb::inst_ready(self)) {
        const auto* instance = nb::inst_ptr<T>(self);
        instance->visit_functions([&](const Function& fn) {
            if (!result) result = fn.target<PythonCall>()->traverse(visit, arg);
        });
        instance->visit_constants([&](const nb::object& value) {
            if (!result) result = visit(value.ptr(), arg);
        });
    }
    return result;
}

int clear(PyObject* self) {
    if (nb::inst_ready(self)) nb::inst_destruct(self);
    return 0;
}

template<class T>
PyType_Slot gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(traverse<T>)},
    {Py_tp_clear, reinterpret_cast<void*>(clear)},
    {0, nullptr}
};

std::string callable_name(nb::handle fn) {
    if (!PyCallable_Check(fn.ptr())) throw nb::type_error("expected a callable");
    if (PyMethod_Check(fn.ptr())) fn = PyMethod_GET_FUNCTION(fn.ptr());
    if (PyType_Check(fn.ptr())) return reinterpret_cast<PyTypeObject*>(fn.ptr())->tp_name;
    // Do not run arbitrary user descriptors just to produce an explanation.
    const std::string_view type = Py_TYPE(fn.ptr())->tp_name;
    if (PyFunction_Check(fn.ptr()) || PyCFunction_Check(fn.ptr()) ||
        Py_IS_TYPE(fn.ptr(), &PyMethodDescr_Type) || type == "nanobind.nb_func" || type == "nanobind.nb_method")
        return nb::cast<std::string>(fn.attr("__name__"));
    return std::string(type);
}

void append_number(std::string& key, auto value) {
    char text[32];
    auto end = std::to_chars(text, text + sizeof(text), value).ptr;
    key.append(text, end);
    key += ',';
}

// The scheduler adds its hardware and worker key. Never inspect array contents
// or call Python protocols to classify an invocation for the timing cache.
std::string signature(Values inputs) {
    std::string key;
    auto number = [&](Py_ssize_t value) { append_number(key, value); };
    for (auto* input : inputs) {
        auto* obj = input->ptr();
        key += Py_TYPE(obj)->tp_name;
        key += ':';
        if (PyArray_Check(obj)) {
            auto* array = reinterpret_cast<PyArrayObject*>(obj);
            number(PyArray_TYPE(array));
            number(PyArray_ITEMSIZE(array));
            key += bindings::numpy_detail::descr_byteorder(PyArray_DESCR(array));
            number(PyArray_FLAGS(array) & (NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS));
            for (int i = 0; i < PyArray_NDIM(array); ++i) {
                number(PyArray_DIM(array, i));
                number(PyArray_STRIDE(array, i));
            }
        } else if (PyList_Check(obj)) number(PyList_GET_SIZE(obj));
        else if (PyTuple_Check(obj)) number(PyTuple_GET_SIZE(obj));
        else if (PyDict_Check(obj)) number(PyDict_Size(obj));
        else if (PyAnySet_Check(obj)) number(PySet_GET_SIZE(obj));
        key += ';';
    }
    return key;
}

template<bool Pure>
Node add_call(Graph& graph, nb::handle fn, const nb::args& args, const nb::kwargs& kwargs) {
    Capture capture;
    const bool dynamic = nb::isinstance<Node>(fn);
    auto name = dynamic ? std::string("__call__") : callable_name(fn);
    if (dynamic) capture.dependencies.push_back(as_node(fn));
    auto call = capture.bind(args, kwargs);
    if (!dynamic) call.target = nb::borrow(fn);
    if constexpr (Pure)
        return graph.pure(std::move(name), std::move(capture.dependencies), std::move(call), signature);
    else
        return graph.call(std::move(name), std::move(capture.dependencies), std::move(call));
}

std::optional<DType> image_type(int num) {
    switch (num) {
        case NPY_UINT8: return DType::u8;
        case NPY_FLOAT32: return DType::f32;
        case NPY_FLOAT64: return DType::f64;
        case NPY_BOOL: return DType::boolean;
        default: return {};
    }
}

constexpr std::size_t max_spatial_rank = 4;
using ArrayShape = std::array<std::size_t, max_spatial_rank + 1>; // optional trailing color axis

std::span<const std::size_t> array_shape(const bindings::array& array, ArrayShape& shape) {
    const auto rank = static_cast<std::size_t>(array.ndim());
    if (rank > shape.size()) return {};
    for (std::size_t i = 0; i < rank; ++i) {
        const auto extent = array.shape()[i];
        if (extent <= 0) return {};
        shape[i] = static_cast<std::size_t>(extent);
    }
    return {shape.data(), rank};
}

constexpr auto exact_limit = 1LL << 53;

std::optional<long long> exact_integer(PyObject* obj) {
    if (!PyLong_CheckExact(obj)) return {};
    int overflow;
    const auto value = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow) return {};
    return value;
}

// Read only built-in containers of built-in scalars. Keep integer shapes
// distinct from floating scales, even for a tuple of integral-valued floats.
bool catalog_vector(PyObject* obj, pipeline::ArrayInfo& info, std::string* key) {
    const bool tuple = PyTuple_CheckExact(obj);
    if (!tuple && !PyList_CheckExact(obj)) return false;
    const auto rank = static_cast<std::size_t>(tuple ? PyTuple_GET_SIZE(obj) : PyList_GET_SIZE(obj));
    if (!rank || rank > max_spatial_rank) return false;
    if (key) {
        *key += tuple ? 't' : 'l';
        append_number(*key, rank);
    }
    std::size_t extents[max_spatial_rank];
    double values[max_spatial_rank];
    bool shape = true, exact = true;
    for (std::size_t i = 0; i < rank; ++i) {
        auto* item = tuple ? PyTuple_GET_ITEM(obj, i) : PyList_GET_ITEM(obj, i);
        if (PyFloat_CheckExact(item)) {
            shape = false;
            values[i] = PyFloat_AS_DOUBLE(item);
            if (key) {
                *key += 'f';
                append_number(*key, std::bit_cast<std::uint64_t>(values[i]));
            }
        } else {
            const auto value = exact_integer(item);
            if (!value || *value < 0 || *value > PY_SSIZE_T_MAX) return false;
            shape &= *value != 0;
            extents[i] = static_cast<std::size_t>(*value);
            if (*value <= exact_limit) values[i] = static_cast<double>(*value);
            else exact = false;
            if (key) {
                *key += 'i';
                append_number(*key, *value);
            }
        }
    }
    if (shape) info = pipeline::ArrayInfo::shape({extents, rank});
    else if (exact) info = pipeline::ArrayInfo::values({values, rank});
    else return false;
    return true;
}

struct GuardArgument {
    // Borrowed from the accompanying PythonCall's literals tuple. No hidden
    // owning references in the guard, including in copies made by compile().
    PyObject* literal = nullptr;
    std::size_t dependency = 0;
};

// Reject rather than coerce: only the actual eager call may inspect a buffer,
// convert an array-like, issue warnings, or report an invalid input.
pipeline::ArrayInfo catalog_array(const bindings::array& array) {
    ArrayShape extents;
    const auto shape = array_shape(array, extents);
    if (shape.empty() || !bindings::is_aligned_c(array) ||
        !bindings::is_owned_contiguous_root(array) || !array.data())
        return {};
    const auto* dtype = PyArray_DESCR(array.array_ptr());
    const auto type = image_type(bindings::numpy_detail::descr_typenum(dtype));
    if (!type || bindings::numpy_detail::descr_has_fields(dtype) ||
        bindings::numpy_detail::descr_metadata(dtype) ||
        !bindings::is_native_byteorder(bindings::numpy_detail::descr_byteorder(dtype)))
        return {};
    return pipeline::ArrayInfo::array(*type, shape, array.writeable());
}

constexpr std::string_view catalog_prefix = "py:nd:";

void array_signature(const PyArrayObject* array, auto append) {
    append(PyArray_TYPE(array));
    const int rank = PyArray_NDIM(array);
    append(rank);
    for (int d = 0; d < rank; ++d) append(PyArray_DIM(array, d));
}

std::size_t signature_alignment(std::uintptr_t addresses) {
    // Record up to the widest vector, never an address or page alignment.
    return addresses ? std::size_t{1} << (std::min)(6, std::countr_zero(addresses)) : 1;
}

pipeline::GuardResult catalog_signature(InputRule rule, std::span<const GuardArgument> args, Values inputs) {
    // The scheduler scopes the guard to its captured limit. A second read of
    // the process setting could race and leave a profile without its full key.
    const bool profile = slimcv::detail::WorkerScope::constrain(2) > 1;
    // The first slot is always a dependency. For a serial image call only
    // the dispatch label is consumed; don't build a general argument frame.
    if (!profile && args.size() == 1) {
        const auto& value = *inputs[args.front().dependency];
        if (bindings::is_exact_ndarray(value)) {
            const auto info = catalog_array(nb::borrow<bindings::array>(value));
            if (!info.rank() || !pipeline::eligible(rule, {&info, 1})) return {};
            return {"ok"};
        }
    }

    std::array<pipeline::ArrayInfo, pipeline::max_catalog_arity> info{};
    std::uintptr_t addresses = 0;
    std::string key;
    if (profile) key = catalog_prefix;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        auto* obj = arg.literal ? arg.literal : inputs[arg.dependency]->ptr();
        if (bindings::is_exact_ndarray(obj)) {
            const auto array = nb::borrow<bindings::array>(obj);
            info[i] = catalog_array(array);
            if (!info[i].rank()) return {};
            if (profile) {
                addresses |= reinterpret_cast<std::uintptr_t>(array.data());
                key += info[i].writable ? 'a' : 'r';
                array_signature(array.array_ptr(), [&](auto value) { append_number(key, value); });
            }
        } else if (PyFloat_CheckExact(obj)) {
            const auto value = PyFloat_AS_DOUBLE(obj);
            // Leave finiteness to the shared guard under its saved FP environment.
            info[i] = pipeline::ArrayInfo::number(value);
            if (profile) {
                key += 'f';
                append_number(key, std::bit_cast<std::uint64_t>(value));
            }
        } else if (const auto value = exact_integer(obj)) {
            if (*value < -exact_limit || *value > exact_limit) return {};
            info[i] = pipeline::ArrayInfo::number(static_cast<double>(*value), true);
            if (profile) {
                key += 'i';
                append_number(key, *value);
            }
        } else if (!pipeline::accepts_shape(rule, i) || !catalog_vector(obj, info[i], profile ? &key : nullptr)) return {};
    }
    const std::span<const pipeline::ArrayInfo> call(info.data(), args.size());
    if (!pipeline::eligible(rule, call)) return {};
    if (!profile) return {"ok"}; // Only the empty/nonempty dispatch decision is consumed.
    return {std::move(key), pipeline::work_pixels(rule, call), signature_alignment(addresses)};
}

pipeline::CatalogGuard<nb::object> catalog_guard(InputRule rule, const PythonCall& call) {
    const auto& layout = *call.layout;
    const auto arity = layout.arguments.size();
    if (!pipeline::valid_arity(rule, arity) || !layout.positional ||
        layout.arguments.front().source != Slot::dependency)
        return {};

    // Normalize only verified keywords for the guard. The eager callable still
    // receives the original positional and keyword order, even on invalid calls.
    std::array<GuardArgument, pipeline::max_catalog_arity> args{};
    for (std::size_t i = 0; i < arity; ++i) {
        const auto slot = layout.arguments[i];
        if (slot.source == Slot::container) return {};
        auto index = i;
        if (i < layout.positional) {
            if (pipeline::option_only(rule, i)) return {};
        } else {
            auto* name = PyTuple_GET_ITEM(call.keywords.ptr(), i - layout.positional);
            if (!PyUnicode_CheckExact(name) || !PyUnicode_IS_ASCII(name)) return {};
            const std::string_view keyword(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(name)),
                                           static_cast<std::size_t>(PyUnicode_GET_LENGTH(name)));
            if (keyword.empty()) return {};
            index = layout.positional;
            while (index < arity && pipeline::option_name(rule, index) != keyword) ++index;
            if (index == arity) return {};
        }
        if (slot.source == Slot::dependency) args[index].dependency = slot.index;
        else args[index].literal = PyTuple_GET_ITEM(call.literals.ptr(), slot.index);
    }
    return [rule, args, arity](Values inputs) {
        return catalog_signature(rule, {args.data(), arity}, inputs);
    };
}

// Snapshot the native exports once, after all submodules are installed. The
// method owns the actual objects so rebinding an export cannot recycle its id.
// Pointer lookup never invokes a callback's __hash__ or __eq__.
struct CatalogCall {
    struct Builtin {
        nb::object target;
        const pipeline::CatalogEntry* entry;
    };
    std::unordered_map<PyObject*, Builtin> builtins;

    explicit CatalogCall(nb::handle module) {
        builtins.reserve(std::size(pipeline::catalog_entries));
        for (const auto& entry : pipeline::catalog_entries) {
            auto target = nb::borrow(module);
            auto path = entry.name;
            for (;;) {
                const auto dot = path.find('.');
                const auto part = path.substr(0, dot);
                target = nb::getattr(target, nb::str(part.data(), part.size()));
                if (dot == std::string_view::npos) break;
                path.remove_prefix(dot + 1);
            }
            // Aliases share one identity; the first catalog spelling is canonical.
            auto* id = target.ptr();
            builtins.try_emplace(id, Builtin{std::move(target), &entry});
        }
    }

    Node operator()(Graph& graph, nb::handle fn, const nb::args& args, const nb::kwargs& kwargs) const {
        const auto found = builtins.find(fn.ptr());
        if (found == builtins.end()) return add_call<false>(graph, fn, args, kwargs);

        const auto& [target, entry] = found->second;
        Capture capture;
        auto call = capture.bind(args, kwargs);
        call.target = target;
        const auto arity = call.layout->arguments.size();
        auto guard = catalog_guard(entry->rule, call);
        return graph.catalog(*entry, std::move(capture.dependencies), std::move(call), std::move(guard), arity);
    }
};

Node add_variants(Graph& graph, nb::handle alternatives, const nb::args& args, const nb::kwargs& kwargs) {
    auto targets = bindings::snapshot_sequence_tuple(alternatives, "expected an iterable of callables");
    Capture capture;
    auto call = capture.bind(args, kwargs);
    std::string name;
    std::vector<Function> choices;
    choices.reserve(targets.size());
    for (auto fn : targets) {
        if (!name.empty()) name += '|';
        name += callable_name(fn);
        call.target = nb::borrow(fn);
        choices.emplace_back(call);
    }
    return graph.variants(std::move(name), std::move(capture.dependencies), std::move(choices), signature);
}

Node constant(Graph& graph, nb::handle value) {
    auto* obj = value.ptr();
    if (!value.is_none() && !PyBool_Check(obj) && !PyLong_CheckExact(obj) && !PyFloat_CheckExact(obj) &&
        !PyComplex_CheckExact(obj) && !PyUnicode_CheckExact(obj) && !PyBytes_CheckExact(obj))
        throw nb::type_error("pipeline constant must be None or a built-in bool, int, float, complex, str or bytes");
    return graph.constant(nb::borrow(value));
}

bindings::dtype numpy_type(DType type) {
    switch (type) {
        case DType::u8: return bindings::dtype::of<std::uint8_t>();
        case DType::f32: return bindings::dtype::of<float>();
        case DType::f64: return bindings::dtype::of<double>();
        case DType::boolean: return bindings::dtype::of<bool>();
    }
    throw nb::type_error("unsupported pipeline output dtype");
}

// A strong ndarray reference pins NumPy-owned storage. For external mutable
// exporters (e.g. a bytearray used by np.ndarray), keep the GIL as well so
// their storage cannot be resized or closed while native workers borrow it.
bool pinned_storage(const bindings::array& array) {
    auto* base = PyArray_BASE(array.array_ptr());
    return !base || PyBytes_CheckExact(base) ||
           (PyArray_Check(base) && PyArray_CHKFLAGS(reinterpret_cast<PyArrayObject*>(base), NPY_ARRAY_OWNDATA));
}

constexpr bindings::ViewRequirements input_requirements{.match_strides = true, .match_data = true};
constexpr bindings::ViewRequirements output_requirements{.writeable = true, .match_strides = true, .match_data = true};

std::span<const std::size_t> image_shape(const bindings::array& input, ArrayShape& extents, bool rgb) {
    auto spatial = array_shape(input, extents);
    if (rgb) {
        if (spatial.size() < 2 || spatial.back() != 3)
            throw nb::value_error("rgb2gray requires 1 to 4 nonempty spatial dimensions and a final axis of length 3");
        spatial = spatial.first(spatial.size() - 1);
    } else if (spatial.empty() || spatial.size() > max_spatial_rank) {
        throw nb::value_error("pipeline image must have 1 to 4 nonempty spatial dimensions");
    }
    return spatial;
}

DeviceImage upload_image(nb::handle value, bool rgb) {
    if (!PyArray_Check(value.ptr())) throw nb::type_error("device image must be a NumPy array");
    const auto input = nb::borrow<bindings::array>(value);
    ArrayShape extents;
    const auto spatial = image_shape(input, extents, rgb);
    const auto dtype = input.dtype();
    const auto type = image_type(dtype.num());
    if (!type || dtype.has_fields() || bindings::has_metadata(dtype))
        throw nb::type_error("device image requires uint8, float32, float64 or bool without dtype metadata");
    const bindings::ValidatedView source(input, dtype,
        "upload requires an aligned native C-contiguous NumPy array", input_requirements);
    source.validate();
    const auto view = pipeline::View::from_shape(input.data(), spatial, *type, rgb ? 3 : 1);
    bindings::optional_gil_release release(pinned_storage(input));
    return DeviceImage::upload(view);
}

slimcv::DihedralOp device_orientation(int tag) {
    if (tag < 1 || tag > 8) throw nb::value_error("EXIF orientation must be in 1..8");
    return static_cast<slimcv::DihedralOp>(tag);
}

struct DeviceShape {
    Py_ssize_t dims[max_spatial_rank+1];
    int rank;

    explicit DeviceShape(pipeline::View view) : rank(static_cast<int>(view.rank())) {
        const auto shape = view.shape();
        for (int d = 0; d < rank; ++d) dims[d] = static_cast<Py_ssize_t>(shape[d]);
        if (view.channels == 3) dims[rank++] = 3;
    }
};

enum class ImageUse { single, batch, direct };

bindings::array image_input(nb::handle value, std::span<const Transform> ops, ImageUse use, pipeline::View& view) {
    if (!PyArray_Check(value.ptr())) throw nb::type_error("pipeline image must be a NumPy array");
    auto input = nb::borrow<bindings::array>(value);
    ArrayShape extents;
    const bool rgb = !ops.empty() && ops.front().op == Op::rgb2gray;
    const auto spatial = image_shape(input, extents, rgb);
    const auto dtype = input.dtype();
    const auto type = image_type(dtype.num());
    if (!type) throw nb::type_error("pipeline image dtype must be uint8, float32, float64 or bool");
    bindings::check_array_storage_with_buffers(input);
    const bool native = bindings::is_native_byteorder(dtype);
    const bool convert = !native || !bindings::is_aligned_c(input);
    if (convert && use == ImageUse::direct)
        throw nb::value_error("run_into requires an aligned native C-contiguous input");
    const std::size_t channels = rgb ? 3 : 1;
    // A dense signal or plane already has the engine's height/width layout.
    // output_spec checks its size before allocation; no flattening is needed.
    if (!convert && use == ImageUse::single && spatial.size() <= 2)
        view = {nullptr, spatial.size() == 1 ? 1 : spatial.front(), spatial.back(), channels, *type, spatial.size()};
    else
        view = pipeline::View::from_shape(nullptr, spatial, *type, channels);
    if (convert) {
        // A layout-preserving CPU expression can read the original strides.
        // Batches may share a conversion; CUDA consumes contiguous buffers.
        if (use == ImageUse::single && native && bindings::is_aligned(input) &&
            bindings::is_exact_ndarray(input) && !dtype.has_fields() && !bindings::has_metadata(dtype) &&
            std::none_of(ops.begin(), ops.end(), [](const Transform& t) { return t.op == Op::binary_pointwise; }) &&
            ImageEngine::can_run_inplace(view, ops) && !ImageEngine::cuda_requested())
            return input;
        auto* raw = PyArray_FROM_OTF(input.ptr(), dtype.num(), NPY_ARRAY_CARRAY_RO | NPY_ARRAY_ENSUREARRAY);
        if (!raw) throw nb::python_error();
        input = nb::steal<bindings::array>(raw);
    }
    view.data = input.data();
    return input;
}

bindings::array image_output(const Py_ssize_t* shape, const pipeline::View& spec) {
    // Only rgb2gray consumes a trailing axis. All extents are positive, so
    // NumPy's default C strides match without building an explicit stride array.
    return bindings::empty_array(numpy_type(spec.dtype), shape, nullptr, static_cast<int>(spec.rank()));
}

// image_input already bounded this exact, native C root. Snapshot only the
// active axes (including RGB and arbitrary singleton strides). If allocation
// leaves the owner, address, element size and shape unchanged, the same bounds
// proof still applies. Borrow the actual data only after this check.
bindings::array owned_image_output(const bindings::array& input, const bindings::dtype& dtype,
                                   const pipeline::View& spec) {
    const auto rank = input.ndim();
    const auto address = reinterpret_cast<std::uintptr_t>(input.data());
    const auto bytes = dtype.itemsize();
    Py_ssize_t shape[max_spatial_rank + 1], strides[max_spatial_rank + 1];
    for (Py_ssize_t i = 0; i < rank; ++i) {
        shape[i] = input.shape(i);
        strides[i] = input.strides(i);
    }
    auto output = image_output(shape, spec);
    const auto current = input.dtype();
    if (!bindings::is_exact_ndarray(input) || !bindings::is_aligned_c(input) ||
        !bindings::array_storage_detail::is_owned_contiguous(input.array_ptr()) ||
        reinterpret_cast<std::uintptr_t>(input.data()) != address ||
        current.itemsize() != bytes || !bindings::is_native_byteorder(current.byteorder()) ||
        (!current.is(dtype) && (current.kind() != dtype.kind() || !current.equal(dtype))) ||
        !bindings::shapes_equal(input, shape, rank) ||
        !std::equal(strides, strides + rank, input.strides()))
        throw nb::value_error("pipeline input changed during allocation");
    return output;
}

void* image_destination(const bindings::array& output) {
    // The native dtype is fixed by allocation or checked by run_into. A
    // writable C root needs only a bounds check, not a snapshot of itself.
    if (!bindings::is_aligned_c(output) || !output.writeable() || !bindings::is_owned_contiguous_root(output)) {
        const bindings::ValidatedView destination(output, output.dtype(), "invalid pipeline output storage", output_requirements);
        destination.validate();
    }
    return output.mutable_data();
}

bindings::array download_image(const DeviceImage& image) {
    const auto view = image.layout();
    const DeviceShape shape(view);
    auto output = bindings::empty_array(numpy_type(view.dtype), shape.dims, nullptr, shape.rank);
    auto* dest = static_cast<std::byte*>(image_destination(output));
    const auto bytes = static_cast<std::size_t>(output.nbytes());
    {
        bindings::optional_gil_release release(pinned_storage(output));
        image.download_into({dest, bytes});
    }
    return output;
}

bool release_image_gil(const pipeline::View& view, const bindings::array& input, const bindings::array& output) {
    return view.height * view.width >= 4096 && pinned_storage(input) && pinned_storage(output);
}

nb::object run_images(const nb::object& value, std::span<const Transform> ops, ImageEngine& engine) {
    pipeline::View view;
    const auto input = image_input(value, ops, ImageUse::single, view);
    const bool strided = !bindings::is_c_contiguous(input);
    const auto dtype = input.dtype();
    const auto spec = strided ? view : ImageEngine::output_spec(view, ops);
    std::optional<bindings::ValidatedView> source;
    bindings::array output;
    if (!strided && input.is(value) && bindings::is_exact_ndarray(input) &&
        bindings::array_storage_detail::is_owned_contiguous(input.array_ptr()) &&
        !dtype.has_fields() && !bindings::has_metadata(dtype)) {
        output = owned_image_output(input, dtype, spec);
    } else {
        auto requirements = input_requirements;
        requirements.require_c_style = !strided;
        source.emplace(input, dtype, "pipeline input changed during allocation", requirements);
        output = image_output(source->shape_data(), spec);
        source->validate();
    }
    auto* dest = image_destination(output);
    if (strided && bindings::spans_overlap(input, output))
        throw nb::value_error("image output must not overlap the input");
    view.data = input.data();
    const auto* strides = strided ? source->strides_data() : nullptr;
    {
        bindings::optional_gil_release release(release_image_gil(view, input, output));
        if (strides) pipeline::DenseUnary::run_strided(engine, view, ops, strides, dest);
        else engine.run_into(view, ops, dest);
    }
    return output;
}

std::vector<nb::object> run_image_batch(Values sources, const pipeline::ImageBatch& batch) {
    // Let the regular caller-thread path handle subclasses and invalid values
    // in program order. Never move Python conversion or allocation to workers.
    if (!std::ranges::all_of(sources, [](auto* x) { return bindings::is_exact_ndarray(*x); })) return {};
    std::vector<pipeline::View> inputs(sources.size());
    std::vector<void*> destinations(batch.size());
    std::vector<std::optional<bindings::ValidatedView>> owners(sources.size() + batch.size());
    // RGB and spatial consumers have separate source slots but can share
    // the same contiguous conversion. Native contiguous inputs need no map.
    std::optional<std::unordered_map<PyObject*, bindings::array>> converted;
    std::vector<nb::object> results;
    results.reserve(batch.size());
    bool pinned = true, large = false;
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const auto index = batch.source_index(i);
        const auto ops = batch.ops(i);
        auto& source = owners[index];
        auto& view = inputs[index];
        if (!source) {
            nb::handle value = *sources[index];
            if (converted) {
                const auto saved = converted->find(value.ptr());
                if (saved != converted->end()) value = saved->second;
            }
            auto input = image_input(value, ops, ImageUse::batch, view);
            if (sources.size() > 1 && !input.is(value)) {
                if (!converted) converted.emplace();
                converted->emplace(value.ptr(), input);
            }
            source.emplace(input, input.dtype(), "pipeline input changed during allocation", input_requirements);
            pinned &= pinned_storage(input);
            large |= view.height * view.width >= 4096;
        }
        auto output = image_output(source->shape_data(), ImageEngine::output_spec(view, ops));
        owners[sources.size() + i].emplace(output, output.dtype(), "invalid pipeline output storage", output_requirements);
        destinations[i] = output.mutable_data();
        results.push_back(std::move(output));
    }
    // Any allocation above could have run GC. Verify all snapshots together
    // before publishing pointers, with their NumPy owners live until the join.
    for (const auto& owner : owners) owner->validate();
    {
        bindings::optional_gil_release release(pinned && large);
        batch.run_into(inputs, destinations);
    }
    return results;
}

// Plan's read-only @dtypes tuple owns these native, metadata-free descriptors.
// Descriptor identity proves size and byte order without a per-call dtype lookup.
struct DenseFormat {
    PyArray_Descr *input, *output;
    DType type;
    std::uint8_t item, output_item;

    DenseFormat(const bindings::dtype& dtype, DType type)
        : input(dtype.descr()), output(input), type(type),
          item(static_cast<std::uint8_t>(dtype.itemsize())), output_item(item) {}

    void produce(const DenseFormat& target) {
        output = target.input;
        output_item = target.item;
    }
};

struct DenseTypes {
    DenseFormat f32, f64, u8, boolean;
};

// Only image_chain() proves there are no other effects, inputs or outputs.
// Its immutable program owns the op and engine across moves of the Python plan.
// Bind the legal input/output pairs once; shape, storage and Gaussian parameter
// validation still belong to the invocation.
struct BoundPlan {
    Plan program;
    const Transform* op = nullptr;
    ImageEngine* engine = nullptr;
    DenseTypes formats;
    std::vector<std::vector<std::size_t>> aux_shapes;

    BoundPlan(Plan plan, const DenseTypes& types) : program(std::move(plan)), formats(types) {
        program.visit_transform_metadata([&](const Transform& t, const nb::object& meta) {
            if ((t.op == Op::remap || t.op == Op::binary_pointwise) && PyTuple_CheckExact(meta.ptr()) &&
                PyTuple_GET_SIZE(meta.ptr()) >= 1) {
                auto* first = PyTuple_GET_ITEM(meta.ptr(), 0);
                if (PyArray_Check(first)) {
                    const auto arr = nb::borrow<bindings::array>(first);
                    ArrayShape ext;
                    const auto s = array_shape(arr, ext);
                    if (!s.empty()) aux_shapes.emplace_back(s.begin(), s.end());
                }
            }
        });
        const auto chain = program.image_chain();
        if (chain.size() != 1) return;
        auto& [f32, f64, u8, boolean] = formats;
        switch (chain.front().op) {
        case Op::gaussian: case Op::sobel: case Op::prewitt: case Op::scharr: case Op::rgb2gray:
            u8.produce(f64);
            break;
        case Op::cast_f32: f64.produce(f32); u8.produce(f32); break;
        case Op::cast_f64: f32.produce(f64); u8.produce(f64); break;
        case Op::greater: f32.produce(boolean); f64.produce(boolean); u8.produce(boolean); break;
        case Op::scale: case Op::add: case Op::clamp: u8.input = nullptr; break;
        case Op::invert: break;
        default: return;
        }
        if (chain.front().op != Op::invert) boolean.input = nullptr;
        op = chain.data();
        engine = &program.image_engine();
    }

    void visit_functions(auto&& visit) const { program.visit_functions(visit); }
    void visit_constants(auto&& visit) const { program.visit_constants(visit); }
};

NB_INLINE bool dense_owner(const PyArrayObject* a, int flags = NPY_ARRAY_CARRAY_RO) {
    return PyArray_CHKFLAGS(a, NPY_ARRAY_OWNDATA | flags) && !PyArray_BASE(a);
}

// Counts are bounded by the small-image cutoff, including RGB channels.
NB_INLINE bool dense_range(std::uintptr_t address, std::size_t item, std::size_t bytes) {
    return address && !(address & (item - 1)) && bytes <= UINTPTR_MAX - address;
}

// A callback may have installed a distinct but equivalent native descriptor.
bool equivalent_dense_dtype(const PyArrayObject* a, const DenseFormat& format) {
    return PyArray_TYPE(a) == bindings::numpy_detail::descr_typenum(format.input) &&
           PyArray_ISNOTSWAPPED(a) && PyArray_ITEMSIZE(a) == format.item &&
           PyArray_EquivTypes(PyArray_DESCR(a), format.input);
}

// Copy just the spatial axes for NumPy. Snapshot every stride, including
// arbitrary singleton strides, and check the optional color axis separately.
template<int Rank>
NB_INLINE bindings::array dense_output(PyArrayObject* input, const DenseFormat& format,
                                       bool rgb, std::uintptr_t address) {
    npy_intp shape[Rank], strides[Rank];
    std::copy_n(PyArray_DIMS(input), Rank, shape);
    std::copy_n(PyArray_STRIDES(input), Rank, strides);
    const auto channel_stride = rgb ? PyArray_STRIDE(input, Rank) : 0;
    Py_INCREF(format.output); // NewFromDescr steals this reference, including on failure.
    auto output = nb::steal<bindings::array>(PyArray_NewFromDescr(
        &PyArray_Type, format.output, Rank, shape, nullptr, nullptr, 0, nullptr));
    if (!output) throw nb::python_error();

    // Unchanged address, element size and layout preserve the bounds proof.
    if (!PyArray_CheckExact(input) || !dense_owner(input) ||
        reinterpret_cast<std::uintptr_t>(PyArray_DATA(input)) != address ||
        (PyArray_DESCR(input) != format.input && !equivalent_dense_dtype(input, format)) ||
        PyArray_NDIM(input) != Rank + int(rgb) ||
        !std::equal(shape, shape + Rank, PyArray_DIMS(input)) ||
        !std::equal(strides, strides + Rank, PyArray_STRIDES(input)) ||
        (rgb && (PyArray_DIM(input, Rank) != 3 || PyArray_STRIDE(input, Rank) != channel_stride))) [[unlikely]]
        throw nb::value_error("pipeline input changed during allocation");
    return output;
}

// Keep the GIL and leave all conversions, aliases and unusual owners to the
// general adapter. Return a new reference on success, null only on a guard miss.
NB_INLINE PyObject* dense_unary(const BoundPlan& plan, nb::handle value, nb::handle out = {}) {
    if (!bindings::is_exact_ndarray(value)) return {};
    auto* input = reinterpret_cast<PyArrayObject*>(value.ptr());
    if (!dense_owner(input)) return {};
    const auto& op = *plan.op;
    const bool rgb = op.op == Op::rgb2gray;
    const int ndim = PyArray_NDIM(input), rank = ndim - int(rgb);
    if (rank < 1 || rank > 2 || (rgb && PyArray_DIM(input, rank) != 3)) return {};
    const auto h = static_cast<std::size_t>(rank == 2 ? PyArray_DIM(input, 0) : 1);
    const auto w = static_cast<std::size_t>(PyArray_DIM(input, rank - 1));
    if (!h || !w || h >= 4096 || w >= 4096 || h * w >= 4096) return {};

    const auto& types = plan.formats;
    auto* dtype = PyArray_DESCR(input);
    const DenseFormat* format;
    if (dtype == types.f32.input) format = &types.f32;
    else if (dtype == types.f64.input) format = &types.f64;
    else if (dtype == types.u8.input) format = &types.u8;
    else if (dtype == types.boolean.input) format = &types.boolean;
    else return {};
    const std::size_t channels = rgb ? 3 : 1;
    const auto pixels = h * w;
    const auto bytes = pixels * channels * format->item;
    const auto address = reinterpret_cast<std::uintptr_t>(PyArray_DATA(input));
    if (!dense_range(address, format->item, bytes)) return {};
    if (op.op == Op::gaussian) {
        if (op.precision == GaussianPrecision::fast && (rank != 2 || format->type != DType::f32)) return {};
        slimcv::detail::image_gaussian_radius(op.parameter, op.border, op.truncate);
    }

    if (out) {
        if (!bindings::is_exact_ndarray(out) || out.is(value)) return {};
        auto* target = reinterpret_cast<PyArrayObject*>(out.ptr());
        if (PyArray_NDIM(target) != rank || PyArray_DIM(target, 0) != PyArray_DIM(input, 0) ||
            (rank == 2 && PyArray_DIM(target, 1) != PyArray_DIM(input, 1))) return {};
    }
    auto output = out ? nb::borrow<bindings::array>(out)
                : rank == 2 ? dense_output<2>(input, *format, rgb, address)
                            : dense_output<1>(input, *format, rgb, address);

    const auto written = pixels * format->output_item;
    auto* dest = output.mutable_data();
    const auto dst = reinterpret_cast<std::uintptr_t>(dest);
    const auto overlaps = [&](std::uintptr_t src, std::size_t size) {
        return dst - src < size || src - dst < written;
    };
    if (!dense_owner(output.array_ptr(), NPY_ARRAY_CARRAY) || PyArray_DESCR(output.array_ptr()) != format->output ||
        !dense_range(dst, format->output_item, written) || overlaps(address, bytes) ||
        overlaps(reinterpret_cast<std::uintptr_t>(&op), sizeof(op))) [[unlikely]] {
        if (out) return {};
        // A nonstandard allocator must not trigger a second allocation.
        plan.engine->run_into({PyArray_DATA(input), h, w, channels, format->type, static_cast<std::size_t>(rank)},
                              {&op, 1}, image_destination(output));
    } else if (rank == 2 && (rgb || op.op == Op::invert) && format->type != DType::boolean) {
        pipeline::DenseUnary::run_plane(*plan.engine, op, format->type, h, w, PyArray_DATA(input), dest);
    } else {
        pipeline::DenseUnary::run(*plan.engine,
            {PyArray_DATA(input), h, w, channels, format->type, static_cast<std::size_t>(rank)}, op, dest);
    }
    return output.release().ptr();
}

void check_aux_shapes(const std::vector<std::vector<std::size_t>>& aux_shapes, nb::handle value, bool rgb) {
    if (aux_shapes.empty() || !PyArray_Check(value.ptr())) return;
    const auto input = nb::borrow<bindings::array>(value);
    ArrayShape extents;
    const auto spatial = image_shape(input, extents, rgb);
    for (const auto& expected : aux_shapes) {
        if (spatial.size() != expected.size() || !std::equal(spatial.begin(), spatial.end(), expected.begin()))
            throw nb::value_error("auxiliary array shape must match image spatial shape");
    }
}

nb::object run_into_one(const BoundPlan& bound, nb::handle out, nb::handle value) {
    const auto& plan = bound.program;
    const auto ops = plan.image_input_ops();
    if (ops.empty() || !value)
        throw nb::value_error("run_into requires one input and a single image transform chain");
    check_aux_shapes(bound.aux_shapes, value, ops.front().op == Op::rgb2gray);
    if (bound.op)
        if (auto* result = dense_unary(bound, value, out)) return nb::steal(result);

    // Direct inputs never convert. Layout inference and NumPy metadata reads
    // neither allocate Python objects nor call Python, so the validated input
    // can be used directly under the GIL without a second storage walk.
    pipeline::View view;
    const auto input = image_input(value, ops, ImageUse::direct, view);
    const auto spec = plan.image_output_spec(view);
    if (!PyArray_Check(out.ptr())) throw nb::type_error("run_into out must be a NumPy array");
    auto output = nb::borrow<bindings::array>(out);
    if (!bindings::shapes_equal(output, input.shape(), static_cast<int>(spec.rank())))
        throw nb::value_error("run_into out has unexpected shape");
    const auto dtype = output.dtype();
    if (image_type(dtype.num()) != spec.dtype || !bindings::is_native_byteorder(dtype))
        throw nb::type_error("run_into out has unexpected dtype or byte order");
    if (!bindings::is_aligned_c(output))
        throw nb::value_error("run_into requires an aligned C-contiguous out");
    if (view.data == output.data() && (!input.writeable() || input.ndim() != output.ndim() || view.dtype != spec.dtype))
        throw nb::value_error("in-place execution requires matching writable arrays");
    auto* dest = image_destination(output);
    {
        bindings::optional_gil_release release(release_image_gil(view, input, output));
        plan.run_image_into(view, dest);
    }
    return output;
}

nb::object run_device(const BoundPlan& bound, const DeviceImage& image) {
    if (const auto ops = bound.program.image_chain(); !ops.empty()) {
        const auto run = [&] {
            nb::gil_scoped_release release;
            return image.run(ops);
        };
        return nb::cast(run());
    }

    const auto chains = bound.program.image_chains();
    struct DeviceSlot {
        std::optional<DeviceImage> image;
        nb::object wrapper;
    };
    std::vector<DeviceSlot> slots(chains.slot_count());
    {
        nb::gil_scoped_release release;
        chains.visit([&](std::size_t from, std::size_t to, std::span<const Transform> ops) {
            const auto& source = from ? *slots[from].image : image;
            slots[to].image.emplace(ops.empty() ? source : source.run(ops));
        }, [&](std::size_t slot) { slots[slot].image.reset(); });
    }
    // Publish only completed outputs, preserving identity for repeated roots.
    auto results = bindings::sized_tuple(static_cast<Py_ssize_t>(chains.size()));
    for (std::size_t i = 0; i < chains.size(); ++i) {
        auto& slot = slots[chains.output_slot(i)];
        if (!slot.wrapper) slot.wrapper = nb::cast(std::move(*slot.image));
        bindings::tuple_set_item(results, static_cast<Py_ssize_t>(i), slot.wrapper);
    }
    return results;
}

BoundPlan compile(const Graph& graph, const nb::args& outputs, const DenseTypes& types) {
    std::vector<Node> nodes;
    nodes.reserve(outputs.size());
    for (auto output : outputs) nodes.push_back(as_node(output));
    return {graph.compile(std::move(nodes)), types};
}

nb::object collect(std::vector<nb::object> outputs) {
    if (outputs.size() == 1) return std::move(outputs.front());
    return take_tuple(outputs);
}

constexpr auto direct_catalog = [](const pipeline::CatalogEntry& entry, const nb::object& input, auto accept)
    -> std::optional<nb::object> {
    // CatalogCall assigned this index by callable identity, not by Python name.
    constexpr const auto& mean = *std::ranges::find(pipeline::catalog_entries,
        std::string_view("filters.threshold_mean"), &pipeline::CatalogEntry::name);
    static_assert(mean.rule == InputRule::bytes);
    if (entry.index != mean.index || !bindings::is_exact_ndarray(input)) return {};

    const auto* raw = reinterpret_cast<const PyArrayObject*>(input.ptr());
    const auto rank = PyArray_NDIM(raw);
    const auto* base = PyArray_BASE(raw);
    const auto* dtype = PyArray_DESCR(raw);
    if (rank <= 0 || rank > static_cast<int>(max_spatial_rank) ||
        !PyArray_CHKFLAGS(raw, NPY_ARRAY_CARRAY_RO | NPY_ARRAY_OWNDATA) || (base && base != Py_None) ||
        PyArray_TYPE(raw) != NPY_UINT8 || bindings::numpy_detail::descr_elsize(dtype) != 1 ||
        bindings::numpy_detail::descr_has_fields(dtype) || bindings::numpy_detail::descr_metadata(dtype) ||
        !bindings::is_native_byteorder(bindings::numpy_detail::descr_byteorder(dtype))) return {};

    // For a byte owner the checked shape product is also its storage size.
    // The input reference pins the owner; no Python calls precede the read.
    const auto* dims = PyArray_DIMS(raw);
    auto count = dims[0];
    if (count <= 0) return {};
    for (int axis = 1; axis < rank; ++axis) {
        const auto extent = dims[axis];
        if (extent <= 0 || count > PY_SSIZE_T_MAX / extent) return {};
        count *= extent;
    }
    const auto* data = static_cast<const std::uint8_t*>(PyArray_DATA(raw));
    if (!data || std::uintptr_t(count) > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(data)) return {};
    const auto pixels = static_cast<std::size_t>(count);
    // Type, rank and extents are all nonnegative and fit size_t. Include a
    // comma after each field, just as for the general catalog signature.
    constexpr auto field = std::numeric_limits<std::size_t>::digits10 + 2;
    char key[catalog_prefix.size() + 1 + (2 + max_spatial_rank)*field];
    return accept([&] {
        auto* end = std::copy(catalog_prefix.begin(), catalog_prefix.end(), key);
        *end++ = PyArray_ISWRITEABLE(raw) ? 'a' : 'r';
        array_signature(raw, [&](auto value) {
            end = std::to_chars(end, std::end(key), value).ptr;
            *end++ = ',';
        });
        struct Guard { std::string_view key; std::size_t pixels, alignment; };
        return Guard{{key, static_cast<std::size_t>(end-key)}, pixels,
                     signature_alignment(reinterpret_cast<std::uintptr_t>(data))};
    }, [&](int workers) {
        return bindings::integer_threshold_mean(data, pixels, pixels < slimcv::detail::parallel_min ? 1 : workers);
    });
};

using pipeline::scheduler::SingleInput;

// Leave argument ownership and result collection off the allocating image path.
PyObject* run_values(const BoundPlan& bound, PyObject* const* args, std::size_t count) {
    const auto& plan = bound.program;
    if (!bound.aux_shapes.empty() && count >= 1 && PyArray_Check(args[0])) {
        const auto ops = plan.image_input_ops();
        const bool rgb = !ops.empty() && ops.front().op == Op::rgb2gray;
        check_aux_shapes(bound.aux_shapes, args[0], rgb);
    }
    if (count == 1) {
        const auto input = nb::borrow(args[0]);
        if (auto result = SingleInput::try_catalog(plan, input, direct_catalog))
            return result->release().ptr();
        return SingleInput::run(plan, input, collect).release().ptr();
    }
    std::vector<nb::object> inputs;
    inputs.reserve(count);
    for (std::size_t i = 0; i < count; ++i) inputs.push_back(nb::borrow(args[i]));
    return collect(plan.run(inputs)).release().ptr();
}

// A native method descriptor supplies the defining type and validates unbound
// calls without consulting __class__. Only a guard miss may fall through: an
// allocation or execution error must never cause a second invocation.
PyObject* run_fastcall(PyObject* self, PyTypeObject* cls, PyObject* const* args,
                       std::size_t count, PyObject* keywords) {
    try {
        if (!Py_IS_TYPE(self, cls) || !nb::inst_ready(self))
            throw nb::type_error("run requires an initialized Plan");
        if (keywords && PyTuple_GET_SIZE(keywords))
            throw nb::type_error("Plan.run accepts only positional inputs");
        const auto& bound = *nb::inst_ptr<BoundPlan>(self);
        if (count == 1 && bound.op)
            if (auto* result = dense_unary(bound, args[0])) return result;
        return run_values(bound, args, count);
    } catch (nb::python_error& e) {
        e.restore();
    } catch (const nb::builtin_exception& e) {
        PyErr_SetString(e.type() == nb::exception_type::type_error ? PyExc_TypeError : PyExc_ValueError, e.what());
    } catch (const std::invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::length_error& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::overflow_error& e) {
        PyErr_SetString(PyExc_OverflowError, e.what());
    } catch (const std::bad_alloc& e) {
        PyErr_SetString(PyExc_MemoryError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
    return nullptr;
}

slimcv::Border parse_border(const std::string& mode) {
    if (mode == "nearest") return slimcv::Border::nearest;
    if (mode == "reflect") return slimcv::Border::reflect;
    throw nb::value_error("supported modes are nearest and reflect");
}

BinaryOp parse_binary_op(const std::string& op) {
    if (op == "sub") return BinaryOp::sub;
    if (op == "mul") return BinaryOp::mul;
    if (op == "div") return BinaryOp::div;
    if (op == "min") return BinaryOp::min;
    if (op == "max") return BinaryOp::max;
    throw nb::value_error("binary_pointwise op must be sub, mul, div, min or max");
}

struct PreparedAux {
    bindings::array array;
    DType dtype;
    std::vector<std::size_t> shape;
};

PreparedAux prepare_aux_array(nb::handle obj, bool coords_only) {
    auto arr = bindings::as_array(obj);
    bindings::check_array_storage_with_buffers(arr);
    ArrayShape ext;
    auto shape_span = array_shape(arr, ext);
    if (shape_span.empty() || shape_span.size() > max_spatial_rank)
        throw nb::value_error("auxiliary array must have 1 to 4 nonempty spatial dimensions");
    if (coords_only && shape_span.size() != 2)
        throw nb::value_error("remap coordinate maps must be 2D");
    auto dtype = arr.dtype();
    auto type = image_type(dtype.num());
    if (!type || dtype.has_fields() || bindings::has_metadata(dtype))
        throw nb::type_error("auxiliary array must have uint8, float32, float64 or bool dtype without metadata");
    if (coords_only && *type != DType::f32 && *type != DType::f64)
        throw nb::type_error("remap coordinate maps must have float32 or float64 dtype");
    if (!bindings::is_native_byteorder(dtype) || !bindings::is_aligned_c(arr)) {
        auto* raw = PyArray_FROM_OTF(arr.ptr(), dtype.num(), NPY_ARRAY_CARRAY_RO | NPY_ARRAY_ENSUREARRAY);
        if (!raw) throw nb::python_error();
        arr = nb::steal<bindings::array>(raw);
    }
    return {arr, *type, std::vector<std::size_t>(shape_span.begin(), shape_span.end())};
}

struct PyPipelineStep {
    Transform transform{};
    nb::object owner_a;
    nb::object owner_b;
    std::vector<std::size_t> aux_shape;

    void visit_constants(auto&& visit) const {
        if (owner_a) visit(owner_a);
        if (owner_b) visit(owner_b);
    }
    void visit_functions(auto&&) const {}
};

PyPipelineStep make_box_step(double radius, const std::string& mode) {
    return {Transform{Op::box_filter, radius, parse_border(mode)}, {}, {}, {}};
}

PyPipelineStep make_iir_gaussian_step(double sigma, const std::string& mode) {
    return {Transform{Op::iir_gaussian, sigma, parse_border(mode)}, {}, {}, {}};
}

PyPipelineStep make_remap_step(nb::handle map_y, nb::handle map_x, int order,
                               const std::string& mode, double cval) {
    auto my = prepare_aux_array(map_y, true);
    auto mx = prepare_aux_array(map_x, true);
    if (my.shape != mx.shape)
        throw nb::value_error("remap map_y and map_x must have identical shapes");
    if (my.dtype != mx.dtype) {
        if (my.dtype == DType::f32) {
            auto* raw = PyArray_FROM_OTF(my.array.ptr(), NPY_FLOAT64, NPY_ARRAY_CARRAY_RO | NPY_ARRAY_ENSUREARRAY);
            if (!raw) throw nb::python_error();
            my.array = nb::steal<bindings::array>(raw);
            my.dtype = DType::f64;
        } else {
            auto* raw = PyArray_FROM_OTF(mx.array.ptr(), NPY_FLOAT64, NPY_ARRAY_CARRAY_RO | NPY_ARRAY_ENSUREARRAY);
            if (!raw) throw nb::python_error();
            mx.array = nb::steal<bindings::array>(raw);
            mx.dtype = DType::f64;
        }
    }
    Transform t{Op::remap, 0.0, parse_border(mode), 4.0, GaussianPrecision::precise,
                BinaryOp::sub, my.array.data(), mx.array.data(), my.dtype, order, cval};
    return {t, my.array, mx.array, std::move(my.shape)};
}

PyPipelineStep make_parabolic_step(double scale, bool lower) {
    Transform t{Op::parabolic_envelope, scale, slimcv::Border::nearest, 4.0, GaussianPrecision::precise,
                BinaryOp::sub, nullptr, nullptr, DType::f64, lower ? 1 : 0, 0.0};
    return {t, {}, {}, {}};
}

PyPipelineStep make_integral_step() {
    return {Transform{Op::integral}, {}, {}, {}};
}

PyPipelineStep make_binary_step(nb::handle other, const std::string& op) {
    auto aux = prepare_aux_array(other, false);
    Transform t{Op::binary_pointwise, 0.0, slimcv::Border::nearest, 4.0, GaussianPrecision::precise,
                parse_binary_op(op), aux.array.data(), nullptr, aux.dtype, 1, 0.0};
    return {t, aux.array, {}, std::move(aux.shape)};
}

PyPipelineStep parse_dict_step(const nb::dict& d) {
    if (!d.contains("op")) throw nb::value_error("pipeline step dict must contain 'op'");
    const std::string name = nb::cast<std::string>(d["op"]);
    auto get_double = [&](const char* k, double def) {
        return d.contains(k) ? nb::cast<double>(d[k]) : def;
    };
    auto get_str = [&](const char* k, const char* def) {
        return d.contains(k) ? nb::cast<std::string>(d[k]) : std::string(def);
    };
    if (name == "rgb2gray") return {Transform{Op::rgb2gray}, {}, {}, {}};
    if (name == "gaussian") {
        const auto prec = get_str("precision", "precise");
        GaussianPrecision gp = prec == "fast" ? GaussianPrecision::fast :
            prec == "precise" ? GaussianPrecision::precise : throw nb::value_error("invalid precision");
        return {Transform{Op::gaussian, get_double("sigma", 1.0), parse_border(get_str("mode", "nearest")),
                          get_double("truncate", 4.0), gp}, {}, {}, {}};
    }
    if (name == "sobel") return {Transform{Op::sobel}, {}, {}, {}};
    if (name == "prewitt") return {Transform{Op::prewitt}, {}, {}, {}};
    if (name == "scharr") return {Transform{Op::scharr}, {}, {}, {}};
    if (name == "float32") return {Transform{Op::cast_f32}, {}, {}, {}};
    if (name == "float64") return {Transform{Op::cast_f64}, {}, {}, {}};
    if (name == "scale") return {Transform{Op::scale, get_double("value", 1.0)}, {}, {}, {}};
    if (name == "add") return {Transform{Op::add, get_double("value", 0.0)}, {}, {}, {}};
    if (name == "clamp") return {Transform{Op::clamp}, {}, {}, {}};
    if (name == "greater") return {Transform{Op::greater, get_double("threshold", 0.0)}, {}, {}, {}};
    if (name == "invert") return {Transform{Op::invert}, {}, {}, {}};
    if (name == "box_filter") return make_box_step(get_double("radius", 1.0), get_str("mode", "nearest"));
    if (name == "iir_gaussian") return make_iir_gaussian_step(get_double("sigma", 1.0), get_str("mode", "nearest"));
    if (name == "remap") {
        if (!d.contains("map_y") || !d.contains("map_x"))
            throw nb::value_error("remap step requires 'map_y' and 'map_x'");
        const int order = d.contains("order") ? nb::cast<int>(d["order"]) : 1;
        return make_remap_step(d["map_y"], d["map_x"], order, get_str("mode", "nearest"), get_double("cval", 0.0));
    }
    if (name == "parabolic_envelope") {
        const bool lower = d.contains("lower") ? nb::cast<bool>(d["lower"]) : true;
        return make_parabolic_step(get_double("scale", 1.0), lower);
    }
    if (name == "integral") return make_integral_step();
    if (name == "binary_pointwise") {
        if (!d.contains("other")) throw nb::value_error("binary_pointwise step requires 'other'");
        const auto bop = d.contains("binary_op") ? nb::cast<std::string>(d["binary_op"]) : get_str("op_name", "sub");
        return make_binary_step(d["other"], bop);
    }
    throw nb::value_error(("unknown pipeline step op: " + name).c_str());
}

nb::object run_image_chain_py(const nb::object& image, nb::handle steps) {
    auto seq = bindings::snapshot_sequence_tuple(steps, "steps must be a sequence of PipelineStep or dict");
    std::vector<PyPipelineStep> owned;
    std::vector<Transform> ops;
    owned.reserve(seq.size());
    ops.reserve(seq.size());
    std::vector<std::vector<std::size_t>> aux_shapes;
    for (auto item : seq) {
        if (nb::isinstance<PyPipelineStep>(item)) {
            owned.push_back(*nb::inst_ptr<PyPipelineStep>(item));
        } else if (PyDict_Check(item.ptr())) {
            owned.push_back(parse_dict_step(nb::borrow<nb::dict>(item)));
        } else {
            throw nb::type_error("steps must contain PipelineStep or dict items");
        }
        ops.push_back(owned.back().transform);
        if (!owned.back().aux_shape.empty()) aux_shapes.push_back(owned.back().aux_shape);
    }
    const bool rgb = !ops.empty() && ops.front().op == Op::rgb2gray;
    check_aux_shapes(aux_shapes, image, rgb);
    ImageEngine engine;
    return run_images(image, ops, engine);
}

Node apply_step(Graph& g, Node x, const PyPipelineStep& s) {
    if (s.owner_a || s.owner_b) {
        return g.transform(x, s.transform, nb::make_tuple(s.owner_a ? s.owner_a : nb::none(),
                                                          s.owner_b ? s.owner_b : nb::none()));
    }
    return g.transform(x, s.transform);
}

} // namespace

void bind_pipeline(nb::module_& m) {
    m.def("_gaussian_build_info", [] {
        nb::dict info;
        info["compiler"] = nb::str(gaussian_build::compiler);
        info["config"] = nb::str(gaussian_build::config);
        info["flags"] = nb::str(gaussian_build::flags);
        info["sources"] = nb::str(gaussian_build::sources);
        info["source_sha256"] = nb::str(gaussian_build::source_sha256);
        info["cuda"] = nb::bool_(gaussian_build::cuda);
        info["openmp"] = nb::bool_(gaussian_build::openmp);
        return info;
    });
    m.def("_gaussian_gpu_name", &pipeline::backend::gpu_name, nb::call_guard<nb::gil_scoped_release>());
    m.def("hardware_report", &pipeline::hardware_report, nb::call_guard<nb::gil_scoped_release>(),
          "Return the native hardware profile as JSON.");
    m.def("tuning_report", &pipeline::tuning_report, nb::call_guard<nb::gil_scoped_release>());
    m.def("export_tuning", &pipeline::export_tuning, nb::call_guard<nb::gil_scoped_release>());
    m.def("import_tuning", &pipeline::import_tuning, nb::arg("s"), nb::call_guard<nb::gil_scoped_release>());
    m.def("set_tuning_path", [](nb::handle path) {
        PyObject* raw = nullptr;
        if (!PyUnicode_FSConverter(path.ptr(), &raw)) throw nb::python_error();
        const auto bytes = nb::steal(raw);
        const std::string filename(PyBytes_AS_STRING(bytes.ptr()), static_cast<std::size_t>(PyBytes_GET_SIZE(bytes.ptr())));
        nb::gil_scoped_release release;
        pipeline::set_tuning_path(filename);
    }, nb::arg("path"), "Use a persistent tuning file, or an empty path for fresh in-memory tuning.");
    m.def("flush_tuning", &pipeline::flush_tuning, nb::call_guard<nb::gil_scoped_release>());
    m.def("gpu_available", &pipeline::backend::gpu_available, nb::call_guard<nb::gil_scoped_release>(),
          "Check the first visible CUDA device, including kernel initialization.");
    nb::class_<DeviceImage>(m, "DeviceImage", nb::is_final(),
            "Immutable CUDA image. Upload once, reuse across plans, and download explicitly.")
        .def_static("upload", &upload_image, nb::arg("array"), nb::kw_only(), nb::arg("rgb") = false,
                    "Copy an aligned native C-contiguous NumPy array to CUDA. Set rgb=True for a trailing RGB axis.")
        .def_prop_ro("shape", [](const DeviceImage& image) {
            const DeviceShape shape(image.layout());
            auto result = bindings::sized_tuple(shape.rank);
            for (int d = 0; d < shape.rank; ++d) bindings::tuple_set_item(result, d, nb::int_(shape.dims[d]));
            return result;
        })
        .def_prop_ro("dtype", [](const DeviceImage& image) { return numpy_type(image.layout().dtype); })
        .def_prop_ro("channels", [](const DeviceImage& image) { return image.layout().channels; })
        .def_prop_ro("device", &DeviceImage::device)
        .def("orient", [](const DeviceImage& image, int orientation) {
            const auto op = device_orientation(orientation);
            nb::gil_scoped_release release;
            return image.orient(op);
        }, nb::arg("orientation"), "Apply EXIF orientation 1..8 to each spatial plane on CUDA, preserving pixel bits.")
        .def("crop", [](const DeviceImage& image, std::size_t top, std::size_t left, std::size_t height,
                        std::size_t width, int orientation) {
            const auto op = device_orientation(orientation);
            nb::gil_scoped_release release;
            return image.crop(top, left, height, width, op);
        }, nb::arg("top"), nb::arg("left"), nb::arg("height"), nb::arg("width"),
           nb::kw_only(), nb::arg("orientation") = 1,
           "Crop a nonempty, in-bounds rectangle on the last two spatial axes, then orient it on CUDA.")
        .def("download", &download_image, "Copy the image to an independent NumPy array.");
    nb::class_<Node>(m, "Node", nb::is_final(), "A value in one Pipeline.");
    auto plan_type = nb::class_<BoundPlan>(m, "Plan", nb::is_final(), nb::is_weak_referenceable(),
                                           nb::type_slots(gc_slots<BoundPlan>));
    // Nanobind reserves @ attributes for non-rebindable, type-owned references.
    const auto f32 = numpy_type(DType::f32), f64 = numpy_type(DType::f64);
    const auto u8 = numpy_type(DType::u8), boolean = numpy_type(DType::boolean);
    plan_type.attr("@dtypes") = nb::make_tuple(f32, f64, u8, boolean);
    const DenseTypes types{{f32, DType::f32}, {f64, DType::f64}, {u8, DType::u8}, {boolean, DType::boolean}};
    plan_type.def("run_into", &run_into_one, nb::arg(), nb::arg().none())
        .def("run_into", [](const BoundPlan& plan, nb::handle out, const nb::args& args) {
            return run_into_one(plan, out, args.size() == 1 ? PyTuple_GET_ITEM(args.ptr(), 0) : nullptr);
        }, "Run one image chain directly into out and return it. Both arrays must be "
           "aligned, C-contiguous and native. Only safe pointwise chains may run in place.")
        .def("run_device", &run_device, nb::arg("image"),
             "Run explicit transforms from one CUDA image without host transfers or CPU fallback. "
             "Returns a DeviceImage or a tuple in output order; floating-point NaN results raise RuntimeError.")
        .def("explain", [](const BoundPlan& plan) { return plan.program.explain(); });
    static PyMethodDef run_method{
        "run", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(run_fastcall)),
        METH_METHOD | METH_FASTCALL | METH_KEYWORDS,
        "run($self, /, *args)\n--\n\nRun with inputs in declaration order. Multiple outputs form a tuple."
    };
    auto method = nb::steal(PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(plan_type.ptr()), &run_method));
    if (!method) throw nb::python_error();
    plan_type.attr("run") = method;
    nb::class_<Graph>(m, "Pipeline", nb::is_final(), nb::is_weak_referenceable(), nb::type_slots(gc_slots<Graph>),
                      "Image transforms preserve 1 to 4 spatial dimensions. Only rgb2gray consumes an extra "
                      "trailing axis of length 3.")
        .def("__init__", [](Graph* self) {
            new (self) Graph(run_images, pipeline::ChainPolicy::image, run_image_batch);
        })
        .def("input", &Graph::input)
        .def("constant", &constant, nb::arg("value").none(), "Capture an immutable built-in scalar.")
        .def("call", CatalogCall(m), "Capture a callable or callable node. Calls run once, in order, even if unused. "
                                    "Verified native signatures automatically tune their worker budget.")
        .def("pure", &add_call<true>, "Capture a side-effect-free, worker-independent callable that may be pruned.")
        .def("variants", &add_variants, "Capture equivalent pure callables; each live run invokes only one.")
        .def("rgb2gray", [](Graph& g, Node x) { return g.transform(x, {Op::rgb2gray}); }, nb::arg("x"))
        .def("gaussian", [](Graph& g, Node x, double sigma, const std::string& mode, double truncate,
                           const std::string& precision) {
            slimcv::Border border;
            if (mode == "nearest") border = slimcv::Border::nearest;
            else if (mode == "reflect") border = slimcv::Border::reflect;
            else throw nb::value_error("supported modes are nearest and reflect");
            GaussianPrecision arithmetic;
            if (precision == "precise") arithmetic = GaussianPrecision::precise;
            else if (precision == "fast") arithmetic = GaussianPrecision::fast;
            else throw nb::value_error("Gaussian precision must be 'precise' or 'fast'");
            return g.transform(x, {Op::gaussian, sigma, border, truncate, arithmetic});
        }, nb::arg("x"), nb::arg("sigma") = 1.0, nb::arg("mode") = "nearest", nb::arg("truncate") = 4.0,
           nb::arg("precision") = "precise")
        .def("sobel", [](Graph& g, Node x) { return g.transform(x, {Op::sobel}); }, nb::arg("x"))
        .def("prewitt", [](Graph& g, Node x) { return g.transform(x, {Op::prewitt}); }, nb::arg("x"))
        .def("scharr", [](Graph& g, Node x) { return g.transform(x, {Op::scharr}); }, nb::arg("x"))
        .def("float32", [](Graph& g, Node x) { return g.transform(x, {Op::cast_f32}); }, nb::arg("x"))
        .def("float64", [](Graph& g, Node x) { return g.transform(x, {Op::cast_f64}); }, nb::arg("x"))
        .def("scale", [](Graph& g, Node x, double value) {
            return g.transform(x, {Op::scale, value});
        }, nb::arg("x"), nb::arg("value"))
        .def("add", [](Graph& g, Node x, double value) {
            return g.transform(x, {Op::add, value});
        }, nb::arg("x"), nb::arg("value"))
        .def("clamp", [](Graph& g, Node x) { return g.transform(x, {Op::clamp}); }, nb::arg("x"))
        .def("greater", [](Graph& g, Node x, double threshold) {
            return g.transform(x, {Op::greater, threshold});
        }, nb::arg("x"), nb::arg("threshold"))
        .def("invert", [](Graph& g, Node x) { return g.transform(x, {Op::invert}); }, nb::arg("x"))
        .def("box_filter", [](Graph& g, Node x, double radius, const std::string& mode) {
            return apply_step(g, x, make_box_step(radius, mode));
        }, nb::arg("x"), nb::arg("radius") = 1.0, nb::arg("mode") = "nearest")
        .def("iir_gaussian", [](Graph& g, Node x, double sigma, const std::string& mode) {
            return apply_step(g, x, make_iir_gaussian_step(sigma, mode));
        }, nb::arg("x"), nb::arg("sigma") = 1.0, nb::arg("mode") = "nearest")
        .def("remap", [](Graph& g, Node x, nb::handle map_y, nb::handle map_x, int order,
                         const std::string& mode, double cval) {
            return apply_step(g, x, make_remap_step(map_y, map_x, order, mode, cval));
        }, nb::arg("x"), nb::arg("map_y"), nb::arg("map_x"), nb::arg("order") = 1,
           nb::arg("mode") = "nearest", nb::arg("cval") = 0.0)
        .def("parabolic_envelope", [](Graph& g, Node x, double scale, bool lower) {
            return apply_step(g, x, make_parabolic_step(scale, lower));
        }, nb::arg("x"), nb::arg("scale") = 1.0, nb::arg("lower") = true)
        .def("integral", [](Graph& g, Node x) {
            return apply_step(g, x, make_integral_step());
        }, nb::arg("x"))
        .def("binary_pointwise", [](Graph& g, Node x, nb::handle other, const std::string& op) {
            return apply_step(g, x, make_binary_step(other, op));
        }, nb::arg("x"), nb::arg("other"), nb::arg("op") = "sub")
        .def("step", &apply_step, nb::arg("x"), nb::arg("step"))
        .def("compile", [types](const Graph& graph, const nb::args& outputs) {
            return compile(graph, outputs, types);
        }, "Compile one or more output nodes into a reusable plan.");
    nb::class_<PyPipelineStep>(m, "PipelineStep", nb::is_final(), nb::type_slots(gc_slots<PyPipelineStep>));
    m.def("pipeline_step_box", &make_box_step, nb::arg("radius") = 1.0, nb::arg("mode") = "nearest");
    m.def("pipeline_step_iir_gaussian", &make_iir_gaussian_step, nb::arg("sigma") = 1.0, nb::arg("mode") = "nearest");
    m.def("pipeline_step_remap", &make_remap_step, nb::arg("map_y"), nb::arg("map_x"),
          nb::arg("order") = 1, nb::arg("mode") = "nearest", nb::arg("cval") = 0.0);
    m.def("pipeline_step_parabolic", &make_parabolic_step, nb::arg("scale") = 1.0, nb::arg("lower") = true);
    m.def("pipeline_step_integral", &make_integral_step);
    m.def("pipeline_step_binary", &make_binary_step, nb::arg("other"), nb::arg("op") = "sub");
    m.def("run_image_chain", &run_image_chain_py, nb::arg("image"), nb::arg("steps"),
          "Run a sequence of PipelineStep or dict transform descriptors through a fused ImageEngine.");
}
