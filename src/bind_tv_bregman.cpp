#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unique_ptr.h>
#include "slimcv/tv_bregman.hpp"
#include "bind_helpers.hpp"
#include <climits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
namespace bindings = slimcv::bindings;

slimcv::bindings::array prepared(nb::handle object, const char* name) {
    if (!nb::isinstance<slimcv::bindings::array>(object)) throw nb::type_error((std::string(name) + " must be a NumPy array").c_str());
    auto a = nb::borrow<slimcv::bindings::array>(object);
    if (a.ndim() != 3 || !(a.flags() & slimcv::bindings::array::c_style) || !a.writeable())
        throw nb::value_error((std::string(name) + " must be writable dense C rank3").c_str());
    // NumPy equivalent native descriptors include metadata-tagged floats.
    // check_ does not cast/copy, and still rejects opposite-endian storage.
    if (!slimcv::bindings::array_t<float>::check_(a) && !slimcv::bindings::array_t<double>::check_(a))
        throw nb::type_error((std::string(name) + " must have native float32 or float64 dtype").c_str());
    if (!bindings::is_aligned(a))
        throw nb::value_error((std::string(name) + " must be naturally aligned").c_str());
    try {
        bindings::check_array_storage(a);
    } catch (const nanobind::builtin_exception& error) {
        if (std::string(error.what()).find("escapes owner allocation") != std::string::npos)
            throw nb::value_error("array exceeds its allocation extent");
        throw;
    }
    return a;
}

// Scalar protocols execute while the GIL is held. A callback can mutate or
// resize even an existing NumPy view/owner. Capture metadata before conversion,
// then reject any changed span before reading shape(k) or entering typed C++.
struct ArraySnapshot {
    const void* pointer;
    PyObject* base;
    slimcv::bindings::dtype dtype;
    Py_ssize_t itemsize, bytes;
    int flags;
    std::vector<Py_ssize_t> shape, strides;

    explicit ArraySnapshot(const slimcv::bindings::array& a)
        : pointer(a.data()), base(PyArray_BASE(a.array_ptr())),
          dtype(a.dtype()), itemsize(a.itemsize()),
          bytes(a.nbytes()), flags(a.flags()) {
        for (Py_ssize_t axis = 0; axis < a.ndim(); ++axis) {
            shape.push_back(a.shape(axis));
            strides.push_back(a.strides(axis));
        }
    }
    void require_unchanged(const slimcv::bindings::array& a) const {
        bool same = a.data() == pointer &&
            PyArray_BASE(a.array_ptr()) == base &&
            a.dtype().is(dtype) &&
            a.itemsize() == itemsize && a.nbytes() == bytes && a.flags() == flags &&
            bindings::shapes_equal(a, shape.data(), Py_ssize_t(shape.size()));
        if (same) {
            for (Py_ssize_t axis = 0; axis < a.ndim(); ++axis)
                same = same && a.strides(axis) == strides[static_cast<std::size_t>(axis)];
        }
        if (!same) throw nb::value_error("image metadata changed during scalar conversion");
        try {
            bindings::check_array_storage(a);
        } catch (const nanobind::builtin_exception& ) {
            throw nb::value_error("image allocation changed during scalar conversion");
        }
    }
};

template<class T> nb::object run(const slimcv::bindings::array& image, const slimcv::bindings::array& out,
    double weight, int maximum, double eps, bool isotropic, bool tracing) {
    auto rows = static_cast<std::size_t>(image.shape(0));
    auto cols = static_cast<std::size_t>(image.shape(1));
    auto channels = static_cast<std::size_t>(image.shape(2));
    if (rows > static_cast<std::size_t>(PY_SSIZE_T_MAX) - 2 ||
        cols > static_cast<std::size_t>(PY_SSIZE_T_MAX) - 2 ||
        out.shape(0) != static_cast<Py_ssize_t>(rows + 2) ||
        out.shape(1) != static_cast<Py_ssize_t>(cols + 2) || out.shape(2) != image.shape(2))
        throw nb::value_error("out must have padded shape (rows+2,cols+2,channels)");
    const auto count = static_cast<std::size_t>(out.size());
    // Uninitialized aux storage is completely overwritten by the kernel's
    // copy-before-reset stage. No Python allocation provider is substituted.
    if (count > std::size_t(PY_SSIZE_T_MAX) / sizeof(T) / 4)
        throw std::overflow_error("TV Bregman auxiliary workspace size overflow");
    std::unique_ptr<T[]> aux(new T[4 * count]);
    T* const dx = aux.get();
    T* const dy = dx + count;
    T* const bx = dy + count;
    T* const by = bx + count;
    std::vector<slimcv::TvBregmanTrace> trace;
    if (tracing && maximum > 0) trace.resize(static_cast<std::size_t>(maximum));
    slimcv::TvBregmanImage input{image.data(), sizeof(T) == 4 ? slimcv::TvBregmanType::float32 : slimcv::TvBregmanType::float64,
        rows, cols, channels, static_cast<std::size_t>(image.size())};
    slimcv::TvBregmanWorkspace workspace{{const_cast<void*>(out.data()),count},{dx,count},{dy,count},{bx,count},{by,count}};
    slimcv::TvBregmanParameters params{weight,maximum,eps,isotropic};
    slimcv::TvBregmanResult result;
    {
        nb::gil_scoped_release release;
        result = slimcv::tv_bregman_into(input,workspace,params,
            trace.empty() ? nullptr : trace.data(),trace.size());
    }
    if (!tracing) return nb::none();
    nb::list steps;
    for (std::size_t i=0;i<result.iterations;++i)
        steps.append(nb::make_tuple(trace[i].rmse_bits,trace[i].stopped));
    nb::dict answer;
    answer["iterations"] = result.iterations;
    answer["rmse"] = result.rmse;
    answer["initialization_workers"] = result.initialization_workers;
    answer["trace"] = steps;
    return answer;
}
}

void bind_tv_bregman(nb::module_& m) {
    m.attr("tv_bregman_interface") = slimcv::tv_bregman_interface;
    m.attr("tv_bregman_capabilities") = slimcv::tv_bregman_capabilities;
    m.attr("tv_bregman_parallel_sweep") = slimcv::tv_bregman_parallel_sweep;
    m.def("tv_bregman_run", [](nb::object image_obj, nb::object weight_obj,
        nb::object maximum_obj, nb::object eps_obj, nb::object iso_obj,
        nb::object out_obj, bool tracing) -> nb::object {
        auto image = prepared(image_obj,"image");
        const ArraySnapshot snapshot(image);
        const double weight = nb::cast<double>(weight_obj);
        nb::object index = nb::steal<nb::object>(PyNumber_Index(maximum_obj.ptr()));
        if (!index) throw nb::python_error();
        const long long integer = PyLong_AsLongLong(index.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        if (integer < INT_MIN || integer > INT_MAX) throw std::overflow_error("max_num_iter does not fit C int");
        const double eps = nb::cast<double>(eps_obj);
        nb::object iso = nb::steal<nb::object>(PyNumber_Long(iso_obj.ptr()));
        if (!iso) throw nb::python_error();
        const long character = PyLong_AsLong(iso.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        if (character < -128 || character > 127) throw std::overflow_error("isotropic does not fit signed char");
        auto out = prepared(out_obj,"out");
        snapshot.require_unchanged(image);
        if (bindings::spans_overlap(image, out))
            throw nb::value_error("TV Bregman out overlaps image");
        if (image.itemsize() != out.itemsize()) throw nb::type_error("out dtype must match image");
        if (image.itemsize() == 4) return run<float>(image,out,weight,static_cast<int>(integer),eps,character!=0,tracing);
        return run<double>(image,out,weight,static_cast<int>(integer),eps,character!=0,tracing);
    }, nb::arg("image"),nb::arg("weight"),nb::arg("max_num_iter"),nb::arg("eps"),
       nb::arg("isotropic"),nb::arg("out"),nb::kw_only(),nb::arg("trace")=false);
}
