#ifdef SLIMCV_IO_SUITE_PRIVATE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include "slimcv/io_suite.hpp"
#include "slimcv/image.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace nb = nanobind;
namespace io = slimcv::io;

namespace {

std::string_view view(nb::bytes bytes) {
    return {PyBytes_AS_STRING(bytes.ptr()), static_cast<std::size_t>(PyBytes_GET_SIZE(bytes.ptr()))};
}

std::size_t stride_magnitude(Py_ssize_t step) {
    return step < 0 ? std::size_t(-(step + 1)) + 1 : std::size_t(step);
}

bool bounded(const slimcv::bindings::array& array, Py_ssize_t item_size) {
    if (array.owndata() && (array.flags() & slimcv::bindings::array::c_style)) return true;
    const auto base = array.base();
    if (base && nb::isinstance<slimcv::bindings::array>(base)) {
        const auto owner = nb::borrow<slimcv::bindings::array>(base);
        if (owner.owndata() && (owner.flags() & (slimcv::bindings::array::c_style | slimcv::bindings::array::f_style))) {
            // Ordinary NumPy slices have one dense owning parent. Keep its
            // byte interval check allocation-free and use the shared policy
            // for other owner chains and bytes-backed arrays.
            const auto start = reinterpret_cast<std::uintptr_t>(owner.data());
            const auto data = reinterpret_cast<std::uintptr_t>(array.data());
            const auto length = static_cast<std::size_t>(owner.nbytes());
            if (data < start || data - start > length) return false;
            auto low = static_cast<std::size_t>(data - start);
            if (array.flags() & slimcv::bindings::array::c_style) {
                return static_cast<std::size_t>(array.size()) <= (length - low) / static_cast<std::size_t>(item_size);
            }
            if (static_cast<std::size_t>(item_size) > length - low) return false;
            auto high = length - low - static_cast<std::size_t>(item_size);
            for (auto axis = array.ndim(); axis-- > 0;) {
                const auto count = static_cast<std::size_t>(array.shape(axis) - 1);
                if (!count) continue;
                const auto step = array.strides(axis);
                const auto distance = stride_magnitude(step);
                auto& available = step < 0 ? low : high;
                if (distance > available / count) return false;
                available -= distance * count;
            }
            return true;
        }
    }
    try {
        slimcv::bindings::check_array_storage(array);
        return true;
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
}

bool row_major_axes(const slimcv::bindings::array& array) {
    std::size_t previous = 0;
    for (auto axis = array.ndim(); axis-- > 0;) {
        if (array.shape(axis) <= 1) continue;
        const auto magnitude = stride_magnitude(array.strides(axis));
        if (!magnitude || magnitude < previous) return false;
        previous = magnitude;
    }
    return true;
}

nb::object concatenate(const nb::sequence& images, const nb::type_object& array_type, bool expanded) {
    auto* sequence = images.ptr();
    const bool list = PyList_CheckExact(sequence);
    if (!list && !PyTuple_CheckExact(sequence)) return nb::none();
    const auto count = list ? PyList_GET_SIZE(sequence) : PyTuple_GET_SIZE(sequence);
    if (!count) return nb::none();
    std::vector<slimcv::bindings::array> arrays;
    arrays.reserve(static_cast<std::size_t>(count));
    std::vector<Py_ssize_t> shape{count};
    slimcv::bindings::dtype dtype = nb::steal<slimcv::bindings::dtype>(nullptr);
    Py_ssize_t item_size = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* item = list ? PyList_GET_ITEM(sequence, i) : PyTuple_GET_ITEM(sequence, i);
        if (reinterpret_cast<PyObject*>(Py_TYPE(item)) != array_type.ptr()) return nb::none();
        auto array = nb::borrow<slimcv::bindings::array>(item);
        if (expanded && (array.ndim() == 0 || array.shape(0) != 1)) return nb::none();
        const auto offset = expanded ? 1 : 0;
        const auto* dimensions = expanded ? array.shape() + 1 : array.shape();
        auto current = array.dtype();
        if (arrays.empty()) {
            dtype = current;
            if (!std::strchr("buifc", dtype.kind()) || !slimcv::bindings::is_native_byteorder(dtype)
                || slimcv::bindings::has_metadata(dtype) || array.size() == 0) {
                return nb::none();
            }
            if (array.ndim() > offset) {
                shape.insert(shape.end(), dimensions, array.shape() + array.ndim());
            }
            item_size = dtype.itemsize();
        }
        if (!current.is(dtype) || array.ndim() - offset + 1 != static_cast<Py_ssize_t>(shape.size())
            || !std::equal(shape.begin() + 1, shape.end(), dimensions)
            || (!(array.flags() & slimcv::bindings::array::c_style) && !row_major_axes(array))
            || !bounded(array, item_size)) {
            return nb::none();
        }
        arrays.push_back(std::move(array));
    }
    const auto& first = arrays.front();
    const auto bytes = first.nbytes();
    if (count > PY_SSIZE_T_MAX / bytes) return nb::none();
    slimcv::bindings::array output(dtype, shape);
    if (!output.dtype().is(dtype) || output.ndim() != static_cast<Py_ssize_t>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), output.shape()) ||
        !(output.flags() & slimcv::bindings::array::c_style) || !output.writeable())
        throw nb::value_error("concatenate output changed during allocation");
    const auto offset = expanded ? 1 : 0;
    for (const auto& array : arrays) {
        if (reinterpret_cast<PyObject*>(Py_TYPE(array.ptr())) != array_type.ptr() ||
            !array.dtype().is(dtype) ||
            array.ndim() - offset + 1 != static_cast<Py_ssize_t>(shape.size()) ||
            (expanded && array.shape(0) != 1) ||
            !std::equal(shape.begin() + 1, shape.end(), array.shape() + offset) ||
            (!(array.flags() & slimcv::bindings::array::c_style) && !row_major_axes(array)) ||
            !bounded(array, item_size))
            throw nb::value_error("concatenate input changed during allocation");
    }
    auto target = static_cast<char*>(output.mutable_data());
    for (const auto& array : arrays) {
        const auto* source = array.data();
        const bool contiguous = array.flags() & slimcv::bindings::array::c_style;
        const auto rank = static_cast<std::size_t>(array.ndim());
        const auto* dimensions = array.shape();
        const auto* strides = array.strides();
        {
            nb::gil_scoped_release release;
            if (contiguous) std::memcpy(target, source, static_cast<std::size_t>(bytes));
            else io::copy_image(source, target, dimensions, strides, rank, static_cast<std::size_t>(item_size));
        }
        target += bytes;
    }
    return output;
}

PyObject* pop(PyObject* state, PyObject* const* args, Py_ssize_t count, PyObject* keywords) {
    if (count != 0 || (keywords && PyTuple_GET_SIZE(keywords))) {
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 1), args,
                                   static_cast<std::size_t>(count), keywords);
    }
    return PyObject_CallNoArgs(PyTuple_GET_ITEM(state, 0));
}

PyObject* push(PyObject* state, PyObject* const* args, Py_ssize_t count, PyObject* keywords) {
    if (count != 1 || (keywords && PyTuple_GET_SIZE(keywords))) {
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 2), args,
                                   static_cast<std::size_t>(count), keywords);
    }
    auto* array_type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 1));
    if (!PyObject_TypeCheck(args[0], array_type)) {
        return PyObject_Vectorcall(PyTuple_GET_ITEM(state, 2), args, 1, nullptr);
    }
    if (PyList_Append(PyTuple_GET_ITEM(state, 0), args[0]) < 0) return nullptr;
    Py_RETURN_NONE;
}

using KeywordMethod = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);

PyCFunction keyword_method(KeywordMethod method) {
    // PyMethodDef stores handlers for several calling conventions as PyCFunction.
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(method));
}

}  // namespace

void bind_io_suite(nb::module_& module) {
    module.def("io_stack_api", [](nb::list stack, nb::type_object array_type,
                                  nb::object original_push, nb::object original_pop) {
        static PyMethodDef pop_def = {"pop", keyword_method(pop), METH_FASTCALL | METH_KEYWORDS,
                                     "pop($self, /)\n--\n\nPop an image."};
        static PyMethodDef push_def = {"push", keyword_method(push), METH_FASTCALL | METH_KEYWORDS,
                                      "push($self, /, img)\n--\n\nPush an image."};
        auto push_state = nb::make_tuple(stack, array_type, original_push);
        auto pop_state = nb::make_tuple(stack.attr("pop"), original_pop);
        auto origin = nb::str("slimcv._io_suite");
        auto pop_func = nb::steal<nb::object>(PyCFunction_NewEx(&pop_def, pop_state.ptr(), origin.ptr()));
        if (!pop_func) throw nb::python_error();
        auto push_func = nb::steal<nb::object>(PyCFunction_NewEx(&push_def, push_state.ptr(), origin.ptr()));
        if (!push_func) throw nb::python_error();
        return nb::make_tuple(std::move(pop_func), std::move(push_func));
    });
    module.def("io_concatenate", &concatenate);
    module.def("io_gray_png_low_contrast", [](const slimcv::bindings::array& array) -> nb::object {
        const auto count = array.size();
        // With this sample bound, binary rounding of the stock percentile
        // ranks cannot bridge the 0.01 spacing of the exact interpolants.
        if (array.ndim() != 2 || count == 0 || count > (1 << 26)
            || array.itemsize() != 1 || array.dtype().kind() != 'u'
            || !(array.flags() & slimcv::bindings::array::c_style) || !bounded(array, 1)) {
            return nb::none();
        }
        const auto* pixels = static_cast<const std::uint8_t*>(array.data());
        const auto size = static_cast<std::size_t>(count);
        std::array<std::uint64_t, 256> bins;
        {
            nb::gil_scoped_release release;
            bins = slimcv::histogram_u8(pixels, 1, size);
        }
        // NumPy's default percentiles are linear between successive ranks.
        const auto scaled_percentile = [&](std::uint64_t percent) {
            const auto position = (size - 1) * percent;
            const auto rank = position / 100;
            const auto fraction = position % 100;
            std::uint64_t below = 0;
            std::size_t value = 0;
            while (below + bins[value] <= rank) {
                below += bins[value++];
            }
            const auto lower = value;
            if (fraction != 0 && below + bins[value] == rank + 1) {
                do {
                    ++value;
                } while (bins[value] == 0);
            }
            return lower * (100 - fraction) + value * fraction;
        };
        const auto span = scaled_percentile(99) - scaled_percentile(1);
        // At exactly 5% of 255, defer the comparison to NumPy's rounding.
        if (span == 1275) return nb::none();
        return nb::bool_(span < 1275);
    }, nb::arg("array").noconvert());
    module.def("io_decode_netpbm", [](nb::bytes bytes, std::size_t max_pixels) -> nb::object {
        const auto input = view(bytes);
        const auto image = [&] {
            nb::gil_scoped_release release;
            return io::netpbm_view(input);
        }();
        if (!image || image->height > max_pixels / image->width) return nb::none();
        std::vector<Py_ssize_t> shape{static_cast<Py_ssize_t>(image->height),
                                       static_cast<Py_ssize_t>(image->width)};
        if (image->channels == 3) shape.push_back(3);
        slimcv::bindings::array_t<unsigned char> output(shape);
        auto* pixels = output.mutable_data();
        {
            nb::gil_scoped_release release;
            std::memcpy(pixels, image->pixels.data(), image->pixels.size());
        }
        return output;
    });
    module.def("io_netpbm_header", [](slimcv::bindings::array array, bool rgb) -> nb::object {
        if (array.itemsize() != 1 || array.dtype().kind() != 'u'
            || array.ndim() != (rgb ? 3 : 2) || (rgb && array.shape(2) != 3)
            || array.size() == 0 || !(array.flags() & slimcv::bindings::array::c_style) || !bounded(array, 1)) {
            return nb::none();
        }
        const auto width = std::size_t(array.shape(1)), height = std::size_t(array.shape(0));
        const auto header = [&] {
            nb::gil_scoped_release release;
            return io::netpbm_header(width, height, rgb ? 3 : 1);
        }();
        return nb::bytes(header.data(), header.size());
    });
    module.def("io_read_features", [](nb::bytes bytes, bool surf) -> nb::object {
        const auto input = view(bytes);
        const auto data = [&] {
            nb::gil_scoped_release release;
            return io::feature_layout(input, surf ? io::FeatureFormat::surf : io::FeatureFormat::sift);
        }();
        if (!data || data->descriptor_size > std::numeric_limits<int>::max() / sizeof(double)
            || data->count > std::size_t(PY_SSIZE_T_MAX) / sizeof(double) / data->values_per_record) {
            return nb::none();
        }
        const auto size = data->count * data->values_per_record;
        slimcv::bindings::array_t<double> values(static_cast<Py_ssize_t>(size));
        auto* output = values.mutable_data();
        bool parsed;
        {
            nb::gil_scoped_release release;
            parsed = io::read_feature_values(data->values, output, size);
        }
        if (!parsed) return nb::none();
        return nb::make_tuple(std::move(values), data->descriptor_size);
    });
}

#ifdef SLIMCV_IO_SUITE_PRIVATE
NB_MODULE(_io_suite_native, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_io_suite(module);
}
#endif
