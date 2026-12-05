#include "perimeter.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <cstring>
namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style | slimcv::bindings::array::forcecast>;
}
void bind_perimeter(nb::module_& module) {
    module.def("perimeter_counts", [](const slimcv::bindings::array& input, bool cross, int workers) {
        if (input.ndim()!=2 || input.dtype().char_()!='B')
            throw nb::value_error("Perimeter counts require a uint8 2D array");
        slimcv::bindings::check_array_storage(input);
        auto prepared = Array<std::uint8_t>::ensure(input);
        if (!prepared) throw nb::type_error("unable to prepare perimeter input");
        slimcv::bindings::check_array_storage(prepared);
        std::array<std::ptrdiff_t,256> histogram{};
        const auto* data=prepared.data();
        const auto height=std::size_t(prepared.shape(0)), width=std::size_t(prepared.shape(1));
        std::size_t length;
        { nb::gil_scoped_release release;
          length=slimcv::detail::perimeter_counts(data,height,width,cross,histogram.data(),workers); }
        // Allocation follows the last native input read; no input pointer is
        // used after this new Python allocation boundary.
        slimcv::bindings::array_t<Py_ssize_t> output(length);
        static_assert(sizeof(Py_ssize_t)==sizeof(std::ptrdiff_t));
        std::memcpy(output.mutable_data(),histogram.data(),length*sizeof(std::ptrdiff_t));
        return output;
    },nb::arg("image").noconvert(),nb::arg("cross"),nb::arg("workers"));
    module.def("perimeter_weighted", [](const slimcv::bindings::array& histogram,const slimcv::bindings::array& weights,int workers) {
        if(histogram.ndim()!=1 || histogram.size()!=50 || !Array<Py_ssize_t>::check_(histogram)
            || reinterpret_cast<std::uintptr_t>(histogram.data())%alignof(Py_ssize_t)
            || weights.ndim()!=1 || weights.size()!=50 || !Array<double>::check_(weights)
            || reinterpret_cast<std::uintptr_t>(weights.data())%alignof(double))
            throw nb::value_error("Perimeter weighting requires fifty native intp counts and double weights");
        slimcv::bindings::check_array_storage(histogram);
        slimcv::bindings::check_array_storage(weights);
        // Keep this fixed tiny operation under the GIL; the leaf has no callbacks.
        return slimcv::detail::perimeter_weighted(static_cast<const std::ptrdiff_t*>(histogram.data()),
            static_cast<const double*>(weights.data()),workers);
    },nb::arg("histogram").noconvert(),nb::arg("weights").noconvert(),nb::arg("workers"));
}
