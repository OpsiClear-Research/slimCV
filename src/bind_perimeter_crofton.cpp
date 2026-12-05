#include "perimeter_crofton.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <cstring>
namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style | slimcv::bindings::array::forcecast>;
template<class T> slimcv::bindings::array_t<Py_ssize_t> counts(const slimcv::bindings::array& input, slimcv::PixelType type, int workers) {
    slimcv::bindings::check_array_storage(input);
    auto prepared = Array<T>::ensure(input);
    if (!prepared) throw nb::type_error("unable to prepare Crofton perimeter input");
    if (!slimcv::bindings::is_aligned(prepared) ||
        reinterpret_cast<std::uintptr_t>(prepared.data()) % alignof(T)) {
        prepared = slimcv::bindings::copy_array(prepared);
    }
    slimcv::bindings::check_array_storage(prepared);
    std::array<Py_ssize_t, 16> histogram{};
    const slimcv::detail::CroftonInput view{prepared.data(), type,
        std::size_t(prepared.shape(0)), std::size_t(prepared.shape(1))};
    { nb::gil_scoped_release release; slimcv::detail::crofton_counts(view, histogram.data(), workers); }
    auto output = slimcv::bindings::empty_c_array<Py_ssize_t>({16});
    const Py_ssize_t out_shape[]{16};
    slimcv::bindings::revalidate_array(output, slimcv::bindings::dtype::of<Py_ssize_t>(), out_shape, 1,
                                          true, true, true, false, "Crofton output changed during allocation");
    std::memcpy(output.mutable_data(), histogram.data(), sizeof(histogram));
    return output;
}
}
void bind_perimeter_crofton(nb::module_& module) {
    module.def("crofton_counts", [](const slimcv::bindings::array& input, int workers) -> nb::object {
        if (input.ndim() != 2) throw nb::value_error("Crofton counts require a 2D array");
        using P = slimcv::PixelType;
        const auto c = input.dtype().char_();
        if (c == 'e') return counts<float>(input, P::float32, workers);
#define TYPE(C,T,PX) if(c==C) return counts<T>(input, P::PX, workers);
        TYPE('?',bool,boolean) TYPE('b',std::int8_t,int8) TYPE('B',std::uint8_t,uint8)
        TYPE('h',std::int16_t,int16) TYPE('H',std::uint16_t,uint16)
        TYPE('i',std::int32_t,int32) TYPE('I',std::uint32_t,uint32)
        TYPE('q',long long,int64) TYPE('Q',unsigned long long,uint64)
#undef TYPE
        if (c == 'l') return counts<long>(input, sizeof(long)==8 ? P::int64 : P::int32, workers);
        if (c == 'L') return counts<unsigned long>(input, sizeof(long)==8 ? P::uint64 : P::uint32, workers);
        if (c == 'f') return counts<float>(input, P::float32, workers);
        if (c == 'd') return counts<double>(input, P::float64, workers);
        throw nb::type_error("Crofton counts require ordinary real storage");
    }, nb::arg("image").noconvert(), nb::arg("workers"));
    module.def("crofton_perimeter", [](const slimcv::bindings::array& histogram, const slimcv::bindings::array& coefficients, int workers) {
        if (histogram.ndim()!=1 || histogram.size()!=16 || !Array<Py_ssize_t>::check_(histogram)
            || reinterpret_cast<std::uintptr_t>(histogram.data()) % alignof(Py_ssize_t)
            || coefficients.ndim()!=1 || coefficients.size()!=16 || !Array<double>::check_(coefficients)
            || reinterpret_cast<std::uintptr_t>(coefficients.data()) % alignof(double))
            throw nb::value_error("Crofton weighting requires sixteen native intp counts and double coefficients");
        slimcv::bindings::check_array_storage(histogram);
        slimcv::bindings::check_array_storage(coefficients);
        const auto* h = static_cast<const Py_ssize_t*>(histogram.data());
        const auto* c = static_cast<const double*>(coefficients.data());
        nb::gil_scoped_release release;
        return slimcv::detail::crofton_perimeter(h, c, workers);
    }, nb::arg("histogram").noconvert(), nb::arg("coefficients").noconvert(), nb::arg("workers"));
}
