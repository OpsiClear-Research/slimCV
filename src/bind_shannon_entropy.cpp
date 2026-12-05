#include "shannon_entropy.hpp"
#include "slimcv/histogram_matching.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstring>
#include <cstdint>
#include <vector>

namespace slimcv::detail {
std::vector<std::ptrdiff_t> shannon_sorted_counts(
    const void* data, std::size_t size, PixelType type, int workers);
}

namespace nb = nanobind;
namespace {
template<class T>using Array=slimcv::bindings::array_t<T,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>;
template<class T>
slimcv::bindings::array counts(const slimcv::bindings::array& input, slimcv::PixelType type, int workers) {
    slimcv::bindings::check_array_storage(input);
    slimcv::bindings::array prepared = input;
    if (!Array<T>::check_(input)) {
        prepared = Array<T>::ensure(input);
        if (!prepared) throw nb::type_error("unable to prepare entropy input");
        slimcv::bindings::check_array_storage(prepared);
        if (!Array<T>::check_(prepared))
            throw nb::value_error("entropy requires prepared native storage");
    }
    if (reinterpret_cast<std::uintptr_t>(prepared.data()) % alignof(T)) {
        const std::vector<Py_ssize_t> shape(prepared.shape(), prepared.shape() + prepared.ndim());
        slimcv::bindings::array_t<T> aligned(shape);
        slimcv::bindings::check_array_storage(prepared);
        if (!Array<T>::check_(prepared)
            || std::vector<Py_ssize_t>(prepared.shape(), prepared.shape() + prepared.ndim()) != shape)
            throw nb::value_error("entropy input changed during allocation");
        std::memcpy(aligned.mutable_data(), prepared.data(), std::size_t(prepared.nbytes()));
        prepared = std::move(aligned);
    }
    const auto* data = prepared.data();
    const auto size = std::size_t(prepared.size());
    std::vector<std::ptrdiff_t> values;
    {
        nb::gil_scoped_release release;
        values = slimcv::detail::shannon_sorted_counts(data, size, type, workers);
    }
    slimcv::bindings::array_t<Py_ssize_t> output(values.size());
    if (!values.empty())
        std::memcpy(output.mutable_data(), values.data(), values.size() * sizeof(values[0]));
    return output;
}
}
void bind_shannon_entropy(nb::module_& module){
    module.def("shannon_counts",[](const slimcv::bindings::array& input,int workers)->nb::object{
        using P=slimcv::PixelType;
        const auto c=input.dtype().char_();
        if(c=='e')return counts<float>(input,P::float32,workers);
#define TYPE(C,T,PX) if(c==C)return counts<T>(input,P::PX,workers);
        TYPE('?',bool,boolean) TYPE('b',std::int8_t,int8) TYPE('B',std::uint8_t,uint8)
        TYPE('h',std::int16_t,int16) TYPE('H',std::uint16_t,uint16)
        TYPE('i',std::int32_t,int32) TYPE('I',std::uint32_t,uint32)
#undef TYPE
        if(c=='l')return counts<long>(input,sizeof(long)==8?P::int64:P::int32,workers);
        if(c=='L')return counts<unsigned long>(input,sizeof(long)==8?P::uint64:P::uint32,workers);
        if(c=='q')return counts<long long>(input,P::int64,workers);
        if(c=='Q')return counts<unsigned long long>(input,P::uint64,workers);
        if(c=='f')return counts<float>(input,P::float32,workers);
        if(c=='d')return counts<double>(input,P::float64,workers);
        return nb::none();
    },nb::arg("image").noconvert(),nb::arg("workers"));
    module.def("shannon_entropy_counts",[](const slimcv::bindings::array& input,int workers){
        if(input.ndim()!=1||!Array<Py_ssize_t>::check_(input)||reinterpret_cast<std::uintptr_t>(input.data())%alignof(Py_ssize_t))
            throw nb::value_error("entropy requires native contiguous intp counts");
        slimcv::bindings::check_array_storage(input);
        const auto* data=static_cast<const Py_ssize_t*>(input.data());const auto size=std::size_t(input.size());
        double entropy;
        {
            nb::gil_scoped_release release;
            entropy = slimcv::detail::shannon_entropy_counts(data, size, workers);
        }
        return entropy;
    },nb::arg("counts").noconvert(),nb::arg("workers"));
}
