#include "color_detail.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <vector>
namespace nb = nanobind;
namespace {
template<class T>nb::tuple transform(const slimcv::bindings::array& input,int operation){
    const std::vector<Py_ssize_t> shape(input.shape(),input.shape()+input.ndim());
    if(shape.empty()||shape.back()!=3)throw nb::value_error("expected an array of color triples");
    slimcv::bindings::array_t<T> output(shape);
    slimcv::bindings::check_array_storage(input);
    if(!slimcv::bindings::array_t<T,slimcv::bindings::array::c_style>::check_(input)||
       std::vector<Py_ssize_t>(input.shape(),input.shape()+input.ndim())!=shape||
       reinterpret_cast<std::uintptr_t>(input.data())%alignof(T))throw nb::value_error("color requires prepared aligned native C storage");
    const auto* data=static_cast<const T*>(input.data());auto* result=output.mutable_data();const auto count=std::size_t(input.size()/3);
    unsigned flags;
    {nb::gil_scoped_release release;flags=slimcv::detail::color_transform_status_into(data,result,count,static_cast<slimcv::ColorTransform>(operation));}
    return nb::make_tuple(output,flags);
}
}
void bind_color_status(nb::module_& module){
    // Required third argument leaves the historical two-argument overload intact.
    module.def("color_transform",[](const slimcv::bindings::array& input,int operation,bool capture_status){
        if(!capture_status)throw nb::value_error("capture_status must be True");
        if(input.dtype().char_()=='f')return transform<float>(input,operation);
        if(input.dtype().char_()=='d')return transform<double>(input,operation);
        throw nb::type_error("color status requires float32 or float64");
    },nb::arg("image").noconvert(),nb::arg("operation"),nb::arg("capture_status"));
}
