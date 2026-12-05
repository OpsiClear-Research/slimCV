#include "slimcv/projective.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
namespace nb = nanobind;
namespace {
nb::tuple apply(slimcv::bindings::array_t<double,0> points,slimcv::bindings::array_t<double,0> matrix) {
    slimcv::bindings::check_array_storage_with_buffers(points);
    slimcv::bindings::check_array_storage_with_buffers(matrix);
    if(points.ndim()!=2 || matrix.ndim()!=2 || matrix.shape(0)!=matrix.shape(1) || matrix.shape(0)!=points.shape(1)+1 || points.shape(1)<1)
        throw nb::value_error("projective coordinate/matrix shape mismatch");
    if(!slimcv::bindings::is_native_byteorder(points) || !slimcv::bindings::is_native_byteorder(matrix))
        throw nb::type_error("projective native float64 views required");
    const Py_ssize_t out_shape[]{points.shape(0),points.shape(1)};
    const Py_ssize_t mat_shape[]{matrix.shape(0),matrix.shape(1)};
    const Py_ssize_t p_s0=points.strides(0),p_s1=points.strides(1);
    const Py_ssize_t m_s0=matrix.strides(0),m_s1=matrix.strides(1);
    const auto f64=slimcv::bindings::dtype::of<double>();
    auto output=slimcv::bindings::empty_c_array<double>(out_shape);
    slimcv::bindings::revalidate_array(points,f64,out_shape,2,false,false,false,true,"projective points changed during allocation");
    slimcv::bindings::revalidate_array(matrix,f64,mat_shape,2,false,false,false,true,"projective matrix changed during allocation");
    if(points.strides(0)!=p_s0 || points.strides(1)!=p_s1 || matrix.strides(0)!=m_s0 || matrix.strides(1)!=m_s1)
        throw nb::value_error("projective strides changed during allocation");
    const auto* p_data=points.data();
    const auto* m_data=matrix.data();
    auto* out_data=static_cast<double*>(output.mutable_data());
    const auto rows=std::size_t(out_shape[0]),cols=std::size_t(out_shape[1]);
    bool provider;
    {nb::gil_scoped_release release;
    provider=slimcv::projective_apply_checked_into(p_data,p_s0,p_s1,m_data,m_s0,m_s1,out_data,rows,cols);}
    return nb::make_tuple(output,provider);
}
}
void bind_projective(nb::module_& module) {
    module.def("projective_apply",[](slimcv::bindings::array_t<double,0> points,slimcv::bindings::array_t<double,0> matrix){nb::object output=apply(points,matrix)[0];return output;},
        nb::arg("points").noconvert(),nb::arg("matrix").noconvert());
    module.def("projective_apply_checked",&apply,
        nb::arg("points").noconvert(),nb::arg("matrix").noconvert());
}
