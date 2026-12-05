#include "slimcv/join_segmentations.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;
namespace {
slimcv::JoinType type(const slimcv::bindings::dtype& d) {
    if((d.kind()!='i' && d.kind()!='u' && d.kind()!='f') || (d.kind()=='f' && d.itemsize()!=8))throw nb::type_error("join stage dtype unsupported");
    if(!slimcv::bindings::is_native_byteorder(d))throw nb::value_error("join stage requires native byte order");
    return {unsigned(d.itemsize()),d.kind()=='i',d.kind()=='f'};
}
slimcv::JoinType input(const slimcv::bindings::array& a) {
    slimcv::bindings::check_array_storage(a);
    if(!(a.flags()&slimcv::bindings::array::c_style))throw nb::value_error("join stage requires C-order input");
    return type(a.dtype());
}
std::vector<Py_ssize_t> shape(const slimcv::bindings::array& a){return {a.shape(),a.shape()+a.ndim()};}
}
void bind_join_segmentations(nb::module_& m) {
    m.def("join_encode",[](const slimcv::bindings::array& left,const slimcv::bindings::array& right,std::uint64_t factor,slimcv::bindings::dtype product,slimcv::bindings::dtype sum){
        auto lt=input(left),rt=input(right),mt=type(product),et=type(sum);
        const auto left_shape=shape(left),right_shape=shape(right);
        const auto left_dtype=left.dtype(),right_dtype=right.dtype();
        if(left_shape!=right_shape)throw nb::value_error("join stage shape mismatch");
        auto out=slimcv::bindings::empty_c_array(sum,left_shape.data(),int(left_shape.size()));
        slimcv::bindings::revalidate_array(left,left_dtype,left_shape.data(),Py_ssize_t(left_shape.size()),true,false,false,false,"join left changed during allocation");
        slimcv::bindings::revalidate_array(right,right_dtype,right_shape.data(),Py_ssize_t(right_shape.size()),true,false,false,false,"join right changed during allocation");
        const auto* lp=left.data();const auto* rp=right.data();const auto count=left.size();auto* op=out.mutable_data();
        {nb::gil_scoped_release release;slimcv::join_encode(lp,lt,rp,rt,count,factor,mt,et,op);}
        return out;
    });
    m.def("join_divmod",[](const slimcv::bindings::array& labels,std::uint64_t factor,slimcv::bindings::dtype result){
        auto lt=input(labels),dt=type(result);
        const auto l_shape=shape(labels);const auto l_dtype=labels.dtype();
        auto quotient=slimcv::bindings::empty_c_array(result,l_shape.data(),int(l_shape.size()));
        auto remainder=slimcv::bindings::empty_c_array(result,l_shape.data(),int(l_shape.size()));
        slimcv::bindings::revalidate_array(labels,l_dtype,l_shape.data(),Py_ssize_t(l_shape.size()),true,false,false,false,"join labels changed during allocation");
        const auto* lp=labels.data();const auto count=labels.size();
        auto* qp=quotient.mutable_data();auto* rp=remainder.mutable_data();
        {nb::gil_scoped_release release;slimcv::join_divmod(lp,lt,count,factor,dt,qp,rp);}
        return nb::make_tuple(quotient,remainder);
    });
}
