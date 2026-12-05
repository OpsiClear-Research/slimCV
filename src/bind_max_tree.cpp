#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include "slimcv/max_tree.hpp"
#include "max_tree_stages.hpp"
#include "bind_helpers.hpp"
#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace stages=slimcv::max_tree_stages;
namespace bindings=slimcv::bindings;
namespace {
struct Count {std::uint64_t attempted=0,completed=0;};
// Python entry/return holds the GIL. These test-observable counters are not a
// worker pool/state; resetting them requires callers to have no calls in flight.
std::array<Count,6> counts{};
const char* names[]={"aggregate","build","area","extension","filter","maxima"};

slimcv::bindings::array array(nb::handle object,int ndim=-1,bool either=false) {
    if(!nb::isinstance<slimcv::bindings::array>(object))throw nb::type_error("max-tree buffers must be NumPy arrays");
    auto a=nb::borrow<slimcv::bindings::array>(object);
    if((ndim>=0 && a.ndim()!=ndim) || !a.writeable() ||
       !(a.flags()&(either?(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style):slimcv::bindings::array::c_style)))
        throw nb::value_error("max-tree buffers require writable dense native arrays of the declared rank");
    if(!a.itemsize() || !bindings::is_aligned(a) || !bindings::is_native_byteorder(a.dtype()))
        throw nb::value_error("max-tree buffers must be naturally aligned and native endian");
    bindings::check_array_storage(a);
    return a;
}
template<class T> slimcv::bindings::array typed(nb::handle object,int ndim=1,bool either=false) {
    auto a=array(object,ndim,either);
    if(!a.dtype().equal(slimcv::bindings::dtype::of<T>()))throw nb::type_error("max-tree buffer dtype mismatch");
    return a;
}
void require_disjoint_outputs(std::initializer_list<const slimcv::bindings::array*> writers,
                              std::initializer_list<const slimcv::bindings::array*> readers) {
    for(const auto* it=writers.begin(); it!=writers.end(); ++it) {
        for(const auto* jt=it+1; jt!=writers.end(); ++jt) {
            if(bindings::spans_overlap(**it,**jt))
                throw nb::value_error("max-tree writable output buffers must not overlap");
        }
        for(const auto* r:readers) {
            if(bindings::spans_overlap(**it,*r))
                throw nb::value_error("max-tree output buffer overlaps input");
        }
    }
}
slimcv::MaxTreeType type(const slimcv::bindings::array& a) {
#define TYPE(code,T) if(a.dtype().equal(slimcv::bindings::dtype::of<T>()))return slimcv::MaxTreeType::code;
    TYPE(u8,std::uint8_t) TYPE(u16,std::uint16_t) TYPE(u32,std::uint32_t) TYPE(u64,std::uint64_t)
    TYPE(i8,std::int8_t) TYPE(i16,std::int16_t) TYPE(i32,std::int32_t) TYPE(i64,std::int64_t)
    TYPE(f32,float) TYPE(f64,double)
#undef TYPE
    throw nb::type_error("max-tree requires one of ten native real dtypes");
}
stages::Image image(const slimcv::bindings::array& a) {return {a.data(),type(a),static_cast<std::size_t>(a.size())};}
template<class T> slimcv::MaxTreeSpan<const T> read(const slimcv::bindings::array& a) {return {static_cast<const T*>(a.data()),static_cast<std::size_t>(a.size())};}
template<class T> slimcv::MaxTreeSpan<T> write(const slimcv::bindings::array& a) {return {static_cast<T*>(const_cast<void*>(a.data())),static_cast<std::size_t>(a.size())};}
stages::Tree tree(const slimcv::bindings::array& parent,const slimcv::bindings::array& order) {return {read<std::int64_t>(parent),read<std::int64_t>(order)};}
stages::Coordinates coordinates(const slimcv::bindings::array& a) {
    if(a.ndim()!=2 || a.strides(0)<0 || a.strides(1)<0 || a.strides(0)%8 || a.strides(1)%8)throw nb::value_error("invalid max-tree coordinate strides");
    return {static_cast<double*>(const_cast<void*>(a.data())),static_cast<std::size_t>(a.size()),static_cast<std::size_t>(a.shape(1)),static_cast<std::size_t>(a.strides(0)/8),static_cast<std::size_t>(a.strides(1)/8)};
}
struct Stamp {
    slimcv::bindings::array value;slimcv::bindings::dtype dtype;const void* pointer;Py_ssize_t size;int flags;
    std::vector<Py_ssize_t> shape,strides;
    explicit Stamp(slimcv::bindings::array a):value(std::move(a)),dtype(value.dtype()),pointer(value.data()),size(value.nbytes()),flags(value.flags()),shape(value.shape(),value.shape()+value.ndim()),strides(value.strides(),value.strides()+value.ndim()) {}
    void verify() const {
        if(value.data()!=pointer || value.nbytes()!=size || !bindings::shapes_equal(value,shape.data(),Py_ssize_t(shape.size())))
            throw nb::value_error("array storage changed during scalar conversion");
        if(!value.dtype().is(dtype) || value.flags()!=flags)
            throw nb::value_error("array dtype/flags changed during scalar conversion");
        for(Py_ssize_t d=0;d<value.ndim();++d)if(value.strides(d)!=strides[std::size_t(d)])
            throw nb::value_error("array metadata changed during scalar conversion");
        bindings::check_array_storage(value);
    }
};
long integer(nb::handle value) {
    nb::object index=nb::steal<nb::object>(PyNumber_Index(value.ptr()));
    if(!index)throw nb::python_error();
    auto result=PyLong_AsLong(index.ptr());
    if(PyErr_Occurred())throw nb::python_error();
    return result;
}
double scalar(nb::handle value) {double result=PyFloat_AsDouble(value.ptr());if(PyErr_Occurred())throw nb::python_error();return result;}
}

void bind_max_tree(nb::module_& m) {
    m.attr("max_tree_interface")=slimcv::max_tree_interface;
    m.attr("max_tree_type_capabilities")=slimcv::max_tree_type_capabilities;
    m.attr("max_tree_operation_capabilities")=slimcv::max_tree_operation_capabilities;
    m.attr("max_tree_parallel_traversal")=slimcv::max_tree_parallel_traversal;
    m.attr("max_tree_stage_interface")=stages::interface;
    m.attr("max_tree_stage_capabilities")=stages::capabilities;
    m.def("max_tree_counts",[](bool reset) {
        nb::dict result;
        for(std::size_t i=0;i<counts.size();++i){nb::dict row;row["attempted"]=counts[i].attempted;row["completed"]=counts[i].completed;result[names[i]]=row;}
        if(reset)counts={};
        return result;
    },nb::arg("reset")=false);
    m.def("max_tree_run",[](nb::object input_obj,nb::object output_obj,nb::object parent_obj,nb::object order_obj,
        nb::object operation_obj,nb::object connectivity_obj,nb::object threshold_obj,bool provided) {
        ++counts[0].attempted;
        auto a=array(input_obj);auto dtype=type(a);
        if(a.ndim()!=2 && a.ndim()!=3)throw nb::value_error("prepared max-tree spatial rank must be 2 or 3");
        auto parent=typed<std::int64_t>(parent_obj,-1),order=typed<std::int64_t>(order_obj,1);
        std::array<Stamp,3> captured{{Stamp(a),Stamp(parent),Stamp(order)}};
        const auto operation=integer(operation_obj);
        if(operation<0 || operation>5)throw nb::value_error("invalid max-tree operation");
        const auto connectivity=provided?1:integer(connectivity_obj);
        if(connectivity<std::numeric_limits<int>::min() || connectivity>std::numeric_limits<int>::max())throw nb::value_error("connectivity exceeds C int");
        const double threshold=operation>=2?scalar(threshold_obj):0;
        for(const auto& stamp:captured)stamp.verify();
        slimcv::bindings::array out;
        if(operation) {
            out=operation==1?typed<std::uint64_t>(output_obj,-1):array(output_obj);
            if(operation!=1 && !out.dtype().equal(a.dtype()))throw nb::type_error("max-tree output dtype mismatch");
        }else if(!output_obj.is_none())throw nb::value_error("tree operation output must be None");
        if(provided) {
            if(operation) require_disjoint_outputs({&out},{&a,&parent,&order});
        } else if(operation) {
            require_disjoint_outputs({&out,&parent,&order},{&a});
        } else {
            require_disjoint_outputs({&parent,&order},{&a});
        }
        const auto n=static_cast<std::size_t>(a.size()),rank=static_cast<std::size_t>(a.ndim());
        if(n>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(8*rank))throw nb::value_error("max-tree workspace size overflow");
        const bool needs_sort_scratch=!provided && a.itemsize()>1;
        std::vector<std::int64_t> roots(provided?0:n),scratch(needs_sort_scratch?n:0),low(operation>=4?n*rank:0),high(operation>=4?n*rank:0);
        std::vector<std::uint64_t> inverted((operation==3 || operation==5)?(n*static_cast<std::size_t>(a.itemsize())+7)/8:0);
        std::vector<double> attribute(operation>=2?n:0);
        slimcv::MaxTreeImage input{a.data(),dtype,n,rank,{{1,1,1}}};
        for(std::size_t d=0;d<rank;++d)input.shape[d]=static_cast<std::size_t>(a.shape(Py_ssize_t(d)));
        slimcv::MaxTreeParameters params{slimcv::MaxTreeOperation(operation),int(connectivity),threshold};
        slimcv::MaxTreeWorkspace w{
            provided?slimcv::MaxTreeSpan<std::int64_t>{nullptr,0}:write<std::int64_t>(parent),
            provided?slimcv::MaxTreeSpan<std::int64_t>{nullptr,0}:write<std::int64_t>(order),
            {roots.data(),roots.size()},{needs_sort_scratch?scratch.data():nullptr,scratch.size()},
            {inverted.empty()?nullptr:inverted.data(),inverted.empty()?0:n},
            {attribute.data(),attribute.size()},{low.data(),low.size()},{high.data(),high.size()}};
        auto supplied=provided?slimcv::MaxTreeProvided{read<std::int64_t>(parent),read<std::int64_t>(order)}:slimcv::MaxTreeProvided{{nullptr,0},{nullptr,0}};
        slimcv::MaxTreeBuffer output{operation?const_cast<void*>(out.data()):nullptr,operation?static_cast<std::size_t>(out.size()):0};
        slimcv::MaxTreeResult result{};const char* unsupported=nullptr;
        {
            nb::gil_scoped_release release;
            // Unsupported prepared metadata is explicit; the owned wrapper may
            // then choose its source-provider stage route, never upstream.
            unsupported=slimcv::max_tree_ineligibility(input,params,w,output,supplied);
            if(!unsupported)result=slimcv::max_tree_into(input,params,w,output,supplied);
        }
        if(unsupported){PyErr_SetString(PyExc_NotImplementedError,unsupported);throw nb::python_error();}
        ++counts[0].completed;
        nb::dict info;info["tree_reused"]=result.tree_reused;info["preparation_workers"]=result.preparation_workers;return info;
    },nb::arg("image"),nb::arg("output").none(),nb::arg("parent"),nb::arg("traverser"),nb::arg("operation"),nb::arg("connectivity"),nb::arg("threshold"),nb::arg("provided")=false);
    m.def("max_tree_build_stage",[](nb::object a0,nb::object a1,nb::object a2,nb::object a3,nb::object a4,nb::object a5,nb::object a6,nb::object a7) {
        ++counts[1].attempted;
        auto a=array(a0,1),mask=typed<std::uint8_t>(a1),structure=typed<std::int32_t>(a2),shape=typed<std::int32_t>(a3),points=typed<std::int32_t>(a4,2),parent=typed<std::int64_t>(a5),order=typed<std::int64_t>(a6),roots=typed<std::int64_t>(a7);
        require_disjoint_outputs({&parent,&roots},{&a,&mask,&structure,&shape,&points,&order});
        auto input=image(a);auto msk=read<std::uint8_t>(mask);auto st=read<std::int32_t>(structure);auto sh=read<std::int32_t>(shape);auto pt=read<std::int32_t>(points);auto p=write<std::int64_t>(parent);auto s=read<std::int64_t>(order);auto r=write<std::int64_t>(roots);
        {nb::gil_scoped_release release;stages::build(input,msk,st,sh,pt,p,s,r);}
        ++counts[1].completed;
    });
    m.def("max_tree_area_stage",[](nb::object a0,nb::object a1,nb::object a2,nb::object a3) {
        ++counts[2].attempted;
        auto a=array(a0,1),p=typed<std::int64_t>(a1),s=typed<std::int64_t>(a2),attribute=typed<double>(a3);
        require_disjoint_outputs({&attribute},{&a,&p,&s});
        auto input=image(a);auto supplied=tree(p,s);auto attr=write<double>(attribute);
        {nb::gil_scoped_release release;stages::area(input,supplied,attr);}
        ++counts[2].completed;
    });
    m.def("max_tree_extension_stage",[](nb::object a0,nb::object a1,nb::object a2,nb::object a3,nb::object a4,nb::object a5,nb::object a6) {
        ++counts[3].attempted;
        auto a=array(a0,1),shape=typed<std::int32_t>(a1),p=typed<std::int64_t>(a2),s=typed<std::int64_t>(a3),attribute=typed<double>(a4),low=typed<double>(a5,2,true),high=typed<double>(a6,2,true);
        if(low.shape(0)!=a.size() || high.shape(0)!=a.size())throw nb::value_error("coordinate row count mismatch");
        require_disjoint_outputs({&attribute,&low,&high},{&a,&shape,&p,&s});
        auto input=image(a);auto sh=read<std::int32_t>(shape);auto supplied=tree(p,s);auto attr=write<double>(attribute);auto lo=coordinates(low);auto hi=coordinates(high);
        {nb::gil_scoped_release release;stages::extension(input,sh,supplied,attr,lo,hi);}
        ++counts[3].completed;
    });
    m.def("max_tree_filter_stage",[](nb::object a0,nb::object a1,nb::object a2,nb::object a3,nb::object a4,nb::object threshold_obj) {
        ++counts[4].attempted;
        auto a=array(a0,1),output=array(a1,1),p=typed<std::int64_t>(a2),s=typed<std::int64_t>(a3),attribute=typed<double>(a4);
        if(!a.dtype().equal(output.dtype()))throw nb::type_error("direct-filter output dtype mismatch");
        std::array<Stamp,5> captured{{Stamp(a),Stamp(output),Stamp(p),Stamp(s),Stamp(attribute)}};
        const double threshold=scalar(threshold_obj);
        for(const auto& stamp:captured)stamp.verify();
        require_disjoint_outputs({&output},{&a,&p,&s,&attribute});
        auto input=image(a);auto supplied=tree(p,s);auto attr=read<double>(attribute);
        slimcv::MaxTreeBuffer out{const_cast<void*>(output.data()),static_cast<std::size_t>(output.size())};
        {nb::gil_scoped_release release;stages::direct_filter(input,out,supplied,attr,threshold);}
        ++counts[4].completed;
    });
    m.def("max_tree_maxima_stage",[](nb::object a0,nb::object a1,nb::object a2,nb::object a3) {
        ++counts[5].attempted;
        auto a=array(a0,1),output=typed<std::uint64_t>(a1),p=typed<std::int64_t>(a2),s=typed<std::int64_t>(a3);
        require_disjoint_outputs({&output},{&a,&p,&s});
        auto input=image(a);auto out=write<std::uint64_t>(output);auto supplied=tree(p,s);
        {nb::gil_scoped_release release;stages::local_maxima(input,out,supplied);}
        ++counts[5].completed;
    });
}
