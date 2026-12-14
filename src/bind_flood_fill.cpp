#include "slimcv/flood_fill.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstring>
#include <limits>
namespace slimcv::detail {
using FloodIndex = std::ptrdiff_t;
FloodIndex flood_mask_layout(const FloodGeometry&, FloodMask&, std::vector<std::vector<FloodIndex>>&, int&);
template<class T>
void flood_mask_into(const T*, const FloodGeometry&, bool, T, T, const FloodMask&,
                     const std::vector<std::vector<FloodIndex>>&, int, std::uint8_t*, FloodIndex);
}
namespace nb = nanobind;
namespace {
template<class T>
void run(const slimcv::bindings::array& a, const slimcv::bindings::dtype& dtype, const slimcv::FloodGeometry& g,
         bool tol, const nb::object& low, const nb::object& high, const slimcv::FloodMask& layout,
         const std::vector<std::vector<std::ptrdiff_t>>& neighbors, int conn,
         const slimcv::bindings::ValidatedView& output, std::ptrdiff_t count) {
    const auto minimum=tol?nb::cast<T>(low):T{},maximum=tol?nb::cast<T>(high):T{};
    slimcv::bindings::check_array_storage_with_buffers(a);
    if(!a.dtype().is(dtype)||a.ndim()!=Py_ssize_t(g.shape.size())||
       !std::equal(g.shape.begin(),g.shape.end(),a.shape())||
       !std::equal(g.strides.begin(),g.strides.end(),a.strides()))
        throw nb::value_error("flood image layout changed during allocation or tolerance conversion");
    output.validate();
    auto* destination = static_cast<std::uint8_t*>(output.mutable_data());
    const auto* data=static_cast<const T*>(a.data());
    nb::gil_scoped_release release;
    slimcv::detail::flood_mask_into(data,g,tol,minimum,maximum,layout,neighbors,conn,destination,count);
}
struct AssignmentView {
    const char* pointer;
    std::vector<Py_ssize_t> dimensions,steps;
    Py_ssize_t count,bytes;
    int layout;
    const char* data() const {return pointer;}
    Py_ssize_t ndim() const {return Py_ssize_t(dimensions.size());}
    Py_ssize_t shape(Py_ssize_t axis) const {return dimensions[axis];}
    Py_ssize_t strides(Py_ssize_t axis) const {return steps[axis];}
    Py_ssize_t size() const {return count;}
    Py_ssize_t itemsize() const {return bytes;}
    int flags() const {return layout;}
};
AssignmentView assignment_view(const slimcv::bindings::array& a){
    return {static_cast<const char*>(a.data()),{a.shape(),a.shape()+a.ndim()},
            {a.strides(),a.strides()+a.ndim()},a.size(),a.itemsize(),a.flags()};
}
// Conservative positive byte intervals exclude live input/output aliases.
// Unsupported descriptors retain the ordered element-by-element fallback.
bool positive_interval(const AssignmentView& a,std::uintptr_t& begin,std::uintptr_t& end){
    const auto limit=std::uintptr_t(std::numeric_limits<Py_ssize_t>::max());
    auto span=std::uintptr_t(a.itemsize());
    for(Py_ssize_t axis=0;axis<a.ndim();++axis){
        if(a.shape(axis)<=0||a.strides(axis)<0)return false;
        const auto n=std::uintptr_t(a.shape(axis)-1),step=std::uintptr_t(a.strides(axis));
        if(n&&step>(limit-span)/n)return false;
        span+=n*step;
    }
    begin=reinterpret_cast<std::uintptr_t>(a.data());
    if(span>std::numeric_limits<std::uintptr_t>::max()-begin)return false;
    end=begin+span;return true;
}
void next_mask_line(const AssignmentView& mask,Py_ssize_t inner,
                    std::vector<Py_ssize_t>& index,Py_ssize_t& base){
    for(Py_ssize_t axis=mask.ndim();axis-->0;){
        if(axis==inner)continue;
        if(++index[axis]<mask.shape(axis)){base+=mask.strides(axis);return;}
        index[axis]=0;base-=(mask.shape(axis)-1)*mask.strides(axis);
    }
}
Py_ssize_t selected_count(const AssignmentView& mask){
    const auto* flags=static_cast<const char*>(mask.data());
    if(!mask.ndim())return flags[0]!=0;
    if(mask.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style))
        return std::count_if(flags,flags+mask.size(),[](char value){return value!=0;});
    auto inner=mask.ndim()-1;
    if(mask.strides(inner)!=1){inner=0;if(mask.strides(inner)!=1)return -1;}
    const auto width=mask.shape(inner),lines=mask.size()/width;
    std::vector<Py_ssize_t> index(mask.ndim(),0);
    Py_ssize_t base=0,selected=0;
    for(Py_ssize_t line=0;line<lines;++line){
        selected+=std::count_if(flags+base,flags+base+width,[](char value){return value!=0;});
        if(line+1<lines)next_mask_line(mask,inner,index,base);
    }
    return selected;
}
bool assign_disjoint_runs(const AssignmentView& output,const AssignmentView& mask,
                          const AssignmentView& values,char* destination){
    if(!output.size()||!(output.flags()&slimcv::bindings::array::c_style))return false;
    std::uintptr_t ob,oe,mb,me,vb,ve;
    if(!positive_interval(output,ob,oe)||!positive_interval(mask,mb,me)||
       !(oe<=mb||me<=ob))return false;
    // No store can change mask/RHS and this synchronous path has no callback.
    // Admit the exact count first. A mismatch keeps the original partial writes
    // before its error, rather than failing early or buffering aliased inputs.
    const auto selected=selected_count(mask);
    if(selected<0||selected!=values.size())return false;
    if(selected==0)return true;
    if(output.ndim()==0)return false;
    if(!positive_interval(values,vb,ve)||!(oe<=vb||ve<=ob))return false;
    const auto* replacement=static_cast<const char*>(values.data());
    if(selected==output.size()){
        std::memcpy(destination,replacement,std::size_t(oe-ob));return true;
    }
    const auto inner=output.ndim()-1,width=output.shape(inner);
    const auto lines=output.size()/width,step=mask.strides(inner);
    const auto bytes=std::size_t(output.itemsize()),row_bytes=std::size_t(width)*bytes;
    const auto* flags=static_cast<const char*>(mask.data());
    std::vector<Py_ssize_t> index(mask.ndim(),0);Py_ssize_t base=0;
    for(Py_ssize_t line=0;line<lines;++line){
        for(Py_ssize_t x=0;x<width;){
            while(x<width&&!flags[base+x*step])++x;
            if(x==width)break;
            const auto first=x;
            if(step==1){
                const auto* row=flags+base;
                const auto* stop=static_cast<const char*>(std::memchr(row+x,0,std::size_t(width-x)));
                x=stop?stop-row:width;
            }else while(x<width&&flags[base+x*step])++x;
            if(x>first){const auto length=std::size_t(x-first)*bytes;
                std::memcpy(destination+std::size_t(line)*row_bytes+std::size_t(first)*bytes,
                            replacement,length);replacement+=length;}
        }
        if(line+1<lines)next_mask_line(mask,inner,index,base);
    }
    return true;
}

template<int Bytes>void assign_values(const AssignmentView& output,const AssignmentView& mask,
                                     const AssignmentView& values,char* destination){
    Py_ssize_t selected=0;
    const auto count=output.size();
    if(count){
      const auto rank=output.ndim();
      const auto width=rank?output.shape(rank-1):1;
      const auto lines=count/width;
      const auto target_step=rank?output.strides(rank-1):0;
      const auto flag_step=rank?mask.strides(rank-1):0;
      const Py_ssize_t bytes=Bytes?Bytes:output.itemsize();
      const auto* flags=static_cast<const char*>(mask.data());
      const auto* replacement=static_cast<const char*>(values.data());
      std::vector<Py_ssize_t> index(rank?rank-1:0,0);
      Py_ssize_t target_base=0,flag_base=0;
      // Keep logical C order, including F/reversed/zero strides and live
      // mask aliases. No buffered mask or parallel/SIMD store reordering:
      // each selected value is read immediately before its ordered copy.
      for(Py_ssize_t line=0;line<lines;++line){
        auto target=target_base,flag=flag_base;
        for(Py_ssize_t x=0;x<width;++x){
          if(flags[flag]){if(selected>=values.size())throw nb::value_error("flood assignment value count mismatch");
            std::memcpy(destination+target,replacement+selected*bytes,bytes);++selected;}
          if(x+1<width){target+=target_step;flag+=flag_step;}
        }
        if(line+1<lines)for(Py_ssize_t a=rank-1;a-->0;){
          if(++index[a]<output.shape(a)){target_base+=output.strides(a);flag_base+=mask.strides(a);break;}
          index[a]=0;
          target_base-=(output.shape(a)-1)*output.strides(a);
          flag_base-=(mask.shape(a)-1)*mask.strides(a);
        }
      }
    }
    if(selected!=values.size())throw nb::value_error("flood assignment value count mismatch");
}
}
void bind_flood_fill(nb::module_& m){
 m.def("flood_mask",[](slimcv::bindings::array a,std::vector<std::ptrdiff_t> seed,slimcv::bindings::array_t<std::uint8_t,slimcv::bindings::array::c_style> footprint,bool fortran,bool tol,nb::object low,nb::object high){
    slimcv::bindings::check_array_storage_with_buffers(a);
    slimcv::bindings::check_array_storage_with_buffers(footprint);
    slimcv::FloodGeometry g{{a.shape(),a.shape()+a.ndim()},{a.strides(),a.strides()+a.ndim()},std::move(seed),{footprint.shape(),footprint.shape()+footprint.ndim()},{footprint.data(),footprint.data()+footprint.size()},fortran};
    slimcv::FloodMask layout;
    std::vector<std::vector<std::ptrdiff_t>> neighbors;
    int conn = 0;
    const auto dtype=a.dtype();const char kind=dtype.kind();const auto bytes=a.itemsize();
    if(!slimcv::bindings::is_native_byteorder(dtype))throw nb::value_error("Big-endian buffer not supported on little-endian compiler");
    const auto count=slimcv::detail::flood_mask_layout(g,layout,neighbors,conn);
    auto shape=layout.shape;
    for(std::size_t i=0;i<shape.size();++i)shape[i]+=2*layout.padding[i];
    slimcv::bindings::array output(slimcv::bindings::dtype::of<std::uint8_t>(),shape,layout.strides);
    const slimcv::bindings::ValidatedView destination(output, output.dtype(), "flood mask changed during conversion",
                                                      {.writeable=true, .match_strides=true, .require_c_style=false});
#define CASE(K,N,T) if(kind==K&&bytes==N)run<T>(a,dtype,g,tol,low,high,layout,neighbors,conn,destination,count);else
    CASE('b',1,std::uint8_t) CASE('u',1,std::uint8_t) CASE('u',2,std::uint16_t) CASE('u',4,std::uint32_t)
    CASE('u',8,std::uint64_t) CASE('i',1,std::int8_t) CASE('i',2,std::int16_t)
    CASE('i',4,std::int32_t) CASE('i',8,std::int64_t) CASE('f',4,float) CASE('f',8,double)
    {if(kind=='f'&&bytes==2)throw nb::type_error("dtype of `image` is float16 which is not supported, try upcasting to float32");throw nb::type_error("No matching signature found");}
#undef CASE
    return output;
 },nb::arg("image").noconvert(),nb::arg("seed"),nb::arg("footprint").noconvert(),nb::arg("fortran"),nb::arg("tolerance"),nb::arg("low").none(),nb::arg("high").none());
 m.def("flood_assign",[](slimcv::bindings::array output,slimcv::bindings::array mask,slimcv::bindings::array values){
    if(!output.writeable())throw nb::value_error("assignment destination is read-only");
    if(output.ndim()!=mask.ndim()||output.itemsize()!=values.itemsize()||!values.owndata()||!(values.flags()&slimcv::bindings::array::c_style))throw nb::value_error("flood assignment descriptor mismatch");
    for(Py_ssize_t a=0;a<output.ndim();++a)if(output.shape(a)!=mask.shape(a))throw nb::value_error("flood mask shape mismatch");
    const auto kind=output.dtype().kind();
    if(output.dtype().has_fields()||!(kind=='b'||kind=='i'||kind=='u'||kind=='f'||kind=='c')||output.itemsize()>16)throw nb::type_error("flood assignment requires numeric POD dtype");
    if(mask.itemsize()!=1||mask.dtype().kind()!='b'||!output.dtype().is(values.dtype()))throw nb::type_error("flood assignment requires matching numeric dtype");
    slimcv::bindings::check_array_storage(output);
    slimcv::bindings::check_array_storage(mask);
    slimcv::bindings::check_array_storage(values);
    auto* destination=static_cast<char*>(output.mutable_data());
    const auto out_view=assignment_view(output),mask_view=assignment_view(mask),values_view=assignment_view(values);
    nb::gil_scoped_release release;
    if(assign_disjoint_runs(out_view,mask_view,values_view,destination))return;
    // Dispatch once so ordinary POD copies are fixed-size inline moves.
    // The generic path preserves any other descriptor admitted above.
    switch(out_view.itemsize()){
      case 1:return assign_values<1>(out_view,mask_view,values_view,destination);
      case 2:return assign_values<2>(out_view,mask_view,values_view,destination);
      case 4:return assign_values<4>(out_view,mask_view,values_view,destination);
      case 8:return assign_values<8>(out_view,mask_view,values_view,destination);
      case 16:return assign_values<16>(out_view,mask_view,values_view,destination);
      default:return assign_values<0>(out_view,mask_view,values_view,destination);
    }
 },nb::arg("output").noconvert(),nb::arg("mask").noconvert(),nb::arg("values").noconvert());
}
