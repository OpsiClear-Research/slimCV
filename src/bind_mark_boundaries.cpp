#include "slimcv/mark_boundaries.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstring>
#include <algorithm>
#include <limits>
namespace nb = nanobind;
namespace slimcv::detail {
std::size_t mark_boundaries_source_size(const ComponentsView&,int);
}
namespace {
using namespace slimcv;
void storage(const slimcv::bindings::array& a){
    bindings::check_array_storage(a);
}
ComponentsView view(const slimcv::bindings::array& a,bool image){
    if(!slimcv::bindings::is_exact_ndarray(a))throw nb::type_error("mark exact ndarray descriptor required");
    ComponentsView v;const auto k=a.dtype().kind();const auto n=a.itemsize();using P=PixelType;
    if(k=='b'&&n==1)v.type=P::boolean;
    else if(k=='f'&&n==2&&image){v.type=P::float32;v.half=true;}
    else if(k=='f'&&n==4)v.type=P::float32;
    else if(k=='f'&&n==8)v.type=P::float64;
    else if(k=='u')switch(n){case 1:v.type=P::uint8;break;case 2:v.type=P::uint16;break;case 4:v.type=P::uint32;break;case 8:v.type=P::uint64;break;default:throw nb::type_error("unsupported mark dtype");}
    else if(k=='i')switch(n){case 1:v.type=P::int8;break;case 2:v.type=P::int16;break;case 4:v.type=P::int32;break;case 8:v.type=P::int64;break;default:throw nb::type_error("unsupported mark dtype");}
    else throw nb::type_error("unsupported mark dtype");
    v.swap=!slimcv::bindings::is_native_byteorder(a.dtype());v.data=a.data();for(Py_ssize_t d=0;d<a.ndim();++d){v.shape.push_back(std::size_t(a.shape(d)));v.strides.push_back(a.strides(d));}storage(a);return v;
}
slimcv::bindings::array array(const MarkImage& image){std::vector<Py_ssize_t> shape(image.shape.begin(),image.shape.end()),strides;const auto bytes=pixel_size(image.type);for(auto s:image.strides)strides.push_back(Py_ssize_t(s*bytes));auto dtype=image.type==PixelType::float32?slimcv::bindings::dtype::of<float>():slimcv::bindings::dtype::of<double>();slimcv::bindings::array out(dtype,shape,strides);if(out.nbytes())std::memcpy(out.mutable_data(),image.data(),std::size_t(out.nbytes()));return out;}
void mask_storage(const slimcv::bindings::array& a){if(a.dtype().kind()!='b'||!slimcv::bindings::is_c_contiguous(a))throw nb::type_error("mark canonical mask required");bindings::check_array_storage(a);}
MarkMask mask(const slimcv::bindings::array& a){mask_storage(a);MarkMask out;for(Py_ssize_t d=0;d<a.ndim();++d)out.shape.push_back(std::size_t(a.shape(d)));out.values.resize(a.size());std::memcpy(out.values.data(),a.data(),out.values.size());for(auto& value:out.values)value=value!=0;return out;}
slimcv::bindings::array array(const MarkMask& value){std::vector<Py_ssize_t> shape(value.shape.begin(),value.shape.end());slimcv::bindings::array out(slimcv::bindings::dtype::of<bool>(),shape);if(!value.values.empty())std::memcpy(out.mutable_data(),value.values.data(),value.values.size());return out;}
}
void bind_mark_boundaries(nb::module_& m){
 // Source NumPy mapping.c uses this exact FORCECAST RHS boundary for a
 // non-array color, rather than Python np.asarray's different flag path.
 m.def("mark_boundaries_color",[](nb::object value,slimcv::bindings::dtype dtype){
    if(nb::isinstance<slimcv::bindings::array>(value))return nb::borrow<slimcv::bindings::array>(value);
    auto* descr = dtype.descr();
    Py_INCREF(descr);
    auto* result = PyArray_FromAny(value.ptr(), descr, 0, 0, NPY_ARRAY_FORCECAST, nullptr);
    if(!result)throw nb::python_error();
    return nb::steal<slimcv::bindings::array>(result);
 });
 m.def("mark_boundaries_prepare",[](const slimcv::bindings::array& image,bool subpixel,bool modern,int workers)->slimcv::bindings::array{
    auto v=view(image,true);
    if(!subpixel&&!v.half&&!v.swap&&v.type==PixelType::float32
        &&image.ndim()==3&&image.shape(2)==3&&(image.flags()&slimcv::bindings::array::c_style)){
        const auto n=detail::mark_boundaries_source_size(v,workers);
        const Py_ssize_t out_shape[]{image.shape(0),image.shape(1),3};
        auto out=bindings::empty_c_array<float>(out_shape);
        bindings::revalidate_array(image,slimcv::bindings::dtype::of<float>(),out_shape,3,true,false,false,false,"mark input changed during allocation");
        const auto* src=image.data();
        auto* destination=out.mutable_data();
        {nb::gil_scoped_release release;if(n)std::memcpy(destination,src,n*sizeof(float));}
        return out;
    }
    MarkImage out;
    {nb::gil_scoped_release release;out=mark_boundaries_prepare(v,subpixel,modern?MarkCubicProfile::scipy118:MarkCubicProfile::scipy115,workers);}
    return array(out);
 });
 m.def("mark_boundaries_mask",[](const slimcv::bindings::array& labels,int mode,std::uint64_t background,bool representable,int workers){if(mode<0||mode>3)throw nb::value_error("mark mode outside assessed range");auto v=view(labels,false);detail::FindBoundaryParameters p;p.mode=detail::FindBoundaryMode(mode);p.background_bits=background;p.background_representable=representable;MarkMask out;{nb::gil_scoped_release release;out=mark_boundaries_mask(v,p,workers);}return array(out);});
 m.def("mark_boundaries_count",[](const slimcv::bindings::array& input){mask_storage(input);const auto* values=static_cast<const std::uint8_t*>(input.data());std::size_t selected=0;for(Py_ssize_t i=0;i<input.size();++i)selected+=values[i]!=0;return selected;});
 m.def("mark_boundaries_outline",[](const slimcv::bindings::array& input){auto v=mask(input);MarkMask out;{nb::gil_scoped_release release;out=mark_boundaries_outline(v);}return array(out);});
 m.def("mark_boundaries_paint",[](slimcv::bindings::array image,const slimcv::bindings::array& selection,const slimcv::bindings::array& colors){
    auto v=view(image,true);
    const auto color_dtype=colors.dtype();
    if(v.half || v.swap || (v.type!=PixelType::float32 && v.type!=PixelType::float64)
        || !image.writeable() || !image.owndata() || !(colors.flags()&slimcv::bindings::array::c_style)
        || color_dtype.kind()!='f' || (colors.itemsize()!=4 && colors.itemsize()!=8)
        || !slimcv::bindings::is_native_byteorder(color_dtype))
        throw nb::value_error("mark prepared output/color storage required");
    if(reinterpret_cast<std::uintptr_t>(image.data())%std::size_t(image.itemsize()))
        throw nb::value_error("unaligned mark output pointer");
    for(auto& stride:v.strides) {
        if(stride%image.itemsize())throw nb::value_error("unaligned mark output stride");
        stride/=image.itemsize();
    }
    bindings::check_array_storage(colors);
    auto selected=mask(selection);
    MarkColor c;
    c.shape.clear();
    c.values.resize(colors.size());
    for(Py_ssize_t d=0;d<colors.ndim();++d)c.shape.push_back(std::size_t(colors.shape(d)));
    if(colors.itemsize()==4){
        const auto* p=static_cast<const unsigned char*>(colors.data());
        for(std::size_t i=0;i<c.values.size();++i) {
            float value;
            std::memcpy(&value,p+i*sizeof(value),sizeof(value));
            c.values[i]=value;
        }
    }else if(!c.values.empty()){
        std::memcpy(c.values.data(),colors.data(),c.values.size()*sizeof(double));
    }
    auto* output=image.mutable_data();
    const auto count=std::size_t(image.size());
    {nb::gil_scoped_release release;mark_boundaries_paint_into(output,v.type,v.shape,v.strides,count,selected,c);}
    return true;
 });
}
