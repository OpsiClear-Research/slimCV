#include "slimcv/footprint_shapes.hpp"
#include "slimcv/footprint_decomposition.hpp"
#include "slimcv/footprint_dense.hpp"
#include "slimcv/morphology.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <vector>
namespace nb = nanobind;
namespace {
using namespace slimcv::bindings;
void dense(const slimcv::bindings::array& a){
    check_array_storage(a);
    if(!(a.flags()&slimcv::bindings::array::c_style))throw nb::value_error("prepared footprint must be C-contiguous");
}
void u8(const slimcv::bindings::array& a){
    dense(a);
    if(a.dtype().kind()!='u'||a.itemsize()!=1)throw nb::type_error("prepared mask requires uint8");
}
slimcv::FootprintConstBytes source(const slimcv::bindings::array& a){return {a.data(),std::size_t(a.nbytes())};}
slimcv::FootprintBytes target(slimcv::bindings::array& a){
    if(!a.writeable())throw nb::value_error("footprint output read-only");
    return {a.mutable_data(),std::size_t(a.nbytes())};
}
}
void bind_footprint_shapes(nb::module_& m){
    m.attr("footprint_shapes_interface")=slimcv::footprint_shapes_interface;
    m.def("footprint_shapes_check",&check_array_storage,nb::arg("array").noconvert());
    m.def("footprint_shapes_full_mask",[](std::vector<Py_ssize_t> shape){
        for(auto size:shape)if(size<0)throw nb::value_error("negative mask dimension");
        auto result=empty_c_array<std::uint8_t>(shape.data(),static_cast<int>(shape.size()));const unsigned char zero=0,one=1;
        const auto count=std::size_t(result.size());auto* data=result.mutable_data();
        {optional_gil_release release(count>=4096);slimcv::footprint_dense_into(data,count,1,&zero,&one,nullptr,0,slimcv::DenseFootprint::rectangle,0);}return result;
    });
    m.def("footprint_shapes_cross",[](std::size_t vertical,std::size_t horizontal){
        if(vertical>std::size_t(PY_SSIZE_T_MAX/2)||horizontal>std::size_t(PY_SSIZE_T_MAX/2))throw nb::value_error("cross shape overflows");
        const Py_ssize_t shape[]{Py_ssize_t(2*vertical+1),Py_ssize_t(2*horizontal+1)};
        auto result=empty_c_array<std::uint8_t>(shape);
        const unsigned char zero=0,one=1;auto* data=result.mutable_data();
        optional_gil_release release(result.size()>=4096);slimcv::footprint_element_into(data,1,&zero,&one,2,2,0,0,vertical,horizontal);return result;
    });
    m.def("footprint_shapes_ellipse",[](std::size_t rows,std::size_t cols,double h,double w){
        if(rows>std::size_t(PY_SSIZE_T_MAX)||cols>std::size_t(PY_SSIZE_T_MAX))throw nb::value_error("ellipse shape overflows");
        const Py_ssize_t shape[]{Py_ssize_t(rows),Py_ssize_t(cols)};
        auto result=empty_c_array<std::uint8_t>(shape);auto out=target(result);
        {optional_gil_release release(result.size()>=4096);slimcv::footprint_shapes_ellipse(out,rows,cols,h,w);}return result;
    });
    m.def("footprint_shapes_hull",[](slimcv::bindings::array input){
        u8(input);if(input.ndim()!=2)throw nb::value_error("hull requires 2D");
        auto result=empty_c_array<std::uint8_t>(input.shape(),2);
        u8(input);
        if(!shapes_equal(input,result))throw nb::value_error("hull input changed during allocation");
        auto out=target(result);auto in=source(input);
        {optional_gil_release release(result.size()>=4096);slimcv::footprint_shapes_hull(in,out,std::size_t(input.shape(0)),std::size_t(input.shape(1)));}return result;
    },nb::arg("input").noconvert());
    m.def("footprint_shapes_l1",[](slimcv::bindings::array x,slimcv::bindings::array y,slimcv::bindings::array z,double radius,bool inclusive){
        const auto f64=slimcv::bindings::dtype::of<double>();
        for(const auto* a:{&x,&y,&z}){
            dense(*a);
            if(a->dtype().kind()!='f'||a->itemsize()!=8||!a->dtype().is(f64))throw nb::type_error("mgrid requires native float64");
            if(!is_aligned(*a))throw nb::value_error("mgrid must be aligned");
        }
        if(x.ndim()!=3||!shapes_equal(x,y)||!shapes_equal(x,z))throw nb::value_error("mgrid shapes differ");
        auto result=empty_c_array<std::uint8_t>(x.shape(),3);
        for(const auto* a:{&x,&y,&z}){
            dense(*a);
            if(!a->dtype().is(f64)||!is_aligned(*a)||!shapes_equal(*a,result))throw nb::value_error("mgrid changed during allocation");
        }
        const auto a=source(x),b=source(y),c=source(z);auto out=target(result);
        {optional_gil_release release(result.size()>=4096);slimcv::footprint_shapes_l1(a,b,c,out,std::size_t(x.size()),radius,inclusive);}return result;
    },nb::arg("x").noconvert(),nb::arg("y").noconvert(),nb::arg("z").noconvert(),nb::arg("radius"),nb::arg("inclusive")=true);
    m.def("footprint_shapes_l1",[](nb::int_ value){
        if(!PyLong_CheckExact(value.ptr()))throw nb::type_error("integer octahedron requires exact int");
        const auto radius=nb::cast<std::size_t>(value);
        const auto n=slimcv::footprint_shapes_octahedron_axis(radius);
        if(n>std::size_t(PY_SSIZE_T_MAX))throw nb::value_error("octahedron shape overflows");
        const Py_ssize_t shape[]{Py_ssize_t(n),Py_ssize_t(n),Py_ssize_t(n)};
        auto result=empty_c_array<std::uint8_t>(shape);
        auto output=target(result);
        {optional_gil_release release(result.size()>=4096);slimcv::footprint_shapes_octahedron(output,radius);}return result;
    },nb::arg("radius").noconvert());
    m.def("footprint_shapes_atoms",[](slimcv::bindings::array mask,slimcv::bindings::array output,slimcv::bindings::array zero,slimcv::bindings::array one){
        u8(mask);for(const auto* a:{&output,&zero,&one}){dense(*a);if(a->dtype().has_fields()||has_object(a->dtype()))throw nb::type_error("reference-free atoms required");}
        if(mask.size()!=output.size()||zero.size()!=1||one.size()!=1||!zero.dtype().is(output.dtype())||!one.dtype().is(output.dtype()))throw nb::value_error("footprint atoms mismatch");
        // Dtype metadata lookups above can dispatch Python. Recheck afterward.
        u8(mask);for(const auto* a:{&output,&zero,&one})dense(*a);
        if(spans_overlap(mask,output)||spans_overlap(zero,output)||spans_overlap(one,output))throw nb::value_error("footprint atoms output overlaps input");
        auto in=source(mask),a=source(zero),b=source(one);auto out=target(output);const auto n=std::size_t(mask.size()),item=std::size_t(output.itemsize());
        optional_gil_release release(n>=4096);slimcv::footprint_shapes_atoms(in,out,a,b,n,item);
    },nb::arg("mask").noconvert(),nb::arg("output").noconvert(),nb::arg("zero").noconvert(),nb::arg("one").noconvert());
    m.def("footprint_shapes_cross_plan",[](slimcv::bindings::array_t<std::ptrdiff_t,slimcv::bindings::array::c_style> sums,std::size_t height){
        dense(sums);if(sums.ndim()!=1)throw nb::value_error("cross sums must be 1D");
        // C-contiguous does not imply alignment. The inherited typed stage
        // reads ptrdiff_t directly; ordinary owned SUM preparation is aligned.
        if(!is_aligned(sums))
            throw nb::value_error("cross sums must be aligned");
        std::vector<slimcv::FootprintCross> plan;
        {optional_gil_release release(sums.size()>=4096);plan=slimcv::footprint_cross_sums(sums.data(),std::size_t(sums.size()),height);}
        nb::list output;for(auto p:plan)output.append(nb::make_tuple(p.vertical,p.horizontal,p.repetitions));return output;
    },nb::arg("sums").noconvert(),nb::arg("height"));
    m.def("footprint_shapes_dilate",[](slimcv::bindings::array image,slimcv::bindings::array footprint,slimcv::bindings::array output){
        for(const auto* a:{&image,&footprint,&output}){dense(*a);if(a->dtype().kind()!='b'||a->itemsize()!=1)throw nb::type_error("prepared dilation requires bool");}
        if(image.ndim()<1||image.ndim()!=footprint.ndim()||!shapes_equal(image,output))throw nb::value_error("dilation shapes differ");
        if(spans_overlap(image,output)||spans_overlap(footprint,output))throw nb::value_error("footprint dilation output overlaps input");
        std::vector<std::size_t> shape;for(Py_ssize_t d=0;d<image.ndim();++d)shape.push_back(std::size_t(image.shape(d)));
        slimcv::MorphologyFootprint fp;fp.scipy_separable=true;
        const auto* bytes=static_cast<const unsigned char*>(footprint.data());
        std::vector<std::ptrdiff_t> point(std::size_t(footprint.ndim()));
        for(std::size_t i=0;i<std::size_t(footprint.size());++i){
            if(!bytes[i]){fp.scipy_separable=false;continue;}
            auto index=i;
            for(auto d=footprint.ndim();d-->0;){const auto n=std::size_t(footprint.shape(d));point[std::size_t(d)]=std::ptrdiff_t(index%n)-std::ptrdiff_t(n/2);index/=n;}
            fp.offsets.insert(fp.offsets.end(),point.begin(),point.end());
        }
        if(fp.offsets.empty())throw nb::value_error("All-zero footprint is not supported.");
        auto out=target(output);const auto* in=image.data();
        optional_gil_release release(image.size()>=4096);slimcv::morphology_into(in,out.data,slimcv::PixelType::boolean,slimcv::PixelType::boolean,shape,{fp},slimcv::MorphologyOp::dilation,slimcv::MorphologyMode::reflect,0);
    },nb::arg("image").noconvert(),nb::arg("footprint").noconvert(),nb::arg("output").noconvert());
}
