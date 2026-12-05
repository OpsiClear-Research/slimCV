#include <slimcv/draw_multiblock_lbp.hpp>
#include "bind_helpers.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstring>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
slimcv::MultiblockLbpFloatView floating(const slimcv::bindings::array& a){
    if(a.dtype().kind()!='f')throw nb::type_error("LBP phase requires floating storage");
    bindings::check_array_storage(a);
    slimcv::CropView v;v.data=a.data();v.itemsize=std::size_t(a.itemsize());
    for(Py_ssize_t k=0;k<a.ndim();++k){v.shape.push_back(a.shape(k));v.strides.push_back(a.strides(k));}
    return {v,!bindings::is_native_byteorder(a.dtype())};
}
}
void bind_draw_multiblock_lbp(nb::module_& m){
    m.def("_lbp_prepare",[](const slimcv::bindings::array& a){
        bindings::check_array_storage(a);
        using P=slimcv::PixelType;P type;bool half=false;const auto k=a.dtype().kind();const auto n=a.itemsize();
        if(k=='b'&&n==1)type=P::boolean;
        else if(k=='f'){if(n==2){type=P::uint16;half=true;}else if(n==4)type=P::float32;else if(n==8)type=P::float64;else throw nb::type_error("LBP floating width");}
        else if(k=='u'){if(n==1)type=P::uint8;else if(n==2)type=P::uint16;else if(n==4)type=P::uint32;else if(n==8)type=P::uint64;else throw nb::type_error("LBP integer width");}
        else if(k=='i'){if(n==1)type=P::int8;else if(n==2)type=P::int16;else if(n==4)type=P::int32;else if(n==8)type=P::int64;else throw nb::type_error("LBP integer width");}
        else throw nb::type_error("LBP conversion dtype");
        if(type==P::uint8&&a.ndim()==2&&(a.flags()&slimcv::bindings::array::c_style)){
            const auto size=std::size_t(a.size());
            if(size>std::size_t(PTRDIFF_MAX)/3)throw std::overflow_error("LBP shape overflow");
            // The ordinary NumPy allocation owns its storage. Normalize into
            // its first n slots, then replicate backwards without a second full
            // RGB vector/allocation/copy. The existing converter and its strict
            // arithmetic are unchanged; each chunk stays below a worker read.
            (void)slimcv::get_num_threads();
            const auto in_dtype=a.dtype();
            const Py_ssize_t in_shape[]{a.shape(0),a.shape(1)};
            const Py_ssize_t rgb_shape[]{in_shape[0],in_shape[1],3};
            auto result=bindings::empty_c_array<double>(rgb_shape);
            bindings::revalidate_array(a,in_dtype,in_shape,2,true,false,false,false,"LBP input changed during allocation");
            bindings::revalidate_array(result,slimcv::bindings::dtype::of<double>(),rgb_shape,3,true,true,true,false,"LBP output changed during allocation");
            auto* target=result.mutable_data();
            const auto* source=static_cast<const std::uint8_t*>(a.data());
            constexpr std::size_t chunk=slimcv::detail::parallel_min-1;
            {nb::gil_scoped_release release;
                for(std::size_t at=0;at<size;){const auto amount=std::min(chunk,size-at);slimcv::convert_into(source+at,target+at,amount,P::uint8,P::float64);at+=amount;}
                for(std::size_t at=size;at-->0;){std::uint64_t word;std::memcpy(&word,target+at,8);std::memcpy(target+3*at,&word,8);std::memcpy(target+3*at+1,&word,8);std::memcpy(target+3*at+2,&word,8);}
            }
            return slimcv::bindings::array(std::move(result));
        }
        slimcv::CropView view;view.data=a.data();view.itemsize=std::size_t(n);for(Py_ssize_t d=0;d<a.ndim();++d){view.shape.push_back(a.shape(d));view.strides.push_back(a.strides(d));}
        slimcv::MultiblockLbpParameters p;p.prepare_only=true;
        const slimcv::MultiblockLbpInput input{view,type,!bindings::is_native_byteorder(a.dtype()),half};
        slimcv::MultiblockLbpImage out;
        {nb::gil_scoped_release release;out=slimcv::draw_multiblock_lbp(input,p);}
        // Source gray2rgb stacks three same-type planes before img_as_float:
        // stacking resolves their canonical scalar dtype (metadata/byte order
        // are not carried through). RGB's copied descriptor stays unchanged.
        const auto dtype=k=='f'?(a.ndim()<3?slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(a.dtype()))):a.dtype()):slimcv::bindings::dtype::of<double>();
        slimcv::bindings::array result(dtype,out.shape);
        auto dst=floating(result);
        slimcv::CropView source;source.data=out.is_float32?static_cast<const void*>(out.float32.data()):static_cast<const void*>(out.float64.data());source.itemsize=out.is_float32?4:8;source.shape=out.shape;std::ptrdiff_t stride=std::ptrdiff_t(source.itemsize);source.strides.resize(source.shape.size());for(std::size_t d=source.shape.size();d-->0;){source.strides[d]=stride;stride*=source.shape[d];}
        {nb::gil_scoped_release release;slimcv::multiblock_lbp_assign(dst,{source,false});}
        return result;
    },nb::arg("image").noconvert());
    m.def("_lbp_binary",[](const slimcv::bindings::array& a,const slimcv::bindings::array& b,const nb::tuple& shape,const slimcv::bindings::dtype& dtype,bool plus){
        std::vector<Py_ssize_t> dims;for(auto d:shape)dims.push_back(nb::cast<Py_ssize_t>(d));slimcv::bindings::array out(dtype,dims);
        const auto left=floating(a),right=floating(b),destination=floating(out);
        unsigned flags;
        {nb::gil_scoped_release release;flags=slimcv::multiblock_lbp_binary(left,right,destination,plus);}
        return nb::make_tuple(out,flags);
    });
    m.def("_lbp_assign",[](slimcv::bindings::array destination,const slimcv::bindings::array& source){
        if(!destination.writeable())throw nb::value_error("assignment destination is read-only");
        const auto dst=floating(destination),src=floating(source);
        if(bindings::spans_overlap(destination,source))throw nb::value_error("assignment destination overlaps source");
        nb::gil_scoped_release release;
        slimcv::multiblock_lbp_assign(dst,src);
    });
    m.def("_lbp_apply",[](slimcv::bindings::array image,std::ptrdiff_t r,std::ptrdiff_t c,std::ptrdiff_t width,std::ptrdiff_t height,std::uint8_t code,const slimcv::bindings::array& greater,const slimcv::bindings::array& less,double alpha,double complement,bool first_float32,bool capture_workers,const nb::callable& deliver){
        if(!image.writeable())throw nb::value_error("assignment destination is read-only");
        slimcv::MultiblockLbpParameters p;p.r=r;p.c=c;p.width=width;p.height=height;p.code=code;p.alpha=alpha;
        auto pixels=floating(image),high=floating(greater),low=floating(less);
        if(bindings::spans_overlap(image,greater)||bindings::spans_overlap(image,less))
            throw nb::value_error("LBP image overlaps color buffer");
        const auto refresh=[](auto& previous,const slimcv::bindings::array& array){
            const auto current=floating(array);
            if(current.swapped!=previous.swapped || current.image.itemsize!=previous.image.itemsize ||
               current.image.shape!=previous.image.shape || current.image.strides!=previous.image.strides)
                throw nb::value_error("LBP array layout changed during error delivery");
            previous.image.data=current.image.data;
        };
        nb::gil_scoped_release release;
        slimcv::multiblock_lbp_apply(pixels,p,high,low,complement,first_float32,capture_workers,[&](unsigned flags,bool plus){
            nb::gil_scoped_acquire acquire;
            // The native kernel resumes with these descriptors after each phase.
            pixels.image.data=high.image.data=low.image.data=nullptr;
            deliver(flags,plus?"add":"multiply");
            if(!image.writeable())throw nb::value_error("assignment destination is read-only");
            refresh(pixels,image);refresh(high,greater);refresh(low,less);
            if(bindings::spans_overlap(image,greater)||bindings::spans_overlap(image,less))
                throw nb::value_error("LBP image overlaps color buffer");
        });
    });
    m.def("draw_multiblock_lbp",[](const slimcv::bindings::array& a,std::ptrdiff_t r,std::ptrdiff_t c,std::ptrdiff_t width,std::ptrdiff_t height,std::int64_t code,const slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>& greater,const slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>& less,double alpha,bool first_f32){
        bindings::check_array_storage(a);
        using P=slimcv::PixelType;P type;const auto kind=a.dtype().kind();const auto bytes=a.itemsize();
        if(kind=='b'&&bytes==1)type=P::boolean;
        else if(kind=='f'&&bytes==4)type=P::float32;else if(kind=='f'&&bytes==8)type=P::float64;
        else if(kind=='u'){switch(bytes){case 1:type=P::uint8;break;case 2:type=P::uint16;break;case 4:type=P::uint32;break;case 8:type=P::uint64;break;default:throw nb::type_error("LBP integer width unsupported");}}
        else if(kind=='i'){switch(bytes){case 1:type=P::int8;break;case 2:type=P::int16;break;case 4:type=P::int32;break;case 8:type=P::int64;break;default:throw nb::type_error("LBP integer width unsupported");}}
        else throw nb::type_error("LBP numeric dtype pending");
        auto color=[](const slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>& v){
            bindings::check_array_storage(v);
            auto aligned=bindings::is_aligned(v)?v:bindings::copy_array(v);
            slimcv::MultiblockLbpColor out;
            out.values.resize(std::size_t(aligned.size()));
            if(aligned.size())std::memcpy(out.values.data(),aligned.data(),std::size_t(aligned.size())*sizeof(double));
            for(Py_ssize_t k=0;k<aligned.ndim();++k)out.shape.push_back(aligned.shape(k));
            return out;
        };
        slimcv::MultiblockLbpParameters p;p.r=r;p.c=c;p.width=width;p.height=height;p.code=code;p.alpha=alpha;p.greater=color(greater);p.less=color(less);p.first_product_float32=first_f32;
        bindings::check_array_storage(a);
        const auto post_kind=a.dtype().kind();const auto post_bytes=a.itemsize();
        if(post_kind!=kind || post_bytes!=bytes)throw nb::value_error("LBP input dtype changed during color conversion");
        std::vector<std::ptrdiff_t> shape,strides;for(Py_ssize_t k=0;k<a.ndim();++k){shape.push_back(a.shape(k));strides.push_back(a.strides(k));}
        slimcv::MultiblockLbpInput input{{a.data(),shape,strides,std::size_t(bytes)},type,!bindings::is_native_byteorder(a.dtype())};
        slimcv::MultiblockLbpImage out;{nb::gil_scoped_release release;out=slimcv::draw_multiblock_lbp(input,p);}
        slimcv::bindings::array result(out.is_float32?slimcv::bindings::dtype::of<float>():slimcv::bindings::dtype::of<double>(),out.shape);
        if(out.elements())std::memcpy(result.mutable_data(),out.is_float32?static_cast<const void*>(out.float32.data()):static_cast<const void*>(out.float64.data()),out.elements()*(out.is_float32?4:8));
        return result;
    },nb::arg("image").noconvert(),nb::arg("r"),nb::arg("c"),nb::arg("width"),nb::arg("height"),nb::arg("code"),nb::arg("greater").noconvert(),nb::arg("less").noconvert(),nb::arg("alpha"),nb::arg("first_product_float32"));
}
