#include "resample_detail.hpp"
#include "bind_numeric.hpp"
#include "bind_helpers.hpp"
#include "execution.hpp"
#include "resize_gaussian.hpp"
#include "resize_clip.hpp"
#include "resize_range.hpp"
#include "resize_half.hpp"
#include <algorithm>
#include <cstring>
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
template<class T> void clip_python(slimcv::bindings::array& image,const slimcv::bindings::array& lower,const slimcv::bindings::array& upper,
                                  slimcv::PixelType type,int policy) {
    T low,high;std::memcpy(&low,lower.data(),sizeof(T));std::memcpy(&high,upper.data(),sizeof(T));
    auto* data=image.mutable_data();
    const auto count=std::size_t(image.size());
    nb::gil_scoped_release release;
    slimcv::detail::resize_clip_into(data,count,type,&low,&high,static_cast<slimcv::detail::ResizeClipPolicy>(policy));
}
template<std::size_t Bytes> void copy_layout(const void* source,void* destination,std::size_t count,
                 const std::vector<std::size_t>& shape,const std::ptrdiff_t* strides,bool swap) {
    auto* target=static_cast<unsigned char*>(destination);const auto* input=static_cast<const unsigned char*>(source);
    std::vector<std::size_t> steps(shape.size());std::size_t step=1;
    for(auto axis=shape.size();axis-->0;){steps[axis]=step;step*=shape[axis];}
    const auto threads=slimcv::detail::active_workers(count);
    const auto width=shape.empty() ? std::size_t{1}:shape.back();
    const auto inner=shape.empty() ? std::ptrdiff_t{0}:strides[shape.size()-1];
    // Calculate coordinates once per inner-axis span. The pixel loop only
    // loads/stores raw words; contiguous and broadcast spans use bulk copies.
    slimcv::detail::partition(count,threads,[&](std::size_t begin,std::size_t end,std::size_t) {
        for(auto i=begin;i<end;) {
            std::ptrdiff_t offset=0;
            for(std::size_t axis=0;axis<shape.size();++axis)
                offset+=std::ptrdiff_t((i/steps[axis])%shape[axis])*strides[axis];
            const auto span=std::min(end-i,width-i%width);
            auto* output=target+i*Bytes;
            if(inner==std::ptrdiff_t(Bytes) && !swap)
                std::memcpy(output,input+offset,span*Bytes);
            else if(inner==0) {
                unsigned char word[Bytes];
                for(std::size_t byte=0;byte<Bytes;++byte)word[byte]=input[offset+std::ptrdiff_t(swap ? Bytes-1-byte:byte)];
                if constexpr(Bytes==1)std::memset(output,word[0],span);
                else {
                    std::memcpy(output,word,Bytes);
                    for(std::size_t filled=1;filled<span;) {
                        const auto chunk=std::min(filled,span-filled);
                        std::memcpy(output+filled*Bytes,output,chunk*Bytes);filled+=chunk;
                    }
                }
            } else {
                for(std::size_t column=0;column<span;++column) {
                    const auto* value=input+offset+std::ptrdiff_t(column)*inner;
                    auto* destination=output+column*Bytes;
                    if(swap)for(std::size_t byte=0;byte<Bytes;++byte)destination[byte]=value[Bytes-1-byte];
                    else std::memcpy(destination,value,Bytes);
                }
            }
            i+=span;
        }
    });
}
void copy_native(const void* source,void* destination,std::size_t count,std::size_t bytes,
                 const std::vector<std::size_t>& shape,const std::ptrdiff_t* strides,
                 bool swap,bool contiguous) {
    if(!count)return;
    if(contiguous && !swap){std::memcpy(destination,source,count*bytes);return;}
    switch(bytes) {
        case 1:copy_layout<1>(source,destination,count,shape,strides,swap);break;
        case 2:copy_layout<2>(source,destination,count,shape,strides,swap);break;
        case 4:copy_layout<4>(source,destination,count,shape,strides,swap);break;
        case 8:copy_layout<8>(source,destination,count,shape,strides,swap);break;
        default:throw std::invalid_argument("unsupported zoom word size");
    }
}
}
void bind_resample(nb::module_& module) {
    // These are bound NumPy C methods, not Python image implementations.
    // Only ambiguous zero ties/all-NaN payloads need their runtime ordering.
    const auto numpy=nb::module_::import_("numpy");
    const nb::object minimum=numpy.attr("minimum").attr("reduce"),maximum=numpy.attr("maximum").attr("reduce"),
                     fmin=numpy.attr("fmin").attr("reduce"),fmax=numpy.attr("fmax").attr("reduce");
    module.def("resize_half_identity",[minimum,maximum,fmin,fmax](slimcv::bindings::array image,bool clip,int policy)->nb::tuple {
        if(image.dtype().kind()!='f' || image.itemsize()!=2)throw nb::type_error("binary16 identity input required");
        if(policy<0 || policy>1)throw nb::value_error("invalid half clip policy");
        bindings::check_array_storage_with_buffers(image);
        const auto initial_dtype=image.dtype();
        const int rank=int(image.ndim());
        const auto count=std::size_t(image.size());
        Py_ssize_t initial_shape[bindings::numpy_max_rank]{};
        Py_ssize_t initial_strides[bindings::numpy_max_rank]{};
        if(rank>0 && rank<=bindings::numpy_max_rank) {
            std::copy_n(image.shape(),rank,initial_shape);
            std::copy_n(image.strides(),rank,initial_strides);
        }
        const bool swap=!bindings::is_native_byteorder(image),contiguous=bool(image.flags()&slimcv::bindings::array::c_style);
        std::vector<std::size_t> shape;
        std::vector<std::ptrdiff_t> strides;
        if(!contiguous) {
            shape.assign(initial_shape,initial_shape+rank);
            strides.assign(initial_strides,initial_strides+rank);
        }
        const slimcv::bindings::dtype dtype("float16");
        const bindings::ValidatedView image_view(image,initial_dtype,"binary16 input changed during allocation",
            {.match_strides=true,.require_c_style=contiguous,.require_aligned=false,.require_native=false});
        auto result=bindings::empty_c_array(dtype,initial_shape,rank);
        const bindings::ValidatedView result_view(result,dtype,"binary16 result changed during allocation",{.writeable=true});
        image_view.validate();
        const void* image_data=image_view.data();
        auto* result_data=static_cast<std::uint16_t*>(result_view.mutable_data());
        {
            nb::gil_scoped_release release;
            if(contiguous)slimcv::detail::half_copy_into(image_data,result_data,count,swap);
            else copy_native(image_data,result_data,count,2,shape,strides.data(),swap,false);
        }
        if(!clip)return nb::make_tuple(result,nb::none(),nb::none(),false,false,false);
        if(!count)throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
        auto lower=bindings::empty_c_array(dtype,nullptr,0),upper=bindings::empty_c_array(dtype,nullptr,0);
        result_view.validate();
        const auto* result_const=static_cast<const std::uint16_t*>(result_view.data());
        auto* low_mut=static_cast<std::uint16_t*>(lower.mutable_data());
        auto* high_mut=static_cast<std::uint16_t*>(upper.mutable_data());
        slimcv::detail::ResizeRangeInfo info;
        {
            nb::gil_scoped_release release;
            info=slimcv::detail::half_range_into(result_const,count,low_mut,high_mut);
        }
        std::uint16_t low,high;std::memcpy(&low,lower.data(),2);std::memcpy(&high,upper.data(),2);
        const bool runtime_order=!info.has_value || (info.positive_zero && info.negative_zero &&
            (slimcv::detail::half_zero(low)||slimcv::detail::half_zero(high)));
        if(runtime_order) {
            lower=slimcv::bindings::array::ensure((info.has_nan ? fmin : minimum)(image,nb::arg("axis")=nb::none()));
            upper=slimcv::bindings::array::ensure((info.has_nan ? fmax : maximum)(image,nb::arg("axis")=nb::none()));
            if(!lower || !upper || lower.itemsize()!=2 || upper.itemsize()!=2)
                throw nb::type_error("binary16 reduction scalar expected");
            bindings::check_array_storage_with_buffers(lower);
            bindings::check_array_storage_with_buffers(upper);
            std::memcpy(&low,lower.data(),2);std::memcpy(&high,upper.data(),2);
            result_view.validate("binary16 result changed during reduction");
        }
        result_data=static_cast<std::uint16_t*>(result_view.mutable_data());
        {
            nb::gil_scoped_release release;
            slimcv::detail::half_clip_into(result_data,count,low,high,policy);
        }
        return nb::make_tuple(result,lower,upper,info.has_nan,info.has_value,runtime_order);
    });
    module.def("resize_range",[minimum,maximum,fmin,fmax](slimcv::bindings::array image) {
        bindings::check_array_storage_with_buffers(image);
        const auto type=slimcv::bindings::pixel_type(image.dtype(), false);
        const auto count=std::size_t(image.size());
        if(!count)throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
        const auto initial_dtype=image.dtype();
        const int rank=int(image.ndim());
        Py_ssize_t initial_shape[bindings::numpy_max_rank]{};
        Py_ssize_t initial_strides[bindings::numpy_max_rank]{};
        if(rank>0 && rank<=bindings::numpy_max_rank) {
            std::copy_n(image.shape(),rank,initial_shape);
            std::copy_n(image.strides(),rank,initial_strides);
        }
        const auto dtype=slimcv::bindings::dtype::from_args(initial_dtype.attr("type"));
        const auto itemsize=std::size_t(image.itemsize());
        const bool swap=itemsize>1 && !bindings::is_native_byteorder(image);
        const bool contiguous=bool(image.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style));
        const bool copy=swap || !contiguous || !bindings::is_aligned(image);
        std::vector<std::size_t> shape;
        std::vector<std::ptrdiff_t> strides;
        if(!contiguous || swap) {
            shape.assign(initial_shape,initial_shape+rank);
            strides.assign(initial_strides,initial_strides+rank);
        }
        const bindings::ValidatedView image_view(image,initial_dtype,"resize_range input changed during allocation",
            {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        auto normalized=copy ? bindings::empty_c_array(dtype,initial_shape,rank) : image;
        auto lower=bindings::empty_c_array(dtype,nullptr,0),upper=bindings::empty_c_array(dtype,nullptr,0);
        image_view.validate();
        if(copy)bindings::revalidate_array(normalized,dtype,initial_shape,rank,true,true,true,true,"resize_range buffer changed during allocation");
        bindings::revalidate_array(lower,dtype,nullptr,0,true,true,true,true,"resize_range lower changed during allocation");
        bindings::revalidate_array(upper,dtype,nullptr,0,true,true,true,true,"resize_range upper changed during allocation");
        const void* image_data=image_view.data();
        void* norm_mut=copy ? normalized.mutable_data() : nullptr;
        const void* norm_const=copy ? norm_mut : image_data;
        void* low_mut=lower.mutable_data();
        void* high_mut=upper.mutable_data();
        slimcv::detail::ResizeRangeInfo info;
        {
            nb::gil_scoped_release release;
            if(copy)copy_native(image_data,norm_mut,count,itemsize,shape,strides.data(),swap,contiguous);
            info=slimcv::detail::resize_range_into(norm_const,count,type,low_mut,high_mut);
        }
        bool ambiguous=!info.has_value;
        if(info.positive_zero && info.negative_zero) {
            if(type==slimcv::PixelType::float32)ambiguous|=*static_cast<const float*>(lower.data())==0 || *static_cast<const float*>(upper.data())==0;
            else if(type==slimcv::PixelType::float64)ambiguous|=*static_cast<const double*>(lower.data())==0 || *static_cast<const double*>(upper.data())==0;
        }
        if(ambiguous) {
            lower=slimcv::bindings::array::ensure((info.has_nan ? fmin : minimum)(image,nb::arg("axis")=nb::none()));
            upper=slimcv::bindings::array::ensure((info.has_nan ? fmax : maximum)(image,nb::arg("axis")=nb::none()));
            if(!lower || !upper)throw nb::type_error("reduction scalar expected");
            bindings::check_array_storage_with_buffers(lower);
            bindings::check_array_storage_with_buffers(upper);
        }
        return nb::make_tuple(lower,upper,info.has_nan,info.has_value,ambiguous);
    });
    module.def("resize_clip",[](slimcv::bindings::array image,slimcv::bindings::array lower,slimcv::bindings::array upper,int policy) {
        bindings::check_array_storage_with_buffers(image);
        bindings::check_array_storage_with_buffers(lower);
        bindings::check_array_storage_with_buffers(upper);
        if(!(image.flags()&slimcv::bindings::array::c_style) || !image.writeable() || !bindings::is_native_byteorder(image) ||
           !bindings::is_aligned(image))throw nb::value_error("writable native aligned C-order clip image required");
        const auto type=slimcv::bindings::real_pixel_type(image.dtype());
        for(const auto& bound:{lower,upper})
            if(bound.size()!=1 || !bindings::is_native_byteorder(bound) ||
               slimcv::bindings::real_pixel_type(bound.dtype())!=type)throw nb::type_error("one same-dtype native scalar per clip bound required");
        switch(type) {
            case slimcv::PixelType::boolean:clip_python<std::uint8_t>(image,lower,upper,type,policy);break;
            #define CLIP(tag,T) case slimcv::PixelType::tag:clip_python<T>(image,lower,upper,type,policy);break;
            CLIP(uint8,std::uint8_t) CLIP(int8,std::int8_t) CLIP(uint16,std::uint16_t) CLIP(int16,std::int16_t)
            CLIP(uint32,std::uint32_t) CLIP(int32,std::int32_t) CLIP(uint64,std::uint64_t) CLIP(int64,std::int64_t)
            CLIP(float32,float) CLIP(float64,double)
            #undef CLIP
            default:throw nb::type_error("unsupported clip dtype");
        }
        return image;
    });
    module.def("resize_gaussian_raw",[](slimcv::bindings::array image,nb::list kernels,
        const std::vector<std::size_t>& axes,const std::vector<int>& modes,double cval) {
        bindings::check_array_storage_with_buffers(image);
        const auto type=slimcv::bindings::pixel_type(image.dtype(), false);
        if(axes.size()!=std::size_t(kernels.size()) || modes.size()!=axes.size())throw nb::value_error("one Gaussian kernel and mode per axis required");
        const auto dtype=slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(image.dtype())));
        const auto rank=std::size_t(image.ndim());
        // Pin the descriptor values before converting the Python kernel objects.
        Py_ssize_t dimensions[bindings::numpy_max_rank];
        std::ptrdiff_t strides[bindings::numpy_max_rank];
        std::copy_n(image.shape(),rank,dimensions);
        std::copy_n(image.strides(),rank,strides);
        const std::vector<std::size_t> shape(dimensions,dimensions+rank);
        std::vector<slimcv::GaussianPass> passes;
        for(std::size_t j=0;j<axes.size();++j) {
            auto coefficients = slimcv::bindings::array::ensure(kernels[j]);
            if (!coefficients) throw nb::type_error("one-dimensional Gaussian coefficients required");
            slimcv::bindings::check_array_storage_with_buffers(coefficients);
            auto weights=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>::ensure(coefficients);
            if(!weights || weights.ndim()!=1)throw nb::type_error("one-dimensional Gaussian coefficients required");
            slimcv::GaussianPass pass;pass.axis=axes[j];pass.border=static_cast<slimcv::GaussianBorder>(modes[j]);pass.cval=cval;
            pass.weights.resize(std::size_t(weights.size()));
            if (weights.size()) std::memcpy(pass.weights.data(), weights.data(), std::size_t(weights.nbytes()));
            passes.push_back(std::move(pass));
        }
        const auto in_dtype=image.dtype();
        const auto itemsize=std::size_t(image.itemsize());
        const bool swap=itemsize>1 && !bindings::is_native_byteorder(image);
        const bool contiguous=bool(image.flags()&slimcv::bindings::array::c_style);
        const bool copy=swap || !contiguous || !bindings::is_aligned(image);
        const auto count=std::size_t(image.size());
        const bindings::ValidatedView image_view(image,in_dtype,"gaussian_raw input changed during allocation",
            {.match_strides=true,.require_c_style=contiguous && !copy,.require_aligned=!copy,.require_native=false});
        auto normalized=copy ? bindings::empty_c_array(dtype,dimensions,int(rank)) : image;
        auto result=bindings::empty_c_array(dtype,dimensions,int(rank));
        if(copy)bindings::revalidate_array(normalized,dtype,dimensions,Py_ssize_t(rank),true,true,true,true,"gaussian_raw buffer changed during allocation");
        const bindings::ValidatedView result_view(result,dtype,"gaussian_raw result changed during allocation",{.writeable=true});
        void* norm_mut=copy ? normalized.mutable_data() : nullptr;
        bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in_span,auto out_span){
                if(copy)copy_native(in_span.data(),norm_mut,count,itemsize,shape,strides,swap,contiguous);
                slimcv::detail::gaussian_raw_into(copy ? static_cast<const void*>(norm_mut) : in_span.data(),
                                                     out_span.data(),type,shape,passes);
            },image_view,result_view);
        return result;
    });
    module.def("resize_zoom",[](slimcv::bindings::array image,const std::vector<Py_ssize_t>& dimensions,
                               int order,int border,double cval,bool legacy,bool identity,bool simd) {
        if(image.dtype().kind()!='f' || image.itemsize()!=8 || image.ndim()<1)
            throw nb::type_error("float64 zoom input required");
        if(dimensions.size()!=std::size_t(image.ndim()))throw nb::value_error("matching zoom ranks required");
        bindings::check_array_storage_with_buffers(image);
        auto input=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>::ensure(image);
        if(!input)throw nb::type_error("float64 zoom input required");
        if(!bindings::is_aligned(input))input=bindings::copy_array(input);
        std::vector<std::size_t> shape,target;
        for(Py_ssize_t axis=0;axis<input.ndim();++axis) {
            if(dimensions[std::size_t(axis)]<0)throw nb::value_error("negative zoom dimension");
            shape.push_back(std::size_t(input.shape(axis)));target.push_back(std::size_t(dimensions[std::size_t(axis)]));
        }
        const bindings::ValidatedView in_view(input,slimcv::bindings::dtype::of<double>(),"zoom input changed during allocation");
        auto result=bindings::empty_c_array<double>(dimensions.data(),int(dimensions.size()));
        const bindings::ValidatedView out_view(result,slimcv::bindings::dtype::of<double>(),"zoom result changed during allocation",{.writeable=true});
        slimcv::detail::ZoomOptions options;
        options.order=order;options.border=static_cast<slimcv::GaussianBorder>(border);options.cval=cval;
        options.legacy_reflect=legacy;options.identity_copy=identity;options.allow_simd=simd;
        bindings::ValidatedView::with_gil_released<const double,double>(
            [&](auto in_span,auto out_span){
                slimcv::detail::zoom_into(in_span.data(),out_span.data(),shape,target,options);
            },in_view,out_view);
        return result;
    });
    module.def("resize_zoom_typed",[](slimcv::bindings::array image,const std::vector<Py_ssize_t>& dimensions,
                                     int order,int border,double cval,bool legacy,bool identity,bool simd) {
        bindings::check_array_storage_with_buffers(image);
        const auto in_dtype=image.dtype();
        const auto type=slimcv::bindings::pixel_type(in_dtype, false);
        if(image.ndim()<1 || dimensions.size()!=std::size_t(image.ndim()))throw nb::value_error("matching nonzero zoom ranks required");
        const auto dtype=slimcv::bindings::dtype::from_args(in_dtype.attr("type"));
        std::vector<Py_ssize_t> in_dims;
        std::vector<std::size_t> shape,target;
        for(Py_ssize_t axis=0;axis<image.ndim();++axis) {
            if(dimensions[std::size_t(axis)]<0)throw nb::value_error("negative zoom dimension");
            in_dims.push_back(image.shape(axis));
            shape.push_back(std::size_t(image.shape(axis)));target.push_back(std::size_t(dimensions[std::size_t(axis)]));
        }
        const auto itemsize=std::size_t(image.itemsize());
        const bool swap=itemsize>1 && !bindings::is_native_byteorder(image);
        const bool contiguous=bool(image.flags()&slimcv::bindings::array::c_style);
        const bool copy=swap || !contiguous || !bindings::is_aligned(image);
        const auto count=std::size_t(image.size());
        std::vector<std::ptrdiff_t> strides;
        if(!contiguous || swap)strides.assign(image.strides(),image.strides()+image.ndim());
        const bindings::ValidatedView image_view(image,in_dtype,"zoom_typed input changed during allocation",
            {.match_strides=true,.require_c_style=contiguous && !copy,.require_aligned=!copy,.require_native=false});
        auto normalized=copy ? bindings::empty_c_array(dtype,in_dims.data(),int(in_dims.size())) : image;
        auto result=bindings::empty_c_array(dtype,dimensions.data(),int(dimensions.size()));
        if(copy)bindings::revalidate_array(normalized,dtype,in_dims.data(),Py_ssize_t(in_dims.size()),true,true,true,true,"zoom_typed buffer changed during allocation");
        const bindings::ValidatedView result_view(result,dtype,"zoom_typed result changed during allocation",{.writeable=true});
        void* norm_mut=copy ? normalized.mutable_data() : nullptr;
        slimcv::detail::ZoomOptions options;
        options.order=order;options.border=static_cast<slimcv::GaussianBorder>(border);options.cval=cval;
        options.legacy_reflect=legacy;options.identity_copy=identity;options.allow_simd=simd;
        bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in_span,auto out_span){
                if(copy)copy_native(in_span.data(),norm_mut,count,itemsize,shape,strides.data(),swap,contiguous);
                slimcv::detail::zoom_typed_into(copy ? static_cast<const void*>(norm_mut) : in_span.data(),
                                                   out_span.data(),type,shape,target,options);
            },image_view,result_view);
        return result;
    });
}
