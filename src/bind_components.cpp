#ifdef SLIMCV_COMPONENTS_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif
#include "bind_numpy.hpp"

#include "slimcv/components.hpp"
#include "slimcv/runtime.hpp"
#include "bind_numeric.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>
#include <algorithm>
#include <limits>
#include <unordered_map>
namespace nb = nanobind;
namespace slimcv {
std::size_t components_label_dense_integer_into(const void*,std::intptr_t*,
    const std::vector<std::size_t>&,std::intptr_t,int,PixelType);
bool components_canonical_bool(const std::uint8_t*,std::size_t);
std::size_t components_label_dense_bool(const std::uint8_t*,void*,bool,
    const std::vector<std::size_t>&,std::uint8_t,int);
bool components_label_dense_float(const void*,std::intptr_t*,const std::vector<std::size_t>&,
    PixelType,std::size_t&);
std::vector<std::uint64_t> components_relabel_sequential_fast(const void*,std::size_t,
    std::size_t,bool,std::unordered_map<std::uint64_t,std::uint64_t>&);
void components_relabel_write_fast(const void*,std::size_t,std::size_t,
    const std::vector<std::uint64_t>&,std::uint64_t,std::unordered_map<std::uint64_t,std::uint64_t>&,
    void*,void*,void*,std::size_t);
bool components_clear_border_fast(const ComponentsView&,void*,std::size_t,std::size_t);
bool components_remove_small_objects_fast(const ComponentsView&,void*,std::size_t,double,int);
}
namespace {
bool aligned_c(const slimcv::bindings::array& image) {
    return slimcv::bindings::is_aligned_c(image);
}
bool native(const slimcv::bindings::dtype& dtype) {
    return slimcv::bindings::is_native_byteorder(dtype);
}
bool plain_c(const slimcv::bindings::array& image) {
    return slimcv::bindings::is_exact_ndarray(image) && aligned_c(image);
}
bool fast_float(const slimcv::bindings::dtype& dtype) {
    return dtype.char_()=='f' || dtype.char_()=='d';
}
bool fast_consumer_input(const slimcv::bindings::dtype& dtype,bool allow_bool,bool allow_float=false) {
    const auto kind=dtype.kind();
    const auto bytes=dtype.itemsize();
    return ((allow_bool && kind=='b') || (allow_float && fast_float(dtype)) ||
        ((kind=='i' || kind=='u') &&
         (bytes==1 || bytes==2 || bytes==4 || bytes==8))) &&
        native(dtype) && !slimcv::bindings::has_metadata(dtype);
}
std::vector<Py_ssize_t> dimensions(const slimcv::bindings::array& image) {
    return {image.shape(),image.shape()+image.ndim()};
}
slimcv::bindings::dtype relabel_dtype(slimcv::bindings::dtype input,std::uint64_t last) {
    const auto required=last<=UINT8_MAX ? slimcv::bindings::dtype::of<std::uint8_t>() :
        last<=UINT16_MAX ? slimcv::bindings::dtype::of<std::uint16_t>() :
        last<=UINT32_MAX ? slimcv::bindings::dtype::of<std::uint32_t>() : slimcv::bindings::dtype::of<std::uint64_t>();
    const auto bits=unsigned(input.itemsize()*8-(input.kind()=='i'));
    const auto maximum=bits==64 ? UINT64_MAX : (std::uint64_t{1}<<bits)-1;
    return input.itemsize()>=required.itemsize() && last<maximum ? input : required;
}
slimcv::ComponentsView view(const slimcv::bindings::array& image,bool boolean,bool dense=false) {
    slimcv::bindings::check_array_storage_with_buffers(image);
    slimcv::ComponentsView result;const auto kind=image.dtype().kind();const auto size=image.itemsize();
    if(boolean) {
        if(kind!='b')throw nb::type_error("boolean component input required");
        result.type=slimcv::PixelType::boolean;
    } else {
        using P=slimcv::PixelType;
        if(kind=='i')switch(size){case 1:result.type=P::int8;break;case 2:result.type=P::int16;break;case 4:result.type=P::int32;break;case 8:result.type=P::int64;break;default:throw nb::type_error("unsupported component input dtype");}
        else if(kind=='u')switch(size){case 1:result.type=P::uint8;break;case 2:result.type=P::uint16;break;case 4:result.type=P::uint32;break;case 8:result.type=P::uint64;break;default:throw nb::type_error("unsupported component input dtype");}
        else if(kind=='f' && size==2){result.type=P::uint16;result.half=true;}
        else if(kind=='f' && size==4)result.type=P::float32;
        else if(kind=='f' && size==8)result.type=P::float64;
        else throw nb::type_error("unsupported component input dtype");
    }
    result.data=image.data();result.swap=!dense && !native(image.dtype());
    result.shape.assign(image.shape(),image.shape()+image.ndim());
    if(!dense)result.strides.assign(image.strides(),image.strides()+image.ndim());
    return result;
}
std::intptr_t background(nb::handle value) {
    if(!PyNumber_Check(value.ptr()) || PyComplex_Check(value.ptr()))throw nb::type_error("an integer is required");
    auto number=nb::steal<nb::object>(PyNumber_Long(value.ptr()));
    if(!number)throw nb::python_error();
    if constexpr(sizeof(long)==sizeof(std::intptr_t)) {
        const auto result=PyLong_AsLong(number.ptr());
        if(PyErr_Occurred())throw nb::python_error();
        return std::intptr_t(result);
    }
    int overflow=0;const auto wide=PyLong_AsLongLongAndOverflow(number.ptr(),&overflow);
    if(overflow || wide<std::numeric_limits<std::intptr_t>::min() || wide>std::numeric_limits<std::intptr_t>::max()) {
        PyErr_Clear();PyErr_SetString(PyExc_OverflowError,"int too big to convert");throw nb::python_error();
    }
    if(PyErr_Occurred())throw nb::python_error();
    return std::intptr_t(wide);
}
}
void bind_components(nb::module_& module) {
    module.attr("components_interface_version")=slimcv::components_interface_version;
    module.def("components_background",&background);
    module.def("components_prepare_index",[](const slimcv::bindings::array& image) {
        auto plan=view(image,false);
        const slimcv::bindings::ValidatedView in_view(image,image.dtype(),"components input changed during allocation",
            {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        slimcv::bindings::array_t<std::intptr_t> output(dimensions(image));
        const slimcv::bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<std::intptr_t>(),
            "components output changed during allocation",{.writeable=true});
        const auto info=slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::intptr_t>(
            [&](auto in,auto out){
                plan.data=in.data();
                return slimcv::components_prepare_index_into(plan,out.data());
            },in_view,out_view);
        return nb::make_tuple(output,info.invalid_cast);
    });
    module.def("components_prepare_bool",[](const slimcv::bindings::array& image) {
        auto plan=view(image,true);
        const slimcv::bindings::ValidatedView in_view(image,image.dtype(),"components input changed during allocation",
            {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        slimcv::bindings::array_t<std::uint8_t> output(dimensions(image));
        const slimcv::bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<std::uint8_t>(),
            "components output changed during allocation",{.writeable=true});
        slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::uint8_t>(
            [&](auto in,auto out){
                plan.data=in.data();
                slimcv::components_prepare_bool_into(plan,out.data());
            },in_view,out_view);
        return output;
    });
    module.def("components_label",[](const slimcv::bindings::array& image,std::intptr_t bg,int connectivity,bool boolean,slimcv::bindings::dtype dtype) {
        const auto expected=boolean ? slimcv::bindings::dtype::of<std::uint8_t>() : slimcv::bindings::dtype::of<std::intptr_t>();
        if(!image.dtype().is(expected) || !aligned_c(image))throw nb::value_error("prepared native aligned C component input required");
        const bool wide=dtype.kind()=='i' && dtype.itemsize()==sizeof(std::intptr_t) && native(dtype);
        if(!wide && (!boolean || !dtype.is(slimcv::bindings::dtype::of<std::int32_t>())))throw nb::value_error("invalid component output dtype");
        if(boolean && bg!=0 && bg!=1)throw nb::value_error("boolean component background must be 0 or 1");
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto dims=dimensions(image);
        std::vector<std::size_t> shape(dims.begin(),dims.end());
        const slimcv::bindings::ValidatedView in_view(image,expected,"components input changed during allocation");
        slimcv::bindings::array output(dtype,dims);
        const slimcv::bindings::ValidatedView out_view(output,dtype,"components output changed during allocation",{.writeable=true});
        const auto count=slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in,auto out){
                if(boolean)return slimcv::components_label_bool_into(reinterpret_cast<const std::uint8_t*>(in.data()),out.data(),wide,shape,std::uint8_t(bg),connectivity);
                return slimcv::components_label_index_into(reinterpret_cast<const std::intptr_t*>(in.data()),reinterpret_cast<std::intptr_t*>(out.data()),shape,bg,connectivity);
            },in_view,out_view);
        return nb::make_tuple(output,nb::int_(count));
    });
    module.def("components_label_dense",[](const slimcv::bindings::array& image,std::intptr_t bg,int connectivity,slimcv::bindings::dtype dtype)->nb::object {
        const auto descriptor=image.dtype();
        const auto kind=descriptor.kind();
        const bool boolean=kind=='b' && descriptor.itemsize()==1;
        const bool floating=fast_float(descriptor);
        if(!plain_c(image) || image.ndim()<1 || image.ndim()>3 ||
            (floating && (image.ndim()!=2 || bg!=0 || connectivity!=2 || !native(descriptor))) ||
            (!boolean && !floating && (descriptor.itemsize()>Py_ssize_t(sizeof(std::intptr_t)) ||
                          (kind!='i' && kind!='u') || !native(descriptor))))
            return nb::none();
        const bool wide=dtype.kind()=='i' && dtype.itemsize()==sizeof(std::intptr_t) && native(dtype);
        if(!wide && (!boolean || !dtype.is(slimcv::bindings::dtype::of<std::int32_t>())))throw nb::value_error("invalid component output dtype");
        if(boolean && bg!=0 && bg!=1)throw nb::value_error("boolean component background must be 0 or 1");
        const auto type=slimcv::bindings::real_pixel_type(descriptor);
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto dims=dimensions(image);
        const auto length=std::size_t(image.size());
        const std::vector<std::size_t> shape(dims.begin(),dims.end());
        const slimcv::bindings::ValidatedView in_view(image,descriptor,"components input changed during allocation");
        slimcv::bindings::array output(dtype,dims);
        const slimcv::bindings::ValidatedView out_view(output,dtype,"components output changed during allocation",{.writeable=true});
        std::size_t count=0;
        const bool prepared=slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in,auto out){
                if(boolean) {
                    const auto* keys=reinterpret_cast<const std::uint8_t*>(in.data());
                    // NumPy also permits arbitrary nonzero bytes for true. Keep
                    // the original normalization route for such storage.
                    if(!slimcv::components_canonical_bool(keys,length))return false;
                    count=slimcv::components_label_dense_bool(keys,out.data(),wide,shape,std::uint8_t(bg),connectivity);
                    return true;
                }
                if(floating)return slimcv::components_label_dense_float(in.data(),reinterpret_cast<std::intptr_t*>(out.data()),shape,type,count);
                count=slimcv::components_label_dense_integer_into(in.data(),reinterpret_cast<std::intptr_t*>(out.data()),shape,bg,connectivity,type);
                return true;
            },in_view,out_view);
        if(!prepared)return nb::none();
        return nb::make_tuple(output,nb::int_(count));
    },nb::arg("image").noconvert(),nb::arg("background"),nb::arg("connectivity"),nb::arg("dtype"));
    module.def("components_relabel_sequential_fast",[](const slimcv::bindings::array& image,std::int64_t offset)->nb::object {
        const auto dtype=image.dtype();
        if(sizeof(std::intptr_t)!=8 || offset<=0 || !image.size() || !image.writeable() ||
           !plain_c(image) || !fast_consumer_input(dtype,false))return nb::none();
        const auto bytes=std::size_t(dtype.itemsize());
        const auto count=std::size_t(image.size());
        const auto dims=dimensions(image);
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto* input=image.data();
        const bool signed_input=dtype.kind()=='i';
        std::unordered_map<std::uint64_t,std::uint64_t> mapping;
        std::vector<std::uint64_t> keys;
        {
            nb::gil_scoped_release release;
            keys=slimcv::components_relabel_sequential_fast(input,count,bytes,signed_input,mapping);
        }
        if(keys.empty())return nb::none();
        const auto positive=keys.size()-std::size_t(keys.front()==0);
        if(positive && positive-1>std::uint64_t(INT64_MAX-offset))return nb::none();
        const auto last=positive ? std::uint64_t(offset)+positive-1 : 0;
        const auto output_dtype=relabel_dtype(dtype,last);
        const std::vector<Py_ssize_t> map_shape{Py_ssize_t(keys.size())};
        const slimcv::bindings::ValidatedView in_view(image,dtype,"relabel input changed during allocation",{.writeable=true});
        slimcv::bindings::array old_keys(dtype,map_shape);
        slimcv::bindings::array values(output_dtype,map_shape);
        slimcv::bindings::array output(output_dtype,dims);
        const slimcv::bindings::ValidatedView keys_view(old_keys,dtype,"relabel keys changed during allocation",{.writeable=true});
        const slimcv::bindings::ValidatedView val_view(values,output_dtype,"relabel values changed during allocation",{.writeable=true});
        const slimcv::bindings::ValidatedView out_view(output,output_dtype,"relabel output changed during allocation",{.writeable=true});
        const auto output_bytes=std::size_t(output_dtype.itemsize());
        slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::byte,std::byte,std::byte>(
            [&](auto in,auto old_k,auto val_s,auto out){
                slimcv::components_relabel_write_fast(in.data(),count,bytes,keys,std::uint64_t(offset),mapping,
                    old_k.data(),val_s.data(),out.data(),output_bytes);
            },in_view,keys_view,val_view,out_view);
        return nb::make_tuple(output,old_keys,values);
    },nb::arg("image").noconvert(),nb::arg("offset"));
    module.def("components_clear_border_fast",[](const slimcv::bindings::array& image,Py_ssize_t buffer)->nb::object {
        const auto dtype=image.dtype();
        if(image.ndim()!=2 || buffer<0 || buffer>=image.shape(0) || buffer>=image.shape(1) ||
           !plain_c(image) || !fast_consumer_input(dtype,true,true) ||
           (dtype.kind()!='f' && dtype.itemsize()>Py_ssize_t(sizeof(std::intptr_t))))return nb::none();
        auto plan=view(image,dtype.kind()=='b',true);
        const slimcv::bindings::ValidatedView in_view(image,dtype,"clear_border input changed during allocation");
        slimcv::bindings::array output(dtype,dimensions(image));
        const slimcv::bindings::ValidatedView out_view(output,dtype,"clear_border output changed during allocation",{.writeable=true});
        const auto item_bytes=std::size_t(dtype.itemsize());
        const bool admitted=slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in,auto out){
                plan.data=in.data();
                return slimcv::components_clear_border_fast(plan,out.data(),item_bytes,std::size_t(buffer)+1);
            },in_view,out_view);
        if(!admitted)return nb::none();
        return output;
    },nb::arg("image").noconvert(),nb::arg("buffer_size"));
    module.def("components_remove_small_objects_fast",[](const slimcv::bindings::array& image,std::int64_t threshold,int connectivity)->nb::object {
        const auto dtype=image.dtype();
        const bool boolean=dtype.kind()=='b';
        if(!image.size() || !plain_c(image) || !fast_consumer_input(dtype,true) || threshold<0 ||
           (boolean && (image.ndim()<1 || image.ndim()>3)) ||
           (threshold && dtype.kind()=='u' && dtype.itemsize()>=Py_ssize_t(sizeof(std::intptr_t))) ||
           dtype.itemsize()>Py_ssize_t(sizeof(std::intptr_t)))return nb::none();
        auto plan=view(image,boolean,true);
        if(boolean)connectivity=std::clamp(connectivity,1,int(image.ndim()));
        const slimcv::bindings::ValidatedView in_view(image,dtype,"remove_small_objects input changed during allocation");
        slimcv::bindings::array output(dtype,dimensions(image));
        const slimcv::bindings::ValidatedView out_view(output,dtype,"remove_small_objects output changed during allocation",{.writeable=true});
        const auto item_bytes=std::size_t(dtype.itemsize());
        const bool single_label=slimcv::bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [&](auto in,auto out){
                plan.data=in.data();
                return slimcv::components_remove_small_objects_fast(plan,out.data(),
                    item_bytes,double(threshold),connectivity);
            },in_view,out_view);
        return nb::make_tuple(output,single_label);
    },nb::arg("image").noconvert(),nb::arg("max_size"),nb::arg("connectivity"));
}
#ifdef SLIMCV_COMPONENTS_STANDALONE
NB_MODULE(_components_core,module) {
    if(_import_array()<0)throw nb::python_error();
    bind_components(module);module.def("set_num_threads",&slimcv::set_num_threads);
    module.def("get_num_threads",&slimcv::get_num_threads);module.def("has_avx2",&slimcv::has_avx2);
}
#endif
