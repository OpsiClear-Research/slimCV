#ifdef SLIMCV_COMPONENT_CONSUMERS_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif
#include "bind_numpy.hpp"

#include "slimcv/component_consumers.hpp"
#include "slimcv/runtime.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "execution.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
namespace nb = nanobind;
using namespace slimcv;
namespace slimcv {
std::vector<std::uint64_t> consumer_narrow_unique(const void*, std::size_t, bool);
void consumer_narrow_map(const void*, std::size_t, bool, const std::uint64_t*, const void*,
                         std::size_t, std::size_t, void*);
}
namespace {
PyArrayObject* array(const slimcv::bindings::array& a){return a.array_ptr();}
slimcv::bindings::array checked(PyObject* result){if(!result)throw nb::python_error();return nb::steal<slimcv::bindings::array>(result);}
std::vector<Py_ssize_t> shape(const slimcv::bindings::array& a){return {a.shape(),a.shape()+a.ndim()};}
ComponentsView view(const slimcv::bindings::array& a) {
    bindings::check_array_storage_with_buffers(a);
    ComponentsView v;const auto kind=a.dtype().kind();const auto size=a.itemsize();using P=PixelType;
    if(kind=='b')v.type=P::boolean;
    else if(kind=='i')switch(size){case 1:v.type=P::int8;break;case 2:v.type=P::int16;break;case 4:v.type=P::int32;break;case 8:v.type=P::int64;break;default:throw nb::type_error("unsupported consumer dtype");}
    else if(kind=='u')switch(size){case 1:v.type=P::uint8;break;case 2:v.type=P::uint16;break;case 4:v.type=P::uint32;break;case 8:v.type=P::uint64;break;default:throw nb::type_error("unsupported consumer dtype");}
    else if(kind=='f' && size==2){v.type=P::uint16;v.half=true;}
    else if(kind=='f' && size==4)v.type=P::float32;
    else if(kind=='f' && size==8)v.type=P::float64;
    else throw nb::type_error("unsupported consumer dtype");
    v.data=a.data();v.shape.assign(a.shape(),a.shape()+a.ndim());v.strides.assign(a.strides(),a.strides()+a.ndim());v.swap=!bindings::is_native_byteorder(a.dtype());return v;
}
ConsumerRaster writable(const slimcv::bindings::array& a) {
    if(!a.writeable())throw nb::value_error("assignment destination is read-only");
    bindings::check_array_storage_with_buffers(a);
    ConsumerRaster result;result.data=const_cast<void*>(a.data());result.shape.assign(a.shape(),a.shape()+a.ndim());result.strides.assign(a.strides(),a.strides()+a.ndim());result.itemsize=a.itemsize();return result;
}
slimcv::bindings::array_t<std::intptr_t> indices(const slimcv::bindings::array& a) {
    auto plan=view(a);
    const auto a_dtype=a.dtype();
    const auto a_shape=shape(a);
    const auto count=std::size_t(a.size());
    const bindings::ValidatedView in_view(a,a_dtype,"consumer input changed during allocation",
        {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
    slimcv::bindings::array_t<std::intptr_t> result(a_shape);
    const bindings::ValidatedView out_view(result,slimcv::bindings::dtype::of<std::intptr_t>(),
        "consumer output changed during allocation",{.writeable=true});
    if(a_dtype.kind()=='b') {
        slimcv::bindings::array_t<std::uint8_t> bits(a_shape);
        const bindings::ValidatedView bits_view(bits,slimcv::bindings::dtype::of<std::uint8_t>(),
            "consumer bits changed during allocation",{.writeable=true});
        bindings::ValidatedView::with_gil_released<const std::byte,std::uint8_t,std::intptr_t>(
            [&](auto in,auto bits_span,auto out) {
                plan.data=in.data();
                components_prepare_bool_into(plan,bits_span.data());
                detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto){
                    for(auto i=begin;i<end;++i)out[i]=bits_span[i];
                });
            },in_view,bits_view,out_view);
    } else {
        bindings::ValidatedView::with_gil_released<const std::byte,std::intptr_t>(
            [&](auto in,auto out) {
                plan.data=in.data();
                components_prepare_index_into(plan,out.data());
            },in_view,out_view);
    }
    return result;
}
slimcv::bindings::array_t<std::uint64_t> words(const slimcv::bindings::array& a) {
    if(a.dtype().kind()!='i' && a.dtype().kind()!='u')throw nb::type_error("integer consumer keys required");
    const auto a_shape=shape(a);
    auto plan=view(a);
    const bindings::ValidatedView in_view(a,a.dtype(),"consumer words input changed during allocation",
        {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
    slimcv::bindings::array_t<std::uint64_t> result(a_shape);
    if constexpr(std::is_same_v<std::make_unsigned_t<std::intptr_t>,std::uint64_t>){
        const bindings::ValidatedView out_view(result,slimcv::bindings::dtype::of<std::uint64_t>(),
            "consumer words output changed during allocation",{.writeable=true});
        // The corresponding signed type may alias these unsigned words.
        bindings::ValidatedView::with_gil_released<const std::byte,std::uint64_t>(
            [&](auto in,auto out) {
                plan.data=in.data();
                components_prepare_index_into(plan,reinterpret_cast<std::intptr_t*>(out.data()));
            },in_view,out_view);
    }else{
        const auto prepared=indices(a);
        if(prepared.size()!=result.size())throw nb::value_error("consumer words input changed during preparation");
        auto* output=result.mutable_data();
        const auto* input=prepared.data();
        using IndexWord=std::make_unsigned_t<std::intptr_t>;
        for(Py_ssize_t i=0;i<result.size();++i)output[i]=static_cast<IndexWord>(input[i]);
    }
    return result;
}
slimcv::bindings::array contiguous(const slimcv::bindings::array& a) {
    bindings::check_array_storage_with_buffers(a);
    return checked(PyArray_FromArray(array(a),nullptr,NPY_ARRAY_CARRAY_RO|NPY_ARRAY_ENSUREARRAY));
}
void same_shape(const slimcv::bindings::array& a,const slimcv::bindings::array& b) {if(shape(a)!=shape(b))throw nb::value_error("consumer shape mismatch");}
void native_buffer(const slimcv::bindings::array& a) {if(!bindings::is_native_byteorder(a.dtype()))throw nb::value_error("Big-endian buffer not supported on little-endian compiler");}
bool narrow_labels(const slimcv::bindings::array& a) {
    // Keep sparse small uint16 inputs on the existing path.
    return a.dtype().kind() == 'u' && (a.itemsize() == 1 || (a.itemsize() == 2 && a.size() >= 4096)) &&
        bindings::is_aligned_c(a) && bindings::is_native_byteorder(a.dtype());
}
void pod_buffer(const slimcv::bindings::array& a) {
    const auto kind=a.dtype().kind();if((kind!='b' && kind!='i' && kind!='u' && kind!='f') || (a.itemsize()!=1 && a.itemsize()!=2 && a.itemsize()!=4 && a.itemsize()!=8))throw nb::type_error("No matching signature found");
}
slimcv::bindings::array flattened(const slimcv::bindings::array& a) {
    npy_intp length=-1;PyArray_Dims dims{&length,1};return checked(PyArray_Newshape(array(a),&dims,NPY_CORDER));
}
slimcv::bindings::array cast(const slimcv::bindings::array& a,slimcv::bindings::dtype dtype,NPY_ORDER order) {
    auto* descriptor=reinterpret_cast<PyArray_Descr*>(dtype.ptr());
    Py_INCREF(descriptor);auto result=checked(PyArray_NewLikeArray(array(a),order,descriptor,0));
    if(PyArray_CopyInto(array(result),array(a))<0)throw nb::python_error();
    return result;
}
slimcv::bindings::array scalar(slimcv::bindings::dtype dtype,nb::handle value) {
    slimcv::bindings::array output(dtype,std::vector<Py_ssize_t>{});
    if(PyObject_SetItem(output.ptr(),nb::tuple().ptr(),value.ptr())<0)throw nb::python_error();
    return output;
}
using Labels=slimcv::bindings::array_t<std::intptr_t,slimcv::bindings::array::c_style>;
const std::intptr_t* label_data(const Labels& labels,std::vector<std::intptr_t>& storage,
                                const slimcv::bindings::array* out=nullptr) {
    bindings::check_array_storage_with_buffers(labels);
    if(out)bindings::check_array_storage_with_buffers(*out);
    if(!Labels::check_(labels))throw nb::value_error("consumer label layout changed during conversion");
    const auto* data=static_cast<const std::intptr_t*>(static_cast<const slimcv::bindings::array&>(labels).data());
    if(reinterpret_cast<std::uintptr_t>(data)%alignof(std::intptr_t) || (out && bindings::spans_overlap(labels,*out))){
        storage.resize(std::size_t(labels.size()));
        if(!storage.empty())std::memcpy(storage.data(),data,storage.size()*sizeof(std::intptr_t));
        return storage.data();
    }
    return data;
}
nb::object dense_assign(nb::object output,nb::object supplied_keys,nb::object supplied_values) {
    // Arbitrary allocator results and ndarray subclasses retain their own
    // checked __setitem__ protocol, including readonly/strided destinations.
    if(PyArray_CheckExact(output.ptr()) && PyArray_CheckExact(supplied_keys.ptr()) && PyArray_CheckExact(supplied_values.ptr())) {
        auto out=nb::borrow<slimcv::bindings::array>(output),keys=nb::borrow<slimcv::bindings::array>(supplied_keys),values=nb::borrow<slimcv::bindings::array>(supplied_values);
        const auto key_kind=keys.dtype().kind(),value_kind=values.dtype().kind();
        const bool typed=out.ndim()==1 && out.writeable() && (out.flags()&slimcv::bindings::array::c_style)
            && keys.ndim()==1 && values.ndim()==1 && keys.size()==values.size() && (values.flags()&slimcv::bindings::array::c_style)
            && (key_kind=='i' || key_kind=='u') && (value_kind=='b' || value_kind=='i' || value_kind=='u' || value_kind=='f')
            && PyArray_TYPE(array(keys))<NPY_USERDEF && PyArray_TYPE(array(values))<NPY_USERDEF
            && values.itemsize()<=8 && PyArray_EquivTypes(PyArray_DESCR(array(values)),PyArray_DESCR(array(out)));
        if(typed) {
            bindings::check_array_storage_with_buffers(out);
            bindings::check_array_storage_with_buffers(values);
            if(!bindings::spans_overlap(out,values)) {
                bindings::check_array_storage_with_buffers(keys);
                const auto out_dtype=out.dtype(),values_dtype=values.dtype();
                const auto out_len=out.size(),val_len=values.size();
                // Snapshot keys before writes; overlapping values require the
                // compiled NumPy assignment provider's copy/alias semantics.
                auto old=words(keys);
                bindings::revalidate_array(out,out_dtype,&out_len,1,true,false,true,true,"consumer destination changed during allocation");
                bindings::revalidate_array(values,values_dtype,&val_len,1,true,false,false,true,"consumer values changed during allocation");
                if(bindings::spans_overlap(out,values))throw nb::value_error("consumer buffers overlapped after allocation");
                const auto count=std::size_t(out_len);bool in_bounds=true;
                const auto* old_data=old.data();const auto length=std::size_t(old.size());
                {nb::gil_scoped_release release;for(std::size_t i=0;i<length;++i)if(old_data[i]>=count){in_bounds=false;break;}}
                if(in_bounds) {
                    const auto bytes=std::size_t(out.itemsize());
                    const auto* source=values.data();auto* target=out.mutable_data();
                    {nb::gil_scoped_release release;consumer_scatter_into(old_data,source,length,bytes,target,count);}
                    return output;
                }
            }
        }
    }
    if(PyObject_SetItem(output.ptr(),supplied_keys.ptr(),supplied_values.ptr())<0)throw nb::python_error();
    return output;
}
}
void bind_component_consumers(nb::module_& m) {
    m.attr("component_consumers_interface_version")=component_consumers_interface_version;
    m.attr("consumer_dense_assignment_version")=1;
    m.attr("_consumer_numpy_header_abi")=nb::int_(NPY_ABI_VERSION);
    m.attr("_consumer_numpy_target_api")=nb::int_(NPY_FEATURE_VERSION);
    m.attr("_consumer_numpy_runtime_abi")=nb::int_(PyArray_GetNDArrayCVersion());
    m.attr("_consumer_numpy_runtime_api")=nb::int_(PyArray_GetNDArrayCFeatureVersion());
#ifndef NDEBUG
    m.attr("_consumer_gil_assertions")=true;
#else
    m.attr("_consumer_gil_assertions")=false;
#endif
    nb::class_<ConsumerCounts>(m,"_ConsumerCounts")
        .def_prop_ro("maximum",[](const ConsumerCounts& c){return nb::int_(c.maximum);})
        .def_ro("empty",&ConsumerCounts::empty)
        .def_prop_ro("keys",[](const ConsumerCounts& c){slimcv::bindings::array_t<std::uint64_t> a(c.keys.size());if(!c.keys.empty())std::memcpy(a.mutable_data(),c.keys.data(),c.keys.size()*8);return a;})
        .def_prop_ro("sizes",[](const ConsumerCounts& c){slimcv::bindings::array_t<std::intptr_t> a(c.sizes.size());if(!c.sizes.empty())std::memcpy(a.mutable_data(),c.sizes.data(),c.sizes.size()*sizeof(std::intptr_t));return a;});
    m.def("consumer_copy",[](const slimcv::bindings::array& a,nb::object dtype,bool keep_order){return cast(a,dtype.is_none() ? a.dtype():slimcv::bindings::dtype::from_args(dtype),keep_order ? NPY_KEEPORDER:NPY_CORDER);});
    m.def("consumer_assign",[](const slimcv::bindings::array& out,nb::handle source){
        nb::slice all{nb::none(),nb::none(),nb::none()};if(PyObject_SetItem(out.ptr(),all.ptr(),source.ptr())<0)throw nb::python_error();return out;
    });
    m.def("consumer_indices",&indices);
    m.def("consumer_empty",[](std::vector<Py_ssize_t> dimensions,slimcv::bindings::dtype dtype){return slimcv::bindings::array(dtype,dimensions);});
    m.def("consumer_arange",[](nb::handle start,nb::handle stop,nb::handle step){return checked(PyArray_ArangeObj(start.ptr(),stop.ptr(),step.ptr(),nullptr));});
    m.def("consumer_sequence",[](std::size_t count,std::uint64_t offset,bool zero,slimcv::bindings::dtype dtype){
        slimcv::bindings::array_t<std::uint64_t> raw(count);
        auto* raw_data=raw.mutable_data();
        {nb::gil_scoped_release release;detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i)raw_data[i]=zero && i==0 ? 0 : offset+i-std::size_t(zero);});}
        return cast(raw,dtype,NPY_CORDER);
    });
    m.def("consumer_min_negative",[](const slimcv::bindings::array& a){const auto plan=view(a);bool negative;{nb::gil_scoped_release release;negative=consumer_min_negative(plan);}return negative;});
    m.def("consumer_bool_keys",[](const slimcv::bindings::array& a){
        auto prepared=indices(a);
        const auto a_shape=shape(a);
        const bindings::ValidatedView prep_view(prepared,slimcv::bindings::dtype::of<std::intptr_t>(),"consumer bool keys input changed during allocation");
        slimcv::bindings::array_t<std::uint8_t> out(a_shape);
        const bindings::ValidatedView out_view(out,slimcv::bindings::dtype::of<std::uint8_t>(),"consumer bool keys output changed during allocation",{.writeable=true});
        bindings::ValidatedView::with_gil_released<const std::intptr_t,std::uint8_t>(
            [&](auto prep_span,auto out_span){
                consumer_truth_into(prep_span.data(),out_span.data(),static_cast<Py_ssize_t>(prep_span.size()),false);
            },prep_view,out_view);
        return out;
    });
    m.def("consumer_isolated_labels",[](const slimcv::bindings::array_t<std::uint8_t,slimcv::bindings::array::c_style>& keys){
        bindings::check_array_storage_with_buffers(keys);
        const auto k_shape=shape(keys);
        const bindings::ValidatedView keys_view(keys,slimcv::bindings::dtype::of<std::uint8_t>(),"consumer isolated labels keys changed during allocation",{.require_aligned=false});
        slimcv::bindings::array_t<std::intptr_t> output(k_shape);
        const bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<std::intptr_t>(),"consumer isolated labels output changed during allocation",{.writeable=true});
        bindings::ValidatedView::with_gil_released<const std::uint8_t,std::intptr_t>(
            [&](auto key_span,auto out_span){
                const auto count=key_span.size();
                detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto){
                    for(auto i=begin;i<end;++i)out_span[i]=key_span[i] ? std::intptr_t(i+1):0;
                });
            },keys_view,out_view);
        return output;
    },nb::arg("keys").noconvert());
    m.def("consumer_invert",[](const slimcv::bindings::array& a,const slimcv::bindings::array& out){
        if(out.dtype().kind()!='b')throw nb::type_error("boolean consumer output required");
        if(!out.writeable())throw nb::value_error("output array is read-only");
        same_shape(a,out);
        const auto out_dtype=out.dtype();
        const auto out_shape=shape(out);
        const bindings::ValidatedView out_view(out,out_dtype,"consumer invert output changed during allocation",
            {.writeable=true,.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        auto prepared=indices(a);
        const auto a_shape=shape(a);
        if(a_shape!=out_shape)throw nb::value_error("consumer invert input changed during preparation");
        const bindings::ValidatedView prep_view(prepared,slimcv::bindings::dtype::of<std::intptr_t>(),"consumer invert input changed during allocation");
        slimcv::bindings::array_t<std::uint8_t> bits(a_shape);
        const bindings::ValidatedView bits_view(bits,slimcv::bindings::dtype::of<std::uint8_t>(),"consumer invert bits changed during allocation",{.writeable=true});
        auto destination=writable(out);
        bindings::ValidatedView::with_gil_released<const std::intptr_t,std::uint8_t,std::byte>(
            [&](auto prep_span,auto bits_span,auto out_span){
                destination.data=out_span.data();
                consumer_truth_into(prep_span.data(),bits_span.data(),static_cast<Py_ssize_t>(prep_span.size()),false);
                consumer_bool_write(bits_span.data(),destination,true);
            },prep_view,bits_view,out_view);
        return out;
    });
    m.def("consumer_count",[](const Labels& a){
        std::vector<std::intptr_t> storage;
        const auto* data=label_data(a,storage);const auto size=std::size_t(a.size());
        ConsumerCounts counts;
        {nb::gil_scoped_release release;counts=consumer_count(data,size);}
        return counts;
    });
    m.def("consumer_filter",[](const Labels& labels,const ConsumerCounts& counts,double threshold,const slimcv::bindings::array& out){
        same_shape(labels,out);pod_buffer(out);const auto target=writable(out);
        std::vector<std::intptr_t> storage;
        const auto* data=label_data(labels,storage,&out);
        {nb::gil_scoped_release release;consumer_filter_into(data,counts,threshold,target);}
        return out;
    });
    m.def("consumer_border",[](std::vector<std::size_t> dimensions,std::vector<std::size_t> stops,std::vector<std::size_t> starts){
        slimcv::bindings::array_t<bool> out(std::vector<Py_ssize_t>(dimensions.begin(),dimensions.end()));
        auto* out_data=reinterpret_cast<std::uint8_t*>(out.mutable_data());
        {nb::gil_scoped_release release;consumer_border_into(out_data,dimensions,stops,starts);}
        return out;
    });
    m.def("consumer_clear",[](const Labels& labels,const slimcv::bindings::array& border,std::size_t number,const slimcv::bindings::array& out,nb::handle bgval){
        pod_buffer(out);
        const auto out_dtype=out.dtype();
        auto fill=scalar(out_dtype,bgval);
        if(!fill.dtype().is(out_dtype))throw nb::value_error("consumer output dtype changed during scalar conversion");
        same_shape(labels,border);same_shape(labels,out);
        if(!out.writeable())throw nb::value_error("assignment destination is read-only");
        if(border.dtype().kind()!='b')throw nb::type_error("boolean border required");
        if(!Labels::check_(labels))throw nb::value_error("consumer label layout changed during conversion");
        const auto l_dtype=labels.dtype();
        const bindings::ValidatedView labels_view(labels,l_dtype,"consumer clear labels changed during conversion",{.require_aligned=false,.require_native=false});
        const bindings::ValidatedView out_view(out,out_dtype,"consumer clear output changed during conversion",{.writeable=true,.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        const bindings::ValidatedView fill_view(fill,out_dtype,"consumer clear fill changed during conversion",{.require_aligned=false,.require_native=false});
        auto bits=contiguous(border);
        labels_view.validate();
        out_view.validate();
        fill_view.validate();
        if(bits.dtype().kind()!='b' || bits.itemsize()!=1 || !bindings::shapes_equal(bits,labels) || !bindings::is_c_contiguous(bits))
            throw nb::value_error("consumer clear border changed during conversion");
        bindings::check_array_storage_with_buffers(bits);
        const auto target=writable(out);
        std::vector<std::intptr_t> storage;
        const auto* data=label_data(labels,storage,&out);
        const auto* border_data=static_cast<const std::uint8_t*>(bits.data());
        const auto size=std::size_t(labels_view.size());const auto* fill_data=fill_view.data();
        {nb::gil_scoped_release release;
            const auto remove=consumer_border_ids(data,border_data,size,number);
            consumer_clear_into(data,remove.data(),number,fill_data,target);
        }
        return out;
    });
    m.def("consumer_unique",[](const slimcv::bindings::array& a){
        std::vector<std::uint64_t> keys;
        if (narrow_labels(a)) {
            bindings::check_array_storage_with_buffers(a);
            const auto* input = a.data();
            const auto count = a.size();
            const bool wide = a.itemsize() == 2;
            nb::gil_scoped_release release;
            keys = consumer_narrow_unique(input, count, wide);
        } else {
            auto input=words(a);
            const auto* input_data=input.data();
            const auto input_size=input.size();
            nb::gil_scoped_release release;
            keys=consumer_sorted_unique(input_data,input_size);
        }
        slimcv::bindings::array_t<std::uint64_t> raw(keys.size());
        if(!keys.empty())std::memcpy(raw.mutable_data(),keys.data(),keys.size()*8);
        return cast(raw,a.dtype(),NPY_CORDER);
    });
    m.def("consumer_map",[](const slimcv::bindings::array& index,const slimcv::bindings::array& keys,const slimcv::bindings::array& values,nb::object supplied,
                            bool relabel){
        if(index.dtype().kind()!='i' && index.dtype().kind()!='u')throw nb::type_error("The dtype of an array to be remapped should be integer.");
        bindings::check_array_storage_with_buffers(index);bindings::check_array_storage_with_buffers(values);
        native_buffer(index);native_buffer(values);pod_buffer(values);if(values.size()<keys.size())throw nb::value_error("insufficient map values");
        const auto index_shape=shape(index);
        const auto total_count=index.size();
        const auto keys_count=keys.size();
        const auto index_bits=unsigned(index.itemsize()*8);
        const auto values_dtype=values.dtype();
        const auto values_shape=shape(values);
        auto flat=flattened(index);if(!flat.writeable())throw nb::value_error("buffer source array is read-only");
        if(!keys.writeable() && PyArray_EquivTypes(PyArray_DESCR(array(keys)),PyArray_DESCR(array(index))))throw nb::value_error("buffer source array is read-only");
        const auto flat_dtype=flat.dtype();
        const bool narrow = relabel && keys_count <= 65536 && narrow_labels(flat);
        slimcv::bindings::array_t<std::uint64_t> indices;
        if (!narrow) indices=words(flat);
        auto old=words(keys);
        slimcv::bindings::array out=supplied.is_none() ? slimcv::bindings::array(values_dtype,index_shape) : slimcv::bindings::cast_array(supplied);
        native_buffer(out);pod_buffer(out);
        if(shape(out)!=index_shape)throw nb::value_error("consumer shape mismatch");
        if(!(out.flags()&slimcv::bindings::array::c_style))throw nb::value_error("C-order map output required");
        const auto out_dtype=out.dtype();
        const auto out_ndim=out.ndim();
        const std::vector<Py_ssize_t> out_strides(out.strides(),out.strides()+out_ndim);
        if(!values.writeable() && PyArray_EquivTypes(PyArray_DESCR(array(values)),PyArray_DESCR(array(out))))throw nb::value_error("buffer source array is read-only");
        bindings::revalidate_array(values,values_dtype,values_shape.data(),Py_ssize_t(values_shape.size()),false,false,false,true,"consumer map values changed during allocation");
        auto destination=writable(out);auto source=cast(values,out_dtype,NPY_CORDER);
        const auto source_shape=shape(source);
        bindings::revalidate_array(out,out_dtype,index_shape.data(),out_ndim,true,false,true,true,"consumer map output changed during allocation");
        if(!std::equal(out_strides.begin(),out_strides.end(),out.strides()))throw nb::value_error("consumer map output strides changed during allocation");
        destination=writable(out);
        bindings::revalidate_array(old,slimcv::bindings::dtype::of<std::uint64_t>(),&keys_count,1,true,true,false,true,"consumer map keys changed during allocation");
        bindings::revalidate_array(source,out_dtype,source_shape.data(),Py_ssize_t(source_shape.size()),true,false,false,true,"consumer map source changed during allocation");
        bindings::revalidate_array(flat,flat_dtype,&total_count,1,narrow,narrow,false,true,"consumer map flat input changed during allocation");
        if (narrow && !bindings::spans_overlap(flat, out)) {
            const auto* input = flat.data();
            const auto count = flat.size();
            const auto* old_data = old.data();
            const auto* source_data = source.data();
            const auto old_size = old.size();
            nb::gil_scoped_release release;
            consumer_narrow_map(input,count,index_bits==16,old_data,source_data,old_size,destination.itemsize,destination.data);
        } else {
            if (narrow) {
                indices=words(flat);
                bindings::revalidate_array(out,out_dtype,index_shape.data(),out_ndim,true,false,true,true,"consumer map output changed during allocation");
                if(!std::equal(out_strides.begin(),out_strides.end(),out.strides()))throw nb::value_error("consumer map output strides changed during allocation");
                destination=writable(out);
                bindings::revalidate_array(old,slimcv::bindings::dtype::of<std::uint64_t>(),&keys_count,1,true,true,false,true,"consumer map keys changed during allocation");
                bindings::revalidate_array(source,out_dtype,source_shape.data(),Py_ssize_t(source_shape.size()),true,false,false,true,"consumer map source changed during allocation");
            }
            bindings::revalidate_array(indices,slimcv::bindings::dtype::of<std::uint64_t>(),&total_count,1,true,true,false,true,"consumer map indices changed during allocation");
            const auto* idx_data = indices.data();
            const auto idx_size = indices.size();
            const auto* old_data = old.data();
            const auto* source_data = source.data();
            const auto old_size = old.size();
            nb::gil_scoped_release release;
            consumer_map_into(idx_data,idx_size,old_data,source_data,old_size,destination.itemsize,index_bits,destination.data);
        }
        return out;
    },nb::arg("index"),nb::arg("keys"),nb::arg("values"),nb::arg("out")=nb::none(),nb::arg("relabel")=false);
    m.def("consumer_max",[](const slimcv::bindings::array& a)->nb::object {
        if(!a.size())throw nb::value_error("zero-size array to reduction operation maximum which has no identity");
        auto prepared=words(a);std::uint64_t maximum=prepared.data()[0];
        for(Py_ssize_t i=1;i<a.size();++i){const auto x=prepared.data()[i];if(a.dtype().kind()=='i' ? std::int64_t(x)>std::int64_t(maximum) : x>maximum)maximum=x;}
        slimcv::bindings::array_t<std::uint64_t> raw(1);raw.mutable_data()[0]=maximum;auto typed=cast(raw,a.dtype(),NPY_CORDER);return typed.attr("__getitem__")(0);
    });
    const auto numpy=nb::module_::import_("numpy");
    const nb::object zeros=numpy.attr("zeros");
    m.def("consumer_dense_assign",&dense_assign);
    m.def("consumer_dense",[zeros](nb::object supplied_keys,nb::object supplied_values,nb::handle length,nb::object dtype){
        // Allocation is the shape/dtype authority, including object zeros.
        // No upstream ArrayMap or map_array implementation is called.
        return dense_assign(zeros(length,nb::arg("dtype")=dtype),supplied_keys,supplied_values);
    });
    m.def("consumer_scatter",[](const slimcv::bindings::array& cache,nb::handle index,nb::handle values){
        const auto kind=cache.dtype().kind();
        const bool integer_scalar=(PyLong_Check(index.ptr()) && !PyBool_Check(index.ptr())) || PyArray_IsScalar(index.ptr(),Integer);
        const bool scalar_cache=integer_scalar && cache.ndim()==1 && cache.writeable()
            && (kind=='b' || kind=='i' || kind=='u' || kind=='f') && cache.itemsize()<=8;
        if(scalar_cache)slimcv::bindings::check_array_storage_with_buffers(cache);
        if(scalar_cache && cache.strides(0)==cache.itemsize()) {
            auto location=PyNumber_AsSsize_t(index.ptr(),PyExc_IndexError);
            if(PyErr_Occurred()) {
                // NumPy distinguishes large scalar integers from integers
                // outside its index protocol. Keep that checked authority.
                PyErr_Clear();
                if(PyObject_SetItem(cache.ptr(),index.ptr(),values.ptr())<0)throw nb::python_error();
                return;
            }
            const auto original=location;if(location<0)location+=cache.size();
            if(location<0 || location>=cache.size()) {
                const auto message="index "+std::to_string(original)+" is out of bounds for axis 0 with size "+std::to_string(cache.size());
                throw nb::index_error(message.c_str());
            }
            auto value=scalar(cache.dtype(),values);
            if(cache.ndim()!=1 || cache.strides(0)!=cache.itemsize() || location>=cache.size()
                || !value.dtype().is(cache.dtype()))
                throw nb::value_error("consumer cache changed during scalar conversion");
            slimcv::bindings::check_array_storage_with_buffers(cache);
            auto target=writable(cache);const std::uint64_t key=std::uint64_t(location);
            const auto count=std::size_t(cache.size());
            const auto* value_data=value.data();
            {nb::gil_scoped_release release;consumer_scatter_into(&key,value_data,1,target.itemsize,target.data,count);}return;
        }
        // NumPy's native assignment provider is also the reference authority
        // for advanced-index broadcasting, casting and partial-error state.
        if(PyObject_SetItem(cache.ptr(),index.ptr(),values.ptr())<0)throw nb::python_error();
    });
    m.def("consumer_compact",[](const slimcv::bindings::array& a){
        auto plan=view(a);
        const bindings::ValidatedView a_view(a,a.dtype(),"consumer compact input changed during allocation",{.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        const auto a_dtype=a_view.dtype();
        const auto a_ndim=a_view.ndim();
        const auto* a_shape=a_view.shape_data();
        const auto* a_strides=a_view.strides_data();
        slimcv::bindings::array_t<std::uint8_t> prepared(shape(a));
        a_view.validate();
        plan.data=a_view.data();
        auto* prep_mut=prepared.mutable_data();
        {nb::gil_scoped_release release;consumer_nonzero_into(plan,prep_mut);}
        const auto a_count=a.size();
        const auto a_itemsize=std::size_t(a_dtype.itemsize());
        if(prepared.size()!=a_count)throw nb::value_error("consumer compact input changed during preparation");
        std::vector<std::intptr_t> positions;positions.reserve(std::size_t(a_count));for(Py_ssize_t i=0;i<a_count;++i)if(prepared.data()[i])positions.push_back(i);
        slimcv::bindings::array_t<std::intptr_t> key_storage(std::vector<Py_ssize_t>{Py_ssize_t(positions.size()),1});
        if(!positions.empty())std::memcpy(key_storage.mutable_data(),positions.data(),positions.size()*sizeof(std::intptr_t));
        npy_intp key_count=npy_intp(positions.size());PyArray_Dims key_shape{&key_count,1};
        auto keys=checked(PyArray_Newshape(array(key_storage),&key_shape,NPY_CORDER));
        bindings::revalidate_array(a,a_dtype,a_shape,a_ndim,false,false,false,true,"consumer compact input changed during allocation");
        if(a_ndim!=0 && !std::equal(a_strides,a_strides+a_ndim,a.strides()))throw nb::value_error("consumer compact strides changed during allocation");
        auto source=contiguous(a);
        slimcv::bindings::array values(a_dtype,std::vector<Py_ssize_t>{Py_ssize_t(positions.size())});
        bindings::revalidate_array(source,a_dtype,a_shape,a_ndim,true,false,false,true,"consumer compact source changed during allocation");
        if(!values.dtype().is(a_dtype) || values.itemsize()!=Py_ssize_t(a_itemsize) || values.size()!=Py_ssize_t(positions.size()) || !bindings::is_c_contiguous(values) || !values.writeable())
            throw nb::value_error("consumer compact output changed during allocation");
        for(std::size_t i=0;i<positions.size();++i)std::memcpy(static_cast<char*>(values.mutable_data())+i*a_itemsize,static_cast<const char*>(source.data())+positions[i]*a_itemsize,a_itemsize);
        return nb::make_tuple(keys,values);
    });
}
#ifdef SLIMCV_COMPONENT_CONSUMERS_STANDALONE
void bind_components(nb::module_&);
NB_MODULE(_component_consumers_core,m) {
    if(_import_array()<0)throw nb::python_error();
    bind_components(m);
    bind_component_consumers(m);
    m.def("set_num_threads",&set_num_threads);
    m.def("get_num_threads",&get_num_threads);
    m.def("has_avx2",&has_avx2);
}
#endif
