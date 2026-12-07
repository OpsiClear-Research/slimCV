#include <slimcv/regionprops_state.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <cstring>
#include <array>
#include <stdexcept>
#include <memory>
#include <vector>
#include <limits>

namespace nb = nanobind;
namespace {
struct Prepared {
    slimcv::bindings::array owner;
    slimcv::detail::RegionPropsState state;
};
bool descriptor(const slimcv::bindings::array& a,slimcv::ComponentsView& v) {
    if((a.ndim()!=2 && a.ndim()!=3) || !slimcv::bindings::is_native_byteorder(a.dtype()))return false;
    const auto kind=a.dtype().kind();const auto bytes=a.itemsize();
    if((kind!='i' && kind!='u') || (bytes!=1 && bytes!=2 && bytes!=4 && bytes!=8))return false;
    using P=slimcv::PixelType;
    if(kind=='i')v.type=bytes==1?P::int8:bytes==2?P::int16:bytes==4?P::int32:P::int64;
    else v.type=bytes==1?P::uint8:bytes==2?P::uint16:bytes==4?P::uint32:P::uint64;
    v.data=a.data();
    for(Py_ssize_t i=0;i<a.ndim();++i){v.shape.push_back(std::size_t(a.shape(i)));v.strides.push_back(a.strides(i));}
    return true;
}
bool unchanged(const Prepared& p,const slimcv::bindings::array& a) {
    slimcv::ComponentsView current;
    return descriptor(a,current) && current.data==p.state.labels.data && current.type==p.state.labels.type
        && current.shape==p.state.labels.shape && current.strides==p.state.labels.strides;
}
bool region_shape(const Prepared& p,std::size_t index,const slimcv::bindings::array& a) {
    if(index>=p.state.regions.size() || std::size_t(a.ndim())!=p.state.labels.shape.size())return false;
    const auto& r=p.state.regions[index];
    for(Py_ssize_t d=0;d<a.ndim();++d)if(std::size_t(a.shape(d))!=r.stop[d]-r.start[d])return false;
    return true;
}
bool bool_storage(const slimcv::bindings::array& a) {
    return a.dtype().kind()=='b' && a.itemsize()==1
        && (a.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style));
}
std::array<std::ptrdiff_t,3> strides(const slimcv::bindings::array& a) {
    std::array<std::ptrdiff_t,3> result{};
    for(Py_ssize_t d=0;d<a.ndim();++d)result[std::size_t(d)]=a.strides(d);
    return result;
}
bool scalar_f64(const nb::object& value,double& output) {
    if (Py_TYPE(value.ptr()) != &PyDoubleArrType_Type) return false;
    PyArray_ScalarAsCtype(value.ptr(), &output);
    if(PyErr_Occurred())throw nb::python_error();
    return true;
}
nb::object scalar_value(const slimcv::detail::RegionPropsScalar64& result) {
    // PyArray_Scalar copies the exact word into a NumPy scalar. No temporary
    // 0D ndarray, Python __getitem__, float conversion, or NaN canonicalization.
    auto bits=result.bits;
    auto dtype=slimcv::bindings::dtype::of<double>();
    auto* value=PyArray_Scalar(&bits,dtype.descr(),nullptr);
    if(!value)throw nb::python_error();
    return nb::steal<nb::object>(value);
}
nb::object scalar_result(const slimcv::detail::RegionPropsScalar64& result) {
    return nb::make_tuple(scalar_value(result),result.fp_status);
}
bool exact_array(const nb::handle& value) {
    return PyArray_CheckExact(value.ptr());
}
bool scaled_workers(const nb::handle& value,int& workers) {
    if(!PyLong_CheckExact(value.ptr()))return false;
    const long n=PyLong_AsLong(value.ptr());
    if(PyErr_Occurred()){PyErr_Clear();return false;}
    if(n<1 || n>std::numeric_limits<int>::max())return false;
    workers=int(n);return true;
}
bool scaled_matrix(const slimcv::bindings::array& a,int number,bool writable) {
    return a.ndim()==2 && (a.shape(1)==2 || a.shape(1)==3)
        && std::size_t(a.shape(0))<=slimcv::detail::regionprops_coords_scaled_max_elements
        && a.dtype().num()==number && slimcv::bindings::is_native_byteorder(a.dtype())
        && (a.flags()&slimcv::bindings::array::f_style)
        && reinterpret_cast<std::uintptr_t>(a.data())%std::size_t(a.itemsize())==0
        && (!writable || (a.owndata() && a.writeable()));
}
slimcv::bindings::array scaled_output(std::size_t count,std::size_t ndim,const slimcv::bindings::dtype& dtype) {
    const auto n=Py_ssize_t(count),d=Py_ssize_t(ndim),bytes=dtype.itemsize();
    return slimcv::bindings::array(dtype,std::vector<Py_ssize_t>{n,d},
        std::vector<Py_ssize_t>{n?bytes:0,n?n*bytes:0});
}
bool scaled_shape(const nb::handle& value,std::size_t ndim,std::array<std::size_t,3>& shape) {
    if(!PyTuple_CheckExact(value.ptr()) || std::size_t(PyTuple_GET_SIZE(value.ptr()))!=ndim)return false;
    for(std::size_t d=0;d<ndim;++d) {
        auto* item=PyTuple_GET_ITEM(value.ptr(),Py_ssize_t(d));
        if(!PyLong_CheckExact(item))return false;
        shape[d]=PyLong_AsSize_t(item);
        if(PyErr_Occurred()){PyErr_Clear();return false;}
    }
    return true;
}
bool scaled_disjoint(const slimcv::bindings::array& values,const slimcv::bindings::array& coefficient) {
    if(!values.size())return true;
    const auto first=reinterpret_cast<std::uintptr_t>(values.data());
    const auto last=first+std::size_t(values.nbytes());
    for(Py_ssize_t d=0;d<coefficient.size();++d) {
        const auto p=reinterpret_cast<std::uintptr_t>(static_cast<const char*>(coefficient.data())+d*coefficient.strides(0));
        if(p<last && first<p+std::size_t(coefficient.itemsize()))return false;
    }
    return true;
}
bool scaled_coefficients(const nb::handle& value,std::size_t ndim,bool spacing,std::array<double,3>& result) {
    if(!exact_array(value))return false;
    const auto a=nb::borrow<slimcv::bindings::array>(value);
    if(a.ndim()!=1 || std::size_t(a.size())!=ndim || !slimcv::bindings::is_native_byteorder(a.dtype())
       || slimcv::bindings::has_metadata(a.dtype()))return false;
    const int number=a.dtype().num();
    const bool f64=number==slimcv::bindings::dtype::of<double>().num();
    const bool f32=number==slimcv::bindings::dtype::of<float>().num();
    const bool integer=!spacing && number==slimcv::bindings::dtype::of<std::intptr_t>().num();
    if(!f64 && !f32 && !integer)return false;
    slimcv::bindings::check_array_storage(a);
    for(std::size_t d=0;d<ndim;++d) {
        const auto* p=static_cast<const char*>(a.data())+Py_ssize_t(d)*a.strides(0);
        if(f64)std::memcpy(&result[d],p,sizeof(double));
        else if(f32) {
            std::uint32_t bits;std::memcpy(&bits,p,sizeof(bits));
            const auto exponent=(bits>>23)&255u;
            if(exponent==255u || (!exponent && (bits&0x7fffffu)))return false;
            float input;std::memcpy(&input,p,sizeof(input));result[d]=double(input);
        } else {
            std::intptr_t input;std::memcpy(&input,p,sizeof(input));
            // Conversion is exact and cannot set an inexact FP flag before refusal.
            if(input<-(std::int64_t(1)<<53) || input>(std::int64_t(1)<<53))return false;
            result[d]=double(input);
        }
    }
    return true;
}
}

void bind_regionprops_state(nb::module_& m) {
    m.def("regionprops_state_coords_scaled_local",[](const nb::object& value,const nb::object& budget)->nb::object {
        int workers;if(!exact_array(value) || !scaled_workers(budget,workers))return nb::none();
        const auto mask=nb::borrow<slimcv::bindings::array>(value);
        if((mask.ndim()!=2 && mask.ndim()!=3) || !bool_storage(mask)
           || std::size_t(mask.size())>slimcv::detail::regionprops_coords_scaled_max_elements)return nb::none();
        std::array<std::size_t,3> shape{};
        auto snapshot = slimcv::bindings::sized_tuple(mask.ndim());
        for(Py_ssize_t d=0;d<mask.ndim();++d) {
            shape[std::size_t(d)]=std::size_t(mask.shape(d));
            if(shape[std::size_t(d)]>slimcv::detail::regionprops_coords_scaled_max_extent)return nb::none();
            slimcv::bindings::tuple_set_item(snapshot, d, nb::int_(shape[std::size_t(d)]));
        }
        slimcv::bindings::check_array_storage(mask);
        const auto* data=static_cast<const std::uint8_t*>(mask.data());
        const auto ndim=std::size_t(mask.ndim()),elements=std::size_t(mask.size());
        const auto steps=strides(mask);
        std::size_t count;{nb::gil_scoped_release release;count=slimcv::detail::regionprops_mask_population(data,elements);}
        auto output=scaled_output(count,ndim,slimcv::bindings::dtype::of<std::intptr_t>());
        if(std::size_t(mask.ndim())!=ndim || !bool_storage(mask) || std::size_t(mask.size())!=elements || strides(mask)!=steps)
            throw nb::value_error("regionprops mask changed during allocation");
        for(std::size_t d=0;d<ndim;++d)
            if(std::size_t(mask.shape(Py_ssize_t(d)))!=shape[d])
                throw nb::value_error("regionprops mask changed during allocation");
        slimcv::bindings::check_array_storage(mask);
        data=static_cast<const std::uint8_t*>(mask.data());
        auto* coordinates=static_cast<std::intptr_t*>(output.mutable_data());
        bool ok;{nb::gil_scoped_release release;ok=slimcv::detail::regionprops_coords_scaled_local_into(data,ndim,shape,steps,count,coordinates,workers);}
        if(!ok)return nb::none();
        return nb::make_tuple(output,snapshot);
    },nb::arg("mask"),nb::arg("workers"));
    m.def("regionprops_state_coords_scaled_origin_into",[](const nb::object& value,const nb::object& origin,const nb::object& mask_shape,const nb::object& budget)->nb::object {
        int workers;if(!exact_array(value) || !exact_array(origin) || !scaled_workers(budget,workers))return nb::none();
        auto coordinates=nb::borrow<slimcv::bindings::array>(value);const auto origins=nb::borrow<slimcv::bindings::array>(origin);
        if(!scaled_matrix(coordinates,slimcv::bindings::dtype::of<std::intptr_t>().num(),true)
           || origins.ndim()!=1 || origins.size()!=coordinates.shape(1)
           || origins.dtype().num()!=slimcv::bindings::dtype::of<std::intptr_t>().num()
           || !slimcv::bindings::is_native_byteorder(origins.dtype()) || slimcv::bindings::has_metadata(origins.dtype()))return nb::none();
        std::array<std::size_t,3> shape{};const auto ndim=std::size_t(coordinates.shape(1));
        if(!scaled_shape(mask_shape,ndim,shape))return nb::none();
        slimcv::bindings::check_array_storage(coordinates);slimcv::bindings::check_array_storage(origins);
        if(!scaled_disjoint(coordinates,origins))return nb::none();
        std::array<std::intptr_t,3> offsets{};
        for(std::size_t d=0;d<ndim;++d)std::memcpy(&offsets[d],static_cast<const char*>(origins.data())+Py_ssize_t(d)*origins.strides(0),sizeof(std::intptr_t));
        auto* data=static_cast<std::intptr_t*>(coordinates.mutable_data());const auto count=std::size_t(coordinates.shape(0));
        bool ok;{nb::gil_scoped_release release;ok=slimcv::detail::regionprops_coords_scaled_origin_into(data,count,ndim,shape,offsets,workers);}
        return ok?nb::object(nb::bool_(true)):nb::object(nb::none());
    },nb::arg("indices"),nb::arg("origin"),nb::arg("mask_shape"),nb::arg("workers"));
    m.def("regionprops_state_coords_scaled_multiply_f64",[](const nb::object& value,const nb::object& spacing,const nb::object& budget)->nb::object {
        int workers;if(!exact_array(value) || !scaled_workers(budget,workers))return nb::none();
        const auto coordinates=nb::borrow<slimcv::bindings::array>(value);
        if(!scaled_matrix(coordinates,slimcv::bindings::dtype::of<std::intptr_t>().num(),false))return nb::none();
        const auto count=std::size_t(coordinates.shape(0)),ndim=std::size_t(coordinates.shape(1));std::array<double,3> coefficients{};
        if(!scaled_coefficients(spacing,ndim,true,coefficients))return nb::none();
        slimcv::bindings::check_array_storage(coordinates);
        auto output=scaled_output(count,ndim,slimcv::bindings::dtype::of<double>());
        if(!scaled_matrix(coordinates,slimcv::bindings::dtype::of<std::intptr_t>().num(),false)
           || std::size_t(coordinates.shape(0))!=count || std::size_t(coordinates.shape(1))!=ndim)
            throw nb::value_error("regionprops coordinates changed during allocation");
        slimcv::bindings::check_array_storage(coordinates);
        const auto* data=static_cast<const std::intptr_t*>(coordinates.data());auto* result=static_cast<double*>(output.mutable_data());
        bool ok;{nb::gil_scoped_release release;ok=slimcv::detail::regionprops_coords_scaled_multiply_f64_into(data,count,ndim,coefficients,result,workers);}
        if(!ok)return nb::none();
        return output;
    },nb::arg("absolute"),nb::arg("spacing"),nb::arg("workers"));
    m.def("regionprops_state_coords_scaled_add_f64_into",[](const nb::object& value,const nb::object& offset,const nb::object& budget)->nb::object {
        int workers;if(!exact_array(value) || !scaled_workers(budget,workers))return nb::none();
        auto values=nb::borrow<slimcv::bindings::array>(value);
        if(!scaled_matrix(values,slimcv::bindings::dtype::of<double>().num(),true) || slimcv::bindings::has_metadata(values.dtype()))return nb::none();
        const auto count=std::size_t(values.shape(0)),ndim=std::size_t(values.shape(1));std::array<double,3> coefficients{};
        if(!scaled_coefficients(offset,ndim,false,coefficients))return nb::none();
        slimcv::bindings::check_array_storage(values);
        if(!scaled_disjoint(values,nb::borrow<slimcv::bindings::array>(offset)))return nb::none();
        auto* data=static_cast<double*>(values.mutable_data());
        bool ok;{nb::gil_scoped_release release;ok=slimcv::detail::regionprops_coords_scaled_add_f64_into(data,count,ndim,coefficients,workers);}
        return ok?nb::object(nb::bool_(true)):nb::object(nb::none());
    },nb::arg("scaled"),nb::arg("offset"),nb::arg("workers"));
    m.def("regionprops_state_area_bbox_get",[](const nb::object& self)->nb::object {
        // Preserve the public dependency reads before deciding native arithmetic.
        nb::object count=self.attr("image").attr("size");
        nb::object pixel_area=self.attr("_pixel_area");
        double scale;
        if(!PyLong_CheckExact(count.ptr()) || !scalar_f64(pixel_area,scale))
            return nb::make_tuple(count,pixel_area);
        const auto size=PyLong_AsSize_t(count.ptr());
        if(PyErr_Occurred()) {PyErr_Clear();return nb::make_tuple(count,pixel_area);}
        slimcv::detail::RegionPropsScalar64 result;
        try{result=slimcv::detail::regionprops_scaled_count_f64(size,scale);}
        catch(const std::invalid_argument&){return nb::make_tuple(count,pixel_area);}
        if(result.fp_status)return nb::make_tuple(count,pixel_area);
        return scalar_value(result);
    },nb::arg("self"));
    m.def("regionprops_state_extent_get",[](const nb::object& self)->nb::object {
        nb::object area=self.attr("area");
        nb::object bbox=self.attr("area_bbox");
        double first,denominator;
        if(!scalar_f64(area,first) || !scalar_f64(bbox,denominator))
            return nb::make_tuple(area,bbox);
        slimcv::detail::RegionPropsScalar64 result;
        try{result=slimcv::detail::regionprops_extent_f64(first,denominator);}
        catch(const std::invalid_argument&){return nb::make_tuple(area,bbox);}
        // Policy has no event to deliver for status0. Exceptional/refused
        // operands are returned once for the existing source-faithful policy tail.
        if(result.fp_status)return nb::make_tuple(area,bbox);
        return scalar_value(result);
    },nb::arg("self"));
    m.def("regionprops_state_scaled_count_f64",[](std::size_t count,const nb::object& pixel_area)->nb::object {
        double scale;if(!scalar_f64(pixel_area,scale))return nb::none();
        // SDK helper owns the exported numeric/FENV boundary. Refusal is an
        // explicit primitive-provider route with already evaluated operands.
        slimcv::detail::RegionPropsScalar64 result;
        try{result=slimcv::detail::regionprops_scaled_count_f64(count,scale);}
        catch(const std::invalid_argument&){return nb::none();}
        return scalar_result(result);
    },nb::arg("count"),nb::arg("pixel_area"));
    m.def("regionprops_state_extent_f64",[](const nb::object& area,const nb::object& bbox)->nb::object {
        double first,denominator;
        if(!scalar_f64(area,first)||!scalar_f64(bbox,denominator))return nb::none();
        slimcv::detail::RegionPropsScalar64 result;
        try{result=slimcv::detail::regionprops_extent_f64(first,denominator);}
        catch(const std::invalid_argument&){return nb::none();}
        return scalar_result(result);
    },nb::arg("area"),nb::arg("bbox"));
    nb::class_<Prepared>(m, "_RegionPropsState");
    m.def("regionprops_state_prepare",[](const slimcv::bindings::array& a, bool as_slices)->nb::object {
        auto p=std::make_shared<Prepared>();
        slimcv::ComponentsView view;if(!descriptor(a,view))return nb::none();
        slimcv::bindings::check_array_storage(a);p->owner=a;
        bool ok;{nb::gil_scoped_release release;ok=slimcv::detail::prepare_regionprops_state(view,p->state);}
        if(!ok)return nb::none();
        nb::list geometry;
        const auto rank = static_cast<Py_ssize_t>(view.shape.size());
        for(const auto& r:p->state.regions) {
            if (as_slices) {
                auto slices = slimcv::bindings::sized_tuple(rank);
                for (Py_ssize_t d = 0; d < rank; ++d) {
                    slimcv::bindings::tuple_set_item(slices, d, nb::slice(r.start[d], r.stop[d]));
                }
                geometry.append(nb::make_tuple(nb::int_(r.label), slices));
                continue;
            }
            auto start = slimcv::bindings::sized_tuple(rank);
            auto stop = slimcv::bindings::sized_tuple(rank);
            for (Py_ssize_t d = 0; d < rank; ++d) {
                slimcv::bindings::tuple_set_item(start, d, nb::int_(r.start[d]));
                slimcv::bindings::tuple_set_item(stop, d, nb::int_(r.stop[d]));
            }
            geometry.append(nb::make_tuple(nb::int_(r.label),start,stop));
        }
        return nb::make_tuple(p,geometry);
    },nb::arg("labels").noconvert(),nb::arg("as_slices")=false);
    m.def("regionprops_state_image",[](const std::shared_ptr<Prepared>& p,std::size_t index,const slimcv::bindings::array& labels,slimcv::bindings::array output)->nb::object {
        if(!unchanged(*p,labels) || !region_shape(*p,index,output) || !bool_storage(output) || !output.owndata() || !output.writeable())return nb::none();
        slimcv::bindings::check_array_storage(labels);slimcv::bindings::check_array_storage(output);
        if (slimcv::bindings::spans_overlap(output, labels)) return nb::none();
        auto* data=static_cast<std::uint8_t*>(output.mutable_data());const auto steps=strides(output);
        {nb::gil_scoped_release release;slimcv::detail::regionprops_mask_strided_into(p->state,index,data,steps);}
        return nb::bool_(true);
    },nb::arg("state"),nb::arg("index"),nb::arg("labels").noconvert(),nb::arg("output").noconvert());
    m.def("regionprops_state_population",[](const slimcv::bindings::array& a)->nb::object {
        if(!bool_storage(a))return nb::none();
        slimcv::bindings::check_array_storage(a);
        const auto* data=static_cast<const std::uint8_t*>(a.data());
        const auto count_in=std::size_t(a.size());
        std::size_t count;{nb::gil_scoped_release release;count=slimcv::detail::regionprops_mask_population(data,count_in);}
        return nb::int_(count);
    },nb::arg("mask").noconvert());
    m.def("regionprops_state_coords",[](const std::shared_ptr<Prepared>& p,std::size_t index,const slimcv::bindings::array& labels,const slimcv::bindings::array& mask,slimcv::bindings::array output)->nb::object {
        if(!unchanged(*p,labels) || !region_shape(*p,index,mask) || !bool_storage(mask)
           || output.ndim()!=2 || std::size_t(output.shape(1))!=p->state.labels.shape.size()
           || !output.dtype().is(slimcv::bindings::dtype::of<std::intptr_t>()) || !output.owndata() || !output.writeable()
           || !(output.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style)))return nb::none();
        slimcv::bindings::check_array_storage(labels);slimcv::bindings::check_array_storage(mask);slimcv::bindings::check_array_storage(output);
        if (slimcv::bindings::spans_overlap(output, labels)
            || slimcv::bindings::spans_overlap(output, mask)) return nb::none();
        const auto* data=static_cast<const std::uint8_t*>(mask.data());
        const auto count=slimcv::detail::regionprops_mask_population(data,std::size_t(mask.size()));
        if(std::size_t(output.shape(0))!=count)return nb::none();
        const auto steps=strides(mask);auto* coordinates=static_cast<std::intptr_t*>(output.mutable_data());
        const auto point_step=output.strides(0),dimension_step=output.strides(1);
        {nb::gil_scoped_release release;slimcv::detail::regionprops_coords_strided_into(p->state,index,data,steps,
            coordinates,point_step,dimension_step);}
        return nb::bool_(true);
    },nb::arg("state"),nb::arg("index"),nb::arg("labels").noconvert(),nb::arg("mask").noconvert(),nb::arg("output").noconvert());
}
