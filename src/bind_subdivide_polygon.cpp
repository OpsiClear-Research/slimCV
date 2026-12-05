#include <slimcv/subdivide_polygon.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstdint>
#include <limits>

namespace nb = nanobind;
void bind_subdivide_polygon(nb::module_& module) {
    module.def("subdivide_polygon_apply",[](const slimcv::bindings::array& coordinates,unsigned degree,
        bool circular,bool preserve_ends,int workers)->nb::object {
        if(workers<1||workers>1024)throw nb::value_error("polygon worker snapshot outside [1,1024]");
        using Coordinates=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>;
        if(!Coordinates::check_(coordinates)||!slimcv::bindings::is_native_byteorder(coordinates)
            ||coordinates.ndim()!=2||coordinates.shape(1)!=2
            ||reinterpret_cast<std::uintptr_t>(coordinates.data())%alignof(double))return nb::none();
        slimcv::bindings::check_array_storage(coordinates);
        const auto count=std::size_t(coordinates.shape(0));
        // Structural planning for fresh output, not a second numerical scan.
        if(degree<1||degree>7||!count)return nb::none();
        const auto length=std::size_t((degree+3)/2);
        if(!circular&&count<length)return nb::none();
        const auto points=circular?count:count-length+1;
        const auto extra=std::size_t(circular?1:preserve_ends?2:0);
        const auto limit=std::size_t(std::numeric_limits<Py_ssize_t>::max())/(2*sizeof(double));
        if(points>(limit-extra)/2)throw nb::value_error("polygon output shape is not addressable");
        const auto rows=points*2+extra;
        // A fresh owning C array establishes disjointness and output capacity.
        Coordinates output({Py_ssize_t(rows),Py_ssize_t(2)});
        const Py_ssize_t in_shape[]{Py_ssize_t(count),2};
        slimcv::bindings::revalidate_array(coordinates,slimcv::bindings::dtype::of<double>(),in_shape,2,true,false,false,false,"polygon coordinates changed during allocation");
        const slimcv::detail::SubdividePolygonInput input{
            static_cast<const double*>(coordinates.data()),count,
            coordinates.strides(0)/Py_ssize_t(sizeof(double)),
            coordinates.strides(1)/Py_ssize_t(sizeof(double))};
        auto* destination=output.mutable_data();bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::subdivide_polygon_into(
                input,degree,circular,preserve_ends,destination,workers);
        }
        if(!accepted)return nb::none();
        return output;
    },nb::arg("coordinates").noconvert(),nb::arg("degree"),nb::arg("circular"),
       nb::arg("preserve_ends"),nb::arg("workers"));
}
