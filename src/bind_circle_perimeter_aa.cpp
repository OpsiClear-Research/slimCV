#include <slimcv/circle_perimeter_aa.hpp>
#include "bind_circle_shape.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>

namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
using Int=std::intptr_t;
slimcv::bindings::array output_array(std::size_t count,const slimcv::bindings::dtype& dtype) {
    return slimcv::bindings::array(dtype,std::array<Py_ssize_t,1>{Py_ssize_t(count)},
                     std::array<Py_ssize_t,1>{count?Py_ssize_t(dtype.itemsize()):0});
}
}

void bind_circle_perimeter_aa(nb::module_& module) {
    module.def("draw_circle_perimeter_aa",[](Int row,Int column,Int radius,
                                             const nb::object& shape,int workers)->nb::object {
        if(workers<1||workers>1024)throw nb::value_error("circle AA worker snapshot outside [1,1024]");
        slimcv::detail::CirclePerimeterAARequest request{row,column,radius};
        request.clipped=!shape.is_none();
        if(request.clipped&&!bindings::integer_shape(shape,request.height,request.width,
                [](const slimcv::bindings::array& value) { return bindings::is_native_byteorder(value.dtype()); }))return nb::none();
        slimcv::detail::CirclePerimeterAA prepared;
        if(!slimcv::detail::prepare_circle_perimeter_aa(request,prepared))return nb::none();
        std::size_t count;
        {nb::gil_scoped_release release;count=slimcv::detail::circle_perimeter_aa_count(prepared,workers);}
        auto rows=output_array(count,slimcv::bindings::dtype::of<Int>()),columns=output_array(count,slimcv::bindings::dtype::of<Int>());
        auto weights=output_array(count,slimcv::bindings::dtype::of<double>());
        const slimcv::detail::DrawCoordinatePair output{
            static_cast<Int*>(rows.mutable_data()),static_cast<Int*>(columns.mutable_data()),1,1};
        auto* values=static_cast<double*>(weights.mutable_data());
        {nb::gil_scoped_release release;slimcv::detail::circle_perimeter_aa_fill(prepared,output,values,1,workers);}
        return nb::make_tuple(rows,columns,weights);
    },nb::arg("row"),nb::arg("column"),nb::arg("radius"),nb::arg("shape").none(),nb::arg("workers"));
}
