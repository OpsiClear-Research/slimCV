#include <slimcv/circle_perimeter.hpp>
#include "bind_circle_shape.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstdint>

namespace nb = nanobind;
namespace {
using namespace slimcv::bindings;
using Int=std::intptr_t;
}

void bind_circle_perimeter(nb::module_& module) {
    module.def("draw_circle_perimeter",[](Int row,Int column,Int radius,int method,
                                         const nb::object& shape,int workers)->nb::object {
        if(workers<1||workers>1024)throw nb::value_error("circle worker snapshot outside [1,1024]");
        if(method!=0&&method!=1)return nb::none();
        slimcv::detail::CirclePerimeterRequest request{row,column,radius,
            method?slimcv::detail::CirclePerimeterMethod::andres:slimcv::detail::CirclePerimeterMethod::bresenham};
        request.clipped=!shape.is_none();
        if(request.clipped&&!slimcv::bindings::integer_shape(shape,request.height,request.width,
                [](const slimcv::bindings::array& value) { return is_native_byteorder(value); }))return nb::none();
        slimcv::detail::CirclePerimeter prepared;
        if(!slimcv::detail::prepare_circle_perimeter(request,prepared))return nb::none();
        std::size_t count;
        const bool large=prepared.max_points>=4096;
        {optional_gil_release release(large);count=slimcv::detail::circle_perimeter_count(prepared,workers);}
        const Py_ssize_t dimensions[]{Py_ssize_t(count)};
        auto rows=empty_c_array<Int>(dimensions,1,true),columns=empty_c_array<Int>(dimensions,1,true);
        const slimcv::detail::DrawCoordinatePair output{rows.mutable_data(),columns.mutable_data(),1,1};
        {optional_gil_release release(large);slimcv::detail::circle_perimeter_fill(prepared,output,workers);}
        return nb::make_tuple(rows,columns);
    },nb::arg("row"),nb::arg("column"),nb::arg("radius"),nb::arg("method"),nb::arg("shape").none(),nb::arg("workers"));
}
