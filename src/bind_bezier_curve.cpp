#include <slimcv/bezier_curve.hpp>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <vector>
namespace nb = nanobind;

void bind_bezier_curve(nb::module_& module) {
    module.def("bezier_curve_weight",[](nb::handle value) {
        const double weight=PyFloat_AsDouble(value.ptr());
        if(PyErr_Occurred())throw nb::python_error();
        return weight;
    },nb::arg("value"));
    module.def("draw_bezier_curve",[](std::intptr_t r0,std::intptr_t c0,
        std::intptr_t r1,std::intptr_t c1,std::intptr_t r2,std::intptr_t c2,
        double weight,bool clipped,double height,double width,int workers)->nb::object {
        if(workers<1||workers>1024)throw nb::value_error("Bezier worker snapshot outside [1,1024]");
        slimcv::detail::BezierCurve p;
        const slimcv::detail::BezierCurveRequest q{r0,c0,r1,c1,r2,c2,weight,clipped,height,width};
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=slimcv::detail::prepare_bezier_curve(q,p);
        }
        if(!accepted)return nb::none();
        const auto n=static_cast<Py_ssize_t>(slimcv::detail::bezier_curve_count(p));
        const std::vector<Py_ssize_t> shape{n},strides{n?Py_ssize_t(sizeof(std::intptr_t)):0};
        slimcv::bindings::array rows(slimcv::bindings::dtype::of<std::intptr_t>(),shape,strides);
        slimcv::bindings::array columns(slimcv::bindings::dtype::of<std::intptr_t>(),shape,strides);
        auto* row_ptr=static_cast<std::intptr_t*>(rows.mutable_data());
        auto* col_ptr=static_cast<std::intptr_t*>(columns.mutable_data());
        {
            nb::gil_scoped_release release;
            slimcv::detail::bezier_curve_fill(p,{row_ptr,col_ptr,1,1},workers);
        }
        return nb::make_tuple(rows,columns);
    },nb::arg("r0"),nb::arg("c0"),nb::arg("r1"),nb::arg("c1"),nb::arg("r2"),nb::arg("c2"),nb::arg("weight"),nb::arg("clipped"),nb::arg("height"),nb::arg("width"),nb::arg("workers"));
}
