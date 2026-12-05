#include <slimcv/draw_ellipsoid.hpp>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <cfenv>
namespace nb = nanobind;
void bind_draw_ellipsoid(nb::module_& module) {
    module.def("draw_ellipsoid", [](const std::array<double,3>& axes,
        const std::array<double,3>& spacing,bool levelset,int workers)->nb::object {
        if(workers<1 || workers>1024)throw nb::value_error("drawing worker snapshot outside [1,1024]");
        if(std::fegetround()!=FE_TONEAREST)return nb::none();
        slimcv::detail::DrawEllipsoidPlan plan;
        if(!slimcv::detail::draw_ellipsoid_prepare(axes,spacing,plan))return nb::none();
        const std::vector<Py_ssize_t> shape{Py_ssize_t(plan.shape[0]),Py_ssize_t(plan.shape[1]),Py_ssize_t(plan.shape[2])};
        if(levelset) {
            slimcv::bindings::array_t<double> output(shape);auto* data=output.mutable_data();
            {nb::gil_scoped_release release;slimcv::detail::draw_ellipsoid_levelset_into(plan,data,workers);}
            return output;
        }
        slimcv::bindings::array_t<bool> output(shape);auto* data=reinterpret_cast<std::uint8_t*>(output.mutable_data());
        {nb::gil_scoped_release release;slimcv::detail::draw_ellipsoid_bool_into(plan,data,workers);}
        return output;
    },nb::arg("axes"),nb::arg("spacing"),nb::arg("levelset"),nb::arg("workers"));
}
