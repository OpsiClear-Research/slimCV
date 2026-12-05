#include "polygon.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <cstdint>
#include <limits>
namespace nb = nanobind;
namespace {
void check_column(const slimcv::bindings::array& column) {
    if(column.ndim()!=1 || !slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>::check_(column)
       || reinterpret_cast<std::uintptr_t>(column.data())%alignof(double))
        throw nb::value_error("polygon columns require aligned native contiguous float64 storage");
    slimcv::bindings::check_array_storage(column);
}
void check_polygon_size(Py_ssize_t vertices,Py_ssize_t count) {
    if(vertices==0 && count!=0)
        throw nb::value_error("polygon vertices must be nonempty for nonempty work");
}
}
void bind_polygon(nb::module_& module) {
    module.def("points_in_poly",[](const slimcv::bindings::array& x,const slimcv::bindings::array& y,
                                   const slimcv::bindings::array& vx,const slimcv::bindings::array& vy,int workers) {
        check_column(x);check_column(y);check_column(vx);check_column(vy);
        const auto count_ssize=x.size();const auto vertices_ssize=vx.size();
        if(count_ssize!=y.size() || vertices_ssize!=vy.size())
            throw nb::value_error("polygon coordinate column lengths differ");
        check_polygon_size(vertices_ssize,count_ssize);
        slimcv::bindings::array_t<bool> output(count_ssize);
        check_column(x);check_column(y);check_column(vx);check_column(vy);
        if(x.size()!=count_ssize || y.size()!=count_ssize || vx.size()!=vertices_ssize || vy.size()!=vertices_ssize)
            throw nb::value_error("polygon inputs changed during allocation");
        slimcv::bindings::revalidate_array(output,slimcv::bindings::dtype::of<bool>(),&count_ssize,1,true,true,true,false,
                                              "polygon output changed during allocation");
        const slimcv::detail::PolygonView polygon{static_cast<const double*>(vx.data()),
            static_cast<const double*>(vy.data()),std::size_t(vertices_ssize)};
        const auto* px=static_cast<const double*>(x.data());const auto* pydata=static_cast<const double*>(y.data());
        auto* out=reinterpret_cast<std::uint8_t*>(output.mutable_data());
        const auto count=std::size_t(count_ssize);
        {nb::gil_scoped_release release;slimcv::detail::points_in_poly(polygon,px,pydata,count,out,workers);}
        return output;
    },nb::arg("x").noconvert(),nb::arg("y").noconvert(),nb::arg("vx").noconvert(),nb::arg("vy").noconvert(),nb::arg("workers"));
    module.def("grid_points_in_poly",[](const slimcv::bindings::array& vx,const slimcv::bindings::array& vy,
                                        Py_ssize_t rows,Py_ssize_t columns,int workers) {
        if(rows<0 || columns<0)throw nb::value_error("negative dimensions are not allowed");
        if(rows && columns>std::numeric_limits<Py_ssize_t>::max()/rows)
            throw nb::value_error("polygon grid size exceeds addressable storage");
        check_column(vx);check_column(vy);
        const auto vertices_ssize=vx.size();
        if(vertices_ssize!=vy.size())throw nb::value_error("polygon coordinate column lengths differ");
        check_polygon_size(vertices_ssize,rows*columns);
        slimcv::bindings::array_t<std::uint8_t> output({rows,columns});
        check_column(vx);check_column(vy);
        if(vx.size()!=vertices_ssize || vy.size()!=vertices_ssize)
            throw nb::value_error("polygon vertices changed during allocation");
        const Py_ssize_t out_shape[]{rows,columns};
        slimcv::bindings::revalidate_array(output,slimcv::bindings::dtype::of<std::uint8_t>(),out_shape,2,true,true,true,false,
                                              "polygon grid output changed during allocation");
        const slimcv::detail::PolygonView polygon{static_cast<const double*>(vx.data()),
            static_cast<const double*>(vy.data()),std::size_t(vertices_ssize)};
        auto* out=output.mutable_data();
        {nb::gil_scoped_release release;slimcv::detail::grid_points_in_poly(polygon,std::size_t(rows),std::size_t(columns),out,workers);}
        return output;
    },nb::arg("vx").noconvert(),nb::arg("vy").noconvert(),nb::arg("rows"),nb::arg("columns"),nb::arg("workers"));
}
