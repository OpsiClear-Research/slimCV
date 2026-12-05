#include <slimcv/draw_polygon.hpp>
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <cstring>
#include <memory>
#include <vector>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
using Plan=slimcv::detail::DrawPolygonPlan;
using Int=std::intptr_t;
const double* aligned_vertices(const slimcv::bindings::array& a,std::vector<double>& storage) {
    const auto* data=a.data();
    if(reinterpret_cast<std::uintptr_t>(data)%alignof(double)) {
        storage.resize(std::size_t(a.size()));
        if(!storage.empty())std::memcpy(storage.data(),data,storage.size()*sizeof(double));
        return storage.data();
    }
    return static_cast<const double*>(data);
}
void coordinates(const slimcv::bindings::array& a,std::size_t count) {
    if(a.ndim()!=1 || std::size_t(a.size())!=count || !a.dtype().is(slimcv::bindings::dtype::of<Int>())
       || !(a.flags()&slimcv::bindings::array::c_style) || !bindings::is_aligned(a) || !a.owndata() || !a.writeable())
        throw nb::value_error("polygon coordinates require fresh owning contiguous intp outputs");
    bindings::check_array_storage(a);
}
}
void bind_draw_polygon(nb::module_& m) {
    nb::class_<Plan>(m, "_DrawPolygonPlan")
        .def_prop_ro("count",[](const Plan& p){return p.count;});
    m.def("draw_polygon_prepare",[](const slimcv::bindings::array& r,const slimcv::bindings::array& c,
        const std::array<Int,2>& first,const std::array<Int,2>& last,int workers)->nb::object {
        const auto double_num=slimcv::bindings::dtype::of<double>().num();
        for(const auto* a:{&r,&c}) {
            if(a->ndim()!=1 || a->dtype().num()!=double_num || !bindings::is_native_byteorder(a->dtype()) ||
               !(a->flags()&slimcv::bindings::array::c_style) || !a->writeable())
                return nb::none();
            bindings::check_array_storage(*a);
        }
        if(r.size()!=c.size())return nb::none();
        std::vector<double> rows,columns;
        const slimcv::detail::DrawPolygonVertices vertices{
            aligned_vertices(r,rows),aligned_vertices(c,columns),std::size_t(r.size())};
        const slimcv::detail::DrawPolygonScan scan{first,last};auto plan=std::make_shared<Plan>();
        bool accepted;
        {nb::gil_scoped_release release;accepted=slimcv::detail::draw_polygon_prepare(vertices,scan,*plan,workers);}
        if(!accepted)return nb::none();
        return nb::cast(plan);
    },nb::arg("rows").noconvert(),nb::arg("columns").noconvert(),nb::arg("first"),nb::arg("last"),nb::arg("workers"));
    m.def("draw_polygon_coords_into",[](const Plan& plan,slimcv::bindings::array rows,slimcv::bindings::array columns,int workers) {
        coordinates(rows,plan.count);coordinates(columns,plan.count);
        if(rows.is(columns) || bindings::spans_overlap(rows,columns))
            throw nb::value_error("polygon coordinate outputs must be independent");
        auto* rr=static_cast<Int*>(rows.mutable_data());auto* cc=static_cast<Int*>(columns.mutable_data());
        {nb::gil_scoped_release release;slimcv::detail::draw_polygon_coords_into(plan,rr,cc,workers);}
        return true;
    },nb::arg("plan"),nb::arg("rows").noconvert(),nb::arg("columns").noconvert(),nb::arg("workers"));
    m.def("draw_polygon_mask_into",[](const Plan& plan,slimcv::bindings::array output,int workers) {
        if(output.ndim()!=2 || !output.dtype().is(slimcv::bindings::dtype::of<bool>()) || !(output.flags()&slimcv::bindings::array::c_style)
           || !bindings::is_aligned(output) || !output.owndata() || !output.writeable())
            throw nb::value_error("polygon mask requires a fresh owning C bool output");
        bindings::check_array_storage(output);
        const auto rows=std::size_t(output.shape(0)),columns=std::size_t(output.shape(1));
        auto* data=static_cast<std::uint8_t*>(output.mutable_data());
        {nb::gil_scoped_release release;slimcv::detail::draw_polygon_mask_into(plan,rows,columns,data,workers);}
        return true;
    },nb::arg("plan"),nb::arg("output").noconvert(),nb::arg("workers"));
}
