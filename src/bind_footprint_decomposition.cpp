#include "slimcv/footprint_decomposition.hpp"
#include "bind_helpers.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;
using slimcv::bindings::optional_gil_release;
namespace {
nb::tuple plans(const std::vector<slimcv::FootprintCross>& input) {
    auto result = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(input.size()));
    Py_ssize_t i = 0;
    for (const auto& step : input) {
        slimcv::bindings::tuple_set_item(result, i++,
            nb::make_tuple(step.vertical, step.horizontal, step.repetitions));
    }
    return result;
}
}
void bind_footprint_decomposition(nb::module_& module) {
    module.def("footprint_sphere_counts",&slimcv::footprint_sphere_counts);
    module.def("footprint_cross_costs",[](slimcv::bindings::array_t<double,slimcv::bindings::array::c_style> costs,double limit) {
        if(costs.ndim()!=1)throw nb::value_error("cross costs must be one-dimensional");
        std::vector<slimcv::FootprintCross> result;
        slimcv::bindings::check_array_storage(costs);
        const auto* data = costs.data();
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw nb::value_error("cross costs must be aligned");
        const auto size = std::size_t(costs.size());
        {optional_gil_release release(size>=4096);result=slimcv::footprint_cross_costs(data,size,limit);}
        return plans(result);
    },nb::arg("costs").noconvert(),nb::arg("limit"));
    module.def("footprint_cross_sums",[](slimcv::bindings::array_t<std::ptrdiff_t,slimcv::bindings::array::c_style> sums,std::size_t height) {
        if(sums.ndim()!=1)throw nb::value_error("cross sums must be one-dimensional");
        std::vector<slimcv::FootprintCross> result;
        slimcv::bindings::check_array_storage(sums);
        const auto* data = sums.data();
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(std::ptrdiff_t))
            throw nb::value_error("cross sums must be aligned");
        const auto size = std::size_t(sums.size());
        {optional_gil_release release(size>=4096);result=slimcv::footprint_cross_sums(data,size,height);}
        return plans(result);
    },nb::arg("sums").noconvert(),nb::arg("height"));
    module.def("footprint_element_into",[](slimcv::bindings::array output,slimcv::bindings::array zero,slimcv::bindings::array one,
                                          int kind,int dimensions,int axis,int direction,
                                          std::size_t vertical,std::size_t horizontal) {
        if(!(output.flags()&slimcv::bindings::array::c_style) || !output.writeable())throw nb::value_error("element output must be writable C-contiguous");
        if(slimcv::bindings::has_object(output.dtype()))throw nb::type_error("element atoms cannot contain Python references");
        for(const auto& atom:{zero,one})
            if(atom.size()!=1 || !nb::cast<bool>(atom.dtype().attr("__eq__")(output.dtype())) || !(atom.flags()&slimcv::bindings::array::c_style))
                throw nb::value_error("element atoms must match output dtype");
        if(kind==2) {
            if(vertical>std::size_t(PY_SSIZE_T_MAX/2) || horizontal>std::size_t(PY_SSIZE_T_MAX/2))throw nb::value_error("cross shape overflow");
            if(output.ndim()!=2 || output.shape(0)!=Py_ssize_t(2*vertical+1) || output.shape(1)!=Py_ssize_t(2*horizontal+1))throw nb::value_error("cross output shape mismatch");
        } else {
            if(output.ndim()!=dimensions)throw nb::value_error("element output rank mismatch");
            for(Py_ssize_t d=0;d<output.ndim();++d)if(output.shape(d)!=3)throw nb::value_error("element output shape mismatch");
        }
        slimcv::bindings::check_array_storage(output);
        slimcv::bindings::check_array_storage(zero);
        slimcv::bindings::check_array_storage(one);
        for(const auto* atom:{&zero,&one})if(slimcv::bindings::spans_overlap(output,*atom))throw nb::value_error("disjoint element buffers required");
        const auto itemsize=std::size_t(output.itemsize());
        auto* data=output.mutable_data();
        const auto* zero_data=zero.data();
        const auto* one_data=one.data();
        optional_gil_release release(output.size()>=4096);
        slimcv::footprint_element_into(data,itemsize,zero_data,one_data,kind,dimensions,axis,direction,vertical,horizontal);
    });
}
