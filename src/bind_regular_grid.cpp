#include "slimcv/regular_grid.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;
namespace {
slimcv::ComponentsView view(const slimcv::bindings::array& a){
    slimcv::bindings::check_array_storage(a);
    using P=slimcv::PixelType;P type;const auto kind=a.dtype().kind();const auto bytes=a.itemsize();
    if(kind=='b')type=P::boolean;
    else if(kind=='i'){switch(bytes){case 1:type=P::int8;break;case 2:type=P::int16;break;case 4:type=P::int32;break;case 8:type=P::int64;break;default:throw nb::type_error("regular_grid integer width unsupported");}}
    else if(kind=='u'){switch(bytes){case 1:type=P::uint8;break;case 2:type=P::uint16;break;case 4:type=P::uint32;break;case 8:type=P::uint64;break;default:throw nb::type_error("regular_grid integer width unsupported");}}
    else if(kind=='f' && bytes==4)type=P::float32;
    else if(kind=='f' && bytes==8)type=P::float64;
    else throw nb::type_error("regular_grid shape dtype unsupported");
    return {a.data(),type,false,!slimcv::bindings::is_native_byteorder(a.dtype()),{a.shape(),a.shape()+a.ndim()},{a.strides(),a.strides()+a.ndim()}};
}
[[noreturn]] void translate(const slimcv::RegularGridError& error){
    auto* kind=error.kind==slimcv::RegularGridErrorKind::division_zero ? PyExc_ZeroDivisionError : error.kind==slimcv::RegularGridErrorKind::complex_power ? PyExc_TypeError : PyExc_NotImplementedError;
    PyErr_SetString(kind,error.what());throw nb::python_error();
}
nb::tuple slices(const std::vector<slimcv::RegularGridSlice>& values){
    auto out = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(values.size()));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& value = values[i];
        const auto slice = value.kind == slimcv::RegularGridSliceKind::all
            ? nb::make_tuple(nb::none(), nb::none())
            : nb::make_tuple(value.start, value.step);
        slimcv::bindings::tuple_set_item(out, static_cast<Py_ssize_t>(i), slice);
    }
    return out;
}
}
void bind_regular_grid(nb::module_& m){
    nb::class_<slimcv::RegularGridPrepared>(m,"RegularGridPrepared")
        .def_ro("space_size",&slimcv::RegularGridPrepared::space_size)
        .def_prop_ro("ndim",[](const slimcv::RegularGridPrepared& p){return p.sorted_dimensions.size();});
    m.def("regular_grid_prepare",[](const slimcv::bindings::array& a,unsigned bytes){try{return slimcv::regular_grid_prepare(view(a),bytes);}catch(const slimcv::RegularGridError& error){translate(error);}});
    m.def("regular_grid_suffix_product",[](const slimcv::RegularGridPrepared& p,std::size_t first){return slimcv::regular_grid_suffix_product(p,first);});
    m.def("regular_grid_finish",[](const slimcv::RegularGridPrepared& p,double points){try{return slices(slimcv::regular_grid_finish(p,points));}catch(const slimcv::RegularGridError& error){translate(error);}});
}
