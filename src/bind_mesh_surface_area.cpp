#include "mesh_surface_area.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <cstring>
namespace nb = nanobind;
void bind_mesh_surface_area(nb::module_& module) {
    module.def("mesh_surface_area",[](const slimcv::bindings::array& input,int profile,std::size_t buffer_elements,int workers)->nb::object {
        if(profile!=1 && profile!=2)throw nb::value_error("mesh area requires an audited NumPy profile");
        if(input.ndim()!=3 || input.shape(1)<3 || input.shape(2)!=3)
            throw nb::value_error("mesh area requires gathered shape (F,K,3) with K at least three");
        const bool single=slimcv::bindings::array_t<float,slimcv::bindings::array::c_style>::check_(input);
        const bool wide=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>::check_(input);
        if((!single && !wide) || reinterpret_cast<std::uintptr_t>(input.data())%(single ? alignof(float) : alignof(double)))
            throw nb::value_error("mesh area requires aligned native contiguous float32 or float64 storage");
        const slimcv::bindings::dtype dtype(single ? "float32" : "float64");
        slimcv::bindings::check_array_storage(input);
        const slimcv::detail::MeshAreaInput view{input.data(),
            single ? slimcv::ColocType::float32 : slimcv::ColocType::float64,
            std::size_t(input.shape(0)),std::size_t(input.shape(1))};
        const slimcv::ColocReductionPlan plan{profile==1 ? slimcv::ColocProfile::numpy_1244 : slimcv::ColocProfile::numpy_254,buffer_elements};
        slimcv::ColocScalar result;
        try {nb::gil_scoped_release release;result=slimcv::detail::mesh_surface_area(view,plan,workers);}
        catch(const slimcv::ColocProviderRequired&){return nb::none();}
        std::array<unsigned char,8> raw{};
        if(single){const auto bits=std::uint32_t(result.bits);std::memcpy(raw.data(),&bits,4);}
        else std::memcpy(raw.data(),&result.bits,8);
        auto boxed=nb::steal<nb::object>(PyArray_Scalar(raw.data(), dtype.descr(), nullptr));
        if(!boxed)throw nb::python_error();
        return boxed;
    },nb::arg("actual_verts").noconvert(),nb::arg("profile"),nb::arg("buffer_elements"),nb::arg("workers"));
}
