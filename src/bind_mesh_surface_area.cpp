#include "mesh_surface_area.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <cstring>
namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace {
slimcv::ColocReductionPlan reduction_plan(int profile, std::size_t buffer_elements) {
    if (profile != 1 && profile != 2) throw nb::value_error("mesh area requires an audited NumPy profile");
    return {profile == 1 ? slimcv::ColocProfile::numpy_1244 : slimcv::ColocProfile::numpy_254, buffer_elements};
}
nb::object boxed_sum(const slimcv::ColocScalar& result) {
    alignas(double) std::array<unsigned char,8> raw{};
    const bool single = result.type == slimcv::ColocType::float32;
    const auto dtype = single ? b::dtype::of<float>() : b::dtype::of<double>();
    if (single) { const auto bits = static_cast<std::uint32_t>(result.bits); std::memcpy(raw.data(), &bits, 4); }
    else std::memcpy(raw.data(), &result.bits, 8);
    auto boxed = nb::steal<nb::object>(PyArray_Scalar(raw.data(), dtype.descr(), nullptr));
    if (!boxed) throw nb::python_error();
    return boxed;
}
}
void bind_mesh_surface_area(nb::module_& module) {
    module.def("mesh_surface_area",[](const slimcv::bindings::array& input,int profile,std::size_t buffer_elements,int workers)->nb::object {
        const auto plan = reduction_plan(profile, buffer_elements);
        if(input.ndim()!=3 || input.shape(1)<3 || input.shape(2)!=3)
            throw nb::value_error("mesh area requires gathered shape (F,K,3) with K at least three");
        const bool single=slimcv::bindings::array_t<float,slimcv::bindings::array::c_style>::check_(input);
        const bool wide=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>::check_(input);
        if((!single && !wide) || reinterpret_cast<std::uintptr_t>(input.data())%(single ? alignof(float) : alignof(double)))
            throw nb::value_error("mesh area requires aligned native contiguous float32 or float64 storage");
        slimcv::bindings::check_array_storage(input);
        const slimcv::detail::MeshAreaInput view{input.data(),
            single ? slimcv::ColocType::float32 : slimcv::ColocType::float64,
            std::size_t(input.shape(0)),std::size_t(input.shape(1))};
        slimcv::ColocScalar result;
        try {nb::gil_scoped_release release;result=slimcv::detail::mesh_surface_area(view,plan,workers);}
        catch(const slimcv::ColocProviderRequired&){return nb::none();}
        return boxed_sum(result);
    },nb::arg("actual_verts").noconvert(),nb::arg("profile"),nb::arg("buffer_elements"),nb::arg("workers"));
    module.def("mesh_surface_area_indexed", [](const b::array& verts, const b::array& faces,
                                               int profile, std::size_t buffer_elements, int workers) -> nb::object {
        const auto plan = reduction_plan(profile, buffer_elements);
        if (!b::is_exact_ndarray(verts) || !b::is_exact_ndarray(faces) ||
            verts.ndim() != 2 || verts.shape(1) != 3 || faces.ndim() != 2 || faces.shape(1) < 3 ||
            !b::is_aligned_c(verts) || !b::is_native_byteorder(verts))
            return nb::none();
        const auto vtype = verts.dtype().num();
        const auto indices = faces.dtype();
        if ((vtype != NPY_FLOAT && vtype != NPY_DOUBLE) || (indices.kind() != 'i' && indices.kind() != 'u'))
            return nb::none();
        b::check_array_storage_with_buffers(verts);
        b::check_array_storage_with_buffers(faces);
        const slimcv::detail::IndexedMeshAreaInput view{
            verts.data(), faces.data(), vtype == NPY_FLOAT ? slimcv::ColocType::float32 : slimcv::ColocType::float64,
            static_cast<std::size_t>(verts.shape(0)), static_cast<std::size_t>(faces.shape(0)),
            static_cast<std::size_t>(faces.shape(1)), static_cast<std::size_t>(indices.itemsize()),
            faces.strides(0), faces.strides(1), indices.kind() == 'i', !b::is_native_byteorder(indices)};
        slimcv::ColocScalar result;
        try { nb::gil_scoped_release release; result = slimcv::detail::mesh_surface_area_indexed(view, plan, workers); }
        catch (const slimcv::ColocProviderRequired&) { return nb::none(); }
        return boxed_sum(result);
    }, nb::arg("verts").noconvert(), nb::arg("faces").noconvert(), nb::arg("profile"), nb::arg("buffer_elements"),
       nb::arg("workers"));
}
