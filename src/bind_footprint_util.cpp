#include "slimcv/footprint_util.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
namespace nb = nanobind;
void bind_footprint_util(nb::module_& module) {
    const auto numpy=nb::module_::import_("numpy");
    const nb::object reference_aware_pad=numpy.attr("pad");
    module.def("footprint_pad",[numpy,reference_aware_pad](slimcv::bindings::array image,const std::vector<std::pair<std::size_t,std::size_t>>& padding)->slimcv::bindings::array {
        if(!image.ndim())throw nb::type_error("`pad_width` must be of integral type.");
        if(padding.size()!=std::size_t(image.ndim()))throw nb::value_error("one footprint pad pair per axis required");
        if(const auto base=image.base(); base && !base.is_none() &&
           !slimcv::bindings::is_exact_ndarray(base) &&
           !PyBytes_CheckExact(base.ptr()) && !PyByteArray_CheckExact(base.ptr()) &&
           !PyMemoryView_Check(base.ptr()) &&
           PyObject_HasAttrString(reinterpret_cast<PyObject*>(Py_TYPE(base.ptr())),"__array_interface__")==1) {
            return nb::cast<slimcv::bindings::array>(reference_aware_pad(image,nb::cast(padding)));
        }
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto kind=image.dtype().kind();
        if(slimcv::bindings::has_object(image.dtype()) || std::string("buifcmMSUV").find(kind)==std::string::npos) {
            // Pointer-bearing records require dtype-specific reference counts,
            // copy hooks and scalar assignment; never copy their raw pointers.
            return nb::cast<slimcv::bindings::array>(reference_aware_pad(image,nb::cast(padding)));
        }
        const bool fortran=bool(image.flags()&slimcv::bindings::array::f_style) && !bool(image.flags()&slimcv::bindings::array::c_style);
        const auto in_dtype=image.dtype();
        constexpr auto input_changed="footprint_pad input changed during allocation";
        const slimcv::bindings::ValidatedView input(image,in_dtype,"footprint_pad input strides changed during allocation",
            {.match_strides=true,.require_c_style=false,.require_aligned=false,.require_native=false});
        std::vector<Py_ssize_t> shape;slimcv::FootprintPadView view;
        for(Py_ssize_t axis=0;axis<image.ndim();++axis) {
            const auto [left,right]=padding[std::size_t(axis)];
            if(left>1 || right>1 || left+right!=std::size_t(image.shape(axis)%2==0))throw nb::value_error("invalid footprint padding");
            shape.push_back(image.shape(axis)+Py_ssize_t(left+right));
            view.shape.push_back(std::size_t(image.shape(axis)));view.before.push_back(left);view.input_strides.push_back(input.strides_data()[axis]);
        }
        auto result=nb::cast<slimcv::bindings::array>(numpy.attr("empty")(nb::cast(shape),nb::arg("dtype")=in_dtype,nb::arg("order")=fortran ? "F":"C"));
        auto zero=nb::cast<slimcv::bindings::array>(numpy.attr("empty")(nb::tuple(),nb::arg("dtype")=in_dtype));
        // np.pad expands its default constant through np.asarray(0), so
        // assignment receives a NumPy integer scalar (significant for void).
        const auto scalar_zero=numpy.attr("asarray")(nb::int_(0)).attr("__getitem__")(nb::tuple());
        zero.attr("__setitem__")(nb::tuple(),scalar_zero);
        try {
            input.validate();
        } catch (const nanobind::builtin_exception& ) {
            // Report metadata or storage errors before a stride mismatch.
            slimcv::bindings::revalidate_array(image,in_dtype,input.shape_data(),input.ndim(),false,false,false,true,input_changed);
            throw;
        }
        view.input=input.data();view.output=result.mutable_data();view.zero=zero.data();view.itemsize=std::size_t(input.itemsize());view.fortran=fortran;
        for(Py_ssize_t axis=0;axis<result.ndim();++axis)view.output_strides.push_back(result.strides(axis));
        {nb::gil_scoped_release release;slimcv::footprint_pad_into(view);}
        return result;
    });
}
