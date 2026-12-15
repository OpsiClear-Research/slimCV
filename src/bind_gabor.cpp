#include "slimcv/gabor_filter.hpp"
#include "gabor_math_detail.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <complex>
#include <cstdint>

namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
slimcv::PixelType type_of(const slimcv::bindings::dtype& dtype) {
    if (dtype.char_() == 'g') throw nb::type_error("Gabor requires a real native NumPy dtype");
    return bindings::pixel_type(dtype);
}
slimcv::bindings::dtype dtype_of_pixel(slimcv::PixelType type) {
    using slimcv::PixelType;
    switch(type) {
        case PixelType::boolean: return slimcv::bindings::dtype::of<bool>();
        case PixelType::uint8: return slimcv::bindings::dtype::of<std::uint8_t>();
        case PixelType::int8: return slimcv::bindings::dtype::of<std::int8_t>();
        case PixelType::uint16: return slimcv::bindings::dtype::of<std::uint16_t>();
        case PixelType::int16: return slimcv::bindings::dtype::of<std::int16_t>();
        case PixelType::uint32: return slimcv::bindings::dtype::of<std::uint32_t>();
        case PixelType::int32: return slimcv::bindings::dtype::of<std::int32_t>();
        case PixelType::uint64: return slimcv::bindings::dtype::of<std::uint64_t>();
        case PixelType::int64: return slimcv::bindings::dtype::of<std::int64_t>();
        case PixelType::float32: return slimcv::bindings::dtype::of<float>();
        case PixelType::float64: return slimcv::bindings::dtype::of<double>();
    }
    throw nb::type_error("Gabor requires a real native NumPy dtype");
}
}
void bind_gabor(nb::module_& m) {
    m.def("gabor_kernel_accurate",[](std::size_t height,std::size_t width,double ct,double st,
            double sx2,double sy2,double frequency,double offset,double normalization,bool single){
        if(height>std::size_t(PY_SSIZE_T_MAX) || width>std::size_t(PY_SSIZE_T_MAX))throw nb::value_error("Gabor dimensions overflow");
        const Py_ssize_t shape[]{Py_ssize_t(height),Py_ssize_t(width)};
        auto exponents=bindings::empty_c_array<std::complex<double>>(shape);
        {
            auto* data=exponents.mutable_data();
            nb::gil_scoped_release release;
            slimcv::detail::gabor_exponents_into(data,height,width,
                {ct,st,sx2,sy2,frequency,offset,normalization});
        }
        // A one-ULP difference in complex exp can change integer convolution results.
        // Only complex64 needs a separate destination to round before normalization.
        bindings::array output=single
            ? bindings::empty_c_array(bindings::dtype::of<std::complex<float>>(),shape,2)
            : exponents;
        const auto numpy=nb::module_::import_("numpy");
        numpy.attr("exp")(exponents,nb::arg("out")=output);
        numpy.attr("multiply")(output,normalization,nb::arg("out")=output);
        return output;
    });
    m.def("gabor_filter",[](slimcv::bindings::array image,slimcv::bindings::array kernel,int border,double cval,bool collision){
        if(image.ndim()!=2 || kernel.ndim()!=2)throw nb::value_error("Gabor image and kernel must be two-dimensional");
        bindings::check_array_storage(image);
        bindings::check_array_storage(kernel);
        auto input=collision ? image : slimcv::bindings::array::ensure(image,slimcv::bindings::array::c_style);
        auto weights=slimcv::bindings::array::ensure(kernel,slimcv::bindings::array::c_style);
        if(!input || !weights)throw nb::type_error("Gabor buffer preparation failed");
        if(!bindings::is_native_byteorder(input.dtype()) || !bindings::is_native_byteorder(weights.dtype()))
            throw nb::type_error("Gabor core requires native byte order");
        const auto type=type_of(input.dtype());
        if(!bindings::is_aligned(input)) {
            input=bindings::copy_array(input, bindings::ArrayOrder::c);
            if(!input)throw nb::type_error("Gabor buffer preparation failed");
        }
        const bool single=weights.dtype().kind()=='c' && weights.itemsize()==8;
        if(!single && !(weights.dtype().kind()=='c' && weights.itemsize()==16))throw nb::type_error("Gabor kernel must be complex64 or complex128");
        if(!bindings::is_aligned(weights)) {
            weights=bindings::copy_array(weights, bindings::ArrayOrder::c);
            if(!weights)throw nb::type_error("Gabor buffer preparation failed");
        }
        const auto dtype=dtype_of_pixel(type);
        const auto input_dtype=input.dtype(),weights_dtype=weights.dtype();
        const Py_ssize_t shape[]{input.shape(0),input.shape(1)};
        const Py_ssize_t kshape[]{weights.shape(0),weights.shape(1)};
        auto real=bindings::empty_c_array(dtype,shape,2);
        auto imaginary=bindings::empty_c_array(dtype,shape,2);
        bindings::revalidate_array(input,input_dtype,shape,2,!collision,true,false,false,"Gabor input changed during allocation");
        bindings::revalidate_array(weights,weights_dtype,kshape,2,true,true,false,false,"Gabor kernel changed during allocation");
        const auto* in_ptr=input.data();const auto* w_ptr=weights.data();
        auto* re_ptr=real.mutable_data();auto* im_ptr=imaginary.mutable_data();
        {nb::gil_scoped_release release;slimcv::gabor_filter_into(in_ptr,type,re_ptr,im_ptr,
            std::size_t(shape[0]),std::size_t(shape[1]),w_ptr,single,
            std::size_t(kshape[0]),std::size_t(kshape[1]),slimcv::GaussianBorder(border),cval,collision);}
        return nb::make_tuple(std::move(real),std::move(imaginary));
    },nb::arg("image"),nb::arg("kernel"),nb::arg("border"),nb::arg("cval"),nb::arg("zero_stride_collision")=false);
}
