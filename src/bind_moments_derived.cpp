#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "half.hpp"
#include "moments_hu.hpp"
#include "moments_normalized.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace nb = nanobind;
namespace {
class Capture {
    std::fenv_t saved_;
public:
    Capture(){if(std::feholdexcept(&saved_))throw std::runtime_error("cannot capture normalized moments floating environment");}
    ~Capture(){std::fesetenv(&saved_);}
    unsigned flags()const {
        const auto f=std::fetestexcept(FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID);
        return ((f&FE_DIVBYZERO)?1u:0u)|((f&FE_OVERFLOW)?2u:0u)|
               ((f&FE_UNDERFLOW)?4u:0u)|((f&FE_INVALID)?8u:0u);
    }
};
float half_round(float value) {
    std::uint32_t word;std::memcpy(&word,&value,4);
    const auto encoded=slimcv::detail::encode_half(value);const auto exponent=word&0x7f800000u;
    if(exponent!=0x7f800000u){
        if((encoded&0x7fffu)==0x7c00u)std::feraiseexcept(FE_OVERFLOW);
        else if(exponent<=0x38000000u && slimcv::detail::decode_half(encoded)!=value)std::feraiseexcept(FE_UNDERFLOW);
    }
    return slimcv::detail::decode_half(encoded);
}
template<class T> nb::tuple divide(const nb::object&a,const nb::object&b,bool half=false) {
    // Conversions are under the GIL, BEFORE capture. Only scalar copies enter
    // native arithmetic; no borrowed array allocation is read or released.
    const T first=nb::cast<T>(a),denominator=nb::cast<T>(b);T value;unsigned flags;
    {
        Capture capture;
        // Materialize real arithmetic before testing/restoring the FP scope.
        // Strict FP flags alone do not stop GCC deferring a consumed-later divide.
        if constexpr(std::is_floating_point_v<T>){volatile T quotient=first/denominator;value=quotient;}
        else value=first/denominator;
        if constexpr(std::is_same_v<T,float>){if(half)value=half_round(value);}
        flags=capture.flags();
    }
    return nb::make_tuple(value,flags);
}
template<class T> nb::object normalize_default(const slimcv::bindings::array&input,bool float32_power) {
    const bool fortran=!(input.flags()&slimcv::bindings::array::c_style) && (input.flags()&slimcv::bindings::array::f_style);
    const Py_ssize_t item=sizeof(T);
    slimcv::bindings::array_t<T> result({4,4},{fortran?item:4*item,fortran?4*item:item});
    T* output=result.mutable_data();
    // The one storage check follows the last allocation and precedes all
    // typed reads. Rejected probes publish no arithmetic result.
    slimcv::bindings::check_array_storage(input);
    if(!slimcv::bindings::is_exact_ndarray(input) ||
       !slimcv::bindings::array_t<T,0>::check_(input) || input.ndim()!=2 ||
       !(input.flags()&(fortran?slimcv::bindings::array::f_style:slimcv::bindings::array::c_style)) ||
       input.shape(0)!=4 || input.shape(1)!=4 ||
       slimcv::bindings::has_metadata(input.dtype()) ||
       reinterpret_cast<std::uintptr_t>(input.data())%alignof(T))return nb::none();
    if constexpr(std::is_same_v<T,double>){if(float32_power)return nb::none();}
    Capture capture;
    const auto data=static_cast<const T*>(input.data());
    const double mass=double(data[0]);
    if(!std::isfinite(mass) || mass<1e-6 || mass>1e6)return nb::none();
    for(std::size_t i=0;i<16;++i){
        const double value=double(data[i]),magnitude=std::abs(value);
        if(!std::isfinite(value) || (value!=0 && (magnitude<1e-12 || magnitude>1e12)))return nb::none();
    }
    // Transposing physical C/F order preserves degree i+j and low cells0,1,4.
    slimcv::detail::moments_normalize_default(data,float32_power,output);
    if(capture.flags())return nb::none();
    return result;
}
template<class T> void check_hu(const slimcv::bindings::array&input) {
    slimcv::bindings::check_array_storage(input);
    if(!slimcv::bindings::array_t<T,0>::check_(input))throw nb::type_error("Hu moments require native float32 or float64");
    if(input.ndim()!=2)throw nb::type_error("No matching signature found");
    if(!input.writeable())throw nb::value_error("buffer source array is read-only");
    if(input.shape(0)<4 || input.shape(1)<4){
        PyErr_SetString(PyExc_NotImplementedError,"Hu moments require an assessed extent of at least 4x4");throw nb::python_error();
    }
}
template<class T> slimcv::bindings::array hu(const slimcv::bindings::array&input) {
    slimcv::bindings::array_t<T> result(7);
    T* output=result.mutable_data();
    // Validate after the last allocation, immediately before native reads.
    check_hu<T>(input);
    const auto row=input.strides(0),col=input.strides(1);
    alignas(T) T packed[16];const T* data;std::ptrdiff_t rs,cs;
    if(reinterpret_cast<std::uintptr_t>(input.data())%alignof(T) || row%sizeof(T) || col%sizeof(T)) {
        const auto bytes=static_cast<const char*>(input.data());
        for(std::ptrdiff_t r=0;r<4;++r)for(std::ptrdiff_t c=0;c<4;++c)
            std::memcpy(packed+r*4+c,bytes+r*row+c*col,sizeof(T));
        data=packed;rs=4;cs=1;
    } else {data=static_cast<const T*>(input.data());rs=row/std::ptrdiff_t(sizeof(T));cs=col/std::ptrdiff_t(sizeof(T));}
    slimcv::detail::moments_hu(data,rs,cs,output);
    return result;
}
}

void bind_moments_derived(nb::module_&module) {
    module.def("moments_normalize",[](const slimcv::bindings::array&input,bool float32_power){
        return slimcv::bindings::array_t<float,0>::check_(input)?normalize_default<float>(input,float32_power):normalize_default<double>(input,float32_power);
    },nb::arg("mu").noconvert(),nb::arg("float32_power"));
    module.def("moments_normalize",[](const nb::object&a,const nb::object&b,char dtype){
        if(dtype=='e')return divide<float>(a,b,true);
        if(dtype=='f')return divide<float>(a,b);
        if(dtype=='d')return divide<double>(a,b);
        if(dtype=='F')return divide<std::complex<float>>(a,b);
        if(dtype=='D')return divide<std::complex<double>>(a,b);
        throw nb::type_error("normalized moments require a standard floating scalar type");
    },nb::arg("numerator"),nb::arg("denominator"),nb::arg("dtype"));
    module.def("moments_hu",[](const slimcv::bindings::array&input){
        return slimcv::bindings::array_t<float,0>::check_(input)?hu<float>(input):hu<double>(input);
    },nb::arg("nu").noconvert());
}
