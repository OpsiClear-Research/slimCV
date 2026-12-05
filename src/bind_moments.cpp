#include "moments_internal.hpp"
#include "coords_internal.hpp"
#include "inertia_internal.hpp"
#include "slimcv/symmetric_eigen.hpp"
#include <cfenv>
#include <limits>
#include <stdexcept>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/complex.h>
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>
#include <type_traits>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
constexpr auto max_rank = bindings::numpy_max_rank;
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style | slimcv::bindings::array::forcecast>;

template<class T> void check(const slimcv::bindings::array& value, const Py_ssize_t* shape,
                             std::size_t rank, bool aligned = true) {
    bindings::check_array_storage(value);
    if (std::size_t(value.ndim()) != rank ||
        !std::equal(shape, shape + rank, value.shape()) || !Array<T>::check_(value) ||
        (aligned && reinterpret_cast<std::uintptr_t>(value.data()) % alignof(T)))
        throw nb::value_error("moments input changed during allocation");
}
template<class T> Array<T> prepare(const slimcv::bindings::array& value) {
    bindings::check_array_storage(value);
    const bool prepared = slimcv::bindings::is_exact_ndarray(value) && Array<T>::check_(value)
        && bindings::is_native_byteorder(value);
    auto result = prepared ? nb::borrow<Array<T>>(value) : Array<T>::ensure(value);
    if (!result) throw nb::type_error("unable to prepare moments input");
    if (reinterpret_cast<std::uintptr_t>(result.data()) % alignof(T)) {
        Py_ssize_t shape[max_rank];
        const auto rank = result.ndim();
        std::copy_n(result.shape(), rank, shape);
        auto aligned = bindings::empty_c_array<T>(shape, static_cast<int>(rank));
        check<T>(result, shape, std::size_t(rank), false);
        std::memcpy(aligned.mutable_data(), result.data(), std::size_t(result.nbytes()));
        return nb::steal<Array<T>>(aligned.release());
    }
    return result;
}
template<class T> nb::tuple project(const slimcv::bindings::array& calc, const slimcv::bindings::array& powers,
                                    std::size_t axis, int workers) {
    auto values = prepare<T>(calc), weights = prepare<T>(powers);
    const auto rank = std::size_t(values.ndim());
    if (axis >= rank || weights.ndim() != 2 || weights.shape(0) != values.shape(axis))
        throw nb::value_error("moments projection shape/axis mismatch");
    Py_ssize_t shape[max_rank], output_shape[max_rank];
    std::copy_n(values.shape(), rank, shape);
    std::copy_n(shape, rank, output_shape);
    const Py_ssize_t power_shape[]{weights.shape(0), weights.shape(1)};
    output_shape[axis] = power_shape[1];
    auto output = bindings::empty_c_array<T>(output_shape, static_cast<int>(rank));
    // Preparation and output allocation may run callbacks. Recheck the two
    // established typed buffers here before releasing the GIL for native reads.
    check<T>(values, shape, rank);
    check<T>(weights, power_shape, 2);
    const std::vector<std::size_t> native_shape(shape, shape + rank);
    const auto* input = values.data();
    const auto* power_data = weights.data();
    auto* result = output.mutable_data();
    unsigned status;
    {
        nb::gil_scoped_release release;
        status = slimcv::detail::moments_project(input, native_shape, power_data,
            std::size_t(power_shape[1]), axis, result, workers);
    }
    return nb::make_tuple(output, status);
}

// The tiny assembly retains the GIL; scalar conversions precede the final
// allocation/buffer boundary. Exceptional arithmetic is left to the literal
// NumPy path so its warning/error order is not reconstructed here.
template<class T> nb::object inertia(const slimcv::bindings::array& diagonal,const slimcv::bindings::array& mixed,
                                     const nb::object& sum,const nb::object& zero) {
    if(diagonal.ndim()!=1 || mixed.ndim()!=1)
        throw nb::value_error("inertia assembly requires one-dimensional inputs");
    const auto n=diagonal.shape(0);
    if(n && n>std::numeric_limits<Py_ssize_t>::max()/n)
        throw nb::value_error("inertia tensor size overflow");
    const auto pairs=n*(n-1)/2;
    const T total=nb::cast<T>(sum),mass=nb::cast<T>(zero);
    const Py_ssize_t output_shape[]{n,n}, diagonal_shape[]{n}, mixed_shape[]{pairs};
    auto output=bindings::empty_c_array(diagonal.dtype(),output_shape,2);
    check<T>(diagonal,diagonal_shape,1);
    check<T>(mixed,mixed_shape,1);
    auto* result=static_cast<T*>(output.mutable_data());
    // Capture only native arithmetic; the established buffers remain live.
    std::fenv_t saved;
    if(std::feholdexcept(&saved))throw std::runtime_error("cannot capture inertia floating environment");
    slimcv::detail::inertia_tensor(static_cast<const T*>(diagonal.data()),
        static_cast<const T*>(mixed.data()),std::size_t(n),total,mass,
        result);
    const int flags=std::fetestexcept(FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID);
    std::fesetenv(&saved);
    if(flags)return nb::none();
    return output;
}


// NumPy eigvalsh's default UPLO is lower, including nonsymmetric supplied T.
// Reuse the existing finite symmetric solver; no new eigenvalue math.
template<class T> nb::object inertia_eigenvalues(const slimcv::bindings::array& input) {
    if(input.ndim()!=2 || input.shape(0)!=input.shape(1) ||
       input.shape(0)<1 || input.shape(0)>64)return nb::none();
    auto values=prepare<T>(input);
    const auto n=values.shape(0),count=n*(n+1)/2;
    const Py_ssize_t output_shape[]{n}, input_shape[]{n,n};
    auto output=bindings::empty_c_array<T>(output_shape);
    const void* small_fields[6];
    std::vector<const void*> large_fields;
    if(count>6) large_fields.resize(static_cast<std::size_t>(count));
    auto* fields=count>6 ? large_fields.data() : small_fields;
    // Preparation/output allocation is the last callback boundary before
    // reading the established typed C buffer. The tiny solve retains the GIL.
    check<T>(values,input_shape,2);
    const auto* data=values.data();
    std::size_t field=0;
    for(Py_ssize_t r=0;r<n;++r)for(Py_ssize_t c=r;c<n;++c,++field)
        fields[field]=data+c*n+r;
    if(!slimcv::symmetric_eigenvalues_into(fields,output.mutable_data(),
        1,std::size_t(n),std::is_same_v<T,float>,false))return nb::none();
    return output;
}


// Powers are the frontend's private native C copy, not the external point view.
template<class T>nb::object coords_reduce(const slimcv::bindings::array& powers,int workers){
    if(powers.ndim()!=3)return nb::none();
    const Py_ssize_t shape[]{powers.shape(0),powers.shape(1),powers.shape(2)};
    const auto N=shape[0],D=shape[1],K=shape[2];
    if(N<1||D<1||D>3||K<2)return nb::none();
    const Py_ssize_t output_shape[]{K,K,K};
    auto output=bindings::empty_c_array<T>(output_shape,static_cast<int>(D));
    // One actual pointer boundary after output allocation, no FFT guards on
    // earlier NumPy-only power/intermediate arrays.
    check<T>(powers,shape,3);
    const auto* input=static_cast<const T*>(powers.data());auto* result=output.mutable_data();
    unsigned flags;
    {
        nb::gil_scoped_release release;
        flags=slimcv::detail::moments_coords_reduce(input,
            std::size_t(N),std::size_t(D),std::size_t(K),result,workers);
    }
    if(flags)return nb::none();
    return output;
}

}

void bind_moments(nb::module_& module) {
    module.def("moments_coords_reduce",[](const slimcv::bindings::array& powers,int workers)->nb::object {
        if(powers.dtype().char_()=='f')return coords_reduce<float>(powers,workers);
        if(powers.dtype().char_()=='d')return coords_reduce<double>(powers,workers);
        return nb::none();
    },nb::arg("powers").noconvert(),nb::arg("workers"));
    module.def("inertia_eigvals",[](const slimcv::bindings::array& input)->nb::object {
        if(input.dtype().char_()=='f')return inertia_eigenvalues<float>(input);
        if(input.dtype().char_()=='d')return inertia_eigenvalues<double>(input);
        return nb::none();
    },nb::arg("T").noconvert());
    module.def("inertia_tensor",[](const slimcv::bindings::array& diagonal,const slimcv::bindings::array& mixed,
                                    const nb::object& total,const nb::object& mass)->nb::object {
        if(slimcv::bindings::array_t<float,0>::check_(diagonal) && slimcv::bindings::array_t<float,0>::check_(mixed))
            return inertia<float>(diagonal,mixed,total,mass);
        if(slimcv::bindings::array_t<double,0>::check_(diagonal) && slimcv::bindings::array_t<double,0>::check_(mixed))
            return inertia<double>(diagonal,mixed,total,mass);
        throw nb::type_error("inertia assembly requires matching native float32 or float64");
    },nb::arg("diagonal").noconvert(),nb::arg("mixed").noconvert(),nb::arg("total"),nb::arg("mass"));
    module.def("moments_project", [](const slimcv::bindings::array& calc, const slimcv::bindings::array& powers,
                                     std::size_t axis, int workers) {
        // The source frontend chooses the common dtype once from actual
        // array descriptors, after its literal coordinate/power promotion.
        const auto kind = calc.dtype().kind();
        const auto bytes = calc.itemsize();
        if (kind != powers.dtype().kind() || bytes != powers.itemsize())
            throw nb::type_error("moments projection requires matching component types");
        if (kind == 'f' && bytes == 4) return project<float>(calc, powers, axis, workers);
        if (kind == 'f' && bytes == 8) return project<double>(calc, powers, axis, workers);
        if (kind == 'c' && bytes == 8) return project<std::complex<float>>(calc, powers, axis, workers);
        if (kind == 'c' && bytes == 16) return project<std::complex<double>>(calc, powers, axis, workers);
        PyErr_SetString(PyExc_NotImplementedError, "moments projection supports standard float and complex types");
        throw nb::python_error();
    }, nb::arg("calc").noconvert(), nb::arg("powers").noconvert(),
       nb::arg("axis"), nb::arg("workers"));
}
