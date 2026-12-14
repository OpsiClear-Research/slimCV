#include "euler_number.hpp"
#include "bind_array_storage.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <vector>
#include <optional>
namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;
}
namespace slimcv::bindings {
std::optional<slimcv::detail::PositiveRows> positive_dtype(const dtype& dt) {
    const int num = dt.num();
    if (num == NPY_HALF) return slimcv::detail::positive_half_rows(!is_native_byteorder(dt));
    if (num == NPY_BOOL || PyTypeNum_ISINTEGER(num) || num == NPY_FLOAT || num == NPY_DOUBLE)
        return slimcv::detail::positive_rows(pixel_type(dt, false), !is_native_byteorder(dt));
    return std::nullopt;
}
std::optional<slimcv::detail::PositiveRows> ordinary_positive_rows(const array& image) {
    if (!is_exact_ndarray(image) || !(image.flags() & (array::c_style | array::f_style))) return std::nullopt;
    return positive_dtype(image.dtype());
}
} // namespace slimcv::bindings

void bind_euler_number(nb::module_& module) {
    module.def("euler_counts", [](const slimcv::bindings::array& input,bool volume,int workers) {
        slimcv::bindings::array_t<std::ptrdiff_t> histogram(volume ? 256 : 16);
        if(input.ndim()!=(volume ? 3 : 2) || !Array<std::uint8_t>::check_(input))
            throw nb::value_error("Euler counts require padded native contiguous uint8 storage of the selected rank");
        slimcv::bindings::check_array_storage(input);
        // This exposed private entry accepts only binary bytes. Validate and
        // copy in one pass; the kernel's value invariant survives GIL release.
        const auto* source=static_cast<const std::uint8_t*>(input.data());
        std::vector<std::uint8_t> snapshot(static_cast<std::size_t>(input.size()));
        for(std::size_t i=0;i<snapshot.size();++i){
            const auto value=source[i];
            if(value>1)throw nb::value_error("Euler counts require binary byte values");
            snapshot[i]=value;
        }
        const slimcv::detail::EulerInput view{snapshot.data(),
            volume ? std::size_t(input.shape(0)) : 1,
            std::size_t(input.shape(volume ? 1 : 0)),std::size_t(input.shape(volume ? 2 : 1))};
        auto* output=histogram.mutable_data();
        { nb::gil_scoped_release release; slimcv::detail::euler_counts(view,volume,output,workers); }
        return histogram;
    },nb::arg("image").noconvert(),nb::arg("volume"),nb::arg("workers"));
    module.def("euler_weighted", [](const slimcv::bindings::array& histogram,const slimcv::bindings::array& coefficients,bool volume,int workers)->nb::object {
        const auto length=volume ? 256 : 16;
        if(histogram.ndim()!=1 || histogram.size()!=length || !Array<std::ptrdiff_t>::check_(histogram)
            || reinterpret_cast<std::uintptr_t>(histogram.data())%alignof(std::ptrdiff_t)
            || coefficients.ndim()!=1 || coefficients.size()!=length || !Array<std::int8_t>::check_(coefficients))
            throw nb::value_error("Euler weighting requires matching native intp counts and int8 LUT coefficients");
        slimcv::bindings::check_array_storage(histogram);
        slimcv::bindings::check_array_storage(coefficients);
        std::int64_t result=0;
        const bool accepted=slimcv::detail::euler_weighted(static_cast<const std::ptrdiff_t*>(histogram.data()),
            static_cast<const std::int8_t*>(coefficients.data()),volume,result,workers);
        if(!accepted)return nb::none();
        return nb::int_(result);
    },nb::arg("histogram").noconvert(),nb::arg("coefficients").noconvert(),nb::arg("volume"),nb::arg("workers"));
}
