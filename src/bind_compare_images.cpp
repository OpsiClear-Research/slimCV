#include "compare_images.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;

slimcv::PixelType input_type(const slimcv::bindings::array& image) {
    if (Array<float>::check_(image)) return slimcv::PixelType::float32;
    if (Array<double>::check_(image)) return slimcv::PixelType::float64;
    throw nb::type_error("comparison requires prepared native contiguous float32/64 inputs");
}
}

void bind_compare_images(nb::module_& module) {
    module.def("compare_images", [](const slimcv::bindings::array& first, const slimcv::bindings::array& second,
               int method, const std::array<std::size_t, 6>& grid, int workers) -> nb::object {
        using namespace slimcv;
        if (method<0 || method>2) throw nb::value_error("unknown comparison method");
        const auto first_type=input_type(first), second_type=input_type(second);
        const std::vector<Py_ssize_t> shape(first.shape(), first.shape()+first.ndim());
        const auto count=std::size_t(first.size());
        if (second.ndim()!=first.ndim() || !std::equal(shape.begin(),shape.end(),second.shape()))
            throw nb::value_error("comparison input shapes differ");
        if (method==2 && (shape.size()!=2 || grid[0]!=std::size_t(shape[0]) || grid[1]!=std::size_t(shape[1]) ||
            (grid[4] && grid[2]>grid[0]/grid[4]) || (grid[5] && grid[3]>grid[1]/grid[5])))
            throw nb::value_error("comparison checker grid does not fit the input");
        const auto output_type=method==2?first_type:
            (first_type==PixelType::float64 || second_type==PixelType::float64?PixelType::float64:PixelType::float32);
        slimcv::bindings::array output(output_type==PixelType::float32?slimcv::bindings::dtype::of<float>():slimcv::bindings::dtype::of<double>(),shape);
        // Validate the actual two prepared buffers once, after the last allocation.
        bindings::check_array_storage(first);
        bindings::check_array_storage(second);
        if (input_type(first)!=first_type || input_type(second)!=second_type ||
            first.ndim()!=Py_ssize_t(shape.size()) || second.ndim()!=Py_ssize_t(shape.size()) ||
            !std::equal(shape.begin(),shape.end(),first.shape()) || !std::equal(shape.begin(),shape.end(),second.shape()) ||
            reinterpret_cast<std::uintptr_t>(first.data())%(first_type==PixelType::float32?alignof(float):alignof(double)) ||
            reinterpret_cast<std::uintptr_t>(second.data())%(second_type==PixelType::float32?alignof(float):alignof(double)))
            throw nb::value_error("comparison input changed or is unaligned at allocation");
        const detail::CompareInput a{first.data(),first_type},b{second.data(),second_type};
        const detail::CompareGrid tiles{grid[0],grid[1],grid[2],grid[3],grid[4],grid[5]};
        auto* destination=output.mutable_data();
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=detail::compare_images_into(a,b,destination,count,static_cast<detail::CompareMethod>(method),tiles,workers);
        }
        if (!accepted) return nb::none();
        return output;
    },nb::arg("first").noconvert(),nb::arg("second").noconvert(),nb::arg("method"),nb::arg("grid"),nb::arg("workers"));
}
