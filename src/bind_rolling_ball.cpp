#include <slimcv/rolling_ball.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
namespace nb = nanobind;
namespace slimcv::detail {
template<class T> void rolling_ball_from_difference_into(
    const T*,const RollingBallGeometry&,const T*,bool,int,void*);
}
namespace {
template<class T> void run(const slimcv::bindings::array& image,const slimcv::bindings::array& difference,
                          const std::vector<std::ptrdiff_t>& shape,slimcv::bindings::array& out,bool safe,int workers) {
    slimcv::RollingBallGeometry g{{image.shape(),image.shape()+image.ndim()},
                                   {image.strides(),image.strides()+image.ndim()},shape};
    const auto* input=static_cast<const T*>(image.data());
    const auto* kernel=static_cast<const T*>(difference.data());
    auto* destination=out.mutable_data();
    nb::gil_scoped_release release;
    slimcv::detail::rolling_ball_from_difference_into(input,g,kernel,safe,workers,destination);
}
}
void bind_rolling_ball(nb::module_& m) {
    m.def("rolling_ball_apply",[](slimcv::bindings::array image,slimcv::bindings::array difference,
           const std::vector<std::ptrdiff_t>& shape,slimcv::bindings::array out,bool safe,int workers) {
        if(image.dtype().has_fields()||!slimcv::bindings::is_native_byteorder(image)||
           !(image.dtype().num()==slimcv::bindings::dtype::of<float>().num()||image.dtype().num()==slimcv::bindings::dtype::of<double>().num()))
            throw nb::type_error("rolling_ball prepared input must be native float32/float64");
        if(image.dtype().num()!=difference.dtype().num()||image.dtype().num()!=out.dtype().num()||
           !slimcv::bindings::is_native_byteorder(difference)||!slimcv::bindings::is_native_byteorder(out)||
           !(difference.flags()&slimcv::bindings::array::c_style)||difference.ndim()!=1||
           !(out.flags()&slimcv::bindings::array::c_style)||!out.writeable()||!out.owndata()||out.size()!=image.size())
            throw nb::value_error("rolling_ball requires matching prepared difference and owning dense output");
        std::size_t count=1;
        if(shape.size()!=std::size_t(image.ndim())||shape.empty())throw nb::value_error("rolling_ball kernel rank mismatch");
        for(auto extent:shape) {
            if(extent<=0||std::size_t(extent)>std::size_t(PY_SSIZE_T_MAX)/count)
                throw nb::value_error("rolling_ball kernel shape invalid");
            count*=std::size_t(extent);
        }
        if(count!=std::size_t(difference.size()))throw nb::value_error("rolling_ball kernel span mismatch");
        slimcv::bindings::check_array_storage(image);
        slimcv::bindings::check_array_storage(difference);
        slimcv::bindings::check_array_storage(out);
        if(!slimcv::bindings::is_aligned(image)||!slimcv::bindings::is_aligned(out)||
           !slimcv::bindings::is_aligned(difference)||
           reinterpret_cast<std::uintptr_t>(difference.data())%std::size_t(difference.itemsize()))
            throw nb::value_error("rolling_ball inputs and output must be aligned");
        if(slimcv::bindings::spans_overlap(image,out)||slimcv::bindings::spans_overlap(difference,out))
            throw nb::value_error("rolling_ball output overlaps input");
        if(image.dtype().num()==slimcv::bindings::dtype::of<float>().num())run<float>(image,difference,shape,out,safe,workers);
        else run<double>(image,difference,shape,out,safe,workers);
    },nb::arg("image").noconvert(),nb::arg("difference").noconvert(),nb::arg("kernel_shape"),
       nb::arg("output").noconvert(),nb::arg("nansafe"),nb::arg("workers"));
}
