#include <slimcv/draw_set_color.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
namespace nb = nanobind;
void bind_draw_set_color(nb::module_& m) {
    m.def("draw_set_color",[](slimcv::bindings::array image,slimcv::bindings::array rows,slimcv::bindings::array columns,slimcv::bindings::array color,slimcv::bindings::array alpha,int workers,bool integer_product){
        const auto f64=[](const slimcv::bindings::array& a){return a.dtype().num()==slimcv::bindings::dtype::of<double>().num()&&slimcv::bindings::is_native_byteorder(a.dtype());};
        const auto index=[](const slimcv::bindings::array& a){return a.dtype().num()==slimcv::bindings::dtype::of<Py_ssize_t>().num()&&slimcv::bindings::is_native_byteorder(a.dtype())&&a.ndim()==1&&(a.size()==0||a.strides(0)==sizeof(Py_ssize_t));};
        const bool float32=image.dtype().num()==slimcv::bindings::dtype::of<float>().num()&&slimcv::bindings::is_native_byteorder(image.dtype());
        if((!f64(image)&&!float32)||(image.ndim()!=2&&image.ndim()!=3)||!image.writeable()||!index(rows)||!index(columns)||rows.size()!=columns.size())return false;
        if(!f64(color)||color.ndim()!=1||!f64(alpha)||alpha.ndim()!=1||alpha.size()!=rows.size()||color.size()!=(image.ndim()==2?1:image.shape(2)))return false;
        if(!slimcv::bindings::is_aligned(rows)||!slimcv::bindings::is_aligned(columns)||!slimcv::bindings::is_aligned(color)||!slimcv::bindings::is_aligned(alpha))return false;
        if((color.size()&&color.strides(0)!=8)||(alpha.size()&&alpha.strides(0)!=8))return false;
        for(const auto* a:{&image,&rows,&columns,&color,&alpha})slimcv::bindings::check_array_storage(*a);
        slimcv::detail::SetColorView v;v.image=image.mutable_data();v.image_float32=float32;
        v.shape={std::size_t(image.shape(0)),std::size_t(image.shape(1)),image.ndim()==2?1:std::size_t(image.shape(2))};
        v.strides={image.strides(0),image.strides(1),image.ndim()==2?0:image.strides(2)};
        v.rows=static_cast<const std::intptr_t*>(rows.data());v.columns=static_cast<const std::intptr_t*>(columns.data());v.count=std::size_t(rows.size());
        v.color=static_cast<const double*>(color.data());v.alpha=static_cast<const double*>(alpha.data());v.integer_product=integer_product;
        nb::gil_scoped_release release;return slimcv::detail::draw_set_color(v,workers);
    },nb::arg("image").noconvert(),nb::arg("rows").noconvert(),nb::arg("columns").noconvert(),nb::arg("color").noconvert(),nb::arg("alpha").noconvert(),nb::arg("workers"),nb::arg("integer_product")=false);
}
