#include <slimcv/gray_texture.hpp>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace nb = nanobind;
namespace {
void check_array(const slimcv::bindings::array& array) {
    if (!slimcv::bindings::is_exact_ndarray(array))
        throw nb::type_error("gray texture requires a plain ndarray");
    slimcv::bindings::check_array_storage(array);
}

void check_double(const slimcv::bindings::array& array) {
    check_array(array);
    const auto dtype = array.dtype();
    if (!dtype.is(slimcv::bindings::dtype::of<double>()) &&
        (dtype.char_() != 'd' || !dtype.equal(slimcv::bindings::dtype::of<double>()) ||
         !slimcv::bindings::is_native_byteorder(dtype) ||
         slimcv::bindings::has_metadata(dtype)))
        throw nb::type_error("gray texture requires an untagged native float64 array");
}
}

void bind_gray_texture(nb::module_& m){
 m.def("graycomatrix_can_borrow",[](const slimcv::bindings::array& image){
  try{slimcv::bindings::check_array_storage_with_buffers(image);return true;}
  catch (const nanobind::builtin_exception& ){return false;}
 },nb::arg("image").noconvert());
 m.def("graycomatrix_apply",[](const slimcv::bindings::array& image,const slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>& distances,const slimcv::bindings::array_t<double,slimcv::bindings::array::c_style>& angles,std::size_t levels,bool symmetric,bool normed,int workers)->nb::object{
  slimcv::bindings::check_array_storage_with_buffers(image);check_double(distances);check_double(angles);
  // Stock consumes the integer storage of tagged images and returns an untagged matrix.
  if(image.ndim()!=2||distances.ndim()!=1||angles.ndim()!=1)throw nb::value_error("graycomatrix native shape");
  const auto kind=image.dtype().kind();const auto item=image.itemsize();slimcv::GrayIntegerType type;
  if(kind=='b'&&item==1)type=slimcv::GrayIntegerType::u8;
  else if(kind=='i'&&item==1)type=slimcv::GrayIntegerType::i8;else if(kind=='u'&&item==1)type=slimcv::GrayIntegerType::u8;
  else if(kind=='i'&&item==2)type=slimcv::GrayIntegerType::i16;else if(kind=='u'&&item==2)type=slimcv::GrayIntegerType::u16;
  else if(kind=='i'&&item==4)type=slimcv::GrayIntegerType::i32;else if(kind=='u'&&item==4)type=slimcv::GrayIntegerType::u32;
  else if(kind=='i'&&item==8)type=slimcv::GrayIntegerType::i64;else if(kind=='u'&&item==8)type=slimcv::GrayIntegerType::u64;
  else throw nb::type_error("No matching signature found");
  const auto in_dtype = image.dtype();
  const Py_ssize_t in_shape[]{image.shape(0), image.shape(1)};
  slimcv::GrayImageView view{image.data(),std::size_t(in_shape[0]),std::size_t(in_shape[1]),image.strides(0),image.strides(1),type,!slimcv::bindings::is_native_byteorder(in_dtype),image.writeable()};
  std::vector<double>d(std::size_t(distances.size())),a(std::size_t(angles.size()));
  if(!d.empty())std::memcpy(d.data(),distances.data(),d.size()*sizeof(double));
  if(!a.empty())std::memcpy(a.data(),angles.data(),a.size()*sizeof(double));
  if(levels>std::size_t(PY_SSIZE_T_MAX))throw std::overflow_error("gray texture allocation overflow");
  const auto side=Py_ssize_t(levels);
  const std::vector<Py_ssize_t> shape{side,side,distances.size(),angles.size()};
  auto bytes=normed?sizeof(double):sizeof(std::uint32_t);
  for(auto extent:shape){
   if(!extent)throw nb::value_error("graycomatrix empty shape");
   if(std::size_t(extent)>std::size_t(PY_SSIZE_T_MAX)/bytes)
    throw std::overflow_error("gray texture allocation overflow");
   bytes*=std::size_t(extent);
  }
  slimcv::bindings::array out(normed?slimcv::bindings::dtype::of<double>():slimcv::bindings::dtype::of<std::uint32_t>(),shape);
  slimcv::bindings::revalidate_array(
      image, in_dtype, in_shape, 2, false, false, false, true,
      "graycomatrix input changed during allocation");
  if(image.data()!=view.data || image.strides(0)!=view.row_stride ||
     image.strides(1)!=view.column_stride || image.writeable()!=view.writeable)
   throw nb::value_error("graycomatrix input changed during allocation");
  auto* output=out.mutable_data();
  const auto capacity=std::size_t(out.size());
  {nb::gil_scoped_release release;
   slimcv::graycomatrix_into(view,d,a,levels,symmetric,
                              normed?nullptr:static_cast<std::uint32_t*>(output),
                              normed?static_cast<double*>(output):nullptr,capacity,workers);}
  return out;
 },nb::arg("image").noconvert(),nb::arg("distances").noconvert(),nb::arg("angles").noconvert(),nb::arg("levels"),nb::arg("symmetric"),nb::arg("normed"),nb::arg("workers")=0);
 m.def("graycoprops_apply",[](const slimcv::bindings::array& P,nb::object prop,int workers,nb::object policy){
  const auto dtype = P.dtype();
  const bool native_counts = dtype.is(slimcv::bindings::dtype::of<std::uint32_t>()) ||
      (dtype.equal(slimcv::bindings::dtype::of<std::uint32_t>()) &&
       slimcv::bindings::is_native_byteorder(dtype) &&
       !slimcv::bindings::has_metadata(dtype));
  if(native_counts){
   if(!slimcv::bindings::is_exact_ndarray(P))
    throw nb::type_error("gray texture requires a plain ndarray");
   slimcv::bindings::check_array_storage_with_buffers(P);
  }else check_double(P);
  if(P.ndim()!=4||P.shape(0)!=P.shape(1))throw nb::value_error("graycoprops native shape");
  const auto name=nb::isinstance<nb::str>(prop)?nb::cast<std::string>(prop):std::string{};slimcv::GrayProperty property=slimcv::GrayProperty::invalid;
#define PROP(S,E) if(name==S)property=slimcv::GrayProperty::E;else
  PROP("contrast",contrast)PROP("dissimilarity",dissimilarity)PROP("homogeneity",homogeneity)PROP("ASM",ASM)PROP("energy",energy)PROP("mean",mean)PROP("variance",variance)PROP("std",stddev)PROP("entropy",entropy)PROP("correlation",correlation)property=slimcv::GrayProperty::invalid;
#undef PROP
  const Py_ssize_t p_shape[]{P.shape(0),P.shape(1),P.shape(2),P.shape(3)};
  const Py_ssize_t p_strides[]{P.strides(0),P.strides(1),P.strides(2),P.strides(3)};
  const void* p_data=P.data();
  slimcv::GrayProbabilityView view{p_data,std::size_t(p_shape[0]),std::size_t(p_shape[2]),std::size_t(p_shape[3]),{p_strides[0],p_strides[1],p_strides[2],p_strides[3]},
      native_counts ? slimcv::GrayNumericType::u32 : slimcv::GrayNumericType::f64};
  struct PolicyContext {
   const slimcv::bindings::array* P;
   const slimcv::bindings::dtype* dtype;
   const Py_ssize_t* shape;
   const Py_ssize_t* strides;
   const void* data;
   nb::object* callback;
  };
  PolicyContext policy_ctx{&P,&dtype,p_shape,p_strides,p_data,&policy};
  slimcv::GrayProperties result;
  try{
   nb::gil_scoped_release release;
   result=slimcv::graycoprops(view,property,workers,[](const char* operation,unsigned flags,void* context){
    auto* ctx=static_cast<PolicyContext*>(context);
    if(!ctx->callback->is_none()){
     nb::gil_scoped_acquire acquire;
     (*ctx->callback)(operation,flags);
     slimcv::bindings::revalidate_array(*ctx->P,*ctx->dtype,ctx->shape,4,false,false,false,true,"graycoprops input changed during policy callback");
     if(ctx->P->data()!=ctx->data || !std::equal(ctx->strides,ctx->strides+4,ctx->P->strides()))
      throw nb::value_error("graycoprops input changed during policy callback");
    }
   },&policy_ctx);
  }catch(const std::domain_error&){throw nb::value_error((nb::cast<std::string>(nb::str(prop))+" is an invalid property").c_str());}
  if(!policy.is_none()){
   slimcv::bindings::revalidate_array(P,dtype,p_shape,4,false,false,false,true,"graycoprops input changed during policy callback");
   if(P.data()!=p_data || !std::equal(p_strides,p_strides+4,P.strides()))
    throw nb::value_error("graycoprops input changed during policy callback");
  }
  std::vector<Py_ssize_t>shape{Py_ssize_t(result.distances),Py_ssize_t(result.angles)};std::vector<Py_ssize_t>strides=result.fortran?std::vector<Py_ssize_t>{8,Py_ssize_t(result.distances*8)}:std::vector<Py_ssize_t>{Py_ssize_t(result.angles*8),8};slimcv::bindings::array_t<double>out(shape,strides);for(std::size_t d=0;d<result.distances;++d)for(std::size_t a=0;a<result.angles;++a)std::memcpy(reinterpret_cast<char*>(out.mutable_data())+d*strides[0]+a*strides[1],&result.values[d*result.angles+a],8);return out;
 },nb::arg("P").noconvert(),nb::arg("prop"),nb::arg("workers")=0,nb::arg("policy")=nb::none());
}
