#include "slimcv/image.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "image_gaussian.hpp"
#include "image_validation.hpp"
#include <algorithm>
#include <iterator>
#include <memory>
#include <type_traits>

namespace slimcv {
namespace {
using Shape = std::span<const std::size_t>;
using U8 = std::uint8_t;
template<class T> using Floating = std::conditional_t<std::is_same_v<T,U8>,double,T>;
template<class T> constexpr PixelType pixel_type = std::is_same_v<T,U8> ? PixelType::uint8 :
                                                  std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;

template<class T>
std::size_t checked_input(const T* input, Shape shape, std::size_t channels = 1) {
    const auto n = detail::image_pixels(shape,channels);
    detail::check_image_buffer(input,n*channels*sizeof(T),alignof(T));
    return n;
}

template<class Input, class Output>
std::size_t checked_io(const Input* input, Output* output, Shape shape,
                       std::size_t in_channels = 1, std::size_t out_channels = 1) {
    const auto n = detail::image_pixels(shape,(std::max)(in_channels,out_channels));
    detail::check_image_buffers(input,n*in_channels*sizeof(Input),alignof(Input),
                                output,n*out_channels*sizeof(Output),alignof(Output));
    return n;
}

template<class T>
void filter_gaussian(const T* input, Floating<T>* output, Shape shape,
                     double sigma, Border border, double truncate, bool preserve) {
    if (shape.size() == 2) {
        if constexpr (std::is_same_v<T,U8>)
            gaussian_into(input,output,shape[0],shape[1],sigma,border,truncate,preserve);
        else
            gaussian_into(input,output,shape[0],shape[1],sigma,border,truncate);
        return;
    }
    const auto radius = detail::image_gaussian_radius(sigma,border,truncate);
    // A zero-length kernel requests just the dtype/range conversion. Reuse a
    // single symmetric kernel for every spatial pass, including singleton axes.
    const auto taps = radius ? 2*radius+1 : 0;
    double local[33];
    std::unique_ptr<double[]> heap;
    if (taps > std::size(local)) heap.reset(new double[taps]);
    auto* weights = heap ? heap.get() : local;
    if (radius) detail::gaussian_kernel(weights,radius,sigma);
    const auto mode = border == Border::reflect ? GaussianBorder::reflect : GaussianBorder::nearest;
    gaussian_nd_uniform_into(input,output,pixel_type<T>,pixel_type<Floating<T>>,
                             shape.data(),shape.size(),radius ? weights : nullptr,taps,mode,0.0,preserve);
}

template<class T>
std::vector<Floating<T>> owned_gaussian(const T* input, Shape shape,
                                        double sigma, Border border, double truncate, bool preserve) {
    std::vector<Floating<T>> output(checked_input(input,shape));
    filter_gaussian(input,output.data(),shape,sigma,border,truncate,preserve);
    return output;
}

template<class T>
std::vector<Floating<T>> owned_gradient(const T* input, Shape shape, EdgeFilter filter, int axis) {
    std::vector<Floating<T>> output(checked_input(input,shape));
    gradient_into(input,output.data(),shape,filter,axis);
    return output;
}
} // namespace

template<class T>
void gaussian_into(const T* p, T* out, Shape shape, double sigma, Border border, double truncate) {
    checked_io(p,out,shape);
    filter_gaussian(p,out,shape,sigma,border,truncate,false);
}
void gaussian_into(const U8* p, double* out, Shape shape, double sigma, Border border, double truncate, bool preserve) {
    checked_io(p,out,shape);
    filter_gaussian(p,out,shape,sigma,border,truncate,preserve);
}

template<class T> void gradient_into(const T* p, T* out, Shape shape, EdgeFilter filter, int axis) {
    gradient_nd_into(p,out,pixel_type<T>,shape,filter,axis);
}
void gradient_into(const U8* p, double* out, Shape shape, EdgeFilter filter, int axis) {
    gradient_nd_into(p,out,PixelType::uint8,shape,filter,axis);
}
template<class T> void sobel_into(const T* p, T* out, Shape shape) {
    gradient_into(p,out,shape,EdgeFilter::sobel);
}
void sobel_into(const U8* p, double* out, Shape shape) {
    gradient_into(p,out,shape,EdgeFilter::sobel);
}

template<class T> std::vector<T> gaussian(const T* p, Shape shape, double sigma, Border border, double truncate) {
    return owned_gaussian(p,shape,sigma,border,truncate,false);
}
std::vector<double> gaussian(const U8* p, Shape shape, double sigma, Border border, double truncate, bool preserve) {
    return owned_gaussian(p,shape,sigma,border,truncate,preserve);
}
template<class T> std::vector<T> gradient(const T* p, Shape shape, EdgeFilter filter, int axis) {
    return owned_gradient(p,shape,filter,axis);
}
std::vector<double> gradient(const U8* p, Shape shape, EdgeFilter filter, int axis) {
    return owned_gradient(p,shape,filter,axis);
}
template<class T> std::vector<T> sobel(const T* p, Shape shape) {
    return gradient(p,shape,EdgeFilter::sobel);
}
std::vector<double> sobel(const U8* p, Shape shape) {
    return gradient(p,shape,EdgeFilter::sobel);
}

// Only the contiguous pixel count matters to these kernels. Keep their SIMD,
// partitioning, reduction order and parameter validation in the original API.
template<class T> void rgb2gray_into(const T* p, T* out, Shape shape) {
    rgb2gray_into(p,out,1,checked_io(p,out,shape,3));
}
void rgb2gray_into(const U8* p, double* out, Shape shape) {
    rgb2gray_into(p,out,1,checked_io(p,out,shape,3));
}
template<class T> std::vector<T> rgb2gray(const T* p, Shape shape) {
    return rgb2gray(p,1,checked_input(p,shape,3));
}
std::vector<double> rgb2gray(const U8* p, Shape shape) {
    return rgb2gray(p,1,checked_input(p,shape,3));
}
template<class T> void gray2rgb_into(const T* p, T* out, Shape shape) {
    gray2rgb_into(p,out,1,checked_io(p,out,shape,1,3));
}
template<class T> void invert_into(const T* p, T* out, Shape shape, bool signed_float) {
    invert_into(p,out,1,checked_io(p,out,shape),signed_float);
}
template<class T> double threshold_mean(const T* p, Shape shape) {
    return threshold_mean(p,1,checked_input(p,shape));
}
template<class T> void exposure_into(const T* p, T* out, Shape shape,
                                     ExposureTransform transform, double parameter, double gain, bool inverse) {
    exposure_into(p,out,1,checked_io(p,out,shape),transform,parameter,gain,inverse);
}
template<class T> std::pair<double,double> intensity_bounds(const T* p, Shape shape) {
    return intensity_bounds(p,1,checked_input(p,shape));
}
template<class Input, class Output> void rescale_into(const Input* p, Output* out, Shape shape,
                                                      double imin, double imax, double omin, double omax) {
    rescale_into(p,out,1,checked_io(p,out,shape),imin,imax,omin,omax);
}
std::array<std::uint64_t,256> histogram_u8(const U8* p, Shape shape) {
    return histogram_u8(p,1,checked_input(p,shape));
}
void equalize_hist_into(const U8* p, double* out, Shape shape) {
    equalize_hist_into(p,out,1,checked_io(p,out,shape));
}
U8 threshold_otsu(const U8* p, Shape shape, bool* constant) {
    const auto n = detail::image_pixels(shape);
    if (constant) detail::check_image_buffers(p,n,alignof(U8),constant,sizeof(bool),alignof(bool));
    else detail::check_image_buffer(p,n,alignof(U8));
    return threshold_otsu(p,1,n,constant);
}

#define SLIMCV_INSTANTIATE_SPATIAL(T) \
    template void rgb2gray_into(const T*,T*,Shape); \
    template void gaussian_into(const T*,T*,Shape,double,Border,double); \
    template void gradient_into(const T*,T*,Shape,EdgeFilter,int); \
    template void sobel_into(const T*,T*,Shape); \
    template std::vector<T> rgb2gray(const T*,Shape); \
    template std::vector<T> gaussian(const T*,Shape,double,Border,double); \
    template std::vector<T> gradient(const T*,Shape,EdgeFilter,int); \
    template std::vector<T> sobel(const T*,Shape);
SLIMCV_INSTANTIATE_SPATIAL(float)
SLIMCV_INSTANTIATE_SPATIAL(double)
#undef SLIMCV_INSTANTIATE_SPATIAL

#define SLIMCV_INSTANTIATE_POINTWISE(T) \
    template void gray2rgb_into(const T*,T*,Shape); \
    template void invert_into(const T*,T*,Shape,bool); \
    template double threshold_mean(const T*,Shape); \
    template void exposure_into(const T*,T*,Shape,ExposureTransform,double,double,bool); \
    template std::pair<double,double> intensity_bounds(const T*,Shape); \
    template void rescale_into(const T*,T*,Shape,double,double,double,double);
SLIMCV_INSTANTIATE_POINTWISE(float)
SLIMCV_INSTANTIATE_POINTWISE(double)
SLIMCV_INSTANTIATE_POINTWISE(U8)
#undef SLIMCV_INSTANTIATE_POINTWISE
template void rescale_into(const U8*,double*,Shape,double,double,double,double);
} // namespace slimcv
