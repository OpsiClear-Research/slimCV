#include "bind_numpy.hpp"
#include "bind_core_internal.hpp"
#include "slimcv/clahe.hpp"
#include "slimcv/gabor.hpp"
#include <complex>
#include "slimcv/integrate.hpp"
#include "slimcv/downscale.hpp"
#include "slimcv/contrast.hpp"
#include "slimcv/label_color.hpp"
#include "slimcv/histogram_matching.hpp"
#include "slimcv/rank_order.hpp"
#include "slimcv/hysteresis.hpp"
#include "slimcv/sparse.hpp"
#include "slimcv/median.hpp"
#include <numpy/ufuncobject.h>
#include "slimcv/integral.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/adaptive.hpp"
#include "slimcv/farid.hpp"
#include "slimcv/small_edge.hpp"
#include "slimcv/alpha.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include "slimcv/local_threshold.hpp"
#include "slimcv/threshold.hpp"
#include "slimcv/image.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/color.hpp"
#include "slimcv/perceptual.hpp"
#include "slimcv/stain.hpp"
#include "slimcv/distance.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <string>
#include <type_traits>
#include <memory>
#include <vector>
#include "bind_pixel_type.hpp"

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
using slimcv::bindings::dtype_matches;
using slimcv::bindings::pixel_type;

namespace {
struct NumpyDistanceMath {
    struct Loop {PyUFuncGenericFunction function;void* data;};
    nb::object power_owner,hypot_owner,angle_owner;
    Loop powers[2],hypots[2],angles[2];
    static Loop select(const nb::object& object,int type) {
        if(!PyObject_TypeCheck(object.ptr(),&PyUFunc_Type))throw std::runtime_error("numeric math ufunc required");
        const auto* u=reinterpret_cast<PyUFuncObject*>(object.ptr());
        if(u->nargs==3)for(int i=0;i<u->ntypes;++i)
            if(u->types[3*i]==type && u->types[3*i+1]==type && u->types[3*i+2]==type)
                return {u->functions[i],u->data ? u->data[i] : nullptr};
        throw std::runtime_error("native floating math loop unavailable");
    }
    NumpyDistanceMath():power_owner(nb::module_::import_("numpy").attr("power")),hypot_owner(nb::module_::import_("numpy").attr("hypot")),angle_owner(nb::module_::import_("numpy").attr("arctan2")),
        powers{select(power_owner,NPY_DOUBLE),select(power_owner,NPY_FLOAT)},
        hypots{select(hypot_owner,NPY_DOUBLE),select(hypot_owner,NPY_FLOAT)},
        angles{select(angle_owner,NPY_DOUBLE),select(angle_owner,NPY_FLOAT)} {}
    template<class T> static double run(const Loop& loop,double a,double b,std::ptrdiff_t first_step=sizeof(T),std::ptrdiff_t second_step=sizeof(T)) {
        // NumPy1's conservative overlap test treats adjacent scalar buffers
        // as overlapping and silently selects libm instead of SIMD/SVML.
        // Keep each scalar on a distinct cache line to retain its array path.
        alignas(64) T first=T(a);
        alignas(64) T second=T(b);
        alignas(64) T result;
        char* args[]={reinterpret_cast<char*>(&first),reinterpret_cast<char*>(&second),reinterpret_cast<char*>(&result)};
        const npy_intp count=1,steps[]={first_step,second_step,sizeof(T)};
        // Builtin fff/ddd loops use no Python API and retain NumPy's selected
        // native math provider, including masked SVML tails, without the GIL.
        loop.function(args,&count,steps,loop.data);
        return double(result);
    }
    static double power(double a,double b,bool single,void* data) {
        const auto& loop=static_cast<NumpyDistanceMath*>(data)->powers[int(single)];
        return single ? run<float>(loop,a,b) : run<double>(loop,a,b);
    }
    static double hypot(double a,double b,bool single,void* data) {
        const auto& loop=static_cast<NumpyDistanceMath*>(data)->hypots[int(single)];
        return single ? run<float>(loop,a,b) : run<double>(loop,a,b);
    }
};
struct RawRows {
    std::size_t rows=0,columns=1;
    std::ptrdiff_t image_step=0,alpha_step=0;
    std::vector<std::ptrdiff_t> image,alpha;
};
RawRows raw_rows(const slimcv::bindings::array& a,const slimcv::bindings::array* b,int dimensions) {
    RawRows result;std::size_t count=1;
    for(int axis=0;axis<dimensions;++axis)count*=std::size_t(a.shape(axis));
    if(!count)return result;
    int axis=dimensions-1;
    while(axis>=0 && a.shape(axis)==1)--axis;
    if(axis<0) {result.rows=1;result.image={0};if(b)result.alpha={0};return result;}
    result.columns=std::size_t(a.shape(axis));result.image_step=a.strides(axis);result.alpha_step=b ? b->strides(axis) : 0;
    int prefix=axis;
    for(int outer=axis-1;outer>=0;--outer) {
        const auto span=std::ptrdiff_t(result.columns),step=a.strides(outer),other=b ? b->strides(outer) : 0;
        if(a.shape(outer)>1 && (step%span || step/span!=result.image_step || other%span || other/span!=result.alpha_step))break;
        result.columns*=std::size_t(a.shape(outer));prefix=outer;
    }
    result.rows=count/result.columns;result.image.resize(result.rows);if(b)result.alpha.resize(result.rows);
    for(std::size_t row=0;row<result.rows;++row) {
        auto remainder=row;std::ptrdiff_t first=0,second=0;
        for(int outer=prefix-1;outer>=0;--outer) {
            const auto dim=std::size_t(a.shape(outer)),index=remainder%dim;remainder/=dim;
            first+=std::ptrdiff_t(index)*a.strides(outer);if(b)second+=std::ptrdiff_t(index)*b->strides(outer);
        }
        result.image[row]=first;if(b)result.alpha[row]=second;
    }
    return result;
}
std::uint64_t raw_component(const unsigned char* p,std::size_t bytes,bool swap) {
    std::uint64_t result=0;
    if(bytes==2) {std::uint16_t value;std::memcpy(&value,p,2);result=value;}
    else if(bytes==4) {std::uint32_t value;std::memcpy(&value,p,4);result=value;}
    else std::memcpy(&result,p,8);
    if(swap) {
        auto value=result;result=0;
        for(std::size_t i=0;i<bytes;++i) {result=(result<<8)|(value&255);value>>=8;}
    }
    return result;
}
unsigned alpha_array_flags(const slimcv::bindings::array& a) {
    const char kind=a.dtype().kind();
    if(kind!='f' && kind!='c' && kind!='m' && kind!='M')return 0;
    const auto bytes=std::size_t(a.itemsize())/(kind=='c' ? 2 : 1);
    if(bytes!=2 && bytes!=4 && bytes!=8)return 4;
    const bool swap=!bindings::is_native_byteorder(a.dtype());
    const auto layout=raw_rows(a,nullptr,int(a.ndim()));
    const auto* data=static_cast<const unsigned char*>(a.data());unsigned flags=0;
    nb::gil_scoped_release release;
    for(std::size_t row=0;row<layout.rows;++row)for(std::size_t col=0;col<layout.columns;++col) {
        const auto* pixel=data+layout.image[row]+std::ptrdiff_t(col)*layout.image_step;
        for(int component=0;component<(kind=='c' ? 2 : 1);++component) {
            const auto bits=raw_component(pixel+std::size_t(component)*bytes,bytes,swap);
            if(kind=='m' || kind=='M') {if(bits==0x8000000000000000ULL)flags|=1;continue;}
            const std::uint64_t exponent=bytes==2 ? 0x7c00ULL : bytes==4 ? 0x7f800000ULL : 0x7ff0000000000000ULL;
            const std::uint64_t mantissa=bytes==2 ? 0x3ffULL : bytes==4 ? 0x7fffffULL : 0xfffffffffffffULL;
            const std::uint64_t quiet=bytes==2 ? 0x200ULL : bytes==4 ? 0x400000ULL : 0x8000000000000ULL;
            if((bits&exponent)==exponent && (bits&mantissa)) {flags|=1;if(!(bits&quiet))flags|=2;}
        }
    }
    return flags;
}

bool linear_color_view(const slimcv::bindings::array& a, std::ptrdiff_t& pixel_stride, std::ptrdiff_t& channel_stride) {
    if (!a.size()) return false;
    const auto bytes = a.itemsize();
    if (reinterpret_cast<std::uintptr_t>(a.data()) % static_cast<std::size_t>(bytes)) return false;
    Py_ssize_t step = 3*bytes, span = 1;
    bool found = false;
    for (int axis = static_cast<int>(a.ndim())-2; axis >= 0; --axis) {
        if (a.shape(axis) <= 1) continue;
        if (!found) { step = a.strides(axis); found = true; }
        else if (a.strides(axis)%span != 0 || a.strides(axis)/span != step) return false;
        span *= a.shape(axis); // NumPy's element count bounds this product.
    }
    const auto channels = a.strides(a.ndim()-1);
    if (step%bytes || channels%bytes) return false;
    pixel_stride = static_cast<std::ptrdiff_t>(step/bytes);
    channel_stride = static_cast<std::ptrdiff_t>(channels/bytes);
    return true;
}
bool matches_linear_color_layout(const slimcv::bindings::array& array, std::ptrdiff_t pixels, std::ptrdiff_t channels) {
    std::ptrdiff_t actual_pixels, actual_channels;
    return linear_color_view(array, actual_pixels, actual_channels) &&
           actual_pixels == pixels && actual_channels == channels;
}
bool is_element_aligned(const slimcv::bindings::array& a) {
    const auto bytes=a.itemsize();
    if(reinterpret_cast<std::uintptr_t>(a.data())%std::size_t(bytes)!=0)return false;
    for(int axis=0;axis<a.ndim();++axis)if(a.strides(axis)%bytes!=0)return false;
    return true;
}
slimcv::bindings::array aligned_distance_view(slimcv::bindings::array a) {
    return is_element_aligned(a) ? a : bindings::copy_array(a);
}
bool linear_histogram_input(const slimcv::bindings::array& a,bool multichannel,std::ptrdiff_t& pixels,std::ptrdiff_t& channels) {
    pixels=channels=0;
    if(!a.size())return true;
    const auto bytes=a.itemsize();
    if(reinterpret_cast<std::uintptr_t>(a.data())%std::size_t(bytes))return false;
    Py_ssize_t span=1,step=0;bool found=false;
    for(int axis=int(a.ndim())-(multichannel ? 2 : 1);axis>=0;--axis) {
        if(a.shape(axis)<=1)continue;
        const auto stride=a.strides(axis);
        if(stride%bytes)return false;
        if(!found){step=stride;found=true;}
        else if(stride%span || stride/span!=step)return false;
        span*=a.shape(axis);
    }
    pixels=found ? step/bytes : 0;
    if(multichannel && a.shape(a.ndim()-1)>1) {
        const auto stride=a.strides(a.ndim()-1);
        if(stride%bytes)return false;
        channels=stride/bytes;
    }
    return true;
}
struct DistanceRowLayout {
    std::size_t columns=1;
    std::ptrdiff_t ap=3,ac=1,bp=3,bc=1;
    std::vector<std::ptrdiff_t> first,second;
};
DistanceRowLayout distance_rows(const slimcv::bindings::array& a,const slimcv::bindings::array& b) {
    DistanceRowLayout result;
    const auto ab=a.itemsize(),bb=b.itemsize();
    result.ac=a.strides(a.ndim()-1)/ab;result.bc=b.strides(b.ndim()-1)/bb;
    int axis=int(a.ndim())-2;
    while(axis>=0 && a.shape(axis)==1) --axis;
    if(axis<0) {result.first={0};result.second={0};return result;}
    result.columns=std::size_t(a.shape(axis));
    result.ap=a.strides(axis)/ab;result.bp=b.strides(axis)/bb;
    int prefix=axis;
    for(int outer=axis-1;outer>=0;--outer) {
        const auto span=std::ptrdiff_t(result.columns);
        const auto astep=a.strides(outer)/ab,bstep=b.strides(outer)/bb;
        if(a.shape(outer)>1 && (astep%span || bstep%span || astep/span!=result.ap || bstep/span!=result.bp)) break;
        result.columns*=std::size_t(a.shape(outer));prefix=outer;
    }
    const auto rows=std::size_t(a.size()/3)/result.columns;
    result.first.resize(rows);result.second.resize(rows);
    for(std::size_t row=0;row<rows;++row) {
        auto remainder=row;
        std::ptrdiff_t first=0,second=0;
        for(int outer=prefix-1;outer>=0;--outer) {
            const auto dim=std::size_t(a.shape(outer)),index=remainder%dim;remainder/=dim;
            first+=std::ptrdiff_t(index)*(a.strides(outer)/ab);
            second+=std::ptrdiff_t(index)*(b.strides(outer)/bb);
        }
        result.first[row]=first;result.second[row]=second;
    }
    return result;
}
constexpr const char* real_dtype_error = "supported dtypes are uint8, float32, and float64";

template<bool promote_uint8, class F>
bindings::array execute_real_kernel(const bindings::array& image, int typenum, bool flat,
                                    const F& function, const char* error = real_dtype_error) {
    using Output = std::conditional_t<promote_uint8, double, std::uint8_t>;
    return bindings::execute_real(image, typenum, promote_uint8, flat, {
        bindings::erase_execute_kernel<std::uint8_t, Output, F>(),
        bindings::erase_execute_kernel<float, float, F>(),
        bindings::erase_execute_kernel<double, double, F>()
    }, std::addressof(function), error);
}

using InputBytes = std::span<const std::byte>;
using OutputBytes = std::span<std::byte>;
using UnaryKernel = void (*)(InputBytes, OutputBytes, const void*);

bindings::array execute_validated_unary(const bindings::array& input, const bindings::ValidatedView& in_view,
                                        const bindings::dtype& dtype, const char* message,
                                        UnaryKernel kernel, const void* context) {
    auto output = bindings::empty_c_array(dtype, input.shape(), int(input.ndim()));
    const bindings::ValidatedView out_view(output, dtype, message, {.writeable = true});
    bindings::ValidatedView::with_gil_released<const std::byte, std::byte>(
        [=](InputBytes in, OutputBytes out) { kernel(in, out, context); }, in_view, out_view);
    return output;
}

template<class F>
bindings::array execute_validated_unary(const bindings::array& input, const bindings::ValidatedView& in_view,
                                        const bindings::dtype& dtype, const char* message, const F& function) {
    return execute_validated_unary(input, in_view, dtype, message,
        +[](InputBytes in, OutputBytes out, const void* context) {
            (*static_cast<const F*>(context))(in, out);
        }, std::addressof(function));
}

template<class Array>
Array require_aligned(Array input, const char* error) {
    if (!input) throw nb::type_error(error);
    if (!bindings::is_aligned(input)) input = bindings::copy_array(input);
    return input;
}

std::array<Py_ssize_t, bindings::numpy_max_rank> label_rgb_shape(const bindings::array& input) {
    const auto ndim = input.ndim();
    if (ndim >= bindings::numpy_max_rank) throw nb::value_error("ranks exceed maximum rank");
    std::array<Py_ssize_t, bindings::numpy_max_rank> shape{};
    std::copy_n(input.shape(), ndim, shape.begin());
    shape[ndim] = 3;
    return shape;
}

void check_storage_pair(const bindings::array& first, const bindings::array& second) {
    bindings::check_array_storage_with_buffers(first);
    bindings::check_array_storage_with_buffers(second);
}

std::vector<std::size_t> shape_of(const bindings::array& input) {
    if (!input.ndim()) return {};
    return {input.shape(), input.shape() + input.ndim()};
}

slimcv::HysteresisView hysteresis_view(const bindings::array& a) {
    bindings::check_array_storage_with_buffers(a);
    slimcv::HysteresisView result{a.data(),pixel_type(a.dtype()),{}};
    const auto bytes = a.itemsize();
    if (reinterpret_cast<std::uintptr_t>(a.data()) % std::size_t(bytes))
        throw nb::value_error("unaligned hysteresis buffer");
    for (Py_ssize_t axis = 0; axis < a.ndim(); ++axis) {
        if (a.strides(axis) % bytes) throw nb::value_error("unaligned hysteresis stride");
        result.strides.push_back(a.strides(axis) / bytes);
    }
    return result;
}

std::vector<std::size_t> hysteresis_shape(const bindings::array& a, const bindings::array& b) {
    if (a.ndim() != b.ndim()) throw nb::value_error("hysteresis broadcast ranks differ");
    if (!bindings::shapes_equal(a, b)) throw nb::value_error("hysteresis broadcast shapes differ");
    return shape_of(a);
}

bindings::array hysteresis_arithmetic(const bindings::array& a, const bindings::array& b, bool greater) {
    const auto shape = hysteresis_shape(a, b);
    auto av = hysteresis_view(a), bv = hysteresis_view(b);
    auto output = bindings::empty_c_array(greater ? bindings::dtype::of<bool>() : a.dtype(), a.shape(), int(a.ndim()));
    // NumPy allocation hooks can change the input before native code reads it.
    const auto recheck = [&](const bindings::array& input, slimcv::HysteresisView& view) {
        if (std::size_t(input.ndim()) != shape.size() ||
            !std::equal(shape.begin(), shape.end(), input.shape()) ||
            pixel_type(input.dtype()) != view.type)
            throw nb::value_error("hysteresis input changed during allocation");
        view = hysteresis_view(input);
    };
    recheck(a, av);
    recheck(b, bv);
    auto* data = output.mutable_data();
    {
        nb::gil_scoped_release release;
        if (greater) slimcv::hysteresis_greater_into(av, bv, static_cast<std::uint8_t*>(data), shape);
        else slimcv::hysteresis_minimum_into(av, bv, data, shape);
    }
    return output;
}

void check_distance_inputs(const bindings::array& first, const bindings::array& second) {
    check_storage_pair(first, second);
    if (first.ndim() < 1 || second.ndim() < 1 || first.shape(first.ndim() - 1) != 3 || second.shape(second.ndim() - 1) != 3)
        throw nb::value_error("distance inputs must have three channels");
    if (!bindings::shapes_equal(first, second))
        throw nb::value_error("distance inputs must have matching broadcasted shapes");
}

bindings::array allocate_distance_result(const bindings::array& first, const bindings::array& second,
                                         const bindings::dtype& dtype, const char* message) {
    const auto first_dtype = first.dtype(), second_dtype = second.dtype();
    const auto rank = first.ndim();
    auto out = bindings::empty_c_array(dtype, first.shape(), int(rank - 1));
    if (first.ndim() != rank || first.shape(rank - 1) != 3 ||
        !first.dtype().is(first_dtype) || !second.dtype().is(second_dtype) ||
        !bindings::shapes_equal(first, second) ||
        !std::equal(out.shape(), out.shape() + out.ndim(), first.shape()))
        throw nb::value_error(message);
    check_storage_pair(first, second);
    return out;
}

bindings::array convert_array(const bindings::array& image, const bindings::dtype& dtype,
                              slimcv::ConversionInfo& info) {
    bindings::check_array_storage_with_buffers(image);
    const auto in_dtype = image.dtype();
    const auto source_type = pixel_type(in_dtype), target_type = pixel_type(dtype);
    const bool physical_fortran = (image.flags() & bindings::array::f_style) &&
        !bindings::is_c_contiguous(image) && (target_type == slimcv::PixelType::boolean ||
        (source_type == slimcv::PixelType::uint16 && target_type == slimcv::PixelType::int16));
    auto input = physical_fortran ? image : bindings::array::ensure(image, bindings::array::c_style);
    if (!input) throw nb::type_error("unable to make input contiguous");
    if (!bindings::is_aligned(input))
        input = bindings::copy_array(input, physical_fortran ? bindings::ArrayOrder::fortran : bindings::ArrayOrder::c);
    const bindings::ValidatedView view(input, in_dtype, "convert input changed during allocation",
        {.match_strides=true, .match_data=true, .require_c_style=!physical_fortran});
    const int rank = int(view.ndim());
    auto output = physical_fortran ? bindings::empty_f_array(dtype, view.shape_data(), rank, true)
                                   : bindings::empty_c_array(dtype, view.shape_data(), rank);
    view.validate();
    const auto* source = input.data();
    auto* destination = output.mutable_data();
    const auto count = std::size_t(input.size());
    {
        nb::gil_scoped_release release;
        info = slimcv::convert_into(source, destination, count, source_type, target_type);
    }
    // Only scaled uint16 -> int16 changes from physical F order to C order.
    if (physical_fortran && target_type == slimcv::PixelType::int16 && !info.downcast_without_scaling)
        output = bindings::copy_array(output);
    return output;
}

} // namespace

void bind_core_cold(nb::module_& m) {
    using slimcv::bindings::check_array_storage;
    using slimcv::bindings::check_array_storage_with_buffers;
    using slimcv::bindings::spans_overlap;

    m.def("hysteresis_minimum", [](bindings::array a, bindings::array b) {
        return hysteresis_arithmetic(a, b, false);
    });
    m.def("hysteresis_greater", [](bindings::array a, bindings::array b) {
        return hysteresis_arithmetic(a, b, true);
    });
    m.def("hysteresis_connect",[](slimcv::bindings::array a,slimcv::bindings::array b){
        check_storage_pair(a, b);
        auto weak=slimcv::bindings::array::ensure(a,slimcv::bindings::array::c_style),strong=slimcv::bindings::array::ensure(b,slimcv::bindings::array::c_style);
        if(!weak || !strong || weak.dtype().kind()!='b' || weak.itemsize()!=1 ||
           strong.dtype().kind()!='b' || strong.itemsize()!=1)throw nb::type_error("boolean hysteresis masks required");
        const auto shape=hysteresis_shape(weak,strong);
        const auto boolean = slimcv::bindings::dtype::of<bool>();
        const bindings::ValidatedView weak_view(weak, boolean, "hysteresis input changed during allocation");
        const bindings::ValidatedView strong_view(strong, boolean, "hysteresis input changed during allocation");
        auto output = bindings::empty_c_array(boolean, weak.shape(), int(weak.ndim()));
        const bindings::ValidatedView out_view(output, boolean, "hysteresis output changed during allocation",
                                               {.writeable = true});
        bindings::ValidatedView::with_gil_released<const std::uint8_t, const std::uint8_t, std::uint8_t>(
            [&](auto weak_mask, auto strong_mask, auto out) {
                slimcv::hysteresis_connect_into(weak_mask.data(), strong_mask.data(), out.data(), shape);
            }, weak_view, strong_view, out_view);
        return output;});
    m.def("median_filter",[](slimcv::bindings::array image,slimcv::bindings::dtype dtype,const std::vector<std::size_t>& window,
        const std::vector<std::vector<std::size_t>>& coordinates,std::size_t rank,int border,double cval,
        std::int64_t integer_cval,bool nd_rank,bool fast_1d,bool zero_strides,bool source_cval){
        check_array_storage_with_buffers(image);
        if(!bindings::is_aligned_c(image))throw nb::type_error("aligned contiguous median storage required");
        const auto in_dtype=image.dtype();
        const auto source=pixel_type(in_dtype),target=pixel_type(dtype);
        const auto shape = shape_of(image);
        const bindings::ValidatedView in_view(image, in_dtype, "median input changed during allocation");
        bool unsupported_nan = false;
        auto output = execute_validated_unary(image, in_view, dtype, "median output changed during allocation",
            [&](InputBytes in, OutputBytes out) {
                unsupported_nan = slimcv::median_filter_into(in.data(), out.data(), source, target, shape,
                    window, coordinates, rank, slimcv::GaussianBorder(border), cval, integer_cval,
                    nd_rank, fast_1d, zero_strides, source_cval).unsupported_nan;
            });
        return nb::make_tuple(std::move(output), unsupported_nan);
    });
    m.def("correlate_sparse",[](slimcv::bindings::array image,const std::vector<std::size_t>& kernel,
        const std::vector<std::vector<std::size_t>>& coordinates,slimcv::bindings::array weights,int border,bool valid){
        check_storage_pair(image, weights);
        const auto in_dtype=image.dtype();
        const auto w_dtype=weights.dtype();
        const auto type=pixel_type(in_dtype);
        if(type!=slimcv::PixelType::float32 && type!=slimcv::PixelType::float64)throw nb::type_error("floating sparse input required");
        if(!dtype_matches(in_dtype,w_dtype) || weights.ndim()!=1 || std::size_t(weights.size())!=coordinates.size())throw nb::type_error("matching sparse weights required");
        if(!bindings::is_aligned_c(image) || !bindings::is_aligned_c(weights))throw nb::type_error("aligned contiguous sparse storage required");
        const auto shape = shape_of(image);
        if(shape.empty() || shape.size()>std::size_t(bindings::numpy_max_rank) || kernel.size()!=shape.size())throw nb::value_error("sparse rank mismatch");
        Py_ssize_t dimensions[bindings::numpy_max_rank]{};
        for(std::size_t d=0;d<shape.size();++d){if(!kernel[d] || (valid && kernel[d]>shape[d]+1))throw nb::value_error("invalid sparse kernel shape");dimensions[d]=valid ? Py_ssize_t(shape[d]+1-kernel[d]) : Py_ssize_t(shape[d]);}
        const bindings::ValidatedView in_view(image,in_dtype,"sparse input changed during allocation");
        const bindings::ValidatedView w_view(weights,w_dtype,"sparse weights changed during allocation");
        auto output=bindings::empty_c_array(in_dtype,dimensions,int(shape.size()));
        const bindings::ValidatedView out_view(output,in_dtype,"sparse output changed during allocation",{.writeable=true});
        auto flags=bindings::ValidatedView::with_gil_released<const std::byte,const std::byte,std::byte>(
            [&](auto in,auto w,auto out){
                return slimcv::correlate_sparse_into(in.data(),out.data(),type,shape,kernel,coordinates,w.data(),slimcv::GaussianBorder(border),valid);
            },in_view,w_view,out_view);
        return nb::make_tuple(std::move(output),flags);
    });
    m.def("rank_order",[](slimcv::bindings::array image,slimcv::bindings::array original)->nb::object {
        check_storage_pair(image, original);
        if(bindings::has_object(original.dtype()))
            throw nb::type_error("rank order values require a dtype without Python references");
        auto input=slimcv::bindings::array::ensure(image,slimcv::bindings::array::c_style);
        if(!input)throw nb::value_error("unable to ensure contiguous rank_order input");
        if(!bindings::is_aligned(input))input=bindings::copy_array(input);
        auto source=slimcv::bindings::array::ensure(original,slimcv::bindings::array::c_style);
        if(!source || input.size()!=source.size())throw nb::value_error("matching rank input storage required");
        const auto count=std::size_t(input.size());const auto in_dtype=input.dtype();const auto type=pixel_type(in_dtype);
        const bindings::ValidatedView input_view(input,in_dtype,"rank order input changed during allocation");
        const bindings::ValidatedView source_view(source,source.dtype(),"rank order source changed during allocation",
            {.require_aligned=false,.require_native=false});
        const auto rank_type=count<=255 ? slimcv::PixelType::uint8 : count<=65535 ? slimcv::PixelType::uint16 : count<=UINT64_C(4294967295) ? slimcv::PixelType::uint32 : slimcv::PixelType::uint64;
        const auto dtype=count<=255 ? slimcv::bindings::dtype::of<std::uint8_t>() : count<=65535 ? slimcv::bindings::dtype::of<std::uint16_t>() : count<=UINT64_C(4294967295) ? slimcv::bindings::dtype::of<std::uint32_t>() : slimcv::bindings::dtype::of<std::uint64_t>();
        auto labels=bindings::empty_c_array(dtype,source.shape(),int(source.ndim()));
        input_view.validate();
        std::vector<std::size_t> representatives;bool ok;
        const auto* input_data=input_view.data();
        auto* label_data=labels.mutable_data();
        {nb::gil_scoped_release release;ok=slimcv::rank_order_into(input_data,count,type,label_data,rank_type,representatives);}
        if(!ok)return nb::none();
        const Py_ssize_t rep_count=Py_ssize_t(representatives.size());
        auto values=bindings::empty_c_array(source_view.dtype(),&rep_count,1);
        source_view.validate();
        const auto bytes=std::size_t(source_view.itemsize());
        const auto* source_data=static_cast<const unsigned char*>(source_view.data());
        auto* values_data=static_cast<unsigned char*>(values.mutable_data());
        {nb::gil_scoped_release release;for(std::size_t i=0;i<representatives.size();++i)std::memcpy(values_data+i*bytes,source_data+representatives[i]*bytes,bytes);}
        return nb::make_tuple(std::move(labels),std::move(values));
    });
    m.def("match_histograms",[](slimcv::bindings::array first,slimcv::bindings::array reference,slimcv::bindings::dtype output_dtype,
        bool multichannel,bool unsigned_source,bool half_round) {
        check_storage_pair(first, reference);
        if(multichannel && (!first.ndim() || !reference.ndim()))
            throw nb::value_error("histogram-matching channel axis requires non-scalar inputs");
        const auto channels=multichannel ? std::size_t(first.shape(first.ndim()-1)) : 1;
        if(multichannel && (!reference.ndim() || std::size_t(reference.shape(reference.ndim()-1))!=channels))
            throw nb::value_error("histogram-matching channel counts must match");
        slimcv::HistogramMatchingStrides strides{};
        auto prepare=[&](slimcv::bindings::array a,std::ptrdiff_t& pixels,std::ptrdiff_t& component) {
            if(!linear_histogram_input(a,multichannel,pixels,component)) {
                a=bindings::copy_array(a);
                linear_histogram_input(a,multichannel,pixels,component);
            }
            return a;
        };
        first=prepare(first,strides.source_pixels,strides.source_channels);
        reference=prepare(reference,strides.reference_pixels,strides.reference_channels);
        const auto first_dtype=first.dtype(),ref_dtype=reference.dtype();
        const auto first_size=first.size(),ref_size=reference.size();
        const auto st=pixel_type(first_dtype),rt=pixel_type(ref_dtype),
            ot=pixel_type(bindings::is_native_byteorder(output_dtype) ? output_dtype
                : slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(output_dtype))));
        auto out=bindings::empty_c_array(output_dtype,first.shape(),int(first.ndim()));
        bindings::revalidate_array(first,first_dtype,out.shape(),out.ndim(),false,false,false,true,"histogram input changed during allocation");
        if(first.size()!=first_size || reference.size()!=ref_size || !reference.dtype().is(ref_dtype))
            throw nb::value_error("histogram input changed during allocation");
        check_array_storage_with_buffers(reference);
        std::ptrdiff_t check_px=0,check_ch=0;
        if(!linear_histogram_input(first,multichannel,check_px,check_ch) || check_px!=strides.source_pixels || check_ch!=strides.source_channels ||
           !linear_histogram_input(reference,multichannel,check_px,check_ch) || check_px!=strides.reference_pixels || check_ch!=strides.reference_channels)
            throw nb::value_error("histogram input layout changed during allocation");
        std::vector<unsigned> flags(channels,0);
        const bool swap=!bindings::is_native_byteorder(output_dtype);
        const auto* first_ptr=first.data();const auto* ref_ptr=reference.data();auto* out_ptr=out.mutable_data();
        {nb::gil_scoped_release release;
         slimcv::match_histograms_strided_into(first_ptr,ref_ptr,out_ptr,
            channels ? std::size_t(first_size)/channels : 0,channels ? std::size_t(ref_size)/channels : 0,
            channels,st,rt,ot,strides,unsigned_source,half_round,swap,flags.data());}
        return nb::make_tuple(std::move(out),flags);
    });
    m.def("label_ranks",[](slimcv::bindings::array labels,std::uint64_t background,bool overlay)->nb::object {
        auto input=bindings::prepare_aligned_c_array(labels,true,"unable to make labels contiguous");
        const auto in_dtype=input.dtype();
        const auto native=bindings::is_native_byteorder(in_dtype) ? in_dtype
            : slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(in_dtype)));
        const auto type=pixel_type(native);
        const bool swap=!bindings::is_native_byteorder(in_dtype);
        const bindings::ValidatedView in_view(input,in_dtype,"label input changed during allocation",{.require_native=false});
        auto ranks=bindings::empty_c_array<std::uint64_t>(input.shape(),int(input.ndim()));
        const bindings::ValidatedView rank_view(ranks,slimcv::bindings::dtype::of<std::uint64_t>(),"label ranks changed during allocation",{.writeable=true});
        const auto count=std::size_t(input.size());
        slimcv::LabelSummary info;
        const bool ok=bindings::ValidatedView::with_gil_released<const std::byte,std::uint64_t>(
            [&](auto in,auto rank_span){
                return slimcv::label_ranks(in.data(),count,type,swap,background,overlay,rank_span.data(),info);
            },in_view,rank_view);
        if(!ok)return nb::none();
        return nb::make_tuple(std::move(ranks),info.regions,info.background,info.has_background);
    });
    m.def("label_image_valid",[](slimcv::bindings::array image,bool overlay) {
        auto input=bindings::prepare_aligned_c_array(image,true,"unable to make label image contiguous");
        const auto type=pixel_type(input.dtype());
        const auto* in_ptr=input.data();const auto count=std::size_t(input.size());
        nb::gil_scoped_release release;return slimcv::label_image_valid(in_ptr,count,type,overlay);
    });
    m.def("label_saturation",[](slimcv::bindings::array hsv,double value) {
        auto input=bindings::prepare_aligned_c_array(hsv,true,"unable to make HSV array contiguous");
        const auto type=pixel_type(input.dtype());
        if(input.size()%3)throw nb::value_error("three HSV channels required");
        if (!input.writeable()) throw nb::value_error("HSV output is read-only");
        auto* data = input.mutable_data();
        const auto count = std::size_t(input.size()/3);
        {nb::gil_scoped_release release;slimcv::label_saturation(data,count,type,value);}
        return input;
    });
    m.def("label_overlay",[](slimcv::bindings::array ranks_raw,nb::object image,
        slimcv::bindings::array palette_raw,bool rgb,double alpha,double image_bg,double beta,
        bool remove,std::uint64_t background,slimcv::bindings::dtype dtype) {
        auto ranks=bindings::prepare_aligned_typed_c_array<std::uint64_t,slimcv::bindings::array::c_style>(ranks_raw,true,"contiguous uint64 ranks required");
        auto palette=bindings::prepare_aligned_typed_c_array<double>(palette_raw,true,"float64 RGB palette required");
        if(palette.ndim()!=2 || palette.shape(1)!=3 || palette.shape(0)<2)throw nb::value_error("RGB palette required");
        slimcv::bindings::array input;auto type=slimcv::PixelType::float64;slimcv::bindings::dtype input_dtype;
        if(!image.is_none()) {
            input=bindings::prepare_aligned_c_array(image,true,"array storage required");
            input_dtype=input.dtype();
            type=pixel_type(input_dtype);
            if(input.size()!=ranks.size()*(rgb ? 3 : 1))throw nb::value_error("matching underlay storage required");
        }
        const auto shape = label_rgb_shape(ranks);
        const auto out_type=pixel_type(dtype);
        if(out_type!=slimcv::PixelType::float32 && out_type!=slimcv::PixelType::float64)
            throw nb::type_error("label overlay requires float32 or float64 output");
        const bindings::ValidatedView ranks_view(ranks,slimcv::bindings::dtype::of<std::uint64_t>(),"label overlay ranks changed during allocation");
        const bindings::ValidatedView palette_view(palette,slimcv::bindings::dtype::of<double>(),"label overlay palette changed during allocation");
        std::optional<bindings::ValidatedView> in_view;
        if(!image.is_none())in_view.emplace(input,input_dtype,"label overlay underlay changed during allocation");
        auto output=bindings::empty_c_array(dtype,shape.data(),int(ranks.ndim()+1));
        ranks_view.validate();
        palette_view.validate();
        const void* data=nullptr;
        if(in_view) {
            in_view->validate();
            data=in_view->data();
        }
        const bool single=out_type==slimcv::PixelType::float32;
        const auto* rank_data=static_cast<const std::uint64_t*>(ranks_view.data());
        const auto* palette_data=static_cast<const double*>(palette_view.data());
        const auto rank_count=std::size_t(ranks_view.size()),palette_count=std::size_t(palette.shape(0));
        auto* output_data=output.mutable_data();
        {nb::gil_scoped_release release;slimcv::label_overlay(rank_data,rank_count,data,type,rgb,palette_data,palette_count,alpha,image_bg,beta,remove,background,output_data,single);}
        return output;
    });
    m.def("label_average",[](slimcv::bindings::array ranks_raw,std::size_t regions,slimcv::bindings::array image,
        bool rgb,slimcv::bindings::array background,bool has_background,std::size_t reduction_block) {
        auto ranks=bindings::prepare_aligned_typed_c_array<std::uint64_t,slimcv::bindings::array::c_style>(ranks_raw,true,"contiguous uint64 ranks required");
        auto input=bindings::prepare_aligned_c_array(image,true,"unable to make image contiguous");
        auto bg=bindings::prepare_aligned_c_array(background,true,"unable to make background contiguous");
        const auto input_dtype=input.dtype(),bg_dtype=bg.dtype();
        const auto type=pixel_type(input_dtype);
        if(input.size()!=ranks.size()*(rgb ? 3 : 1) || bg.size()!=3 || pixel_type(bg_dtype)!=type)throw nb::value_error("matching average storage required");
        const auto shape = label_rgb_shape(ranks);
        const bindings::ValidatedView ranks_view(ranks,slimcv::bindings::dtype::of<std::uint64_t>(),"label average ranks changed during allocation");
        const bindings::ValidatedView in_view(input,input_dtype,"label average image changed during allocation");
        const bindings::ValidatedView bg_view(bg,bg_dtype,"label average background changed during allocation");
        auto output=bindings::empty_c_array(input_dtype,shape.data(),int(ranks.ndim()+1));
        ranks_view.validate();
        in_view.validate();
        bg_view.validate();
        const auto* rank_ptr=static_cast<const std::uint64_t*>(ranks_view.data());
        const auto* in_ptr=in_view.data();const auto* bg_ptr=bg_view.data();auto* out_ptr=output.mutable_data();
        const auto rank_count=std::size_t(ranks_view.size());
        {nb::gil_scoped_release release;slimcv::label_average(rank_ptr,rank_count,regions,in_ptr,type,rgb,bg_ptr,has_background,out_ptr,reduction_block);}
        return output;
    });
    m.def("contrast",[](slimcv::bindings::array image,nb::object ranks) -> nb::object {
        check_array_storage_with_buffers(image);
        slimcv::ContrastView view;view.data=image.data();
        const auto descriptor=image.dtype();view.half=descriptor.kind()=='f' && descriptor.itemsize()==2;
        view.swap=!bindings::is_native_byteorder(descriptor);
        const auto native_descriptor=view.swap ? slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(descriptor))) : descriptor;
        view.type=view.half ? slimcv::PixelType::uint16 : pixel_type(native_descriptor);
        for(Py_ssize_t axis=0;axis<image.ndim();++axis) {
            view.shape.push_back(std::size_t(image.shape(axis)));view.strides.push_back(image.strides(axis));
        }
        if(ranks.is_none()) {
            bool constant;
            {nb::gil_scoped_release release;constant=slimcv::contrast_boolean_constant(view);}
            return nb::bool_(constant);
        }
        const auto positions=nb::cast<std::array<double,2>>(ranks);std::array<double,2> output;
        bool supported;
        {nb::gil_scoped_release release;supported=slimcv::contrast_percentiles(view,positions,output);}
        return supported ? nb::cast(output) : nb::none();
    });
    m.def("downscale_local_mean",[](slimcv::bindings::array image,slimcv::bindings::array result,
        const std::vector<std::size_t>& factors,nb::object constant) {
        slimcv::bindings::array constant_storage;
        if(!constant.is_none())constant_storage=slimcv::bindings::cast_array(constant);
        slimcv::LocalMeanView view;
        const auto descriptor=image.dtype();view.half=descriptor.kind()=='f' && descriptor.itemsize()==2;
        view.swap=!bindings::is_native_byteorder(descriptor);
        view.type=view.half ? slimcv::PixelType::uint16 : pixel_type(descriptor,false);
        if(result.ndim()!=image.ndim() || factors.size()!=std::size_t(image.ndim()) || !result.writeable())
            throw nb::value_error("invalid local-mean output dimensions");
        const auto output_descriptor=result.dtype();
        const bool valid_output=view.half ? output_descriptor.kind()=='f' && output_descriptor.itemsize()==2
            : pixel_type(output_descriptor)==(view.type==slimcv::PixelType::float32 ? slimcv::PixelType::float32 : slimcv::PixelType::float64);
        if(!valid_output || !bindings::is_native_byteorder(output_descriptor))
            throw nb::type_error("native local-mean output dtype required");
        std::vector<std::size_t> output_strides;
        for(Py_ssize_t axis=0;axis<image.ndim();++axis) {
            const auto length=std::size_t(image.shape(axis)),factor=factors[std::size_t(axis)];
            if(!factor || std::size_t(result.shape(axis))!=(length ? (length-1)/factor+1 : 0))
                throw nb::value_error("invalid local-mean output shape");
            view.shape.push_back(length);view.strides.push_back(image.strides(axis));
            if(result.strides(axis)<0)throw nb::value_error("positive local-mean output strides required");
            output_strides.push_back(std::size_t(result.strides(axis)));
        }
        check_storage_pair(image, result);
        if(spans_overlap(image,result))throw nb::value_error("local-mean output overlaps input");
        const void* constant_data=nullptr;
        if(!constant.is_none()) {
            if(constant_storage.size()!=1 || !dtype_matches(constant_storage.dtype(),descriptor))
                throw nb::type_error("one input-storage padding constant required");
            check_array_storage_with_buffers(constant_storage);
            if(spans_overlap(constant_storage,result))
                throw nb::value_error("local-mean output overlaps padding constant");
            constant_data=constant_storage.data();
        }
        view.data=image.data();
        auto* output_data=result.mutable_data();
        nb::gil_scoped_release release;
        return slimcv::downscale_local_mean_into(view,factors,constant_data,output_data,output_strides);
    });
    const auto distance_math=std::make_shared<NumpyDistanceMath>();
    m.def("distance_metric",[distance_math](slimcv::bindings::array first,slimcv::bindings::array second,int operation,std::array<double,5> parameters,
        bool wide_trig,bool promoted_cmc,bool legacy94,unsigned scalar_parameter_mask,bool legacy_ciede2000,bool svml_angles,bool runtime_math) -> slimcv::bindings::array {
        check_distance_inputs(first, second);
        const auto at=pixel_type(first.dtype()),bt=pixel_type(second.dtype());
        if(legacy94 && (operation!=0 || first.ndim()!=1 || at!=slimcv::PixelType::float32 || bt!=at))
            throw nb::value_error("legacy CIE94 requires two scalar float32 colors");
        auto angle_step=[](const slimcv::bindings::array& a) {
            // Upstream unrolls scalar colors with a zero-stride new axis.
            // A one-dimensional channel view retains its signed stride even
            // at length one; dropping that singleton can change atan2 dispatch.
            if(a.ndim()==1)return std::ptrdiff_t(0);
            if(a.ndim()==2)return std::ptrdiff_t(a.strides(0));
            std::ptrdiff_t step=a.itemsize();
            for(int axis=int(a.ndim())-2;axis>=0;--axis)if(a.shape(axis)>1) {step=a.strides(axis);break;}
            return step;
        };
        const auto first_angle_step=angle_step(first),second_angle_step=angle_step(second);
        auto prepare=[](slimcv::bindings::array a,std::ptrdiff_t& pixels,std::ptrdiff_t& channels) {
            if(a.size() && !linear_color_view(a,pixels,channels)) {a=bindings::copy_array(a);pixels=3;channels=1;}
            return a;
        };
        std::ptrdiff_t ap=3,ac=1,bp=3,bc=1;
        first=prepare(first,ap,ac);second=prepare(second,bp,bc);
        const auto dtype=at==slimcv::PixelType::float32 && bt==slimcv::PixelType::float32 && !promoted_cmc && !legacy94 ?
            slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        auto out = allocate_distance_result(first, second, dtype, "distance input changed during allocation");
        if(!out.size())return out;
        if(!matches_linear_color_layout(first,ap,ac) || !matches_linear_color_layout(second,bp,bc))
            throw nb::value_error("distance input layout changed during allocation");
        const slimcv::DistanceParameters p{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4]};
        struct Call {NumpyDistanceMath* math;std::ptrdiff_t first_step,second_step;slimcv::PixelType at,bt;};
        Call context{distance_math.get(),first_angle_step,second_angle_step,at,bt};
        slimcv::DistanceMathCallbacks math{
            [](double a,double b,bool single,void* data){return NumpyDistanceMath::power(a,b,single,static_cast<Call*>(data)->math);},
            [](double a,double b,bool single,void* data){return NumpyDistanceMath::hypot(a,b,single,static_cast<Call*>(data)->math);},&context,
            [](double y,double x,bool single,bool second,void* data){
                const auto& call=*static_cast<Call*>(data);
                const auto type=second ? call.bt : call.at;
                auto step=second ? call.second_step : call.first_step;
                if(type!=(single ? slimcv::PixelType::float32 : slimcv::PixelType::float64))step=single ? sizeof(float) : sizeof(double);
                const auto& loop=call.math->angles[int(single)];
                return single ? NumpyDistanceMath::run<float>(loop,y,x,step) : NumpyDistanceMath::run<double>(loop,y,x,step);
            }};
        if(!runtime_math)math.angle=nullptr;
        if(legacy94) {
            *static_cast<double*>(out.mutable_data())=slimcv::delta_e94_scalar32(
                static_cast<const float*>(first.data()),static_cast<const float*>(second.data()),p,
                bool(scalar_parameter_mask&1),bool(scalar_parameter_mask&2),ac,bc);
            return out;
        }
        const auto* first_ptr=first.data();const auto* second_ptr=second.data();
        auto* out_ptr=out.mutable_data();const auto out_size=std::size_t(out.size());
        {nb::gil_scoped_release release;
         slimcv::delta_e_compatible_into(first_ptr,second_ptr,out_ptr,out_size,at,bt,
            static_cast<slimcv::DistanceMetric>(operation),p,wide_trig,promoted_cmc,ap,ac,bp,bc,legacy_ciede2000,svml_angles,
            (svml_angles || (runtime_math && operation==1)) ? &math : nullptr);}
        return out;
    },nb::arg("first"),nb::arg("second"),nb::arg("operation"),nb::arg("parameters"),nb::arg("wide_trigonometry"),nb::arg("promoted_cmc"),nb::arg("legacy94")=false,nb::arg("scalar_parameter_mask")=0,nb::arg("legacy_ciede2000")=false,nb::arg("svml_angles")=false,nb::arg("runtime_math")=false);
    m.def("delta_e76",[](slimcv::bindings::array first,slimcv::bindings::array second,bool legacy_scalar) -> slimcv::bindings::array {
        check_distance_inputs(first, second);
        const auto at=pixel_type(first.dtype()),bt=pixel_type(second.dtype());
        if(legacy_scalar && (first.ndim()!=1 || at!=slimcv::PixelType::float32 || bt!=at))
            throw nb::value_error("legacy CIE76 requires two scalar float32 colors");
        std::ptrdiff_t ap=3,ac=1,bp=3,bc=1;
        first=aligned_distance_view(first);second=aligned_distance_view(second);
        const bool linear=!first.size() || (linear_color_view(first,ap,ac) && linear_color_view(second,bp,bc));
        const auto dtype=at==slimcv::PixelType::float32 && bt==slimcv::PixelType::float32 && !legacy_scalar ?
            slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        auto out = allocate_distance_result(first, second, dtype, "delta_e76 input changed during allocation");
        if(linear && first.size()) {
            if(!matches_linear_color_layout(first,ap,ac) || !matches_linear_color_layout(second,bp,bc))
                throw nb::value_error("delta_e76 input layout changed during allocation");
        } else if(!is_element_aligned(first) || !is_element_aligned(second)) {
            throw nb::value_error("delta_e76 input alignment changed during allocation");
        }
        const auto* first_ptr=first.data();const auto* second_ptr=second.data();
        auto* out_ptr=out.mutable_data();const auto out_size=std::size_t(out.size());
        if(legacy_scalar) {
            *static_cast<double*>(out_ptr)=slimcv::delta_e76_scalar32(
                static_cast<const float*>(first_ptr),static_cast<const float*>(second_ptr),ac,bc);
            return out;
        }
        if(linear) {
            nb::gil_scoped_release release;
            slimcv::delta_e76_into(first_ptr,second_ptr,out_ptr,out_size,at,bt,ap,ac,bp,bc);
        } else {
            const auto layout=distance_rows(first,second);
            nb::gil_scoped_release release;
            slimcv::delta_e76_rows_into(first_ptr,second_ptr,out_ptr,layout.first.size(),layout.columns,
                at,bt,layout.first.data(),layout.second.data(),layout.ap,layout.ac,layout.bp,layout.bc);
        }
        return out;
    },nb::arg("first"),nb::arg("second"),nb::arg("legacy_scalar")=false);
    m.def("stain_transform",[](slimcv::bindings::array image,slimcv::bindings::array weights_raw,
        bool combine,bool intermediate32,bool output32,double adjust) {
        check_array_storage_with_buffers(image);
        auto weights=bindings::prepare_aligned_typed_c_array<double>(weights_raw,true,"expected float64 stain matrix");
        if (!image.ndim() || image.ndim()>bindings::numpy_max_rank || image.shape(image.ndim()-1)!=3) throw nb::value_error("expected three input channels");
        if (weights.ndim()!=2 || weights.shape(1)!=3) throw nb::value_error("expected an output-major stain matrix");
        const auto in_dtype=image.dtype();
        const auto type=pixel_type(in_dtype);
        const auto count=static_cast<std::size_t>(image.size()/3),channels=static_cast<std::size_t>(weights.shape(0));
        Py_ssize_t dims[bindings::numpy_max_rank]{};
        std::copy_n(image.shape(),image.ndim(),dims);
        dims[image.ndim()-1]=weights.shape(0);
        std::ptrdiff_t pixels=3,stride=1;
        slimcv::bindings::array input=image;
        if ((type!=slimcv::PixelType::float32 && type!=slimcv::PixelType::float64) || !linear_color_view(image,pixels,stride)) {
            input = require_aligned(bindings::array::ensure(image,bindings::array::c_style),
                "unable to make input contiguous");
            pixels=3; stride=1;
        }
        const auto prepared_dtype=input.dtype();const auto prepared_ndim=input.ndim();
        const bindings::ValidatedView input_view(input,prepared_dtype,"stain input changed during allocation",
            {.require_c_style=false,.require_aligned=false});
        const bindings::ValidatedView weights_view(weights,slimcv::bindings::dtype::of<double>(),"stain matrix changed during allocation");
        auto output=bindings::empty_c_array(output32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>(),dims,int(image.ndim()));
        if (!input.dtype().is(prepared_dtype) || input.ndim()!=prepared_ndim || input.size()!=Py_ssize_t(count*3))
            throw nb::value_error("stain input changed during allocation");
        input_view.validate();
        if (count && !matches_linear_color_layout(input,pixels,stride))
            throw nb::value_error("stain input layout changed during allocation");
        weights_view.validate();
        const auto* in_ptr=input.data();const auto* w_ptr=weights.data();auto* out_ptr=output.mutable_data();
        { nb::gil_scoped_release release;
          slimcv::stain_transform_into(in_ptr,out_ptr,count,type,
            combine ? slimcv::StainTransform::combine : slimcv::StainTransform::separate,w_ptr,channels,
            intermediate32 ? slimcv::PixelType::float32 : slimcv::PixelType::float64,
            output32 ? slimcv::PixelType::float32 : slimcv::PixelType::float64,pixels,stride,adjust); }
        return output;
    });
    m.def("perceptual_transform", [](slimcv::bindings::array image, int operation, std::array<double,3> white,nb::object uv) {
        if (!image.ndim()) throw nb::value_error("expected a color array");
        const auto nch = image.shape(image.ndim()-1);
        if (nch < 3 || ((operation!=6 && operation!=7) && nch != 3)) throw nb::value_error("invalid color channel count");
        std::optional<std::array<double,2>> uv_reference;
        if (!uv.is_none()) uv_reference=nb::cast<std::array<double,2>>(uv);
        check_array_storage_with_buffers(image);
        const auto type = pixel_type(image.dtype());
        const bool floating = type == slimcv::PixelType::float32 || type == slimcv::PixelType::float64;
        const auto dtype = type == slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const auto n = static_cast<std::size_t>(image.size()/nch);
        std::ptrdiff_t pixels = nch, channels = 1;
        slimcv::bindings::array input = image;
        if (!floating || !linear_color_view(image,pixels,channels)) {
            input = require_aligned(bindings::array::ensure(image,bindings::array::c_style),
                "unable to make input contiguous");
            pixels = nch; channels = 1;
        }
        const auto input_dtype = input.dtype();
        const auto input_ndim = input.ndim();
        constexpr auto input_changed = "perceptual input changed during allocation";
        const bindings::ValidatedView input_view(input, input_dtype, input_changed,
            {.require_c_style=false,.require_aligned=false});
        auto validate_input = [&] {
            if (!input.dtype().is(input_dtype)) throw nb::value_error(input_changed);
            input_view.validate();
            if (n && !matches_linear_color_layout(input, pixels, channels))
                throw nb::value_error("perceptual input layout changed during allocation");
        };
        auto output = bindings::empty_c_array(dtype, input_view.shape_data(), int(input_ndim));
        validate_input();
        const auto* source = input.data(); auto* destination = output.mutable_data();
        slimcv::PerceptualInfo info;
        { nb::gil_scoped_release release; info = slimcv::perceptual_into(source,destination,n,type,
            static_cast<slimcv::PerceptualTransform>(operation),white,static_cast<std::size_t>(nch),pixels,channels,uv_reference); }
        if (input_ndim == 1 && type == slimcv::PixelType::float32 && info.negative_z && (operation == 3 || operation == 5)) {
            slimcv::bindings::array_t<double> promoted(3);
            validate_input();
            source = input.data();
            auto* target = promoted.mutable_data();
            { nb::gil_scoped_release release; slimcv::lab_scalar_negative_z_into(static_cast<const float*>(source),target,
                static_cast<slimcv::PerceptualTransform>(operation),white,channels); }
            output = std::move(promoted);
        }
        return nb::make_tuple(std::move(output),info.negative_z,info.unsupported);
    },nb::arg("image"),nb::arg("operation"),nb::arg("white"),nb::arg("uv_reference")=nb::none());
    m.def("color_transform", [](slimcv::bindings::array image, int operation) {
        check_array_storage_with_buffers(image);
        if (!image.ndim() || image.shape(image.ndim()-1) != 3) throw nb::value_error("expected an array of color triples");
        const auto in_dtype = image.dtype();
        const auto input_type = pixel_type(in_dtype);
        const auto output_type = input_type == slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const auto count = static_cast<std::size_t>(image.size()/3);
        std::ptrdiff_t pixels, channels;
        if ((input_type == slimcv::PixelType::float32 || input_type == slimcv::PixelType::float64) && linear_color_view(image,pixels,channels)) {
            auto output = bindings::empty_c_array(output_type, image.shape(), int(image.ndim()));
            if (!image.dtype().is(in_dtype) || !bindings::shapes_equal(image, output))
                throw nb::value_error("color transform input changed during allocation");
            check_array_storage_with_buffers(image);
            if (!matches_linear_color_layout(image, pixels, channels))
                throw nb::value_error("color transform input layout changed during allocation");
            const auto* source = image.data(); auto* destination = output.mutable_data();
            { nb::gil_scoped_release release;
              if (input_type == slimcv::PixelType::float32)
                  slimcv::color_transform_strided_into(static_cast<const float*>(source),static_cast<float*>(destination),count,pixels,channels,static_cast<slimcv::ColorTransform>(operation));
              else slimcv::color_transform_strided_into(static_cast<const double*>(source),static_cast<double*>(destination),count,pixels,channels,static_cast<slimcv::ColorTransform>(operation)); }
            return output;
        }
        auto input = require_aligned(bindings::array::ensure(image,bindings::array::c_style),
            "unable to make input contiguous");
        const bindings::ValidatedView input_view(input, in_dtype, "color transform input changed during allocation");
        auto output = bindings::empty_c_array(output_type, input_view.shape_data(), int(input_view.ndim()));
        input_view.validate();
        const auto* source = input.data(); auto* destination = output.mutable_data();
        { nb::gil_scoped_release release;
          slimcv::color_transform_into(source,destination,count,input_type,static_cast<slimcv::ColorTransform>(operation)); }
        return output;
    },nb::arg("image"),nb::arg("operation"));
    m.def("convert", [](slimcv::bindings::array image, slimcv::bindings::dtype dtype) {
        slimcv::ConversionInfo info;
        const bool unsigned_input = image.dtype().kind() == 'u';
        auto output = convert_array(image, dtype, info);
        nb::object maximum = unsigned_input ? nb::object(nb::int_(info.maximum_unsigned)) : nb::object(nb::int_(info.maximum_signed));
        return nb::make_tuple(std::move(output),info.downcast_without_scaling,info.nan_to_integer,info.floating_overflow,info.floating_underflow,info.invalid_float_cast,maximum);
    },nb::arg("image"),nb::arg("dtype"));
    m.def("_convert_bool", [](const bindings::array& image) {
        slimcv::ConversionInfo info;
        return convert_array(image, bindings::dtype::of<bool>(), info);
    },nb::arg("image").noconvert());
    m.def("histogram_u8", [](slimcv::bindings::array image, bool full_range, bool normalize, bool cumulative) -> nb::tuple {
        check_array_storage_with_buffers(image);
        if (!image.size()) throw nb::value_error("image must be nonempty");
        if (!dtype_matches(image.dtype(),slimcv::bindings::dtype::of<std::uint8_t>())) throw nb::type_error("histogram requires uint8");
        auto input = slimcv::bindings::array_t<std::uint8_t,slimcv::bindings::array::c_style>::ensure(image);
        if (!input) throw nb::type_error("unable to make histogram input contiguous");
        const auto* p = input.data(); const auto n = static_cast<std::size_t>(input.size());
        std::array<std::uint64_t,256> counts;
        { nb::gil_scoped_release release; counts = slimcv::histogram_u8(p,n,1); }
        std::size_t first = 0, last = 255;
        if (!full_range) {
            while (counts[first] == 0) ++first;
            while (counts[last] == 0) --last;
        }
        const auto bins = static_cast<Py_ssize_t>(last-first+1);
        slimcv::bindings::array_t<std::int64_t> centers(bins);
        for (std::size_t i = first; i <= last; ++i) centers.mutable_data()[i-first] = static_cast<std::int64_t>(i);
        if (normalize || cumulative) {
            slimcv::bindings::array_t<double> values(bins);
            std::uint64_t total = 0;
            for (std::size_t i = first; i <= last; ++i) {
                total += counts[i];
                values.mutable_data()[i-first] = double(cumulative ? total : counts[i])/double(n);
            }
            return nb::make_tuple(values,centers);
        }
        slimcv::bindings::array_t<std::int64_t> values(bins);
        for (std::size_t i = first; i <= last; ++i) values.mutable_data()[i-first] = static_cast<std::int64_t>(counts[i]);
        return nb::make_tuple(values,centers);
    },nb::arg("image"),nb::arg("full_range")=false,nb::arg("normalize")=false,nb::arg("cumulative")=false);
    m.def("equalize_hist", [](slimcv::bindings::array image) {
        if (!image.size()) throw nb::value_error("image must be nonempty");
        if (!dtype_matches(image.dtype(),slimcv::bindings::dtype::of<std::uint8_t>())) throw nb::type_error("equalize_hist requires uint8");
        return bindings::execute_erased(image, bindings::dtype::of<std::uint8_t>(), bindings::dtype::of<double>(),
            true, [](const void* in, void* out, std::size_t h, std::size_t w, const void*) {
                slimcv::equalize_hist_into(static_cast<const std::uint8_t*>(in), static_cast<double*>(out), h, w);
            }, nullptr);
    },nb::arg("image"));
    m.def("intensity_bounds", [](slimcv::bindings::array image) {
        check_array_storage_with_buffers(image);
        if (!image.size()) throw nb::value_error("image must be nonempty");
        auto run = [&](auto dummy) {
            using T = decltype(dummy);
            auto input = require_aligned(bindings::array_t<T,bindings::array::c_style>::ensure(image),
                "unable to make intensity input contiguous");
            const auto* p = input.data(); const auto n = static_cast<std::size_t>(input.size());
            std::pair<double,double> range;
            { nb::gil_scoped_release release; range = slimcv::intensity_bounds(p,n,1); }
            return nb::make_tuple(range.first,range.second);
        };
        switch (bindings::equivalent_real_typenum(image)) {
            case NPY_UINT8: return run(std::uint8_t{});
            case NPY_FLOAT: return run(float{});
            case NPY_DOUBLE: return run(double{});
        }
        throw nb::type_error("unsupported dtype");
    });
    m.def("rescale", [](slimcv::bindings::array image, double imin, double imax, double omin, double omax, bool float_output) {
        if (!image.size()) throw nb::value_error("image must be nonempty");
        const auto fn = [=](const auto* p, auto* out, auto h, auto w) {
            slimcv::rescale_into(p, out, h, w, imin, imax, omin, omax);
        };
        const int type = bindings::equivalent_real_typenum(image);
        return float_output ? execute_real_kernel<true>(image, type, true, fn, "unsupported dtype")
                            : execute_real_kernel<false>(image, type, true, fn, "unsupported dtype");
    },nb::arg("image"),nb::arg("imin"),nb::arg("imax"),nb::arg("omin"),nb::arg("omax"),nb::arg("float_output")=false);
    m.def("exposure", [](slimcv::bindings::array image, const std::string& name, double parameter, double gain, bool inverse) {
        if (!image.size()) throw nb::value_error("image must be nonempty");
        slimcv::ExposureTransform transform;
        if (name == "gamma") transform = slimcv::ExposureTransform::gamma;
        else if (name == "log") transform = slimcv::ExposureTransform::log;
        else if (name == "sigmoid") transform = slimcv::ExposureTransform::sigmoid;
        else throw nb::value_error("unknown exposure transform");
        return execute_real_kernel<false>(image, bindings::equivalent_real_typenum(image), true,
            [=](const auto* p, auto* out, auto h, auto w) {
                slimcv::exposure_into(p, out, h, w, transform, parameter, gain, inverse);
            });
    },nb::arg("image"),nb::arg("name"),nb::arg("parameter"),nb::arg("gain"),nb::arg("inverse")=false);
    m.def("histogram_edges", [](slimcv::bindings::array image,slimcv::bindings::array edges) -> slimcv::bindings::array {
        check_storage_pair(image, edges);
        auto run=[&](auto dummy) -> slimcv::bindings::array {
            using T=decltype(dummy);
            auto input = require_aligned(bindings::array_t<T,bindings::array::c_style>::ensure(image),
                "unable to make histogram input contiguous");
            if(input.ndim()>bindings::numpy_max_rank)throw nb::value_error("histogram rank exceeds maximum");
            const bindings::ValidatedView input_view(input,slimcv::bindings::dtype::of<T>(),"histogram input changed during allocation");
            auto e = require_aligned(bindings::array_t<T,bindings::array::c_style|bindings::array::forcecast>::ensure(edges),
                "unable to convert histogram edges");
            if(e.ndim()!=1 || e.size()<2)throw nb::value_error("at least two edges required");
            input_view.validate();
            const auto* in_data=input.data();
            const auto in_count=std::size_t(input.size());
            const auto* edge_data=e.data();
            const auto edge_count=std::size_t(e.size()-1);
            std::vector<std::uint64_t> counts;
            {nb::gil_scoped_release release;counts=slimcv::histogram_edges(in_data,in_count,edge_data,edge_count);}
            slimcv::bindings::array_t<std::int64_t> output(Py_ssize_t(counts.size()));
            std::copy(counts.begin(),counts.end(),output.mutable_data());return output;
        };
        if(dtype_matches(image.dtype(),slimcv::bindings::dtype::of<float>()))return run(float{});
        if(dtype_matches(image.dtype(),slimcv::bindings::dtype::of<double>()))return run(double{});
        throw nb::type_error("floating image required");
    });
    m.def("threshold_logarithms", [](slimcv::bindings::array raw_values,bool numpy_log) {
        auto values=bindings::prepare_aligned_typed_c_array<float>(raw_values,true,"float32 values required");
        const auto count_ssize=values.size();
        const bindings::ValidatedView in_view(values,slimcv::bindings::dtype::of<float>(),"threshold_logarithms input changed during allocation");
        auto output=bindings::empty_c_array<float>(values.shape(),int(values.ndim()));
        const bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<float>(),"threshold_logarithms output changed during allocation",{.writeable=true});
        const auto count = std::size_t(count_ssize);
        bindings::ValidatedView::with_gil_released<const float,float>(
            [count,numpy_log](auto in,auto out){
                slimcv::threshold_logs(in.data(),out.data(),count,numpy_log);
            },in_view,out_view);
        return output;
    });
    m.def("clahe_has_zero", [](slimcv::bindings::array raw_image) {
        auto image=bindings::prepare_aligned_typed_c_array<float>(raw_image,true,"float32 image required");
        const auto* data=image.data();const auto size=image.size();
        nb::gil_scoped_release release;
        return std::find(data,data+size,0.f)!=data+size;
    });
    m.def("gabor_kernel", [](std::size_t height,std::size_t width,double ct,double st,
            double sx2,double sy2,double frequency,double offset,double normalization,bool single) {
        if(height>std::size_t(PY_SSIZE_T_MAX) || width>std::size_t(PY_SSIZE_T_MAX))throw nb::value_error("Gabor dimensions overflow");
        const Py_ssize_t shape[]{Py_ssize_t(height),Py_ssize_t(width)};
        auto output=bindings::empty_c_array(single ? slimcv::bindings::dtype::of<std::complex<float>>() : slimcv::bindings::dtype::of<std::complex<double>>(),shape,2);
        auto* out_ptr=output.mutable_data();
        {nb::gil_scoped_release release;
            slimcv::gabor_kernel_into(out_ptr,single,height,width,{ct,st,sx2,sy2,frequency,offset,normalization});}
        return output;
    });
    m.def("clahe", [](slimcv::bindings::array raw_image,
            const std::vector<std::size_t>& kernel,std::size_t clip_count,std::size_t bins,bool single) {
        auto image=bindings::prepare_aligned_typed_c_array<std::uint16_t>(raw_image,true,"uint16 image required");
        std::vector<std::size_t> shape;shape.reserve(std::size_t(image.ndim()));
        for(Py_ssize_t d=0;d<image.ndim();++d)shape.push_back(std::size_t(image.shape(d)));
        const bindings::ValidatedView in_view(image,slimcv::bindings::dtype::of<std::uint16_t>(),"clahe input changed during allocation");
        const auto out_dtype=single ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        auto result=bindings::empty_c_array(out_dtype,image.shape(),int(image.ndim()));
        const bindings::ValidatedView out_view(result,out_dtype,"clahe output changed during allocation",{.writeable=true});
        bindings::ValidatedView::with_gil_released<const std::uint16_t,std::byte>(
            [&](auto in,auto out){
                slimcv::clahe_into(in.data(),out.data(),single,shape,kernel,clip_count,bins);
            },in_view,out_view);
        return result;
    });
    m.def("threshold_multiotsu", [](slimcv::bindings::array raw_counts,std::size_t classes) {
        auto counts=bindings::prepare_aligned_typed_c_array<float>(raw_counts,true,"float32 histogram required");
        if(counts.ndim()!=1)throw nb::value_error("one-dimensional histogram required");
        const auto* counts_ptr=counts.data();const auto count_size=std::size_t(counts.size());
        std::vector<std::size_t> indices;
        {nb::gil_scoped_release release;indices=slimcv::threshold_multiotsu(counts_ptr,count_size,classes);}
        slimcv::bindings::array_t<Py_ssize_t> result(Py_ssize_t(indices.size()));
        std::copy(indices.begin(),indices.end(),result.mutable_data());return result;
    });
    m.def("threshold_minimum", [](slimcv::bindings::array raw_counts,std::size_t iterations) {
        auto counts=bindings::prepare_aligned_typed_c_array<float>(raw_counts,true,"float32 histogram required");
        if(counts.ndim()!=1)throw nb::value_error("one-dimensional histogram required");
        const auto* counts_ptr=counts.data();const auto count_size=std::size_t(counts.size());
        nb::gil_scoped_release release;
        return slimcv::threshold_minimum(counts_ptr,count_size,iterations);
    });
    m.def("threshold_indices", [](slimcv::bindings::array raw_counts,
            slimcv::bindings::array raw_centers,
            const std::string& method,bool float_centers,bool numpy_log,double bin_width) {
        auto counts=bindings::prepare_aligned_typed_c_array<double>(raw_counts,true,"float64 histogram required");
        auto centers=bindings::prepare_aligned_typed_c_array<double>(raw_centers,true,"float64 centers required");
        if(counts.ndim()!=1 || centers.ndim()!=1 || counts.size()!=centers.size())throw nb::value_error("matching one-dimensional histogram required");
        slimcv::HistogramThreshold kind;
        if(method=="yen")kind=slimcv::HistogramThreshold::yen;
        else if(method=="triangle")kind=slimcv::HistogramThreshold::triangle;
        else if(method=="isodata")kind=slimcv::HistogramThreshold::isodata;
        else throw nb::value_error("unknown threshold method");
        const auto* counts_ptr=counts.data();const auto* centers_ptr=centers.data();
        const auto count_size=std::size_t(counts.size());
        std::vector<std::size_t> indices;unsigned warnings=0;
        {nb::gil_scoped_release release;indices=slimcv::threshold_indices(counts_ptr,centers_ptr,count_size,kind,float_centers,&warnings,numpy_log,bin_width);}
        slimcv::bindings::array_t<Py_ssize_t> result(Py_ssize_t(indices.size()));
        std::copy(indices.begin(),indices.end(),result.mutable_data());return nb::make_tuple(result,warnings);
    });
    m.def("local_threshold", [](slimcv::bindings::array image,const std::vector<std::size_t>& window,
            const std::string& method,double k,double r,bool divide_double,bool r_double,bool k_double) -> slimcv::bindings::array {
        auto input=bindings::prepare_aligned_c_array(image,true,"array storage required");
        const auto in_dtype=input.dtype();
        const auto type=pixel_type(in_dtype);
        const auto dimensions = shape_of(input);
        slimcv::LocalThreshold operation;
        if(method=="niblack")operation=slimcv::LocalThreshold::niblack;
        else if(method=="sauvola")operation=slimcv::LocalThreshold::sauvola;
        else throw nb::value_error("invalid local threshold method");
        const bool wide=type!=slimcv::PixelType::float32 || k_double || (operation==slimcv::LocalThreshold::sauvola && r_double);
        const bindings::ValidatedView in_view(input,in_dtype,"local threshold input changed during allocation");
        const auto out_dtype=wide ? slimcv::bindings::dtype::of<double>() : slimcv::bindings::dtype::of<float>();
        const slimcv::LocalThresholdParameters parameters{k,r,divide_double,r_double,k_double};
        return execute_validated_unary(input, in_view, out_dtype, "local threshold output changed during allocation",
            [&](InputBytes in, OutputBytes out) {
                slimcv::local_threshold_into(in.data(),out.data(),type,dimensions,window,operation,parameters);
            });
    });
    m.def("edge_native", [](slimcv::bindings::array image) {
        check_array_storage_with_buffers(image);
        const auto in_dtype=image.dtype();
        const auto bytes=std::size_t(image.itemsize());
        const char k=in_dtype.kind();
        if(bindings::is_native_byteorder(in_dtype) || bindings::has_object(in_dtype) || (bytes!=2 && bytes!=4 && bytes!=8) || (k!='i' && k!='u' && k!='f'))
            throw nb::type_error("nonnative real multibyte storage required");
        auto input=slimcv::bindings::array::ensure(image,slimcv::bindings::array::c_style);
        if(!input)throw nb::type_error("unable to make input contiguous");
        slimcv::bindings::dtype dtype=slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(in_dtype)));
        const bindings::ValidatedView in_view(input,in_dtype,"edge_native input changed during allocation",{.require_aligned=false,.require_native=false});
        auto output=bindings::empty_c_array(dtype,input.shape(),int(input.ndim()));
        const bindings::ValidatedView out_view(output,dtype,"edge_native output changed during allocation",{.writeable=true,.require_native=false});
        const auto count=std::size_t(input.size());
        bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [count,bytes](auto in,auto out){
                slimcv::edge_swap_into(in.data(),out.data(),count,bytes);
            },in_view,out_view);
        return output;
    });
    m.def("edge_half", [](slimcv::bindings::array image) {
        check_array_storage_with_buffers(image);
        const auto in_dtype=image.dtype();
        if(in_dtype.kind()!='f' || image.itemsize()!=2 || !bindings::is_native_byteorder(in_dtype))throw nb::type_error("native binary16 input required");
        auto input = require_aligned(bindings::array::ensure(image,bindings::array::c_style),
            "unable to make binary16 input contiguous");
        const bindings::ValidatedView in_view(input,in_dtype,"edge_half input changed during allocation");
        auto output=bindings::empty_c_array<float>(input.shape(),int(input.ndim()));
        const bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<float>(),"edge_half output changed during allocation",{.writeable=true});
        const auto count=std::size_t(input.size());
        bindings::ValidatedView::with_gil_released<const std::uint16_t,float>(
            [count](auto in,auto out){
                slimcv::edge_half_to_float(in.data(),out.data(),count);
            },in_view,out_view);
        return output;
    });
    m.def("farid", [](slimcv::bindings::array image,const std::vector<std::ptrdiff_t>& axes,int border,double cval,bool directional) -> slimcv::bindings::array {
        auto input=bindings::prepare_aligned_c_array(image,true,"unable to make farid input contiguous");
        const auto in_dtype=input.dtype();
        const auto type=pixel_type(in_dtype);
        if(type!=slimcv::PixelType::uint8 && type!=slimcv::PixelType::float32 && type!=slimcv::PixelType::float64)throw nb::type_error("prepared real image required");
        const auto shape_values = shape_of(input);
        const auto output_dtype=type==slimcv::PixelType::uint8 ? slimcv::bindings::dtype::of<double>() :
            !directional ? in_dtype : type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const bindings::ValidatedView in_view(input,in_dtype,"farid input changed during allocation");
        return execute_validated_unary(input, in_view, output_dtype, "farid output changed during allocation",
            [&](InputBytes in, OutputBytes out) {
                slimcv::farid_into(in.data(),out.data(),type,shape_values,axes,static_cast<slimcv::FaridBorder>(border),cval,directional);
            });
    });
    m.def("laplace_nd", [](slimcv::bindings::array image) -> slimcv::bindings::array {
        check_array_storage_with_buffers(image);
        if(image.ndim()<1)throw nb::value_error("at least one image dimension required");
        auto run=[&](auto dummy) -> slimcv::bindings::array {
            using T=decltype(dummy);using F=std::conditional_t<std::is_same_v<T,std::uint8_t>,double,T>;
            auto input = require_aligned(bindings::array_t<T,bindings::array::c_style>::ensure(image),
                "unable to make laplace input contiguous");
            const bindings::ValidatedView in_view(input,slimcv::bindings::dtype::of<T>(),"laplace input changed during allocation");
            auto output=bindings::empty_c_array<F>(input.shape(),int(input.ndim()));
            const bindings::ValidatedView out_view(output,slimcv::bindings::dtype::of<F>(),"laplace output changed during allocation",{.writeable=true});
            const auto shape_values = shape_of(input);
            bindings::ValidatedView::with_gil_released<const T,F>(
                [&](auto in,auto out){
                    slimcv::laplace_nd_into(in.data(),out.data(),shape_values);
                },in_view,out_view);
            return output;
        };
        switch (bindings::equivalent_real_typenum(image)) {
            case NPY_FLOAT: return run(float{});
            case NPY_DOUBLE: return run(double{});
            case NPY_UINT8: return run(std::uint8_t{});
        }
        throw nb::type_error("prepared real image required");
    });
    m.def("edge_apply_mask", [](slimcv::bindings::array image,slimcv::bindings::array mask) {
        const bool single=dtype_matches(image.dtype(),slimcv::bindings::dtype::of<float>());
        if((!single && !dtype_matches(image.dtype(),slimcv::bindings::dtype::of<double>())) || !bindings::is_aligned_c(image) || !image.writeable())throw nb::type_error("contiguous writable floating output required");
        if(!dtype_matches(mask.dtype(),slimcv::bindings::dtype::of<bool>()) || mask.ndim()!=image.ndim())throw nb::type_error("broadcast boolean mask required");
        if(!bindings::shapes_equal(image,mask))throw nb::value_error("mask shape mismatch");
        check_storage_pair(image, mask);
        if (spans_overlap(image, mask)) throw nb::value_error("edge output overlaps mask");
        const auto layout=raw_rows(image,&mask,int(image.ndim()));
        auto* output = image.mutable_data();
        const auto* values = static_cast<const unsigned char*>(mask.data());
        {nb::gil_scoped_release release;slimcv::edge_mask_rows_into(output,single,values,layout.rows,layout.columns,layout.alpha.data(),layout.alpha_step);}
    });
    m.def("small_edge", [](slimcv::bindings::array image,int operation) {
        bindings::check_image_shape(image,false);
        return execute_real_kernel<true>(image, bindings::native_real_typenum(image), false,
            [=](const auto* input, auto* output, auto h, auto w) {
                slimcv::small_edge_into(input, output, h, w, static_cast<slimcv::SmallEdge>(operation));
            });
    });
    m.def("alpha_array_flags", [](slimcv::bindings::array a) {
        check_array_storage_with_buffers(a);
        return alpha_array_flags(a);
    });
    m.def("gray_expand", [](slimcv::bindings::array image,nb::object alpha_object,int channels,slimcv::bindings::dtype target,nb::object swap_object) -> slimcv::bindings::array {
        check_array_storage_with_buffers(image);
        const auto in_dtype=image.dtype();
        if(bindings::has_object(in_dtype) || bindings::has_object(target) || target.itemsize()!=image.itemsize())throw nb::type_error("matching fixed-size object-free storage required");
        if(channels!=3 && channels!=4)throw nb::value_error("three or four channels required");
        if(image.ndim()>=bindings::numpy_max_rank)throw nb::value_error("gray_expand exceeds maximum rank");
        slimcv::bindings::array alpha = nb::steal<slimcv::bindings::array>(nullptr);
        slimcv::bindings::dtype a_dtype = in_dtype;
        if(channels==4) {
            alpha=slimcv::bindings::cast_array(alpha_object);
            check_array_storage_with_buffers(alpha);
            a_dtype=alpha.dtype();
            const bool same_dtype=in_dtype.is(a_dtype) ||
                (in_dtype.equal(a_dtype) && !bindings::has_metadata(in_dtype) && !bindings::has_metadata(a_dtype)) ||
                nb::cast<bool>(in_dtype.attr("__eq__")(a_dtype));
            if(!same_dtype || image.ndim()!=alpha.ndim())throw nb::type_error("matching alpha dtype and shape required");
            if(!bindings::shapes_equal(image,alpha))throw nb::value_error("alpha must be broadcast to image.shape");
        }
        std::size_t swap_component=0;std::vector<std::size_t> byte_order;
        if(nb::isinstance<nb::int_>(swap_object))swap_component=nb::cast<std::size_t>(swap_object);
        else {
            byte_order=nb::cast<std::vector<std::size_t>>(swap_object);
            if(byte_order.size()!=std::size_t(image.itemsize()))throw nb::value_error("one byte index per item byte required");
        }
        const auto rank=image.ndim();
        Py_ssize_t shape[bindings::numpy_max_rank]{};
        std::copy_n(image.shape(),rank,shape);
        shape[rank]=channels;
        auto result=bindings::empty_c_array(target,shape,int(rank+1));
        bindings::revalidate_array(image,in_dtype,shape,rank,false,false,false,true,"gray_expand input changed during allocation");
        if(channels==4)bindings::revalidate_array(alpha,a_dtype,shape,rank,false,false,false,true,"gray_expand alpha changed during allocation");
        const auto layout=raw_rows(image,channels==4 ? &alpha : nullptr,int(rank));
        const auto itemsize=std::size_t(image.itemsize());
        const auto* in_ptr=image.data();const auto* alpha_ptr=channels==4 ? alpha.data() : nullptr;auto* out_ptr=result.mutable_data();
        {nb::gil_scoped_release release;slimcv::gray_expand_rows_into(in_ptr,alpha_ptr,
            out_ptr,layout.rows,layout.columns,itemsize,channels,layout.image.data(),layout.alpha.data(),layout.image_step,layout.alpha_step,swap_component,byte_order.empty() ? nullptr : byte_order.data());}
        return result;
    });
    m.def("rgba_composite", [](slimcv::bindings::array image,slimcv::bindings::array bg_raw) -> slimcv::bindings::array {
        check_array_storage_with_buffers(image);
        auto background=bindings::prepare_aligned_typed_c_array<double>(bg_raw,true,"float64 background required");
        if(image.ndim()<1 || image.ndim()>bindings::numpy_max_rank || image.shape(image.ndim()-1)!=4 || background.ndim()!=1 || background.size()!=3)
            throw nb::value_error("RGBA channels and three background values required");
        const auto in_dtype=image.dtype();
        const auto type=pixel_type(in_dtype);
        const auto rank=image.ndim();
        const bindings::ValidatedView background_view(background,slimcv::bindings::dtype::of<double>(),"RGBA background changed during allocation");
        Py_ssize_t shape[bindings::numpy_max_rank]{};
        for(Py_ssize_t axis=0;axis<rank-1;++axis)shape[axis]=image.shape(axis);
        shape[rank-1]=3;
        auto result=bindings::empty_c_array(type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>(),shape,int(rank));
        if(image.ndim()!=rank || !image.dtype().is(in_dtype) || image.shape(rank-1)!=4)
            throw nb::value_error("RGBA input changed during allocation");
        for(Py_ssize_t axis=0;axis<rank-1;++axis)if(image.shape(axis)!=shape[axis])throw nb::value_error("RGBA input changed during allocation");
        check_array_storage_with_buffers(image);
        background_view.validate();
        const auto layout=raw_rows(image,nullptr,int(rank-1));
        const auto* in_ptr=image.data();const auto* bg_ptr=background.data();auto* out_ptr=result.mutable_data();
        const auto ch_stride=image.strides(rank-1);
        {nb::gil_scoped_release release;slimcv::rgba2rgb_rows_into(in_ptr,out_ptr,layout.rows,layout.columns,type,
            bg_ptr,layout.image.data(),layout.image_step,ch_stride);}
        return result;
    });
    m.def("gradient", [](slimcv::bindings::array image, const std::string& name, int axis) {
        bindings::check_image_shape(image,false);
        slimcv::EdgeFilter filter;
        if (name == "sobel") filter = slimcv::EdgeFilter::sobel;
        else if (name == "prewitt") filter = slimcv::EdgeFilter::prewitt;
        else if (name == "scharr") filter = slimcv::EdgeFilter::scharr;
        else throw nb::value_error("unknown gradient filter");
        return execute_real_kernel<true>(image, bindings::native_real_typenum(image), false,
            [=](const auto* p, auto* out, auto h, auto w) { slimcv::gradient_into(p, out, h, w, filter, axis); });
    },nb::arg("image"),nb::arg("name"),nb::arg("axis")=-1);
    m.def("invert", [](slimcv::bindings::array image, bool signed_float) {
        bindings::check_image_shape(image,false);
        return execute_real_kernel<false>(image, bindings::native_real_typenum(image), false,
            [=](const auto* p, auto* out, auto h, auto w) { slimcv::invert_into(p, out, h, w, signed_float); });
    },nb::arg("image"),nb::arg("signed_float")=false);
    m.def("integrate", [](slimcv::bindings::array table,slimcv::bindings::array_t<std::int64_t,slimcv::bindings::array::c_style> lower,
            slimcv::bindings::array_t<std::int64_t,slimcv::bindings::array::c_style> upper,slimcv::bindings::array output) {
        if(lower.ndim()!=2 || upper.ndim()!=2 || lower.shape(0)!=upper.shape(0) || lower.shape(1)!=table.ndim() || upper.shape(1)!=table.ndim())throw nb::value_error("one lower/upper coordinate per integral table axis required");
        if(output.ndim()!=1 || output.shape(0)!=lower.shape(0) || pixel_type(output.dtype())!=slimcv::PixelType::float64 || !(output.flags()&slimcv::bindings::array::c_style) || !output.writeable() || !bindings::is_aligned(output))throw nb::type_error("contiguous aligned writable double integral output required");
        check_storage_pair(table, lower);
        check_storage_pair(upper, output);
        if(spans_overlap(table,output) || spans_overlap(lower,output) || spans_overlap(upper,output))
            throw nb::value_error("integral output overlaps input");
        slimcv::IntegralTableView view;const auto dtype=table.dtype();
        view.half=dtype.kind()=='f' && dtype.itemsize()==2;
        view.type=view.half ? slimcv::PixelType::uint16 : pixel_type(dtype,false);
        view.swap=dtype.itemsize()>1 && !bindings::is_native_byteorder(dtype);view.data=table.data();
        for(Py_ssize_t axis=0;axis<table.ndim();++axis) {view.shape.push_back(std::size_t(table.shape(axis)));view.strides.push_back(table.strides(axis));}
        bool supported;
        std::vector<std::int64_t> lower_aligned, upper_aligned;
        const auto aligned = [](const auto& array, auto& copy) -> const std::int64_t* {
            const auto* data = array.data();
            if (reinterpret_cast<std::uintptr_t>(data) % alignof(std::int64_t)) {
                copy.resize(std::size_t(array.size()));
                if (array.size()) std::memcpy(copy.data(), data, std::size_t(array.nbytes()));
                return copy.data();
            }
            return data;
        };
        const auto* lower_data=aligned(lower,lower_aligned);
        const auto* upper_data=aligned(upper,upper_aligned);
        auto* output_data=static_cast<double*>(output.mutable_data());
        const auto count=std::size_t(lower.shape(0));
        {nb::gil_scoped_release release;supported=slimcv::integrate_windows_into(view,lower_data,upper_data,output_data,count);}
        return supported;
    });
    m.def("integral_line", [](slimcv::bindings::array image,slimcv::bindings::array result) {
        const auto source=image.dtype();
        if(source.itemsize()!=8 || (source.kind()!='i' && source.kind()!='u'))throw nb::type_error("64-bit integer integral line required");
        const auto target=pixel_type(result.dtype());
        if(target!=slimcv::PixelType::int64 && target!=slimcv::PixelType::uint64)throw nb::type_error("64-bit integer integral output required");
        if(image.ndim()!=result.ndim())throw nb::value_error("integral line shape mismatch");
        Py_ssize_t stride=0;bool axis_found=false;
        for(Py_ssize_t axis=0;axis<image.ndim();++axis) {
            if(image.shape(axis)!=result.shape(axis))throw nb::value_error("integral line shape mismatch");
            if(image.size() && image.shape(axis)>1) {
                if(axis_found)throw nb::value_error("only one nonsingleton integral axis allowed");
                axis_found=true;stride=image.strides(axis);
            }
        }
        if(!result.writeable() || !(result.flags()&slimcv::bindings::array::c_style) || !bindings::is_aligned(result))throw nb::type_error("contiguous aligned writable integral line output required");
        check_storage_pair(image, result);
        if(spans_overlap(image,result))throw nb::value_error("integral line output overlaps input");
        const bool swap=!bindings::is_native_byteorder(source);
        const auto* input=image.data();auto* output=static_cast<std::uint64_t*>(result.mutable_data());
        const auto count=std::size_t(image.size());
        nb::gil_scoped_release release;
        slimcv::integral_line_u64_into(input,output,count,stride,swap);
    });
    m.def("integral_image", [](slimcv::bindings::array image,slimcv::bindings::dtype output_dtype) -> nb::object {
        check_array_storage_with_buffers(image);
        if(image.ndim()>bindings::numpy_max_rank)throw nb::value_error("integral rank exceeds maximum");
        const auto target=pixel_type(output_dtype);
        const auto descriptor=image.dtype();
        const bool half=descriptor.kind()=='f' && descriptor.itemsize()==2;
        const bool swap=!bindings::is_native_byteorder(descriptor);
        const auto native_dtype=swap ? slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(bindings::dtype_typeobj(descriptor))) : descriptor;
        const auto source=half ? slimcv::PixelType::float32 : pixel_type(native_dtype);
        auto dense=[](const slimcv::bindings::array& array) {
            if(!array.size() || (array.flags()&(slimcv::bindings::array::c_style|slimcv::bindings::array::f_style)))return true;
            std::vector<std::pair<Py_ssize_t,Py_ssize_t>> axes;
            for(Py_ssize_t axis=0;axis<array.ndim();++axis)if(array.shape(axis)>1)axes.emplace_back(array.strides(axis),array.shape(axis));
            std::sort(axes.begin(),axes.end());auto extent=array.itemsize();
            for(const auto& axis:axes) {if(axis.first!=extent)return false;extent*=axis.second;}
            return extent==array.nbytes();
        };
        const auto count=std::size_t(image.size());
        bool raw_line=(source==slimcv::PixelType::int64 || source==slimcv::PixelType::uint64)
            && (target==slimcv::PixelType::int64 || target==slimcv::PixelType::uint64);
        Py_ssize_t line_stride=0;bool axis_found=false;
        if(raw_line && count)for(Py_ssize_t axis=0;axis<image.ndim();++axis)if(image.shape(axis)>1) {
            if(axis_found) {raw_line=false;break;}
            axis_found=true;line_stride=image.strides(axis);
        }
        auto input=image;
        if(!raw_line) {
            if(!dense(input) || !bindings::is_aligned(input))input=bindings::copy_array(input, bindings::ArrayOrder::keep);
            if(swap || half) {
                const auto phys_ndim=input.ndim();
                if(phys_ndim>bindings::numpy_max_rank)throw nb::value_error("integral rank exceeds maximum");
                Py_ssize_t dimensions[bindings::numpy_max_rank]{},steps[bindings::numpy_max_rank]{};
                std::copy_n(input.shape(),phys_ndim,dimensions);
                for(Py_ssize_t axis=0;axis<phys_ndim;++axis)
                    steps[axis]=count && input.shape(axis)>1 ? input.strides(axis)/input.itemsize() : 0;
                auto physical=nb::cast<slimcv::bindings::array>(input.attr("ravel")("K"));
                // The flattened view owns any needed dense copy. Release the
                // extra reference before replacing conversion intermediates.
                input=image;
                if(swap) {
                    const Py_ssize_t count_dim{Py_ssize_t(count)};
                    const auto phys_dtype=physical.dtype();
                    auto converted=bindings::empty_c_array(native_dtype,&count_dim,1);
                    bindings::revalidate_array(physical,phys_dtype,&count_dim,1,true,false,false,true,"integral swap input changed during allocation");
                    const auto* phys_ptr=physical.data();auto* conv_ptr=converted.mutable_data();
                    const auto elem_bytes=std::size_t(descriptor.itemsize());
                    {nb::gil_scoped_release release;slimcv::edge_swap_into(phys_ptr,conv_ptr,count,elem_bytes);}
                    physical=std::move(converted);
                }
                if(half) {
                    const Py_ssize_t count_dim{Py_ssize_t(count)};
                    const auto phys_dtype=physical.dtype();
                    slimcv::bindings::array_t<float> converted(count);
                    bindings::revalidate_array(physical,phys_dtype,&count_dim,1,true,false,false,true,"integral half input changed during allocation");
                    const auto* phys_ptr=static_cast<const std::uint16_t*>(physical.data());auto* conv_ptr=converted.mutable_data();
                    {nb::gil_scoped_release release;slimcv::edge_half_to_float(phys_ptr,conv_ptr,count);}
                    physical=std::move(converted);
                }
                for(Py_ssize_t axis=0;axis<phys_ndim;++axis)steps[axis]*=physical.itemsize();
                input=slimcv::bindings::array(physical.dtype(),
                    slimcv::bindings::array::ShapeContainer(dimensions,dimensions+phys_ndim),
                    slimcv::bindings::array::StridesContainer(steps,steps+phys_ndim),
                    physical.data(),physical);
            }
        }
        if(input.ndim()>bindings::numpy_max_rank)throw nb::value_error("integral rank exceeds maximum");
        const auto in_dtype=raw_line ? descriptor : input.dtype();
        const bindings::ValidatedView input_view(input,in_dtype,"integral input strides changed during allocation",
            {.match_strides=true,.require_c_style=false,.require_aligned=!raw_line,.require_native=false});
        // This is the same keep-order allocation used by NumPy cumulative
        // sums. The C API steals the descriptor reference passed as arg3.
        auto* allocated=PyArray_NewLikeArray(reinterpret_cast<PyArrayObject*>(image.ptr()),NPY_KEEPORDER,
            reinterpret_cast<PyArray_Descr*>(output_dtype.inc_ref().ptr()),0);
        if(!allocated)throw nb::python_error();
        auto result=nb::steal<slimcv::bindings::array>(allocated);
        check_array_storage_with_buffers(result);
        if(!result.writeable() || !bindings::is_aligned(result))
            throw nb::value_error("integral output buffer must be aligned and writable");
        try {
            input_view.validate();
        } catch (const nanobind::builtin_exception& ) {
            // Report metadata or storage errors before a stride mismatch.
            bindings::revalidate_array(input,in_dtype,input_view.shape_data(),input_view.ndim(),false,!raw_line,false,true,
                "integral input changed during allocation");
            throw;
        }
        if(raw_line) {
            const auto* bytes=input_view.data();auto* values=static_cast<std::uint64_t*>(result.mutable_data());
            {nb::gil_scoped_release release;slimcv::integral_line_u64_into(bytes,values,count,line_stride,swap);}
            return result;
        }
        const bool c_order=(result.flags()&slimcv::bindings::array::c_style)!=0;
        std::vector<std::size_t> shape,strides;shape.reserve(std::size_t(input.ndim()));
        if(!c_order)strides.reserve(std::size_t(input.ndim()));
        for(Py_ssize_t axis=0;axis<input.ndim();++axis) {
            if(input.shape(axis)!=result.shape(axis))throw nb::value_error("integral output shape mismatch");
            if(input.size() && input.shape(axis)>1 && input.strides(axis)/input.itemsize()!=result.strides(axis)/result.itemsize())throw nb::value_error("matching integral physical axis order required");
            shape.push_back(std::size_t(input.shape(axis)));
            if(!c_order)strides.push_back(std::size_t(result.strides(axis)/result.itemsize()));
        }
        const auto* in_data=input_view.data();
        auto* out_data=result.mutable_data();
        bool supported=true;
        {
            nb::gil_scoped_release release;
            if(count && (source==slimcv::PixelType::float32 || source==slimcv::PixelType::float64)) {
                const auto range=source==slimcv::PixelType::float32
                    ? slimcv::intensity_bounds(static_cast<const float*>(in_data),count,1)
                    : slimcv::intensity_bounds(static_cast<const double*>(in_data),count,1);
                const double maximum=target==slimcv::PixelType::float32 ? double(std::numeric_limits<float>::max()) : std::numeric_limits<double>::max();
                const auto limit=std::ldexp(maximum/double(count),-int(shape.size()));
                supported=std::isfinite(range.first) && std::isfinite(range.second)
                    && std::max(std::abs(range.first),std::abs(range.second))<=limit;
            }
            if(supported)slimcv::integral_image_into(in_data,out_data,source,target,shape,strides);
        }
        if(!supported)return nb::none();
        return result;
    });
    m.def("gaussian_difference", [](slimcv::bindings::array first,slimcv::bindings::array second) {
        const auto type=pixel_type(first.dtype());
        if(!first.dtype().equal(second.dtype()) || first.ndim()!=second.ndim() || !bindings::is_aligned_c(first) || !bindings::is_aligned_c(second) || !first.writeable())throw nb::type_error("matching contiguous writable difference buffers required");
        if(!bindings::shapes_equal(first,second))throw nb::value_error("difference shape mismatch");
        check_array_storage(first);
        check_array_storage(second);
        auto* first_data=first.mutable_data();
        const auto* second_data=second.data();
        // Matching C-order arrays at the same address alias only elementwise.
        if(first_data!=second_data && spans_overlap(first,second))
            throw nb::value_error("Gaussian difference buffers partially overlap");
        const auto count=std::size_t(first.size());
        {nb::gil_scoped_release release;slimcv::gaussian_difference_into(first_data,second_data,first_data,count,type);}
        return first;
    });
    m.def("gaussian_unsharp", [](slimcv::bindings::array image,slimcv::bindings::array blur,double amount,bool wide,bool clip,double lower,slimcv::bindings::dtype dtype) {
        check_storage_pair(image, blur);
        const auto in_dtype=image.dtype(),blur_dtype=blur.dtype();
        const auto source=pixel_type(in_dtype),target=pixel_type(dtype);
        if(!in_dtype.equal(blur_dtype) || !bindings::shapes_equal(image,blur) || !bindings::is_aligned_c(image) || !bindings::is_aligned_c(blur))
            throw nb::type_error("matching contiguous unsharp buffers required");
        const bindings::ValidatedView in_view(image, in_dtype, "unsharp input changed during allocation");
        const bindings::ValidatedView blur_view(blur, blur_dtype, "unsharp blur changed during allocation");
        auto result=bindings::empty_c_array(dtype,image.shape(),int(image.ndim()));
        const auto itemsize = static_cast<std::size_t>(in_dtype.itemsize());
        const bindings::ValidatedView out_view(result, dtype, "unsharp output changed during allocation",
                                               {.writeable = true});
        bindings::ValidatedView::with_gil_released<const std::byte, const std::byte, std::byte>(
            [&](auto in, auto blurred, auto out) {
                slimcv::gaussian_unsharp_into(in.data(), blurred.data(), out.data(), in.size() / itemsize,
                    source, target, amount, wide, clip, lower);
            }, in_view, blur_view, out_view);
        return result;
    });
    m.def("adaptive_filter",[](slimcv::bindings::array image,const std::vector<std::size_t>& window,const std::vector<int>& modes,int method,double cval,bool zero_strides) {
        auto input=bindings::prepare_aligned_c_array(image,true,"unable to make adaptive input contiguous");
        const auto in_dtype=input.dtype();
        const auto type=pixel_type(in_dtype);
        const auto shape = shape_of(input);
        std::vector<slimcv::GaussianBorder> borders;for(auto m:modes)borders.push_back(static_cast<slimcv::GaussianBorder>(m));
        const bindings::ValidatedView in_view(input,in_dtype,"adaptive input changed during allocation");
        const auto out_dtype=type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        return execute_validated_unary(input, in_view, out_dtype, "adaptive output changed during allocation",
            [&](InputBytes in, OutputBytes out) {
                slimcv::adaptive_filter_into(in.data(),out.data(),type,shape,window,borders,static_cast<slimcv::AdaptiveMethod>(method),cval,zero_strides);
            });
    });
    m.def("adaptive_offset",[](slimcv::bindings::array image,double value,slimcv::bindings::dtype dtype) {
        if(!bindings::is_aligned_c(image))throw nb::value_error("contiguous aligned adaptive output required");
        const auto in_dtype=image.dtype();
        const auto source=pixel_type(in_dtype),target=pixel_type(dtype);
        slimcv::bindings::array output = nb::steal<slimcv::bindings::array>(nullptr);
        check_array_storage_with_buffers(image);
        if(in_dtype.equal(dtype)) {
            if (!image.writeable()) throw nb::value_error("adaptive output is read-only");
            output=image;
            const auto* input = image.data();
            auto* result = output.mutable_data();
            const auto size = std::size_t(image.size());
            {nb::gil_scoped_release release;slimcv::adaptive_offset_into(input,result,size,source,target,value);}
            return output;
        }
        const bindings::ValidatedView in_view(image,in_dtype,"adaptive offset input changed during allocation");
        output=bindings::empty_c_array(dtype,image.shape(),int(image.ndim()));
        const bindings::ValidatedView out_view(output,dtype,"adaptive offset output changed during allocation",{.writeable=true});
        const auto size = std::size_t(image.size());
        bindings::ValidatedView::with_gil_released<const std::byte,std::byte>(
            [size,source,target,value](auto in,auto out){
                slimcv::adaptive_offset_into(in.data(),out.data(),size,source,target,value);
            },in_view,out_view);
        return output;
    });
}
