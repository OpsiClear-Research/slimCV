#include "slimcv/metrics.hpp"
#include "bind_helpers.hpp"
#include "bind_numeric.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <numeric>
#include <tuple>
#include <vector>
namespace nb = nanobind;
namespace slimcv::detail {
auto metric_fast_simd() -> std::tuple<double,double,double,double,bool> (*)(
    const MetricImageView&,const MetricImageView&,std::size_t,MetricNormalization,bool,std::size_t);
}
namespace {
using FastResult=std::tuple<double,double,double,double,bool>;
using slimcv::bindings::optional_gil_release;
constexpr std::size_t metric_gil_threshold=16384;

class MetricEnvironment {
public:
    MetricEnvironment():active_(std::feholdexcept(&saved_)==0) {}
    ~MetricEnvironment() {if(active_)std::fesetenv(&saved_);}
    bool ready() const {return active_ && std::fegetround()==FE_TONEAREST;}
    bool clean() const {
        return !std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW);
    }
private:
    std::fenv_t saved_;
    bool active_;
};

bool swapped(const slimcv::bindings::dtype& dtype) {
    const std::uint16_t one=1;
    const bool little=*reinterpret_cast<const unsigned char*>(&one)!=0;
    const auto byteorder=dtype.byteorder();
    return dtype.itemsize()>1 && ((byteorder=='>' && little) || (byteorder=='<' && !little));
}
slimcv::MetricImageView storage_view(const slimcv::bindings::array& image) {
    const auto dtype=image.dtype();
    slimcv::MetricImageView result;result.data=image.data();
    result.half=dtype.kind()=='f' && dtype.itemsize()==2;
    result.type=result.half ? slimcv::PixelType::uint16:slimcv::bindings::pixel_type(dtype, false);
    result.swap=swapped(dtype);
    return result;
}
slimcv::MetricImageView view(const slimcv::bindings::array& image,const std::vector<std::size_t>& axes) {
    auto result=storage_view(image);
    result.shape.reserve(axes.size());result.strides.reserve(axes.size());
    for(auto axis:axes){result.shape.push_back(std::size_t(image.shape(Py_ssize_t(axis))));result.strides.push_back(std::ptrdiff_t(image.strides(Py_ssize_t(axis))));}
    return result;
}
slimcv::MetricImageView dense_reduction_view(const slimcv::bindings::array& image) {
    auto result=storage_view(image);
    // Keep rank-zero inputs rank zero for the legacy NumPy scalar-power rule.
    if(image.ndim()!=0) {
        result.shape.push_back(std::size_t(image.size()));
        result.strides.push_back(std::ptrdiff_t(image.itemsize()));
    }
    return result;
}
std::vector<std::size_t> order(const slimcv::bindings::array& image,bool keep) {
    std::vector<std::size_t> axes(std::size_t(image.ndim()));std::iota(axes.begin(),axes.end(),std::size_t{0});
    if(!keep || (image.flags()&slimcv::bindings::array::c_style))return axes;
    // Broadcast axes carry no physical ordering information. NumPy retains
    // logical C order rather than moving a zero-stride axis innermost.
    for(auto axis:axes)if(image.strides(Py_ssize_t(axis))==0)return axes;
    const auto magnitude=[](Py_ssize_t value){return value<0 ? std::uint64_t(-(value+1))+1:std::uint64_t(value);};
    std::stable_sort(axes.begin(),axes.end(),[&](auto a,auto b){return magnitude(image.strides(Py_ssize_t(a)))>magnitude(image.strides(Py_ssize_t(b)));});
    return axes;
}

FastResult fast_reduce(const slimcv::MetricImageView& a,const slimcv::MetricImageView& b,
                       std::size_t size,bool single,slimcv::MetricNormalization mode,
                       bool raw_range,std::size_t block) {
    using slimcv::MetricNormalization;
    const MetricEnvironment fp;
    if(!fp.ready())return {};
    FastResult result;
    if(const auto simd=slimcv::detail::metric_fast_simd())result=simd(a,b,size,mode,raw_range,block);
    else {
        // The SDK's scalar kernel already owns the pinned tree and replay.
        slimcv::MetricImageView dense_a,dense_b;
        if(a.shape.empty()) {
            const auto stride=std::ptrdiff_t(single ? sizeof(float):sizeof(double));
            dense_a={a.data,a.type,false,false,{size},{stride}};
            dense_b={b.data,b.type,false,false,{size},{stride}};
        }
        const auto sums=slimcv::metric_sums(a.shape.empty() ? dense_a:a,
                                              b.shape.empty() ? dense_b:b,
                                              single,raw_range ? MetricNormalization::min_max : mode,
                                              false,false,block);
        const auto aux=mode==MetricNormalization::mean ? sums.mean : sums.energy;
        result={sums.error,aux,sums.low,sums.high,!sums.nonfinite && std::isfinite(sums.error) &&
                std::isfinite(aux) && !sums.subtract_flags && !sums.square_flags &&
                !sums.error_reduce_flags && !sums.energy_flags && !sums.energy_reduce_flags &&
                !sums.mean_reduce_flags};
    }
    if(!fp.clean())return {};
    return result;
}
}
void bind_metrics(nb::module_& module) {
    const auto numpy=nb::module_::import_("numpy");
    const nb::object minimum=numpy.attr("minimum").attr("reduce"),maximum=numpy.attr("maximum").attr("reduce");
    const bool buffered=nb::cast<bool>(numpy.attr("lib").attr("NumpyVersion")(numpy.attr("__version__")).attr("__lt__")("2.3.0"));
    const auto float_num=slimcv::bindings::dtype::of<float>().num(),double_num=slimcv::bindings::dtype::of<double>().num();
    module.def("metrics_fast_reduce",[numpy,buffered,float_num,double_num](const slimcv::bindings::array& first,const slimcv::bindings::array& second,
        bool single,int normalization,bool raw_range,bool capture_underflow) -> FastResult {
        slimcv::bindings::check_array_storage_with_buffers(first);
        slimcv::bindings::check_array_storage_with_buffers(second);
        const auto rank=first.ndim();
        const auto shape=first.shape();
        if(capture_underflow || normalization<0 || normalization>3 || (raw_range && normalization!=0) ||
           !rank || rank!=second.ndim() || !std::equal(shape,shape+rank,second.shape()))return {};
        const auto size=std::size_t(first.size());
        if(!size)return {};
        const auto dtype=first.dtype(),other_dtype=second.dtype();
        const auto expected=single ? float_num:double_num;
        if(dtype.num()!=expected || other_dtype.num()!=expected ||
           !slimcv::bindings::is_native_byteorder(dtype) ||
           (dtype.ptr()!=other_dtype.ptr() && !slimcv::bindings::is_native_byteorder(other_dtype)))return {};
        const auto first_flags=first.flags();
        const auto common_flags=first_flags&second.flags();
        const auto type=single ? slimcv::PixelType::float32:slimcv::PixelType::float64;
        // An empty shape marks flat storage in the fast kernel. The size is
        // passed separately, so contiguous calls need no shape/stride vectors.
        slimcv::MetricImageView a{first.data(),type,false,false,{},{}};
        slimcv::MetricImageView b{second.data(),type,false,false,{},{}};
        if(!(common_flags&slimcv::bindings::array::c_style)) {
            const auto itemsize=Py_ssize_t(single ? sizeof(float):sizeof(double));
            const auto a_strides=first.strides(),b_strides=second.strides();
            if(a_strides[rank-1]!=itemsize || b_strides[rank-1]!=itemsize)return {};
            // The pinned path uses F traversal for jointly F-contiguous arrays.
            if(common_flags&slimcv::bindings::array::f_style)return {};
            // An auxiliary sum that needs independent K order cannot share
            // the error scan. Extrema are independent of order except zero ties.
            if((normalization==1 || normalization==2) && !(first_flags&slimcv::bindings::array::c_style) &&
               order(first,true)!=order(first,false))return {};
            a.shape.assign(shape,shape+rank);
            b.shape=a.shape;
            a.strides.assign(a_strides,a_strides+rank);
            b.strides.assign(b_strides,b_strides+rank);
        }
        const auto mode=static_cast<slimcv::MetricNormalization>(normalization);
        const auto block=buffered ? nb::cast<std::size_t>(numpy.attr("getbufsize")()):std::size_t{0};
        const optional_gil_release release(size>=metric_gil_threshold);
        return fast_reduce(a,b,size,single,mode,raw_range,block);
    },nb::arg("first").noconvert(),nb::arg("second").noconvert(),nb::arg("single"),
      nb::arg("normalization"),nb::arg("raw_range"),nb::arg("capture_underflow"));
    module.def("metrics_reduce",[numpy,minimum,maximum,buffered](slimcv::bindings::array first,slimcv::bindings::array second,bool single,int normalization,bool capture_underflow,bool scalar_power_double) {
        slimcv::bindings::check_array_storage_with_buffers(first);
        slimcv::bindings::check_array_storage_with_buffers(second);
        if(first.ndim()!=second.ndim())throw nb::value_error("Input images must have the same dimensions.");
        for(Py_ssize_t axis=0;axis<first.ndim();++axis)if(first.shape(axis)!=second.shape(axis))throw nb::value_error("Input images must have the same dimensions.");
        const bool common_c=(first.flags()&second.flags()&slimcv::bindings::array::c_style)!=0;
        const bool common_f=bool(first.flags()&slimcv::bindings::array::f_style) && bool(second.flags()&slimcv::bindings::array::f_style);
        bool dense=common_c;
        if(!dense && common_f) {
            dense=true;
            // The existing traversal retains C order even for a zero
            // stride on a singleton axis of an otherwise F-contiguous array.
            for(Py_ssize_t axis=0;axis<first.ndim();++axis)
                if(first.strides(axis)==0){dense=false;break;}
        }
        // The pinned kernel's reduction tree depends on the element count.
        // A shared dense layout preserves its traversal and avoids row breaks.
        const auto axes=dense ? std::vector<std::size_t>{}:order(first,common_f);
        const auto a=dense ? dense_reduction_view(first):view(first,axes);
        const auto b=dense ? dense_reduction_view(second):view(second,axes);
        const auto mode=static_cast<slimcv::MetricNormalization>(normalization);
        slimcv::MetricImageView normalized;
        bool separate=false;
        if(normalization!=0 && !common_f && !(first.flags()&slimcv::bindings::array::c_style)) {
            const auto true_axes=order(first,true);
            separate=true_axes!=axes;
            if(separate)normalized=view(first,true_axes);
        }
        const auto block=buffered ? nb::cast<std::size_t>(numpy.attr("getbufsize")()):std::size_t{0};
        const auto size=std::size_t(first.size());
        slimcv::MetricSums result;
        {
            const optional_gil_release release(size>=metric_gil_threshold);
            result=slimcv::metric_sums(a,b,single,mode,capture_underflow,scalar_power_double,block);
            if(separate) {
                const auto stats=slimcv::metric_sums(normalized,normalized,single,mode,capture_underflow,false,block);
                result.energy=stats.energy;result.mean=stats.mean;result.low=stats.low;result.high=stats.high;
                result.energy_flags=stats.energy_flags;result.energy_reduce_flags=stats.energy_reduce_flags;result.mean_reduce_flags=stats.mean_reduce_flags;
                result.valid=stats.valid;result.nan=stats.nan;
                result.range_signaling=stats.range_signaling;
            }
        }
        nb::dict out;
        out["error"]=result.error;out["energy"]=result.energy;out["mean"]=result.mean;out["low"]=result.low;out["high"]=result.high;
        out["subtract_flags"]=result.subtract_flags;out["square_flags"]=result.square_flags;out["error_reduce_flags"]=result.error_reduce_flags;
        out["energy_flags"]=result.energy_flags;out["energy_reduce_flags"]=result.energy_reduce_flags;out["mean_reduce_flags"]=result.mean_reduce_flags;
        out["cast0_flags"]=result.cast0_flags;out["cast1_flags"]=result.cast1_flags;
        out["valid"]=result.valid;out["nan"]=result.nan;out["range_signaling"]=result.range_signaling;
        if(normalization==3 && result.nan) {
            // Runtime SIMD reduction order decides whether signaling NaNs
            // survive max/min. Preserve that rare scalar-warning contract
            // through the original compiled C loops; finite data stays fused.
            const auto policy=numpy.attr("errstate")(nb::arg("all")="ignore");policy.attr("__enter__")();
            slimcv::bindings::array prepared = nb::steal<slimcv::bindings::array>(nullptr);
            try {
                if (single) {
                    auto tmp = slimcv::bindings::array_t<float, slimcv::bindings::array::forcecast>::ensure(first);
                    if (!tmp) throw nb::type_error("metrics reduction input required");
                    prepared = std::move(tmp);
                } else {
                    auto tmp = slimcv::bindings::array_t<double, slimcv::bindings::array::forcecast>::ensure(first);
                    if (!tmp) throw nb::type_error("metrics reduction input required");
                    prepared = std::move(tmp);
                }
            } catch(...) {policy.attr("__exit__")(nb::none(),nb::none(),nb::none());throw;}
            policy.attr("__exit__")(nb::none(),nb::none(),nb::none());
            slimcv::bindings::check_array_storage_with_buffers(prepared);
            out["minmax_scalars"]=nb::make_tuple(minimum(prepared,nb::arg("axis")=nb::none()),maximum(prepared,nb::arg("axis")=nb::none()));
        }
        return out;
    });
    module.def("metrics_stage",[numpy](slimcv::bindings::array first,slimcv::bindings::array second,bool single,int operation) {
        slimcv::bindings::check_array_storage_with_buffers(first);
        slimcv::bindings::check_array_storage_with_buffers(second);
        const auto first_dtype=first.dtype(),second_dtype=second.dtype();
        const auto first_ndim=first.ndim(),second_ndim=second.ndim();
        std::vector<Py_ssize_t> first_shape(first.shape(),first.shape()+first_ndim);
        std::vector<Py_ssize_t> first_strides(first.strides(),first.strides()+first_ndim);
        std::vector<Py_ssize_t> second_shape(second.shape(),second.shape()+second_ndim);
        std::vector<Py_ssize_t> second_strides(second.strides(),second.strides()+second_ndim);
        const auto dtype=single ? slimcv::bindings::dtype::of<float>():slimcv::bindings::dtype::of<double>();
        slimcv::bindings::array output = nb::steal<slimcv::bindings::array>(nullptr);
        if(operation==1) {
            // The compiled iterator chooses the same common K-order output
            // layout as the binary ufunc; it performs no pixel operations.
            const auto iterator=numpy.attr("nditer")(nb::make_tuple(first,second,nb::none()),
                nb::arg("flags")=nb::make_tuple("zerosize_ok"),
                nb::arg("op_flags")=nb::make_tuple(nb::make_tuple("readonly"),nb::make_tuple("readonly"),nb::make_tuple("writeonly","allocate")),
                nb::arg("op_dtypes")=nb::make_tuple(first_dtype,second_dtype,dtype));
            output=nb::cast<slimcv::bindings::array>(iterator.attr("operands")[nb::int_(2)]);
        } else output=nb::cast<slimcv::bindings::array>(numpy.attr("empty_like")(first,nb::arg("dtype")=dtype,nb::arg("order")="K",nb::arg("subok")=false));
        slimcv::bindings::revalidate_array(first,first_dtype,first_shape.data(),first_ndim,false,false,false,true,"metrics stage input changed during allocation");
        slimcv::bindings::revalidate_array(second,second_dtype,second_shape.data(),second_ndim,false,false,false,true,"metrics stage input changed during allocation");
        if(!std::equal(first_strides.begin(),first_strides.end(),first.strides()) ||
           !std::equal(second_strides.begin(),second_strides.end(),second.strides()))
            throw nb::value_error("metrics stage input strides changed during allocation");
        if(!output.writeable() || !output.dtype().equal(dtype))
            throw nb::value_error("metrics stage output invalid");
        slimcv::bindings::check_array_storage_with_buffers(output);
        const auto axes=order(output,true);const auto out=view(output,axes);
        const auto broadcast=[&](const slimcv::bindings::array& input) {
            auto result=storage_view(input);
            result.shape.reserve(axes.size());result.strides.reserve(axes.size());
            for(auto axis:axes) {
                const auto logical=Py_ssize_t(axis)-(output.ndim()-input.ndim());
                result.shape.push_back(std::size_t(output.shape(Py_ssize_t(axis))));
                result.strides.push_back(logical<0 || input.shape(logical)==1 ? 0:input.strides(logical));
            }
            return result;
        };
        const auto a=broadcast(first),b=broadcast(second);
        const auto size=std::size_t(output.size());
        unsigned flags;
        {const optional_gil_release release(size>=metric_gil_threshold);flags=slimcv::metric_stage_into(a,b,out,operation,single);}
        return nb::make_tuple(output,flags);
    });
    module.def("metrics_stage_sum",[numpy,buffered](slimcv::bindings::array first,bool single) {
        slimcv::bindings::check_array_storage_with_buffers(first);
        const auto input=view(first,order(first,true));
        const auto block=buffered ? nb::cast<std::size_t>(numpy.attr("getbufsize")()):std::size_t{0};
        const auto size=std::size_t(first.size());
        slimcv::MetricSums result;
        {const optional_gil_release release(size>=metric_gil_threshold);result=slimcv::metric_sums(input,input,single,slimcv::MetricNormalization::mean,true,false,block);}
        return nb::make_tuple(result.mean,result.mean_reduce_flags);
    });
    module.def("metrics_stage_extremum",[minimum,maximum](slimcv::bindings::array first,bool largest) {
        slimcv::bindings::check_array_storage_with_buffers(first);
        return (largest ? maximum:minimum)(first,nb::arg("axis")=nb::none());
    });
    module.def("metrics_raw_range",[](slimcv::bindings::array image) {
        slimcv::bindings::check_array_storage_with_buffers(image);
        const auto size=std::size_t(image.size());
        if(!size)throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
        const auto input=view(image,order(image,false));
        slimcv::MetricRawRange result;
        {const optional_gil_release release(size>=metric_gil_threshold);result=slimcv::metric_raw_range(input);}
        const auto dtype=slimcv::bindings::dtype::from_args(image.dtype().attr("type"));
        slimcv::bindings::array low(dtype,std::vector<Py_ssize_t>{}),high(dtype,std::vector<Py_ssize_t>{});
        std::memcpy(low.mutable_data(),&result.low,std::size_t(image.itemsize()));std::memcpy(high.mutable_data(),&result.high,std::size_t(image.itemsize()));
        return nb::make_tuple(low,high,result.has_nan);
    });
}
