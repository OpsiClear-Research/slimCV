#include "block_reduce_internal.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
constexpr auto max_rank = bindings::numpy_max_rank;

slimcv::bindings::dtype integer_dtype(bool is_signed, Py_ssize_t bytes) {
    if (is_signed) {
        if (bytes == 1) return slimcv::bindings::dtype::of<std::int8_t>();
        if (bytes == 2) return slimcv::bindings::dtype::of<std::int16_t>();
        if (bytes == 4) return slimcv::bindings::dtype::of<std::int32_t>();
        return slimcv::bindings::dtype::of<std::int64_t>();
    }
    if (bytes == 1) return slimcv::bindings::dtype::of<std::uint8_t>();
    if (bytes == 2) return slimcv::bindings::dtype::of<std::uint16_t>();
    if (bytes == 4) return slimcv::bindings::dtype::of<std::uint32_t>();
    return slimcv::bindings::dtype::of<std::uint64_t>();
}

// NumPy's reduction iterator orders all block-view axes before allocating
// its surviving axes. Zero strides (including unit axes) are ambiguous and
// keep C priority; empty_like(order="K") instead sorts broadcast zeros first.
void reduction_output_strides(const Py_ssize_t* input_strides, bool input_empty,
        const std::vector<std::size_t>& blocks, const Py_ssize_t* output_shape,
        Py_ssize_t itemsize, Py_ssize_t* result) {
    const auto rank=blocks.size();
    if(input_empty) {
        std::fill_n(result,rank,0); // NumPy zero-size owning allocations.
        return;
    }
    const auto axes=2*rank;
    std::size_t order[2*max_rank], magnitude[2*max_rank];
    for(std::size_t i=0;i<rank;++i) {
        const auto stride=input_strides[i];
        const auto absolute=stride<0?std::size_t(-(stride+1))+1:std::size_t(stride);
        magnitude[i]=output_shape[i]==1?0:absolute*blocks[i];
        magnitude[rank+i]=blocks[i]==1?0:absolute;
    }
    for(std::size_t i=0;i<axes;++i)order[i]=axes-1-i;
    for(std::size_t i=1;i<axes;++i) {
        const auto axis=order[i];auto position=i;
        for(auto j=Py_ssize_t(i)-1;j>=0;--j) {
            const auto left=magnitude[axis],right=magnitude[order[j]];
            if(left && right) {
                if(right<=left)break;
                position=std::size_t(j);
            }
        }
        for(auto j=i;j>position;--j)order[j]=order[j-1];
        order[position]=axis;
    }
    auto stride=itemsize;
    for(std::size_t i=0;i<axes;++i)if(const auto axis=order[i];axis<rank) {
        result[axis]=stride;
        if(output_shape[axis]>std::numeric_limits<Py_ssize_t>::max()/stride)
            throw nb::value_error("array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.");
        stride*=output_shape[axis];
    }
}

bool finite_output(const slimcv::bindings::array& output, char code) {
    if(code!='e' && code!='f' && code!='d')return true;
    const auto* p = static_cast<const unsigned char*>(output.data());
    for (Py_ssize_t i=0; i<output.size(); ++i) {
        if (code=='e') {std::uint16_t word;std::memcpy(&word,p+2*i,2);if((word&0x7c00)==0x7c00)return false;}
        if (code=='f') {std::uint32_t word;std::memcpy(&word,p+4*i,4);if((word&0x7f800000)==0x7f800000)return false;}
        if (code=='d') {std::uint64_t word;std::memcpy(&word,p+8*i,8);if((word&0x7ff0000000000000ULL)==0x7ff0000000000000ULL)return false;}
    }
    return true;
}
}

void bind_block_reduce(nb::module_& module) {
    const auto numpy=nb::module_::import_("numpy");
    const auto promoted_bytes=slimcv::bindings::dtype::from_args(numpy.attr("int_")).itemsize();
    module.def("block_reduce_sum", [numpy, promoted_bytes](
        const slimcv::bindings::array& input, const nb::sequence& factors)->nb::object {
        using P = slimcv::PixelType;
        const auto dtype=input.dtype();
        const char code=dtype.char_(); const auto bytes=dtype.itemsize();
        P type; bool half=false, signed_result=false, unsigned_result=false;
        if(code=='?'){type=P::boolean;signed_result=true;}
        else if(code=='e'){type=P::uint16;half=true;}
        else if(code=='f')type=P::float32;
        else if(code=='d')type=P::float64;
        else {
            const char kind=dtype.kind();
            if(kind!='i' && kind!='u')return nb::none();
            signed_result=kind=='i';unsigned_result=kind=='u';
            if(bytes==1)type=signed_result?P::int8:P::uint8;
            else if(bytes==2)type=signed_result?P::int16:P::uint16;
            else if(bytes==4)type=signed_result?P::int32:P::uint32;
            else if(bytes==8)type=signed_result?P::int64:P::uint64;
            else return nb::none();
        }
        // Metadata-bearing integer promotion remains a literal NumPy provider.
        if((signed_result||unsigned_result) && bindings::has_metadata(dtype))return nb::none();
        if(input.ndim()<0 || input.ndim()>max_rank)throw nb::value_error("block reduce rank exceeds maximum");
        const auto rank=std::size_t(input.ndim());
        Py_ssize_t dimensions[max_rank],in_strides[max_rank],output_shape[max_rank],output_strides[max_rank];
        if(rank) {
            std::copy_n(input.shape(),rank,dimensions);
            std::copy_n(input.strides(),rank,in_strides);
        }
        const bool input_empty=input.size()==0;
        if(nb::len(factors)!=rank)throw nb::value_error("one block factor per input axis required");
        std::vector<std::size_t> blocks(rank), native_shape(rank);
        for(std::size_t i=0;i<rank;++i) {
            const auto factor=nb::cast<Py_ssize_t>(factors[i]);
            if(factor<=0 || dimensions[i]%factor)throw nb::value_error("positive block factors must divide padded dimensions");
            blocks[i]=std::size_t(factor);native_shape[i]=std::size_t(dimensions[i]);output_shape[i]=dimensions[i]/factor;
        }
        bindings::revalidate_array(input,dtype,dimensions,Py_ssize_t(rank),false,false,false,false,
                                   "block sum input changed during factor conversion");
        if(rank && !std::equal(in_strides,in_strides+rank,input.strides()))
            throw nb::value_error("block sum input strides changed during factor conversion");
        // Half reductions retain source iterator boundaries only for this
        // unbuffered C-layout domain. Do not normalize unsupported layouts
        // into the admitted domain: the caller replays its literal reducer.
        if(half) {
            if(!(input.flags()&slimcv::bindings::array::c_style) || !bindings::is_native_byteorder(input) ||
               !bindings::is_aligned(input))return nb::none();
            const auto limit=nb::cast<std::size_t>(numpy.attr("getbufsize")());
            std::size_t volume=1;
            for(const auto factor:blocks) {
                if(volume>limit/factor)return nb::none();
                volume*=factor;
            }
        }
        const auto native=bindings::is_native_byteorder(dtype) ? dtype : nb::borrow<slimcv::bindings::dtype>(dtype.attr("newbyteorder")("="));
        slimcv::bindings::array prepared=nb::cast<slimcv::bindings::array>(numpy.attr("ascontiguousarray")(input,nb::arg("dtype")=native));
        // ascontiguousarray promotes rank-zero input to rank one; keep the
        // established logical shape without changing the typed pixel buffer.
        if(rank==0)prepared=nb::cast<slimcv::bindings::array>(prepared.attr("reshape")(nb::tuple()));
        if(!bindings::is_aligned(prepared))
            prepared=nb::cast<slimcv::bindings::array>(numpy.attr("require")(prepared,nb::arg("requirements")=nb::make_tuple("C","A")));
        // NumPy 1 uses C-long promotion (32 bits on Windows); NumPy 2 uses
        // its platform default integer. Native accumulation stays modulo 64.
        const auto integer_bytes=bytes>promoted_bytes?bytes:promoted_bytes;
        const slimcv::bindings::dtype output_dtype=signed_result?slimcv::bindings::dtype::of<std::int64_t>():unsigned_result?slimcv::bindings::dtype::of<std::uint64_t>():native;
        reduction_output_strides(in_strides, input_empty, blocks, output_shape, output_dtype.itemsize(), output_strides);
        auto output=bindings::empty_array(output_dtype,output_shape,output_strides,int(rank));
        if(!(output.flags()&slimcv::bindings::array::c_style) && !(output.flags()&slimcv::bindings::array::f_style))return nb::none();
        // Conversion and allocation can invoke callbacks. This is the final
        // established-buffer check before native reads, with no Python inside.
        bindings::check_array_storage(prepared);
        if(std::size_t(prepared.ndim())!=rank || !std::equal(dimensions,dimensions+rank,prepared.shape()) ||
           prepared.dtype().char_()!=code || prepared.itemsize()!=bytes ||
           !(prepared.flags()&slimcv::bindings::array::c_style) || !bindings::is_native_byteorder(prepared) ||
           !bindings::is_aligned(prepared))
            throw nb::value_error("block sum input changed during allocation");
        std::vector<std::size_t> strides(output.strides(),output.strides()+output.ndim());
        const slimcv::detail::BlockReduceInput view{prepared.data(),type,half,std::move(native_shape)};
        void* target=output.mutable_data();
        unsigned status;
        {nb::gil_scoped_release release;status=slimcv::detail::block_reduce_sum(view,blocks,target,strides);}
        if(status || !finite_output(output,code))return nb::none();
        if((signed_result||unsigned_result) && integer_bytes<8) {
            const slimcv::bindings::dtype narrowed=integer_dtype(signed_result, integer_bytes);
            reduction_output_strides(in_strides, input_empty, blocks, output_shape, narrowed.itemsize(), output_strides);
            auto result=bindings::empty_array(narrowed,output_shape,output_strides,int(rank));
            numpy.attr("copyto")(result, output, nb::arg("casting")="unsafe");
            return result;
        }
        return output;
    },nb::arg("image").noconvert(),nb::arg("factors"));
}
