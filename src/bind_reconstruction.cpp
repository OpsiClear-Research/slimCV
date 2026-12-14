#include "slimcv/reconstruction.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include "checked_math.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <array>
#include <atomic>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace slimcv::detail {
bool reconstruction_centered_grid(const ReconstructionFootprint&);
ReconstructionInfo reconstruction_binding_into(const ReconstructionView&,const ReconstructionView&,
    const ReconstructionFootprint&,ReconstructionMethod,const ReconstructionBuffers&,
    ReconstructionZero,ReconstructionQueue);
}
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
std::array<std::atomic<std::uint64_t>,4> counters{};
// Read base slots through NumPy's C API, never subclass attributes. Retain
// and stamp every owner before any scalar conversion or allocation callback.
struct OwnerNode {
    slimcv::bindings::array a;PyObject* base;slimcv::bindings::dtype dtype;const void* data;
    Py_ssize_t bytes;int flags;std::vector<Py_ssize_t> shape,strides;
    explicit OwnerNode(slimcv::bindings::array value):a(std::move(value)),
        base(PyArray_BASE(a.array_ptr())),dtype(a.dtype()),data(a.data()),
        bytes(a.nbytes()),flags(a.flags()),
        shape(a.shape(),a.shape()+a.ndim()),strides(a.strides(),a.strides()+a.ndim()) {}
    void check()const {
        auto* current_base=PyArray_BASE(a.array_ptr());
        if(current_base!=base || a.data()!=data || a.nbytes()!=bytes || !a.dtype().is(dtype) || a.flags()!=flags ||
           !bindings::shapes_equal(a,shape.data(),Py_ssize_t(shape.size())))
            throw nb::value_error("reconstruction buffer metadata changed during conversion");
        for(std::size_t d=0;d<shape.size();++d)if(a.strides(Py_ssize_t(d))!=strides[d])
            throw nb::value_error("reconstruction buffer metadata changed during conversion");
    }
};
struct Owners {
    std::vector<OwnerNode> nodes;
    explicit Owners(slimcv::bindings::array value) {
        bindings::check_array_storage(value);
        for(unsigned depth=0;;++depth) {
            if(depth==64)throw nb::value_error("private reconstruction owner chain is too deep");
            for(const auto& node:nodes)if(node.a.ptr()==value.ptr())throw nb::value_error("private reconstruction owner chain is cyclic");
            nodes.emplace_back(std::move(value));
            auto* base=nodes.back().base;
            if(!base || base==Py_None)break;
            if(!nb::isinstance<slimcv::bindings::array>(nb::handle(base)))throw nb::value_error("private reconstruction requires ndarray-backed storage");
            value=nb::borrow<slimcv::bindings::array>(base);
        }
        check();
    }
    void check()const {
        for(const auto& node:nodes)node.check();
        bindings::check_array_storage(nodes.front().a);
    }
};
struct Input {
    slimcv::bindings::array a;std::vector<std::size_t> shape;std::vector<std::ptrdiff_t> strides;
    slimcv::ReconstructionView v;
    explicit Input(const Owners& owners):a(owners.nodes.front().a) {
        using T=slimcv::ReconstructionType;auto dtype=a.dtype();const auto kind=dtype.kind();const auto bytes=a.itemsize();
        if(kind=='b' && bytes==1)v.type=T::boolean;
        else if(kind=='u' && bytes==1)v.type=T::uint8;else if(kind=='i' && bytes==1)v.type=T::int8;
        else if(kind=='u' && bytes==2)v.type=T::uint16;else if(kind=='i' && bytes==2)v.type=T::int16;
        else if(kind=='u' && bytes==4)v.type=T::uint32;else if(kind=='i' && bytes==4)v.type=T::int32;
        else if(kind=='u' && bytes==8)v.type=T::uint64;else if(kind=='i' && bytes==8)v.type=T::int64;
        else if(kind=='f' && bytes==2)v.type=T::float16;else if(kind=='f' && bytes==4)v.type=T::float32;else if(kind=='f' && bytes==8)v.type=T::float64;
        else throw nb::type_error("reconstruction requires a real supported ndarray dtype");
        for(Py_ssize_t d=0;d<a.ndim();++d){shape.push_back(std::size_t(a.shape(d)));strides.push_back(a.strides(d));}
        v.data=a.data();v.shape={shape.data(),shape.size()};v.strides={strides.data(),strides.size()};
        v.swapped=bytes>1 && !bindings::is_native_byteorder(dtype);
        const auto& root=owners.nodes.back();v.allocation=root.data;v.allocation_bytes=std::size_t(root.bytes);
    }
};
}
void bind_reconstruction(nb::module_& m) {
    m.attr("reconstruction_interface")=slimcv::reconstruction_interface;
    m.attr("reconstruction_capabilities")=slimcv::reconstruction_capabilities;
    m.attr("reconstruction_parallel_flood")=false;
    m.def("reconstruction_counts",[](bool reset){nb::dict out;for(std::size_t i=0;i<2;++i){nb::dict row;row["attempted"]=counters[2*i].load();row["completed"]=counters[2*i+1].load();out[i ? "run" : "ordered"]=row;}if(reset)for(auto& c:counters)c=0;return out;},nb::arg("reset")=false);
    m.def("reconstruction_negative_zero",[](slimcv::bindings::array seed,slimcv::bindings::array mask){Owners sa(seed),sb(mask);Input a(sa),b(sb);sa.check();sb.check();nb::gil_scoped_release release;return slimcv::reconstruction_negative_zero(a.v,b.v);},nb::arg("seed").noconvert(),nb::arg("mask").noconvert());
    m.def("reconstruction_ordered",[](slimcv::bindings::array seed,slimcv::bindings::array mask,int method){++counters[0];Owners sa(seed),sb(mask);Input a(sa),b(sb);sa.check();sb.check();bool result;{nb::gil_scoped_release release;result=slimcv::reconstruction_ordered(a.v,b.v,static_cast<slimcv::ReconstructionMethod>(method));}++counters[1];return result;},nb::arg("seed").noconvert(),nb::arg("mask").noconvert(),nb::arg("method"));
    m.def("reconstruction_run",[](slimcv::bindings::array seed,slimcv::bindings::array mask,slimcv::bindings::array footprint,slimcv::bindings::array offset,int method,nb::object zero,int queue){
        ++counters[2];Owners sa(seed),sb(mask),sf(footprint),so(offset);
        if(!offset.dtype().equal(slimcv::bindings::dtype::of<std::size_t>())||offset.ndim()!=1||!(offset.flags()&slimcv::bindings::array::c_style)||!bindings::is_aligned(offset))
            throw nb::type_error("reconstruction offset must be native contiguous size_t vector");
        slimcv::ReconstructionZero z;
        if (!zero.is_none()) {
            const int negative = PyObject_IsTrue(zero.ptr());
            if (negative < 0) throw nb::python_error();
            z.supplied = true;
            z.negative = negative != 0;
        }
        sa.check();sb.check();sf.check();so.check();Input a(sa),b(sb),fp(sf);sa.check();sb.check();sf.check();so.check();
        auto offsets=slimcv::ReconstructionSpan<const std::size_t>{static_cast<const std::size_t*>(offset.data()),std::size_t(offset.size())};
        slimcv::ReconstructionFootprint f{fp.v,offsets};auto requested=static_cast<slimcv::ReconstructionQueue>(queue);auto r=slimcv::reconstruction_requirements(a.v,b.v,f,requested);
        std::vector<Py_ssize_t> padded;for(std::size_t d=0;d<a.shape.size();++d)padded.push_back(Py_ssize_t(a.shape[d]+fp.shape[d]-1));
        const bool out_f32 = r.output_type==slimcv::ReconstructionType::float32;
        auto dtype=out_f32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        auto out=bindings::empty_c_array(dtype,padded.data(),int(padded.size()));
        const auto word_limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(std::size_t);
        const bool mapless=slimcv::detail::reconstruction_centered_grid(f);
        const auto to_words=mapless ? 0 : r.samples,from_words=mapless ? 0 : r.padded_samples;
        std::size_t words=0;
        for(auto length:{to_words,from_words,r.samples,r.samples,r.bucket_heads})
            if(!slimcv::detail::try_add(words,length,word_limit,words))
                throw std::overflow_error("reconstruction workspace size overflows");
        auto slab=std::make_unique_for_overwrite<std::size_t[]>(words);
        auto neighbors=std::make_unique_for_overwrite<std::ptrdiff_t[]>(r.neighbor_capacity);
        auto run=[&](auto bounds) {
            auto* next=slab.get();
            auto take=[&](std::size_t size) {
                auto* start=next;
                next+=size;
                return slimcv::ReconstructionSpan<std::size_t>{start,size};
            };
            slimcv::ReconstructionBuffers buffers{
                {static_cast<unsigned char*>(out.mutable_data()),std::size_t(out.nbytes())},
                {reinterpret_cast<unsigned char*>(bounds.get()),r.mask_bytes},
                take(to_words),take(from_words),take(r.samples),take(r.samples),take(r.bucket_heads),
                {neighbors.get(),r.neighbor_capacity}};
            sa.check();sb.check();sf.check();so.check();
            nb::gil_scoped_release release;
            return slimcv::detail::reconstruction_binding_into(a.v,b.v,f,static_cast<slimcv::ReconstructionMethod>(method),buffers,z,requested);
        };
        const auto result=out_f32 ? run(std::make_unique_for_overwrite<float[]>(r.samples))
                                  : run(std::make_unique_for_overwrite<double[]>(r.samples));
        ++counters[3];nb::dict info;info["queue"]=int(result.queue);info["preprocessing_workers"]=result.preprocessing_workers;info["preprocessing_simd"]=result.preprocessing_simd;info["parallel_flood"]=result.parallel_flood;
        return nb::make_tuple(std::move(out),info);
    },nb::arg("seed").noconvert(),nb::arg("mask").noconvert(),nb::arg("footprint").noconvert(),nb::arg("offset").noconvert(),nb::arg("method"),nb::arg("zero")=nb::none(),nb::arg("queue")=0);
}
