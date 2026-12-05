#include "slimcv/colocalization.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/unique_ptr.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace nb = nanobind;
namespace slimcv {
std::array<std::uint64_t,3> coloc_intersection_strided(const ColocView&,const ColocView&,
    const ColocView*,unsigned);
std::array<std::uint64_t,3> coloc_intersection_dense(const void*,const void*,std::size_t,ColocType,ColocType);
std::array<std::uint64_t,3> coloc_intersection_reverse_rows(const void*,const void*,std::size_t,std::size_t);
int coloc_contiguous_manders(const void*,const void*,std::size_t,ColocType,ColocReductionPlan,
                             bool,std::array<ColocScalar,3>&);
int coloc_finite_min_negative(const ColocView&);
ColocScalar coloc_product_sum(const ColocView&,const ColocView*,ColocReductionPlan);
int coloc_dense_manders(const ColocView&,const ColocView&,const ColocView*,ColocReductionPlan,
                        bool,std::array<ColocScalar,3>&);
}
namespace {
using Type=slimcv::ColocType;
using View=slimcv::ColocView;
constexpr auto size_limit=std::size_t(std::numeric_limits<Py_ssize_t>::max());
std::size_t checked_product(std::size_t a,std::size_t b) {
    if(b && a>size_limit/b)throw nb::value_error("colocalization allocation size overflows");
    return a*b;
}
std::optional<nb::gil_scoped_release> release_large(Py_ssize_t elements) {
    if(elements>=4096)return std::optional<nb::gil_scoped_release>(std::in_place);
    return {};
}

// Direct ndarray C slots only: Python .base/.shape/.dtype properties are never
// called. Retain every owner and a builtin-buffer export through every stage.
// Concurrent external writes/resize while the GIL is released are a caller
// precondition; callback-driven changes while held are checked before reads.
class Owner {
    struct Stamp {
        slimcv::bindings::array array;
        void* data;
        PyObject* base;
        PyArray_Descr* dtype;
        int flags;
        Py_ssize_t item;
        std::size_t rank;
        std::array<Py_ssize_t,8> local_shape{},local_strides{};
        std::vector<Py_ssize_t> large;
        Py_ssize_t* shape(){return large.empty() ? local_shape.data():large.data();}
        Py_ssize_t* strides(){return large.empty() ? local_strides.data():large.data()+rank;}
        const Py_ssize_t* shape()const{return large.empty() ? local_shape.data():large.data();}
        const Py_ssize_t* strides()const{return large.empty() ? local_strides.data():large.data()+rank;}
    };
    struct Lease {
        Py_buffer value{};
        ~Lease(){if(value.obj)PyBuffer_Release(&value);}
    };
    std::vector<std::unique_ptr<Lease>> leases_;
    std::vector<Stamp> stamps_;
    std::vector<nb::object> owners_;
    std::uintptr_t allocation_=0;
    std::size_t bytes_=0;

    static std::size_t count(const Stamp& stamp) {
        const auto* shape=stamp.shape();
        for(std::size_t i=0;i<stamp.rank;++i)if(shape[i]<0)throw nb::value_error("colocalization negative array extent");
        if(std::find(shape,shape+stamp.rank,0)!=shape+stamp.rank)return 0;
        std::size_t result=1;
        for(std::size_t i=0;i<stamp.rank;++i)result=checked_product(result,std::size_t(shape[i]));
        return result;
    }
public:
    Owner(const slimcv::bindings::array& input,const nb::object& mmap_type) {
        nb::object current=input;
        for(unsigned depth=0;depth<64;++depth) {
            if(std::any_of(owners_.begin(),owners_.end(),[&](const auto& old){return old.ptr()==current.ptr();}))
                throw nb::value_error("colocalization array owner cycle");
            owners_.push_back(current);
            if(PyMemoryView_Check(current.ptr())) {
                // A memoryview alone does not certify its exporter: an ndarray
                // exporter can be resized with refcheck=False while the old
                // memoryview keeps its stale pointer. Pin its export AND follow
                // the direct C owner to stamp the actual allocation as well.
                auto lease=std::make_unique<Lease>();
                if(PyObject_GetBuffer(current.ptr(),&lease->value,PyBUF_SIMPLE)<0)throw nb::python_error();
                leases_.push_back(std::move(lease));
                auto* base=PyMemoryView_GET_BASE(current.ptr());
                if(!base)throw nb::value_error("colocalization requires a bounded memoryview exporter");
                current=nb::borrow<nb::object>(base);continue;
            }
            if(!nb::isinstance<slimcv::bindings::array>(current)) {
                const bool trusted=PyBytes_CheckExact(current.ptr()) || PyByteArray_CheckExact(current.ptr()) ||
                    Py_TYPE(current.ptr())==reinterpret_cast<PyTypeObject*>(mmap_type.ptr());
                if(!trusted)throw nb::value_error("colocalization requires a bounded ndarray or builtin-buffer owner");
                auto lease=std::make_unique<Lease>();
                if(PyObject_GetBuffer(current.ptr(),&lease->value,PyBUF_SIMPLE)<0)throw nb::python_error();
                if(lease->value.len<0)throw nb::value_error("colocalization invalid buffer extent");
                allocation_=reinterpret_cast<std::uintptr_t>(lease->value.buf);
                bytes_=std::size_t(lease->value.len);leases_.push_back(std::move(lease));check_extent();return;
            }
            auto array=nb::borrow<slimcv::bindings::array>(current);
            const auto* raw=array.array_ptr();
            if(array.ndim()<0 || array.ndim()>Py_ssize_t(slimcv::colocalization_max_rank))
                throw nb::value_error("colocalization array rank exceeds bound");
            Stamp stamp{array,PyArray_DATA(raw),PyArray_BASE(raw),PyArray_DESCR(raw),PyArray_FLAGS(raw),
                        array.itemsize(),std::size_t(array.ndim()),{},{},{}};
            if(stamp.item<0)throw nb::value_error("colocalization negative element size");
            if(stamp.rank>stamp.local_shape.size())stamp.large.resize(2*stamp.rank);
            for(std::size_t axis=0;axis<stamp.rank;++axis) {
                stamp.shape()[axis]=array.shape(axis);stamp.strides()[axis]=array.strides(axis);
            }
            count(stamp);stamps_.push_back(std::move(stamp));
            if(auto* base=PyArray_BASE(raw)){current=nb::borrow<nb::object>(base);continue;}
            const int flags=PyArray_FLAGS(raw);
            if(!(flags&NPY_ARRAY_OWNDATA) || !(flags&(NPY_ARRAY_C_CONTIGUOUS|NPY_ARRAY_F_CONTIGUOUS)))
                throw nb::value_error("colocalization requires an owned contiguous root allocation");
            allocation_=reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
            bytes_=checked_product(count(stamps_.back()),std::size_t(stamps_.back().item));check_extent();return;
        }
        throw nb::value_error("colocalization owner chain exceeds bound");
    }
    void check()const {
        for(const auto& stamp:stamps_) {
            const auto* raw=stamp.array.array_ptr();
            if(PyArray_DATA(raw)!=stamp.data || PyArray_BASE(raw)!=stamp.base || PyArray_DESCR(raw)!=stamp.dtype ||
                PyArray_FLAGS(raw)!=stamp.flags || stamp.array.itemsize()!=stamp.item || stamp.array.ndim()!=Py_ssize_t(stamp.rank))
                throw nb::value_error("colocalization owner metadata changed during the call");
            for(Py_ssize_t axis=0;axis<stamp.array.ndim();++axis)
                if(stamp.array.shape(axis)!=stamp.shape()[axis] || stamp.array.strides(axis)!=stamp.strides()[axis])
                    throw nb::value_error("colocalization owner metadata changed during the call");
        }
    }
private:
    void check_extent()const {
        const auto limit=std::numeric_limits<std::uintptr_t>::max();
        if((bytes_ && !allocation_) || bytes_>limit-allocation_)throw nb::value_error("colocalization owner allocation overflows");
        for(const auto& stamp:stamps_) {
            if(!count(stamp))continue;
            std::uintptr_t negative=0,positive=0;
            for(std::size_t axis=0;axis<stamp.rank;++axis) {
                const auto stride=stamp.strides()[axis];
                const auto magnitude=stride<0 ? std::uintptr_t(-(stride+1))+1:std::uintptr_t(stride);
                const auto length=std::uintptr_t(stamp.shape()[axis]-1);
                auto& extent=stride<0 ? negative:positive;
                if(length && magnitude>(limit-extent)/length)throw nb::value_error("colocalization byte extent overflows");
                extent+=length*magnitude;
            }
            const auto data=reinterpret_cast<std::uintptr_t>(stamp.data),item=std::uintptr_t(stamp.item);
            if(negative>data || positive>limit-data || item>limit-data-positive || data-negative<allocation_ ||
                data+positive+item>allocation_+bytes_)
                throw nb::value_error("colocalization array escapes its current owner allocation");
        }
    }
public:
    const void* allocation()const{return reinterpret_cast<const void*>(allocation_);}
    std::size_t bytes()const{return bytes_;}
};

class Guards {
    nb::object mmap_type_;
    std::vector<slimcv::bindings::array> arrays_;
    std::vector<std::unique_ptr<Owner>> owners_;
public:
    explicit Guards(nb::object mmap_type):mmap_type_(std::move(mmap_type)){}
    Guards(const Guards&)=delete;
    Guards& operator=(const Guards&)=delete;
    Owner& add(const slimcv::bindings::array& input) {
        for(std::size_t i=0;i<arrays_.size();++i)if(arrays_[i].ptr()==input.ptr())return *owners_[i];
        auto owner=std::make_unique<Owner>(input,mmap_type_);
        arrays_.push_back(input);owners_.push_back(std::move(owner));return *owners_.back();
    }
    void check()const{for(const auto& owner:owners_)owner->check();}
};

bool real_dtype(const slimcv::bindings::dtype& dtype,Type& result) {
    if(dtype.has_fields())return false;
    // Only NumPy's legacy builtin real descriptors. A user DType with the same
    // kind/itemsize must not inherit the builtin loop contract. NPY_HALF=23 is
    // the stable public NumPy1/2 legacy type number; LONGDOUBLE is not float64.
    const int number=dtype.num();
    if(!((number>=0 && number<=12) || number==23))return false;
    const auto size=dtype.itemsize();
    switch(dtype.kind()) {
    case 'b':if(size==1){result=Type::boolean;return true;}return false;
    case 'u':
        if(size==1)result=Type::uint8;else if(size==2)result=Type::uint16;
        else if(size==4)result=Type::uint32;else if(size==8)result=Type::uint64;else return false;
        return true;
    case 'i':
        if(size==1)result=Type::int8;else if(size==2)result=Type::int16;
        else if(size==4)result=Type::int32;else if(size==8)result=Type::int64;else return false;
        return true;
    case 'f':
        if(size==2)result=Type::float16;else if(size==4)result=Type::float32;else if(size==8)result=Type::float64;else return false;return true;
    default:return false;
    }
}
bool real_type(const slimcv::bindings::array& array,Type& result) {return real_dtype(array.dtype(),result);}

// Authenticate a C-contiguous span without following arbitrary owner objects.
// The caller holds the GIL and enters no Python callbacks before the scan.
bool dense_bytes(const PyArrayObject* array,std::size_t item,std::size_t& bytes,
                 std::size_t* reversed_row=nullptr) {
    const int ndim=PyArray_NDIM(array);
    if(ndim<0 || ndim>int(slimcv::colocalization_max_rank))return false;
    const auto* dimensions=PyArray_DIMS(array);
    const auto* strides=PyArray_STRIDES(array);
    if(ndim && (!dimensions || !strides))return false;
    bytes=item;
    for(int axis=ndim;axis-->0;) {
        const auto length=dimensions[axis];
        if(length<=0)return false;
        if(length>1) {
            if(std::size_t(length)>size_limit/bytes)return false;
            const auto stride=Py_ssize_t(bytes);
            if(strides[axis]!=stride) {
                if(!reversed_row || axis!=0 || strides[axis]!=-stride)return false;
                *reversed_row=bytes;
            }
        }
        bytes*=std::size_t(length);
    }
    const auto data=reinterpret_cast<std::uintptr_t>(PyArray_DATA(array));
    return data && bytes<=std::numeric_limits<std::uintptr_t>::max()-data;
}
struct DenseSpan {
    const void* data;
    std::size_t size;
    Type type;
    std::size_t reversed_row=0;
};
bool dense_span(const PyArrayObject* raw,DenseSpan& span,bool reverse_bool=false) {
    const int flags=PyArray_FLAGS(raw);
    if(!(flags&NPY_ARRAY_ALIGNED))return false;
    const bool reversed=reverse_bool && !(flags&NPY_ARRAY_C_CONTIGUOUS);
    if(!(flags&NPY_ARRAY_C_CONTIGUOUS) && !reversed)return false;
    const auto dtype=nb::borrow<slimcv::bindings::dtype>(reinterpret_cast<PyObject*>(PyArray_DESCR(raw)));
    if(!real_dtype(dtype,span.type) || span.type==Type::float16 ||
       (reversed && span.type!=Type::boolean))return false;
    const auto order=dtype.byteorder();
    const std::uint16_t one=1;
    const bool little=*reinterpret_cast<const unsigned char*>(&one)!=0;
    if((order=='>' && little) || (order=='<' && !little))return false;
    const auto item=slimcv::coloc_itemsize(span.type);
    std::size_t bytes;
    const auto data=reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
    if(!dense_bytes(raw,item,bytes,reversed ? &span.reversed_row:nullptr) || data%item)return false;
    auto* owner=PyArray_BASE(raw);
    if(reversed && (!owner || !span.reversed_row || bytes-span.reversed_row>data))return false;
    if(owner) {
        if(Py_TYPE(owner)!=&PyArray_Type)return false;
        const auto* root=reinterpret_cast<const PyArrayObject*>(owner);
        constexpr int root_flags=NPY_ARRAY_OWNDATA|NPY_ARRAY_C_CONTIGUOUS;
        if(PyArray_BASE(root) || (PyArray_FLAGS(root)&root_flags)!=root_flags)return false;
        const auto root_item=slimcv::bindings::numpy_detail::descr_elsize(PyArray_DESCR(root));
        std::size_t root_bytes;
        if(root_item<=0 || !dense_bytes(root,std::size_t(root_item),root_bytes))return false;
        const auto first=reversed ? data-(bytes-span.reversed_row):data;
        const auto base=reinterpret_cast<std::uintptr_t>(PyArray_DATA(root));
        if(first<base || first-base>root_bytes || bytes>root_bytes-(first-base))return false;
    } else if(!(flags&NPY_ARRAY_OWNDATA))return false;
    span.data=PyArray_DATA(raw);
    span.size=bytes/item;
    return true;
}
bool dense_pair(nb::handle a,nb::handle b,DenseSpan& first,DenseSpan& second,bool reverse_bool=false) {
    if(Py_TYPE(a.ptr())!=&PyArray_Type || Py_TYPE(b.ptr())!=&PyArray_Type)return false;
    const auto* x=reinterpret_cast<const PyArrayObject*>(a.ptr());
    const auto* y=reinterpret_cast<const PyArrayObject*>(b.ptr());
    const int ndim=PyArray_NDIM(x);
    if(ndim!=PyArray_NDIM(y) || !dense_span(x,first) || !dense_span(y,second,reverse_bool && first.type==Type::boolean))return false;
    const auto* x_dims=PyArray_DIMS(x);
    const auto* y_dims=PyArray_DIMS(y);
    for(int axis=0;axis<ndim;++axis)if(x_dims[axis]!=y_dims[axis])return false;
    return true;
}

const char* dtype_name(Type type) {
    switch(type) {
    case Type::boolean:return "bool";case Type::uint8:return "uint8";case Type::int8:return "int8";
    case Type::uint16:return "uint16";case Type::int16:return "int16";
    case Type::uint32:return "uint32";case Type::int32:return "int32";
    case Type::uint64:return "uint64";case Type::int64:return "int64";
    case Type::float16:return "float16";case Type::float32:return "float32";case Type::float64:return "float64";
    }throw nb::value_error("unknown colocalization dtype");
}
struct Input {
    std::array<std::size_t,slimcv::colocalization_max_rank> shape;
    std::array<std::ptrdiff_t,slimcv::colocalization_max_rank> strides;
    View value;
    Input(Guards& guards,const slimcv::bindings::array& input,Type type) {
        auto& owner=guards.add(input);
        const auto rank=std::size_t(input.ndim());
        for(std::size_t axis=0;axis<rank;++axis){shape[axis]=std::size_t(input.shape(axis));strides[axis]=input.strides(axis);}
        const std::uint16_t one=1;const bool little=*reinterpret_cast<const unsigned char*>(&one)!=0;
        const auto order=input.dtype().byteorder();
        value={input.data(),owner.allocation(),owner.bytes(),{shape.data(),rank},
               {strides.data(),rank},type,(order=='>' && little)||(order=='<' && !little)};
    }
};
slimcv::bindings::array output(Guards& guards,const Input& input,const slimcv::ColocOrder& order,Type type) {
    std::vector<Py_ssize_t> shape(input.shape.begin(),input.shape.begin()+order.rank),strides(shape.size(),0);
    std::size_t stride=slimcv::coloc_itemsize(type);
    for(std::size_t i=0;i<order.rank;++i) {
        const auto axis=order.axes[i];strides[axis]=Py_ssize_t(stride);
        stride=checked_product(stride,std::max(input.shape[axis],std::size_t(1)));
    }
    // Dtype construction and NumPy allocation can run Python finalizers. The
    // entry point checks the complete owner set after these allocations and
    // obtaining the writable buffer, immediately before its next pixel read.
    slimcv::bindings::array result(slimcv::bindings::dtype(dtype_name(type)),shape,strides);
    guards.add(result);return result;
}
slimcv::ColocBuffer buffer(slimcv::bindings::array& array) {
    if(array.nbytes()<0)throw nb::value_error("colocalization negative output bytes");
    return {array.mutable_data(),std::size_t(array.nbytes())};
}
nb::object scalar(const slimcv::ColocScalar& value,const slimcv::bindings::dtype& dtype) {
    // NumPy's scalar constructor consumes exact raw storage; it is not float().
    std::array<unsigned char,8> raw{};
    const auto item=slimcv::coloc_itemsize(value.type);
    if(item==2){const auto bits=std::uint16_t(value.bits);std::memcpy(raw.data(),&bits,2);}
    else if(item==4){const auto bits=std::uint32_t(value.bits);std::memcpy(raw.data(),&bits,4);}
    else if(item==8)std::memcpy(raw.data(),&value.bits,8);
    else raw[0]=static_cast<unsigned char>(value.bits);
    auto result=nb::steal<nb::object>(PyArray_Scalar(raw.data(),dtype.descr(),nullptr));
    if(!result)throw nb::python_error();
    return result;
}
nb::object scalar(const slimcv::ColocScalar& value) {
    return scalar(value,slimcv::bindings::dtype(dtype_name(value.type)));
}
nb::object number_result(PyObject* result) {
    if(!result)throw nb::python_error();
    return nb::steal<nb::object>(result);
}
slimcv::ColocReductionPlan reduction(int profile,std::size_t buffer_elements) {
    if(profile!=1 && profile!=2)throw nb::value_error("colocalization requires an audited NumPy profile");
    return {profile==1 ? slimcv::ColocProfile::numpy_1244:slimcv::ColocProfile::numpy_254,buffer_elements};
}
}

void bind_colocalization(nb::module_& module) {
    const nb::object mmap_type=nb::module_::import_("mmap").attr("mmap");
    nb::class_<Guards>(module,"ColocalizationGuards")
        .def(nb::new_([mmap_type](){return std::make_unique<Guards>(mmap_type);}))
        .def("add",[](Guards& guards,slimcv::bindings::array array){guards.add(array);guards.check();},nb::arg("array").noconvert())
        .def("check",&Guards::check);
    module.attr("colocalization_interface")=slimcv::colocalization_interface;
    module.def("coloc_contiguous_intersection",[](nb::handle a,nb::handle b)->nb::object {
        DenseSpan first,second;
        if(!dense_pair(a,b,first,second,true))return nb::none();
        std::array<std::uint64_t,3> counts;
        {
            // The caller already excludes concurrent external writes/resizes.
            auto release=release_large(Py_ssize_t(first.size));
            counts=second.reversed_row
                ? slimcv::coloc_intersection_reverse_rows(first.data,second.data,first.size,second.reversed_row)
                : slimcv::coloc_intersection_dense(first.data,second.data,first.size,first.type,second.type);
        }
        if(counts[2])return nb::none();
        return nb::make_tuple(counts[0],counts[1]);
    });
    module.def("coloc_contiguous_manders",
        [f32=slimcv::bindings::dtype::of<float>(),f64=slimcv::bindings::dtype::of<double>(),half=nb::float_(0.5)](
            nb::handle a,nb::handle b,int profile,std::size_t buffer_elements,bool overlap)->nb::object {
            DenseSpan first,second;
            if(!dense_pair(a,b,first,second) ||
               (first.type!=Type::float32 && first.type!=Type::float64) ||
               second.type!=(overlap ? first.type:Type::boolean))return nb::bool_(false);
            const auto plan=reduction(profile,buffer_elements);
            std::array<slimcv::ColocScalar,3> values;
            int status;
            {
                auto release=release_large(Py_ssize_t(first.size));
                status=slimcv::coloc_contiguous_manders(first.data,second.data,first.size,
                                                           first.type,plan,overlap,values);
            }
            if(status==0)return nb::none();
            if(status==1)throw nb::value_error(overlap ? "image0 contains negative values":"image contains negative values");
            if(status==2)throw nb::value_error("image1 contains negative values");
            const auto& dtype=first.type==Type::float32 ? f32:f64;
            if(!overlap) {
                const auto magnitude=first.type==Type::float32 ? 0x7fffffffULL:0x7fffffffffffffffULL;
                if(!(values[0].bits&magnitude))return nb::int_(0);
            }
            const auto first_sum=scalar(values[0],dtype),second_sum=scalar(values[1],dtype);
            if(!overlap)return number_result(PyNumber_TrueDivide(second_sum.ptr(),first_sum.ptr()));

            // Retain NumPy's exact scalar promotion and power implementation.
            const auto product=number_result(PyNumber_Multiply(first_sum.ptr(),second_sum.ptr()));
            const auto denominator=number_result(PyNumber_Power(product.ptr(),half.ptr(),Py_None));
            const auto numerator=scalar(values[2],dtype);
            return number_result(PyNumber_TrueDivide(numerator.ptr(),denominator.ptr()));
        });
    module.def("coloc_dense_intersection",[mmap_type](const slimcv::bindings::array& a,const slimcv::bindings::array& b,const nb::object& mask)->nb::object {
        const bool masked=!mask.is_none();
        if(masked && !nb::isinstance<slimcv::bindings::array>(mask))return nb::none();
        const auto selection=masked ? nb::borrow<slimcv::bindings::array>(mask):a;
        const slimcv::bindings::array* arrays[]={&a,&b,&selection};
        unsigned integers=0;
        const unsigned count=masked ? 3 : 2;
        for(unsigned i=0;i<count;++i) {
            const auto& array=*arrays[i];
            if(array.ndim()!=a.ndim())return nb::none();
            const auto number=array.dtype().num();
            if(number==1 || number==2)integers|=1u<<i;
            else if(number!=0)return nb::none();
            for(Py_ssize_t axis=0;axis<a.ndim();++axis)
                if(array.shape(axis)!=a.shape(axis))return nb::none();
        }
        Guards guards(mmap_type);
        std::array<std::uint64_t,3> counts;
        try {
            const auto type=[&](unsigned i){return integers&(1u<<i) ? Type::uint8:Type::boolean;};
            Input first(guards,a,type(0)),second(guards,b,type(1));
            std::optional<Input> roi;
            if(masked)roi.emplace(guards,selection,type(2));
            guards.check();
            auto release=release_large(a.size());
            counts=slimcv::coloc_intersection_strided(first.value,second.value,
                roi ? &roi->value:nullptr,integers);
        } catch (const nanobind::builtin_exception& ) {
            // Replay the staged route to keep invalid binary controls and
            // owner errors in argument order.
            return nb::none();
        }
        if(counts[2])return nb::none();
        return nb::make_tuple(counts[0],counts[1]);
    },nb::arg("image0").noconvert(),nb::arg("image1").noconvert(),nb::arg("mask"));
    const auto bind_manders=[mmap_type](bool overlap) {
        return [mmap_type,overlap](const slimcv::bindings::array& a,const slimcv::bindings::array& b,const nb::object& mask,
                                   int profile,std::size_t buffer_elements)->nb::object {
            const bool masked=!mask.is_none();
            if(masked && !nb::isinstance<slimcv::bindings::array>(mask))return nb::none();
            const auto selection=masked ? nb::borrow<slimcv::bindings::array>(mask):a;
            Type type,other;
            if(!real_type(a,type) || (type!=Type::float32 && type!=Type::float64) ||
                !real_type(b,other) || other!=(overlap ? type:Type::boolean) ||
                (masked && selection.dtype().num()!=0))return nb::none();
            const auto plan=reduction(profile,buffer_elements);
            Guards guards(mmap_type);
            std::array<slimcv::ColocScalar,3> values;
            int status;
            try {
                Input first(guards,a,type),second(guards,b,other);
                std::optional<Input> roi;
                if(masked)roi.emplace(guards,selection,Type::boolean);
                guards.check();
                {
                    auto release=release_large(a.size());
                    status=slimcv::coloc_dense_manders(first.value,second.value,
                        roi ? &roi->value:nullptr,plan,overlap,values);
                }
                guards.check();
            } catch (const nanobind::builtin_exception& ) {
                return nb::none();
            } catch(const slimcv::ColocProviderRequired&) {
                return nb::none();
            } catch(const std::invalid_argument&) {
                // Direct private callers can supply mismatched shapes.
                return nb::none();
            }
            if(status==0)return nb::none();
            if(status==1)throw nb::value_error(overlap ? "image0 contains negative values":"image contains negative values");
            if(status==2)throw nb::value_error("image1 contains negative values");
            nb::tuple result;
            if(overlap)result=nb::make_tuple(scalar(values[0]),scalar(values[1]),scalar(values[2]));
            else result=nb::make_tuple(scalar(values[0]),scalar(values[1]));
            guards.check();
            return result;
        };
    };
    module.def("coloc_dense_manders_coloc",bind_manders(false),
        nb::arg("image0").noconvert(),nb::arg("image1").noconvert(),nb::arg("mask"),
        nb::arg("profile"),nb::arg("buffer_elements"));
    module.def("coloc_dense_manders_overlap",bind_manders(true),
        nb::arg("image0").noconvert(),nb::arg("image1").noconvert(),nb::arg("mask"),
        nb::arg("profile"),nb::arg("buffer_elements"));
    module.def("coloc_binary",[](Guards& guards,slimcv::bindings::array array)->nb::object {
        guards.add(array);Type type;if(!real_type(array,type))return nb::none();
        Input input(guards,array,type);slimcv::ColocPredicate valid;
        bool finite;guards.check();{auto release=release_large(array.size());
            finite=slimcv::coloc_all_finite(input.value);
            if(finite)valid=slimcv::coloc_binary_valid(input.value);
        }
        if(!finite)return nb::none();
        if(!valid.value)return nb::make_tuple(false,nb::none());
        const auto order=slimcv::coloc_keep_order(input.value);
        auto result=output(guards,input,order,Type::boolean);const auto target=buffer(result);
        guards.check();{auto release=release_large(array.size());slimcv::coloc_binary_into(input.value,order,target);}
        return nb::make_tuple(true,result);
    },nb::arg("guards"),nb::arg("array").noconvert());
    module.def("coloc_count",[](Guards& guards,slimcv::bindings::array array){
        Input input(guards,array,Type::boolean);
        if(array.dtype().kind()!='b' || array.itemsize()!=1)throw nb::type_error("colocalization count requires bool");
        std::uint64_t result;guards.check();{auto release=release_large(array.size());result=slimcv::coloc_count_nonzero(input.value);}return result;
    },nb::arg("guards"),nb::arg("array").noconvert());
    module.def("coloc_joint_count",[](Guards& guards,slimcv::bindings::array a,slimcv::bindings::array b){
        if(a.dtype().kind()!='b' || a.itemsize()!=1 || b.dtype().kind()!='b' || b.itemsize()!=1)throw nb::type_error("colocalization joint count requires bool");
        Input first(guards,a,Type::boolean),second(guards,b,Type::boolean);
        std::uint64_t result;guards.check();{auto release=release_large(a.size());result=slimcv::coloc_joint_count(first.value,second.value);}return result;
    },nb::arg("guards"),nb::arg("image0").noconvert(),nb::arg("image1").noconvert());
    module.def("coloc_min_negative",[](Guards& guards,slimcv::bindings::array array)->nb::object {
        guards.add(array);Type type;if(!real_type(array,type))return nb::none();
        Input input(guards,array,type);int result;
        guards.check();{auto release=release_large(array.size());result=slimcv::coloc_finite_min_negative(input.value);}
        if(result<0)return nb::none();
        return nb::bool_(result!=0);
    },nb::arg("guards"),nb::arg("array").noconvert());
    module.def("coloc_gather",[](Guards& guards,slimcv::bindings::array array,slimcv::bindings::array mask)->nb::object {
        guards.add(array);guards.add(mask);Type type;if(!real_type(array,type))return nb::none();
        if(mask.dtype().kind()!='b' || mask.itemsize()!=1)throw nb::type_error("colocalization gather requires bool mask");
        Input input(guards,array,type),selection(guards,mask,Type::boolean);std::uint64_t selected;
        guards.check();{auto release=release_large(array.size());selected=slimcv::coloc_count_nonzero(selection.value);}
        if(selected>size_limit)throw nb::value_error("colocalization gather size overflows");
        slimcv::bindings::array result(array.dtype(),std::vector<Py_ssize_t>{Py_ssize_t(selected)});
        guards.add(result);const auto target=buffer(result);guards.check();
        {auto release=release_large(array.size());slimcv::coloc_gather_into(input.value,selection.value,target,std::size_t(selected));}
        return result;
    },nb::arg("guards"),nb::arg("array").noconvert(),nb::arg("mask").noconvert());
    module.def("coloc_sum",[](Guards& guards,slimcv::bindings::array array,int profile,std::size_t buffer_elements)->nb::object {
        guards.add(array);Type type;if(!real_type(array,type))return nb::none();
        Input input(guards,array,type);const auto plan=reduction(profile,buffer_elements);
        slimcv::ColocScalar result;guards.check();
        try {auto release=release_large(array.size());result=slimcv::coloc_sum(input.value,plan);}
        catch(const slimcv::ColocProviderRequired&){return nb::none();}
        auto boxed=scalar(result);guards.check();return nb::make_tuple(boxed,result.fp_status);
    },nb::arg("guards"),nb::arg("array").noconvert(),nb::arg("profile"),nb::arg("buffer_elements"));
    module.def("coloc_product_sum",[](Guards& guards,const slimcv::bindings::array& a,const nb::object& second,
        int profile,std::size_t buffer_elements)->nb::object {
        Type type;
        if(!real_type(a,type) || (type!=Type::float32 && type!=Type::float64))return nb::none();
        Input first(guards,a,type);
        std::optional<Input> other;
        if(!second.is_none()) {
            if(!nb::isinstance<slimcv::bindings::array>(second))return nb::none();
            auto b=nb::borrow<slimcv::bindings::array>(second);
            Type btype;
            if(!real_type(b,btype) || (btype!=type && btype!=Type::boolean))return nb::none();
            other.emplace(guards,b,btype);
        }
        const auto plan=reduction(profile,buffer_elements);
        slimcv::ColocScalar result;
        guards.check();
        try {
            auto release=release_large(a.size());
            result=slimcv::coloc_product_sum(first.value,other ? &other->value:nullptr,plan);
        } catch(const slimcv::ColocProviderRequired&) {return nb::none();}
        auto boxed=scalar(result);guards.check();return boxed;
    },nb::arg("guards"),nb::arg("image0").noconvert(),nb::arg("image1"),nb::arg("profile"),nb::arg("buffer_elements"));
    module.def("coloc_product",[](Guards& guards,slimcv::bindings::array a,nb::object second)->nb::object {
        guards.add(a);Type type;if(!real_type(a,type))return nb::none();
        Input first(guards,a,type);std::unique_ptr<Input> other;
        if(!second.is_none()) {
            if(!nb::isinstance<slimcv::bindings::array>(second))throw nb::type_error("colocalization product requires an ndarray");
            auto b=nb::borrow<slimcv::bindings::array>(second);guards.add(b);Type btype;
            if(!real_type(b,btype) || (btype!=type && btype!=Type::boolean))return nb::none();
            other=std::make_unique<Input>(guards,b,btype);
        }
        const auto order=other ? slimcv::coloc_keep_order(first.value,other->value):slimcv::coloc_keep_order(first.value);
        const auto result_type=other ? type:slimcv::coloc_square_type(type);
        auto result=output(guards,first,order,result_type);const auto target=buffer(result);unsigned status=0;
        guards.check();try {auto release=release_large(a.size());
            if(other)slimcv::coloc_multiply_into(first.value,other->value,order,target,status);
            else slimcv::coloc_square_into(first.value,order,target,status);
        }
        catch(const slimcv::ColocProviderRequired&){return nb::none();}
        return nb::make_tuple(result,status);
    },nb::arg("guards"),nb::arg("image0").noconvert(),nb::arg("image1")=nb::none());
}
