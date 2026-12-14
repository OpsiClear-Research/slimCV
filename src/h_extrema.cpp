#include "slimcv/h_extrema.hpp"
#include "checked_math.hpp"
#include "slimcv/runtime.hpp"
#include "half.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#endif

namespace slimcv {
namespace {
struct Type {std::size_t bytes;std::uint64_t mask,sign;};
Type integer_type(ReconstructionType type) {
    std::size_t bytes=0;bool signed_value=false;
    switch(type) {
    case ReconstructionType::uint8:bytes=1;break;
    case ReconstructionType::int8:bytes=1;signed_value=true;break;
    case ReconstructionType::uint16:bytes=2;break;
    case ReconstructionType::int16:bytes=2;signed_value=true;break;
    case ReconstructionType::uint32:bytes=4;break;
    case ReconstructionType::int32:bytes=4;signed_value=true;break;
    case ReconstructionType::uint64:bytes=8;break;
    case ReconstructionType::int64:bytes=8;signed_value=true;break;
    default:throw std::invalid_argument("H-extrema integer stage requires an integer dtype");
    }
    const auto mask=bytes==8 ? ~std::uint64_t(0) : (std::uint64_t(1)<<(8*bytes))-1;
    return {bytes,mask,signed_value ? std::uint64_t(1)<<(8*bytes-1) : 0};
}
std::size_t width(ReconstructionType type) {
    return type==ReconstructionType::float64 ? 8 : integer_type(type).bytes;
}
std::size_t multiply(std::size_t a,std::size_t b) {
    std::size_t out;
    if (!slimcv::detail::try_multiply(a, b, std::size_t(std::numeric_limits<std::ptrdiff_t>::max()), out))
        throw std::overflow_error("H-extrema dimensions overflow");
    return out;
}
std::size_t add(std::size_t a,std::size_t b) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    std::size_t out;
    if (!slimcv::detail::try_add(a, b, limit, out))
        throw std::overflow_error("H-extrema byte extent overflows");
    return out;
}
struct Range {std::uintptr_t begin=0,end=0;};
Range range(const void* data,std::size_t bytes) {
    if(!bytes)return {};
    const auto pointer=reinterpret_cast<std::uintptr_t>(data);
    if(!data || bytes>std::numeric_limits<std::uintptr_t>::max()-pointer)
        throw std::invalid_argument("H-extrema invalid memory span");
    return {pointer,pointer+bytes};
}
bool overlaps(Range a,Range b) {
    return a.begin<a.end && b.begin<b.end && a.begin<b.end && b.begin<a.end;
}
template<class T> Range metadata(ReconstructionSpan<T> values) {
    if(values.size && reinterpret_cast<std::uintptr_t>(values.data)%alignof(T))
        throw std::invalid_argument("H-extrema unaligned metadata");
    return range(values.data,multiply(values.size,sizeof(T)));
}
struct Validated {std::size_t samples;Range extent;};
Validated validate(const ReconstructionView& view) {
    if(view.shape.size!=view.strides.size)throw std::invalid_argument("H-extrema shape/strides rank mismatch");
    metadata(view.shape);metadata(view.strides);
    std::size_t samples=1,negative=0,positive=0;
    for(std::size_t axis=0;axis<view.shape.size;++axis) {
        const auto length=view.shape.data[axis];
        if(!length)throw std::invalid_argument("H-extrema requires nonempty input");
        samples=multiply(samples,length);
        const auto stride=view.strides.data[axis];
        if(length==1)continue;
        if(stride==std::numeric_limits<std::ptrdiff_t>::min())
            throw std::overflow_error("H-extrema byte stride overflows");
        const auto extent=multiply(length-1,std::size_t(stride<0 ? -stride : stride));
        if(stride<0)negative=add(negative,extent);else positive=add(positive,extent);
    }
    const auto item=width(view.type);positive=add(positive,item);
    const auto pointer=reinterpret_cast<std::uintptr_t>(view.data);
    const auto backing=range(view.allocation,view.allocation_bytes);
    if(!view.data || pointer<negative || positive>std::numeric_limits<std::uintptr_t>::max()-pointer)
        throw std::invalid_argument("H-extrema invalid input extent");
    const Range extent{pointer-negative,pointer+positive};
    if(extent.begin<backing.begin || extent.end>backing.end)
        throw std::invalid_argument("H-extrema view outside owning allocation");
    return {samples,extent};
}
Range output_range(ReconstructionSpan<unsigned char> output,std::size_t needed,
                   const ReconstructionView& first,const Validated& a,
                   const ReconstructionView* second=nullptr,const Validated* b=nullptr) {
    if(output.size<needed)throw std::invalid_argument("H-extrema output span too small");
    const auto out=range(output.data,needed);
    if(overlaps(out,range(&first,sizeof(first))) || overlaps(out,a.extent) ||
       overlaps(out,metadata(first.shape)) || overlaps(out,metadata(first.strides)))
        throw std::invalid_argument("H-extrema output overlaps input or metadata");
    if(second && (overlaps(out,range(second,sizeof(*second))) || overlaps(out,b->extent) ||
                  overlaps(out,metadata(second->shape)) || overlaps(out,metadata(second->strides))))
        throw std::invalid_argument("H-extrema output overlaps input or metadata");
    return out;
}
bool is_c_contiguous(const ReconstructionView& view,std::size_t item_bytes) {
    if(view.swapped)return false;
    std::size_t step=item_bytes;
    for(std::size_t axis=view.shape.size;axis-->0;) {
        const auto len=view.shape.data[axis];
        if(len>1 && view.strides.data[axis]!=static_cast<std::ptrdiff_t>(step))return false;
        step*=len;
    }
    return true;
}
std::uint64_t load_ptr(const unsigned char* pointer,std::size_t bytes,bool swapped) {
    std::uint64_t value=0;
    if(bytes==1)value=*pointer;
    else if(bytes==2){std::uint16_t word;std::memcpy(&word,pointer,2);value=word;}
    else if(bytes==4){std::uint32_t word;std::memcpy(&word,pointer,4);value=word;}
    else std::memcpy(&value,pointer,8);
    if(swapped && bytes>1) {
        auto input=value;value=0;
        for(std::size_t i=0;i<bytes;++i){value=(value<<8)|(input&255);input>>=8;}
    }
    return value;
}
struct ViewCursor {
    const unsigned char* base;
    const std::size_t* shape;
    const std::ptrdiff_t* strides;
    std::size_t rank;
    std::size_t small[32]{};
    std::vector<std::size_t> large;
    std::size_t* pos=nullptr;
    std::ptrdiff_t offset=0;
    ViewCursor(const ReconstructionView& view,std::size_t start_index)
        : base(static_cast<const unsigned char*>(view.data)),
          shape(view.shape.data),strides(view.strides.data),rank(view.shape.size) {
        if(rank<=32){pos=small;}else{large.assign(rank,0);pos=large.data();}
        auto rem=start_index;
        for(std::size_t axis=rank;axis-->0;) {
            const auto c=rem%shape[axis];rem/=shape[axis];
            pos[axis]=c;
            offset+=static_cast<std::ptrdiff_t>(c)*strides[axis];
        }
    }
    const unsigned char* ptr()const{return base+offset;}
    void advance() {
        for(std::size_t axis=rank;axis-->0;) {
            if(++pos[axis]<shape[axis]){offset+=strides[axis];return;}
            pos[axis]=0;
            offset-=static_cast<std::ptrdiff_t>(shape[axis]-1)*strides[axis];
        }
    }
};
struct DualCursor {
    const unsigned char* base_a;
    const unsigned char* base_b;
    const std::size_t* shape;
    const std::ptrdiff_t* strides_a;
    const std::ptrdiff_t* strides_b;
    std::size_t rank;
    std::size_t small[32]{};
    std::vector<std::size_t> large;
    std::size_t* pos=nullptr;
    std::ptrdiff_t off_a=0;
    std::ptrdiff_t off_b=0;
    DualCursor(const ReconstructionView& a,const ReconstructionView& b)
        : base_a(static_cast<const unsigned char*>(a.data)),
          base_b(static_cast<const unsigned char*>(b.data)),
          shape(a.shape.data),strides_a(a.strides.data),strides_b(b.strides.data),
          rank(a.shape.size) {
        if(rank<=32){pos=small;}else{large.assign(rank,0);pos=large.data();}
    }
    const unsigned char* ptr_a()const{return base_a+off_a;}
    const unsigned char* ptr_b()const{return base_b+off_b;}
    void advance() {
        for(std::size_t axis=rank;axis-->0;) {
            if(++pos[axis]<shape[axis]){off_a+=strides_a[axis];off_b+=strides_b[axis];return;}
            pos[axis]=0;
            const auto span=static_cast<std::ptrdiff_t>(shape[axis]-1);
            off_a-=span*strides_a[axis];
            off_b-=span*strides_b[axis];
        }
    }
};
void store(unsigned char* output,std::uint64_t value,std::size_t bytes) {
    if(bytes==1)*output=static_cast<unsigned char>(value);
    else if(bytes==2){const auto word=std::uint16_t(value);std::memcpy(output,&word,2);}
    else if(bytes==4){const auto word=std::uint32_t(value);std::memcpy(output,&word,4);}
    else std::memcpy(output,&value,8);
}
void method_check(ReconstructionMethod method) {
    if(method!=ReconstructionMethod::dilation && method!=ReconstructionMethod::erosion)
        throw std::invalid_argument("H-extrema invalid reconstruction method");
}
struct Environment {
    fenv_t saved{};
    Environment() {
        if(std::fegetenv(&saved))throw std::domain_error("H-extrema FP environment unavailable");
    }
    ~Environment(){std::fesetenv(&saved);}
    void check() {
        if(std::fegetround()!=FE_TONEAREST)throw std::domain_error("H-extrema requires nearest rounding");
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if(_mm_getcsr()&((1u<<15)|(1u<<6)))throw std::domain_error("H-extrema requires gradual underflow");
#endif
        if(std::feholdexcept(&saved))throw std::domain_error("H-extrema FP environment unavailable");
    }
};
double integer_double(std::uint64_t bits,Type type) {
    if(!type.sign)return double(bits);
    if(bits&type.sign)bits|=~type.mask;
    std::int64_t value;std::memcpy(&value,&bits,sizeof(value));return double(value);
}
double load_double_ptr(const unsigned char* pointer,bool swapped) {
    const auto bits=load_ptr(pointer,8,swapped);double value;std::memcpy(&value,&bits,8);return value;
}
}

std::size_t h_extrema_validate_view(const ReconstructionView& view) {return validate(view).samples;}
HExtremaRange h_extrema_integer_range(const ReconstructionView& view) {
    const auto type=integer_type(view.type);const auto valid=validate(view);
    if(is_c_contiguous(view,type.bytes)) {
        const auto* base=static_cast<const unsigned char*>(view.data);
        auto low=load_ptr(base,type.bytes,false)^type.sign,high=low;
        for(std::size_t i=1;i<valid.samples;++i) {
            const auto value=load_ptr(base+i*type.bytes,type.bytes,false)^type.sign;
            low=std::min(low,value);high=std::max(high,value);
        }
        return {(high-low)&type.mask,valid.samples};
    }
    ViewCursor cursor(view,0);
    auto low=load_ptr(cursor.ptr(),type.bytes,view.swapped)^type.sign,high=low;
    for(std::size_t i=1;i<valid.samples;++i) {
        cursor.advance();
        const auto value=load_ptr(cursor.ptr(),type.bytes,view.swapped)^type.sign;
        low=std::min(low,value);high=std::max(high,value);
    }
    return {(high-low)&type.mask,valid.samples};
}
HExtremaInfo h_extrema_integer_seed_into(const ReconstructionView& view,std::uint64_t height,
    ReconstructionMethod method,ReconstructionSpan<unsigned char> output) {
    const auto type=integer_type(view.type);const auto valid=validate(view);method_check(method);
    if(height>type.mask)throw std::invalid_argument("H-extrema height exceeds integer dtype span");
    output_range(output,multiply(valid.samples,type.bytes),view,valid);
    int workers=1;
#ifdef _OPENMP
    if(valid.samples>=65536)workers=get_num_threads();
#endif
    if(is_c_contiguous(view,type.bytes)) {
        const auto* base=static_cast<const unsigned char*>(view.data);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if(workers>1)
#endif
        for(std::ptrdiff_t index=0;index<static_cast<std::ptrdiff_t>(valid.samples);++index) {
            const auto i=std::size_t(index);
            const auto key=load_ptr(base+i*type.bytes,type.bytes,false)^type.sign;
            const auto shifted=method==ReconstructionMethod::dilation
                ? (height>key ? 0 : key-height)
                : (height>type.mask-key ? type.mask : key+height);
            store(output.data+i*type.bytes,shifted^type.sign,type.bytes);
        }
        return {workers,false};
    }
    const auto run_chunk=[&](std::size_t begin,std::size_t end) {
        if(begin>=end)return;
        ViewCursor cursor(view,begin);
        for(std::size_t i=begin;i<end;++i) {
            const auto key=load_ptr(cursor.ptr(),type.bytes,view.swapped)^type.sign;
            const auto shifted=method==ReconstructionMethod::dilation
                ? (height>key ? 0 : key-height)
                : (height>type.mask-key ? type.mask : key+height);
            store(output.data+i*type.bytes,shifted^type.sign,type.bytes);
            if(i+1<end)cursor.advance();
        }
    };
#ifdef _OPENMP
    if(workers>1) {
#pragma omp parallel num_threads(workers)
        {
            const auto team=std::size_t(omp_get_num_threads());
            const auto id=std::size_t(omp_get_thread_num());
            const auto block=valid.samples/team,extra=valid.samples%team;
            const auto begin=block*id+std::min(id,extra);
            run_chunk(begin,begin+block+(id<extra));
        }
        return {workers,false};
    }
#endif
    run_chunk(0,valid.samples);
    return {workers,false};
}
HExtremaInfo h_extrema_integer_mask_into(const ReconstructionView& image,
    const ReconstructionView& reconstructed,double height,ReconstructionMethod method,
    ReconstructionSpan<unsigned char> output) {
    const auto type=integer_type(image.type);const auto a=validate(image);
    if(reconstructed.type!=ReconstructionType::float64)
        throw std::invalid_argument("H-extrema integer reconstruction must be float64");
    const auto b=validate(reconstructed);method_check(method);
    if(image.shape.size!=reconstructed.shape.size || a.samples!=b.samples)
        throw std::invalid_argument("H-extrema reconstruction shape mismatch");
    for(std::size_t axis=0;axis<image.shape.size;++axis)
        if(image.shape.data[axis]!=reconstructed.shape.data[axis])
            throw std::invalid_argument("H-extrema reconstruction shape mismatch");
    output_range(output,a.samples,image,a,&reconstructed,&b);
    Environment environment;environment.check();
    if(!std::isfinite(height) || height<0)throw std::domain_error("H-extrema requires finite nonnegative height");
    const bool rec_contig=is_c_contiguous(reconstructed,8);
    // A direct C++ caller must not get a partially written mask on rejection.
    if(rec_contig) {
        const auto* rec_base=static_cast<const unsigned char*>(reconstructed.data);
        for(std::size_t i=0;i<b.samples;++i)
            if(!std::isfinite(load_double_ptr(rec_base+i*8,false)))
                throw std::domain_error("H-extrema reconstruction must be finite");
    } else {
        ViewCursor rec_cur(reconstructed,0);
        for(std::size_t i=0;i<b.samples;++i) {
            if(!std::isfinite(load_double_ptr(rec_cur.ptr(),reconstructed.swapped)))
                throw std::domain_error("H-extrema reconstruction must be finite");
            if(i+1<b.samples)rec_cur.advance();
        }
    }
    if(is_c_contiguous(image,type.bytes) && rec_contig) {
        const auto* img_base=static_cast<const unsigned char*>(image.data);
        const auto* rec_base=static_cast<const unsigned char*>(reconstructed.data);
        for(std::size_t i=0;i<a.samples;++i) {
            const auto value=integer_double(load_ptr(img_base+i*type.bytes,type.bytes,false),type);
            const auto rec=load_double_ptr(rec_base+i*8,false);
            const double residue=method==ReconstructionMethod::dilation ? value-rec : rec-value;
            output.data[i]=static_cast<unsigned char>(residue>=height);
        }
        return {1,false};
    }
    DualCursor cur(image,reconstructed);
    for(std::size_t i=0;i<a.samples;++i) {
        const auto value=integer_double(load_ptr(cur.ptr_a(),type.bytes,image.swapped),type);
        const auto rec=load_double_ptr(cur.ptr_b(),reconstructed.swapped);
        const double residue=method==ReconstructionMethod::dilation ? value-rec : rec-value;
        output.data[i]=static_cast<unsigned char>(residue>=height);
        if(i+1<a.samples)cur.advance();
    }
    return {1,false};
}

namespace {
std::size_t real_width(ReconstructionType type) {
    if(type==ReconstructionType::boolean)return 1;
    if(type==ReconstructionType::float16)return 2;
    if(type==ReconstructionType::float32)return 4;
    return width(type);
}
// Kept separate from the integer-v1 validator: its dtype rejection and error
// behavior must not change when real-stage input support is added.
Validated validate_real(const ReconstructionView& view) {
    if(view.shape.size!=view.strides.size)throw std::invalid_argument("H-extrema shape/strides rank mismatch");
    metadata(view.shape);metadata(view.strides);
    std::size_t samples=1,negative=0,positive=0;
    for(std::size_t axis=0;axis<view.shape.size;++axis) {
        const auto length=view.shape.data[axis];
        if(!length)throw std::invalid_argument("H-extrema requires nonempty input");
        samples=multiply(samples,length);
        const auto stride=view.strides.data[axis];
        if(length==1)continue;
        if(stride==std::numeric_limits<std::ptrdiff_t>::min())
            throw std::overflow_error("H-extrema byte stride overflows");
        const auto extent=multiply(length-1,std::size_t(stride<0 ? -stride : stride));
        if(stride<0)negative=add(negative,extent);else positive=add(positive,extent);
    }
    positive=add(positive,real_width(view.type));
    const auto pointer=reinterpret_cast<std::uintptr_t>(view.data);
    const auto backing=range(view.allocation,view.allocation_bytes);
    if(!view.data || pointer<negative || positive>std::numeric_limits<std::uintptr_t>::max()-pointer)
        throw std::invalid_argument("H-extrema invalid input extent");
    const Range extent{pointer-negative,pointer+positive};
    if(extent.begin<backing.begin || extent.end>backing.end)
        throw std::invalid_argument("H-extrema view outside owning allocation");
    return {samples,extent};
}
double real_value_ptr(const unsigned char* pointer,ReconstructionType type,bool swapped) {
    if(type==ReconstructionType::boolean)return *pointer!=0 ? 1. : 0.;
    if(type==ReconstructionType::float16)
        return double(detail::decode_half(std::uint16_t(load_ptr(pointer,2,swapped))));
    if(type==ReconstructionType::float32) {
        const auto bits=std::uint32_t(load_ptr(pointer,4,swapped));float value;
        std::memcpy(&value,&bits,sizeof(value));return double(value);
    }
    if(type==ReconstructionType::float64)return load_double_ptr(pointer,swapped);
    const auto info=integer_type(type);
    return integer_double(load_ptr(pointer,info.bytes,swapped),info);
}
template<class Visit>
bool visit_double_rows(const ReconstructionView& image,const ReconstructionView& reconstructed,Visit visit) {
    const auto columns=image.shape.data[1];
    const auto read=[](const unsigned char* pointer,bool swapped) {
        double value;
        if(swapped)std::reverse_copy(pointer,pointer+sizeof(value),reinterpret_cast<unsigned char*>(&value));
        else std::memcpy(&value,pointer,sizeof(value));
        return value;
    };
    for(std::size_t row=0;row<image.shape.data[0];++row) {
        const auto* values=static_cast<const unsigned char*>(image.data)+std::ptrdiff_t(row)*image.strides.data[0];
        const auto* bounds=static_cast<const unsigned char*>(reconstructed.data)+std::ptrdiff_t(row)*reconstructed.strides.data[0];
        for(std::size_t col=0;col<columns;++col) {
            const double value=read(values+col*sizeof(double),image.swapped);
            const double rec=read(bounds+col*sizeof(double),reconstructed.swapped);
            if(!visit(row*columns+col,value,rec))return false;
        }
    }
    return true;
}
bool exact_float32(double value) {
    std::uint64_t bits;std::memcpy(&bits,&value,sizeof(bits));
    const auto exponent=unsigned((bits>>52)&2047);
    const auto fraction=bits&0xfffffffffffffULL;
    if(exponent==2047)return false;
    if(!exponent)return fraction==0; // F64 subnormals cannot be nonzero F32.
    const int power=int(exponent)-1023;
    if(power>127 || power<-149)return false;
    const auto significand=fraction|(std::uint64_t(1)<<52);
    const unsigned discard=power>=-126 ? 29u : unsigned(-power-97);
    return (significand&((std::uint64_t(1)<<discard)-1))==0;
}
}

std::size_t h_extrema_validate_real_view(const ReconstructionView& view) {
    return validate_real(view).samples;
}
HExtremaRealInfo h_extrema_real_mask_into(const ReconstructionView& image,
    const ReconstructionView& reconstructed,double height,ReconstructionMethod method,
    ReconstructionSpan<unsigned char> output) {
    const auto a=validate_real(image),b=validate_real(reconstructed);method_check(method);
    const bool single=image.type==ReconstructionType::float16 || image.type==ReconstructionType::float32;
    if(reconstructed.type!=(single ? ReconstructionType::float32 : ReconstructionType::float64))
        throw std::invalid_argument("H-extrema real reconstruction precision mismatch");
    if(image.shape.size!=reconstructed.shape.size || a.samples!=b.samples)
        throw std::invalid_argument("H-extrema reconstruction shape mismatch");
    for(std::size_t axis=0;axis<image.shape.size;++axis)
        if(image.shape.data[axis]!=reconstructed.shape.data[axis])
            throw std::invalid_argument("H-extrema reconstruction shape mismatch");
    output_range(output,a.samples,image,a,&reconstructed,&b);
    Environment environment;
    if(std::fegetround()!=FE_TONEAREST)return {};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    if(_mm_getcsr()&((1u<<15)|(1u<<6)))return {};
#endif
    environment.check();
    if(!std::isfinite(height) || height<0 || (single && !exact_float32(height)))return {};
    const double bound=single ? double(std::numeric_limits<float>::max())/2. : std::numeric_limits<double>::max()/2.;
    const auto admissible=[bound](double value,double rec) {
        return std::isfinite(value) && std::isfinite(rec) && std::abs(value)<=bound && std::abs(rec)<=bound;
    };
    const auto store_double=[&](std::size_t i,double value,double rec) {
        volatile double residue=method==ReconstructionMethod::dilation ? value-rec : rec-value;
        output.data[i]=static_cast<unsigned char>(residue>=height);
    };
    // Admission is input-defined and completes before the first store. No
    // candidate/oracle mask or approximate threshold selects this branch.
    constexpr auto unit=std::ptrdiff_t(sizeof(double));
    if(image.type==ReconstructionType::float64 && image.shape.size==2 &&
       image.strides.data[1]==unit && reconstructed.strides.data[1]==unit) {
        if(!visit_double_rows(image,reconstructed,[&](std::size_t,double value,double rec) {
            return admissible(value,rec);
        }))return {};
        visit_double_rows(image,reconstructed,[&](std::size_t i,double value,double rec) {
            store_double(i,value,rec);
            return true;
        });
        return {true,{1,false}};
    }
    const auto img_bytes=real_width(image.type);
    const auto rec_bytes=real_width(reconstructed.type);
    if(is_c_contiguous(image,img_bytes) && is_c_contiguous(reconstructed,rec_bytes)) {
        const auto* img_base=static_cast<const unsigned char*>(image.data);
        const auto* rec_base=static_cast<const unsigned char*>(reconstructed.data);
        for(std::size_t i=0;i<a.samples;++i) {
            const auto value=real_value_ptr(img_base+i*img_bytes,image.type,false);
            const auto rec=real_value_ptr(rec_base+i*rec_bytes,reconstructed.type,false);
            if(!admissible(value,rec))return {};
        }
        if(single) {
            const float threshold=static_cast<float>(height);
            for(std::size_t i=0;i<a.samples;++i) {
                const float value=static_cast<float>(real_value_ptr(img_base+i*img_bytes,image.type,false));
                const float rec=static_cast<float>(real_value_ptr(rec_base+i*rec_bytes,reconstructed.type,false));
                volatile float residue=method==ReconstructionMethod::dilation ? value-rec : rec-value;
                output.data[i]=static_cast<unsigned char>(residue>=threshold);
            }
        } else {
            for(std::size_t i=0;i<a.samples;++i) {
                const double value=real_value_ptr(img_base+i*img_bytes,image.type,false);
                const double rec=real_value_ptr(rec_base+i*rec_bytes,reconstructed.type,false);
                store_double(i,value,rec);
            }
        }
        return {true,{1,false}};
    }
    {
        DualCursor cur(image,reconstructed);
        for(std::size_t i=0;i<a.samples;++i) {
            const auto value=real_value_ptr(cur.ptr_a(),image.type,image.swapped);
            const auto rec=real_value_ptr(cur.ptr_b(),reconstructed.type,reconstructed.swapped);
            if(!admissible(value,rec))return {};
            if(i+1<a.samples)cur.advance();
        }
    }
    DualCursor cur(image,reconstructed);
    if(single) {
        const float threshold=static_cast<float>(height);
        for(std::size_t i=0;i<a.samples;++i) {
            const float value=static_cast<float>(real_value_ptr(cur.ptr_a(),image.type,image.swapped));
            const float rec=static_cast<float>(real_value_ptr(cur.ptr_b(),reconstructed.type,reconstructed.swapped));
            // Force one source F32 rounding even on excess-precision targets.
            volatile float residue=method==ReconstructionMethod::dilation ? value-rec : rec-value;
            output.data[i]=static_cast<unsigned char>(residue>=threshold);
            if(i+1<a.samples)cur.advance();
        }
    } else {
        for(std::size_t i=0;i<a.samples;++i) {
            const double value=real_value_ptr(cur.ptr_a(),image.type,image.swapped);
            const double rec=real_value_ptr(cur.ptr_b(),reconstructed.type,reconstructed.swapped);
            store_double(i,value,rec);
            if(i+1<a.samples)cur.advance();
        }
    }
    return {true,{1,false}};
}

namespace {
template<class T, bool Erode>
bool standard_real_mask(const T* image, const std::vector<std::size_t>& shape, double height,
                        double coefficient, std::uint8_t* mask) {
    // Fuse seed generation and reconstruction: only the current marker field
    // is stored. Its sign at zero is immaterial to a positive residue cutoff.
    Environment env;
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    if (_mm_getcsr() & ((1u << 15) | (1u << 6))) return false;
#endif
    env.check();
    if (!(height > 0) || !std::isfinite(height)) return false;
    // The adapter certifies that the original scalar is promoted to this
    // array dtype for both the seed and the final NumPy comparison.
    const T h = static_cast<T>(height), correction = static_cast<T>(coefficient);
    if (!(h > 0) || !std::isfinite(h)) return false;
    const auto rank = shape.size();
    const auto cols = shape.back(), rows = rank >= 2 ? shape[rank - 2] : 1,
               depth = rank == 3 ? shape[0] : 1;
    const auto plane = multiply(cols, rows), count = multiply(plane, depth);
    const auto bytes = multiply(count, sizeof(T));
    std::vector<T> marker(count);
    constexpr T bound = std::numeric_limits<T>::max() / 2;
    for (std::size_t i = 0; i < count; ++i) {
        const T value = image[i];
        if (!std::isfinite(value) || std::abs(value) > bound) return false;
        // Preserve the three separate source-precision NumPy ufunc roundings.
        volatile T resolution = correction * std::abs(value);
        volatile T shifted = Erode ? value + h : value - h;
        const T seed = Erode ? shifted + resolution : shifted - resolution;
        if (!std::isfinite(seed) || std::abs(seed) > bound) return false;
        marker[i] = seed;
    }
    // Let NumPy reproduce any warning, callback, or configured FP exception.
    if (std::fetestexcept(FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW)) return false;

    const auto stronger = [](T a, T b) { return Erode ? a < b : a > b; };
    const auto clamp = [](T v, T bound_value) { return Erode ? std::max(v, bound_value) : std::min(v, bound_value); };
    const auto neighbors = [&](std::size_t p, auto visit) {
        const auto z = p / plane, y = (p % plane) / cols, x = p % cols;
        const auto left = x - (x != 0), right = x + (x + 1 < cols);
        for (auto k = z - (z != 0); k <= z + (z + 1 < depth); ++k)
            for (auto r = y - (y != 0); r <= y + (y + 1 < rows); ++r) {
                const auto base = k * plane + r * cols;
                for (auto c = left; c <= right; ++c)
                    if (const auto q = base + c; q != p) visit(q);
            }
    };
    // Vincent's two raster passes solve monotone paths immediately. A FIFO
    // then propagates remaining improvements until the geodesic fixed point.
    std::deque<std::size_t> queue;
    std::fill_n(mask, count, std::uint8_t{0});
    for (bool reverse : {false, true}) {
        for (std::size_t j = 0; j < count; ++j) {
            const auto p = reverse ? count - 1 - j : j;
            T best = marker[p];
            neighbors(p, [&](auto q) {
                if ((reverse ? q > p : q < p) && stronger(marker[q], best)) best = marker[q];
            });
            best = marker[p] = clamp(best, image[p]);
            if (reverse) {
                bool propagate = false;
                neighbors(p, [&](auto q) {
                    if (q > p && stronger(clamp(best, image[q]), marker[q])) propagate = true;
                });
                if (propagate) { mask[p] = 1; queue.push_back(p); }
            }
        }
    }
    while (!queue.empty()) {
        const auto p = queue.front();
        queue.pop_front();
        mask[p] = 0;
        const auto v = marker[p];
        neighbors(p, [&](auto q) {
            const auto candidate = clamp(v, image[q]);
            if (stronger(candidate, marker[q])) {
                marker[q] = candidate;
                if (!mask[q]) { mask[q] = 1; queue.push_back(q); }
            }
        });
    }
    std::array<std::ptrdiff_t, 3> strides{};
    auto step = static_cast<std::ptrdiff_t>(sizeof(T));
    for (auto d = rank; d-- > 0;) {
        strides[d] = step;
        step *= static_cast<std::ptrdiff_t>(shape[d]);
    }
    constexpr auto type = sizeof(T) == 4 ? ReconstructionType::float32 : ReconstructionType::float64;
    const ReconstructionView original{image, image, bytes, {shape.data(), rank}, {strides.data(), rank}, type};
    const ReconstructionView reconstructed{marker.data(), marker.data(), bytes, original.shape, original.strides, type};
    return h_extrema_real_mask_into(original, reconstructed, static_cast<double>(h),
        Erode ? ReconstructionMethod::erosion : ReconstructionMethod::dilation, {mask, count}).admitted;
}
} // namespace

namespace detail {
bool h_extrema_standard_into(const void* image, ReconstructionType type, const std::vector<std::size_t>& shape,
                             double height, double coefficient, bool minima, std::uint8_t* mask) {
    const auto run = [&]<class T>() {
        const T* data = static_cast<const T*>(image);
        return minima ? standard_real_mask<T, true>(data, shape, height, coefficient, mask)
                      : standard_real_mask<T, false>(data, shape, height, coefficient, mask);
    };
    return type == ReconstructionType::float32 ? run.template operator()<float>() : run.template operator()<double>();
}
} // namespace detail
}
