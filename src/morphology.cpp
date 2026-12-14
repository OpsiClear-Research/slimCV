#include "slimcv/morphology.hpp"
#include "slimcv/runtime.hpp"
#include "morphology_detail.hpp"
#include "simd_morphology_avx2.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <atomic>
#include <memory>
#include <stdexcept>
#include <numeric>
#include <utility>

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
void morphology_column_block(const void* input, void* output, std::size_t length,
    std::size_t step, const std::size_t* rows, std::size_t window, void* suffix,
    PixelType type, bool erode, double fill);
}
#endif
namespace {
using Mode = MorphologyMode;
using Op = MorphologyOp;
struct Plan {
    static constexpr std::size_t inline_offsets = 128;
    static constexpr std::size_t inline_dims = 8;
    std::ptrdiff_t small_offsets[inline_offsets];
    std::ptrdiff_t small_low[inline_dims];
    std::ptrdiff_t small_high[inline_dims];
    std::vector<std::ptrdiff_t> heap_offsets, heap_low, heap_high;
    std::size_t ndim = 0;
    std::size_t points = 0;
    std::int64_t iterations = 1;
    bool rectangle = false, separable = false;

    const std::ptrdiff_t* offsets() const { return points * ndim <= inline_offsets ? small_offsets : heap_offsets.data(); }
    std::ptrdiff_t* offsets_mut() { return points * ndim <= inline_offsets ? small_offsets : heap_offsets.data(); }
    const std::ptrdiff_t* low() const { return ndim <= inline_dims ? small_low : heap_low.data(); }
    std::ptrdiff_t* low_mut() { return ndim <= inline_dims ? small_low : heap_low.data(); }
    const std::ptrdiff_t* high() const { return ndim <= inline_dims ? small_high : heap_high.data(); }
    std::ptrdiff_t* high_mut() { return ndim <= inline_dims ? small_high : heap_high.data(); }

    void alloc(std::size_t n_points, std::size_t n_dims) {
        ndim = n_dims;
        points = n_points;
        if (points * ndim > inline_offsets) heap_offsets.resize(points * ndim);
        else heap_offsets.clear();
        if (ndim > inline_dims) {
            heap_low.resize(ndim);
            heap_high.resize(ndim);
        } else {
            heap_low.clear();
            heap_high.clear();
        }
    }
};
bool map_index(std::ptrdiff_t x, std::ptrdiff_t offset, std::size_t length, Mode mode, std::size_t& result) {
    const auto n = std::ptrdiff_t(length);
    if (offset >= -x && offset < n-x) { result = std::size_t(x+offset); return true; }
    if (mode == Mode::constant) return false;
    if (mode == Mode::nearest) { result = offset < -x ? 0 : length-1; return true; }
    if (mode == Mode::mirror && n == 1) { result = 0; return true; }
    const auto period = mode == Mode::wrap ? n : mode == Mode::mirror ? 2*(n-1) : 2*n;
    auto y = (x+offset%period)%period;
    if (y < 0) y += period;
    if (mode == Mode::reflect && y >= n) y = 2*n-1-y;
    if (mode == Mode::mirror && y >= n) y = period-y;
    result = std::size_t(y); return true;
}
void strides_for(const std::size_t* shape, std::size_t ndim, std::size_t* strides) {
    strides[ndim - 1] = 1;
    for (std::size_t j = ndim - 1; j > 0; --j) strides[j - 1] = strides[j] * shape[j];
}
template<class Offset>
void init_plan(const Offset* raw_offsets, std::size_t offset_count, std::int64_t iterations,
               bool scipy_separable, std::size_t ndim, Plan& p) {
    if (offset_count % ndim) throw std::invalid_argument("footprint rank mismatch");
    if (offset_count && !raw_offsets) throw std::invalid_argument("footprint offsets must be nonnull");
    const std::size_t pts = offset_count / ndim;
    p.alloc(pts, ndim);
    p.iterations = iterations;
    p.separable = scipy_separable;
    p.rectangle = false;
    auto* off = p.offsets_mut();
    auto* lo = p.low_mut();
    auto* hi = p.high_mut();
    std::fill_n(lo, ndim, std::ptrdiff_t(0));
    std::fill_n(hi, ndim, std::ptrdiff_t(0));
    const auto limit = std::numeric_limits<std::ptrdiff_t>::max() / 8;
    for (std::size_t idx = 0; idx < offset_count; ++idx) {
        const auto raw = raw_offsets[idx];
        if (raw < -limit || raw > limit) throw std::overflow_error("footprint offset is too large");
        off[idx] = static_cast<std::ptrdiff_t>(raw);
    }
    if (pts) {
        for (std::size_t d = 0; d < ndim; ++d) {
            lo[d] = hi[d] = off[d];
            for (std::size_t k = 0; k < pts; ++k) {
                const auto v = off[k * ndim + d];
                lo[d] = std::min(lo[d], v);
                hi[d] = std::max(hi[d], v);
            }
        }
        std::size_t volume = 1;
        for (std::size_t d = 0; d < ndim; ++d) {
            const auto extent = std::size_t(hi[d] - lo[d] + 1);
            if (volume > pts / extent) { volume = 0; break; }
            volume *= extent;
        }
        bool rect = (volume == pts);
        if (rect && pts > 1) {
            std::uint8_t small_seen[256]{};
            std::vector<std::uint8_t> heap_seen;
            std::uint8_t* seen = small_seen;
            if (pts > sizeof(small_seen)) {
                heap_seen.assign(pts, 0);
                seen = heap_seen.data();
            }
            for (std::size_t k = 0; k < pts; ++k) {
                std::size_t flat = 0;
                for (std::size_t d = 0; d < ndim; ++d) {
                    const auto extent = std::size_t(hi[d] - lo[d] + 1);
                    flat = flat * extent + std::size_t(off[k * ndim + d] - lo[d]);
                }
                if (seen[flat]) { rect = false; break; }
                seen[flat] = 1;
            }
        }
        p.rectangle = rect;
    }
}
void mirror_plan(const Plan& src, std::size_t ndim, Plan& dst) {
    dst.alloc(src.points, ndim);
    dst.iterations = src.iterations;
    dst.rectangle = src.rectangle;
    dst.separable = src.separable;
    const auto* soff = src.offsets();
    auto* doff = dst.offsets_mut();
    // SciPy iterates the reflected footprint in lexicographic order.
    for (std::size_t k = 0; k < src.points; ++k) {
        for (std::size_t d = 0; d < ndim; ++d)
            doff[k * ndim + d] = -soff[(src.points - 1 - k) * ndim + d];
    }
    const auto* slo = src.low();
    const auto* shi = src.high();
    auto* dlo = dst.low_mut();
    auto* dhi = dst.high_mut();
    for (std::size_t d = 0; d < ndim; ++d) {
        dlo[d] = -shi[d];
        dhi[d] = -slo[d];
    }
}
template<class T> void resolve_mode(Mode& mode, double& cval, bool erode, bool binary, bool boolean) {
    if (mode == Mode::ignore) mode=erode ? Mode::maximum : Mode::minimum;
    if (mode == Mode::maximum || mode == Mode::minimum) {
        const bool maximum=mode==Mode::maximum;
        cval=binary || boolean ? double(maximum) : std::is_floating_point_v<T> ?
            (maximum ? INFINITY : -INFINITY) : maximum ? double(std::numeric_limits<T>::max()) : double(std::numeric_limits<T>::lowest());
        mode=Mode::constant;
    }
}
template<class T> bool has_nan(const T* p, std::size_t n, PixelType type) {
    if constexpr (std::is_floating_point_v<T>) {
#ifdef SLIMCV_AVX2
        if (has_avx2()) return simd::morphology_has_nan(p,n,type);
#else
        (void)type;
#endif
        for (std::size_t i=0;i<n;++i) if (std::isnan(p[i])) return true;
    } else { (void)p; (void)n; (void)type; }
    return false;
}
template<class T> void stencil(const T* source, T* output, const std::size_t* shape, std::size_t ndim,
    const std::ptrdiff_t* fp_offsets, std::size_t fp_points, std::ptrdiff_t fp_low_back, std::ptrdiff_t fp_high_back,
    bool erode, Mode mode, double cval, PixelType type, int workers, bool binary=false) {
    const auto width=shape[ndim-1];
    std::size_t small_strides[8];
    std::vector<std::size_t> heap_strides;
    std::size_t* strides=small_strides;
    if (ndim>8) { heap_strides.resize(ndim); strides=heap_strides.data(); }
    strides_for(shape,ndim,strides);
    const auto n=shape[0]*strides[0], rows=n/width;
    if (!fp_points) { std::fill_n(output,n,T(erode)); return; }
    const bool vectorized=has_avx2();
    const bool has_constant=(mode==Mode::constant);
    double minimum=double(std::numeric_limits<T>::lowest()), maximum=double(std::numeric_limits<T>::max());
    if constexpr (std::is_floating_point_v<T>) { minimum=-INFINITY; maximum=INFINITY; }
    const bool below=has_constant && cval<minimum;
    const bool above=has_constant && (std::is_integral_v<T> && sizeof(T)==8
        ? cval>=std::ldexp(1.0,int(sizeof(T)*8)-(std::is_signed_v<T>?1:0))
        : cval>maximum);
    const T fill=detail::morphology_cast<T>(cval);
    const auto left=std::min(width,std::size_t(std::max(std::ptrdiff_t(0),-fp_low_back)));
    const auto right=fp_high_back > std::ptrdiff_t(width) ? std::size_t(0) :
        std::min(width,std::size_t(std::max(std::ptrdiff_t(0),std::ptrdiff_t(width)-fp_high_back)));
    detail::partition(rows,workers,[&](auto begin,auto end,auto) {
        const void* small_pointers[32];
        const T* small_row_sources[32];
        std::size_t small_coordinates[8]{};
        std::vector<const void*> heap_pointers;
        std::vector<const T*> heap_row_sources;
        std::vector<std::size_t> heap_coordinates;
        const void** pointers=small_pointers;
        const T** row_sources=small_row_sources;
        std::size_t* coordinates=small_coordinates;
        if (fp_points>32) {
            heap_pointers.resize(fp_points); heap_row_sources.resize(fp_points);
            pointers=heap_pointers.data(); row_sources=heap_row_sources.data();
        }
        if (ndim>8) { heap_coordinates.assign(ndim,0); coordinates=heap_coordinates.data(); }
        for (auto row=begin;row<end;++row) {
            if (ndim==2) coordinates[0]=row;
            else {
                auto index=row*width;
                for (std::size_t d=0;d+1<ndim;++d) { coordinates[d]=index/strides[d]; index%=strides[d]; }
            }
            bool forced=false;
            std::size_t usable=0;
            for (std::size_t k=0;k<fp_points;++k) {
                std::size_t base=0; bool valid=true;
                for (std::size_t d=0;d+1<ndim;++d) {
                    std::size_t mapped;
                    if (!map_index(std::ptrdiff_t(coordinates[d]),fp_offsets[k*ndim+d],shape[d],mode,mapped)) { valid=false; break; }
                    base+=mapped*strides[d];
                }
                row_sources[k]=valid ? source+base : nullptr;
                if (!valid && ((erode && below) || (!erode && above))) forced=true;
            }
            auto* out=output+row*width;
            const auto border=[&](std::size_t x) {
                if (!has_constant && (!std::is_integral_v<T> || sizeof(T)<8)) {
                    std::size_t mapped0=0;
                    map_index(std::ptrdiff_t(x),fp_offsets[ndim-1],width,mode,mapped0);
                    T value=row_sources[0][mapped0];
                    for (std::size_t k=1;k<fp_points;++k) {
                        if (binary && value==T(!erode)) break;
                        std::size_t mapped=0;
                        map_index(std::ptrdiff_t(x),fp_offsets[k*ndim+ndim-1],width,mode,mapped);
                        value=detail::extrema(value,row_sources[k][mapped],erode);
                    }
                    out[x]=value;
                    return;
                }
                double value=erode ? INFINITY : -INFINITY;
                for (std::size_t k=0;k<fp_points;++k) {
                    std::size_t mapped=0;
                    const bool valid=row_sources[k] && map_index(std::ptrdiff_t(x),fp_offsets[k*ndim+ndim-1],width,mode,mapped);
                    value=detail::extrema(value,valid ? double(row_sources[k][mapped]) : cval,erode);
                    if (binary && value==double(!erode)) break;
                }
                out[x]=detail::morphology_cast<T>(value);
            };
            if (forced) { std::fill(out,out+width,fill); continue; }
            if (left>=right) { for (std::size_t x=0;x<width;++x) border(x); continue; }
            // Build interior pointers once per row, retaining footprint order.
            for (std::size_t k=0;k<fp_points;++k) {
                const bool valid=row_sources[k]!=nullptr;
                if (!valid && ((erode && above) || (!erode && below))) continue;
                pointers[usable++]=valid ? row_sources[k]+std::ptrdiff_t(left)+fp_offsets[k*ndim+ndim-1] : nullptr;
            }
            for (std::size_t x=0;x<left;++x) border(x);
            std::size_t consumed=0;
            if (!usable) { std::fill(out+left,out+right,fill); consumed=right-left; }
#ifdef SLIMCV_AVX2
            else if (vectorized) consumed=simd::morphology_line(pointers,usable,out+left,right-left,type,erode,double(fill),binary);
#else
            (void)vectorized; (void)type;
#endif
            for (auto x=left+consumed;x<right;++x) {
                T value=pointers[0] ? static_cast<const T*>(pointers[0])[x-left] : fill;
                for (std::size_t k=1;k<usable;++k) {
                    if (binary && value==T(!erode)) break;
                    value=detail::extrema(value,pointers[k] ? static_cast<const T*>(pointers[k])[x-left] : fill,erode);
                }
                out[x]=detail::morphology_round(value);
            }
            for (auto x=right;x<width;++x) border(x);
        }
    });
}
template<class T> void stencil(const T* source, T* output, const std::size_t* shape, std::size_t ndim,
    const Plan& fp, bool erode, Mode mode, double cval, PixelType type, int workers, bool binary=false) {
    stencil(source, output, shape, ndim, fp.offsets(), fp.points, fp.low()[ndim-1], fp.high()[ndim-1],
            erode, mode, cval, type, workers, binary);
}
double read_double(const void* source, std::size_t idx, PixelType type) {
    switch (type) {
    case PixelType::boolean: case PixelType::uint8: return double(static_cast<const std::uint8_t*>(source)[idx]);
    case PixelType::int8: return double(static_cast<const std::int8_t*>(source)[idx]);
    case PixelType::uint16: return double(static_cast<const std::uint16_t*>(source)[idx]);
    case PixelType::int16: return double(static_cast<const std::int16_t*>(source)[idx]);
    case PixelType::uint32: return double(static_cast<const std::uint32_t*>(source)[idx]);
    case PixelType::int32: return double(static_cast<const std::int32_t*>(source)[idx]);
    case PixelType::uint64: return double(static_cast<const std::uint64_t*>(source)[idx]);
    case PixelType::int64: return double(static_cast<const std::int64_t*>(source)[idx]);
    case PixelType::float32: return double(static_cast<const float*>(source)[idx]);
    case PixelType::float64: return static_cast<const double*>(source)[idx];
    }
    throw std::invalid_argument("unsupported morphology dtype");
}
void write_double(void* output, std::size_t idx, double value, PixelType type) {
    switch (type) {
    case PixelType::boolean: case PixelType::uint8: static_cast<std::uint8_t*>(output)[idx] = detail::morphology_cast<std::uint8_t>(value); return;
    case PixelType::int8: static_cast<std::int8_t*>(output)[idx] = detail::morphology_cast<std::int8_t>(value); return;
    case PixelType::uint16: static_cast<std::uint16_t*>(output)[idx] = detail::morphology_cast<std::uint16_t>(value); return;
    case PixelType::int16: static_cast<std::int16_t*>(output)[idx] = detail::morphology_cast<std::int16_t>(value); return;
    case PixelType::uint32: static_cast<std::uint32_t*>(output)[idx] = detail::morphology_cast<std::uint32_t>(value); return;
    case PixelType::int32: static_cast<std::int32_t*>(output)[idx] = detail::morphology_cast<std::int32_t>(value); return;
    case PixelType::uint64: static_cast<std::uint64_t*>(output)[idx] = detail::morphology_cast<std::uint64_t>(value); return;
    case PixelType::int64: static_cast<std::int64_t*>(output)[idx] = detail::morphology_cast<std::int64_t>(value); return;
    case PixelType::float32: static_cast<float*>(output)[idx] = detail::morphology_cast<float>(value); return;
    case PixelType::float64: static_cast<double*>(output)[idx] = value; return;
    }
}
void rectangular_axis_double(const void* source, void* output, PixelType type,
    const std::size_t* shape, std::size_t ndim, std::size_t axis, std::ptrdiff_t low, std::ptrdiff_t high,
    bool erode, Mode mode, double cval, int workers) {
    std::size_t small_strides[8];
    std::vector<std::size_t> heap_strides;
    std::size_t* strides=small_strides;
    if (ndim>8) { heap_strides.resize(ndim); strides=heap_strides.data(); }
    strides_for(shape,ndim,strides);
    const auto length=shape[axis], step=strides[axis];
    const auto n=shape[0]*strides[0], lines=n/length, window=std::size_t(high-low+1), extended=length+window-1;
    detail::partition(lines,workers,[&](auto begin,auto end,auto) {
        std::unique_ptr<double[]> values(new double[extended]), prefix(new double[extended]), suffix(new double[extended]);
        for (auto line=begin;line<end;++line) {
            const auto base=(line/step)*length*step+line%step;
            for (std::size_t j=0;j<extended;++j) {
                const auto position=std::ptrdiff_t(j)+low;
                if (position>=0 && std::size_t(position)<length) values[j]=read_double(source,base+std::size_t(position)*step,type);
                else {
                    std::size_t mapped;
                    values[j]=map_index(std::ptrdiff_t(j),low,length,mode,mapped) ? read_double(source,base+mapped*step,type) : cval;
                }
            }
            detail::vhgw_blocks(values.get(),prefix.get(),suffix.get(),extended,window,erode);
            for (std::size_t j=0;j<length;++j)
                write_double(output,base+j*step,detail::extrema(suffix[j],prefix[j+window-1],erode),type);
        }
    });
}
// van Herk/Gil-Werman: linear work per line, independent of window length.
template<class T> void rectangular_axis(const T* source, T* output,
    const std::size_t* shape,std::size_t ndim,std::size_t axis,std::ptrdiff_t low,std::ptrdiff_t high,
    bool erode,Mode mode,double cval,int workers,PixelType type=PixelType::float64) {
    // Casting extrema commutes with monotone float/small-integer conversion.
    // Wide integers must retain SciPy's double-buffer rounding. Out-of-range
    // integer constants also stay double until the final, potentially wrapping cast.
    if constexpr (!std::is_floating_point_v<T>) {
        if (sizeof(T)==8 || !std::isfinite(cval) || cval<double(std::numeric_limits<T>::lowest()) || cval>double(std::numeric_limits<T>::max())) {
            rectangular_axis_double(source,output,type,shape,ndim,axis,low,high,erode,mode,cval,workers);
            return;
        }
    }
    std::size_t small_strides[8];
    std::vector<std::size_t> heap_strides;
    std::size_t* strides=small_strides;
    if (ndim>8) { heap_strides.resize(ndim); strides=heap_strides.data(); }
    strides_for(shape,ndim,strides);
    const auto length=shape[axis], step=strides[axis];
    const auto n=shape[0]*strides[0], lines=n/length, window=std::size_t(high-low+1), extended=length+window-1;
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#else
    (void)type;
#endif
    const auto fill=detail::morphology_cast<T>(cval);
    std::size_t vector_columns=0;
#ifdef SLIMCV_AVX2
    constexpr std::size_t lanes=32/sizeof(T);
    if (vectorized && step>=lanes && extended<=std::numeric_limits<std::size_t>::max()/32) {
        const auto groups=step/lanes;
        vector_columns=groups*lanes;
        // Each trailing-axis block shares the same extended row mapping.
        std::vector<std::size_t> rows(extended);
        for (std::size_t j=0;j<extended;++j) {
            std::size_t mapped;
            rows[j]=map_index(std::ptrdiff_t(j),low,length,mode,mapped)
                ? mapped*step : std::numeric_limits<std::size_t>::max();
        }
        const auto tiles=(lines/step)*groups;
        const auto scratch_count=std::min(tiles,std::size_t(workers));
        std::vector<std::unique_ptr<T[]>> scratch(scratch_count);
        for (auto& buffer : scratch) buffer.reset(new T[extended*lanes]);
        detail::partition(tiles,int(scratch_count),[&](auto begin,auto end,auto worker) {
            for (auto tile=begin;tile<end;++tile) {
                const auto base=(tile/groups)*length*step+(tile%groups)*lanes;
                simd::morphology_column_block(source+base,output+base,length,step,rows.data(),
                    window,scratch[worker].get(),type,erode,double(fill));
            }
        });
    }
#endif
    const auto tail=step-vector_columns;
    if (!tail) return;
    detail::partition((lines/step)*tail,workers,[&](auto begin,auto end,auto) {
        std::unique_ptr<T[]> values(new T[extended]), prefix(new T[extended]), suffix(new T[extended]);
        for (auto line=begin;line<end;++line) {
            const auto base=(line/tail)*length*step+vector_columns+line%tail;
            for (std::size_t j=0;j<extended;++j) {
                const auto position=std::ptrdiff_t(j)+low;
                if (position>=0 && std::size_t(position)<length) values[j]=source[base+std::size_t(position)*step];
                else {
                    std::size_t mapped;
                    values[j]=map_index(std::ptrdiff_t(j),low,length,mode,mapped) ? source[base+mapped*step] : fill;
                }
            }
            detail::vhgw_blocks(values.get(),prefix.get(),suffix.get(),extended,window,erode);
            std::size_t done=0;
#ifdef SLIMCV_AVX2
            if (step==1 && vectorized) {
                const void* pointers[]={suffix.get(),prefix.get()+window-1};
                done=simd::morphology_line(pointers,2,output+base,length,type,erode,0,false);
            }
#endif
            for (auto j=done;j<length;++j) output[base+j*step]=detail::extrema(suffix[j],prefix[j+window-1],erode);
        }
    });
}
template<class T> void apply_footprint(const T* source,T* output,const std::size_t* shape,std::size_t ndim,
    std::size_t n,const Plan& fp,bool erode,Mode mode,double cval,PixelType type,int workers,bool binary) {
    // SciPy's generic ND path casts the border value to the input storage type;
    // its separable min/max filter keeps the original double border value.
    if (!fp.separable) {
        if constexpr (std::is_same_v<T,std::uint64_t>) {
            if (cval<0 && cval>=-9223372036854775808.0) cval=double(std::uint64_t(std::int64_t(cval)));
            else cval=double(detail::morphology_cast<T>(cval));
        } else cval=double(detail::morphology_cast<T>(cval));
    }
    if (!fp.rectangle) { stencil(source,output,shape,ndim,fp,erode,mode,cval,type,workers,binary); return; }
    const auto* fp_low=fp.low();
    const auto* fp_high=fp.high();
    if constexpr (std::is_same_v<T,std::uint8_t>) {
        if (type==PixelType::boolean && fp.separable && ndim==2 &&
            fp_low[0]==-fp_high[0] && fp_low[1]==-fp_high[1] &&
            (fp_high[0]>7 || fp_high[1]>7) &&
            fp_high[0]<std::ptrdiff_t(shape[0]) && fp_high[1]<std::ptrdiff_t(shape[1]) &&
            (mode!=Mode::constant || cval==0 || cval==1)) {
            std::vector<std::ptrdiff_t> rows(shape[0]+std::size_t(2*fp_high[0])),cols(shape[1]+std::size_t(2*fp_high[1]));
            const auto map=[&](auto& indices,auto length,auto low) {
                for (std::size_t j=0;j<indices.size();++j) {
                    std::size_t value;
                    indices[j]=map_index(std::ptrdiff_t(j),low,length,mode,value) ? std::ptrdiff_t(value) : -1;
                }
            };
            map(rows,shape[0],fp_low[0]); map(cols,shape[1],fp_low[1]);
            if (detail::boolean_rectangle_into(source,output,shape[0],shape[1],rows,cols,cval!=0,erode,workers)) return;
        }
    }
    // Small odd rectangles use SIMD separable stencils; large windows use vHGW.
    if (fp.separable) {
        std::size_t small_axes[8];
        std::vector<std::size_t> heap_axes;
        std::size_t* axes=small_axes;
        if (ndim>8) { heap_axes.resize(ndim); axes=heap_axes.data(); }
        std::size_t axes_count=0;
        for (std::size_t d=0;d<ndim;++d) if (fp_low[d] || fp_high[d]) axes[axes_count++]=d;
        if (!axes_count) { std::memcpy(output,source,n*sizeof(T)); return; }
        std::unique_ptr<T[]> a,b;
        const T* current=source;
        for (std::size_t j=0;j<axes_count;++j) {
            const auto axis=axes[j];
            T* destination;
            if (j+1==axes_count) destination=output;
            else if (current==a.get()) { if (!b) b.reset(new T[n]); destination=b.get(); }
            else { if (!a) a.reset(new T[n]); destination=a.get(); }
            const auto width=fp_high[axis]-fp_low[axis]+1;
            if (width<=15) {
                Plan line;
                line.alloc(std::size_t(width),ndim);
                auto* l_lo=line.low_mut(); auto* l_hi=line.high_mut(); auto* l_off=line.offsets_mut();
                std::fill_n(l_lo,ndim,std::ptrdiff_t(0));
                std::fill_n(l_hi,ndim,std::ptrdiff_t(0));
                std::fill_n(l_off,line.points*ndim,std::ptrdiff_t(0));
                l_lo[axis]=fp_low[axis]; l_hi[axis]=fp_high[axis];
                for (std::size_t k=0;k<line.points;++k) l_off[k*ndim+axis]=fp_low[axis]+std::ptrdiff_t(k);
                stencil(current,destination,shape,ndim,line,erode,mode,cval,type,workers,binary);
            } else rectangular_axis(current,destination,shape,ndim,axis,fp_low[axis],fp_high[axis],erode,mode,cval,workers,type);
            current=destination;
        }
    } else {
        std::unique_ptr<double[]> a(new double[n]),b(new double[n]);
        for (std::size_t i=0;i<n;++i) a[i]=double(source[i]);
        auto* current=a.get(); auto* destination=b.get();
        for (std::size_t d=0;d<ndim;++d) if (fp_low[d] || fp_high[d]) {
            rectangular_axis(current,destination,shape,ndim,d,fp_low[d],fp_high[d],erode,mode,cval,workers);
            std::swap(current,destination);
        }
        for (std::size_t i=0;i<n;++i) output[i]=detail::morphology_cast<T>(current[i]);
    }
}
template<class T> MorphologyInfo run_gray(const T* input,T* output,const std::size_t* shape,std::size_t ndim,
    std::size_t n,const Plan* plans,std::size_t plan_count,Op op,Mode mode,double cval,PixelType type,bool binary=false) {
    MorphologyInfo info;
    if (!n) return info;
    if (has_nan(input,n,type) || (mode==Mode::constant && std::isnan(cval))) { info.unsupported_nan=true; return info; }
    const auto workers=detail::active_workers(n);
    const bool boolean=type==PixelType::boolean;
    const auto source_address=reinterpret_cast<std::uintptr_t>(input),target_address=reinterpret_cast<std::uintptr_t>(output);
    std::unique_ptr<T[]> original;
    if ((source_address<=target_address ? target_address-source_address : source_address-target_address)<n*sizeof(T)) {
        original.reset(new T[n]); std::memcpy(original.get(),input,n*sizeof(T)); input=original.get();
    }
    const bool top=op==Op::white_tophat || op==Op::black_tophat;
    const bool two=op==Op::opening || op==Op::closing || top || op==Op::binary_opening || op==Op::binary_closing;
    const bool first_erode=op==Op::erosion || op==Op::opening || op==Op::white_tophat || op==Op::binary_erosion || op==Op::binary_opening;
    std::unique_ptr<T[]> a,b;
    const T* current=input;
    Plan mirrored_plan;
    for (int phase=0;phase<(two?2:1);++phase) {
        const bool erode=phase==0 ? first_erode : !first_erode;
        const bool mirror=binary ? !erode : phase==1;
        Mode actual=mode; double fill=cval; resolve_mode<T>(actual,fill,erode,binary,boolean);
        for (std::size_t f=0;f<plan_count;++f) {
            if (mirror) mirror_plan(plans[f],ndim,mirrored_plan);
            const Plan& fp=mirror ? mirrored_plan : plans[f];
            const bool stable=binary && fp.iterations<1;
            const auto repeats=binary ? fp.iterations : f==0 ? std::max(std::int64_t(1),fp.iterations) : std::max(std::int64_t(0),fp.iterations);
            for (std::int64_t iteration=0;stable || iteration<repeats;++iteration) {
                const bool last=!stable && !top && phase==(two?1:0) && f+1==plan_count && iteration+1==repeats;
                T* destination;
                if (last) destination=output;
                else if (current==a.get()) { if (!b) b.reset(new T[n]); destination=b.get(); }
                else { if (!a) a.reset(new T[n]); destination=a.get(); }
                apply_footprint(current,destination,shape,ndim,n,fp,erode,actual,fill,type,workers,binary);
                const bool unchanged=binary && (stable || repeats>1) && std::memcmp(current,destination,n*sizeof(T))==0;
                current=destination;
                if (unchanged) break;
            }
        }
    }
    if (top) {
        // Per-worker exception flags are merged after independent pixel ranges.
        unsigned char small_invalids[64]{}, small_overflows[64]{};
        std::vector<unsigned char> heap_invalids, heap_overflows;
        unsigned char* invalids=small_invalids;
        unsigned char* overflows=small_overflows;
        if (workers>64) {
            heap_invalids.assign(std::size_t(workers),0);
            heap_overflows.assign(std::size_t(workers),0);
            invalids=heap_invalids.data(); overflows=heap_overflows.data();
        }
        detail::partition(n,workers,[&](auto begin,auto end,auto id) {
            bool invalid=false,overflow=false;
            auto first=begin;
#ifdef SLIMCV_AVX2
            if (has_avx2()) first+=simd::morphology_difference(op==Op::white_tophat ? input+begin : current+begin,
                op==Op::white_tophat ? current+begin : input+begin,output+begin,end-begin,type,invalid,overflow);
#endif
            for (auto i=first;i<end;++i) {
                const T left=op==Op::white_tophat ? input[i] : current[i], right=op==Op::white_tophat ? current[i] : input[i];
                if (boolean) output[i]=T((left!=0)!=(right!=0));
                else if constexpr (std::is_integral_v<T>) {
                    using U=std::make_unsigned_t<T>; const U bits=U(U(left)-U(right)); std::memcpy(output+i,&bits,sizeof(T));
                } else {
                    output[i]=T(left-right);
                    invalid=invalid || (std::isnan(output[i]) && !std::isnan(left) && !std::isnan(right));
                    overflow=overflow || (std::isinf(output[i]) && std::isfinite(left) && std::isfinite(right));
                }
            }
            invalids[id]=static_cast<unsigned char>(invalid); overflows[id]=static_cast<unsigned char>(overflow);
        });
        info.invalid_subtract=std::any_of(invalids,invalids+workers,[](auto v){return v!=0;});
        info.overflow_subtract=std::any_of(overflows,overflows+workers,[](auto v){return v!=0;});
    } else if (current!=output) std::memcpy(output,current,n*sizeof(T));
    return info;
}
template<class T> void truth_into(const void* input,std::uint8_t* output,std::size_t n) {
    const auto* p=static_cast<const T*>(input);
    for (std::size_t i=0;i<n;++i) output[i]=std::uint8_t(p[i]!=0);
}
template<class T> void binary_output(const std::uint8_t* input,void* output,std::size_t n) {
    auto* out=static_cast<T*>(output); for (std::size_t i=0;i<n;++i) out[i]=T(input[i]);
}
MorphologyInfo dispatch_morphology(const void* input,void* output,PixelType in_type,PixelType out_type,
    const std::size_t* shape,std::size_t ndim,const Plan* plans,std::size_t plan_count,Op op,Mode mode,double cval) {
    const bool binary=int(op)>=6;
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/8;
    std::size_t n=1;
    for (std::size_t d=0;d<ndim;++d) { const auto size=shape[d]; if (size>limit || (size && n>limit/size)) throw std::overflow_error("image shape overflows"); n*=size; }
    for (std::size_t f=0;f<plan_count;++f) if (!binary && !plans[f].points) throw std::invalid_argument("All-zero footprint is not supported.");
    if (n && (!input || !output)) throw std::invalid_argument("input and output must be nonnull");
    if (!n) return {};
    if (binary) {
        std::unique_ptr<std::uint8_t[]> normalized(new std::uint8_t[n]);
#define MORPH_TRUTH(KIND,TYPE) case PixelType::KIND: truth_into<TYPE>(input,normalized.get(),n); break
        switch(in_type) {
            MORPH_TRUTH(boolean,std::uint8_t); MORPH_TRUTH(uint8,std::uint8_t); MORPH_TRUTH(int8,std::int8_t);
            MORPH_TRUTH(uint16,std::uint16_t); MORPH_TRUTH(int16,std::int16_t); MORPH_TRUTH(uint32,std::uint32_t);
            MORPH_TRUTH(int32,std::int32_t); MORPH_TRUTH(uint64,std::uint64_t); MORPH_TRUTH(int64,std::int64_t);
            MORPH_TRUTH(float32,float); MORPH_TRUTH(float64,double);
        }
#undef MORPH_TRUTH
        // Normalization snapshots the input before any output write, including
        // when the caller's buffers overlap.
        if (out_type==PixelType::boolean || out_type==PixelType::uint8)
            return run_gray(normalized.get(),static_cast<std::uint8_t*>(output),shape,ndim,n,plans,plan_count,op,mode,cval,PixelType::boolean,true);

        std::unique_ptr<std::uint8_t[]> result(new std::uint8_t[n]);
        auto info=run_gray(normalized.get(),result.get(),shape,ndim,n,plans,plan_count,op,mode,cval,PixelType::boolean,true);
#define MORPH_OUTPUT(KIND,TYPE) case PixelType::KIND: binary_output<TYPE>(result.get(),output,n); break
        switch(out_type) {
            case PixelType::boolean: case PixelType::uint8: break;
            MORPH_OUTPUT(int8,std::int8_t);
            MORPH_OUTPUT(uint16,std::uint16_t); MORPH_OUTPUT(int16,std::int16_t); MORPH_OUTPUT(uint32,std::uint32_t);
            MORPH_OUTPUT(int32,std::int32_t); MORPH_OUTPUT(uint64,std::uint64_t); MORPH_OUTPUT(int64,std::int64_t);
            MORPH_OUTPUT(float32,float); MORPH_OUTPUT(float64,double);
        }
#undef MORPH_OUTPUT
        return info;
    }
#define MORPH_GRAY(KIND,TYPE) case PixelType::KIND: return run_gray(static_cast<const TYPE*>(input),static_cast<TYPE*>(output),shape,ndim,n,plans,plan_count,op,mode,cval,in_type)
    switch(in_type) {
        MORPH_GRAY(boolean,std::uint8_t); MORPH_GRAY(uint8,std::uint8_t); MORPH_GRAY(int8,std::int8_t);
        MORPH_GRAY(uint16,std::uint16_t); MORPH_GRAY(int16,std::int16_t); MORPH_GRAY(uint32,std::uint32_t);
        MORPH_GRAY(int32,std::int32_t); MORPH_GRAY(uint64,std::uint64_t); MORPH_GRAY(int64,std::int64_t);
        MORPH_GRAY(float32,float); MORPH_GRAY(float64,double);
    }
#undef MORPH_GRAY
    throw std::invalid_argument("unsupported morphology dtype");
}
}
namespace detail {
struct MorphologyFootprintView {
    const std::int64_t* offsets = nullptr;
    std::size_t offset_count = 0;
    std::int64_t iterations = 1;
    bool scipy_separable = false;
};
MorphologyInfo morphology_raw_into(const void* input,void* output,PixelType in_type,PixelType out_type,
    const std::size_t* shape,std::size_t ndim,const MorphologyFootprintView* footprints,std::size_t footprint_count,
    Op op,Mode mode,double cval) {
    if (!ndim || !footprint_count) throw std::invalid_argument("shape and footprint sequence must be nonempty");
    (void)pixel_size(in_type); (void)pixel_size(out_type);
    if (int(op)<0 || int(op)>9 || int(mode)<0 || int(mode)>7) throw std::invalid_argument("invalid morphology operation/mode");
    const bool binary=int(op)>=6;
    if (!binary && in_type!=out_type) throw std::invalid_argument("grayscale output dtype must match input");
    if (binary && mode!=Mode::maximum && mode!=Mode::minimum && mode!=Mode::ignore) throw std::invalid_argument("unsupported binary morphology mode");
    Plan small_plans[2];
    std::vector<Plan> heap_plans;
    Plan* plans=small_plans;
    if (footprint_count>2) { heap_plans.resize(footprint_count); plans=heap_plans.data(); }
    for (std::size_t f=0;f<footprint_count;++f)
        init_plan(footprints[f].offsets,footprints[f].offset_count,footprints[f].iterations,footprints[f].scipy_separable,ndim,plans[f]);
    return dispatch_morphology(input,output,in_type,out_type,shape,ndim,plans,footprint_count,op,mode,cval);
}
bool morphology_default_2d_into(const void* input, void* output, PixelType type,
    std::size_t rows, std::size_t cols, bool erode, Mode mode) {
    if (mode != Mode::reflect && mode != Mode::nearest)
        throw std::invalid_argument("morphology_default_2d requires reflect or nearest mode");
    const auto elem_size = pixel_size(type);
    const auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / 8;
    if (rows > limit || cols > limit || (cols && rows > limit / cols))
        throw std::overflow_error("image shape overflows");
    if (!rows || !cols) return true;
    if (!input || !output) throw std::invalid_argument("input and output must be nonnull");
    const std::size_t n = rows * cols;
    const auto byte_count = n * elem_size;
    const auto source_address = reinterpret_cast<std::uintptr_t>(input);
    const auto target_address = reinterpret_cast<std::uintptr_t>(output);
    const bool overlap = (source_address <= target_address
                          ? target_address - source_address
                          : source_address - target_address) < byte_count;
    std::unique_ptr<std::uint64_t[]> original;
    if (overlap) {
        if ((type == PixelType::float32 && has_nan(static_cast<const float*>(input), n, type)) ||
            (type == PixelType::float64 && has_nan(static_cast<const double*>(input), n, type)))
            return false;
        original.reset(new std::uint64_t[(byte_count + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t)]);
        std::memcpy(original.get(), input, byte_count);
        input = original.get();
    }
    const std::size_t shape[2] = {rows, cols};
    static constexpr std::ptrdiff_t cross_offsets[10] = {-1, 0, 0, -1, 0, 0, 0, 1, 1, 0};
    const int workers = detail::active_workers(n);
#ifdef SLIMCV_AVX2
    auto run_cross_avx2 = [&](auto tag) -> bool {
        using T = decltype(tag);
        const auto* src = static_cast<const T*>(input);
        auto* dst = static_cast<T*>(output);
        auto run_slice = [&](std::size_t b, std::size_t e) {
            return erode ? simd::morphology_cross_2d_avx2<T, true>(src, dst, rows, cols, b, e)
                         : simd::morphology_cross_2d_avx2<T, false>(src, dst, rows, cols, b, e);
        };
        if (workers == 1) return run_slice(0, rows);
        std::atomic<bool> ok{true};
        detail::partition(rows, workers, [&](std::size_t b, std::size_t e, std::size_t) {
            if (!run_slice(b, e)) ok.store(false, std::memory_order_relaxed);
        });
        return ok.load(std::memory_order_relaxed);
    };
    if (has_avx2()) {
        if (type == PixelType::boolean || type == PixelType::uint8) return run_cross_avx2(std::uint8_t{});
        if (type == PixelType::uint16) return run_cross_avx2(std::uint16_t{});
        if (type == PixelType::float32) return run_cross_avx2(float{});
        if (type == PixelType::float64) return run_cross_avx2(double{});
    }
#endif
#define MORPH_2D(KIND, TYPE) case PixelType::KIND: { \
    const auto* src = static_cast<const TYPE*>(input); \
    auto* dst = static_cast<TYPE*>(output); \
    if (has_nan(src, n, type)) return false; \
    stencil(src, dst, shape, 2, cross_offsets, 5, -1, 1, erode, mode, 0.0, type, workers, false); \
    return true; \
}
    switch (type) {
        MORPH_2D(boolean, std::uint8_t)
        MORPH_2D(uint8, std::uint8_t)
        MORPH_2D(int8, std::int8_t)
        MORPH_2D(uint16, std::uint16_t)
        MORPH_2D(int16, std::int16_t)
        MORPH_2D(uint32, std::uint32_t)
        MORPH_2D(int32, std::int32_t)
        MORPH_2D(uint64, std::uint64_t)
        MORPH_2D(int64, std::int64_t)
        MORPH_2D(float32, float)
        MORPH_2D(float64, double)
    }
#undef MORPH_2D
    throw std::invalid_argument("unsupported morphology dtype");
}
}
MorphologyInfo morphology_into(const void* input,void* output,PixelType in_type,PixelType out_type,
    const std::vector<std::size_t>& shape,const std::vector<MorphologyFootprint>& footprints,Op op,Mode mode,double cval) {
    if (shape.empty() || footprints.empty()) throw std::invalid_argument("shape and footprint sequence must be nonempty");
    (void)pixel_size(in_type); (void)pixel_size(out_type);
    if (int(op)<0 || int(op)>9 || int(mode)<0 || int(mode)>7) throw std::invalid_argument("invalid morphology operation/mode");
    const bool binary=int(op)>=6;
    if (!binary && in_type!=out_type) throw std::invalid_argument("grayscale output dtype must match input");
    if (binary && mode!=Mode::maximum && mode!=Mode::minimum && mode!=Mode::ignore) throw std::invalid_argument("unsupported binary morphology mode");
    Plan small_plans[2];
    std::vector<Plan> heap_plans;
    Plan* plans=small_plans;
    if (footprints.size()>2) { heap_plans.resize(footprints.size()); plans=heap_plans.data(); }
    for (std::size_t f=0;f<footprints.size();++f)
        init_plan(footprints[f].offsets.data(),footprints[f].offsets.size(),footprints[f].iterations,footprints[f].scipy_separable,shape.size(),plans[f]);
    return dispatch_morphology(input,output,in_type,out_type,shape.data(),shape.size(),plans,footprints.size(),op,mode,cval);
}
} // namespace slimcv
