#include "slimcv/farid.hpp"
#include "border_index.hpp"
#include "slimcv/small_edge.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "farid_simd.hpp"
#include "simd.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
namespace slimcv {
namespace {
constexpr auto& smooth=detail::farid_smooth;
constexpr double edge[]={.109603762960254,.276690988455557,0,-.276690988455557,-.109603762960254};
constexpr double smooth_gain=smooth[0]+smooth[1]+smooth[2]+smooth[3]+smooth[4];
constexpr double negative_edge[]={edge[0]*smooth[0],edge[1]*smooth[1],0,edge[3]*smooth[3],edge[4]*smooth[4]};
struct Kernel {std::vector<std::ptrdiff_t> coordinates,shifts;std::vector<double> weights;};
Kernel kernel(std::size_t rank,std::ptrdiff_t axis,std::size_t pivot) {
    const auto actual=std::size_t(axis<0 ? axis+std::ptrdiff_t(rank) : axis);
    std::size_t count=1;
    for(std::size_t j=0;j<rank;++j)count*=5;
    Kernel result;result.coordinates.reserve(count*rank);result.shifts.reserve(count);result.weights.reserve(count);
    std::vector<std::size_t> indices(rank);
    for(std::size_t j=0;j<count;++j) {
        auto value=j;
        for(std::size_t d=rank;d>0;--d) {indices[d-1]=value%5;value/=5;}
        double weight=edge[4-indices[actual]];
        // Upstream excludes the literal edge_dim from its smoothing set. A
        // negative edge_dim therefore also smooths its actual derivative axis.
        for(std::size_t d=0;d<rank;++d)if(std::ptrdiff_t(d)!=axis)weight*=smooth[4-indices[d]];
        if(weight==0)continue;
        result.weights.push_back(weight);result.shifts.push_back(std::ptrdiff_t(indices[pivot])-2);
        for(auto index:indices)result.coordinates.push_back(std::ptrdiff_t(index)-2);
    }
    return result;
}
std::size_t checked_count(const std::vector<std::size_t>& shape,std::size_t bytes) {
    if(std::find(shape.begin(),shape.end(),0)!=shape.end())return 0;
    std::size_t count=1;const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/bytes;
    for(auto length:shape) {if(length>limit/count)throw std::overflow_error("Farid dimensions overflow");count*=length;}
    return count;
}
template<class T> double normalized(T value) {
    if constexpr(std::is_same_v<T,std::uint8_t>)return double(value)*(1.0/255.0);
    else return double(value);
}
template<class Output> void store_response(Output& out,double sum,bool directional,bool square) {
    Output value=Output(sum);
    if(square)value=Output(value*value);
    out=directional ? value : Output(out+value);
}

template<class Input,class Output> void dense_axes(const Input* input,Output* output,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& strides,
    const std::vector<std::ptrdiff_t>& axes,FaridBorder border,double cval,bool directional,
    std::size_t count,int workers,bool vectorized) {
    auto pivot=shape.size()-1;while(pivot>0 && shape[pivot]==1)--pivot;
    const auto width=shape[pivot];const bool square=axes.size()>1;
    const bool scalar_interior=!vectorized && width>4 && border!=FaridBorder::constant;
    for(auto axis:axes) {
        const auto plan=kernel(shape.size(),axis,pivot);const auto taps=plan.weights.size();
        detail::partition(count,workers,[&](auto begin,auto end,auto) {
            std::vector<const void*> rows(taps);
            std::vector<std::ptrdiff_t> offsets(scalar_interior ? taps : 0);
            std::vector<std::size_t> coordinates(shape.size());
            while(begin<end) {
                const auto start=begin%width,base=begin-start,stop=std::min(width,start+end-begin);
                for(std::size_t d=0;d<shape.size();++d)coordinates[d]=(base/strides[d])%shape[d];
                for(std::size_t tap=0;tap<taps;++tap) {
                    bool constant=false;std::size_t offset=0;
                    for(std::size_t d=0;d<shape.size();++d)if(d!=pivot) {
                        const auto index=detail::map_border_index(std::ptrdiff_t(coordinates[d])+plan.coordinates[tap*shape.size()+d],shape[d],border);
                        if(index<0) {constant=true;break;}
                        offset+=std::size_t(index)*strides[d];
                    }
                    rows[tap]=constant ? nullptr : static_cast<const void*>(input+offset);
                }
                auto store=[&](std::size_t x,double sum) {
                    store_response(output[base+x],sum,directional,square);
                };
                auto scalar=[&](std::size_t x) {
                    double sum=0;
                    for(std::size_t tap=0;tap<taps;++tap) {
                        const auto column=detail::map_border_index(std::ptrdiff_t(x)+plan.shifts[tap],width,border);
                        const auto* row=static_cast<const Input*>(rows[tap]);
                        const double value=row && column>=0 ? normalized(row[column]) : cval;
                        sum+=value*plan.weights[tap];
                    }
                    store(x,sum);
                };
                auto x=start;for(;x<stop && x<2;++x)scalar(x);
#ifdef SLIMCV_AVX2
                if(vectorized)x=simd::farid_row(rows.data(),plan.shifts.data(),plan.weights.data(),taps,output+base,
                    std::is_same_v<Input,float> ? PixelType::float32 : std::is_same_v<Input,double> ? PixelType::float64 : PixelType::uint8,
                    width,x,stop,cval,directional,square);
#endif
                if(scalar_interior && x<stop && x+2<width) {
                    // Non-constant borders provide a source row for every tap.
                    // Within the pivot interior their displacements stay fixed.
                    const auto* row_input=input+base;
                    for(std::size_t tap=0;tap<taps;++tap)
                        offsets[tap]=static_cast<const Input*>(rows[tap])-row_input+plan.shifts[tap];
                    for(const auto limit=std::min(stop,width-2);x<limit;++x) {
                        const auto* pixel=row_input+x;
                        double sum=0;
                        for(std::size_t tap=0;tap<taps;++tap)
                            sum+=normalized(pixel[offsets[tap]])*plan.weights[tap];
                        store(x,sum);
                    }
                }
                for(;x<stop;++x)scalar(x);
                begin+=stop-start;
            }
        });
    }
}

template<bool Derivative, class Sample>
double axis_response(const Sample& value, const double* weights) {
    double sum = 0;
    sum += value(0) * weights[4];
    sum += value(1) * weights[3];
    if constexpr (!Derivative) sum += value(2) * weights[2];
    sum += value(3) * weights[1];
    sum += value(4) * weights[0];
    return sum;
}

template<bool Derivative,class Input,class Store>
void axis_pass(const Input* input,std::size_t count,std::size_t length,std::size_t stride,
    FaridBorder border,double cval,const double* weights,int workers,Store store) {
    const auto response=[&](const auto& value) {return axis_response<Derivative>(value,weights);};
    const auto mapped=[&](std::size_t coordinate,std::size_t tap) {
        return detail::map_border_index(std::ptrdiff_t(coordinate)+std::ptrdiff_t(tap)-2,length,border);
    };
    detail::partition(count,workers,[&](auto begin,auto end,auto) {
        if(stride==1){
            while(begin<end){
                auto x=begin%length;
                const auto base=begin-x,stop=x+std::min(end-begin,length-x);
                const auto* row=input+base;
                const auto edge_value=[&](std::size_t tap) {
                    const auto position=mapped(x,tap);
                    return position<0 ? cval : normalized(row[position]);
                };
                for(;x<stop && x<2;++x)store(base+x,response(edge_value));
                for(;x<stop && x+2<length;++x){
                    const auto* left=row+x-2;
                    store(base+x,response([&](std::size_t tap){return normalized(left[tap]);}));
                }
                for(;x<stop;++x)store(base+x,response(edge_value));
                begin=base+stop;
            }
        }else{
            while(begin<end){
                const auto coordinate=begin/stride%length,inner=begin%stride;
                const auto stop=begin+std::min(end-begin,stride-inner);
                if(coordinate>=2 && coordinate+2<length){
                    const auto* left=input+begin-2*stride;
                    for(std::size_t offset=0;begin<stop;++offset,++begin){
                        store(begin,response([&](std::size_t tap){return normalized(left[tap*stride+offset]);}));
                    }
                    continue;
                }
                const auto base=begin-coordinate*stride;
                std::array<const Input*,5> samples{};
                for(std::size_t tap=0;tap<samples.size();++tap){
                    if constexpr(Derivative)if(tap==2)continue;
                    const auto position=mapped(coordinate,tap);
                    if(position>=0)samples[tap]=input+base+std::size_t(position)*stride;
                }
                for(std::size_t offset=0;begin<stop;++offset,++begin){
                    store(begin,response([&](std::size_t tap){
                        return samples[tap] ? normalized(samples[tap][offset]) : cval;
                    }));
                }
            }
        }
    });
}

template<class Input, class Output>
void farid_2d_tiled(const Input* input, Output* output, std::size_t height, std::size_t width,
    const std::vector<std::ptrdiff_t>& axes, FaridBorder border, double cval,
    bool directional, int workers, [[maybe_unused]] bool vectorized) {
    constexpr std::size_t tile_w = 128;
    constexpr std::size_t radius = 2;
    const bool square = axes.size() > 1;
    const double smoothed_fill = border == FaridBorder::constant ? cval * smooth_gain : cval;
    detail::partition(height, workers, [&](auto begin, auto end, auto) {
        if (begin == end) return;
        // The vertical derivative reuses horizontally smoothed rows. The
        // horizontal derivative needs one vertically smoothed row and its halo.
        std::array<std::array<double, tile_w>, 5> ring;
        std::array<double, tile_w + 2 * radius> line;
        for (std::size_t x = 0; x < width; x += tile_w) {
            const auto cols = std::min(tile_w, width - x);
            const auto halo_start = std::ptrdiff_t(x) - std::ptrdiff_t(radius);
            const auto source_start = x < radius ? 0 : x - radius;
            const auto source_end = std::min(width, x + cols + radius);
            const auto line_start = std::size_t(std::ptrdiff_t(source_start) - halo_start);
            const auto line_end = line_start + source_end - source_start;

            const auto hsmooth = [&](std::ptrdiff_t y, double* dst) {
                const auto mapped_y = detail::map_border_index(y, height, border);
                if (mapped_y < 0) {
                    std::fill_n(dst, cols, smoothed_fill);
                    return;
                }
                const auto* src = input + std::size_t(mapped_y) * width;
                const auto smooth_border = [&](std::size_t col) {
                    dst[col] = axis_response<false>([&](std::size_t tap) {
                        const auto mapped_x = detail::map_border_index(halo_start +
                            std::ptrdiff_t(col + tap), width, border);
                        return mapped_x < 0 ? cval : normalized(src[mapped_x]);
                    }, smooth);
                };
                std::size_t col = 0;
                for (; col < cols && x + col < radius; ++col) smooth_border(col);
                const auto stop = std::min(cols, width > x + radius ? width - x - radius : 0);
#ifdef SLIMCV_AVX2
                if (vectorized && col < stop) {
                    const auto* left = src + (x + col - radius);
                    const auto length = stop - col;
                    if constexpr (std::is_same_v<Input, std::uint8_t>)
                        col += simd::farid_2d_hsmooth_u8(left, dst + col, length);
                    else if constexpr (std::is_same_v<Input, float>)
                        col += simd::farid_2d_hsmooth_f32(left, dst + col, length);
                    else
                        col += simd::farid_2d_hsmooth_f64(left, dst + col, length);
                }
#endif
                for (; col < stop; ++col) {
                    const auto* left = src + (x + col - radius);
                    dst[col] = axis_response<false>([&](std::size_t tap) {
                        return normalized(left[tap]);
                    }, smooth);
                }
                for (; col < cols; ++col) smooth_border(col);
            };

            for (const auto axis : axes) {
                const auto* weights = axis < 0 ? negative_edge : edge;
                if (axis == 0 || axis == -2) {
                    std::array<double*, 5> rows;
                    for (std::size_t tap = 0; tap < rows.size(); ++tap) {
                        rows[tap] = ring[tap].data();
                        hsmooth(std::ptrdiff_t(begin + tap) - std::ptrdiff_t(radius), rows[tap]);
                    }
                    for (auto y = begin; y < end; ++y) {
                        auto* dst = output + y * width + x;
                        std::size_t col = 0;
#ifdef SLIMCV_AVX2
                        if (vectorized)
                            col = simd::farid_2d_vedge(rows.data(), dst, cols, weights, directional, square);
#endif
                        for (; col < cols; ++col) {
                            const auto value = axis_response<true>([&](std::size_t tap) {
                                return rows[tap][col];
                            }, weights);
                            store_response(dst[col], value, directional, square);
                        }
                        if (y + 1 < end) {
                            std::rotate(rows.begin(), rows.begin() + 1, rows.end());
                            hsmooth(std::ptrdiff_t(y + 1 + radius), rows.back());
                        }
                    }
                    continue;
                }

                for (auto y = begin; y < end; ++y) {
                    std::array<const Input*, 5> rows{};
                    for (std::size_t tap = 0; tap < rows.size(); ++tap) {
                        const auto mapped_y = detail::map_border_index(
                            std::ptrdiff_t(y + tap) - std::ptrdiff_t(radius), height, border);
                        if (mapped_y >= 0) rows[tap] = input + std::size_t(mapped_y) * width;
                    }
                    const auto vsmooth = [&](std::size_t col) {
                        return axis_response<false>([&](std::size_t tap) {
                            return rows[tap] ? normalized(rows[tap][col]) : cval;
                        }, smooth);
                    };
                    auto i = line_start;
#ifdef SLIMCV_AVX2
                    if (vectorized) {
                        auto sources = rows;
                        for (auto& row : sources) if (row) row += source_start;
                        i += simd::farid_2d_vsmooth(sources.data(), line.data() + i, line_end - i, cval);
                    }
#endif
                    for (; i < line_end; ++i) line[i] = vsmooth(source_start + i - line_start);
                    // Extend the smoothed row, so a constant halo gets the
                    // smoothing gain and wrap can use the opposite image edge.
                    const auto smooth_halo = [&](std::size_t col) {
                        const auto mapped = detail::map_border_index(halo_start + std::ptrdiff_t(col), width, border);
                        if (mapped < 0) return smoothed_fill;
                        const auto source = std::size_t(mapped);
                        if (source >= source_start && source < source_end)
                            return line[line_start + source - source_start];
                        return vsmooth(source);
                    };
                    for (i = 0; i < line_start; ++i) line[i] = smooth_halo(i);
                    for (i = line_end; i < cols + 2 * radius; ++i) line[i] = smooth_halo(i);

                    auto* dst = output + y * width + x;
                    std::size_t col = 0;
#ifdef SLIMCV_AVX2
                    if (vectorized)
                        col = simd::farid_2d_hedge(line.data(), dst, cols, weights, directional, square);
#endif
                    for (; col < cols; ++col) {
                        const auto value = axis_response<true>([&](std::size_t tap) {
                            return line[col + tap];
                        }, weights);
                        store_response(dst[col], value, directional, square);
                    }
                }
            }
        }
    });
}

template<class Input,class Output> void separable_axes(const Input* input,Output* output,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& strides,
    const std::vector<std::ptrdiff_t>& axes,FaridBorder border,double cval,bool directional,
    std::size_t count,int workers) {
    auto first=std::make_unique_for_overwrite<double[]>(count);
    auto second=shape.size()>2 ? std::make_unique_for_overwrite<double[]>(count) : nullptr;
    const bool square=axes.size()>1;
    for(auto axis:axes){
        const auto actual=std::size_t(axis<0 ? axis+std::ptrdiff_t(shape.size()) : axis);
        const double* current=nullptr;
        double fill=cval;
        for(std::size_t d=0;d<shape.size();++d){
            if(d==actual)continue;
            auto* target=current==first.get() ? second.get() : first.get();
            const auto store=[&](std::size_t i,double value){target[i]=value;};
            if(current)axis_pass<false>(current,count,shape[d],strides[d],border,fill,smooth,workers,store);
            else axis_pass<false>(input,count,shape[d],strides[d],border,fill,smooth,workers,store);
            current=target;
            // A constant extension undergoes the same smoothing as the image.
            if(border==FaridBorder::constant)fill*=smooth_gain;
        }
        const auto* weights=axis<0 ? negative_edge : edge;
        axis_pass<true>(current,count,shape[actual],strides[actual],border,fill,weights,workers,
            [&](std::size_t i,double value){store_response(output[i],value,directional,square);});
    }
}

template<class Output> bool separable_sample(double value) {
    const auto magnitude=std::abs(value);
    const auto maximum=std::is_same_v<Output,float> ? 65536. : 1e12;
    if(!(magnitude<=maximum))return false;
    if(magnitude==0)return true;
    // Widened half subnormals can expose different signed cancellation.
    if constexpr(std::is_same_v<Output,float>)if(magnitude<0x1p-14){
        const double half_units=magnitude*0x1p24;
        if(half_units==std::trunc(half_units))return false;
    }
    return magnitude>=std::sqrt(double(std::numeric_limits<Output>::min()));
}

template<class Input,class Output> void run(const Input* input,Output* output,const std::vector<std::size_t>& shape,
    const std::vector<std::ptrdiff_t>& axes,FaridBorder border,double cval,bool directional) {
    if(int(border)<0 || int(border)>4)throw std::invalid_argument("unsupported Farid border mode");
    if(directional && axes.size()!=1)throw std::invalid_argument("one directional Farid axis required");
    for(auto axis:axes)if(axis < -std::ptrdiff_t(shape.size()) || axis>=std::ptrdiff_t(shape.size()))throw std::invalid_argument("Farid axis out of range");
    const auto count=checked_count(shape,sizeof(Output));if(!count)return;
    if(!output || (!input && !axes.empty()))throw std::invalid_argument("nonnull Farid storage required");
    const auto workers=detail::active_workers(count);
    detail::partition(count,workers,[&](auto begin,auto end,auto){std::fill(output+begin,output+end,Output(0));});
    if(axes.empty())return;
    if(shape.size()>8)throw std::length_error("Farid kernel exceeds native plan capacity");
    std::vector<std::size_t> strides(shape.size(),1);
    for(std::size_t d=shape.size()-1;d>0;--d)strides[d-1]=strides[d]*shape[d];
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#else
    constexpr bool vectorized=false;
#endif
    // Preserve the ordered dense dot product where reassociation can change
    // large cancellation residuals, nonfinite values, or subnormal rounding.
    bool separable=shape.size()>1 && count<=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double)
        && (border!=FaridBorder::constant || separable_sample<Output>(cval));
    if constexpr(!std::is_same_v<Input,std::uint8_t>){
        if(separable)separable=std::all_of(input,input+count,[](Input value){return separable_sample<Output>(value);});
    }
    if(separable && shape.size()==2)
        farid_2d_tiled(input,output,shape[0],shape[1],axes,border,cval,directional,workers,vectorized);
    else if(separable)separable_axes(input,output,shape,strides,axes,border,cval,directional,count,workers);
    else dense_axes(input,output,shape,strides,axes,border,cval,directional,count,workers,vectorized);
    const bool square=axes.size()>1;
    if(square) {
        const Output divisor=std::sqrt(Output(shape.size()));
        detail::partition(count,workers,[&](auto begin,auto end,auto) {
#ifdef SLIMCV_AVX2
            if(vectorized)begin+=simd::farid_finish(output+begin,end-begin,double(divisor));
#endif
            for(auto i=begin;i<end;++i)output[i]=Output(std::sqrt(output[i])/divisor);
        });
    }
}
}
void farid_into(const void* input,void* output,PixelType type,const std::vector<std::size_t>& shape,
    const std::vector<std::ptrdiff_t>& axes,FaridBorder border,double cval,bool directional) {
    const auto count=checked_count(shape,type==PixelType::float32 ? sizeof(float) : sizeof(double));
    if(type==PixelType::float32)run(static_cast<const float*>(input),static_cast<float*>(output),shape,axes,border,cval,directional);
    else if(type==PixelType::float64)run(static_cast<const double*>(input),static_cast<double*>(output),shape,axes,border,cval,directional);
    else if(type==PixelType::uint8)run(static_cast<const std::uint8_t*>(input),static_cast<double*>(output),shape,axes,border,cval,directional);
    else {
        std::unique_ptr<double[]> prepared(new double[count]);
        convert_into(input,prepared.get(),count,type,PixelType::float64);
        run(prepared.get(),static_cast<double*>(output),shape,axes,border,cval,directional);
    }
}
void farid_half_into(const std::uint16_t* input,float* output,const std::vector<std::size_t>& shape,
    const std::vector<std::ptrdiff_t>& axes,FaridBorder border,double cval,bool directional) {
    const auto count=checked_count(shape,sizeof(float));std::unique_ptr<float[]> prepared(new float[count]);
    edge_half_to_float(input,prepared.get(),count);run(prepared.get(),output,shape,axes,border,cval,directional);
}
}
