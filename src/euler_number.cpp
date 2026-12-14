#include "euler_number.hpp"
#include "perimeter_crofton.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::detail {
namespace {
void check_workers(int workers){
    if(workers<1||workers>1024)throw std::invalid_argument("Euler worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
}
template<bool Volume>void counts(const EulerInput& in,std::ptrdiff_t* out,int workers){
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    if(in.height<2||in.width<2||(Volume?in.depth<2:in.depth!=1))
        throw std::invalid_argument("Euler input requires zero-padded extents");
    if(in.height>limit/in.width||in.depth>limit/(in.height*in.width))
        throw std::overflow_error("Euler storage extent overflow");
    if(!in.data||!out)throw std::invalid_argument("nonnull Euler buffers required");
    const auto plane=in.height*in.width,total=in.depth*plane;
    const auto team=total>=parallel_min?workers:1;
    const bool vectorized=has_avx2();
#ifndef SLIMCV_AVX2
    (void)vectorized;
#endif
    using Histogram=std::array<std::ptrdiff_t,Volume?256:16>;
    std::vector<Histogram> local(static_cast<std::size_t>(team));
    partition(in.depth*in.height,team,[&](auto begin,auto end,auto worker){
        auto* histogram=local[worker].data();
        for(auto row=begin;row<end;++row){
            const auto z=row/in.height,y=row%in.height;
            if(!y||(Volume&&!z)){histogram[0]+=std::ptrdiff_t(in.width);continue;}
            const auto* current=in.data+row*in.width;const auto* above=current-in.width;
            ++histogram[0];std::size_t x=1; // The complete first column is zero padding.
            if constexpr(Volume){
                const auto* previous=current-plane;const auto* previous_above=previous-in.width;
#ifdef SLIMCV_AVX2
                if(vectorized)x=simd::euler_row(current,above,previous,previous_above,in.width,histogram);
#endif
                for(;x<in.width;++x)++histogram[current[x]+4*current[x-1]+2*above[x]+8*above[x-1]
                    +16*previous[x]+64*previous[x-1]+32*previous_above[x]+128*previous_above[x-1]];
            }else{
#ifdef SLIMCV_AVX2
                if(vectorized)x=simd::crofton_row(current,above,in.width,histogram);
#endif
                for(;x<in.width;++x)++histogram[current[x]+4*current[x-1]+2*above[x]+8*above[x-1]];
            }
        }
    });
    Histogram sum{};
    for(const auto& histogram:local)for(std::size_t i=0;i<sum.size();++i)sum[i]+=histogram[i];
    std::memcpy(out,sum.data(),sizeof(sum));
}

void merge(EulerSum& total, const EulerSum& part) {
    // Each part is a bounded chunk, or a worker total stopped immediately
    // after crossing 2^53. Neither addition can overflow a 64-bit integer.
    if (total.magnitude <= euler_budget) {
        total.numerator += part.numerator;
        total.magnitude += part.magnitude;
    }
}

template<bool Volume>
EulerSum weighted_chunk(const std::uint8_t* front, const std::uint8_t* above,
                        const std::uint8_t* back, const std::uint8_t* back_above,
                        std::size_t count, const std::int8_t* lut, bool vectorized) {
    EulerSum sum;
    std::size_t x = 0;
#ifdef SLIMCV_AVX2
    if constexpr (!Volume) {
        if (vectorized && count >= 32) x = simd::euler_lut_row(front, above, count, lut, sum);
    }
#else
    (void)vectorized;
#endif
    for (; x < count; ++x) {
        unsigned code = front[x + 1] + 4u * front[x] + 2u * above[x + 1] + 8u * above[x];
        if constexpr (Volume)
            code += 16u * back[x + 1] + 64u * back[x] + 32u * back_above[x + 1] + 128u * back_above[x];
        const int weight = lut[code];
        sum.numerator += weight;
        sum.magnitude += static_cast<unsigned>(weight < 0 ? -weight : weight);
    }
    return sum;
}

template<bool Volume>
std::array<EulerSum, 2> direct(const void* image, PositiveRows pixels, std::array<std::size_t, 3> shape,
                               const std::int8_t* lut, const std::int8_t* alternate, int workers) {
    const auto [depth, height, width] = shape;
    const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if ((!Volume && depth != 1) || !lut || lut[0] || (alternate && alternate[0]))
        throw std::invalid_argument("invalid Euler LUT or rank");
    if (width > limit - 2 || height > limit - 2 || depth > limit - 2 ||
        height + 2 > limit / (width + 2) || (Volume ? depth + 2 : 1) > limit / ((height + 2) * (width + 2)))
        throw std::overflow_error("Euler padded extent overflow");
    if (!depth || !height || !width) return {};
    const auto size = depth * height * width;
    if (size > limit / pixels.bytes) throw std::overflow_error("Euler storage extent overflow");
    if (!image) throw std::invalid_argument("nonnull Euler image required");
    // Skip the identically zero outer faces. The remaining configurations
    // span interfaces 0..extent, with a zero pixel on each external side.
    const auto cols = width + 2, rows = height + 1;
    const auto lines = (Volume ? depth + 1 : 1) * rows;
    const auto team = static_cast<int>(std::min<std::size_t>(
        size >= parallel_min ? static_cast<std::size_t>(workers) : 1, lines));
    constexpr std::size_t per_worker = Volume ? 4 : 2;
    const auto scratch_rows = per_worker * static_cast<std::size_t>(team);
    if (cols > limit / scratch_rows) throw std::overflow_error("Euler row scratch overflow");
    std::vector<std::uint8_t> scratch(scratch_rows * cols, 0);
    std::vector<std::array<EulerSum, 2>> local(static_cast<std::size_t>(team));
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
#else
    constexpr bool vectorized = false;
#endif
    const auto fill = [&](std::uint8_t* dst, std::size_t z, std::size_t y) {
        if (z == depth || y == height) std::fill_n(dst + 1, width, std::uint8_t{0});
        else {
            const auto* src = static_cast<const unsigned char*>(image) + (z * height + y) * width * pixels.bytes;
            pixels.fill(src, dst + 1, width, vectorized);
        }
    };
    partition(lines, team, [&](auto begin, auto end, auto worker) {
        auto* above = scratch.data() + worker * per_worker * cols;
        auto* front = above + cols;
        auto* back_above = Volume ? front + cols : nullptr;
        auto* back = Volume ? back_above + cols : nullptr;
        auto& sums = local[worker];
        while (begin < end) {
            const auto z = begin / rows, first = begin % rows;
            const auto stop = first + std::min(rows - first, end - begin);
            const auto previous_z = z ? z - 1 : depth;
            fill(above, z, first ? first - 1 : height);
            if constexpr (Volume) fill(back_above, previous_z, first ? first - 1 : height);
            for (auto y = first; y < stop; ++y) {
                fill(front, z, y);
                if constexpr (Volume) fill(back, previous_z, y);
                for (std::size_t offset = 0; offset < cols - 1;) {
                    // Check the exact absolute-weight guard at chunk, not pixel, granularity.
                    const auto count = std::min<std::size_t>(65536, cols - 1 - offset);
                    const auto add = [&](EulerSum& total, const std::int8_t* weights) {
                        merge(total, weighted_chunk<Volume>(front + offset, above + offset,
                            Volume ? back + offset : nullptr, Volume ? back_above + offset : nullptr,
                            count, weights, vectorized));
                    };
                    add(sums[0], lut);
                    if (alternate) add(sums[1], alternate);
                    offset += count;
                }
                std::swap(front, above);
                if constexpr (Volume) std::swap(back, back_above);
            }
            begin += stop - first;
        }
    });
    std::array<EulerSum, 2> sums{};
    for (const auto& part : local) {
        merge(sums[0], part[0]);
        if (alternate) merge(sums[1], part[1]);
    }
    return sums;
}
}
void euler_counts(const EulerInput& input,bool volume,std::ptrdiff_t* histogram,int workers){
    check_workers(workers);
    if(volume)counts<true>(input,histogram,workers);else counts<false>(input,histogram,workers);
}
bool euler_weighted(const std::ptrdiff_t* histogram,const std::int8_t* coefficients,
                    bool volume,std::int64_t& result,int workers){
    check_workers(workers);
    if(!histogram||!coefficients)throw std::invalid_argument("nonnull Euler weighted buffers required");
    const auto bins=volume?256u:16u;std::uint64_t budget=euler_budget;
    for(std::size_t i=0;i<bins;++i){
        if(histogram[i]<0)throw std::invalid_argument("Euler counts must be nonnegative");
        const auto magnitude=unsigned(coefficients[i]<0?-int(coefficients[i]):int(coefficients[i]));
        if(magnitude){
            const auto count=std::uint64_t(histogram[i]);
            if(count>budget/magnitude)return false;
            budget-=count*magnitude;
        }
    }
    std::int64_t numerator=0;
    for(std::size_t i=0;i<bins;++i)numerator+=std::int64_t(coefficients[i])*std::int64_t(histogram[i]);
    result=volume?numerator/8:numerator;
    return true;
}

std::array<EulerSum, 2> euler_sums(const void* image, PositiveRows pixels, std::array<std::size_t, 3> shape,
                                   bool volume, bool fortran, const std::int8_t* lut,
                                   const std::int8_t* alternate, int workers) {
    check_workers(workers);
    const auto run = [&](const std::int8_t* primary, const std::int8_t* second) {
        return volume ? direct<true>(image, pixels, shape, primary, second, workers)
                      : direct<false>(image, pixels, shape, primary, second, workers);
    };
    if (!fortran || !lut) return run(lut, alternate);
    std::swap(shape[volume ? 0 : 1], shape[2]);
    std::array<std::int8_t, 256> primary, second;
    for (unsigned code = 0; code < (volume ? 256u : 16u); ++code) {
        const auto original = reversed_stencil_axes(code, volume);
        primary[code] = lut[original];
        if (alternate) second[code] = alternate[original];
    }
    return run(primary.data(), alternate ? second.data() : nullptr);
}
}
