#include "perimeter.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::detail {
namespace {
void check_workers(int workers){
    if(workers<1||workers>1024)throw std::invalid_argument("Perimeter worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
}
}
std::size_t perimeter_counts(const std::uint8_t* image,std::size_t height,std::size_t width,
    bool cross,std::ptrdiff_t* histogram,int workers){
    check_workers(workers);
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    if(height>limit-2||width>limit-2||(height+2)>limit/(width+2))
        throw std::overflow_error("Perimeter padded extent overflow");
    const auto n=height*width,cols=width+2;
    if(!histogram||(n&&!image))throw std::invalid_argument("nonnull Perimeter buffers required");
    if (!n) {
        std::fill_n(histogram, 256, std::ptrdiff_t{0});
        return 50;
    }
    const auto team = static_cast<int>(std::min<std::size_t>(
        n >= parallel_min ? static_cast<std::size_t>(workers) : 1, height));
    const auto scratch_rows = static_cast<std::size_t>(team) * 3;
    if (cols > limit / scratch_rows) throw std::overflow_error("Perimeter row scratch overflow");
    std::vector<std::uint8_t> scratch(scratch_rows * cols, 0);
    using Histogram = std::array<std::ptrdiff_t, 256>;
    std::vector<Histogram> local(static_cast<std::size_t>(team));
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
#endif
    // Each rolling row has a permanent zero halo at either end. Binary
    // erosion subtracts a truth value, not the minimum input byte.
    const auto border_row = [&](std::size_t y, std::uint8_t* out) {
        if (y == height) {
            std::fill_n(out, width, std::uint8_t{0});
            return;
        }
        const auto* row = image + y * width;
        if (y == 0 || y + 1 == height || width < 3) {
            std::copy_n(row, width, out);
            return;
        }
        const auto* above = row - width;
        const auto* below = row + width;
        out[0] = row[0];
        for (std::size_t x = 1; x + 1 < width; ++x) {
            const bool inner = row[x] && row[x - 1] && row[x + 1] && above[x] && below[x] &&
                (cross || (above[x - 1] && above[x + 1] && below[x - 1] && below[x + 1]));
            out[x] = static_cast<std::uint8_t>(row[x] - inner);
        }
        out[width - 1] = row[width - 1];
    };
    partition(height, team, [&](auto begin, auto end, auto worker) {
        if (begin == end) return;
        auto* previous = scratch.data() + worker * 3 * cols + 1;
        auto* current = previous + cols;
        auto* next = current + cols;
        if (begin) border_row(begin - 1, previous);
        border_row(begin, current);
        auto* counts=local[worker].data();
        for(auto y=begin;y<end;++y){
            border_row(y + 1, next);
            std::size_t x = 0;
#ifdef SLIMCV_AVX2
            if(vectorized)x=simd::perimeter_row(previous,current,next,width,counts);
#endif
            for(;x<width;++x){
                const auto j=std::ptrdiff_t(x);
                const auto value=current[j]+2u*(previous[j]+next[j]+current[j-1]+current[j+1])
                    +10u*(previous[j-1]+previous[j+1]+next[j-1]+next[j+1]);
                ++counts[value&255u];
            }
            std::swap(previous, current);
            std::swap(current, next);
        }
    });
    Histogram total{};
    for(const auto& counts:local)for(std::size_t i=0;i<256;++i)total[i]+=counts[i];
    std::size_t length=256;while(length>50&&!total[length-1])--length;
    std::memcpy(histogram,total.data(),sizeof(total));return length;
}
double perimeter_weighted(const std::ptrdiff_t* histogram,const double* weights,int workers){
    check_workers(workers);
    if(!histogram||!weights)throw std::invalid_argument("nonnull Perimeter weighted buffers required");
    struct Capture {
        std::fenv_t saved;
        Capture(){if(std::feholdexcept(&saved))throw std::runtime_error("cannot capture Perimeter floating environment");}
        ~Capture(){std::fesetenv(&saved);}
    } capture;
    double result=0.;
    for(std::size_t i=0;i<50;++i)result+=double(histogram[i])*weights[i];
    return result;
}
}
