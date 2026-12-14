#include "morphology_detail.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <memory>

namespace slimcv::detail {
namespace {
void insert(std::uint64_t* output,std::size_t index,std::uint64_t bits,std::size_t count) {
    const auto word=index/64,shift=index%64;
    output[word]|=bits<<shift;
    if (shift+count>64) output[word+1]|=bits>>(64-shift);
}
bool pack(const std::uint8_t* source,std::uint64_t* output,std::size_t n,std::size_t offset) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) return simd::boolean_pack(source,output,n,offset);
#endif
    for (std::size_t j=0;j<n;++j) {
        if (source[j]>1) return false;
        if (source[j]) insert(output,j+offset,1,1);
    }
    return true;
}
void combine(const std::uint64_t* a,const std::uint64_t* b,std::uint64_t* out,std::size_t n,bool erode) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if (has_avx2()) i=simd::boolean_combine(a,b,out,n,erode);
#endif
    for (;i<n;++i) out[i]=erode ? a[i]&b[i] : a[i]|b[i];
}
void shift_reduce(std::uint64_t* data,std::size_t n,std::size_t shift,bool erode) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if (has_avx2()) i=simd::boolean_shift_reduce(data,n,shift,erode);
#endif
    const auto words=shift/64,bits=shift%64;
    for (;i<n;++i) {
        std::uint64_t value=0;
        if (i+words<n) {
            value=data[i+words]>>bits;
            if (bits && i+words+1<n) value|=data[i+words+1]<<(64-bits);
        }
        data[i]=erode ? data[i]&value : data[i]|value;
    }
}
void unpack(const std::uint64_t* input,std::uint8_t* output,std::size_t n) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if (has_avx2()) i=simd::boolean_unpack(input,output,n);
#endif
    for (;i<n;++i) output[i]=std::uint8_t((input[i/64]>>(i%64))&1);
}
}
// The input must contain only raw 0/1 bytes. Reject noncanonical bool storage
// before writing output so the general grayscale path can preserve its bytes.
bool boolean_rectangle_into(const std::uint8_t* source,std::uint8_t* output,std::size_t height,std::size_t width,
    const std::vector<std::ptrdiff_t>& rows,const std::vector<std::ptrdiff_t>& cols,bool fill,bool erode,int workers) {
    const auto extended=rows.size(),words=(cols.size()+63)/64;
    if (extended>std::numeric_limits<std::size_t>::max()/words/sizeof(std::uint64_t)) return false;
    const auto count=extended*words,vertical=extended-height+1,horizontal=cols.size()-width+1;
    const auto offset=(cols.size()-width)/2;
    std::unique_ptr<std::uint64_t[]> image(new std::uint64_t[count]),prefix(new std::uint64_t[count]),suffix(new std::uint64_t[count]);
    std::vector<unsigned char> invalid(std::size_t(workers),0);
    partition(extended,workers,[&](auto begin,auto end,auto id) {
        bool valid=true;
        for (auto y=begin;y<end;++y) {
            auto* line=image.get()+y*words;
            if (rows[y]<0) { std::fill(line,line+words,fill ? ~std::uint64_t(0) : 0); continue; }
            std::fill(line,line+words,0);
            const auto* input=source+std::size_t(rows[y])*width;
            if (!pack(input,line,width,offset)) { valid=false; continue; }
            for (std::size_t j=0;j<offset;++j) {
                const auto left=cols[j]<0 ? std::uint8_t(fill) : input[std::size_t(cols[j])];
                const auto right_index=j+width+offset;
                const auto right=cols[right_index]<0 ? std::uint8_t(fill) : input[std::size_t(cols[right_index])];
                if (left) insert(line,j,1,1);
                if (right) insert(line,right_index,1,1);
            }
        }
        invalid[id]=static_cast<unsigned char>(!valid);
    });
    if (std::any_of(invalid.begin(),invalid.end(),[](auto v){return v!=0;})) return false;
    const auto block_count = (extended + vertical - 1) / vertical;
    if (block_count > 1 || workers <= 1 || words < 16) {
        partition(block_count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            if (begin >= end) return;
            const auto row_begin = begin * vertical;
            const auto row_end = std::min(extended, end * vertical);
            vhgw_blocks(image.get() + row_begin * words, prefix.get() + row_begin * words,
                        suffix.get() + row_begin * words, row_end - row_begin, vertical, words,
                        [words](const std::uint64_t* input, std::uint64_t* output) {
                            std::memcpy(output, input, words * sizeof(std::uint64_t));
                        },
                        [words, erode](const std::uint64_t* a, const std::uint64_t* b, std::uint64_t* output) {
                            combine(a, b, output, words, erode);
                        });
        });
    } else {
        constexpr std::size_t chunk_words = 8;
        const auto chunk_count = (words + chunk_words - 1) / chunk_words;
        partition(chunk_count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            if (begin >= end) return;
            const auto w_begin = begin * chunk_words;
            const auto w_count = std::min(words, end * chunk_words) - w_begin;
            vhgw_blocks(image.get() + w_begin, prefix.get() + w_begin, suffix.get() + w_begin,
                        extended, vertical, words,
                        [w_count](const std::uint64_t* input, std::uint64_t* output) {
                            std::memcpy(output, input, w_count * sizeof(std::uint64_t));
                        },
                        [w_count, erode](const std::uint64_t* a, const std::uint64_t* b, std::uint64_t* output) {
                            combine(a, b, output, w_count, erode);
                        });
        });
    }
    partition(height,workers,[&](auto begin,auto end,auto) {
        std::unique_ptr<std::uint64_t[]> line(new std::uint64_t[words]);
        for (auto y=begin;y<end;++y) {
            combine(suffix.get()+y*words,prefix.get()+(y+vertical-1)*words,line.get(),words,erode);
            std::size_t span=1;
            while (span<=horizontal/2) { shift_reduce(line.get(),words,span,erode); span*=2; }
            if (span<horizontal) shift_reduce(line.get(),words,horizontal-span,erode);
            unpack(line.get(),output+y*width,width);
        }
    });
    return true;
}
}
