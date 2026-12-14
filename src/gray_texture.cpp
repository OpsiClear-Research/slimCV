// Source order: scikit-image0.26 feature/texture.py and feature/_texture.pyx.
// BSD-3-Clause; see third_party/scikit-image-LICENSE.txt.
#include <slimcv/gray_texture.hpp>
#include "execution.hpp"
#include "half.hpp"
#include "numpy_pairwise.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__GLIBC__) && defined(__GNUC__) && defined(__x86_64__)
// Both retained NumPy wheels bind this scalar math ABI. The host's default
// GLIBC_2.29 log differs on exceptional inputs; this is a generic primitive
// symbol binding for all values, never a NaN/result rewrite.
extern "C" double gray_texture_numpy_log(double);
__asm__(".symver gray_texture_numpy_log,log@GLIBC_2.2.5");
#endif
namespace slimcv { namespace {
double source_log(double x){
#if defined(__GLIBC__) && defined(__GNUC__) && defined(__x86_64__)
return gray_texture_numpy_log(x);
#else
return std::log(x); // Exact other-platform math ABI remains unassessed.
#endif
}

std::size_t product(std::size_t a,std::size_t b) {if(a&&b>std::numeric_limits<std::size_t>::max()/a)throw std::overflow_error("gray texture allocation overflow");return a*b;}
template<class T>T load(const char* p,bool swap){T v;unsigned char bytes[sizeof(T)];std::memcpy(bytes,p,sizeof(T));if(swap)std::reverse(bytes,bytes+sizeof(T));std::memcpy(&v,bytes,sizeof(T));return v;}
std::uint64_t integer(GrayImageView v,std::size_t r,std::size_t c){const auto* p=static_cast<const char*>(v.data)+std::ptrdiff_t(r)*v.row_stride+std::ptrdiff_t(c)*v.column_stride;
#define LOAD_S(K,T) case GrayIntegerType::K:{auto x=load<T>(p,v.swapped);if(x<0)throw std::invalid_argument("Negative-valued images are not supported.");return static_cast<std::uint64_t>(x);}
#define LOAD_U(K,T) case GrayIntegerType::K:return static_cast<std::uint64_t>(load<T>(p,v.swapped));
switch(v.type){LOAD_S(i8,std::int8_t) LOAD_U(u8,std::uint8_t) LOAD_S(i16,std::int16_t) LOAD_U(u16,std::uint16_t) LOAD_S(i32,std::int32_t) LOAD_U(u32,std::uint32_t) LOAD_S(i64,std::int64_t) LOAD_U(u64,std::uint64_t)}
#undef LOAD_S
#undef LOAD_U
throw std::invalid_argument("gray texture integer type");}
std::ptrdiff_t rounded(double x){if(!std::isfinite(x)||x<=double(std::numeric_limits<std::ptrdiff_t>::min())+1.||x>=double(std::numeric_limits<std::ptrdiff_t>::max())-1.)throw std::invalid_argument("graycomatrix unsafe nonfinite/wide offset");return static_cast<std::ptrdiff_t>(x>=0.?x+.5:x-.5);}
void source_clear();
int budget(int workers){if(workers<0)throw std::invalid_argument("workers must be nonnegative");return workers?workers:get_num_threads();}

template<bool fixed_256>
void count_plane_u8(const std::uint8_t* base, std::ptrdiff_t row_stride, [[maybe_unused]] std::size_t levels,
                    std::ptrdiff_t dr, std::ptrdiff_t dc, std::ptrdiff_t r0, std::ptrdiff_t r1,
                    std::ptrdiff_t c0, std::ptrdiff_t c1, std::uint32_t* local) {
    for (auto r = r0; r < r1; ++r) {
        const auto* first = base + r * row_stride;
        const auto* second = base + (r + dr) * row_stride + dc;
        for (auto c = c0; c < c1; ++c) {
            std::size_t idx;
            if constexpr (fixed_256)
                idx = (std::size_t(first[c]) << 8) | std::size_t(second[c]);
            else
                idx = std::size_t(first[c]) * levels + std::size_t(second[c]);
            ++local[idx];
        }
    }
}

void symmetrize_plane(std::uint32_t* local, std::size_t levels) {
    for (std::size_t i = 0; i < levels; ++i) {
        auto* row = local + i * levels;
        row[i] = row[i] + row[i];
        for (std::size_t j = i + 1; j < levels; ++j) {
            const auto sum = row[j] + local[j * levels + i];
            row[j] = sum;
            local[j * levels + i] = sum;
        }
    }
}

template<std::size_t fixed_planes>
void count_u8(GrayImageView image, std::size_t levels, std::size_t planes, std::size_t plane,
              std::ptrdiff_t dr, std::ptrdiff_t dc, std::ptrdiff_t r0, std::ptrdiff_t r1,
              std::ptrdiff_t c0, std::ptrdiff_t c1, std::uint32_t* counts) {
    if constexpr (fixed_planes != 0) planes = fixed_planes;
    const auto* base = static_cast<const std::uint8_t*>(image.data);
    auto* plane_counts = counts + plane;
    for (auto r = r0; r < r1; ++r) {
        const auto* first = base + r * image.row_stride;
        const auto* second = base + (r + dr) * image.row_stride;
        for (auto c = c0; c < c1; ++c)
            ++plane_counts[(first[c] * levels + second[c + dc]) * planes];
    }
}
struct MatrixLayout {std::size_t planes,cells,size;int workers;};
MatrixLayout matrix_layout(GrayImageView image,const std::vector<double>& distances,
                           const std::vector<double>& angles,std::size_t levels,int workers){
 const int captured=budget(workers);if(!image.writeable)throw std::invalid_argument("buffer source array is read-only");if(image.swapped&&image.type!=GrayIntegerType::i8&&image.type!=GrayIntegerType::u8)throw std::invalid_argument("Big-endian buffer not supported on little-endian compiler");if(!image.data||!image.rows||!image.columns||!levels||distances.empty()||angles.empty())throw std::invalid_argument("graycomatrix empty shape");
 if(image.rows>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())||image.columns>std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))throw std::overflow_error("graycomatrix image extent");
 const auto planes=product(distances.size(),angles.size()),cells=product(levels,levels);
 return {planes,cells,product(cells,planes),captured};
}

void validate_labels(GrayImageView image, std::size_t levels, bool dense_u8) {
    auto invalid_label = []() {
        throw std::invalid_argument("The maximum grayscale value in the image should be smaller than the number of levels.");
    };
    if (dense_u8) {
        const auto* base = static_cast<const std::uint8_t*>(image.data);
        if (levels < 256) {
            for (std::size_t r = 0; r < image.rows; ++r) {
                const auto* row = base + std::ptrdiff_t(r) * image.row_stride;
                if (std::any_of(row, row + image.columns, [levels](auto value) { return value >= levels; }))
                    invalid_label();
            }
        }
    } else {
        for (std::size_t r = 0; r < image.rows; ++r)
            for (std::size_t c = 0; c < image.columns; ++c)
                if (integer(image, r, c) >= levels) invalid_label();
    }
}

struct PlaneOffset {
    std::ptrdiff_t dr, dc;
};

std::vector<PlaneOffset> compute_offsets(const std::vector<double>& distances,
                                         const std::vector<double>& angles) {
    std::vector<PlaneOffset> offsets(distances.size() * angles.size());
    for (std::size_t a = 0; a < angles.size(); ++a) {
        const double angle = angles[a];
        const double sa = std::sin(angle), ca = std::cos(angle);
        for (std::size_t d = 0; d < distances.size(); ++d) {
            const double distance = distances[d];
            offsets[d * angles.size() + a] = {rounded(sa * distance), rounded(ca * distance)};
        }
    }
    return offsets;
}

void count_single_plane(GrayImageView image, std::size_t levels, bool dense_u8,
                        PlaneOffset off, std::uint32_t* local) {
    const auto rows = std::ptrdiff_t(image.rows), cols = std::ptrdiff_t(image.columns);
    if (off.dr >= rows || off.dr <= -rows || off.dc >= cols || off.dc <= -cols) return;
    const auto r0 = std::max(std::ptrdiff_t(0), -off.dr);
    const auto r1 = off.dr > 0 ? rows - off.dr : rows;
    const auto c0 = std::max(std::ptrdiff_t(0), -off.dc);
    const auto c1 = off.dc > 0 ? cols - off.dc : cols;
    if (dense_u8) {
        const auto* base = static_cast<const std::uint8_t*>(image.data);
        if (levels == 256)
            count_plane_u8<true>(base, image.row_stride, 256, off.dr, off.dc, r0, r1, c0, c1, local);
        else
            count_plane_u8<false>(base, image.row_stride, levels, off.dr, off.dc, r0, r1, c0, c1, local);
    } else {
        for (auto r = r0; r < r1; ++r)
            for (auto c = c0; c < c1; ++c) {
                const auto i = integer(image, std::size_t(r), std::size_t(c));
                const auto j = integer(image, std::size_t(r + off.dr), std::size_t(c + off.dc));
                ++local[i * levels + j];
            }
    }
}

void count_single_plane_parallel(GrayImageView image, std::size_t levels, bool dense_u8,
                                 PlaneOffset off, int workers, std::uint32_t* local) {
    const auto rows = std::ptrdiff_t(image.rows), cols = std::ptrdiff_t(image.columns);
    if (off.dr >= rows || off.dr <= -rows || off.dc >= cols || off.dc <= -cols) return;
    const auto r0 = std::max(std::ptrdiff_t(0), -off.dr);
    const auto r1 = off.dr > 0 ? rows - off.dr : rows;
    const auto c0 = std::max(std::ptrdiff_t(0), -off.dc);
    const auto c1 = off.dc > 0 ? cols - off.dc : cols;
    const std::size_t span = std::size_t(r1 - r0);
    const std::size_t cells = levels * levels;
    const int team = (dense_u8 && workers > 1 && span >= 32 && span * std::size_t(c1 - c0) >= detail::parallel_min)
        ? std::min(workers, int(span)) : 1;
    if (team <= 1) {
        count_single_plane(image, levels, dense_u8, off, local);
        return;
    }
    std::vector<std::uint32_t> partials(std::size_t(team) * cells, 0);
    const auto* base = static_cast<const std::uint8_t*>(image.data);
    detail::partition(span, team, [&](std::size_t b, std::size_t e, std::size_t id) {
        auto* dst = partials.data() + id * cells;
        const auto rb = r0 + std::ptrdiff_t(b), re = r0 + std::ptrdiff_t(e);
        if (levels == 256)
            count_plane_u8<true>(base, image.row_stride, 256, off.dr, off.dc, rb, re, c0, c1, dst);
        else
            count_plane_u8<false>(base, image.row_stride, levels, off.dr, off.dc, rb, re, c0, c1, dst);
    });
    for (int t = 0; t < team; ++t) {
        const auto* src = partials.data() + std::size_t(t) * cells;
        for (std::size_t k = 0; k < cells; ++k) local[k] += src[k];
    }
}

void count_matrix(GrayImageView image,const std::vector<double>& distances,const std::vector<double>& angles,
                  std::size_t levels,bool symmetric,MatrixLayout layout,std::uint32_t* counts){
 const auto planes=layout.planes, cells=layout.cells;
 // Validate once before independent plane processing; uint64 labels never cast
 // through signed storage. No source-image bound fixed to retained tiny cases.
 const bool dense_u8=image.type==GrayIntegerType::u8&&image.column_stride==1;
 validate_labels(image, levels, dense_u8);
 const auto offsets = compute_offsets(distances, angles);
 constexpr std::size_t compact_cell_limit = 262144;
 if (cells <= compact_cell_limit) {
  if (planes == 1) {
   count_single_plane_parallel(image, levels, dense_u8, offsets[0], layout.workers, counts);
   if (symmetric) symmetrize_plane(counts, levels);
   return;
  }
  const bool large_work = image.rows >= 32768 || image.columns >= 32768 ||
      image.rows * image.columns >= 32768 / planes;
  const int team = (layout.workers > 1 && large_work)
      ? std::min(layout.workers, int(planes)) : 1;
  std::vector<std::uint32_t> locals(std::size_t(team) * cells);
  detail::partition(planes, team, [&](std::size_t begin, std::size_t end, std::size_t id) {
   auto* local = locals.data() + id * cells;
   for (std::size_t p = begin; p < end; ++p) {
    std::fill_n(local, cells, std::uint32_t{0});
    count_single_plane(image, levels, dense_u8, offsets[p], local);
    if (symmetric) symmetrize_plane(local, levels);
    for (std::size_t k = 0; k < cells; ++k)
     counts[k * planes + p] = local[k];
   }
  });
  return;
 }
 for(std::size_t p=0;p<planes;++p){
  const auto dr=offsets[p].dr, dc=offsets[p].dc;
  const auto rows=std::ptrdiff_t(image.rows),cols=std::ptrdiff_t(image.columns);
  if(dr>=rows||dr<=-rows||dc>=cols||dc<=-cols)continue;
  const auto r0 = std::max(std::ptrdiff_t(0), -dr);
  const auto r1 = dr > 0 ? rows - dr : rows;
  const auto c0 = std::max(std::ptrdiff_t(0), -dc);
  const auto c1 = dc > 0 ? cols - dc : cols;
  if(dense_u8){
   if(planes==4)count_u8<4>(image,levels,planes,p,dr,dc,r0,r1,c0,c1,counts);
   else count_u8<0>(image,levels,planes,p,dr,dc,r0,r1,c0,c1,counts);
  }else for(auto r=r0;r<r1;++r)for(auto c=c0;c<c1;++c){
   const auto i=integer(image,std::size_t(r),std::size_t(c)),j=integer(image,std::size_t(r+dr),std::size_t(c+dc));
   ++counts[(i*levels+j)*planes+p];
  }
 }
 if (symmetric) {
  const auto folded_rows = (levels + 1) / 2;
  const int team = layout.size >= detail::parallel_min ? layout.workers : 1;
  auto row_sym = [&](std::size_t i, std::size_t first_plane, std::size_t end_plane) {
    auto* diag = counts + (i * levels + i) * planes;
    for (auto p = first_plane; p < end_plane; ++p)
     diag[p] = diag[p] + diag[p];

    for (std::size_t j = i + 1; j < levels; ++j) {
     auto* upper = counts + (i * levels + j) * planes;
     auto* lower = counts + (j * levels + i) * planes;
     for (auto p = first_plane; p < end_plane; ++p) {
      const auto sum = upper[p] + lower[p];
      upper[p] = sum;
      lower[p] = sum;
     }
    }
  };
  if (team > 1 && folded_rows < std::size_t(team) && planes > 1) {
   detail::partition(folded_rows * planes, team, [&](auto begin, auto end, auto) {
    for (auto work = begin; work < end; ++work) {
     const auto r = work / planes;
     const auto p = work % planes;
     row_sym(r, p, p + 1);
     if (const auto mirror = levels - 1 - r; mirror > r) row_sym(mirror, p, p + 1);
    }
   });
  } else {
   detail::partition(folded_rows, team, [&](auto begin, auto end, auto) {
    for (auto r = begin; r < end; ++r) {
     row_sym(r, 0, planes);
     if (const auto mirror = levels - 1 - r; mirror > r) row_sym(mirror, 0, planes);
    }
   });
  }
 }
}
void normalize_matrix(GrayImageView image,const std::vector<double>& distances,const std::vector<double>& angles,
                      std::size_t levels,bool symmetric,MatrixLayout layout,double* probabilities){
 const auto planes=layout.planes,cells=layout.cells;
 constexpr std::size_t compact_cell_limit = 262144;
 if (cells <= compact_cell_limit) {
  const bool dense_u8 = image.type == GrayIntegerType::u8 && image.column_stride == 1;
  validate_labels(image, levels, dense_u8);
  const auto offsets = compute_offsets(distances, angles);
  source_clear();
  if (planes == 1) {
   std::vector<std::uint32_t> local(cells, 0);
   count_single_plane_parallel(image, levels, dense_u8, offsets[0], layout.workers, local.data());
   if (symmetric) symmetrize_plane(local.data(), levels);
   double sum = detail::pairwise_sum<double>(cells, [&](auto i) { return double(local[i]); });
   if (sum == 0.) sum = 1.;
   for (std::size_t i = 0; i < cells; ++i) probabilities[i] = double(local[i]) / sum;
   return;
  }
  const bool large_work = image.rows >= 32768 || image.columns >= 32768 ||
      image.rows * image.columns >= 32768 / planes;
  const int team = (layout.workers > 1 && large_work)
      ? std::min(layout.workers, int(planes)) : 1;
  std::vector<std::uint32_t> locals(std::size_t(team) * cells);
  detail::partition(planes, team, [&](std::size_t begin, std::size_t end, std::size_t id) {
   auto* local = locals.data() + id * cells;
   for (std::size_t p = begin; p < end; ++p) {
    std::fill_n(local, cells, std::uint32_t{0});
    count_single_plane(image, levels, dense_u8, offsets[p], local);
    if (symmetric) symmetrize_plane(local, levels);
    double sum = 0.;
    for (std::size_t i = 0; i < cells; ++i) sum += double(local[i]);
    if (sum == 0.) sum = 1.;
    for (std::size_t i = 0; i < cells; ++i)
     probabilities[i * planes + p] = double(local[i]) / sum;
   }
  });
  return;
 }
 {
  // Retain uint32 wraparound in counting and symmetry before float conversion.
  std::vector<std::uint32_t> counts(layout.size);
  count_matrix(image,distances,angles,levels,symmetric,layout,counts.data());
  source_clear();
  for(std::size_t k=0;k<layout.size;++k)probabilities[k]=double(counts[k]);
 }
 for(std::size_t p=0;p<planes;++p){
  double sum=0.;
  if(planes==1)sum=detail::pairwise_sum<double>(cells,[&](auto i){return probabilities[i];});
  else for(std::size_t i=0;i<cells;++i)sum+=probabilities[i*planes+p];
  if(sum==0.)sum=1.;
  for(std::size_t i=0;i<cells;++i)probabilities[i*planes+p]/=sum;
 }
}
}
GrayMatrix graycomatrix(GrayImageView image,const std::vector<double>& distances,const std::vector<double>& angles,
                        std::size_t levels,bool symmetric,bool normed,int workers){
 const auto layout=matrix_layout(image,distances,angles,levels,workers);
 GrayMatrix result{levels,distances.size(),angles.size(),normed,{},{}};
 if(normed){
  result.probabilities.resize(layout.size);
  normalize_matrix(image,distances,angles,levels,symmetric,layout,result.probabilities.data());
 }else{
  result.counts.resize(layout.size);
  count_matrix(image,distances,angles,levels,symmetric,layout,result.counts.data());
 }
 return result;
}
void graycomatrix_into(GrayImageView image,const std::vector<double>& distances,const std::vector<double>& angles,
                      std::size_t levels,bool symmetric,std::uint32_t* counts,double* probabilities,
                      std::size_t capacity,int workers){
 const auto layout=matrix_layout(image,distances,angles,levels,workers);
 if(capacity<layout.size||bool(counts)==bool(probabilities))
  throw std::invalid_argument("graycomatrix output storage mismatch");
 const std::array<std::size_t,8> item_sizes{1,1,2,2,4,4,8,8};
 const auto item=item_sizes.at(static_cast<std::size_t>(image.type));
 const auto output_bytes=product(layout.size,probabilities ? sizeof(double) : sizeof(std::uint32_t));
 const auto* output=probabilities ? static_cast<void*>(probabilities) : static_cast<void*>(counts);
 const auto* base=static_cast<const char*>(image.data);
 const auto stride_extent=[](std::size_t length,std::ptrdiff_t stride){
  const auto magnitude=stride<0 ? std::size_t(0)-std::size_t(stride) : std::size_t(stride);
  return product(length-1,magnitude);
 };
 const auto row_extent=stride_extent(image.rows,image.row_stride);
 const auto col_extent=stride_extent(image.columns,image.column_stride);
 const auto max_span=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
 if(row_extent>max_span-item || col_extent>max_span-item-row_extent)
  throw std::overflow_error("graycomatrix image extent");
 const auto before=(image.row_stride<0 ? row_extent : 0)+(image.column_stride<0 ? col_extent : 0);
 const auto image_begin=reinterpret_cast<std::uintptr_t>(base-before);
 const auto output_begin=reinterpret_cast<std::uintptr_t>(output);
 const bool overlap=image_begin<=output_begin ? output_begin-image_begin<row_extent+col_extent+item
                                             : image_begin-output_begin<output_bytes;
 std::vector<char> staged;
 if(overlap){
  const auto row_bytes=product(image.columns,item);
  staged.resize(product(image.rows,row_bytes));
  for(std::size_t r=0;r<image.rows;++r)for(std::size_t c=0;c<image.columns;++c)
   std::memcpy(staged.data()+r*row_bytes+c*item,base+std::ptrdiff_t(r)*image.row_stride+
               std::ptrdiff_t(c)*image.column_stride,item);
  image.data=staged.data();
  image.row_stride=std::ptrdiff_t(row_bytes);
  image.column_stride=std::ptrdiff_t(item);
 }
 if(probabilities){
  normalize_matrix(image,distances,angles,levels,symmetric,layout,probabilities);
 }else{
  std::fill_n(counts,layout.size,std::uint32_t{0});
  count_matrix(image,distances,angles,levels,symmetric,layout,counts);
 }
}
// NumPy npy_clear_floatstatus_barrier, pinned1.24.4/2.5.4 ieee754.c.src:
// source ufunc boundaries clear only four reportable exceptions, not precision
// or denormal operands. This precedes operations, never overwrites final state.
namespace {
void source_clear(){constexpr int flags=FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID;if(std::fetestexcept(flags))std::feclearexcept(flags);}
unsigned source_flags(){const auto f=std::fetestexcept(FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID);return (f&FE_INVALID?1u:0u)|(f&FE_DIVBYZERO?2u:0u)|(f&FE_OVERFLOW?4u:0u)|(f&FE_UNDERFLOW?8u:0u);}
double ordered_multiply(double left,double right){
#if defined(__GNUC__) && defined(__x86_64__)
// Preserve source np.multiply operand order, including opposite-signed NaNs.
__asm__ volatile("mulsd %1,%0" : "+x"(left) : "x"(right));return left;
#else
return left*right;
#endif
}
}
// Fixed four-axis GLCM temporary metadata, not a general array/type engine.
// NPY_KEEPORDER's stable insertion comparison, pinned nditer_constr.c. Conflicting
// operands keep C-order; broadcast dimensions contribute zero strides.
namespace {
struct GrayLayout {std::array<std::size_t,4>shape;std::array<std::ptrdiff_t,4>strides;};
std::array<int,4> axis_order(GrayLayout a,const GrayLayout* b=nullptr){std::array<int,4>perm{3,2,1,0};for(int i=1;i<4;++i){const int x=perm[i];int pos=i;for(int j=i-1;j>=0;--j){bool ambiguous=true,swap=false;const int y=perm[j];for(const auto* v:std::array<const GrayLayout*,2>{&a,b})if(v&&v->shape[x]>1&&v->shape[y]>1&&v->strides[x]&&v->strides[y]){if(std::abs(v->strides[y])<=std::abs(v->strides[x]))swap=false;else if(ambiguous)swap=true;ambiguous=false;}if(!ambiguous){if(swap)pos=j;else break;}}for(int j=i;j>pos;--j)perm[j]=perm[j-1];perm[pos]=x;}return perm;}
GrayLayout binary_layout(GrayLayout a,GrayLayout b){GrayLayout out{};for(int k=0;k<4;++k)out.shape[k]=std::max(a.shape[k],b.shape[k]);auto order=axis_order(a,&b);std::ptrdiff_t stride=8;for(int k:order){out.strides[k]=stride;stride*=std::ptrdiff_t(out.shape[k]);}return out;}
GrayLayout reduced_layout(GrayLayout a){GrayLayout out{{1,1,a.shape[2],a.shape[3]},{0,0,0,0}};std::ptrdiff_t stride=8;for(int k:axis_order(a))if(k>=2){out.strides[k]=stride;stride*=std::ptrdiff_t(out.shape[k]);}return out;}
GrayLayout packed_layout(GrayLayout a){std::ptrdiff_t stride=8;for(int k:axis_order(a)){a.strides[k]=stride;stride*=std::ptrdiff_t(a.shape[k]);}return a;}
double probability_value(const char* p,GrayNumericType type,bool swapped){
 switch(type){
 case GrayNumericType::boolean:return load<std::uint8_t>(p,false)!=0;
 case GrayNumericType::i8:return double(load<std::int8_t>(p,false));case GrayNumericType::u8:return double(load<std::uint8_t>(p,false));
 case GrayNumericType::i16:return double(load<std::int16_t>(p,swapped));case GrayNumericType::u16:return double(load<std::uint16_t>(p,swapped));
 case GrayNumericType::i32:return double(load<std::int32_t>(p,swapped));case GrayNumericType::u32:return double(load<std::uint32_t>(p,swapped));
 case GrayNumericType::i64:return double(load<std::int64_t>(p,swapped));case GrayNumericType::u64:return double(load<std::uint64_t>(p,swapped));
 case GrayNumericType::f16:return double(detail::decode_half(load<std::uint16_t>(p,swapped)));
 case GrayNumericType::f32:case GrayNumericType::c64:return double(load<float>(p,swapped));
 case GrayNumericType::f64:case GrayNumericType::c128:return load<double>(p,swapped);
 }throw std::invalid_argument("graycoprops POD input type");}
struct GrayData {std::vector<double>v;GrayLayout layout;};

bool dense_f_u32(GrayProbabilityView source, std::size_t cells) {
    constexpr auto item = sizeof(std::uint32_t);
    const auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / item;
    return source.data && source.type == GrayNumericType::u32 && !source.swapped &&
        source.levels > 1 && source.distances > 1 && source.angles > 1 &&
        cells <= limit / source.distances / source.angles &&
        source.strides[0] == std::ptrdiff_t(item) &&
        source.strides[1] == std::ptrdiff_t(source.levels * item) &&
        source.strides[2] == std::ptrdiff_t(cells * item) &&
        source.strides[3] == std::ptrdiff_t(cells * source.distances * item);
}

double f_histogram_correlation(const double* probabilities, std::size_t levels,
                               double* first, double* second, double* di, double* dj) {
    for (std::size_t j = 0; j < levels; ++j)
        for (std::size_t i = 0; i < levels; ++i) {
            const auto k = j * levels + i;
            first[k] = double(i) * probabilities[k];
            second[k] = double(j) * probabilities[k];
        }
    const auto cells = levels * levels;
    const auto mi = 0. + detail::pairwise_sum<double>(cells, [first](auto k) { return first[k]; });
    const auto mj = 0. + detail::pairwise_sum<double>(cells, [second](auto k) { return second[k]; });
    for (std::size_t i = 0; i < levels; ++i) {
        di[i] = double(i) - mi;
        dj[i] = double(i) - mj;
    }

    // Broadcasting the first coordinate puts columns first in its weighted
    // variance. The second coordinate keeps rows first. Covariance visits
    // cells in logical row-major order once the two coordinates are combined.
    double vi = 0., vj = 0.;
    for (std::size_t i = 0; i < levels; ++i) {
        const auto square = di[i] * di[i];
        vi += detail::pairwise_sum<double>(levels, [&](auto j) { return probabilities[j * levels + i] * square; });
    }
    for (std::size_t j = 0; j < levels; ++j) {
        const auto square = dj[j] * dj[j];
        const auto* column = probabilities + j * levels;
        vj += detail::pairwise_sum<double>(levels, [&](auto i) { return column[i] * square; });
    }
    const double si = std::sqrt(vi), sj = std::sqrt(vj);
    if (si < 1e-15 || sj < 1e-15) return 1.;

    double covariance = 0.;
    for (std::size_t i = 0; i < levels; ++i)
        for (std::size_t j = 0; j < levels; ++j)
            covariance += -0. + probabilities[j * levels + i] * (di[i] * dj[j]);
    return covariance / (si * sj);
}

GrayProperties f_histogram_properties(GrayProbabilityView source, GrayProperty property,
                                      std::size_t cells, std::size_t planes) {
    const bool correlation = property == GrayProperty::correlation;
    GrayProperties result{source.distances, source.angles, std::vector<double>(planes), !correlation};
    std::vector<double> values(cells), first(correlation ? cells : 0), second(correlation ? cells : 0);
    std::vector<double> di(correlation ? source.levels : 0), dj(correlation ? source.levels : 0);
    const auto* base = static_cast<const char*>(source.data);
    // uint32 counts give finite, nonnegative probabilities and bounded normal
    // intermediates. No NumPy error callback is needed in this domain.
    source_clear();
    for (std::size_t a = 0; a < source.angles; ++a)
        for (std::size_t d = 0; d < source.distances; ++d) {
            const auto* plane = base + a * source.strides[3] + d * source.strides[2];
            for (std::size_t k = 0; k < cells; ++k)
                values[k] = double(load<std::uint32_t>(plane + k * sizeof(std::uint32_t), false));
            const auto total = 0. + detail::pairwise_sum<double>(cells, [&](auto k) { return values[k]; });
            const auto divisor = total == 0. ? 1. : total;
            for (auto& value : values) value /= divisor;
            double answer;
            if (correlation)
                answer = f_histogram_correlation(values.data(), source.levels,
                    first.data(), second.data(), di.data(), dj.data());
            else {
                for (auto& value : values) value *= value;
                const auto squares = 0. + detail::pairwise_sum<double>(cells, [&](auto k) { return values[k]; });
                answer = property == GrayProperty::energy ? std::sqrt(squares) : squares;
            }
            result.values[d * source.angles + a] = answer;
        }
    return result;
}

template<std::size_t fixed_planes>
GrayProperties graycoprops_impl(GrayProbabilityView source,GrayProperty property,GrayPolicyCallback policy,void* context){
 const auto L=source.levels,planes=fixed_planes?fixed_planes:product(source.distances,source.angles),cells=product(L,L),length=product(cells,planes);
 if(!source.data||!L||!source.distances||!source.angles)throw std::invalid_argument("graycoprops empty shape");
 GrayData P{std::vector<double>(length),packed_layout(GrayLayout{{L,L,source.distances,source.angles},{source.strides[0],source.strides[1],source.strides[2],source.strides[3]}})};
 if((source.type==GrayNumericType::c64||source.type==GrayNumericType::c128)&&policy)policy("complex-cast",0,context);
 const auto* bytes=static_cast<const char*>(source.data);
 constexpr auto count_bytes=sizeof(std::uint32_t);
 if(source.type==GrayNumericType::u32&&!source.swapped&&
    source.strides[3]==std::ptrdiff_t(count_bytes)&&
    source.strides[2]==std::ptrdiff_t(source.angles*count_bytes)&&
    source.strides[1]==std::ptrdiff_t(planes*count_bytes)&&
    source.strides[0]==std::ptrdiff_t(L*planes*count_bytes)){
  for(std::size_t k=0;k<length;++k)P.v[k]=double(load<std::uint32_t>(bytes+k*count_bytes,false));
 }else if(source.type==GrayNumericType::f64&&!source.swapped&&source.strides[3]==8&&
    source.strides[2]==std::ptrdiff_t(source.angles*8)&&source.strides[1]==std::ptrdiff_t(planes*8)&&
    source.strides[0]==std::ptrdiff_t(L*planes*8)){
  std::memcpy(P.v.data(),bytes,length*sizeof(double));
 }else for(std::size_t i=0;i<L;++i)for(std::size_t j=0;j<L;++j)for(std::size_t d=0;d<source.distances;++d)for(std::size_t a=0;a<source.angles;++a){const auto offset=std::ptrdiff_t(i)*source.strides[0]+std::ptrdiff_t(j)*source.strides[1]+std::ptrdiff_t(d)*source.strides[2]+std::ptrdiff_t(a)*source.strides[3];P.v[(i*L+j)*planes+d*source.angles+a]=probability_value(bytes+offset,source.type,source.swapped);}
 auto notify=[&](const char* op){auto flags=source_flags();if(flags&&policy)policy(op,flags,context);};
 const bool power_of_two=(L&(L-1))==0;
 unsigned level_shift=0;
 if(power_of_two)for(auto n=L;n>1;n>>=1)++level_shift;
 auto row_index=[&](std::size_t cell){return power_of_two?cell>>level_shift:cell/L;};
 auto col_index=[&](std::size_t cell){return power_of_two?cell&(L-1):cell%L;};
 auto reduce_expr=[&](GrayLayout layout,auto&& get_elem,bool& flagged){
  source_clear();
  GrayData out{std::vector<double>(planes),reduced_layout(layout)};
  auto order=axis_order(layout);
  int fast_reduction=-1;
  std::size_t chunk=1;
  for(int axis:order)if(layout.shape[axis]>1){if(axis<2){if(fast_reduction<0)fast_reduction=axis;chunk*=L;}else break;}
  if(fast_reduction<0){for(int axis:order)if(axis<2){fast_reduction=axis;break;}}
  if(chunk==1&&fast_reduction!=0){
   std::size_t base=0;
   for(std::size_t i=0;i<L;++i)
    for(std::size_t j=0;j<L;++j,base+=planes)
     for(std::size_t p=0;p<planes;++p)
      out.v[p]+=-0.+get_elem(i,j,base+p,p);
  }else{
   for(std::size_t p=0;p<planes;++p){
    auto get=[&](std::size_t k){
     const std::size_t cell=fast_reduction==0?col_index(k)*L+row_index(k):k;
     return get_elem(row_index(cell),col_index(cell),cell*planes+p,p);
    };
    double sum=0.;
    for(std::size_t begin=0;begin<cells;begin+=chunk)
     sum+=detail::pairwise_sum<double>(chunk,[&](auto idx){return get(begin+idx);});
    out.v[p]=sum;
   }
  }
  flagged=source_flags()!=0;
  return out;
 };
 auto reduction=[&](const GrayData& x){
  bool flagged=false;
  auto out=reduce_expr(x.layout,[&](std::size_t,std::size_t,std::size_t k,std::size_t){return x.v[k];},flagged);
  (void)flagged;
  notify("reduce");
  return out;
 };
 auto transform=[&](const char* op,std::size_t n,GrayLayout layout,auto get){source_clear();GrayData out{std::vector<double>(n),layout};for(std::size_t k=0;k<n;++k)out.v[k]=get(k);notify(op);return out;};
 auto totals=reduction(P);for(auto& t:totals.v)if(t==0.)t=1.;
 source_clear();
 for(std::size_t base=0;base<length;base+=planes)
  for(std::size_t p=0;p<planes;++p)P.v[base+p]/=totals.v[p];
 notify("divide");
 if(property==GrayProperty::invalid)throw std::domain_error("graycoprops invalid property");
 const GrayLayout I{{L,1,1,1},{8,8,8,8}},J{{1,L,1,1},{std::ptrdiff_t(L*8),8,8,8}};
 auto coordinate=[&](bool second){return transform("multiply",length,binary_layout(second?J:I,P.layout),[&](auto k){return ordered_multiply(double(second?col_index(k/planes):row_index(k/planes)),P.v[k]);});};
 auto mean_exact=[&](bool second){return reduction(coordinate(second));};
 auto mean_fused=[&](bool second){
  bool flagged=false;
  auto out=reduce_expr(binary_layout(second?J:I,P.layout),[&](std::size_t i,std::size_t j,std::size_t k,std::size_t){
   return ordered_multiply(double(second?j:i),P.v[k]);
  },flagged);
  if(flagged&&policy)return mean_exact(second);
  return out;
 };
 auto diff_1d=[&](const GrayData& means,bool second,GrayLayout& out_layout){
  out_layout=binary_layout(second?J:I,means.layout);
  source_clear();
  std::vector<double> d(L*planes);
  for(std::size_t idx=0;idx<L;++idx)
   for(std::size_t p=0;p<planes;++p)
    d[idx*planes+p]=double(idx)-means.v[p];
  notify("subtract");
  return d;
 };
 auto variance_fused=[&](const std::vector<double>& delta,GrayLayout delta_layout,bool second){
  source_clear();
  std::vector<double> sq(L*planes);
  for(std::size_t k=0;k<L*planes;++k)sq[k]=delta[k]*delta[k];
  notify("square");
  bool flagged=false;
  const auto weighted_layout=binary_layout(P.layout,delta_layout);
  auto out=reduce_expr(weighted_layout,[&](std::size_t i,std::size_t j,std::size_t k,std::size_t p){
   return ordered_multiply(P.v[k],sq[(second?j:i)*planes+p]);
  },flagged);
  if(flagged&&policy){
   auto weighted=transform("multiply",length,weighted_layout,[&](auto k){
    const std::size_t cell=k/planes,p=k%planes;
    return ordered_multiply(P.v[k],sq[(second?col_index(cell):row_index(cell))*planes+p]);
   });
   return reduction(weighted);
  }
  return out;
 };
 auto root=[&](const GrayData& x){return transform("sqrt",planes,x.layout,[&](auto k){return std::sqrt(x.v[k]);});};
 GrayData answer;
 if(property==GrayProperty::mean)answer=mean_fused(false);
 else if(property==GrayProperty::variance||property==GrayProperty::stddev){
  auto means=mean_fused(false);
  GrayLayout d_layout{};
  auto delta=diff_1d(means,false,d_layout);
  answer=variance_fused(delta,d_layout,false);
  if(property==GrayProperty::stddev)answer=root(answer);
 }
 else if(property==GrayProperty::correlation){
  auto mi=mean_fused(false),mj=mean_fused(true);
  GrayLayout di_layout{},dj_layout{};
  auto di=diff_1d(mi,false,di_layout),dj=diff_1d(mj,true,dj_layout);
  auto si=root(variance_fused(di,di_layout,false)),sj=root(variance_fused(dj,dj_layout,true));
  const auto cross_layout=binary_layout(di_layout,dj_layout);
  const auto weighted_layout=binary_layout(P.layout,cross_layout);
  bool flagged=false;
  auto cov=reduce_expr(weighted_layout,[&](std::size_t i,std::size_t j,std::size_t k,std::size_t p){
   return ordered_multiply(P.v[k],ordered_multiply(di[i*planes+p],dj[j*planes+p]));
  },flagged);
  if(flagged&&policy){
   auto cross=transform("multiply",length,cross_layout,[&](auto k){
    const std::size_t cell=k/planes,p=k%planes;
    return ordered_multiply(di[row_index(cell)*planes+p],dj[col_index(cell)*planes+p]);
   });
   auto weighted=transform("multiply",length,weighted_layout,[&](auto k){return ordered_multiply(P.v[k],cross.v[k]);});
   cov=reduction(weighted);
  }
  std::vector<unsigned char>regular(planes);
  source_clear();
  for(std::size_t k=0;k<planes;++k)regular[k]=!(si.v[k]<1e-15||sj.v[k]<1e-15);
  auto denominator=transform("multiply",planes,binary_layout(si.layout,sj.layout),[&](auto k){return regular[k]?ordered_multiply(si.v[k],sj.v[k]):1.;});
  answer=transform("divide",planes,GrayLayout{{1,1,source.distances,source.angles},{0,0,std::ptrdiff_t(source.angles*8),8}},[&](auto k){return regular[k]?cov.v[k]/denominator.v[k]:1.;});
 }
 else if(property==GrayProperty::entropy){
  const auto w_layout=binary_layout(P.layout,P.layout);
  bool flagged=false;
  answer=reduce_expr(w_layout,[&](std::size_t,std::size_t,std::size_t k,std::size_t){
   const double v=P.v[k];
   return ordered_multiply(v,-(v!=0.?source_log(v):0.));
  },flagged);
  if(flagged&&policy){
   auto logarithm=transform("log",length,P.layout,[&](auto k){return P.v[k]!=0.?source_log(P.v[k]):0.;});
   auto negative=transform("negative",length,logarithm.layout,[&](auto k){return -logarithm.v[k];});
   auto weighted=transform("multiply",length,binary_layout(P.layout,negative.layout),[&](auto k){return ordered_multiply(P.v[k],negative.v[k]);});
   answer=reduction(weighted);
  }
 }
 else if(property==GrayProperty::ASM||property==GrayProperty::energy){
  bool flagged=false;
  answer=reduce_expr(P.layout,[&](std::size_t,std::size_t,std::size_t k,std::size_t){return P.v[k]*P.v[k];},flagged);
  if(flagged&&policy){
   auto weighted=transform("multiply",length,P.layout,[&](auto k){return P.v[k]*P.v[k];});
   answer=reduction(weighted);
  }
  if(property==GrayProperty::energy)answer=root(answer);
 }
 else{
  GrayLayout weights{{L,L,1,1},{std::ptrdiff_t(L*8),8,0,0}};
  auto layout=binary_layout(P.layout,weights);
  std::vector<double> lut(L);
  if(property==GrayProperty::contrast){for(std::size_t d=0;d<L;++d)lut[d]=double(d)*double(d);}
  else if(property==GrayProperty::dissimilarity){for(std::size_t d=0;d<L;++d)lut[d]=double(d);}
  else if(property==GrayProperty::homogeneity){for(std::size_t d=0;d<L;++d)lut[d]=1./(1.+double(d)*double(d));}
  else throw std::invalid_argument("graycoprops property");
  bool flagged=false;
  answer=reduce_expr(layout,[&](std::size_t i,std::size_t j,std::size_t k,std::size_t){
   const std::size_t dist=i>=j?i-j:j-i;
   return ordered_multiply(P.v[k],lut[dist]);
  },flagged);
  if(flagged&&policy){
   auto weighted=transform("multiply",length,layout,[&](auto k){
    const std::size_t cell=k/planes,i=row_index(cell),j=col_index(cell);
    const std::size_t dist=i>=j?i-j:j-i;
    return ordered_multiply(P.v[k],lut[dist]);
   });
   answer=reduction(weighted);
  }
 }
 const bool fortran=answer.layout.strides[2]<answer.layout.strides[3];
 return GrayProperties{source.distances,source.angles,std::move(answer.v),fortran};
}
}

GrayProperties graycoprops(GrayProbabilityView source,GrayProperty property,int workers,GrayPolicyCallback policy,void* context){
 (void)budget(workers);
 const auto planes=product(source.distances,source.angles);
 if(property==GrayProperty::energy||property==GrayProperty::ASM||property==GrayProperty::correlation){
  const auto cells=product(source.levels,source.levels);
  if(dense_f_u32(source,cells)&&std::fegetround()==FE_TONEAREST)
   return f_histogram_properties(source,property,cells,planes);
 }
 if(planes==4)
  return graycoprops_impl<4>(source,property,policy,context);
 return graycoprops_impl<0>(source,property,policy,context);
}
}
