#include "slimcv/gabor_filter.hpp"
#include "slimcv/convolve.hpp"
#include "checked_math.hpp"
#include "border_index.hpp"
#include "separable_stencil.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include "gabor_filter_detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv { namespace {
std::size_t multiply(std::size_t a,std::size_t b) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double);
    std::size_t out;
    if (!slimcv::detail::try_multiply(a, b, limit, out)) throw std::overflow_error("Gabor filter dimensions overflow");
    return out;
}
// ndimage's integer stores truncate and wrap; never invoke undefined C++
// floating-to-integer conversion for nonfinite or out-of-range intermediates.
std::int32_t truncate32(double x) {return x>=-2147483648. && x<2147483648. ? std::int32_t(x) : std::numeric_limits<std::int32_t>::min();}
std::int64_t truncate64(double x) {return x>=-9223372036854775808. && x<9223372036854775808. ? std::int64_t(x) : std::numeric_limits<std::int64_t>::min();}
template<class T> T cast(double x) {
    if constexpr(std::is_floating_point_v<T>)return T(x);
    else {
        using U=std::make_unsigned_t<T>;U bits;
        if constexpr(sizeof(T)<4)bits=U(std::uint32_t(truncate32(x)));
        else if constexpr(sizeof(T)==4 && std::is_signed_v<T>)bits=U(truncate32(x));
        else if constexpr(sizeof(T)==4)bits=U(truncate64(x));
        else if constexpr(std::is_signed_v<T>)bits=U(truncate64(x));
        else bits=x>=9223372036854775808. ? U(truncate64(x-9223372036854775808.))+U(1ULL<<63) : U(truncate64(x));
        T result;std::memcpy(&result,&bits,sizeof(T));return result;
    }
}
template<class T> void store(void* destination,std::size_t offset,const double* values,std::size_t width) {
    auto* out=static_cast<T*>(destination)+offset;std::size_t x=0;
#ifdef SLIMCV_AVX2
    if constexpr(std::is_same_v<T,float>)if(has_avx2())x=simd::gabor_filter_store_float(values,out,width);
#endif
    for(;x<width;++x){
        const auto v=values[x];
        if constexpr(std::is_unsigned_v<T>)out[x]=v>-1 ? cast<T>(v) : T(T(0)-cast<T>(-v));
        else out[x]=cast<T>(v);
    }
}
template<class T> void prepare(const void* image,double* padded,std::size_t height,std::size_t width,
    std::size_t pitch,const std::vector<std::ptrdiff_t>& xmap,[[maybe_unused]] PixelType type,double cval,int workers) {
    const auto radius=(pitch-width)/2;
    detail::partition(height,workers,[&](auto begin,auto end,auto){
        for(auto y=begin;y<end;++y){auto* row=padded+y*pitch;const auto* source=static_cast<const T*>(image)+y*width;
            std::size_t x=0;
#ifdef SLIMCV_AVX2
            if(has_avx2()){
                if constexpr(std::is_same_v<T,float>)x=simd::gabor_filter_widen_float(source,row+radius,width);
                else x=simd::gaussian_prepare(source,row+radius,width,type==PixelType::boolean ? PixelType::uint8 : type,true);
            }
#endif
            if constexpr(std::is_same_v<T,double>){std::copy_n(source,width,row+radius);x=width;}
            for(;x<width;++x)row[radius+x]=double(source[x]);
            for(x=0;x<radius;++x)row[x]=xmap[x]<0 ? cval : double(source[std::size_t(xmap[x])]);
            for(x=radius+width;x<pitch;++x)row[x]=xmap[x]<0 ? cval : double(source[std::size_t(xmap[x])]);
        }
    });
}
using PrepareRows = void (*)(const void*,double*,std::size_t,std::size_t,std::size_t,
                             const std::vector<std::ptrdiff_t>&,PixelType,double,int);
using StoreRow = void (*)(void*,std::size_t,const double*,std::size_t);

bool all_finite_image(const void* image,PixelType type,std::size_t count) {
    if(type==PixelType::uint8)return true;
    if(type==PixelType::float32) {
        const auto* src=static_cast<const float*>(image);
        for(std::size_t i=0;i<count;++i)if(!std::isfinite(src[i]))return false;
        return true;
    }
    if(type==PixelType::float64) {
        const auto* src=static_cast<const double*>(image);
        for(std::size_t i=0;i<count;++i)if(!std::isfinite(src[i]))return false;
        return true;
    }
    return false;
}

bool try_convolve_separable(const void* image,void* real,void* imaginary,PixelType type,
    std::size_t height,std::size_t width,const std::vector<double>& kr,const std::vector<double>& ki,
    bool single,std::size_t kh,std::size_t kw,GaussianBorder border,double cval,StoreRow store_row,bool verified_finite) {
    if(!std::isfinite(cval))return false;
    const auto count=height*width;
    if(!verified_finite && !all_finite_image(image,type,count))return false;

    double peak=0.;
    for(std::size_t i=0;i<kh*kw;++i)peak=std::max(peak,std::max(std::abs(kr[i]),std::abs(ki[i])));
    if(peak==0.)return false;
    const double tol=(single ? 1e-6 : 1e-13)*peak;

    // Case 1: K(y, x) = vy[y] * (hx_re[x] + i * hx_im[x]) (theta == 0 / pi)
    std::vector<double> vy(kh),hx_re(kw),hx_im(kw);
    bool v_sep=false;
    {
        std::size_t py=0;double best_row=0.;
        for(std::size_t y=0;y<kh;++y) {
            double s=0.;
            for(std::size_t x=0;x<kw;++x)s+=std::abs(kr[y*kw+x])+std::abs(ki[y*kw+x]);
            if(s>best_row){best_row=s;py=y;}
        }
        std::size_t px=0;double best_val=0.;bool use_re=true;
        for(std::size_t x=0;x<kw;++x) {
            hx_re[x]=kr[py*kw+x];hx_im[x]=ki[py*kw+x];
            if(std::abs(hx_re[x])>best_val){best_val=std::abs(hx_re[x]);px=x;use_re=true;}
            if(std::abs(hx_im[x])>best_val){best_val=std::abs(hx_im[x]);px=x;use_re=false;}
        }
        if(best_val>0.) {
            const double denom=use_re ? hx_re[px] : hx_im[px];
            v_sep=true;
            for(std::size_t y=0;y<kh && v_sep;++y) {
                vy[y]=(use_re ? kr[y*kw+px] : ki[y*kw+px])/denom;
                for(std::size_t x=0;x<kw;++x) {
                    if(std::abs(vy[y]*hx_re[x]-kr[y*kw+x])>tol ||
                       std::abs(vy[y]*hx_im[x]-ki[y*kw+x])>tol) {v_sep=false;break;}
                }
            }
        }
    }

    // Case 2: K(y, x) = (vy_re[y] + i * vy_im[y]) * hx[x] (theta == +-pi/2)
    std::vector<double> hx(kw),vy_re(kh),vy_im(kh);
    bool h_sep=false;
    if(!v_sep) {
        std::size_t px=0;double best_col=0.;
        for(std::size_t x=0;x<kw;++x) {
            double s=0.;
            for(std::size_t y=0;y<kh;++y)s+=std::abs(kr[y*kw+x])+std::abs(ki[y*kw+x]);
            if(s>best_col){best_col=s;px=x;}
        }
        std::size_t py=0;double best_val=0.;bool use_re=true;
        for(std::size_t y=0;y<kh;++y) {
            vy_re[y]=kr[y*kw+px];vy_im[y]=ki[y*kw+px];
            if(std::abs(vy_re[y])>best_val){best_val=std::abs(vy_re[y]);py=y;use_re=true;}
            if(std::abs(vy_im[y])>best_val){best_val=std::abs(vy_im[y]);py=y;use_re=false;}
        }
        if(best_val>0.) {
            const double denom=use_re ? vy_re[py] : vy_im[py];
            h_sep=true;
            for(std::size_t x=0;x<kw && h_sep;++x) {
                hx[x]=(use_re ? kr[py*kw+x] : ki[py*kw+x])/denom;
                for(std::size_t y=0;y<kh;++y) {
                    if(std::abs(vy_re[y]*hx[x]-kr[y*kw+x])>tol ||
                       std::abs(vy_im[y]*hx[x]-ki[y*kw+x])>tol) {h_sep=false;break;}
                }
            }
        }
    }

    // Case 3: K(y, x) = (vy_re[y] + i * vy_im[y]) * (hx_re[x] + i * hx_im[x]) (general oblique rank-1 when sigma_x == sigma_y)
    bool c_sep=false;
    if(!v_sep && !h_sep) {
        std::size_t py=0,px=0;double best_mag2=0.;
        for(std::size_t y=0;y<kh;++y) {
            for(std::size_t x=0;x<kw;++x) {
                const double r=kr[y*kw+x],im=ki[y*kw+x];
                const double mag2=r*r+im*im;
                if(mag2>best_mag2){best_mag2=mag2;py=y;px=x;}
            }
        }
        if(best_mag2>0.) {
            const double dr=kr[py*kw+px],di=ki[py*kw+px];
            for(std::size_t x=0;x<kw;++x){hx_re[x]=kr[py*kw+x];hx_im[x]=ki[py*kw+x];}
            c_sep=true;
            for(std::size_t y=0;y<kh && c_sep;++y) {
                const double kry=kr[y*kw+px],kiy=ki[y*kw+px];
                vy_re[y]=(kry*dr+kiy*di)/best_mag2;
                vy_im[y]=(kiy*dr-kry*di)/best_mag2;
                for(std::size_t x=0;x<kw;++x) {
                    const double pr=vy_re[y]*hx_re[x]-vy_im[y]*hx_im[x];
                    const double pi=vy_re[y]*hx_im[x]+vy_im[y]*hx_re[x];
                    if(std::abs(pr-kr[y*kw+x])>tol || std::abs(pi-ki[y*kw+x])>tol) {
                        c_sep=false;break;
                    }
                }
            }
        }
    }
    if(!v_sep && !h_sep && !c_sep)return false;

    const auto pitch=width+kw-1;
    std::vector<std::ptrdiff_t> xmap(pitch),ymap(height+kh-1);
    detail::fill_border_map(xmap,-std::ptrdiff_t(kw/2),width,border);
    detail::fill_border_map(ymap,-std::ptrdiff_t(kh/2),height,border);
    const auto work=count*((c_sep ? 2 : 1)*(kh+kw)+kw);
    const int workers=detail::active_workers(work);
    const bool is_f32=(type==PixelType::float32);
    const bool is_u8=(type==PixelType::uint8);

    if(v_sep) {
        std::vector<double> temp(count);
        double sum_vy=0.;
        for(double v:vy)sum_vy+=v;
        const double cval2=cval*sum_vy;
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            for(auto y=begin;y<end;++y) {
                auto* dst=temp.data()+y*width;
                double c_acc=0.;
                for(std::size_t ky=0;ky<kh;++ky)if(vy[ky]!=0. && ymap[y+ky]<0)c_acc+=vy[ky]*cval;
                std::fill_n(dst,width,c_acc);
                for(std::size_t ky=0;ky<kh;++ky) {
                    const double w=vy[ky];
                    if(w==0.)continue;
                    const auto row=ymap[y+ky];
                    if(row<0)continue;
                    if(is_f32) {
                        const auto* src=static_cast<const float*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x)dst[x]+=w*double(src[x]);
                    } else if(is_u8) {
                        const auto* src=static_cast<const std::uint8_t*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x)dst[x]+=w*double(src[x]);
                    } else {
                        const auto* src=static_cast<const double*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x)dst[x]+=w*src[x];
                    }
                }
            }
        });
        struct Tap {std::size_t k;double re,im;};
        std::vector<Tap> htaps;
        htaps.reserve(kw);
        for(std::size_t kx=0;kx<kw;++kx)if(hx_re[kx]!=0. || hx_im[kx]!=0.)htaps.push_back({kx,hx_re[kx],hx_im[kx]});
        const auto radius=kw/2;
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            std::vector<double> line(pitch);
            std::vector<double> rbuf(store_row ? width : 0),ibuf(store_row ? width : 0);
            for(auto y=begin;y<end;++y) {
                const auto* src=temp.data()+y*width;
                for(std::size_t x=0;x<radius;++x)line[x]=xmap[x]<0 ? cval2 : src[std::size_t(xmap[x])];
                std::copy_n(src,width,line.data()+radius);
                for(std::size_t x=radius+width;x<pitch;++x)line[x]=xmap[x]<0 ? cval2 : src[std::size_t(xmap[x])];
                auto* r=store_row ? rbuf.data() : static_cast<double*>(real)+y*width;
                auto* im=store_row ? ibuf.data() : static_cast<double*>(imaginary)+y*width;
                std::fill_n(r,width,0.);std::fill_n(im,width,0.);
                for(const auto& t:htaps) {
                    const auto* s=line.data()+t.k;
                    if(t.re!=0. && t.im!=0.) {
                        for(std::size_t x=0;x<width;++x){const double v=s[x];r[x]+=t.re*v;im[x]+=t.im*v;}
                    } else if(t.re!=0.) {
                        for(std::size_t x=0;x<width;++x)r[x]+=t.re*s[x];
                    } else {
                        for(std::size_t x=0;x<width;++x)im[x]+=t.im*s[x];
                    }
                }
                if(store_row){store_row(real,y*width,r,width);store_row(imaginary,y*width,im,width);}
            }
        });
    } else if(h_sep) {
        std::vector<double> temp(count);
        double sum_hx=0.;
        for(double h:hx)sum_hx+=h;
        const double cval2=cval*sum_hx;
        struct HTap {std::size_t k;double w;};
        std::vector<HTap> htaps;
        htaps.reserve(kw);
        for(std::size_t kx=0;kx<kw;++kx)if(hx[kx]!=0.)htaps.push_back({kx,hx[kx]});
        const auto radius=kw/2;
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            std::vector<double> line(pitch);
            for(auto y=begin;y<end;++y) {
                if(is_f32) {
                    const auto* src=static_cast<const float*>(image)+y*width;
                    for(std::size_t x=0;x<radius;++x)line[x]=xmap[x]<0 ? cval : double(src[std::size_t(xmap[x])]);
                    for(std::size_t x=0;x<width;++x)line[radius+x]=double(src[x]);
                    for(std::size_t x=radius+width;x<pitch;++x)line[x]=xmap[x]<0 ? cval : double(src[std::size_t(xmap[x])]);
                } else if(is_u8) {
                    const auto* src=static_cast<const std::uint8_t*>(image)+y*width;
                    for(std::size_t x=0;x<radius;++x)line[x]=xmap[x]<0 ? cval : double(src[std::size_t(xmap[x])]);
                    for(std::size_t x=0;x<width;++x)line[radius+x]=double(src[x]);
                    for(std::size_t x=radius+width;x<pitch;++x)line[x]=xmap[x]<0 ? cval : double(src[std::size_t(xmap[x])]);
                } else {
                    const auto* src=static_cast<const double*>(image)+y*width;
                    for(std::size_t x=0;x<radius;++x)line[x]=xmap[x]<0 ? cval : src[std::size_t(xmap[x])];
                    std::copy_n(src,width,line.data()+radius);
                    for(std::size_t x=radius+width;x<pitch;++x)line[x]=xmap[x]<0 ? cval : src[std::size_t(xmap[x])];
                }
                auto* dst=temp.data()+y*width;
                std::fill_n(dst,width,0.);
                for(const auto& t:htaps) {
                    const auto* s=line.data()+t.k;
                    for(std::size_t x=0;x<width;++x)dst[x]+=t.w*s[x];
                }
            }
        });
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            std::vector<double> rbuf(store_row ? width : 0),ibuf(store_row ? width : 0);
            for(auto y=begin;y<end;++y) {
                auto* r=store_row ? rbuf.data() : static_cast<double*>(real)+y*width;
                auto* im=store_row ? ibuf.data() : static_cast<double*>(imaginary)+y*width;
                double cr=0.,ci=0.;
                for(std::size_t ky=0;ky<kh;++ky)if(ymap[y+ky]<0){cr+=vy_re[ky]*cval2;ci+=vy_im[ky]*cval2;}
                std::fill_n(r,width,cr);std::fill_n(im,width,ci);
                for(std::size_t ky=0;ky<kh;++ky) {
                    const auto row=ymap[y+ky];
                    if(row<0)continue;
                    const double wr=vy_re[ky],wi=vy_im[ky];
                    if(wr==0. && wi==0.)continue;
                    const auto* s=temp.data()+std::size_t(row)*width;
                    if(wr!=0. && wi!=0.) {
                        for(std::size_t x=0;x<width;++x){const double v=s[x];r[x]+=wr*v;im[x]+=wi*v;}
                    } else if(wr!=0.) {
                        for(std::size_t x=0;x<width;++x)r[x]+=wr*s[x];
                    } else {
                        for(std::size_t x=0;x<width;++x)im[x]+=wi*s[x];
                    }
                }
                if(store_row){store_row(real,y*width,r,width);store_row(imaginary,y*width,im,width);}
            }
        });
    } else {
        std::vector<double> temp_re(count),temp_im(count);
        double sum_vr=0.,sum_vi=0.;
        for(std::size_t ky=0;ky<kh;++ky){sum_vr+=vy_re[ky];sum_vi+=vy_im[ky];}
        const double cval2_re=cval*sum_vr,cval2_im=cval*sum_vi;
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            for(auto y=begin;y<end;++y) {
                auto* dst_re=temp_re.data()+y*width;
                auto* dst_im=temp_im.data()+y*width;
                double cr=0.,ci=0.;
                for(std::size_t ky=0;ky<kh;++ky)if(ymap[y+ky]<0){cr+=vy_re[ky]*cval;ci+=vy_im[ky]*cval;}
                std::fill_n(dst_re,width,cr);std::fill_n(dst_im,width,ci);
                for(std::size_t ky=0;ky<kh;++ky) {
                    const auto row=ymap[y+ky];
                    if(row<0)continue;
                    const double wr=vy_re[ky],wi=vy_im[ky];
                    if(wr==0. && wi==0.)continue;
                    if(is_f32) {
                        const auto* src=static_cast<const float*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x){const double v=double(src[x]);dst_re[x]+=wr*v;dst_im[x]+=wi*v;}
                    } else if(is_u8) {
                        const auto* src=static_cast<const std::uint8_t*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x){const double v=double(src[x]);dst_re[x]+=wr*v;dst_im[x]+=wi*v;}
                    } else {
                        const auto* src=static_cast<const double*>(image)+std::size_t(row)*width;
                        for(std::size_t x=0;x<width;++x){const double v=src[x];dst_re[x]+=wr*v;dst_im[x]+=wi*v;}
                    }
                }
            }
        });
        struct Tap {std::size_t k;double re,im;};
        std::vector<Tap> htaps;
        htaps.reserve(kw);
        for(std::size_t kx=0;kx<kw;++kx)if(hx_re[kx]!=0. || hx_im[kx]!=0.)htaps.push_back({kx,hx_re[kx],hx_im[kx]});
        const auto radius=kw/2;
        detail::partition(height,workers,[&](std::size_t begin,std::size_t end,std::size_t){
            std::vector<double> line_re(pitch),line_im(pitch);
            std::vector<double> rbuf(store_row ? width : 0),ibuf(store_row ? width : 0);
            for(auto y=begin;y<end;++y) {
                const auto* src_re=temp_re.data()+y*width;
                const auto* src_im=temp_im.data()+y*width;
                for(std::size_t x=0;x<radius;++x) {
                    const auto xm=xmap[x];
                    line_re[x]=xm<0 ? cval2_re : src_re[std::size_t(xm)];
                    line_im[x]=xm<0 ? cval2_im : src_im[std::size_t(xm)];
                }
                std::copy_n(src_re,width,line_re.data()+radius);
                std::copy_n(src_im,width,line_im.data()+radius);
                for(std::size_t x=radius+width;x<pitch;++x) {
                    const auto xm=xmap[x];
                    line_re[x]=xm<0 ? cval2_re : src_re[std::size_t(xm)];
                    line_im[x]=xm<0 ? cval2_im : src_im[std::size_t(xm)];
                }
                auto* r=store_row ? rbuf.data() : static_cast<double*>(real)+y*width;
                auto* im=store_row ? ibuf.data() : static_cast<double*>(imaginary)+y*width;
                std::fill_n(r,width,0.);std::fill_n(im,width,0.);
                for(const auto& t:htaps) {
                    const auto* sr=line_re.data()+t.k;
                    const auto* si=line_im.data()+t.k;
                    const double hr=t.re,hi=t.im;
                    for(std::size_t x=0;x<width;++x) {
                        const double lr=sr[x],li=si[x];
                        r[x]+=hr*lr-hi*li;
                        im[x]+=hr*li+hi*lr;
                    }
                }
                if(store_row){store_row(real,y*width,r,width);store_row(imaginary,y*width,im,width);}
            }
        });
    }
    return true;
}

bool try_convolve_fft(const void* image,void* real,void* imaginary,PixelType type,
    std::size_t height,std::size_t width,const void* kernel,bool single,
    std::size_t kh,std::size_t kw,const std::vector<double>& kr,const std::vector<double>& ki,
    double cval,StoreRow store_row) {
    const auto count=height*width,kc=kh*kw;
    std::vector<double> k_re(kc),k_im(kc);
    const double eps=std::numeric_limits<double>::epsilon();
    const auto weight=[&](std::size_t index){return single ? double(static_cast<const float*>(kernel)[index]) : static_cast<const double*>(kernel)[index];};
    for(std::size_t i=0;i<kc;++i) {
        const double r=weight(2*i),im=weight(2*i+1);
        k_re[i]=std::abs(r)>eps ? r : 0.;
        k_im[i]=std::abs(im)>eps ? im : 0.;
    }
    std::vector<double> img_buf;
    const double* img_ptr=nullptr;
    if(type==PixelType::float64) {
        img_ptr=static_cast<const double*>(image);
    } else {
        img_buf.resize(count);
        const auto* src=static_cast<const float*>(image);
        detail::partition(count,detail::active_workers(count),[&](std::size_t begin,std::size_t end,std::size_t){
            for(auto i=begin;i<end;++i)img_buf[i]=double(src[i]);
        });
        img_ptr=img_buf.data();
    }
    const bool direct_f64=(type==PixelType::float64) && real!=image && imaginary!=image;
    std::vector<double> out_re(direct_f64 ? 0 : count),out_im(direct_f64 ? 0 : count);
    double* dst_re=direct_f64 ? static_cast<double*>(real) : out_re.data();
    double* dst_im=direct_f64 ? static_cast<double*>(imaginary) : out_im.data();
    const std::size_t s1[2]{height,width},s2[2]{kh,kw};
    if(count>4*kc) {
        oaconvolve_into(img_ptr,s1,k_re.data(),s2,dst_re,ConvolveMode::same);
        oaconvolve_into(img_ptr,s1,k_im.data(),s2,dst_im,ConvolveMode::same);
    } else {
        fftconvolve_into(img_ptr,s1,k_re.data(),s2,dst_re,ConvolveMode::same);
        fftconvolve_into(img_ptr,s1,k_im.data(),s2,dst_im,ConvolveMode::same);
    }
    if(cval!=0.) {
        const std::size_t stride=kw+1;
        std::vector<double> ps_r((kh+1)*stride,0.),ps_i((kh+1)*stride,0.);
        for(std::size_t y=0;y<kh;++y) {
            double row_r=0.,row_i=0.;
            for(std::size_t x=0;x<kw;++x) {
                row_r+=kr[y*kw+x];row_i+=ki[y*kw+x];
                ps_r[(y+1)*stride+(x+1)]=ps_r[y*stride+(x+1)]+row_r;
                ps_i[(y+1)*stride+(x+1)]=ps_i[y*stride+(x+1)]+row_i;
            }
        }
        const double total_r=ps_r[kh*stride+kw],total_i=ps_i[kh*stride+kw];
        const std::size_t rh=kh/2,rw=kw/2;
        const auto add_boundary=[&](std::size_t y,std::size_t x) {
            const std::size_t ky_lo=y<rh ? rh-y : 0;
            const std::size_t ky_hi=std::min(kh,height+rh-y);
            const std::size_t kx_lo=x<rw ? rw-x : 0;
            const std::size_t kx_hi=std::min(kw,width+rw-x);
            double in_r=0.,in_i=0.;
            if(ky_lo<ky_hi && kx_lo<kx_hi) {
                in_r=ps_r[ky_hi*stride+kx_hi]-ps_r[ky_lo*stride+kx_hi]-ps_r[ky_hi*stride+kx_lo]+ps_r[ky_lo*stride+kx_lo];
                in_i=ps_i[ky_hi*stride+kx_hi]-ps_i[ky_lo*stride+kx_hi]-ps_i[ky_hi*stride+kx_lo]+ps_i[ky_lo*stride+kx_lo];
            }
            dst_re[y*width+x]+=cval*(total_r-in_r);
            dst_im[y*width+x]+=cval*(total_i-in_i);
        };
        detail::partition(height,detail::active_workers(count),[&](std::size_t begin,std::size_t end,std::size_t){
            for(auto y=begin;y<end;++y) {
                if(y<rh || y+rh>=height) {
                    for(std::size_t x=0;x<width;++x)add_boundary(y,x);
                } else {
                    const std::size_t x_left=std::min(rw,width);
                    for(std::size_t x=0;x<x_left;++x)add_boundary(y,x);
                    const std::size_t x_right=width>rw ? std::max(x_left,width-rw) : width;
                    for(std::size_t x=x_right;x<width;++x)add_boundary(y,x);
                }
            }
        });
    }
    if(store_row) {
        detail::partition(height,detail::active_workers(count),[&](std::size_t begin,std::size_t end,std::size_t){
            for(auto y=begin;y<end;++y) {
                store_row(real,y*width,dst_re+y*width,width);
                store_row(imaginary,y*width,dst_im+y*width,width);
            }
        });
    } else if(!direct_f64) {
        std::copy_n(dst_re,count,static_cast<double*>(real));
        std::copy_n(dst_im,count,static_cast<double*>(imaginary));
    }
    return true;
}

void convolve(const void* image,void* real,void* imaginary,PixelType type,
    std::size_t height,std::size_t width,const void* kernel,bool single,
    std::size_t kh,std::size_t kw,GaussianBorder border,double cval,bool collision,
    double collision_value,PrepareRows prepare_rows,StoreRow store_row) {
    const auto count=multiply(height,width),pitch=width+kw-1;
    const auto padded_count=multiply(height,pitch);
    struct Weight {std::size_t y,x;double real,imaginary;};std::vector<Weight> weights;
    const auto kc=multiply(kh,kw);weights.reserve(kc);
    const bool check_sep=!collision && (type==PixelType::float32 || type==PixelType::float64 || type==PixelType::uint8) && kh>=5 && kw>=5;
    const bool check_fft=!collision && border==GaussianBorder::constant && std::isfinite(cval) && kc>128 &&
                         (type==PixelType::float32 || type==PixelType::float64);
    const bool fill_k=check_sep || check_fft;
    std::vector<double> kr(fill_k ? kc : 0),ki(fill_k ? kc : 0);
    const auto weight=[&](std::size_t index){return single ? double(static_cast<const float*>(kernel)[index]) : static_cast<const double*>(kernel)[index];};
    for(std::size_t y=0;y<kh;++y)for(std::size_t x=0;x<kw;++x){
        const auto offset=2*(kc-1-(y*kw+x));auto r=weight(offset),i=weight(offset+1);
        r=std::abs(r)>std::numeric_limits<double>::epsilon() ? r : 0.;
        i=std::abs(i)>std::numeric_limits<double>::epsilon() ? i : 0.;
        if(fill_k){kr[y*kw+x]=r;ki[y*kw+x]=i;}
        if(r!=0 || i!=0)weights.push_back({y,x,r,i});
    }
    const bool finite_checked=(check_sep || check_fft) && all_finite_image(image,type,count);
    if(check_sep && finite_checked &&
       try_convolve_separable(image,real,imaginary,type,height,width,kr,ki,single,kh,kw,border,cval,store_row,true))
        return;
    if(check_fft && finite_checked &&
       try_convolve_fft(image,real,imaginary,type,height,width,kernel,single,kh,kw,kr,ki,cval,store_row))
        return;
    const auto work=count>std::numeric_limits<std::size_t>::max()/std::max(std::size_t(1),weights.size()) ? std::numeric_limits<std::size_t>::max() : count*std::max(std::size_t(1),weights.size());
    const auto workers=detail::active_workers(work);
    std::vector<std::ptrdiff_t> ymap;std::vector<double> padded;
    const auto representative=[](std::size_t coordinate,std::size_t length,std::size_t kernel_size){
        const auto radius=kernel_size/2;
        if(kernel_size<=length && coordinate>=radius && coordinate<=length-1-radius)return radius;
        return coordinate;
    };
    if(collision){
        // Offsets in ndimage are shared across the interior region. With
        // zero strides the sentinel mask is therefore based on its stored
        // representative coordinate, not each output's absolute coordinate.
        // Precompute contiguous sample fields and keep the same SIMD row loop.
        padded.resize(multiply(kw,width));
        for(std::size_t kx=0;kx<kw;++kx)for(std::size_t x=0;x<width;++x){
            const auto coordinate=detail::map_border_index(std::ptrdiff_t(representative(x,width,kw))+std::ptrdiff_t(kx)-std::ptrdiff_t(kw/2),width,border);
            padded[kx*width+x]=coordinate<0 || coordinate==1 ? cval : collision_value;
        }
    }else{
        std::vector<std::ptrdiff_t> xmap(pitch);ymap.resize(height+kh-1);
        detail::fill_border_map(xmap,-std::ptrdiff_t(kw/2),width,border);
        detail::fill_border_map(ymap,-std::ptrdiff_t(kh/2),height,border);
        padded.resize(padded_count);
        prepare_rows(image,padded.data(),height,width,pitch,xmap,type,cval,workers);
    }
    detail::partition(height,workers,[&](auto begin,auto end,auto){
        std::vector<detail::GaborFilterTap> taps(weights.size());
        std::vector<double> rbuffer(store_row ? width : 0), ibuffer(store_row ? width : 0);
        for(auto y=begin;y<end;++y){
            for(std::size_t t=0;t<weights.size();++t){const auto& w=weights[t];
                if(collision){const auto row=detail::map_border_index(std::ptrdiff_t(representative(y,height,kh))+std::ptrdiff_t(w.y)-std::ptrdiff_t(kh/2),height,border);
                    taps[t]={row<0 || row==1 ? nullptr : padded.data()+w.x*width,w.real,w.imaginary};
                }else{const auto row=ymap[y+w.y];taps[t]={row<0 ? nullptr : padded.data()+std::size_t(row)*pitch+w.x,w.real,w.imaginary};}
            }
            auto* r=store_row ? rbuffer.data() : static_cast<double*>(real)+y*width;
            auto* i=store_row ? ibuffer.data() : static_cast<double*>(imaginary)+y*width;
            std::size_t x=0;
#ifdef SLIMCV_AVX2
            if(has_avx2())x=simd::gabor_filter_row(taps.data(),taps.size(),r,i,width,cval);
#endif
            for(;x<width;++x){double re=0.,im=0.;
                for(const auto& t:taps){const auto value=t.row ? t.row[x] : cval;
                    if(t.real!=0)re+=t.real*value;
                    if(t.imaginary!=0)im+=t.imaginary*value;}
                r[x]=re;i[x]=im;
            }
            if(store_row){store_row(real,y*width,r,width);store_row(imaginary,y*width,i,width);}
        }
    });
}

template<class T> void run(const void* image,void* real,void* imaginary,PixelType type,
    std::size_t height,std::size_t width,const void* kernel,bool single,
    std::size_t kh,std::size_t kw,GaussianBorder border,double cval,bool collision) {
    StoreRow store_row=nullptr;
    if constexpr(!std::is_same_v<T,double>)store_row=store<T>;
    const auto collision_value=collision ? double(static_cast<const T*>(image)[0]) : 0.;
    convolve(image,real,imaginary,type,height,width,kernel,single,kh,kw,border,cval,collision,
             collision_value,prepare<T>,store_row);
}
}}
namespace slimcv {
void gabor_filter_into(const void* image,PixelType type,void* real,void* imaginary,
    std::size_t height,std::size_t width,const void* kernel,bool single,
    std::size_t kh,std::size_t kw,GaussianBorder border,double cval,bool collision) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double);
    if(!height || !width || !kh || !kw || kh%2!=1 || kw%2!=1 || unsigned(border)>4 ||
        width>limit || height>limit || kw>limit-width+1 || kh>limit-height+1 ||
        !image || !real || !imaginary || !kernel)throw std::invalid_argument("invalid Gabor filter buffers or geometry");
    multiply(height,width);multiply(multiply(kh,kw),2);
    switch(type){
#define GABOR_CASE(tag,T) case PixelType::tag:run<T>(image,real,imaginary,type,height,width,kernel,single,kh,kw,border,cval,collision);return;
        GABOR_CASE(boolean,std::uint8_t) GABOR_CASE(uint8,std::uint8_t) GABOR_CASE(int8,std::int8_t)
        GABOR_CASE(uint16,std::uint16_t) GABOR_CASE(int16,std::int16_t) GABOR_CASE(uint32,std::uint32_t)
        GABOR_CASE(int32,std::int32_t) GABOR_CASE(uint64,std::uint64_t) GABOR_CASE(int64,std::int64_t)
        GABOR_CASE(float32,float) GABOR_CASE(float64,double)
#undef GABOR_CASE
    }
    throw std::invalid_argument("unsupported Gabor pixel type");
}
}
