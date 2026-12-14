#include "slimcv/image.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "../src/image_fused.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
#include <xmmintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

namespace {
using namespace slimcv;
using std::size_t;
using U8 = std::uint8_t;
using Shape = std::span<const size_t>;
template<class T> using Float = std::conditional_t<std::is_same_v<T,U8>,double,T>;
template<class T> constexpr auto type = std::is_same_v<T,U8> ? PixelType::uint8 :
                                        std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Error = std::invalid_argument, class F> void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("invalid SDK request accepted");
}

size_t volume(Shape shape) {
    size_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

template<class T> std::vector<T> pattern(size_t n) {
    std::vector<T> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = T((i*71 + i/3 + 17) % 256);
    return p;
}

template<class T> void near(T actual, double expected, const char* message) {
    const auto tolerance = 32*std::numeric_limits<T>::epsilon()*(std::max)(1.0,std::abs(expected));
    require(std::abs(double(actual)-expected) <= tolerance,message);
}

template<class T> void exact(const std::vector<T>& a, const std::vector<T>& b, const char* message) {
    require(a.size() == b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(T)) == 0,message);
}

// Rank 2 must retain the optimized height/width implementations, including
// their particular accumulation order and the first-pass uint8 scaling.
template<class T> void two_dimensional() {
    constexpr size_t h = 5, w = 37;
    constexpr std::array shape{h,w};
    const auto input = pattern<T>(h*w);
    const auto* p = input.data();
    std::vector<Float<T>> expected(h*w), out(h*w);
    gaussian_into(p,expected.data(),h,w,1.25,Border::reflect,3.5);
    exact(gaussian(p,shape,1.25,Border::reflect,3.5),expected,"2D Gaussian arithmetic changed");
    for (auto f : {EdgeFilter::sobel,EdgeFilter::prewitt,EdgeFilter::scharr}) {
        for (int axis : {-1,0,1}) {
            gradient_into(p,expected.data(),h,w,f,axis);
            gradient_into(p,out.data(),shape,f,axis);
            exact(out,expected,"2D gradient arithmetic changed");
        }
    }
    sobel_into(p,expected.data(),h,w);
    exact(sobel(p,shape),expected,"2D Sobel arithmetic changed");
}

void gaussian_bands() {
    // Independent row requests use the same global vector grid but cannot
    // reuse widened taps.
    const auto compare = [](const std::vector<float>& input, size_t w, double sigma) {
        const auto h = input.size()/w;
        std::vector<float> expected(h*w), output(h*w+2,91.f);
        for (auto border : {Border::nearest,Border::reflect}) {
            for (size_t y = 0; y < h; ++y)
                detail::gaussian_rows_into(input.data(),expected.data()+y*w,h,w,y,y+1,sigma,border,4.,false);
            gaussian_into(input.data(),output.data()+1,h,w,sigma,border);
            require(output.front() == 91.f && output.back() == 91.f &&
                    !std::memcmp(output.data()+1,expected.data(),h*w*sizeof(float)),
                    "Gaussian band changed a border, intermediate rounding, tail or NaN payload");
        }
    };
    // Opposite large neighbors distinguish a folded sum from the ordered
    // tail, including on either side of a strip seam.
    const auto check = [&](size_t h, size_t w, double sigma, bool special = false) {
        auto input = pattern<float>(h*w);
        for (size_t i = 0; i < h*w; ++i) input[i] = input[i]/257.f-.5f;
        for (size_t y = 1; y+1 < h; y += 7) {
            input[(y-1)*w+w-3] = 0x1p100f;
            input[(y+1)*w+w-3] = -0x1p100f;
            for (size_t x = 3; x+1 < w; x += 17) {
                input[y*w+x-1] = 0x1p96f;
                input[y*w+x+1] = -0x1p96f;
            }
        }
        std::fill_n(input.data(),w,-0.f);
        input[w+5] = -std::numeric_limits<float>::denorm_min();
        if (special) {
            input[(h-2)*w+w-6] = std::bit_cast<float>(UINT32_C(0x7fc12345));
            input[(h-2)*w+w-4] = std::bit_cast<float>(UINT32_C(0xffc54321));
            input.back() = std::numeric_limits<float>::infinity();
        }
        compare(input,w,sigma);
    };
    // A thin row rounds to -0 in the vertical pass; a thin column can
    // instead round to -0 in the final pass, where the sign must survive.
    constexpr size_t width = 277;
    const float negative = -std::numeric_limits<float>::denorm_min();
    for (float zero : {-0.f,0.f}) {
        std::vector<float> tiny(13*width,zero);
        std::fill_n(tiny.data()+6*width,width,negative);
        for (size_t x : {13u,261u})
            for (size_t i = x; i < tiny.size(); i += width) tiny[i] = negative;
        compare(tiny,width,1.);
    }
    check(11,65,.5);
    check(8,271,.9375); // Minimum band, even height and a final strip with no horizontal vector.
    check(17,264,1.,true); // Non-finite values enter the second window after a ring wrap.
    check(17,256,1.);
    check(19,265,1.);
    check(31,519,1.25);
    check(37,323,4.);
    check(131,1024,1.);
    check(71,1031,1.,true);
    // Keep these finite and free of -0 until the last strip so MSVC
    // exercises seam reuse, including the single row after two full bands.
    for (size_t w : {521u,528u}) {
        constexpr size_t h = 129;
        auto input = pattern<float>(h*w);
        for (size_t y = 0; y < h; ++y) {
            for (size_t x : {256u,512u}) {
                input[y*w+x+2] = 0x1p96f;
                input[y*w+x+6] = -0x1p96f;
            }
        }
        compare(input,w,1.);
        // The lower entering row carries a NaN in either the only fresh
        // scalar or the last lane of a full group. Replay must retain payloads.
        input[128*w-1] = std::bit_cast<float>(UINT32_C(0x7fc12345));
        input.back() = std::bit_cast<float>(UINT32_C(0xffc54321));
        compare(input,w,1.);
    }
#ifdef _OPENMP
    set_num_threads(4);
    check(257,1025,1.);
    set_num_threads(1);
#endif
}

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
void gaussian_uniform_fp() {
    const std::vector<double> taps{1./256,8./256,28./256,56./256,70./256,56./256,28./256,8./256,1./256};
    const std::vector<GaussianPass> passes{{0,taps},{1,taps}};
    const auto compare = [&](const std::vector<float>& input, size_t width, unsigned mode = 0) {
        const std::vector<size_t> shape{input.size()/width,width};
        std::vector<float> expected(input.size()), actual(input.size());
        const auto saved = _mm_getcsr();
        const unsigned entry = 0x1f80u | _MM_EXCEPT_DIV_ZERO | mode;
        _mm_setcsr(entry);
        gaussian_nd_into(input.data(),expected.data(),type<float>,type<float>,shape,passes);
        const auto reference = _mm_getcsr();
        _mm_setcsr(entry);
        gaussian_nd_uniform_into(input.data(),actual.data(),type<float>,type<float>,shape.data(),shape.size(),
                                 taps.data(),taps.size(),GaussianBorder::nearest,0.);
        const auto observed = _mm_getcsr();
        _mm_setcsr(saved);
        require(observed == reference && (observed & _MM_EXCEPT_DIV_ZERO),
                "uniform Gaussian changed caller FP controls or sticky flags");
        exact(actual,expected,"uniform Gaussian changed results under caller FP controls");
    };

    // Y stays normal. Only the final stores produce subnormals, including
    // both a full vector and the scalar tail. FTZ must use the original path.
    std::vector<float> tiny(2*65);
    tiny[60] = tiny[65+60] = std::numeric_limits<float>::min();
    compare(tiny,65);
    compare(tiny,65,_MM_FLUSH_ZERO_ON);
    tiny[0] = std::bit_cast<float>(UINT32_C(0x7f800001));
    compare(tiny,65); // The caller's own invalid exception must survive replay.

#ifdef _OPENMP
    // The paired caller reaches row 257 and reads row 261. The generic
    // caller stops in row 256, so only the second worker sees this sNaN.
    std::vector<float> halo(513*512);
    halo[261*512] = std::bit_cast<float>(UINT32_C(0x7f800001));
    const int workers = get_num_threads(), dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    set_num_threads(2);
    compare(halo,512);
    set_num_threads(workers);
    omp_set_dynamic(dynamic);
#endif
}
#endif

void reflected_magnitudes() {
    // Overlapping borders, interior vectors, repeated groups and row tails.
    const auto check = [](size_t h, size_t w) {
        const auto n = h*w;
        std::vector<float> p(n), dx(n), dy(n), out(n+2,-1.f);
        for (size_t i = 0; i < n; ++i) p[i] = float((i*71+i/3)%257)/257.f - .5f;
        const float tiny = std::numeric_limits<float>::denorm_min();
        const float extremes[]{-0.f,0.f,-tiny,tiny,0x1p-70f,-0x1p-70f,0x1p+90f,-0x1p+90f};
        std::copy_n(extremes,8,p.data()+n/2);
        for (auto filter : {EdgeFilter::sobel,EdgeFilter::prewitt,EdgeFilter::scharr}) {
            gradient_into(p.data(),dx.data(),h,w,filter,1);
            gradient_into(p.data(),dy.data(),h,w,filter,0);
            gradient_into(p.data(),out.data()+1,h,w,filter);
            for (size_t i = 0; i < n; ++i)
                dx[i] = std::sqrt(dx[i]*dx[i]+dy[i]*dy[i])/float(std::sqrt(2.0));
            require(out.front() == -1.f && out.back() == -1.f &&
                    !std::memcmp(out.data()+1,dx.data(),n*sizeof(float)),
                    "reflected magnitude changed a rounded component or overran the row");
        }
    };
    check(2,9);
    check(4,16);
    check(5,25);
    check(6,17);
    check(7,32);
    check(12,51);

    // A wider image must select the same NaN payload at its reflected corner
    // as the two-column crop containing exactly that corner's neighbors.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float crop[]{nan,-nan,-nan,nan};
    float plane[2*16]{}, corner[4], result[2*16];
    std::copy_n(crop,2,plane);
    std::copy_n(crop+2,2,plane+16);
    gradient_into(crop,corner,2,2,EdgeFilter::scharr);
    gradient_into(plane,result,2,16,EdgeFilter::scharr);
    require(std::isnan(result[0]) && !std::memcmp(corner,result,sizeof(float)),
            "reflected corner changed NaN payload");

    // An unordered sample in the second pair's bottom halo must also replay
    // the affected interior. Force the reference down the original row path
    // with an unrelated NaN in the first row, then compare outside its support.
    constexpr size_t h = 11, w = 35;
    auto pixels = pattern<float>(h*w);
    pixels[8*w+20] = std::bit_cast<float>(UINT32_C(0x7fc12345));
    pixels[8*w+22] = std::bit_cast<float>(UINT32_C(0xffc54321));
    std::vector<float> actual(h*w), replay(h*w);
    gradient_into(pixels.data(),actual.data(),h,w,EdgeFilter::scharr);
    pixels[0] = nan;
    gradient_into(pixels.data(),replay.data(),h,w,EdgeFilter::scharr);
    require(std::isnan(actual[7*w+21]) &&
            !std::memcmp(actual.data()+2*w,replay.data()+2*w,(h-2)*w*sizeof(float)),
            "interior gradient changed NaN payload or replayed the wrong rows");
}

// Explicit independent per-axis passes also exercise float32 rounding between
// axes, reflected corners, singleton dimensions and uint8 range conversion.
template<class T> void gaussian_passes(const std::vector<size_t>& shape) {
    const auto n = volume(shape);
    const auto input = pattern<T>(n);
    const double a = std::exp(-0.5), b = std::exp(-2.0), sum = 1+2*(a+b);
    const std::vector<double> weights{b/sum,a/sum,1/sum,a/sum,b/sum};
    std::vector<Float<T>> expected(n), out(n);
    for (auto border : {Border::nearest,Border::reflect}) {
        const auto mode = border == Border::nearest ? GaussianBorder::nearest : GaussianBorder::reflect;
        std::vector<GaussianPass> passes;
        for (size_t axis = 0; axis < shape.size(); ++axis) passes.push_back({axis,weights,mode});
        gaussian_nd_into(input.data(),expected.data(),type<T>,type<Float<T>>,shape,passes);
        gaussian_into(input.data(),out.data(),shape,1.0,border,2.0);
        for (size_t i = 0; i < n; ++i) near(out[i],expected[i],"Gaussian differs from per-axis passes");
        exact(gaussian(input.data(),shape,1.0,border,2.0),out,"owned Gaussian differs from destination");
        if constexpr (std::is_same_v<T,U8>) {
            gaussian_nd_into(input.data(),expected.data(),type<T>,PixelType::float64,shape,passes,true);
            const auto raw = gaussian(input.data(),shape,1.0,border,2.0,true);
            for (size_t i = 0; i < n; ++i) near(raw[i],expected[i],"preserve_range lost during smoothing");
        }
    }
    const auto unchanged = gaussian(input.data(),shape,0);
    for (size_t i = 0; i < n; ++i) {
        const auto expected_value = std::is_same_v<T,U8> ? double(input[i])*(1.0/255.0) : double(input[i]);
        require(unchanged[i] == expected_value,"zero sigma omitted range conversion");
    }
    if constexpr (std::is_same_v<T,U8>) {
        gaussian_into(input.data(),out.data(),shape,2.0,Border::reflect,0.0,true);
        for (size_t i = 0; i < n; ++i) require(out[i] == input[i],"zero radius changed raw values");
    }
}

void impulse() {
    constexpr std::array<size_t,4> shape{3,3,3,3};
    std::array<double,81> p{};
    p[40] = 1;
    const auto out = gaussian(p.data(),shape,1.0,Border::nearest,1.0);
    const double neighbor = std::exp(-0.5), sum = 1+2*neighbor;
    for (size_t i = 0; i < p.size(); ++i) {
        double expected = 1;
        for (size_t stride : {1,3,9,27}) expected *= ((i/stride)%3 == 1 ? 1 : neighbor)/sum;
        near(out[i],expected,"4D impulse did not propagate across every spatial axis");
    }
    const std::array<size_t,1> line{5};
    const double constant[] = {3,3,3,3,3};
    for (double x : gaussian(constant,line,5,Border::reflect)) near(x,3,"wide reflected Gaussian lost mass");
}

template<class T> void derivatives(Shape shape) {
    const auto n = volume(shape);
    std::vector<T> data(n);
    std::vector<Float<T>> out(n);
    size_t stride = n;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        const size_t length = shape[axis];
        stride /= length;
        for (size_t i = 0; i < n; ++i) data[i] = T(length-(i/stride)%length);
        for (auto filter : {EdgeFilter::sobel,EdgeFilter::prewitt,EdgeFilter::scharr}) {
            const auto directional = gradient(data.data(),shape,filter,int(axis));
            gradient_into(data.data(),out.data(),shape,filter);
            for (size_t i = 0; i < n; ++i) {
                const auto x = (i/stride)%length;
                const double step = length == 1 ? 0 : x == 0 || x+1 == length ? -1.0 : -2.0;
                const double signed_value = std::is_same_v<T,U8> ? step/255.0 : step;
                near(directional[i],signed_value,"wrong signed spatial derivative");
                near(out[i],shape.size() == 1 ? signed_value : std::abs(signed_value)/std::sqrt(double(shape.size())),
                     "wrong default spatial derivative");
            }
            if (filter == EdgeFilter::sobel) {
                const auto owned = sobel(data.data(),shape);
                exact(owned,out,"Sobel and gradient disagree");
                sobel_into(data.data(),out.data(),shape);
                exact(out,owned,"caller-owned Sobel differs");
            }
        }
    }
}

template<class T> void pointwise(Shape shape) {
    const size_t n = volume(shape);
    const T high = std::is_same_v<T,U8> ? T(255) : T(1);
    const T middle = std::is_same_v<T,U8> ? T(85) : T(0.5);
    std::vector<T> input(n), rgb(3*n), out(n), expected(n);
    for (size_t i = 0; i < n; ++i) input[i] = i < n/3 ? T(0) : i < 2*n/3 ? middle : high;
    const auto* p = input.data();
    gray2rgb_into(p,rgb.data(),shape);
    for (size_t i = 0; i < 3*n; ++i) require(rgb[i] == p[i/3],"gray2rgb lost a channel");
    for (size_t i = 0; i < n; ++i) rgb[3*i+1] = p[n-i-1];
    std::vector<Float<T>> gray(n);
    rgb2gray_into(rgb.data(),gray.data(),shape);
    exact(gray,rgb2gray(rgb.data(),1,n),"RGB treated as a spatial axis");
    exact(rgb2gray(rgb.data(),shape),gray,"owned RGB conversion differs");
    invert_into(p,out.data(),shape);
    for (size_t i = 0; i < n; ++i) require(out[i] == high-p[i],"inversion missed a pixel");
    if constexpr (!std::is_same_v<T,U8>) {
        invert_into(p,out.data(),shape,true);
        for (size_t i = 0; i < n; ++i) require(out[i] == -p[i],"signed inversion lost its option");
    }
    require(threshold_mean(p,shape) == (double(middle)+high)/3,"mean reduced the wrong extent");
    require(intensity_bounds(p,shape) == std::pair{0.0,double(high)},"bounds missed an extremum");
    exposure_into(p,out.data(),shape,ExposureTransform::sigmoid,0.3,4.0,true);
    exposure_into(p,expected.data(),1,n,ExposureTransform::sigmoid,0.3,4.0,true);
    exact(out,expected,"exposure lost transform parameters");
    rescale_into(p,out.data(),shape,0,high,0,middle);
    rescale_into(p,expected.data(),1,n,0,high,0,middle);
    exact(out,expected,"rescaling lost its bounds");
    if constexpr (std::is_same_v<T,U8>) {
        rescale_into(p,gray.data(),shape,0,255,0,1);
        for (size_t i = 0; i < n; ++i) near(gray[i],p[i]/255.0,"uint8 normalization changed");
        std::array<std::uint64_t,256> counts{};
        counts[0] = counts[85] = counts[255] = n/3;
        require(histogram_u8(p,shape) == counts,"integer histogram missed a band");
        equalize_hist_into(p,gray.data(),shape);
        for (size_t i = 0; i < n; ++i) near(gray[i],(1+i/(n/3))/3.0,"wrong cumulative histogram");
        bool constant = true;
        require(threshold_otsu(p,shape,&constant) == 85 && !constant,"Otsu tie handling changed");
        std::fill(input.begin(),input.end(),U8(17));
        require(threshold_otsu(p,shape,&constant) == 17 && constant,"constant image not detected");
    }
}

void validation() {
    constexpr std::array<size_t,3> shape{2,1,3};
    std::array<double,32> p{}, out{};
    auto* unaligned = reinterpret_cast<double*>(reinterpret_cast<U8*>(p.data())+1);
    rejects([&] { threshold_mean(p.data(),Shape{}); });
    rejects([&] { gaussian(p.data(),std::array<size_t,5>{1,1,1,1,1}); });
    rejects([&] { rgb2gray(p.data(),std::array<size_t,3>{1,0,1}); });
    rejects([&] { intensity_bounds(static_cast<const double*>(nullptr),shape); });
    rejects([&] { invert_into(p.data(),static_cast<double*>(nullptr),shape); });
    rejects([&] { intensity_bounds(unaligned,shape); });
    rejects([&] { gaussian_into(out.data(),unaligned,shape); });
    rejects([&] { gaussian_into(p.data(),p.data(),shape); });
    rejects([&] { sobel_into(p.data(),p.data()+1,shape); });
    rejects([&] { exposure_into(p.data()+1,p.data(),shape,ExposureTransform::gamma,1,1); });
    rejects([&] { rgb2gray_into(p.data(),p.data()+17,shape); });
    rejects([&] { gray2rgb_into(p.data()+17,p.data(),shape); });
    std::array<U8,6> bytes{1,2,3,4,5,6};
    rejects([&] { threshold_otsu(bytes.data(),shape,reinterpret_cast<bool*>(bytes.data())); });
    require(bytes.front() == 1,"Otsu flag overwrote an input pixel");
    rejects([&] { gradient_into(p.data(),out.data(),shape,EdgeFilter::sobel,3); });
    rejects([&] { gaussian_into(p.data(),out.data(),shape,-1); });
    rejects([&] { gaussian_into(p.data(),out.data(),shape,1,static_cast<Border>(7)); });
    rejects([&] { gaussian_into(p.data(),out.data(),shape,1,Border::reflect,-1); });
    rejects([&] { gaussian_into(p.data(),out.data(),shape,1e100); });
    constexpr auto limit = size_t((std::numeric_limits<std::ptrdiff_t>::max)())/sizeof(double);
    rejects<std::overflow_error>([&] { gaussian(p.data(),std::array<size_t,3>{2,limit,4}); });
    const auto address = (std::numeric_limits<std::uintptr_t>::max)() - sizeof(double) + 1;
    rejects<std::overflow_error>([&] { threshold_mean(reinterpret_cast<const double*>(address),shape); });
    rejects<std::overflow_error>([&] { gray2rgb_into(p.data(),out.data(),std::array<size_t,1>{limit/3+1}); });
    rejects<std::overflow_error>([&] { rgb2gray(p.data(),std::array<size_t,1>{limit/3+1}); });
    require(out == std::array<double,32>{},"invalid parameters modified the destination");
    invert_into(p.data(),p.data()+6,shape);
    require(p[6] == 1 && p[11] == 1 && p[12] == 0,"adjacent buffers misclassified or overwritten");
}

#ifdef _OPENMP
void parallel_gradient() {
    // Uneven partitions split the rolling windows at real (not reflected) halos.
    constexpr std::array<size_t,2> shape{521,509};
    auto p = pattern<float>(volume(shape));
    for (auto& x : p) x = x/257.f - .5f;
    const auto serial = gradient(p.data(),shape,EdgeFilter::scharr);
    set_num_threads(4);
    const auto parallel = gradient(p.data(),shape,EdgeFilter::scharr);
    set_num_threads(1);
    exact(serial,parallel,"worker boundary changed the reflected gradient");
}

void parallel_gaussian() {
    constexpr std::array<size_t,4> shape{3,7,83,151};
    const auto p = pattern<float>(volume(shape));
    const auto serial = gaussian(p.data(),shape);
    set_num_threads(4);
    const auto parallel = gaussian(p.data(),shape);
    set_num_threads(1);
    exact(serial,parallel,"worker count changed Gaussian rounding");
}
#endif

template<class T> void exercise() {
    two_dimensional<T>();
    for (const auto& shape : std::array<std::vector<size_t>,3>{{{7},{3,4,5},{2,3,1,5}}}) {
        gaussian_passes<T>(shape);
        derivatives<T>(shape);
    }
    pointwise<T>(std::array<size_t,1>{24});
    pointwise<T>(std::array<size_t,3>{2,3,4});
    pointwise<T>(std::array<size_t,4>{2,1,4,3});
}
} // namespace

int main() try {
    validation();
    impulse();
    gaussian_bands();
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
    gaussian_uniform_fp();
#endif
    reflected_magnitudes();
    exercise<U8>();
    exercise<float>();
    exercise<double>();
#ifdef _OPENMP
    parallel_gradient();
    parallel_gaussian();
#endif
    std::cout << "PASS native spatial image SDK\n";
} catch (const std::exception& error) {
    std::cerr << "FAIL native spatial image SDK: " << error.what() << '\n';
    return 1;
}
