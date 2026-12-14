#include "slimcv/pipeline_gpu.hpp"
#include "../src/image_gaussian.hpp"
#include "../src/pipeline_gpu_detail.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#define CUDA_API_PER_THREAD_DEFAULT_STREAM 1
#endif
#include <cuda.h>
#endif

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using namespace slimcv::pipeline::backend;
using std::size_t;
using U8 = std::uint8_t;

template<class T> constexpr auto dtype = std::is_same_v<T, U8> ? DType::u8 :
                                         std::is_same_v<T, float> ? DType::f32 : DType::f64;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool forced() {
#ifdef _MSC_VER
    char* value = nullptr;
    size_t n = 0;
    if (_dupenv_s(&value, &n, "SLIMCV_PIPELINE_BACKEND")) throw std::runtime_error("cannot read backend setting");
    const bool cuda = value && std::strcmp(value, "cuda") == 0;
    std::free(value);
    return cuda;
#else
    const char* value = std::getenv("SLIMCV_PIPELINE_BACKEND");
    return value && std::strcmp(value, "cuda") == 0;
#endif
}

size_t pixels(std::span<const size_t> shape) {
    size_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

template<class T> std::vector<T> data(size_t n) {
    std::vector<T> values(n);
    std::uint32_t seed = 314159;
    for (auto& x : values) {
        seed = 1664525u*seed + 1013904223u;
        if constexpr (std::is_same_v<T, U8>) x = U8(seed >> 24);
        else x = T(double(seed)/2147483648.0 - 0.625);
    }
    return values;
}

// All positive checks invoke the CUDA entry point itself. An engine fallback
// must not hide an unimplemented kernel, a failed JIT or an unsupported type.
template<class T>
void exact(View input, std::span<const Transform> ops, const std::vector<T>& expected) {
    require(gpu_supports(input, ops), "valid CUDA chain rejected");
    const auto out = ImageEngine::output_spec(input, ops);
    require((out.dtype == dtype<T> || (out.dtype == DType::boolean && std::is_same_v<T, U8>)) &&
            out.rank() == input.rank() && out.shape() == input.shape() &&
            out.height*out.width*out.channels == expected.size(), "wrong comparison layout");
    std::vector<T> actual(expected.size()+2, T(73));
    require(gpu_run(input, ops, actual.data()+1), "device execution failed");
    require(actual.front() == T(73) && actual.back() == T(73), "CUDA output overrun");
    if (std::memcmp(actual.data()+1, expected.data(), expected.size()*sizeof(T))) {
        size_t i = 0;
        while (!std::memcmp(&actual[i+1], &expected[i], sizeof(T))) ++i;
        const auto shape = input.shape();
        for (size_t d = 0; d < input.rank(); ++d) std::cerr << (d ? "x" : "") << shape[d];
        std::cerr << " input=" << int(input.dtype)
                  << " op=" << int(ops.back().op) << " pixel=" << i << std::hexfloat
                  << " GPU=" << double(actual[i+1]) << " CPU=" << double(expected[i]) << '\n';
        throw std::runtime_error("CUDA diverged from native CPU arithmetic");
    }
}

template<class T> void rgb_chain(std::initializer_list<size_t> shape) {
    const auto n = pixels(shape);
    const auto rgb = data<T>(n*3);
    const auto view = View::from_shape(rgb.data(), shape, dtype<T>, 3);
    const auto gray = rgb2gray(rgb.data(), shape);
    const auto blur = gaussian(gray.data(), shape, 1.25, Border::reflect);
    const auto edge = sobel(blur.data(), shape);
    const double threshold = double(edge[n/2]);
    const Transform ops[] = {{Op::rgb2gray}, {Op::gaussian, 1.25, Border::reflect},
                             {Op::sobel}, {Op::greater, threshold}};
    exact(view, {ops, 1}, gray);
    exact(view, {ops, 2}, blur);
    exact(view, {ops, 3}, edge);
    std::vector<U8> mask(n);
    std::transform(edge.begin(), edge.end(), mask.begin(), [=](auto x) { return x > threshold; });
    exact(view, ops, mask);
    if (forced()) {
        ImageEngine engine;
        const auto result = engine.run(view, ops);
        require(engine.explain().find("backend=cuda") != std::string::npos, "forced chain fell back to CPU");
        require(result.view().rank() == view.rank() && result.view().shape() == view.shape() &&
                !std::memcmp(result.data(), mask.data(), mask.size()), "wrong forced CUDA mask");
    }
}

template<class T> void neighborhoods(std::initializer_list<size_t> shape) {
    using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
    const auto image = data<T>(pixels(shape));
    const auto view = View::from_shape(image.data(), shape, dtype<T>);
    std::vector<Out> expected(image.size());
    for (auto op : {Op::sobel, Op::prewitt, Op::scharr}) {
        const auto kind = op == Op::sobel ? EdgeFilter::sobel : op == Op::prewitt ? EdgeFilter::prewitt : EdgeFilter::scharr;
        gradient_into(image.data(), expected.data(), shape, kind);
        const Transform t{op};
        exact(view, {&t, 1}, expected);
    }
    for (const auto& t : {Transform{Op::gaussian, 0}, Transform{Op::gaussian, 4.25, Border::reflect},
                          Transform{Op::gaussian, 1.3, Border::nearest, 2.75}}) {
        gaussian_into(image.data(), expected.data(), shape, t.parameter, t.border, t.truncate);
        exact(view, {&t, 1}, expected);
    }
}

void gaussian_strips() {
    // The first strip ends inside a reflected halo, the next in the interior.
    // Mix paired and separate axes with a dtype change and a partial last block.
    const std::array<size_t, 2> shape{5, 269};
    const auto src = data<U8>(pixels(shape));
    const auto view = View::from_shape(src.data(), shape, DType::u8);
    const Transform ops[] = {{Op::gaussian, 4, Border::reflect}, {Op::cast_f32},
                             {Op::gaussian, 4.25}, {Op::gaussian, 1, Border::reflect}, {Op::cast_f64}};
    const auto first = gaussian(src.data(), shape, 4, Border::reflect);
    exact(view, {ops, 1}, first);
    const std::vector<float> rounded(first.begin(), first.end());
    const auto second = gaussian(rounded.data(), shape, 4.25);
    const auto third = gaussian(second.data(), shape, 1, Border::reflect);
    exact(view, ops, std::vector<double>(third.begin(), third.end()));
}

template<class T>
void exact_and_threshold(View input, std::initializer_list<Transform> ops, const std::vector<T>& expected) {
    exact(input, ops, expected);
    const double threshold = double(expected[expected.size()/2]);
    std::vector<Transform> chain(ops);
    chain.push_back({Op::greater, threshold});
    std::vector<U8> mask(expected.size());
    std::transform(expected.begin(), expected.end(), mask.begin(), [=](T x) { return double(x) > threshold; });
    exact(input, chain, mask);
}

// An independent scalar pass keeps the comparison on the CPU even when
// SLIMCV_PIPELINE_BACKEND=cuda forces the image engine onto the device.
std::vector<float> fast_reference(const std::vector<float>& src, size_t width, Transform op) {
    const auto r = slimcv::detail::image_gaussian_radius(op.parameter, op.border, op.truncate);
    if (!r) return src;
    std::vector<double> kernel(r+1);
    slimcv::detail::gaussian_half_kernel(kernel.data(), r, op.parameter);
    std::vector<float> tmp(src.size()), dst(src.size());
    const auto pass = [&](const auto& in, auto& out, size_t n, size_t stride) {
        for (size_t i = 0; i < src.size(); ++i) {
            const auto pos = (i/stride)%n;
            const auto sample = [&](std::ptrdiff_t k) {
                const auto j = slimcv::detail::gaussian_boundary(std::ptrdiff_t(pos)+k, n, op.border);
                return in[i-pos*stride+j*stride];
            };
            float sum = in[i]*float(kernel[0]);
            for (size_t k = 1; k <= r; ++k) {
                const float weight = float(kernel[k]);
                sum += sample(-std::ptrdiff_t(k))*weight + sample(std::ptrdiff_t(k))*weight;
            }
            out[i] = sum;
        }
    };
    pass(src, tmp, src.size()/width, width);
    pass(tmp, dst, width, 1);
    return dst;
}

void fast_gaussian() {
    constexpr size_t h = 9, w = 269;
    auto src = data<float>(h*w);
    const View view{src.data(), h, w, 1, DType::f32};
    constexpr auto fast = GaussianPrecision::fast;
    const Transform blur{Op::gaussian, 1, Border::reflect, 4, fast};
    const Transform precise{Op::gaussian, 1, Border::reflect};
    const auto expected = fast_reference(src, w, blur);
    const auto original = gaussian(src.data(), h, w, 1, Border::reflect);
    // Only precision changes between these calls, including in the plan cache.
    exact(view, {&precise, 1}, original);
    exact(view, {&blur, 1}, expected);
    exact(view, {&precise, 1}, original);
    const auto resident = DeviceImage::upload(view).run({&blur, 1}).download();
    require(!std::memcmp(resident.data(), expected.data(), h*w*sizeof(float)), "resident fast Gaussian mismatch");
    const Transform mixed[] = {blur, precise};
    exact(view, mixed, gaussian(expected.data(), h, w, 1, Border::reflect));

    for (size_t y = 0; y < h; ++y) {
        auto* row = src.data()+y*w;
        std::fill_n(row, 8, -0.0f);
        std::fill_n(row+8, 8, 0.75f*std::numeric_limits<float>::max());
        std::fill_n(row+w-8, 8, -64*std::numeric_limits<float>::denorm_min());
    }
    for (const auto& t : {Transform{Op::gaussian, 0, Border::reflect, 4, fast},
                          Transform{Op::gaussian, 1.3, Border::nearest, 2.75, fast},
                          Transform{Op::gaussian, 4.125, Border::reflect, 4, fast}})
        exact_and_threshold(view, {t}, fast_reference(src, w, t));
}

void prefix_stencils() {
    // Cross both tile boundaries, also testing a single repeated sample,
    // partial ballots on every row and a full 32-bit ballot.
    const std::array<size_t, 2> shapes[] = {{1, 1}, {2, 7}, {9, 31}, {8, 32}, {9, 33}, {17, 69}};
    for (const auto& shape : shapes) {
        const auto rgb = data<U8>(3*pixels(shape));
        const auto color = View::from_shape(rgb.data(), shape, DType::u8, 3);
        const auto gray = rgb2gray(rgb.data(), shape);
        exact_and_threshold(color, {{Op::rgb2gray}, {Op::gaussian, 4, Border::reflect}},
                            gaussian(gray.data(), shape, 4, Border::reflect));

        constexpr double scale = 0.999999958;
        std::vector<float> rounded(gray.begin(), gray.end());
        for (auto& x : rounded) x = float(double(x)*scale);
        const Transform fast{Op::gaussian, 4, Border::reflect, 4, GaussianPrecision::fast};
        exact_and_threshold(color, {{Op::rgb2gray}, {Op::cast_f32}, {Op::scale, scale}, fast},
                            fast_reference(rounded, shape[1], fast));
        const auto edge = gradient(rounded.data(), shape, EdgeFilter::scharr);
        exact_and_threshold(color, {{Op::rgb2gray}, {Op::cast_f32}, {Op::scale, scale},
                                    {Op::scharr}, {Op::cast_f64}},
                            std::vector<double>(edge.begin(), edge.end()));

        // Inverting a byte keeps it a byte: normalization belongs to the
        // stencil, with different rules for Gaussian and packed gradients.
        const auto bytes = data<U8>(pixels(shape));
        std::vector<U8> inverse(bytes.size());
        invert_into(bytes.data(), inverse.data(), shape);
        const auto mono = View::from_shape(bytes.data(), shape, DType::u8);
        exact_and_threshold(mono, {{Op::invert}, {Op::gaussian, 1.25}},
                            gaussian(inverse.data(), shape, 1.25));
        exact_and_threshold(mono, {{Op::invert}, {Op::prewitt}},
                            gradient(inverse.data(), shape, EdgeFilter::prewitt));
    }
}

void prefix_nan() {
    constexpr size_t h = 9, w = 35;
    auto src = data<float>(h*w*3);
    src.back() = std::bit_cast<float>(std::uint32_t{0x7fc01234});
    const View color{src.data(), h, w, 3, DType::f32};
    const auto gray = rgb2gray(src.data(), h, w);
    for (auto precision : {GaussianPrecision::precise, GaussianPrecision::fast}) {
        const Transform ops[] = {{Op::rgb2gray}, {Op::gaussian, 1, Border::reflect, 4, precision}, {Op::greater, 0.5}};
        std::vector<float> out(h*w, 73);
        require(!gpu_run(color, {ops, 2}, out.data()) &&
                std::all_of(out.begin(), out.end(), [](float x) { return x == 73; }),
                "tiled CUDA stencil published a canonicalized NaN");
        // A strict comparison can consume the NaN without publishing its payload.
        const auto blur = precision == GaussianPrecision::fast ? fast_reference(gray, w, ops[1])
                                                               : gaussian(gray.data(), h, w, 1, Border::reflect);
        std::vector<U8> mask(h*w);
        std::transform(blur.begin(), blur.end(), mask.begin(), [](float x) { return x > 0.5; });
        exact(color, ops, mask);
    }
}

void signed_zeros_nd() {
    const std::array<size_t, 3> shape{2, 1, 17};
    const std::vector<double> src(pixels(shape), -0.0);
    const auto view = View::from_shape(src.data(), shape, DType::f64);
    const Transform ops[] = {{Op::gaussian, 1}};
    exact(view, ops, gaussian(src.data(), shape));
}

void whole_image_fold() {
    constexpr size_t h = 19, w = 77;
    auto src = data<double>(h*w);
    const View view{src.data(), h, w, 1, DType::f64};
    const Transform ops[] = {{Op::invert}, {Op::gaussian, 1.25, Border::reflect}, {Op::gaussian, 0.875}};
    std::vector<double> inverse(h*w);
    for (double tail : {std::numeric_limits<double>::max()/2, 0.125}) {
        src.back() = tail;
        invert_into(src.data(), inverse.data(), h, w);
        auto first = gaussian(inverse.data(), h, w, 1.25, Border::reflect);
        exact(view, {ops, 2}, first);
        exact(view, ops, gaussian(first.data(), h, w, 0.875));
    }

    // A pointwise suffix can push an otherwise safe byte-to-gray conversion
    // outside the range where folded double sums are valid.
    const auto rgb = data<U8>(3*h*w);
    auto gray = rgb2gray(rgb.data(), h, w);
    const double scale = std::numeric_limits<double>::max();
    for (double& x : gray) x *= scale;
    const Transform scaled[] = {{Op::rgb2gray}, {Op::scale, scale}, {Op::gaussian, 1}};
    exact(View{rgb.data(), h, w, 3, DType::u8}, scaled, gaussian(gray.data(), h, w));
}

template<class T> void pointwise() {
    auto src = data<T>(4097);
    src[0] = -T(0);
    src[1] = std::numeric_limits<T>::denorm_min();
    src[2] = std::numeric_limits<T>::infinity();
    src[3] = -src[2];
    src[4] = T(0.5);
    const View view{src.data(), 1, src.size(), 1, dtype<T>};
    const Transform ops[] = {{Op::clamp}, {Op::scale, 0.999999958}, {Op::add, -0.116666666666}, {Op::invert}};
    auto expected = src;
    for (auto& x : expected) x = x < 0 ? T(0) : x > 1 ? T(1) : x;
    exact(view, {ops, 1}, expected);
    for (auto& x : expected) x = T(double(x)*ops[1].parameter);
    for (auto& x : expected) x = T(double(x)+ops[2].parameter);
    for (auto& x : expected) x = T(1)-x;
    exact(view, ops, expected);
    src.back() = std::numeric_limits<T>::quiet_NaN();
    for (double threshold : {0.5, std::nextafter(0.5, 0.0), std::numeric_limits<double>::quiet_NaN()}) {
        const Transform t{Op::greater, threshold};
        std::vector<U8> mask(src.size());
        std::transform(src.begin(), src.end(), mask.begin(), [=](T x) { return double(x) > threshold; });
        exact(view, {&t, 1}, mask);
    }
}

void floating_publication() {
    // Partial cache lines and late exceptional results must not
    // change neighboring bytes or publish even the clean prefix on decline.
    constexpr size_t n = 3*1024*1024/sizeof(float)+17;
    auto src = data<float>(n);
    const View input{src.data(), 1, n, 1, DType::f32};
    const Transform flip[] = {{Op::invert}};
    std::vector<float> out(n+2, -3);
    int workers = 4;
    require(gpu_run(input, flip, out.data()+1, &workers) && workers >= 1 && workers <= 4,
            "large floating publication failed");
    require(out.front() == -3 && out.back() == -3, "floating publication overran output");
    for (size_t i = 0; i < n; ++i) require(out[i+1] == 1.0f-src[i], "incomplete floating publication");
    std::fill(out.begin(), out.end(), -3);
    src.back() = std::numeric_limits<float>::quiet_NaN();
    require(!gpu_run(input, flip, out.data()+1, &workers) &&
            std::all_of(out.begin(), out.end(), [](float x) { return x == -3; }),
            "large CUDA NaN decline published a prefix");
}

void narrowing_transfer() {
    // A mapped status word immediately after the result would overwrite
    // the high half of the middle source double while the DMA still reads it.
    constexpr size_t h = 17, w = 261;
    auto src = data<double>(h*w);
    const View input{src.data(), h, w, 1, DType::f64};
    const Transform cast[] = {{Op::cast_f32}};
    exact(input, cast, std::vector<float>(src.begin(), src.end()));
    std::vector<float> out(src.size(), -3);
    int workers = 4;
    src.back() = std::numeric_limits<double>::quiet_NaN();
    require(!gpu_run(input, cast, out.data(), &workers) && workers == 4 &&
            std::all_of(out.begin(), out.end(), [](float x) { return x == -3; }),
            "narrowing transfer published a NaN or changed the worker budget");
    src.back() = -0.0;
    src[src.size()/2] = 0.75;
    exact(input, cast, std::vector<float>(src.begin(), src.end()));
}

void resident_images(bool available) {
    constexpr size_t h = 13, w = 263;
    auto pixels = data<float>(h*w);
    const View input{pixels.data(), h, w, 1, DType::f32};
    if (!available) {
        try {
            (void)DeviceImage::upload(input);
        } catch (const std::runtime_error& e) {
            require(std::strstr(e.what(), "CUDA"), "unavailable resident API did not explain the failure");
            return;
        }
        throw std::runtime_error("device image uploaded without CUDA");
    }
    // Cross the inline step boundary before a narrowing stencil prefix.
    // The intermediate still occupies eight bytes even though the fused
    // Gaussian operates on floats and uses coefficients after that slot.
    auto wide = data<double>(h*w);
    const auto wide_source = DeviceImage::upload({wide.data(), h, w, 1, DType::f64});
    std::vector<Transform> ops(16, Transform{Op::add, 1.0/19.0});
    ops.push_back({Op::cast_f32});
    ops.push_back({Op::gaussian, 1.25});
    for (auto& x : wide)
        for (int i = 0; i < 16; ++i) x += 1.0/19.0;
    const std::vector<float> narrowed(wide.begin(), wide.end());
    const auto blurred = gaussian(narrowed.data(), h, w, 1.25);
    const auto actual = wide_source.run(ops).download();
    require(actual.view().dtype == DType::f32 && !std::memcmp(actual.data(), blurred.data(), h*w*sizeof(float)),
            "narrowing prefix lost a wide device intermediate");

    narrowing_transfer();
    floating_publication();
    const auto source = DeviceImage::upload(input);
    const Transform blur[] = {{Op::gaussian, 1.25, Border::reflect}};
    const auto expected = gaussian(pixels.data(), h, w, 1.25, Border::reflect);
    std::fill(pixels.begin(), pixels.end(), -3);
    auto shared = source;
    const auto result = shared.run(blur);
    const auto spec = result.layout();
    require(!spec.data && spec.shape() == input.shape() && spec.dtype == input.dtype &&
            result.device() == source.device(), "resident layout did not preserve image metadata");
    const auto owned = result.download();
    require(owned.unique() && !std::memcmp(owned.data(), expected.data(), h*w*sizeof(float)),
            "resident transform borrowed mutated host storage");
    auto output = std::as_writable_bytes(std::span(pixels));
    bool rejected = false;
    try {
        result.download_into(output.first(output.size()-1));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && pixels.front() == -3 && pixels.back() == -3, "short download overwrote host storage");
    const int rounding = std::fegetround();
    if (std::fesetround(FE_DOWNWARD) == 0) {
        rejected = false;
        try {
            (void)source.run(blur);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        std::fesetround(rounding);
        require(rejected, "resident transform ignored directed rounding");
    }
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
    CUdevice dev;
    CUcontext ctx, popped;
    CUdeviceptr word;
    require(cuDeviceGet(&dev, 0) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS &&
            cuCtxPushCurrent(ctx) == CUDA_SUCCESS && cuMemAlloc(&word, sizeof(int)) == CUDA_SUCCESS,
            "cannot prepare device image capture");
    std::vector<DeviceImage> temporaries;
    for (int i = 0; i < 6; ++i) temporaries.push_back(source.run(blur));
    require(cuStreamBeginCapture(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS &&
            cuMemsetD32Async(word, 17, 1, CU_STREAM_PER_THREAD) == CUDA_SUCCESS, "cannot begin device image capture");
    temporaries.clear(); // dropping the last reference must not invalidate a capture
    int refusals = 0;
    try { (void)DeviceImage::upload(input); } catch (const std::runtime_error&) { ++refusals; }
    try { (void)source.run(blur); } catch (const std::runtime_error&) { ++refusals; }
    try { (void)source.crop(1, 2, 5, 7); } catch (const std::runtime_error&) { ++refusals; }
    try { (void)source.orient(DihedralOp::identity); } catch (const std::runtime_error&) { ++refusals; }
    try { result.download_into(output); } catch (const std::runtime_error&) { ++refusals; }
    CUgraph graph;
    size_t nodes = 0;
    require(cuStreamEndCapture(CU_STREAM_PER_THREAD, &graph) == CUDA_SUCCESS &&
            cuGraphGetNodes(graph, nullptr, &nodes) == CUDA_SUCCESS && nodes == 1 && refusals == 5 &&
            std::all_of(pixels.begin(), pixels.end(), [](float x) { return x == -3; }),
            "resident operation altered a caller capture or wrote an output");
    require(cuGraphDestroy(graph) == CUDA_SUCCESS && cuMemFree(word) == CUDA_SUCCESS &&
            cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == ctx && cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS,
            "resident operation changed the caller context");
#endif
    source.run(blur).download_into(output);
    require(!std::memcmp(pixels.data(), expected.data(), output.size()), "resident image could not resume after decline");
}

template<class T>
void resident_planes(size_t channels, DType type = dtype<T>) {
    constexpr size_t planes = 6, h = 13, w = 37, rows = 10, cols = 33;
    constexpr std::array<size_t, 4> shape{2, 3, h, w};
    auto src = data<T>(planes*h*w*channels);
    const auto first = (2*w+3)*channels;
    if constexpr (std::is_same_v<T, double>) {
        src[first] = std::bit_cast<double>(UINT64_C(0x7ff00000000041ab));
        src[first+1] = -0.0;
    } else if constexpr (std::is_same_v<T, float>) {
        src[first] = std::bit_cast<float>(UINT32_C(0x7fc12345));
        src[first+1] = -0.0f;
    } else {
        src[first] = 254; // including noncanonical true bytes
        src[first+1] = 0;
    }
    const auto view = View::from_shape(src.data(), shape, type, channels);
    const auto uploaded = DeviceImage::upload(view);
    const size_t plane = rows*cols*channels;
    std::vector<T> cropped(plane*planes), expected(plane*planes);
    for (size_t z = 0; z < planes; ++z)
        for (size_t y = 0; y < rows; ++y)
            std::copy_n(src.data()+z*h*w*channels+first+y*w*channels, cols*channels,
                        cropped.data()+z*plane+y*cols*channels);
    for (int tag = 1; tag <= 8; ++tag) {
        const auto op = static_cast<DihedralOp>(tag);
        for (size_t z = 0; z < planes; ++z)
            orient_2d_into(cropped.data()+z*plane, expected.data()+z*plane, rows, cols, channels*sizeof(T), op);
        const auto result = uploaded.crop(2, 3, rows, cols, op);
        const auto layout = result.layout();
        auto target = std::array<size_t, 4>{2, 3, rows, cols};
        if (tag >= 5) std::swap(target[2], target[3]);
        require(layout.rank() == 4 && layout.shape() == target && layout.dtype == type && layout.channels == channels,
                "resident orientation changed an outer extent, dtype or channel axis");
        require(!std::memcmp(result.download().data(), expected.data(), expected.size()*sizeof(T)),
                "resident crop/EXIF mapping changed pixel bits or crossed planes");
    }
    const auto roundtrip = uploaded.orient(DihedralOp::rotate_90_cw).orient(DihedralOp::rotate_270_cw);
    require(!std::memcmp(roundtrip.download().data(), src.data(), src.size()*sizeof(T)) &&
            !std::memcmp(uploaded.download().data(), src.data(), src.size()*sizeof(T)),
            "resident quarter turns were not inverse or mutated the source");
}

void grouped_transfers() {
    constexpr size_t h = 13, w = 35, n = h*w;
    auto src = data<float>(n);
    const View input{src.data(), h, w, 1, DType::f32};
    const auto smooth = gaussian(src.data(), h, w, 0.75, Border::reflect);
    const auto edge = gradient(smooth.data(), std::array{h, w}, EdgeFilter::scharr);
    const auto threshold = double(edge[n/2]);
    const std::vector<double> promoted(smooth.begin(), smooth.end());
    const auto precise = gaussian(promoted.data(), h, w, 1.125);
    const Transform blur{Op::gaussian, 0.75, Border::reflect};
    const Transform mask[] = {blur, {Op::scharr}, {Op::greater, threshold}};
    const Transform wide[] = {blur, {Op::cast_f64}, {Op::gaussian, 1.125}};
    const Transform flip[] = {blur, {Op::invert}};
    using Ops = std::span<const Transform>;
    const Ops paths[]{mask, wide, flip};
    std::vector<U8> binary(n+2, 91);
    std::vector<double> doubles(n+2, 91);
    std::vector<float> inverse(n+2, 91);
    void* outputs[]{binary.data()+1, doubles.data()+1, inverse.data()+1};
    const auto estimate = gpu_cost(input, paths);
    GpuGroupStats stats;
    int workers = 2;
    require(gpu_run_group(input, paths, outputs, workers, stats), "multi-output CUDA submission failed");
    require(stats.prefix == 1 && stats.payload == 16*n+(n+7)/8 && stats.payload == estimate.payload &&
            estimate.transfer == 16*n+(n+255)/256*32 && stats.transfer >= estimate.transfer,
            "CUDA group did not share the upload or included the intermediate blur in the transfer");
    require(!std::memcmp(doubles.data()+1, precise.data(), n*sizeof(double)) &&
            binary.front() == 91 && binary.back() == 91 && doubles.front() == 91 && doubles.back() == 91 &&
            inverse.front() == 91 && inverse.back() == 91, "CUDA branch workspace or output boundary corrupted");
    for (size_t i = 0; i < n; ++i)
        require(binary[i+1] == (edge[i] > threshold) && inverse[i+1] == 1.0f-smooth[i],
                "packed mask or rounded branch inherited another output's layout");

    // In a private prefix NaNs can be consumed by masks. They cannot be
    // published as floating values, even when a later output is clean.
    const Transform bad[] = {blur, {Op::add, std::numeric_limits<double>::quiet_NaN()}};
    const Ops rejected[]{mask, bad, flip};
    std::fill(binary.begin(), binary.end(), 91);
    std::fill(inverse.begin(), inverse.end(), 91);
    std::vector<float> nan(n, 91);
    void* targets[]{binary.data()+1, nan.data(), inverse.data()+1};
    workers = 3;
    require(!gpu_run_group(input, rejected, targets, workers, stats) && workers == 3 &&
            std::all_of(binary.begin(), binary.end(), [](U8 x) { return x == 91; }) &&
            std::all_of(nan.begin(), nan.end(), [](float x) { return x == 91; }) &&
            std::all_of(inverse.begin(), inverse.end(), [](float x) { return x == 91; }),
            "CUDA decline published a clean sibling or reset its status between floating outputs");
    if (forced()) {
        ImageEngine engine;
        engine.run_horizontal_into(input, rejected, targets);
        require(engine.explain().find("backend=cpu") != std::string::npos &&
                engine.explain().find("cuda fallback") != std::string::npos &&
                std::all_of(nan.begin(), nan.end(), [](float x) { return std::isnan(x); }),
                "forced CUDA fan-out did not fall back as one group");
        engine.run_horizontal_into(input, paths, outputs);
        require(engine.explain().find("backend=cuda") != std::string::npos &&
                engine.explain().find("cuda_prefix_stages=1") != std::string::npos &&
                !std::memcmp(doubles.data()+1, precise.data(), n*sizeof(double)),
                "failed fan-out poisoned the following CUDA submission");
    }

    // Repartition the same flat bytecode at a different branch boundary.
    // A cache key consisting only of concatenated transforms is ambiguous.
    const Transform ops[] = {{Op::invert}, {Op::add, 0.125}, {Op::scale, 0.5}};
    for (const size_t cut : {1u, 2u, 1u}) {
        const Ops split[]{Ops(ops).first(cut), Ops(ops).subspan(cut)};
        void* out[]{inverse.data()+1, nan.data()};
        require(gpu_run_group(input, split, out, workers, stats), "repartitioned CUDA group failed");
        for (size_t i = 0; i < n; ++i) {
            const float x = 1.0f-src[i];
            require(inverse[i+1] == (cut == 1 ? x : float(double(x)+0.125)) &&
                    nan[i] == (cut == 1 ? float(double(src[i])+0.125) : src[i])*0.5f,
                    "CUDA cached a different branch partition");
        }
    }
}

void narrow_group_masks() {
    // Each stencil ballot pads its own row. A three-pixel row is cheaper
    // uncompressed; a five-pixel row is still cheaper as a word.
    for (const size_t w : {3u, 5u, 33u}) {
        constexpr size_t h = 39;
        const size_t n = h*w;
        const auto src = data<U8>(n);
        const View input{src.data(), h, w, 1, DType::u8};
        std::vector<U8> inverse(n), a(n), b(n);
        invert_into(src.data(), inverse.data(), h, w);
        const auto edge = sobel(inverse.data(), std::array{h, w});
        const auto threshold = edge[n/2];
        const Transform tiled[] = {{Op::invert}, {Op::sobel}, {Op::greater, threshold}};
        const Transform linear[] = {{Op::greater, 127}};
        const std::span<const Transform> paths[]{tiled, linear};
        void* out[]{a.data(), b.data()};
        const auto expected = n+std::min(n, h*((w+31)/32)*4)+(n+255)/256*32;
        GpuGroupStats stats;
        int workers = 1;
        require(gpu_cost(input, paths).transfer == expected && gpu_run_group(input, paths, out, workers, stats) &&
                stats.prefix == 0 && stats.transfer == expected, "CUDA mask transfer and dispatch costs disagree");
        for (size_t i = 0; i < n; ++i)
            require(a[i] == (edge[i] > threshold) && b[i] == (src[i] > 127), "CUDA narrow branch dropped a row");
    }
}

void bytes_and_casts() {
    const std::vector<U8> input{0, 1, 2, 127, 128, 254, 255};
    View view{input.data(), 1, input.size(), 1, DType::boolean};
    const Transform flip[] = {{Op::greater, 1.5}, {Op::invert}};
    exact(view, flip, std::vector<U8>(input.size(), 1));
    view.dtype = DType::u8;
    exact(view, flip, std::vector<U8>{1, 1, 0, 0, 0, 0, 0});
    std::vector<Transform> ops{{Op::invert}, {Op::cast_f32}, {Op::scale, 1.0/255.0}};
    std::vector<float> expected(input.size());
    for (size_t i = 0; i < input.size(); ++i) expected[i] = float((255-input[i])*ops[2].parameter);
    // Cross the inline suffix capacity and materialize a different dtype.
    for (int j = 0; j != 29; ++j) {
        ops.push_back({Op::add, 1.0/19.0});
        for (auto& x : expected) x = float(double(x)+ops.back().parameter);
    }
    exact(view, ops, expected);
    ops.push_back({Op::cast_f64});
    exact(view, ops, std::vector<double>(expected.begin(), expected.end()));
}

void mask_transfers() {
    // Exercise each bit in a byte, partial warps, partial blocks and reuse
    // of a larger allocation. The penultimate pass must still store bytes.
    const Transform mask[] = {{Op::invert}, {Op::greater, 127}};
    std::vector<Transform> chain(std::begin(mask), std::end(mask));
    chain.insert(chain.end(), 17, Transform{Op::invert});
    for (size_t n : {2048, 513, 256, 255, 33, 31, 9, 8, 1}) {
        std::vector<U8> src(n), expected(n);
        for (size_t i = 0; i < n; ++i) {
            expected[i] = U8(((i/8) >> (i%8)) & 1);
            src[i] = expected[i] ? 127 : 128;
        }
        const View input{src.data(), 1, n, 1, DType::u8};
        exact(input, mask, expected);
        for (auto& x : expected) x = !x;
        exact(input, chain, expected);
    }
}

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
void independent_capture() {
    CUdevice dev;
    CUcontext ctx, popped;
    CUstream other;
    CUdeviceptr scratch;
    void* ptr;
    constexpr size_t h = 3, w = 173;
    require(cuDeviceGet(&dev, 0) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS &&
            cuCtxPushCurrent(ctx) == CUDA_SUCCESS && cuStreamCreate(&other, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
            cuMemAlloc(&scratch, sizeof(int)) == CUDA_SUCCESS && cuMemAllocHost(&ptr, h*w*sizeof(float)) == CUDA_SUCCESS,
            "cannot prepare independent CUDA work");
    auto* src = static_cast<float*>(ptr);
    const auto initial = data<float>(h*w);
    std::copy(initial.begin(), initial.end(), src);
    const View input{src, h, w, 1, DType::f32};
    const Transform ops[] = {{Op::gaussian, 1.25, Border::reflect}};
    exact(input, ops, gaussian(src, h, w, 1.25, Border::reflect));
    std::vector<float> output(h*w, 73);
    src[h*w-1] = std::bit_cast<float>(std::uint32_t{0x7fc01234});
    require(!gpu_run(input, ops, output.data()) &&
            std::all_of(output.begin(), output.end(), [](float x) { return x == 73; }),
            "CUDA published a partial floating result");

    // Reuse both the caller's pinned allocation and our private result after
    // a decline. A separate nonblocking stream owns this capture.
    src[h*w-1] = -0.75f;
    const auto expected = gaussian(src, h, w, 1.25, Border::reflect);
    require(cuStreamBeginCapture(other, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS &&
            cuMemsetD32Async(scratch, 42, 1, other) == CUDA_SUCCESS, "cannot start independent graph");
    const bool ran = gpu_run(input, ops, output.data());
    CUgraph graph;
    size_t nodes = 0;
    require(cuStreamEndCapture(other, &graph) == CUDA_SUCCESS &&
            cuGraphGetNodes(graph, nullptr, &nodes) == CUDA_SUCCESS && nodes == 1,
            "CUDA submission interfered with an independent graph");
    require(cuGraphDestroy(graph) == CUDA_SUCCESS && cuStreamDestroy(other) == CUDA_SUCCESS &&
            cuMemFree(scratch) == CUDA_SUCCESS && cuMemFreeHost(ptr) == CUDA_SUCCESS &&
            cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == ctx && cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS,
            "CUDA did not preserve the caller's allocation or context");
    require(ran && !std::memcmp(output.data(), expected.data(), output.size()*sizeof(float)),
            "CUDA did not refresh a reused pinned input or reset the result status");
}

void preserve_caller_capture() {
    CUdevice dev;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return;
    CUcontext ctx, popped;
    CUdeviceptr scratch;
    require(cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS &&
            cuCtxPushCurrent(ctx) == CUDA_SUCCESS && cuMemAlloc(&scratch, sizeof(int)) == CUDA_SUCCESS,
            "cannot prepare CUDA capture");
    // First executable plan spans two thread blocks, with all four axes
    // contributing. Neither the per-plane count nor the innermost row suffices.
    const std::array<size_t, 4> shape{2, 3, 5, 9};
    const auto src = data<float>(pixels(shape));
    const auto input = View::from_shape(src.data(), shape, DType::f32);
    const Transform ops[] = {{Op::gaussian, 0.75, Border::reflect}, {Op::sobel}};
    const auto blur = gaussian(src.data(), shape, 0.75, Border::reflect);
    const auto expected = sobel(blur.data(), shape);
    std::vector<float> out(src.size(), 73);
    require(cuStreamBeginCapture(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS &&
            cuMemsetD32Async(scratch, 42, 1, CU_STREAM_PER_THREAD) == CUDA_SUCCESS, "cannot start caller graph");
    const bool ran = gpu_run(input, ops, out.data());
    const bool advertised = gpu_supports(input, ops);
    ImageEngine engine;
    const bool force_cuda = forced();
    const auto matches = [&](const char* backend) {
        const auto result = engine.run(input, ops);
        return engine.explain().find(backend) != std::string::npos &&
               !std::memcmp(result.data(), expected.data(), expected.size()*sizeof(float));
    };
    const bool cpu_fallback = !force_cuda || matches("backend=cpu");
    CUgraph graph;
    size_t nodes = 0;
    require(cuStreamEndCapture(CU_STREAM_PER_THREAD, &graph) == CUDA_SUCCESS &&
            cuGraphGetNodes(graph, nullptr, &nodes) == CUDA_SUCCESS, "CUDA pipeline invalidated caller graph");
    require(cuGraphDestroy(graph) == CUDA_SUCCESS && cuMemFree(scratch) == CUDA_SUCCESS &&
            cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == ctx && cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS,
            "CUDA caller context not preserved");
    require(!ran && !advertised && nodes == 1 &&
            std::all_of(out.begin(), out.end(), [](float x) { return x == 73; }),
            "CUDA pipeline added work to a caller capture or published output");
    require(cpu_fallback, "forced CUDA did not fall back correctly during graph capture");
    // Do not prime module or workspace setup with a capability query first.
    const bool resumed = gpu_run(input, ops, out.data());
    require(resumed == gpu_available() &&
            (!resumed || !std::memcmp(out.data(), expected.data(), expected.size()*sizeof(float))),
            "native CUDA did not cover the full 4D volume after capture");
    if (force_cuda)
        require(matches("backend=cuda"), "image engine cached a transient capture as CUDA ineligibility");
}
#endif

void reject_without_writes(bool available) {
    std::array<double, 6> src{1, 2, 3, 4, 5, 6}, out;
    out.fill(73);
    const auto original = src, untouched = out;
    const View v{src.data(), 2, 3, 1, DType::f64};
    const std::array<size_t, 4> shape{1, 2, 1, 3};
    const auto nd = View::from_shape(src.data(), shape, DType::f64);
    const Transform stencil[] = {{Op::gaussian, 0.75, Border::reflect}, {Op::scharr}};
    const Transform color[] = {{Op::rgb2gray}};
    auto inconsistent = nd;
    --inconsistent.height;
    require(!gpu_supports(inconsistent, stencil) && !gpu_run(inconsistent, stencil, out.data()),
            "inconsistent ND extents accepted");
    if constexpr (sizeof(std::ptrdiff_t) > sizeof(int)) {
        // Each extent fits; the product cannot be indexed by a device int.
        const std::array<size_t, 4> large{1024, 1024, 1024, 3};
        const auto oversized = View::from_shape(src.data(), large, DType::f64);
        require(!gpu_supports(oversized, stencil) && !gpu_run(oversized, stencil, out.data()),
                "unrepresentable ND launch accepted");
    }
    require(!gpu_supports(nd, color) && !gpu_run(nd, color, out.data()), "spatial axis consumed as RGB");
    require(!gpu_run(nd, stencil, src.data()) && src == original, "aliased ND stencil accepted");
    const Transform invert[] = {{Op::invert}};
    const Transform compare[] = {{Op::greater, 2}};
    const std::span<const Transform> paths[]{invert, compare};
    std::array<U8, 6> mask{};
    mask.fill(91);
    void* targets[]{out.data(), mask.data()};
    const auto group_declined = [&] {
        GpuGroupStats stats;
        int workers = 2;
        return !gpu_run_group(v, paths, targets, workers, stats) && workers == 2 &&
               std::all_of(mask.begin(), mask.end(), [](U8 x) { return x == 91; }) && out == untouched;
    };
    const Transform bad[] = {{Op::greater, 0}, {Op::sobel}};
    const Transform invalid[] = {{Op::gaussian, -1}};
    const Transform fast[] = {{Op::cast_f32}, {Op::gaussian, 0, Border::reflect, 4, GaussianPrecision::fast}};
    require(!gpu_supports(v, {fast+1, 1}) && !gpu_run(v, {fast+1, 1}, out.data()) &&
            !gpu_supports(nd, fast) && !gpu_run(nd, fast, out.data()), "invalid fast Gaussian accepted");
    require(!gpu_supports(v, {}) && !gpu_supports(v, bad) && !gpu_supports(v, invalid), "invalid chain advertised");
    require(!gpu_run(v, bad, out.data()) && !gpu_run(v, invalid, out.data()), "invalid GPU chain accepted");
    require(!gpu_run(v, invert, src.data()) && !gpu_run(v, invert, src.data()+1) && src == original, "GPU alias accepted");
    require(!gpu_run(v, invert, nullptr) && !gpu_run(v, invert, reinterpret_cast<U8*>(out.data())+1), "bad output accepted");
    if (!available) {
        require(!gpu_supports(v, invert) && !gpu_run(v, invert, out.data()) &&
                !gpu_supports(nd, stencil) && !gpu_run(nd, stencil, out.data()) && group_declined(),
                "unavailable device advertised or published a group");
    } else {
        const int old = std::fegetround();
        if (std::fesetround(FE_DOWNWARD) == 0) {
            const bool ran = gpu_run(v, invert, out.data()) || gpu_supports(nd, stencil) ||
                             gpu_run(nd, stencil, out.data()) || !group_declined();
            std::fesetround(old);
            require(!ran, "CUDA ignored caller's directed rounding");
        }
        src.back() = std::bit_cast<double>(std::uint64_t{0x7ff8000000001234});
        require(!gpu_run(v, invert, out.data()) && !gpu_run(v, {stencil, 1}, out.data()) &&
                !gpu_run(nd, stencil, out.data()),
                "CUDA published a canonicalized NaN");
        if (forced()) {
            ImageEngine engine;
            const auto result = engine.run(nd, stencil);
            const auto blur = gaussian(src.data(), shape, 0.75, Border::reflect);
            std::array<double, 6> expected;
            gradient_into(blur.data(), expected.data(), shape, EdgeFilter::scharr);
            require(engine.explain().find("backend=cpu") != std::string::npos &&
                    !std::memcmp(result.data(), expected.data(), expected.size()*sizeof(double)),
                    "declined ND stencil did not preserve CPU NaN payloads");
        }
    }
    require(out == untouched, "declined chain modified caller memory");
}
} // namespace

int main() {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
    preserve_caller_capture(); // first contact must not poison lazy initialization
#endif
    const bool available = gpu_available();
    reject_without_writes(available);
    resident_images(available);
    if (!available) {
        require(!forced(), "SLIMCV_PIPELINE_BACKEND=cuda requires working CUDA device kernels");
        require(gpu_name().empty(), "reported a nonexistent CUDA device");
        std::cout << "CUDA unavailable; checked rejection path only\n";
        return 0;
    }
    require(!gpu_name().empty(), "unnamed CUDA device");
    std::cout << "Comparing CUDA on " << gpu_name() << (has_avx2() ? " with AVX2" : " with scalar") << " CPU kernels\n";
    rgb_chain<U8>({2, 3, 5, 11});
    rgb_chain<U8>({545, 1931});
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
    preserve_caller_capture(); // compiled module and reusable workspace already live
    independent_capture();
#endif
    rgb_chain<float>({37, 521});
    rgb_chain<double>({41, 527});
    rgb_chain<double>({257});
    rgb_chain<float>({2, 5, 29});
    neighborhoods<U8>({1, 1});
    neighborhoods<U8>({3, 29});
    neighborhoods<float>({5, 37});
    neighborhoods<double>({11, 24});
    neighborhoods<U8>({257});
    neighborhoods<float>({1});
    neighborhoods<double>({255});
    neighborhoods<U8>({3, 5, 19});
    neighborhoods<float>({1, 7, 9});
    neighborhoods<double>({3, 5, 13});
    neighborhoods<double>({5, 3, 13});
    neighborhoods<U8>({3, 2, 5, 11});
    neighborhoods<float>({2, 2, 4, 16});
    neighborhoods<double>({2, 3, 1, 13});
    gaussian_strips();
    fast_gaussian();
    prefix_stencils();
    prefix_nan();
    signed_zeros_nd();
    whole_image_fold();
    resident_planes<U8>(3);
    resident_planes<U8>(1, DType::boolean);
    resident_planes<float>(1);
    resident_planes<double>(3);
    grouped_transfers();
    narrow_group_masks();
    bytes_and_casts();
    mask_transfers();
    auto other = std::async(std::launch::async, pointwise<float>);
    pointwise<double>();
    other.get();
}
