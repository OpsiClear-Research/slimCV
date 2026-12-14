#include "slimcv/pipeline_image.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "slimcv/worker_scope.hpp"
#include "../src/image_fused.hpp"
#include "../src/pipeline_dense.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using std::size_t;
using U8 = std::uint8_t;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error = std::invalid_argument, class F>
void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("invalid image request accepted");
}

template<class T> constexpr auto dtype = std::is_same_v<T, U8> ? DType::u8 :
                                         std::is_same_v<T, float> ? DType::f32 : DType::f64;

template<class T> std::vector<T> pixels(size_t n) {
    std::vector<T> data(n);
    std::uint32_t x = 17;
    for (auto& v : data) {
        x = x*1664525u + 1013904223u;
        if constexpr (std::is_same_v<T, U8>) v = static_cast<U8>(x >> 24);
        else v = T(double(x)/2147483648.0 - 0.7);
    }
    return data;
}

template<class T>
void exact(const Image& image, const std::vector<T>& expected, size_t h, size_t w, DType type = dtype<T>) {
    const auto v = image.view();
    require(v.height == h && v.width == w && v.channels == 1 && v.dtype == type, "wrong output layout");
    require(std::memcmp(v.data, expected.data(), expected.size()*sizeof(T)) == 0, "image differs from whole SDK passes");
}

template<class T>
void chain(ImageEngine& engine, size_t h, size_t w) {
    using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
    const auto rgb = pixels<T>(h*w*3);
    const View v{rgb.data(), h, w, 3, dtype<T>};
    const Transform ops[] = {{Op::rgb2gray}, {Op::gaussian, 1.25, Border::reflect}, {Op::sobel},
                             {Op::invert}, {Op::gaussian, 0.75, Border::nearest, 3}, {Op::sobel}};
    auto gray = rgb2gray(rgb.data(), h, w);
    auto blur = gaussian(gray.data(), h, w, 1.25, Border::reflect);
    auto edge = sobel(blur.data(), h, w);
    invert_into(edge.data(), gray.data(), h, w);
    gaussian_into(gray.data(), blur.data(), h, w, 0.75, Border::nearest, 3);
    sobel_into(blur.data(), edge.data(), h, w);
    const Image first = engine.run(v, ops);
    exact(first, edge, h, w);
    // Exercise subsequent schedules, including SIMD tails and seam pixels.
    for (int i = 0; i != 4; ++i) exact(engine.run(v, ops), edge, h, w);
    const double threshold = double(edge[h*w/2]);
    std::vector<Transform> mask_ops(std::begin(ops), std::end(ops));
    mask_ops.push_back({Op::greater, threshold});
    std::vector<U8> mask(h*w);
    std::transform(edge.begin(), edge.end(), mask.begin(), [=](Out x) { return x > threshold; });
    exact(engine.run(v, mask_ops), mask, h, w, DType::boolean);
    std::vector<U8> provided(h*w, 255);
    engine.run_into(v, mask_ops, provided.data());
    require(mask == provided, "caller-owned output not filled");
    exact(first, edge, h, w);
}

void horizontal_tiles(ImageEngine& engine) {
    constexpr size_t h = 3, w = 65539;
    const auto input = pixels<U8>(h*w);
    const View v{input.data(), h, w, 1, DType::u8};
    for (auto op : {Op::sobel, Op::gaussian}) {
        const Transform ops[] = {{op, 1.5, Border::reflect}, {Op::gaussian, 0.8}, {Op::invert}};
        std::vector<double> first(h*w), second(h*w);
        if (op == Op::sobel) sobel_into(input.data(), first.data(), h, w);
        else gaussian_into(input.data(), first.data(), h, w, 1.5, Border::reflect);
        gaussian_into(first.data(), second.data(), h, w, 0.8);
        invert_into(second.data(), first.data(), h, w);
        exact(engine.run(v, ops), first, h, w);
    }
}

template<class T>
void sibling_masks(ImageEngine& engine) {
    // Short, very wide frames also split across columns. Use caller-owned
    // outputs so that an incorrect halo write is visible at the row ends.
    constexpr size_t h = 3, w = 65539, n = h*w;
    auto data = pixels<T>(n);
    data[2*w] = std::numeric_limits<T>::quiet_NaN();
    data[11] = std::numeric_limits<T>::infinity();
    for (size_t row = 0; row < h; ++row) std::fill_n(data.data()+row*w+20, 18, T(-0.0));
    const View input{data.data(), h, w, 1, dtype<T>};
    std::vector<T> a(n), b(n);
    gradient_into(data.data(), a.data(), h, w, EdgeFilter::prewitt);
    gradient_into(data.data(), b.data(), h, w, EdgeFilter::sobel);
    std::vector<U8> x(n+2, 91), y(n+2, 91);
    void* outputs[]{x.data()+1, y.data()+1};
    const auto check = [&](double low, double high) {
        const Transform first[]{{Op::prewitt}, {Op::greater, low}};
        const Transform second[]{{Op::sobel}, {Op::greater, high}};
        const std::span<const Transform> branches[]{first, second};
        engine.run_horizontal_into(input, branches, outputs);
        require(x.front() == 91 && x.back() == 91 && y.front() == 91 && y.back() == 91,
                "sibling masks overran caller storage");
        for (size_t i = 0; i < n; ++i)
            require(x[i+1] == (a[i] > low) && y[i+1] == (b[i] > high), "sibling mask differs from SDK");
    };
    const auto inf = std::numeric_limits<double>::infinity();
    check(std::nextafter(double(a[5]), -inf), b[w+7]);
    check(std::numeric_limits<double>::max(), inf);
    check(std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::denorm_min());
}

void float_masks(ImageEngine& engine) {
    // Overlapping SIMD tails, reflected borders, paired rows and a final
    // odd row. Sweep the rounded SDK result on both sides of strict equality.
    constexpr size_t h = 11, w = 37, n = h*w;
    const auto inf = std::numeric_limits<double>::infinity();
    const auto input = pixels<float>(n);
    std::vector<float> image(n), edge(n);
    std::vector<U8> output(n+2, 91);
    for (float scale : {0x1p-71f, 1.f, 0x1p62f}) {
        std::transform(input.begin(), input.end(), image.begin(), [=](float x) { return x*scale; });
        image[6*w+7] = std::numeric_limits<float>::quiet_NaN();
        image[3*w-1] = std::numeric_limits<float>::infinity();
        for (auto op : {Op::sobel, Op::prewitt, Op::scharr}) {
            const auto filter = op == Op::sobel ? EdgeFilter::sobel :
                                op == Op::prewitt ? EdgeFilter::prewitt : EdgeFilter::scharr;
            gradient_into(image.data(), edge.data(), h, w, filter);
            const auto check = [&](double t) {
                const Transform ops[]{{op}, {Op::greater, t}};
                engine.run_into({image.data(), h, w, 1, DType::f32}, ops, output.data()+1);
                require(output.front() == 91 && output.back() == 91, "float mask overran output");
                for (size_t i = 0; i < n; ++i)
                    require(output[i+1] == (edge[i] > t), "float mask changed the rounded gradient comparison");
            };
            for (size_t i : {size_t{0}, 4*w+13, 8*w-1, n-1}) {
                const double value = edge[i];
                check(std::nextafter(value, -inf));
                check(value);
            }
            check(0);
            check(std::numeric_limits<double>::max());
            check(std::numeric_limits<double>::quiet_NaN());
        }
    }
}

void gaussian_mask_bands(ImageEngine& engine) {
    // Full and singleton final bands, a short rotating window, and a late
    // nonfinite input after earlier masks are already visible to the caller.
    slimcv::detail::WorkerScope serial(1);
    for (size_t h : {size_t{9}, size_t{193}}) {
        constexpr size_t w = 271;
        const auto n = h*w;
        auto input = pixels<float>(n);
        std::vector<float> a(n), b(n);
        const View v{input.data(), h, w, 1, DType::f32};
        const Transform blur{Op::gaussian, 1, Border::reflect};
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                input[n-2*w] = std::numeric_limits<float>::quiet_NaN();
                input.back() = std::numeric_limits<float>::infinity();
            }
            const auto smooth = gaussian(input.data(), h, w, blur.parameter, blur.border);
            gradient_into(smooth.data(), a.data(), h, w, EdgeFilter::scharr);
            gradient_into(smooth.data(), b.data(), h, w, EdgeFilter::prewitt);
            const auto pivot = (h/3)*w;
            const double low = a[pivot], high = std::nextafter(double(b[pivot-1]), -1.);
            const Transform left[]{blur, {Op::scharr}, {Op::greater, low}};
            const Transform right[]{blur, {Op::prewitt}, {Op::greater, high}};
            const std::span<const Transform> branches[]{left, right};
            const auto masks = engine.run_horizontal(v, branches);
            const auto single = engine.run(v, right);
            for (size_t i = 0; i < n; ++i) {
                require(static_cast<const U8*>(masks[0].data())[i] == (a[i] > low) &&
                        static_cast<const U8*>(masks[1].data())[i] == (b[i] > high) &&
                        static_cast<const U8*>(single.data())[i] == (b[i] > high),
                        "Gaussian mask band changed a seam, an unordered pixel or a strict comparison");
            }
        }
    }
}

void mask_exceptions() {
    if (!resource::standard_fp()) return;
    // Compare a whole strip with individual SDK rows. A zero image must
    // not acquire flags from projecting a threshold, and an already sticky
    // inexact flag must not hide new exceptions in the derivative arithmetic.
    // Multiple adjacent vector pairs, an overlapping right border, and
    // both four- and two-row groups. Individual rows load centers directly.
    constexpr size_t h = 6, w = 57;
    auto data = pixels<float>(h*w);
    std::array<U8, h*w> output{};
    const auto check = [&](double threshold, int seed) {
        const auto flags = [&](size_t rows) {
            std::feclearexcept(FE_ALL_EXCEPT);
            if (seed) std::feraiseexcept(seed);
            for (size_t y = 0; y < h; y += rows)
                slimcv::detail::gradient_greater_into(data.data(), output.data()+y*w, h, w, y, y+rows,
                                                     EdgeFilter::sobel, threshold);
            return std::fetestexcept(FE_ALL_EXCEPT);
        };
        const int expected = flags(1);
        const auto reference = output;
        output.fill(91);
        require(flags(h) == expected, "gradient mask changed floating-point exceptions");
        require(output == reference, "grouped gradient mask differs from individual rows");
    };
    check(0.3, FE_INEXACT);
    std::fill(data.begin(),data.end(),0.f);
    check(0.3, 0);
    check(std::numeric_limits<double>::max(), FE_INEXACT);
    data[3*w+11] = 0x1p-100f;
    data[4*w+2] = std::numeric_limits<float>::max();
    check(0x1p-72, FE_INEXACT);
    std::feclearexcept(FE_ALL_EXCEPT);
}

void exceptional_values(ImageEngine& engine) {
    constexpr size_t h = 157, w = 839;
    auto data = pixels<double>(h*w);
    const View v{data.data(), h, w, 1, DType::f64};
    const Transform ops[] = {{Op::invert}, {Op::gaussian, 1.0, Border::reflect}};
    std::vector<double> inverse(h*w);
    for (double special : {0.125, std::numeric_limits<double>::max(), std::numeric_limits<double>::quiet_NaN(), -0.75}) {
        data.back() = special;
        invert_into(data.data(), inverse.data(), h, w);
        // A single unsafe value changes AVX2 Gaussian folding even far away.
        exact(engine.run(v, ops), gaussian(inverse.data(), h, w, 1.0, Border::reflect), h, w);
    }
}

void ownership_and_types(ImageEngine& engine) {
    std::vector<U8> data{0, 1, 127, 128, 255};
    const View v{data.data(), 1, data.size(), 1, DType::u8};
    const Image saved(v);
    Image shared = saved;
    const Image identity = engine.run(v, {});
    require(shared.data() == saved.data() && saved.data() != v.data, "wrong ownership");
    const Transform invert[] = {{Op::invert}};
    const Transform mask[] = {{Op::greater, 127}, {Op::invert}, {Op::greater, 0}};
    const Transform normalize[] = {{Op::gaussian, 0}};
    exact(engine.run(v, invert), std::vector<U8>{255, 254, 128, 127, 0}, 1, 5);
    exact(engine.run(v, mask), std::vector<U8>{1, 1, 1, 0, 0}, 1, 5, DType::boolean);
    std::vector<double> expected(5);
    gaussian_into(data.data(), expected.data(), 1, 5, 0);
    exact(engine.run(v, normalize), expected, 1, 5);
    const Transform large[] = {{Op::gaussian, 4.25, Border::reflect}, {Op::sobel}};
    gaussian_into(data.data(), expected.data(), 1, 5, 4.25, Border::reflect);
    exact(engine.run(v, large), sobel(expected.data(), 1, 5), 1, 5);
    data[0] = 99;
    exact(identity, std::vector<U8>{0, 1, 127, 128, 255}, 1, 5);
    exact(saved, std::vector<U8>{0, 1, 127, 128, 255}, 1, 5);
}

void direct_destinations() {
    ImageEngine engine;
    alignas(64) float data[]{1, 3, 2, -2, 0};
    alignas(64) float result[6]{};
    const size_t shape[]{5};
    const auto line = View::from_shape(data, shape, DType::f32);
    Transform edge[] = {{Op::sobel}};
    engine.run_into(line, edge, result);
    const auto first = sobel(data, shape);
    require(std::equal(first.begin(), first.end(), result), "wrong direct signed derivative");
    data[2] = -3;
    engine.run_into(line, edge, result+1);
    const auto second = sobel(data, shape);
    require(result[0] == first.front() && std::equal(second.begin(), second.end(), result+1),
            "changed alignment or input reused stale storage");
    rejects([&] { engine.run_into(line, edge, data+1); });
    rejects([&] { engine.run_into(line, edge, reinterpret_cast<U8*>(result)+1); });
    rejects([&] { engine.run_into(line, edge, edge); });
    auto forged = line;
    forged.leading[0] = 1;
    rejects([&] { engine.run_into(forged, edge, result); });
    engine.run_into({data, 1, shape[0], 1, DType::f32}, edge, result);
    const auto row = sobel(data, 1, shape[0]);
    require(std::equal(row.begin(), row.end(), result), "signed derivative plan reused for an image row");
    if (!ImageEngine::cuda_requested() && resource::standard_fp()) {
        require(engine.explain().find("f32 1x5x1 direct stages=1 passes=1 tile=1x5") != std::string::npos,
                "line metadata reused for an image row");
        engine.run(line, edge);
        engine.run_into(line, edge, result);
        const auto report = engine.explain();
        require(report.find("f32 5x1 direct stages=1 passes=1 tile=5 tiles=1 halo=1 workers=1 simd=") != std::string::npos &&
                report.find(" backend=cpu scratch_bytes=0 ") != std::string::npos &&
                report.find(" candidates=1 samples=4 mean_us=") != std::string::npos &&
                report.find(" rank=1") != std::string::npos, "direct observations lost or merged across ranks");
    }
}

template<class T>
void dense_lines() {
    using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
    ImageEngine engine;
    auto data = pixels<T>(17);
    Out result[17];
    for (size_t n : {1u, 2u, 11u, 17u}) {
        const size_t shape[]{n};
        const auto line = View::from_shape(data.data(), shape, dtype<T>);
        DenseUnary::run(engine, line, {Op::scharr}, result);
        const auto edge = gradient(data.data(), shape, EdgeFilter::scharr);
        require(!std::memcmp(result, edge.data(), n*sizeof(Out)), "dense signal lost its signed derivative");
        for (double sigma : {0., 0.75}) {
            DenseUnary::run(engine, line, {Op::gaussian, sigma, Border::reflect}, result);
            const auto blur = gaussian(data.data(), shape, sigma, Border::reflect);
            require(!std::memcmp(result, blur.data(), n*sizeof(Out)), "dense signal used a two-axis Gaussian");
        }
    }
    const size_t shape[]{1, data.size()};
    const View plane{data.data(), 1, data.size(), 1, dtype<T>};
    DenseUnary::run(engine, plane, {Op::scharr}, result);
    const auto row = gradient(data.data(), shape, EdgeFilter::scharr);
    require(!std::memcmp(result, row.data(), sizeof(result)), "dense image row treated as a signal");
    std::reverse(data.begin(), data.end());
    DenseUnary::run(engine, plane, {Op::scharr}, result);
    const auto revised = engine.run(plane, std::array{Transform{Op::scharr}});
    require(!std::memcmp(result, revised.data(), sizeof(result)), "dense observation reused stale pixels");
    if (!ImageEngine::cuda_requested() && resource::standard_fp())
        require(engine.explain().find(" candidates=1 samples=3 mean_us=") != std::string::npos,
                "dense and owning calls did not share measurements");
}

void dense_gaussian_planes() {
    ImageEngine engine;
    auto data = pixels<float>(9*16);
    const auto check = [&](size_t h, size_t w, double sigma) {
        const View plane{data.data(), h, w, 1, DType::f32};
        std::vector<float> result(h*w+2, -1.f);
        for (const auto border : {Border::nearest, Border::reflect}) {
            const auto expected = gaussian(data.data(), h, w, sigma, border);
            DenseUnary::run(engine, plane, {Op::gaussian, sigma, border}, result.data()+1);
            require(result.front() == -1.f && result.back() == -1.f &&
                    !std::memcmp(result.data()+1, expected.data(), h*w*sizeof(float)),
                    "dense Gaussian changed padding or tap order");
        }
    };

    // Opposite large taps erase the center only in a left-to-right sum.
    data[3] = 0x1p100f;
    data[5] = -0x1p100f;
    check(1, 8, 1.);
    check(1, 15, 1.);
    check(1, 16, 1.); // First full folded horizontal interior.
    check(3, 8, 4.);  // Repeated reflection on both axes.
    std::fill_n(data.data()+3*15, 15, 0x1p100f);
    std::fill_n(data.data()+5*15, 15, -0x1p100f);
    check(9, 15, 1.); // Vertical SIMD block followed by an unfolded tail.
    data[3] = std::numeric_limits<float>::quiet_NaN();
    data[5] = -data[3];
    check(1, 8, 1.);
}

void dense_sampling() {
    if (ImageEngine::cuda_requested() || !resource::standard_fp()) return;
    ImageEngine engine;
    auto data = pixels<float>(64);
    float result[64];
    const View plane{data.data(), 8, 8, 1, DType::f32};
    const Transform edge{Op::sobel};
    const auto run = [&] { DenseUnary::run(engine, plane, edge, result); };
    const auto samples = [&](int count) {
        return engine.explain().find(" samples=" + std::to_string(count) + " mean_us=") != std::string::npos;
    };
    for (int i = 0; i < 4; ++i) run();
    const auto warm = engine.explain();
    require(samples(4), "missing initial dense timings");
    data[7] = -3;
    for (int i = 0; i < 31; ++i) run();
    require(engine.explain() == warm && !std::memcmp(result, sobel(data.data(), 8, 8).data(), sizeof(result)),
            "unsampled runs changed timings or reused pixels");
    run();
    require(samples(5), "dense timings were not refreshed");

    const size_t shape[]{64};
    const auto line = View::from_shape(data.data(), shape, DType::f32);
    DenseUnary::run(engine, line, edge, result);
    require(samples(1) && engine.explain().find(" rank=1") != std::string::npos, "dense rank switch was not reported");
    run();
    require(samples(6) && engine.explain().starts_with("f32 8x8x1 "), "dense shape switch was not timed");
    DenseUnary::run(engine, plane, {Op::scharr}, result);
    const size_t dims[]{8, 8};
    const auto scharr = gradient(data.data(), dims, EdgeFilter::scharr);
    require(samples(1) && !std::memcmp(result, scharr.data(), sizeof(result)), "dense operation switch lost");
    run();
    require(samples(7), "return to a warm operation was not timed");

    auto other = std::async(std::launch::async, [&] { DenseUnary::run(engine, line, edge, result); });
    other.get();
    run();
    require(samples(8) && engine.explain().starts_with("f32 8x8x1 "), "stale dense report after another caller");
    engine.run(plane, {&edge, 1});
    engine.run_into(plane, {&edge, 1}, result);
    require(samples(10), "ordinary image submissions were sampled sparsely");
#ifdef _OPENMP
    run();
    const int workers = get_num_threads();
    set_num_threads(workers == 1 ? 2 : 1);
    run();
    set_num_threads(workers);
    require(samples(1), "dense timings combined worker limits");
    run();
    require(samples(12), "return to a warm worker limit was not timed");
#endif

    const Transform scale{Op::scale, 2};
    for (int i = 0; i < 5; ++i) DenseUnary::run(engine, plane, scale, result);
    require(samples(4) && result[7] == -6, "pointwise repeat lost sampling or arithmetic");
    DenseUnary::run(engine, plane, {Op::scale, 3}, result);
    require(samples(1) && result[7] == -9, "pointwise parameter switch lost");
    DenseUnary::run(engine, plane, scale, result);
    require(samples(5) && result[7] == -6, "return to a warm pointwise transform was not timed");
}

void tiny_transforms() {
    ImageEngine engine;
    constexpr size_t h = 3, w = 9;
    const auto data = pixels<U8>(h*w*3);
    std::vector<double> result(h*w+2, -1);
    const auto check = [&](Transform op, const std::vector<double>& expected) {
        const View input{data.data(), h, w, op.op == Op::rgb2gray ? 3u : 1u, DType::u8};
        engine.run_into(input, {&op, 1}, result.data()+1);
        require(result.front() == -1 && result.back() == -1 &&
                !std::memcmp(result.data()+1, expected.data(), h*w*sizeof(double)), "wrong promoted SDK pass");
    };
    const size_t shape[]{h,w};
    check({Op::rgb2gray}, rgb2gray(data.data(), h, w));
    check({Op::prewitt}, gradient(data.data(), shape, EdgeFilter::prewitt));
    check({Op::scharr}, gradient(data.data(), shape, EdgeFilter::scharr));
    for (double sigma : {0., 0.75, 3.})
        check({Op::gaussian, sigma, Border::reflect}, gaussian(data.data(), shape, sigma, Border::reflect));

    const U8 flags[]{0, 2, 255, 0};
    const Transform negate[] = {{Op::invert}};
    U8 mask[4]{};
    engine.run_into({flags, 1, 4, 1, DType::boolean}, negate, mask);
    require(!mask[1] && !mask[2] && mask[0] == 1 && mask[3] == 1, "Boolean inversion used byte arithmetic");

    const double values[]{-0., 0.5, 0x1.0000000000001p-1, 1.};
    const View wide{values, 1, 4, 1, DType::f64};
    float narrow[4];
    DenseUnary::run(engine, wide, {Op::cast_f32}, narrow);
    const float rounded[]{-0.f, 0.5f, 0.5f, 1.f};
    require(!std::memcmp(narrow, rounded, sizeof(rounded)), "dense narrowing changed a rounded value or sign");
    DenseUnary::run(engine, wide, {Op::greater, 0.5}, mask);
    require(!mask[0] && !mask[1] && mask[2] == 1 && mask[3] == 1, "dense comparison narrowed its input");
}

void invalid(ImageEngine& engine) {
    alignas(double) U8 data[32]{};
    const auto max = std::numeric_limits<size_t>::max();
    const auto inf = std::numeric_limits<double>::infinity();
    const View v{data, 2, 3, 1, DType::u8};
    rejects([&] { engine.run({nullptr, 1, 1, 1, DType::u8}, {}); });
    rejects([&] { engine.run({data, 0, 3, 1, DType::u8}, {}); });
    rejects([&] { engine.run({data, 2, 1, 2, DType::u8}, {}); });
    rejects([&] { engine.run({data+1, 1, 2, 1, DType::f64}, {}); });
    rejects<std::overflow_error>([&] { engine.run({data, max, 2, 3, DType::u8}, {}); });
    rejects([&] { engine.run_into(v, {}, data+1); });
    rejects([&] { engine.run_into(v, {}, nullptr); });
    for (Transform t : {Transform{Op::rgb2gray}, Transform{Op::gaussian, -1}, Transform{Op::gaussian, inf},
                        Transform{Op::gaussian, 1e300}, Transform{Op::gaussian, 1, Border::nearest, -1},
                        Transform{Op::gaussian, 1, static_cast<Border>(42)}, Transform{static_cast<Op>(42)}}) {
        rejects([&] { engine.run(v, {&t, 1}); });
        double out[6]{};
        rejects([&] { engine.run_into(v, {&t, 1}, out); });
    }
    const Transform bad[] = {{Op::greater, 0}, {Op::sobel}};
    rejects([&] { ImageEngine::output_spec(v, bad); });
}
} // namespace

int main() {
    ImageEngine engine;
    invalid(engine);
    direct_destinations();
    dense_lines<U8>();
    dense_lines<float>();
    dense_lines<double>();
    dense_gaussian_planes();
    dense_sampling();
    tiny_transforms();
    float_masks(engine);
    gaussian_mask_bands(engine);
    mask_exceptions();
    ownership_and_types(engine);
    chain<float>(engine, 1, 1);
    chain<double>(engine, 19, 557);
    horizontal_tiles(engine);
    exceptional_values(engine);
#ifdef _OPENMP
    set_num_threads(4);
#endif
    chain<U8>(engine, 257, 1031);
    chain<float>(engine, 251, 1037);
    sibling_masks<float>(engine);
    sibling_masks<double>(engine);
    auto concurrent = [&] {
        slimcv::detail::WorkerScope serial(1);
        chain<double>(engine, 97, 619);
    };
    auto other = std::async(std::launch::async, concurrent);
    concurrent();
    other.get();
    set_num_threads(1);
    std::cout << engine.explain() << '\n';
}
