#include "slimcv/pipeline_image.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/worker_scope.hpp"
#include "native_worker_team.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using std::size_t;
using U8 = std::uint8_t;
using Shape = std::span<const size_t>;
using Ops = std::span<const Transform>;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class E = std::invalid_argument, class F>
void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    throw std::runtime_error("invalid spatial layout accepted");
}

void layout(View v, Shape expected, DType type, size_t channels = 1) {
    const auto dims = v.shape();
    require(v.rank() == expected.size() && std::equal(expected.begin(), expected.end(), dims.begin()) &&
            v.dtype == type && v.channels == channels, "spatial axes or channel layout lost");
}

template<class T>
void exact(const Image& image, Shape shape, DType type, const std::vector<T>& expected) {
    layout(image.view(), shape, type);
    require(ImageEngine::byte_size(image.view()) == expected.size()*sizeof(T) &&
            std::memcmp(image.data(), expected.data(), expected.size()*sizeof(T)) == 0,
            "ND result differs from whole-frame SDK arithmetic");
}

void metadata() {
    const size_t flat[]{6, 5}, dims[]{1, 2, 3, 5};
    layout({nullptr, 6, 5, 1, DType::f32}, flat, DType::f32);
    auto v = View::from_shape(nullptr, dims, DType::u8, 3);
    require(v.height == 6 && v.width == 5 && ImageEngine::byte_size(v) == 90,
            "wrong RGB storage extent");
    const Transform gray[] = {{Op::rgb2gray}, {Op::gaussian, 0.5}};
    const auto out = ImageEngine::infer_layout(v, gray);
    layout(out, dims, DType::f64);
    require(!out.data && ImageEngine::byte_size(out) == 30*sizeof(double), "wrong inferred layout");
    rejects([&] { ImageEngine::output_spec(v, gray); });
    rejects([&] { ImageEngine::infer_layout(out, gray); });
    const Transform edge[] = {{Op::sobel}};
    rejects([&] { ImageEngine::infer_layout(v, edge); });

    auto owner = std::make_shared<std::vector<U8>>(90, 13);
    v.data = owner->data();
    const auto borrowed = Image::borrow(v, owner);
    const auto saved = Image(v);
    owner.reset();
    layout(borrowed.view(), dims, DType::u8, 3);
    layout(saved.view(), dims, DType::u8, 3);
    require(borrowed.data() == v.data && !borrowed.unique() && saved.data() != v.data &&
            std::memcmp(saved.data(), borrowed.data(), 90) == 0, "wrong ND buffer ownership");

    const size_t too_many[]{1, 1, 1, 1, 1}, empty[]{2, 0, 9}, unit[]{1};
    rejects([&] { View::from_shape(nullptr, {}, DType::u8); });
    rejects([&] { View::from_shape(nullptr, too_many, DType::u8); });
    rejects([&] { View::from_shape(nullptr, empty, DType::u8); });
    rejects([&] { View::from_shape(nullptr, dims, DType::u8, 2); });
    rejects([&] { View::from_shape(nullptr, unit, static_cast<DType>(99)); });
    const size_t limit = size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    const size_t huge[]{limit, 7, 1}, huge_rgb[]{limit/3 + 1};
    rejects<std::overflow_error>([&] { View::from_shape(nullptr, huge, DType::u8); });
    rejects<std::overflow_error>([&] { View::from_shape(nullptr, huge_rgb, DType::u8, 3); });
    auto forged = v;
    forged.height = 5;
    rejects([&] { ImageEngine::byte_size(forged); });
    forged = v;
    forged.leading[0] = std::numeric_limits<size_t>::max();
    rejects([&] { ImageEngine::output_spec(forged, gray); });
    forged = v;
    forged.spatial_rank = 5;
    rejects([&] { ImageEngine::infer_layout(forged, {}); });
    forged = View::from_shape(v.data, unit, DType::u8);
    forged.height = 2;
    rejects([&] { ImageEngine().run(forged, {}); });
}

void signals_and_volumes() {
    ImageEngine engine;
    const std::vector<double> signal{4, 3, 1, -2, -2};
    const size_t line[]{5}, singleton[]{1}, row[]{1, 5};
    const auto v = View::from_shape(signal.data(), line, DType::f64);
    for (const auto op : {Op::sobel, Op::scharr, Op::prewitt}) {
        const Transform edge[] = {{op}};
        exact(engine.run(v, edge), line, DType::f64, std::vector<double>{-1, -3, -5, -3, 0});
        exact(engine.run(View::from_shape(signal.data(), singleton, DType::f64), edge),
              singleton, DType::f64, std::vector<double>{0});
    }
    const Transform sobel_op[] = {{Op::sobel}};
    exact(engine.run({signal.data(), 1, 5, 1, DType::f64}, sobel_op), row, DType::f64,
          sobel(signal.data(), 1, 5));
    const std::vector<float> bits{std::bit_cast<float>(std::uint32_t{0x7f800123}), -0.0f, 1, 2, 3};
    const Transform zero[] = {{Op::gaussian, 0}};
    exact(engine.run(View::from_shape(bits.data(), line, DType::f32), zero), line, DType::f32, bits);

    // Same pointer, dtype, volume, flattened height and width. Only true axes
    // distinguish these plans, and the first axis is not a batch dimension.
    const size_t a[]{2, 3, 5}, b[]{3, 2, 5}, c[]{2, 1, 3, 5}, d[]{1, 3, 2, 5};
    std::vector<double> data(30);
    std::fill(data.begin()+15, data.end(), 1);
    const Transform blur[] = {{Op::gaussian, 1.0, Border::reflect}};
    for (Shape shape : {Shape(a), Shape(b), Shape(c), Shape(d), Shape(a)}) {
        const auto input = View::from_shape(data.data(), shape, DType::f64);
        const auto filtered = engine.run(input, blur);
        exact(filtered, shape, DType::f64, gaussian(data.data(), shape, 1.0, Border::reflect));
        const auto edge = engine.run(input, sobel_op);
        exact(edge, shape, DType::f64, sobel(data.data(), shape));
        if (shape.front() == 2) {
            require(static_cast<const double*>(filtered.data())[0] > 0 &&
                    static_cast<const double*>(edge.data())[0] > 0, "leading spatial axis ignored");
        }
        if (shape.data() == c)
            require(engine.explain().find("2x1x3x5x1") != std::string::npos, "flattened execution report");
    }
}

template<class T>
void volume_gaussian(DType type) {
    // The two grids have identical flat dimensions. Odd extents exercise
    // row tails, uneven worker partitions and the true faces of each axis.
    constexpr size_t a[]{31, 67, 131}, b[]{67, 31, 131};
    constexpr auto n = a[0]*a[1]*a[2];
    std::vector<T> pixels(n), reference(n), direct(n+2, T(91));
    for (size_t i = 0; i < n; ++i) pixels[i] = T((double((37*i + i/17)%1021) - 500)/257);
    ImageEngine engine;
    const auto check = [&](Shape shape, Transform blur) {
        const auto input = View::from_shape(pixels.data(), shape, type);
        const Ops ops{&blur, 1};
        {
            slimcv::detail::WorkerScope serial(1);
            gaussian_into(pixels.data(), reference.data(), shape, blur.parameter, blur.border, blur.truncate);
            exact(engine.run(input, ops), shape, type, reference);
            require(engine.explain().find(" workers=1 ") != std::string::npos, "serial volume cap ignored");
        }
        // Cross the preferred team's startup and warm observations.
        for (int trial = 0; trial < 5; ++trial) {
            engine.run_into(input, ops, direct.data()+1);
            require(direct.front() == T(91) && direct.back() == T(91) &&
                    std::memcmp(direct.data()+1, reference.data(), n*sizeof(T)) == 0,
                    "volume team changed a sample or wrote outside the destination");
        }
    };
    const Transform nearest{Op::gaussian, 1.0};
    check(a, nearest);
    const auto input = View::from_shape(pixels.data(), a, type);
    rejects([&] { engine.run_into(input, {&nearest, 1}, pixels.data()); });
    check(a, {Op::gaussian, 1.25, Border::reflect, 3.0}); // same radius, different coefficients
    check(b, {Op::gaussian, 1.0, Border::nearest, 2.0});  // same sigma, different radius
    pixels.front() = T(-1024);
    pixels.back() = T(2048);
    check(a, nearest);
}

void stencil_training() {
    if (native_test::available_workers(get_num_threads()) < 2 ||
        ImageEngine::cuda_requested() || !resource::standard_fp()) return;
    slimcv::detail::WorkerScope two(2);
    const size_t plane[]{slimcv::detail::parallel_min/512, 512}, volume[]{8, 16, 257};
    const Transform edge[] = {{Op::sobel}};
    for (Shape shape : {Shape(plane), Shape(volume)}) {
        set_tuning_path("");
        const auto empty = export_tuning();
        ImageEngine engine;
        const auto n = ImageEngine::byte_size(View::from_shape(nullptr, shape, DType::u8));
        std::vector<float> data(n), out(n);
        for (size_t i = 0; i < n; ++i) data[i] = float(i%251)/256;
        const auto input = View::from_shape(data.data(), shape, DType::f32);
        const auto expected = sobel(data.data(), shape);
        int samples[2]{};
        for (int run = 0; run < 16 && export_tuning() == empty; ++run) {
            engine.run_into(input, edge, out.data());
            require(out == expected, "stencil worker trial changed the gradient");
            const auto report = engine.explain();
            const int team = native_test::image_team(report)-1;
            require(team <= 1, "worker trial exceeded its cap");
            if (!samples[team] && run)
                require(samples[1-team] >= 4, "stencil team switched before three warm observations");
            require(report.find(" samples=" + std::to_string(++samples[team]) + " mean_us=") != std::string::npos,
                    "worker trial lost or double-counted a submission");
        }
        require(samples[0] >= 4 && samples[1] >= 4 && export_tuning() != empty,
                "stencil choice published without warm trials or exceeded the exploration budget");

        // Compare the saved hint with the live choice without assuming which
        // team won on this host. The fresh engine hasn't trained a rival yet.
        ImageEngine fresh;
        fresh.run_into(input, edge, out.data());
        const auto saved_team = native_test::image_team(fresh.explain());
        engine.run_into(input, edge, out.data());
        require(saved_team == native_test::image_team(engine.explain()),
                "persisted stencil choice disagrees with the live ranking");
    }
}

void tensor_precision() {
    slimcv::detail::WorkerScope serial(1);
    std::fenv_t saved;
    require(std::fegetenv(&saved) == 0, "cannot save caller FP environment");
    constexpr size_t volume[]{9, 3, 19}, tensor[]{3, 3, 3, 19};
    constexpr size_t plane = 3*3*19, n = 3*plane;
    std::vector<float> pixels(n), expected(n);
    ImageEngine engine;
    for (auto op : {Op::scharr, Op::sobel}) {
        const Transform ops[] = {{op}};
        const auto filter = op == Op::scharr ? EdgeFilter::scharr : EdgeFilter::sobel;
        const auto check = [&](Shape shape) {
            const auto input = View::from_shape(pixels.data(), shape, DType::f32);
            constexpr int exceptions = FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW;
            std::feclearexcept(FE_ALL_EXCEPT);
            gradient_into(pixels.data(), expected.data(), shape, filter);
            const int flags = std::fetestexcept(exceptions);
            std::feclearexcept(FE_ALL_EXCEPT);
            const auto result = engine.run(input, ops);
            require(std::fetestexcept(exceptions) == flags, "gradient changed FP exceptions");
            exact(result, shape, DType::f32, expected);
        };
        for (Shape shape : {Shape(volume), Shape(tensor)}) {
            // Cross the 53-bit partial-sum boundary on the same storage,
            // then change the rounding mode with the bounded input intact.
            const int limit = 53 - 24 - 1 - (op == Op::scharr ? 4 : 2) * (int(shape.size()) - 1);
            for (int spread : {limit+1, limit}) {
                for (size_t i = 0; i < n; ++i)
                    pixels[i] = i%5 == 0 ? -0.f : std::ldexp(i%2 ? -0x1.fffffep0f : 0x1.000002p0f,
                                                             i%3 ? 0 : -spread);
                check(shape);
            }
#ifdef FE_DOWNWARD
            if (std::fesetround(FE_DOWNWARD) == 0) {
                check(shape);
                require(std::fesetenv(&saved) == 0, "cannot restore caller rounding");
            }
#endif
        }
        std::fill(pixels.begin(), pixels.end(), -0.f);
        check(tensor);
        // C-order axis 0 loses the unit tap between two opposite 2^60
        // contributions. Differencing the planes first would retain it,
        // giving a second nonzero component instead of just the X response.
        pixels[n/2-plane] = pixels[n/2+plane] = 0x1p60f;
        pixels[n/2-plane+1] = 1.f;
        check(tensor);
        require(expected[n/2] == (op == Op::scharr ? 75.f/2048 : 1.f/32),
                "ordered gradient cancellation changed");

        if (op == Op::sobel) {
            // Spread 23, one beyond the 4D Sobel bound. At the center the
            // axial dot is 186/64 + 2^-23 + 2*2^-52. C order loses the last
            // two half-ULPs separately, leaving a float tie that rounds down.
            // Combining them first rounds up. The transverse squares are tiny.
            constexpr size_t row = tensor[3], slab = 3*row;
            for (size_t i = 0; i < n; ++i) pixels[i] = 1.5f * (int(i/plane)-1);
            pixels[n/2-plane-slab] = -0x1.800002p0f;
            pixels[n/2-plane] = -0x1.80000ep0f;
            for (size_t at : {n/2+plane-row, n/2+plane+row}) {
                pixels[at-slab-1] = 0x1p-23f;
                pixels[at+slab+1] = 0x1.000002p-23f;
            }
            check(tensor);
            require(expected[n/2] == 93.f/64, "Sobel changed the half-ULP tie");
        }

        std::fill(pixels.begin(), pixels.end(), 0.f);
        using F = std::numeric_limits<float>;
        for (float tail : {0x1p-68f, -F::max(), F::denorm_min(), F::infinity(),
                           std::bit_cast<float>(std::uint32_t{0xff800123})}) {
            pixels.back() = tail;
            check(tensor);
        }
    }
    require(std::fesetenv(&saved) == 0, "cannot restore caller FP environment");
}

void tensor_chain() {
    static constexpr size_t shape[]{3, 5, 17, 263};
    constexpr size_t n = 3*5*17*263;
    const Transform ops[] = {{Op::gaussian, 1.125, Border::reflect, 3}, {Op::scharr}};
    std::vector<float> pixels(n);
    for (size_t i = 0; i < n; ++i) pixels[i] = 1.f + float((i*37 + i/19)%997)/1024;
    const auto input = View::from_shape(pixels.data(), shape, DType::f32);
    ImageEngine engine;
    const auto first = engine.run(input, ops);
    const auto eager = [&](const float* src) {
        slimcv::detail::WorkerScope serial(1);
        const auto blur = gaussian(src, shape, ops[0].parameter, ops[0].border, ops[0].truncate);
        return gradient(blur.data(), shape, EdgeFilter::scharr);
    };
    const auto expected = eager(pixels.data());
    exact(first, shape, DType::f32, expected);
    {
        slimcv::detail::WorkerScope serial(1);
        std::vector<float> dst(n+2, -1);
        engine.run_into(input, ops, dst.data()+1);
        require(dst.front() == -1 && dst.back() == -1 &&
                std::memcmp(dst.data()+1, expected.data(), n*sizeof(float)) == 0,
                "serial tensor chain changed or overran direct output");
        require(engine.explain().find(" workers=1 ") != std::string::npos, "serial tensor cap ignored");
    }

    // Both callers share the same program, but not the scratch or the
    // decision about whether their blurred values permit reassociation.
    auto changed = pixels;
    changed.back() = -0x1p60f;
    const auto other = eager(changed.data());
    auto concurrent = std::async(std::launch::async, [&] {
        exact(engine.run(View::from_shape(changed.data(), shape, DType::f32), ops), shape, DType::f32, other);
    });
    exact(engine.run(input, ops), shape, DType::f32, expected);
    concurrent.get();
    exact(first, shape, DType::f32, expected);
}

void rgb_and_inplace(Shape shape) {
    ImageEngine engine;
    const auto n = ImageEngine::byte_size(View::from_shape(nullptr, shape, DType::u8));
    std::vector<U8> data(n*3);
    for (size_t i = 0; i < data.size(); ++i) data[i] = U8(i*79 + i/7);
    const auto input = View::from_shape(data.data(), shape, DType::u8, 3);
    const Transform pipeline[] = {{Op::rgb2gray}, {Op::cast_f32}, {Op::gaussian, 1.25, Border::reflect},
                                  {Op::cast_f64}, {Op::add, 0.125}};
    const auto gray = rgb2gray(data.data(), shape);
    std::vector<float> narrow(gray.begin(), gray.end());
    const auto smooth = gaussian(narrow.data(), shape, 1.25, Border::reflect);
    std::vector<double> expected(n);
    for (size_t i = 0; i < n; ++i) expected[i] = double(smooth[i]) + 0.125;
    exact(engine.run(input, pipeline), shape, DType::f64, expected);
    std::vector<double> direct(n);
    engine.run_into(input, pipeline, direct.data());
    require(expected == direct, "direct RGB destination differs from SDK");

    const auto v = View::from_shape(narrow.data(), shape, DType::f32);
    const Transform adjust[] = {{Op::scale, 1.125}, {Op::add, -0.125}, {Op::clamp}};
    const Transform mask[] = {{Op::scale, 1.125}, {Op::add, -0.125}, {Op::greater, 0.5}, {Op::invert}};
    const Ops branches[]{adjust, mask};
    std::vector<float> adjusted(n);
    std::vector<U8> binary(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = float(double(float(narrow[i]*1.125))-0.125);
        adjusted[i] = std::clamp(x, 0.f, 1.f);
        binary[i] = !(x > 0.5);
    }
    const auto results = engine.run_horizontal(v, branches);
    exact(results[0], shape, DType::f32, adjusted);
    exact(results[1], shape, DType::boolean, binary);
    engine.run_inplace(v, adjust, narrow.data());
    require(adjusted == narrow, "in-place arithmetic used a wrong extent");
    const Transform stencil[] = {{Op::invert}, {Op::prewitt}};
    rejects([&] { engine.run_inplace(v, stencil, narrow.data()); });
    rejects([&] { engine.run_into(v, adjust, narrow.data()+1); });
    require(adjusted == narrow, "alias rejection wrote partial output");
}

void tiled_fanout(Shape shape) {
    ImageEngine engine;
    const auto n = ImageEngine::byte_size(View::from_shape(nullptr, shape, DType::u8));
    std::vector<U8> data(n), mask(n);
    for (size_t i = 0; i < n; ++i) {
        data[i] = U8(i*41 + i/17 + i/503);
        mask[i] = data[i] <= 127;
    }
    const auto input = View::from_shape(data.data(), shape, DType::u8);
    const Transform a[] = {{Op::gaussian, 0.9, Border::reflect, 2}, {Op::prewitt},
                           {Op::cast_f32}, {Op::scale, 1.7}, {Op::clamp}};
    const Transform b[] = {{Op::cast_f32}, {Op::scale, 1.0/255}, {Op::scharr}, {Op::gaussian, 1.0}};
    const Transform c[] = {{Op::greater, 127}, {Op::invert}};
    const Ops branches[]{a, b, c, {}};
    std::vector<float> first(n), second(n);
    {
        slimcv::detail::WorkerScope serial(1);
        const auto blurred = gaussian(data.data(), shape, 0.9, Border::reflect, 2);
        const auto edges = gradient(blurred.data(), shape, EdgeFilter::prewitt);
        for (size_t i = 0; i < n; ++i) {
            first[i] = std::clamp(float(double(float(edges[i]))*1.7), 0.f, 1.f);
            second[i] = float(data[i]*(1.0/255));
        }
        const auto sharp = gradient(second.data(), shape, EdgeFilter::scharr);
        gaussian_into(sharp.data(), second.data(), shape, 1.0);
    }
    // Cross worker and block-size trials with first/last pointwise packing,
    // direct stencils, different branch halos, and a pure copy side by side.
    for (int trial = 0; trial < 5; ++trial) {
        const auto result = engine.run_horizontal(input, branches);
        exact(result[0], shape, DType::f32, first);
        exact(result[1], shape, DType::f32, second);
        exact(result[2], shape, DType::boolean, mask);
        exact(result[3], shape, DType::u8, data);
    }
    std::vector<float> x(n), y(n);
    std::vector<U8> z(n), copy(n);
    void* outputs[]{x.data(), y.data(), z.data(), copy.data()};
    engine.run_horizontal_into(input, branches, outputs);
    require(x == first && y == second && z == mask && copy == data, "bad direct ND fan-out");
}

void distinct_tuning_records() {
    if (ImageEngine::cuda_requested()) return;
    set_tuning_path("");
    slimcv::detail::WorkerScope serial(1);
    const size_t a[]{2, 5, 16000}, b[]{5, 2, 16000}, c[]{2, 5, 1, 16000};
    std::vector<double> pixels(160000, 0.25), out(pixels.size());
    // Exercise a real layout choice: a serial pointwise pass has only one
    // useful span and no longer trains a redundant tile-size profile.
    const Transform ops[] = {{Op::gaussian, 0.5}, {Op::add, 0.25}};
    ImageEngine engine;
    for (Shape shape : {Shape(a), Shape(b), Shape(c)}) {
        const auto input = View::from_shape(pixels.data(), shape, DType::f64);
        // Three tile sizes and the full volume, each observed twice.
        for (int i = 0; i < 8; ++i) engine.run_into(input, ops, out.data());
    }
    require(tuning_report().find("entries=3 ") != std::string::npos,
            "same-volume shapes shared a persistent execution choice");
}
} // namespace

int main() {
    set_tuning_path("");
    metadata();
    signals_and_volumes();
    const size_t line[]{17}, volume[]{2, 5, 3}, tensor[]{2, 1, 7, 3};
    for (Shape shape : {Shape(line), Shape(volume), Shape(tensor)}) rgb_and_inplace(shape);
#ifdef _OPENMP
    set_num_threads(3);
#endif
    volume_gaussian<float>(DType::f32);
    volume_gaussian<double>(DType::f64);
    stencil_training();
    tensor_precision();
    tensor_chain();
    const size_t large_line[]{98317}, large_volume[]{19, 41, 113}, large_tensor[]{2, 19, 48, 48};
    for (Shape shape : {Shape(large_line), Shape(large_volume), Shape(large_tensor)}) tiled_fanout(shape);
    distinct_tuning_records();
    set_num_threads(1);
}
