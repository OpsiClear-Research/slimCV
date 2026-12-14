#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/pipeline_image.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/worker_scope.hpp"
#include "../src/pipeline_dense.hpp"
#include "native_worker_team.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using std::size_t;
using U8 = std::uint8_t;
using Ops = std::span<const Transform>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error = std::invalid_argument, class F> void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("unsafe image execution accepted");
}

template<class T> void exact(const Image& image, const std::vector<T>& expected, DType type) {
    const auto v = image.view();
    require(v.dtype == type && ImageEngine::byte_size(v) == expected.size()*sizeof(T), "wrong output layout");
    require(std::memcmp(v.data, expected.data(), expected.size()*sizeof(T)) == 0, "different image samples");
}

void ownership_and_layout() {
    std::weak_ptr<std::vector<float>> lifetime;
    {
        auto owner = std::make_shared<std::vector<float>>(5, 0.25f);
        lifetime = owner;
        const View v{owner->data()+1, 2, 2, 1, DType::f32};
        auto borrowed = Image::borrow(v, owner);
        auto copy = borrowed;
        (*owner)[2] = 0.75f;
        owner.reset();
        require(!lifetime.expired() && copy.data() == v.data && !borrowed.unique(), "borrow did not pin the source");
        const Transform casts[] = {{Op::cast_f32}, {Op::cast_f32}};
        auto owned = ImageEngine().run(copy.view(), casts);
        require(owned.unique() && owned.data() != copy.data(), "eliminated casts returned the borrowed input");
        exact(owned, std::vector<float>{0.25f, 0.75f, 0.25f, 0.25f}, DType::f32);
        borrowed = owned;
        require(!owned.unique() && !copy.unique(), "borrowed or shared buffer is recyclable");
        rejects([&] { Image::borrow(v, {}); });
        rejects([&] { Image::borrow({static_cast<const U8*>(v.data)+1, 1, 1, 1, DType::f32}, lifetime.lock()); });
    }
    require(lifetime.expired(), "borrowed source leaked");

    const Transform cast[] = {{Op::cast_f64}};
    View layout{nullptr, 7, 3, 1, DType::u8};
    const auto spec = ImageEngine::infer_layout(layout, cast);
    require(!spec.data && spec.dtype == DType::f64 && ImageEngine::byte_size(spec) == 21*sizeof(double),
            "pointer-free layout propagation changed the extent");
    rejects([&] { ImageEngine::output_spec(layout, cast); });
    for (auto invalid : {View{nullptr, 7, 3, 3, DType::f32}, View{nullptr, 7, 3, 1, DType::boolean},
                         View{nullptr, 7, 3, 1, static_cast<DType>(99)}})
        rejects([&] { ImageEngine::infer_layout(invalid, cast); });
    for (auto op : {Op::add, Op::scale, Op::clamp}) {
        const Transform t{op, 1};
        rejects([&] { ImageEngine::infer_layout(layout, {&t, 1}); });
    }
    rejects<std::overflow_error>([&] {
        ImageEngine::byte_size({nullptr, std::numeric_limits<size_t>::max(), 2, 3, DType::u8});
    });
    const auto* end = reinterpret_cast<const void*>(std::numeric_limits<std::uintptr_t>::max()-7);
    rejects<std::overflow_error>([&] { ImageEngine::output_spec({end, 2, 1, 1, DType::f64}, {}); });
}

void arithmetic(ImageEngine& engine) {
    const std::array<U8, 6> bytes{0, 1, 2, 127, 128, 255};
    const View v{bytes.data(), 2, 3, 1, DType::u8};
    const Transform raw[] = {{Op::cast_f32}, {Op::cast_f64}};
    exact(engine.run(v, raw), std::vector<double>{0, 1, 2, 127, 128, 255}, DType::f64);
    const Transform chain[] = {{Op::cast_f32}, {Op::add, 0x1p24}, {Op::add, -0x1p24},
                               {Op::scale, 0.25}, {Op::clamp}, {Op::cast_f64}};
    exact(engine.run(v, chain), std::vector<double>{0, 0, 0.5, 1, 1, 1}, DType::f64);

    const std::vector<float> data{1, -0.0f, std::numeric_limits<float>::denorm_min(), -2, 10,
                                   std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    const View f{data.data(), 1, data.size(), 1, DType::f32};
    const Transform param[] = {{Op::add, -(1+0x1p-30)}, {Op::scale, 0x1p30}};
    const auto literal = engine.run(f, param);
    require(static_cast<const float*>(literal.data())[0] == -1, "double literal rounded before use");
    const Transform threshold[] = {{Op::greater, 1-0x1p-30}, {Op::invert}};
    exact(engine.run(f, threshold), std::vector<U8>{0, 1, 1, 1, 0, 0, 1}, DType::boolean);
    const Transform clamp[] = {{Op::clamp}};
    const auto result = engine.run(f, clamp);
    const auto* clamped = static_cast<const float*>(result.data());
    require(std::signbit(clamped[1]) && clamped[2] == data[2] && clamped[3] == 0 && clamped[5] == 1 &&
            std::isnan(clamped[6]), "clamp changed signed zero, subnormals or NaN");
    const std::vector<double> sign{std::bit_cast<double>(UINT64_C(0x7ff0000000001234)), -0.0};
    const Transform noop[] = {{Op::cast_f64}};
    exact(engine.run({sign.data(), 1, 2, 1, DType::f64}, noop), sign, DType::f64);
}

void signaling_clamp(ImageEngine& engine) {
    std::array<std::uint32_t, 10> bits{0x7f800001, 0xff810101, 0x7fc01234, 0x80000000, 0xbf800000,
                                       0x40000000, 0x3f400000, 0x00800000, 0x7f810000, 0x7f800000};
    std::array<float, 10> pixels;
    std::memcpy(pixels.data(), bits.data(), sizeof(pixels));
    bits[4] = 0;
    bits[5] = bits[9] = 0x3f800000;
    const View input{pixels.data(), 1, pixels.size(), 1, DType::f32};
    const Transform clamp[] = {{Op::clamp}};
    const Transform inverse[] = {{Op::invert}};
    const Transform shared[] = {{Op::clamp}, {Op::cast_f64}, {Op::invert}};
    const auto check = [&](const Image& out) {
        require(std::memcmp(out.data(), bits.data(), sizeof(bits)) == 0, "clamp quieted an unordered f32 operand");
    };
    check(engine.run(input, clamp));
    for (Ops other : {Ops(inverse), Ops(shared)}) {
        const Ops branches[] = {clamp, other};
        check(engine.run_horizontal(input, branches).front());
    }
}

void aliases(ImageEngine& engine) {
    std::vector<float> data{1, -0.25f, 0.5f, 2, 0.125f, 0};
    const View v{data.data(), 2, 3, 1, DType::f32};
    const Transform point[] = {{Op::cast_f32}, {Op::scale, -2}, {Op::add, 0.75}, {Op::clamp}, {Op::invert}};
    require(ImageEngine::can_run_inplace(v, point), "safe pointwise chain not eligible");
    engine.run_inplace(v, point, data.data());
    const std::vector<float> expected{1, 0, 1, 1, 0.5f, 0.25f};
    require(data == expected, "in-place arithmetic overwrote an unread pixel");
    const Transform resize[] = {{Op::invert}, {Op::cast_f64}, {Op::cast_f32}};
    const Transform stencil[] = {{Op::add, 0.1}, {Op::prewitt}};
    const Transform bad[] = {{Op::scale, 3}, {Op::greater, 0}, {Op::add, 5}};
    for (Ops rejected : {Ops(resize), Ops(stencil), Ops(bad)}) {
        require(!ImageEngine::can_run_inplace(v, rejected), "accepted changing intermediate layout or stencil");
        rejects([&] { engine.run_inplace(v, rejected, data.data()); });
    }
    rejects([&] { engine.run_into(v, point, data.data()); });
    rejects([&] { engine.run_inplace(v, point, data.data()+1); });
    rejects([&] { engine.run_into({data.data()+1, 1, 5, 1, DType::f32}, point, data.data()); });
    require(data == expected, "bad alias request made a partial write");
    std::array<void*, 1> pointers{};
    pointers[0] = pointers.data();
    Transform inverse[] = {{Op::invert}};
    Ops branches[] = {inverse};
    for (void* descriptor : {static_cast<void*>(pointers.data()), static_cast<void*>(branches), static_cast<void*>(inverse)}) {
        pointers[0] = descriptor;
        rejects([&] { engine.run_horizontal_into({data.data(), 1, 1, 1, DType::f32}, branches, pointers); });
        require(pointers[0] == descriptor, "output corrupted its own address");
    }
    std::array<U8, 5> bits{0, 2, 1, 255, 0};
    const Transform boolean[] = {{Op::greater, 0.5}, {Op::invert}};
    rejects([&] { engine.run_inplace({bits.data(), 1, 5, 1, DType::u8}, boolean, bits.data()); });
    engine.run_inplace({bits.data(), 1, 5, 1, DType::boolean}, boolean, bits.data());
    require(bits == std::array<U8, 5>{1, 0, 0, 0, 1}, "noncanonical boolean data misread");
}

void fanout(ImageEngine& engine) {
    constexpr size_t h = 67, w = 1027, n = h*w;
    std::vector<float> input(n), expected(n);
    std::vector<double> wide(n);
    std::vector<U8> mask(n);
    for (size_t i = 0; i < n; ++i) {
        input[i] = float(int(i%127)-70) / 71;
        const auto scaled = float(double(input[i])*1.00000009);
        const auto x = float(double(scaled)+0.25);
        expected[i] = std::clamp(x, 0.0f, 1.0f);
        wide[i] = 1.0 - double(x);
        mask[i] = x > 0.4;
    }
    const View v{input.data(), h, w, 1, DType::f32};
    const Transform a[] = {{Op::scale, 1.00000009}, {Op::add, 0.25}, {Op::clamp}};
    const Transform b[] = {{Op::scale, 1.00000009}, {Op::add, 0.25}, {Op::cast_f64}, {Op::invert}};
    const Transform c[] = {{Op::scale, 1.00000009}, {Op::add, 0.25}, {Op::greater, 0.4}};
    const Ops branches[] = {a, b, c, a};
    auto result = engine.run_horizontal(v, branches);
    exact(result[0], expected, DType::f32);
    exact(result[1], wide, DType::f64);
    exact(result[2], mask, DType::boolean);
    static_cast<float*>(result[0].data())[0] = -1;
    exact(result[3], expected, DType::f32);
    const auto report = engine.explain();
    require(report.find("shared-read") != std::string::npos && report.find("scratch_bytes=0") != std::string::npos,
            "pointwise fan-out materialized intermediate images");

    std::vector<float> dst(n, -1), other(n, -1);
    std::vector<double> dst_wide(n);
    std::vector<U8> dst_mask(n);
    std::array<void*, 4> outputs{dst.data(), dst_wide.data(), dst_mask.data(), dst.data()+1};
    rejects([&] { engine.run_horizontal_into(v, branches, outputs); });
    outputs.back() = input.data();
    rejects([&] { engine.run_horizontal_into(v, branches, outputs); });
    outputs.back() = reinterpret_cast<U8*>(other.data())+1;
    rejects([&] { engine.run_horizontal_into(v, branches, outputs); });
    rejects([&] { engine.run_horizontal_into(v, branches, std::span(outputs).first(3)); });
    require(std::all_of(dst.begin(), dst.end(), [](float x) { return x == -1; }), "partial publication on invalid fan-out");
    outputs.back() = other.data();
    engine.run_horizontal_into(v, branches, outputs);
    require(dst == expected && other == expected && dst_wide == wide && dst_mask == mask, "wrong direct fan-out");
}

void gradient_masks(ImageEngine& engine) {
    constexpr size_t h = 367, w = 967, n = h*w;
    std::vector<float> pixels(n), a(n), b(n);
    for (size_t i = 0; i < n; ++i) pixels[i] = float((i*53+i/29)%977)/977;
    auto smooth = gaussian(pixels.data(), h, w);
    smooth[0] = std::numeric_limits<float>::quiet_NaN();
    smooth.back() = std::numeric_limits<float>::infinity();
    gradient_into(smooth.data(), a.data(), h, w, EdgeFilter::scharr);
    gradient_into(smooth.data(), b.data(), h, w, EdgeFilter::prewitt);
    // One exact tie, one threshold that would become a tie if narrowed to f32.
    const double low = a[w*(h/2)+1], high = std::nextafter(double(b[2*w-1]), -1.0);
    const Transform left[] = {{Op::scharr}, {Op::greater, low}};
    const Transform right[] = {{Op::prewitt}, {Op::greater, high}};
    const Ops branches[] = {left, right};
    const View v{smooth.data(), h, w, 1, DType::f32};
    std::vector<U8> x(n), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = a[i] > low;
        y[i] = b[i] > high;
    }
    for (int trial = 0; trial < 7; ++trial) {
        const auto result = engine.run_horizontal(v, branches);
        exact(result[0], x, DType::boolean);
        exact(result[1], y, DType::boolean);
    }
    if (has_avx2())
        require(engine.explain().find("scratch_bytes=0") != std::string::npos,
                "sibling gradient masks materialized a floating tile");
}

template<class T>
void gaussian_mask(ImageEngine& engine, DType type) {
    constexpr size_t h = 131, w = 269, n = h*w;
    std::vector<T> input(n), edge(n);
    for (size_t i = 0; i < n; ++i) input[i] = T((i*59+i/13)%503)/503;
    const View v{input.data(), h, w, 1, type};
    std::vector<U8> expected(n);
    // Change the last vector tail between submissions. For doubles this can
    // switch the whole frame between folded and ordered Gaussian passes.
    for (T last : {T(0), std::numeric_limits<T>::max(), std::numeric_limits<T>::quiet_NaN()}) {
        input.back() = last;
        const auto smooth = gaussian(input.data(), h, w, 1.0, Border::reflect);
        gradient_into(smooth.data(), edge.data(), h, w, EdgeFilter::scharr);
        const double tie = edge[(h/2)*w+13];
        for (double threshold : {tie, std::nextafter(tie, -1.)}) {
            const Transform ops[] = {{Op::gaussian, 1.0, Border::reflect}, {Op::scharr}, {Op::greater, threshold}};
            for (size_t i = 0; i < n; ++i) expected[i] = edge[i] > threshold;
            exact(engine.run(v, ops), expected, DType::boolean);
        }
    }
    const auto report = engine.explain();
    if (has_avx2() && !ImageEngine::cuda_requested() && report.find("backend=cpu") != std::string::npos) {
        const auto pos = report.find("scratch_bytes=");
        require(pos != std::string::npos && std::stoull(report.substr(pos+14)) < n*sizeof(T)/2,
                "single Gaussian mask materialized a floating plane");
    }
}

void gaussian_mask_guards(ImageEngine& engine) {
    slimcv::detail::WorkerScope serial(1);
    constexpr size_t h = 37, w = 43, n = h*w;
    std::vector<double> data(n, 0x1.8p1023);
    const View v{data.data(), h, w, 1, DType::f64};
    Transform ops[] = {{Op::gaussian, 1.0}, {Op::sobel}, {Op::greater, -0.5}};
    std::vector<U8> mask(n, 91);
    for (auto invalid : {Transform{Op::gaussian, -1}, Transform{Op::gaussian, 1, static_cast<Border>(42)},
                         Transform{Op::gaussian, 1, Border::reflect, std::numeric_limits<double>::infinity()}}) {
        ops[0] = invalid;
        rejects([&] { engine.run_into(v, ops, mask.data()); });
    }
    require(std::all_of(mask.begin(), mask.end(), [](U8 x) { return x == 91; }),
            "invalid Gaussian published a partial mask");
#if !defined(__EMSCRIPTEN__)
    if (ImageEngine::cuda_requested()) return;
    // The ordered sums are finite and constant. Folding even one pair of
    // samples would overflow, leaving unordered differences in the gradient.
    ops[0] = {Op::gaussian, 1.0};
    std::fenv_t saved;
    require(std::fegetenv(&saved) == 0, "cannot save exception flags");
    for (int trial = 0; trial < 2; ++trial) {
        std::feclearexcept(FE_ALL_EXCEPT);
        engine.run_into(v, ops, mask.data());
        require(!std::fetestexcept(FE_INVALID | FE_OVERFLOW) &&
                std::all_of(mask.begin(), mask.end(), [](U8 x) { return x == 1; }),
                "Gaussian folded an unsafe double pair");
    }
    require(std::fesetenv(&saved) == 0, "cannot restore exception flags");
#endif
}

void rgb_mask(ImageEngine& engine) {
    constexpr size_t h = 137, w = 1031, n = h*w;
    std::vector<U8> rgb(3*n), mask(n+2, 91);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = U8(i*79+i/13);
    const View v{rgb.data(), h, w, 3, DType::u8};
    const auto gray = rgb2gray(rgb.data(), h, w);
    // Same radius with different coefficients, then same sigma at a new radius.
    for (Transform blur : {Transform{Op::gaussian, 1.0}, Transform{Op::gaussian, 0.875, Border::reflect},
                           Transform{Op::gaussian, 0.875, Border::nearest, 3}}) {
        const auto smooth = gaussian(gray.data(), h, w, blur.parameter, blur.border, blur.truncate);
        const auto edge = sobel(smooth.data(), h, w);
        const double threshold = edge[n/2];
        const Transform ops[] = {{Op::rgb2gray}, blur, {Op::sobel}, {Op::greater, threshold}};
        for (int trial = 0; trial < 5; ++trial) {
            engine.run_into(v, ops, mask.data()+1);
            require(mask.front() == 91 && mask.back() == 91, "gradient mask overran destination");
            for (size_t i = 0; i < n; ++i)
                require(mask[i+1] == (edge[i] > threshold), "Gaussian row crop changed a mask sample");
        }
    }
}

void rgb_mask_boundaries(ImageEngine& engine) {
    slimcv::detail::WorkerScope serial(1);
    const auto check = [&](size_t h, size_t w, double sigma, size_t site, Op op, EdgeFilter filter) {
        const size_t n = h*w;
        std::vector<U8> rgb(3*n), expected(n);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = U8(i*71+i/23);
        const View v{rgb.data(), h, w, 3, DType::u8};
        const auto gray = rgb2gray(rgb.data(), h, w);
        const auto smooth = gaussian(gray.data(), h, w, sigma, Border::reflect);
        std::vector<double> edge(n);
        gradient_into(smooth.data(), edge.data(), h, w, filter);
        // An exact tie and its predecessor detect rounding drift in either direction.
        for (double threshold : {edge[site], std::nextafter(edge[site], -1.0)}) {
            const Transform ops[] = {{Op::rgb2gray}, {Op::gaussian, sigma, Border::reflect}, {op}, {Op::greater, threshold}};
            for (size_t i = 0; i < n; ++i) expected[i] = edge[i] > threshold;
            exact(engine.run(v, ops), expected, DType::boolean);
        }
    };
    check(73, 53, 4.0, 73*53-1, Op::prewitt, EdgeFilter::prewitt); // reflected corner at the end of the ring
    check(81, 89, 0.75, 9*89-2, Op::scharr, EdgeFilter::scharr); // ring rotation, horizontal tail
    check(37, 1931, 1.0, 18*1931+17, Op::sobel, EdgeFilter::sobel); // wide vector interior
    const auto report = engine.explain();
    if (has_avx2() && report.find("backend=cpu") != std::string::npos) {
        const auto pos = report.find("scratch_bytes=");
        require(pos != std::string::npos && std::stoull(report.substr(pos+14)) < 37*1931*sizeof(double)/2,
                "serial RGB mask materialized a full plane");
    }
    // Too wide for a row ring; the column-tiled fallback also needs repeated reflection.
    check(3, 36001, 1.25, 36001+17999, Op::scharr, EdgeFilter::scharr);
}

void mixed_tiles(ImageEngine& engine) {
    constexpr size_t h = 3, w = 32779, n = h*w;
    std::vector<U8> input(n), inverse(n);
    for (size_t i = 0; i < n; ++i) input[i] = U8((i*71 + i/23) % 256);
    const View v{input.data(), h, w, 1, DType::u8};
    const Transform a[] = {{Op::prewitt}, {Op::cast_f32}, {Op::add, -0.01}};
    const Transform b[] = {{Op::scharr}, {Op::gaussian, 0.85, Border::reflect}, {Op::invert}};
    const Transform c[] = {{Op::invert}};
    const Ops branches[] = {a, b, c, {}};
    std::vector<double> edges(n), blurred(n);
    gradient_into(input.data(), edges.data(), h, w, EdgeFilter::prewitt);
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i) expected[i] = float(double(float(edges[i])) - 0.01);
    gradient_into(input.data(), edges.data(), h, w, EdgeFilter::scharr);
    gaussian_into(edges.data(), blurred.data(), h, w, 0.85, Border::reflect);
    invert_into(blurred.data(), edges.data(), h, w);
    invert_into(input.data(), inverse.data(), h, w);
    for (int trial = 0; trial < 9; ++trial) {
        const auto results = engine.run_horizontal(v, branches);
        exact(results[0], expected, DType::f32);
        exact(results[1], edges, DType::f64);
        exact(results[2], inverse, DType::u8);
        exact(results[3], input, DType::u8);
    }
}

#ifdef _OPENMP
void serial_challenger(ImageEngine& engine) {
    if (ImageEngine::cuda_requested()) return;
    set_tuning_path("");
    // Enough input and output for at least four tiles even at the largest
    // cache target. Keep both addresses fixed across the cold trial round.
    constexpr size_t h = 513, w = 1025, n = h*w;
    std::vector<double> pixels(n), out(n);
    const View v{pixels.data(), h, w, 1, DType::f64};
    const Transform ops[] = {{Op::scale, 2}, {Op::add, 0.5}};
    bool serial = false, parallel = false;
    for (int trial = 0; trial < 8; ++trial) {
        std::fill(pixels.begin(), pixels.end(), double(trial));
        engine.run_into(v, ops, out.data());
        require(std::all_of(out.begin(), out.end(), [=](double x) { return x == 2*trial + 0.5; }),
                "pointwise worker trial changed the result");
        const auto report = engine.explain();
        const int team = native_test::image_team(report);
        serial |= team == 1 && report.find(" tiles=1 ") != std::string::npos;
        parallel |= team == native_test::available_workers(4);
    }
    require(serial && parallel, "worker trials missed the serial span or full team");
}

void inplace_team_limits() {
    constexpr size_t n = 3*8192 + 7;
    std::vector<float> input(n, 0);
    const View v{input.data(), 1, n, 1, DType::f32};
    const Transform increment[]{{Op::add, 1}};
    ImageEngine engine;
    const int limit = native_test::available_workers(3);
    bool full = false;
    for (int trial = 1; trial <= 12; ++trial) {
        engine.run_inplace(v, increment, input.data());
        require(std::all_of(input.begin(), input.end(), [=](float x) { return x == trial; }),
                "worker tuning skipped or replayed an in-place pixel");
        const auto report = engine.explain();
        const auto team = native_test::image_team(report);
        require(team <= limit && report.find("backend=cpu") != std::string::npos,
                "worker trial exceeded useful grains or sent an alias to CUDA");
        if (limit == 1)
            require(report.find(" candidates=1 ") != std::string::npos, "unavailable teams entered tuning");
        full |= team == limit;
    }
    if (resource::standard_fp() && !ImageEngine::cuda_requested())
        require(full, "full useful team was not tried");
}

void strided_worker_ranges() {
    // A worker cut inside a row, a reversed pitch, singleton and padded
    // plane all use different advances. No skipped input belongs to the span.
    constexpr size_t d = 3, h = 5, w = 2461, pitch = 2*w+3, plane = (h+1)*pitch, n = d*h*w;
    std::vector<float> storage(d*plane, -99.f), expected(n), out(n+2, 91.f);
    auto* first = storage.data() + (h-1)*pitch;
    for (size_t i = 0; i < n; ++i) {
        const auto value = float(i%127)/128;
        storage[i/(h*w)*plane + (h-1-i/w%h)*pitch + 2*(i%w)] = value;
        expected[i] = 1.f - std::clamp(value*1.5f - 0.25f, 0.f, 1.f);
    }
    const size_t shape[]{d, h, 1, w};
    constexpr std::ptrdiff_t bytes = sizeof(float);
    const std::ptrdiff_t strides[]{std::ptrdiff_t(plane)*bytes, -std::ptrdiff_t(pitch)*bytes,
                                    std::numeric_limits<std::ptrdiff_t>::min(), 2*bytes};
    const Transform ops[]{{Op::scale, 1.5}, {Op::add, -0.25}, {Op::clamp}, {Op::invert}};
    const auto view = View::from_shape(first, shape, DType::f32);
    ImageEngine engine;
    bool parallel = false;
    for (int trial = 0; trial < 12; ++trial) {
        std::fill(out.begin()+1, out.end()-1, 91.f);
        DenseUnary::run_strided(engine, view, ops, strides, out.data()+1);
        require(out.front() == 91 && out.back() == 91 && std::equal(expected.begin(), expected.end(), out.begin()+1),
                "strided team lost a partial row, crossed a pitch gap or overran the output");
        const int team = native_test::image_team(engine.explain());
        require(team <= native_test::available_workers(4), "strided traversal exceeded the available team");
        parallel |= team > 1;
    }
    if (native_test::available_workers(4) > 1 && !ImageEngine::cuda_requested() && resource::standard_fp())
        require(parallel, "strided row traversal skipped its parallel trials");
}

void gaussian_band_teams() {
    if (!has_avx2() || !resource::standard_fp() || ImageEngine::cuda_requested()) return;
    // Odd row counts and reflected borders exercise both internal team cuts
    // and the true image edges, including a replay caused by the last strip.
    constexpr size_t h = 255, w = 263, n = h*w;
    std::vector<float> pixels(n), out(n+2, 91.f);
    for (size_t i = 0; i < n; ++i) pixels[i] = float((i*59+i/13)%503)/503;
    const View v{pixels.data(), h, w, 1, DType::f32};
    const Transform blur[] = {{Op::gaussian, 1., Border::reflect}};
    const auto last = pixels.back();
    const auto expected = gaussian(pixels.data(), h, w, 1., Border::reflect);
    pixels.back() = std::bit_cast<float>(UINT32_C(0x7fc12345));
    const auto special = gaussian(pixels.data(), h, w, 1., Border::reflect);
    pixels.back() = last;
    ImageEngine engine;
    const auto serial = [&](View input, Transform op) {
        engine.run_into(input, {&op, 1}, out.data()+1);
        const auto report = engine.explain();
        require(report.find(" workers=1 ") != std::string::npos && report.find(" candidates=1 ") != std::string::npos,
                "insufficient Gaussian work or serial scope admitted a team");
    };
    serial({pixels.data(), h/3, w, 1, DType::f32}, blur[0]);
    serial(v, {Op::gaussian, 0.25});
    int previous_cap = 1;
    for (int request : {2, 4}) {
        const int cap = native_test::available_workers(request);
        if (cap == 1) serial(v, blur[0]);
        if (cap <= previous_cap) continue;
        previous_cap = cap;
        set_tuning_path("");
        const auto empty = export_tuning();
        slimcv::detail::WorkerScope scope(request);
        bool pair = false, full = false;
        for (int trial = 0; trial < 16 && export_tuning() == empty; ++trial) {
            pixels.back() = trial == 2 ? std::bit_cast<float>(UINT32_C(0x7fc12345)) : last;
            engine.run_into(v, blur, out.data()+1);
            const auto& ref = trial == 2 ? special : expected;
            require(out.front() == 91.f && out.back() == 91.f && !std::memcmp(out.data()+1, ref.data(), n*sizeof(float)),
                    "Gaussian worker trial changed a sample or overran the destination");
            const auto report = engine.explain();
            const int team = native_test::image_team(report);
            require(team <= cap && (trial || team == 1), "Gaussian opener or worker cap ignored");
            pair |= team == 2;
            full |= team == cap;
            if (trial == 1) {
                slimcv::detail::WorkerScope one(1);
                serial(v, blur[0]);
            }
        }
        require(pair && full && export_tuning() != empty, "Gaussian plans did not measure the available teams");
        ImageEngine fresh;
        fresh.run_into(v, blur, out.data()+1);
        require(fresh.explain().find(" workers=1 ") != std::string::npos, "saved hint forked a one-off Gaussian");
    }
}

void gaussian_worker_seams() {
    if (ImageEngine::cuda_requested()) return;
    const int dynamic = omp_get_dynamic();
    slimcv::detail::WorkerScope scope(3);
    const auto check = [](size_t h, size_t w, Border border, bool special) {
        const auto n = h*w;
        std::vector<float> input(n), out(n+2, 91.f);
        for (size_t i = 0; i < n; ++i) input[i] = float((i*53+i/29)%977)/977;
        if (special) input[n-w-2] = std::bit_cast<float>(UINT32_C(0xffc12345));
        // Overlap forces a complete vertical pass, independent of band seams.
        auto expected = input;
        {
            slimcv::detail::WorkerScope serial(1);
            gaussian_into(expected.data(), expected.data(), h, w, 1., border, 4.);
        }
        const Transform blur[] = {{Op::gaussian, 1., border}};
        ImageEngine engine;
        engine.run_into({input.data(), h, w, 1, DType::f32}, blur, out.data()+1);
        require(out.front() == 91.f && out.back() == 91.f && !std::memcmp(out.data()+1, expected.data(), n*sizeof(float)),
                "Gaussian worker cut lost a row, changed a sample or overran the output");
        require(native_test::image_team(engine.explain()) <= native_test::available_workers(3),
                "Gaussian exceeded its scoped team");
    };
    omp_set_dynamic(0);
    check(773, 1031, Border::reflect, false); // uneven waves and an odd final row
    check(13, 20173, Border::nearest, false); // fewer usable rows than halo rows per owner
    omp_set_dynamic(1);
    check(775, 521, Border::nearest, false);
    check(779, 523, Border::reflect, true); // late replay, possibly with a different team
    omp_set_dynamic(dynamic);
}

void worker_rounding(ImageEngine& engine) {
    const int limit = get_num_threads(), dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    set_num_threads(2);
    constexpr size_t h = 512, w = 1024, n = h*w;
    std::vector<double> ones(n, 1), samples(n), expected(n);
    for (size_t i = 0; i < n; ++i) samples[i] = double(i%157)/158;
    {
        slimcv::detail::WorkerScope serial(1);
        gradient_into(samples.data(), expected.data(), h, w, EdgeFilter::scharr);
    }
    const Transform threshold[] = {{Op::add, 0x1.8p-53}, {Op::greater, 1}};
    const Transform gradient[] = {{Op::scharr}};
    std::fenv_t worker{};
    bool saved = false;
    for (int trial = 0; trial < 6; ++trial) {
        #pragma omp parallel num_threads(2)
        {
            if (omp_get_thread_num() == 1) {
                if (!saved) saved = std::fegetenv(&worker) == 0;
                if (saved) std::fesetround(FE_DOWNWARD);
            }
        }
        if (trial % 2 == 0) {
            const auto mask = engine.run({ones.data(), h, w, 1, DType::f64}, threshold);
            const auto* first = static_cast<const U8*>(mask.data());
            require(std::all_of(first, first+n, [](U8 x) { return x == 1; }), "stale tile worker rounding mode");
        } else {
            exact(engine.run({samples.data(), h, w, 1, DType::f64}, gradient), expected, DType::f64);
        }
    }
    #pragma omp parallel num_threads(2)
    {
        if (omp_get_thread_num() == 1 && saved) std::fesetenv(&worker);
    }
    set_num_threads(limit);
    omp_set_dynamic(dynamic);
}
#endif

void automatic_crossover() {
#ifdef _MSC_VER
    char mode[16];
    size_t length = 0;
    if (getenv_s(&length, mode, sizeof(mode), "SLIMCV_PIPELINE_BACKEND") ||
        (length > 1 && std::strcmp(mode, "auto"))) return;
#else
    const char* mode = std::getenv("SLIMCV_PIPELINE_BACKEND");
    if (mode && *mode && std::strcmp(mode, "auto")) return;
#endif
    ImageEngine engine;
    constexpr size_t side = 1024, n = side*side;
    std::vector<float> pixels(n, 0.125f), out(n);
    std::vector<U8> bytes(n, 7), inverse(n);
    const Transform contrast[] = {{Op::scale, 2}, {Op::add, 0.25}, {Op::clamp}};
    const Transform invert[] = {{Op::invert}};
    const auto cpu_only = [&] {
        const auto report = engine.explain();
        return report.find("backend=cpu") != std::string::npos && report.find("candidates=1 ") != std::string::npos;
    };
    for (int i = 0; i < 7; ++i) {
        engine.run_into({pixels.data(), side, side, 1, DType::f32}, contrast, out.data());
        require(cpu_only() && out.front() == 0.5f && out.back() == 0.5f, "contrast paid for a device trial");
        engine.run_into({bytes.data(), side, side, 1, DType::u8}, invert, inverse.data());
        require(cpu_only() && inverse.front() == 248 && inverse.back() == 248, "byte stream paid for a device trial");
    }

    // A wide stencil on a much smaller image easily amortizes the same
    // launch and link budget. Alternate destinations across warm submissions.
    constexpr size_t h = 256, w = 257;
    for (size_t i = 0; i < h*w; ++i) pixels[i] = float(i%719)/720;
    const View input{pixels.data(), h, w, 1, DType::f32};
    const Transform blur[] = {{Op::gaussian, 16.0}};
    const auto expected = gaussian(pixels.data(), h, w, 16.0);
    bool saw_cuda = false;
    for (int i = 0; i < 7; ++i) {
        auto* dst = out.data() + (i%2)*4;
        engine.run_into(input, blur, dst);
        if (!i) require(cpu_only(), "cold stencil considered CUDA before measuring CPU work");
        saw_cuda |= engine.explain().find("backend=cuda") != std::string::npos;
        require(std::memcmp(dst, expected.data(), expected.size()*sizeof(float)) == 0,
                "device comparison changed Gaussian samples");
    }
    require(saw_cuda || !backend::gpu_supports(input, blur), "warm sub-megapixel stencil never tried CUDA");
    if (!saw_cuda) return;
    // A transient rejection during training must neither publish a canonical
    // NaN nor poison the device choice for later finite submissions.
    const auto first = pixels.front();
    pixels.front() = std::bit_cast<float>(UINT32_C(0x7fc12345));
    const auto exceptional = gaussian(pixels.data(), h, w, 16.0);
    engine.run_into(input, blur, out.data());
    require(engine.explain().find("cuda fallback") != std::string::npos &&
            !std::memcmp(out.data(), exceptional.data(), h*w*sizeof(float)), "CUDA rejection lost the CPU payload");
    pixels.front() = first;
    bool recovered = false;
    for (int trial = 0; trial < 6; ++trial) {
        engine.run_into(input, blur, out.data());
        recovered |= engine.explain().find("backend=cuda") != std::string::npos;
        require(!std::memcmp(out.data(), expected.data(), h*w*sizeof(float)), "stale automatic device output");
    }
    require(recovered, "a transient CUDA rejection retired the device");
}

void switched_store() {
    if (ImageEngine::cuda_requested()) return;
    set_tuning_path("");
    const auto empty = export_tuning();
    ImageEngine engine;
    std::vector<double> data(256*256, 0.25);
    const View v{data.data(), 256, 256, 1, DType::f64};
    const Transform ops[] = {{Op::invert}, {Op::sobel}, {Op::invert}};
    for (int trial = 0; trial < 12; ++trial) engine.run(v, ops);
    require(export_tuning() != empty, "trained CPU image choice missing");
    set_tuning_path("");
    require(export_tuning() == empty, "new tuning store not empty");
    engine.run(v, ops);
    require(export_tuning() != empty, "cached image winner not published to the new store");
}

void pressured_tiles(ImageEngine& engine) {
    constexpr size_t h = 513, w = 1024, n = h*w;
    std::vector<double> input(n), inverse(n), edges(n);
    for (size_t i = 0; i < n; ++i) input[i] = double(i%719)/720;
    invert_into(input.data(), inverse.data(), h, w);
    gradient_into(inverse.data(), edges.data(), h, w, EdgeFilter::prewitt);
    invert_into(edges.data(), inverse.data(), h, w);
    const Transform ops[] = {{Op::invert}, {Op::prewitt}, {Op::invert}};
    exact(engine.run({input.data(), h, w, 1, DType::f64}, ops), inverse, DType::f64);
    const auto report = engine.explain();
    if (report.find("backend=cuda") == std::string::npos) {
        const auto pos = report.find("scratch_bytes=");
        require(report.find("recompute=halo") != std::string::npos && pos != std::string::npos &&
                std::stoull(report.substr(pos+14)) < n*sizeof(double), "large chain materialized a full frame");
    }
}

void promoted_guard(ImageEngine& engine) {
    constexpr size_t h = 113, w = 1023, n = h*w;
    std::vector<float> input(n);
    std::vector<double> reference(n);
    for (size_t i = 0; i < n; ++i) input[i] = float(i%167)/168;
    const Transform ops[] = {{Op::cast_f64}, {Op::scale, 1.5}, {Op::gaussian, 1.25, Border::reflect}};
    for (float unusual : {0.125f, std::numeric_limits<float>::infinity()}) {
        input.back() = unusual;
        for (size_t i = 0; i < n; ++i) reference[i] = double(input[i])*1.5;
        exact(engine.run({input.data(), h, w, 1, DType::f32}, ops),
              gaussian(reference.data(), h, w, 1.25, Border::reflect), DType::f64);
    }
}
} // namespace

int main() {
    ownership_and_layout();
    ImageEngine engine;
    arithmetic(engine);
    signaling_clamp(engine);
    aliases(engine);
#ifdef _OPENMP
    set_num_threads(4);
    serial_challenger(engine);
    inplace_team_limits();
    strided_worker_ranges();
    gaussian_band_teams();
    gaussian_worker_seams();
    worker_rounding(engine);
#endif
    fanout(engine);
    gradient_masks(engine);
    gaussian_mask<float>(engine, DType::f32);
    gaussian_mask<double>(engine, DType::f64);
    gaussian_mask_guards(engine);
    rgb_mask(engine);
    rgb_mask_boundaries(engine);
    mixed_tiles(engine);
    {
        slimcv::detail::WorkerScope serial(1);
        automatic_crossover();
        promoted_guard(engine);
        pressured_tiles(engine);
        switched_store();
    }
    set_num_threads(1);
}
