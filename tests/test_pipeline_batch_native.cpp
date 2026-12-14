#include "slimcv/pipeline.hpp"
#include "slimcv/pipeline_batch.hpp"
#include "slimcv/pipeline_cost.hpp"
#include "slimcv/worker_scope.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace slimcv::pipeline;
using slimcv::detail::WorkerScope;
using U8 = std::uint8_t;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> std::string rejected(F f) {
    try { f(); } catch (const std::invalid_argument& e) { return e.what(); }
    throw std::runtime_error("accepted an invalid image batch");
}

template<class T, std::size_t N>
void exact(const Image& image, DType type, const std::array<T, N>& expected) {
    const auto v = image.view();
    require(v.dtype == type && v.channels == 1 && v.height == 1 && v.width == N,
            "branch result has the wrong layout");
    require(std::memcmp(v.data, expected.data(), N * sizeof(T)) == 0, "branch result is out of order or incorrect");
}

ImageBatch interleaved() {
    ImageEngine engine;
    ImageBatch batch;
    Transform invert[] = {{Op::invert}};
    const Transform arithmetic[] = {{Op::scale, 2}, {Op::add, -0.5}, {Op::clamp}};
    const Transform mask[] = {{Op::greater, 127}};
    const Transform widen[] = {{Op::cast_f64}};
    batch.append(1, invert, engine);
    batch.append(0, arithmetic, engine);
    batch.append(1, mask, engine);
    batch.append(0, widen, engine);
    batch.append(1, invert, engine);
    invert[0] = {Op::rgb2gray};
    return batch;
}

using Shape = std::span<const std::size_t>;

void layout(View v, Shape shape, DType type) {
    require(v.channels == 1 && v.dtype == type && v.rank() == shape.size() &&
            std::equal(shape.begin(), shape.end(), v.shape().begin()), "lost the spatial axes of a result");
}

void graph_slot_shapes() {
    Pipeline<Image> graph;
    const auto x = graph.input(), y = graph.input();
    const auto temp = graph.transform(x, {Op::invert});
    const auto scaled = graph.transform(y, {Op::scale, 2});
    const auto mask = graph.transform(temp, {Op::greater, 0.5});
    const auto shifted = graph.transform(scaled, {Op::add, 0.25});
    const auto result = graph.transform(shifted, {Op::invert});
    // Only temp dies in the second batch. Its slot is reused for result,
    // whose shape comes from y, not x, despite matching flattened extents.
    const auto plan = graph.compile({mask, scaled, shifted, result});
    std::array<float, 24> pixels{};
    for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<float>(i) / 32;
    const auto check = [&](Shape a, Shape b) {
        const std::array inputs{Image(View::from_shape(pixels.data(), a, DType::f32)),
                                Image(View::from_shape(pixels.data(), b, DType::f32))};
        const auto outputs = plan.run(inputs);
        layout(outputs[0].view(), a, DType::boolean);
        for (std::size_t i = 1; i < outputs.size(); ++i) layout(outputs[i].view(), b, DType::f32);
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            require(static_cast<const U8*>(outputs[0].data())[i] == (1 - pixels[i] > 0.5f) &&
                    static_cast<const float*>(outputs[3].data())[i] == 1 - (pixels[i] * 2 + 0.25f),
                    "recycled storage mixed independent inputs");
        }
    };
    const std::size_t line[]{24}, row[]{1, 24}, plane[]{6, 4}, a[]{2, 3, 4}, b[]{3, 2, 4}, c[]{2, 1, 3, 4};
    check(a, b);
    check(plane, c);
    check(c, a);
    check(row, line);
    check(line, row);
    check(b, b);
}

void array_adapter_channels(ChainPolicy policy) {
    using Ops = std::span<const Transform>;
    const auto interpret = [](const Image& input, Ops ops) {
        return !ops.empty() && ops.front().op == Op::rgb2gray ? as_rgb(input.view()) : input.view();
    };
    Pipeline<Image> graph([&](const Image& input, Ops ops, ImageEngine& engine) {
        return engine.run(interpret(input, ops), ops);
    }, policy, [&](auto sources, const ImageBatch& batch) {
        std::vector<View> views(sources.size());
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto k = batch.source_index(i);
            if (!views[k].data) views[k] = interpret(*sources[k], batch.ops(i));
        }
        return batch.run(views);
    });
    const auto x = graph.input();
    const auto invert = graph.transform(x, {Op::invert});
    const auto gray = graph.transform(x, {Op::rgb2gray});
    const auto shifted = graph.transform(x, {Op::add, 0.25});
    const auto nested = graph.transform(invert, {Op::rgb2gray});
    const auto sibling = graph.transform(invert, {Op::add, 0.5});
    const auto second = graph.transform(gray, {Op::rgb2gray});
    const auto post = graph.transform(gray, {Op::invert});
    const auto other = graph.transform(gray, {Op::scale, 2});

    std::array<float, 18> data{}, inverse{};
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(i) / 32;
        inverse[i] = 1 - data[i];
    }
    const std::size_t volume[]{2, 3, 3}, plane[]{2, 3}, line[]{2};
    const auto input = View::from_shape(data.data(), volume, DType::f32);
    const auto rgb = View::from_shape(data.data(), plane, DType::f32, 3);
    const std::array inputs{Image(input)};
    const Transform convert[] = {{Op::rgb2gray}};
    ImageEngine engine;
    const auto expected = engine.run(rgb, convert);
    const auto inverted = engine.run(View::from_shape(inverse.data(), plane, DType::f32, 3), convert);
    const auto twice = engine.run(View::from_shape(expected.data(), line, DType::f32, 3), convert);

    const auto mixed = graph.compile({invert, gray, shifted}).run(inputs);
    layout(mixed[0].view(), volume, DType::f32);
    layout(mixed[1].view(), plane, DType::f32);
    layout(mixed[2].view(), volume, DType::f32);
    require(std::memcmp(mixed[0].data(), inverse.data(), sizeof(inverse)) == 0 &&
            std::memcmp(mixed[1].data(), expected.data(), 6 * sizeof(float)) == 0,
            "spatial and RGB consumers shared an incompatible input layout");

    const auto fork = graph.compile({nested, sibling}).run(inputs);
    layout(fork[0].view(), plane, DType::f32);
    layout(fork[1].view(), volume, DType::f32);
    require(std::memcmp(fork[0].data(), inverted.data(), 6 * sizeof(float)) == 0 &&
            static_cast<const float*>(fork[1].data())[17] == inverse[17] + 0.5f,
            "a prefix crossed an RGB layout boundary");
    const auto prefix = graph.compile({post, other}).run(inputs);
    for (const auto& image : prefix) layout(image.view(), plane, DType::f32);
    require(*static_cast<const float*>(prefix[1].data()) == 2 * *static_cast<const float*>(expected.data()),
            "RGB prefix interpreted by a spatial tail");

    const auto linear = graph.compile({nested});
    const auto repeated = graph.compile({second});
    const auto converted = repeated.run(inputs);
    layout(converted.front().view(), line, DType::f32);
    require(std::memcmp(converted.front().data(), twice.data(), 2 * sizeof(float)) == 0,
            "consecutive color conversions did not drop one axis each");
    require(linear.image_chain().empty(), "a partial path escaped as a complete image chain");
    layout(linear.image_output_spec(input), plane, DType::f32);
    layout(repeated.image_output_spec(rgb), line, DType::f32);
    std::array<float, 6> dst{};
    linear.run_image_into(input, dst.data());
    require(std::memcmp(dst.data(), inverted.data(), sizeof(dst)) == 0, "direct path skipped a region");
    repeated.run_image_into(rgb, dst.data());
    require(std::memcmp(dst.data(), twice.data(), 2 * sizeof(float)) == 0, "direct path lost a color axis");
    const auto original = data;
    rejected([&] { linear.run_image_into(input, data.data() + 1); });
    require(data == original, "materialized color conversion clobbered the original source");
    rejected([&] { linear.run_image_into(input, const_cast<Transform*>(linear.image_input_ops().data())); });
    const auto untouched = dst;
    const std::size_t invalid[]{3, 3, 2};
    rejected([&] { linear.run_image_into(View::from_shape(data.data(), invalid, DType::f32), dst.data()); });
    require(dst == untouched, "invalid intermediate channel axis published a partial result");
}

void typed_channels() {
    Pipeline<Image> graph;
    const auto x = graph.input();
    const auto plain = graph.transform(x, {Op::invert});
    const auto gray = graph.transform(x, {Op::rgb2gray});
    const auto nested = graph.transform(plain, {Op::rgb2gray});
    const auto both = graph.compile({plain, gray});
    std::array<float, 18> data{};
    const std::size_t volume[]{2, 3, 3}, plane[]{2, 3};
    const std::array spatial{Image(View::from_shape(data.data(), volume, DType::f32))};
    const std::array color{Image(View::from_shape(data.data(), plane, DType::f32, 3))};
    rejected([&] { both.run(spatial); });
    rejected([&] { both.run(color); });
    rejected([&] { graph.compile({nested}).run(spatial); });
}

void ownership_and_order() {
    std::array<U8, 4> bytes{0, 127, 128, 255};
    const std::array<float, 3> floats{0.125f, 0.25f, 0.75f};
    const View inputs[] = {{floats.data(), 1, 3, 1, DType::f32}, {bytes.data(), 1, 4, 1, DType::u8}};
    auto extended = interleaved();
    auto copy = extended;
    ImageEngine engine;
    extended.append(0, {}, engine);
    const auto batch = std::move(copy);
    auto result = batch.run(inputs);
    const std::array<U8, 4> inverted{255, 128, 127, 0}, mask{0, 0, 1, 1};
    const std::array<float, 3> scaled{0, 0, 1};
    const std::array<double, 3> widened{0.125, 0.25, 0.75};
    require(result.size() == 5, "extending a plan changed its snapshot");
    exact(result[0], DType::u8, inverted);
    exact(result[1], DType::f32, scaled);
    exact(result[2], DType::boolean, mask);
    exact(result[3], DType::f64, widened);
    exact(result[4], DType::u8, inverted);
    *static_cast<U8*>(result[0].data()) = 42;
    exact(result[4], DType::u8, inverted);
    require(bytes[0] == 0, "result aliased a source");

    std::array<U8, 4> a{}, c{}, e{};
    std::array<float, 3> b{}, f{};
    std::array<double, 3> d{};
    void* outputs[] = {a.data(), b.data(), c.data(), d.data(), e.data(), f.data()};
    extended.run_into(inputs, outputs);
    require(a == inverted && b == scaled && c == mask && d == widened && e == inverted && f == floats,
            "interleaved direct writes targeted the wrong buffers");
    bytes[0] = 255;
    auto next = batch.run(inputs);
    require(*static_cast<U8*>(next[0].data()) == 0, "batch retained input pixels");
    exact(result[4], DType::u8, inverted);
}

void input_and_output_guards() {
    ImageEngine engine;
    ImageBatch batch;
    require(batch.run({}).empty(), "empty batch produced output");
    const Transform invert[] = {{Op::invert}};
    const Transform threshold[] = {{Op::greater, 2}};
    batch.append(0, invert, engine);
    batch.append(1, {}, engine);
    batch.append(0, threshold, engine);
    std::array<U8, 8> src{1, 2, 3, 4, 5, 6, 7, 8};
    const auto original = src;
    const View inputs[] = {{src.data(), 1, 4, 1, DType::u8}, {src.data() + 2, 1, 4, 1, DType::u8}};
    std::array<U8, 12> dst{};
    dst.fill(77);
    const auto untouched = dst;
    auto* p = dst.data();
    void* cross_input[] = {src.data() + 4, p + 4, p + 8};
    void* cross_output[] = {p, p + 3, p + 8};
    void* missing[] = {p, p + 4, nullptr};
    void* valid[] = {p, p + 4, p + 8};
    rejected([&] { batch.run_into(inputs, cross_input); });
    rejected([&] { batch.run_into(inputs, cross_output); });
    rejected([&] { batch.run_into(inputs, missing); });
    rejected([&] { batch.run_into(inputs, {valid, 2}); });
    rejected([&] { batch.run_into({inputs, 1}, valid); });
    require(src == original && dst == untouched, "a rejected batch wrote a partial result");
    batch.run_into(inputs, valid);
    require(dst == std::array<U8, 12>{254, 253, 252, 251, 3, 4, 5, 6, 0, 0, 1, 1},
            "overlapping read-only sources were not independent");

    // The later error belongs to the first source. Regrouping A,B,A into
    // A,A,B must not let that error hide B's earlier failure.
    ImageBatch errors;
    const Transform first_bad[] = {{Op::scale, 2}};
    const Transform later_bad[] = {{Op::rgb2gray}};
    errors.append(0, invert, engine);
    errors.append(1, first_bad, engine);
    errors.append(0, later_bad, engine);
    const auto first = rejected([&] { ImageEngine::output_spec(inputs[1], first_bad); });
    require(rejected([&] { errors.run(inputs); }) == first, "regrouping changed exception order");
    dst = untouched;
    require(rejected([&] { errors.run_into(inputs, valid); }) == first && dst == untouched,
            "direct validation published results before a failing sibling");
}

void descriptor_aliases() {
    ImageBatch batch;
    ImageEngine engine;
    U8 pixel = 42, intended = 0, redirected = 0;
    void* address = &redirected;
    std::array<U8, sizeof(void*)> payload{};
    std::memcpy(payload.data(), &address, sizeof(address));
    View inputs[] = {{payload.data(), 1, payload.size(), 1, DType::u8}, {&pixel, 1, 1, 1, DType::u8}};
    void* outputs[] = {&inputs[1].width, &intended};
    batch.append(0, {}, engine);
    rejected([&] { batch.run_into(inputs, {outputs, 1}); });
    require(inputs[1].width == 1, "a single output overwrote an input descriptor");

    // An unchecked identity copy here would redirect the next branch's
    // destination to a different, otherwise valid buffer.
    batch.append(1, {}, engine);
    outputs[0] = &outputs[1];
    rejected([&] { batch.run_into(inputs, outputs); });
    require(outputs[1] == &intended && intended == 0 && redirected == 0,
            "a branch rewrote a later output pointer");
}

void common_prefix() {
    ImageEngine engine;
    std::array<float, 6> data{0, 0.125f, 0.25f, 0.5f, 0.75f, 1};
    const std::size_t plane[]{2, 3}, line[]{6}, volume[]{2, 1, 3}, grid[]{2, 1, 1, 3};
    const Transform left[] = {{Op::sobel}};
    const Transform right[] = {{Op::invert}};
    for (const auto prefix : {Transform{Op::scale, 2}, Transform{Op::prewitt}}) {
        ImageBatch batch;
        batch.set_prefix({&prefix, 1}, engine);
        rejected([&] { batch.append(1, left, engine); });
        batch.append(0, left, engine);
        batch.append(0, right, engine);
        for (Shape shape : {Shape{plane}, Shape{line}, Shape{volume}, Shape{grid}}) {
            const auto input = View::from_shape(data.data(), shape, DType::f32);
            ImageEngine reference;
            const auto common = reference.run(input, {&prefix, 1});
            const auto expected_left = reference.run(common.view(), left);
            const auto expected_right = reference.run(common.view(), right);
            const auto results = batch.run({&input, 1});
            layout(results[0].view(), shape, DType::f32);
            layout(results[1].view(), shape, DType::f32);
            require(std::memcmp(results[0].data(), expected_left.data(), sizeof(data)) == 0 &&
                    std::memcmp(results[1].data(), expected_right.data(), sizeof(data)) == 0,
                    "prefix scheduling changed a stencil or pointwise result");
            std::array<float, 6> a{}, b{};
            const auto original = data;
            void* alias[] = {data.data(), b.data()};
            rejected([&] { batch.run_into({&input, 1}, alias); });
            require(original == data, "materializing a prefix allowed writes to the original input");
            void* targets[] = {a.data(), b.data()};
            batch.run_into({&input, 1}, targets);
            require(std::memcmp(a.data(), expected_left.data(), sizeof(a)) == 0 &&
                    std::memcmp(b.data(), expected_right.data(), sizeof(b)) == 0,
                    "direct output applied a common prefix twice or skipped it");
        }
    }
}

void gaussian_masks(std::size_t h, std::size_t w, Transform blur) {
    const auto n = h*w;
    std::vector<float> data(n), a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = float((i*47+i/17)%661)/661;
    if (w > 32) {
        data[0] = -0.0f;
        data[w-1] = std::numeric_limits<float>::quiet_NaN();
        data.back() = std::numeric_limits<float>::infinity();
    }
    const auto smooth = slimcv::gaussian(data.data(), h, w, blur.parameter, blur.border, blur.truncate);
    slimcv::gradient_into(smooth.data(), a.data(), h, w, slimcv::EdgeFilter::scharr);
    slimcv::gradient_into(smooth.data(), b.data(), h, w, slimcv::EdgeFilter::prewitt);
    const double low = a[(h/2)*w+1], high = std::nextafter(double(b[(h/2+1)*w-1]), -1.0);
    const Transform left[] = {{Op::scharr}, {Op::greater, low}};
    const Transform right[] = {{Op::prewitt}, {Op::greater, high}};
    ImageEngine prefix, masks;
    ImageBatch batch;
    batch.set_prefix({&blur, 1}, prefix);
    batch.append(0, left, masks);
    batch.append(0, right, masks);
    const View inputs[] = {{data.data(), h, w, 1, DType::f32}};
    std::vector<U8> x(n+2, 91), y(n+2, 91);
    void* alias[] = {x.data()+1, x.data()+2};
    rejected([&] { batch.run_into(inputs, alias); });
    alias[1] = data.data()+1;
    rejected([&] { batch.run_into(inputs, alias); });
    require(std::all_of(x.begin(), x.end(), [](U8 pixel) { return pixel == 91; }),
            "invalid Gaussian fan-out published a sibling");
    void* outputs[] = {x.data()+1, y.data()+1};
    const auto check = [&](const void* first, const void* second) {
        for (std::size_t i = 0; i < n; ++i)
            require(static_cast<const U8*>(first)[i] == (a[i] > low) &&
                    static_cast<const U8*>(second)[i] == (b[i] > high),
                    "Gaussian fork changed a rounded sample, border or threshold");
    };
    for (int trial = 0; trial < 5; ++trial) {
        batch.run_into(inputs, outputs);
        check(outputs[0], outputs[1]);
    }
    require(x.front() == 91 && x.back() == 91 && y.front() == 91 && y.back() == 91,
            "Gaussian fork wrote outside a mask");
    {
        WorkerScope one(1);
        const auto images = batch.run(inputs);
        check(images[0].data(), images[1].data());
        const auto report = masks.explain();
        if (report.find("shared-derivatives") != std::string::npos) {
            const auto pos = report.find("scratch_bytes=");
            require(batch.explain().find("prefix=streamed") != std::string::npos &&
                    report.find(" workers=1 ") != std::string::npos && pos != std::string::npos &&
                    std::stoull(report.substr(pos+14)) < n*sizeof(float)/2,
                    "serial Gaussian fork materialized a plane or exceeded its worker cap");
        }
    }
#if defined(FE_DOWNWARD) && !defined(__EMSCRIPTEN__)
    if (!ImageEngine::cuda_requested()) {
        std::fenv_t saved;
        require(std::fegetenv(&saved) == 0 && std::fesetround(FE_DOWNWARD) == 0, "cannot save rounding mode");
        const auto images = batch.run(inputs);
        ImageEngine reference;
        const auto common = reference.run(inputs[0], {&blur, 1});
        const auto expected_a = reference.run(common.view(), left);
        const auto expected_b = reference.run(common.view(), right);
        const int after = std::fegetround();
        require(std::fesetenv(&saved) == 0 && after == FE_DOWNWARD, "Gaussian fork changed caller rounding");
        require(batch.explain().find("prefix=materialize") != std::string::npos &&
                std::memcmp(images[0].data(), expected_a.data(), n) == 0 &&
                std::memcmp(images[1].data(), expected_b.data(), n) == 0,
                "Gaussian fork reused a mask schedule under a different rounding mode");
    }
#endif
}

void shared_mask_thresholds() {
    constexpr std::size_t h = 137, w = 97, n = h*w;
    std::vector<float> image(n);
    std::vector<U8> rgb(3*n);
    for (std::size_t i = 0; i < n; ++i) image[i] = float((i*13+i/47)%659)/659;
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = U8((i*23+i/71)%256);
    const Transform blur{Op::gaussian, 1.125, slimcv::Border::reflect};
    const Transform rgb_prefix[]{{Op::rgb2gray}, blur};
    const Transform shared_prefix[]{blur, {Op::sobel}};
    const View gray{image.data(), h, w, 1, DType::f32}, color{rgb.data(), h, w, 3, DType::u8};
    using Ops = std::span<const Transform>;
    const auto check = [&](View input, Ops prefix, bool shared) {
        ImageEngine engine;
        const auto intermediate = engine.run(input, prefix);
        ImageBatch batch;
        batch.set_prefix(prefix, engine);
        std::array<std::vector<U8>, 4> expected, destinations;
        std::array<void*, 4> outputs;
        const Op filters[]{Op::sobel, Op::scharr, Op::prewitt, Op::sobel};
        for (std::size_t k = 0; k < outputs.size(); ++k) {
            const Transform op{shared ? Op::sobel : filters[k]};
            const auto magnitude = shared ? intermediate : engine.run(intermediate.view(), {&op, 1});
            const auto sample = [&](std::size_t i) -> double {
                return magnitude.view().dtype == DType::f32 ? static_cast<const float*>(magnitude.data())[i]
                                                            : static_cast<const double*>(magnitude.data())[i];
            };
            const double value = sample(60*w+1);
            const double t = k == 3 ? std::nextafter(value, -1.) :
                             shared && k == 1 ? std::numeric_limits<double>::quiet_NaN() : value;
            const Transform tail[]{op, {Op::greater, t}};
            batch.append(0, Ops(tail).subspan(std::size_t(shared)), engine);
            expected[k].resize(n);
            for (std::size_t i = 0; i < n; ++i) expected[k][i] = sample(i) > t;
            destinations[k].assign(n+2, 91);
            outputs[k] = destinations[k].data()+1;
            if (k == 2 && !shared) {
                const auto distinct = batch.run({&input, 1});
                for (std::size_t i = 0; i <= k; ++i)
                    require(!std::memcmp(distinct[i].data(), expected[i].data(), n),
                            "a third distinct mask was dropped or used a sibling's gradient");
            }
        }
        auto aliases = outputs;
        aliases.back() = static_cast<U8*>(outputs.front())+1;
        rejected([&] { batch.run_into({&input, 1}, aliases); });
        require(destinations.front()[1] == 91, "late mask alias published a sibling");
        batch.run_into({&input, 1}, outputs);
        const auto owned = batch.run({&input, 1});
        for (std::size_t k = 0; k < outputs.size(); ++k) {
            const auto& dst = destinations[k];
            require(dst.front() == 91 && dst.back() == 91 && owned[k].view().dtype == DType::boolean &&
                    !std::memcmp(dst.data()+1, expected[k].data(), n) &&
                    !std::memcmp(owned[k].data(), expected[k].data(), n),
                    "a shared Gaussian or rounded gradient lost a threshold or output order");
        }
        require(owned.front().data() != owned.back().data(), "shared gradient masks share writable output storage");
    };
    check(gray, {&blur, 1}, false);
    check(gray, shared_prefix, true);
    check(color, rgb_prefix, false);
    // One distant unsafe value disables symmetric folding in every strip.
    std::vector<double> wide(image.begin(), image.end());
    wide.back() = std::numeric_limits<double>::max();
    check({wide.data(), h, w, 1, DType::f64}, {&blur, 1}, false);
}

#if defined(_OPENMP) && defined(FE_DOWNWARD) && !defined(__EMSCRIPTEN__)
void caller_rounding() {
    std::vector<double> data(131071, 1.0);
    const View view{data.data(), 1, data.size(), 1, DType::f64};
    const View inputs[] = {view, view, view};
    const Transform mask[] = {{Op::add, 0x1.8p-53}, {Op::greater, 1}};
    ImageBatch batch;
    ImageEngine engine;
    for (std::size_t i = 0; i < 3; ++i) batch.append(i, mask, engine);
    std::fenv_t saved;
    require(std::fegetenv(&saved) == 0 && std::fesetround(FE_TONEAREST) == 0, "cannot save rounding mode");
    // Warm the pool under a different rounding mode than the second call.
    const auto nearest = batch.run(inputs);
    require(std::fesetround(FE_DOWNWARD) == 0, "cannot change caller rounding mode");
    const auto downward = batch.run(inputs);
    const int after = std::fegetround();
    require(std::fesetenv(&saved) == 0 && after == FE_DOWNWARD, "batch changed caller FP controls");
    for (std::size_t i = 0; i < 3; ++i) {
        const auto* a = static_cast<const U8*>(nearest[i].data());
        const auto* b = static_cast<const U8*>(downward[i].data());
        require(std::all_of(a, a + data.size(), [](U8 x) { return x == 1; }) &&
                std::all_of(b, b + data.size(), [](U8 x) { return x == 0; }),
                "reused branch worker computed its mask under stale FP controls");
    }
}
#endif

void scoped_workers() {
    const int previous = slimcv::get_num_threads();
#ifdef _OPENMP
    slimcv::set_num_threads(4);
#endif
    const int configured = slimcv::get_num_threads();
    constexpr std::size_t n = 257 * 1031;
    std::vector<U8> x(n, 11), y(n, 32), z(n, 85);
    const View inputs[] = {{x.data(), 257, 1031, 1, DType::u8}, {y.data(), 257, 1031, 1, DType::u8},
                           {z.data(), 257, 1031, 1, DType::u8}};
    ImageEngine engines[3];
    ImageBatch batch;
    const Transform op[] = {{Op::invert}};
    for (std::size_t i = 0; i < 3; ++i) batch.append(i, op, engines[i]);
    const auto check = [&](const auto& results) {
        const U8 values[] = {244, 223, 170};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto* p = static_cast<const U8*>(results[i].data());
            require(std::all_of(p, p + n, [&](U8 v) { return v == values[i]; }),
                    "worker lost part of a branch or used the wrong source");
        }
    };
    {
        WorkerScope outer(2);
        gaussian_masks(259, 691, {Op::gaussian, 1.125, slimcv::Border::nearest, 3.5});
        gaussian_masks(67, 3843, {Op::gaussian, 1.0, slimcv::Border::reflect});
        gaussian_masks(37, 3, {Op::gaussian, 11, slimcv::Border::reflect});
        {
            WorkerScope one(1);
            check(batch.run(inputs));
            require(batch.explain().find("branch_workers=1 ") != std::string::npos,
                    "serial scope launched a branch team");
        }
        check(batch.run(inputs));
        const auto details = batch.explain();
        const bool parallel = details.find("branch_workers=2 ") != std::string::npos;
        require(parallel || details.find("branch_workers=1 ") != std::string::npos,
                "branch workers exceeded the enclosing budget");
        if (preferred_workers(describe(op[0]), n, 2, 64) > 1)
            require(parallel, "balanced large branches did not share the available team");
        if (parallel || configured == 1) for (const auto& engine : engines)
            require(engine.explain().find("workers=1 ") != std::string::npos,
                    "image executor nested a team inside a branch worker");
#if defined(_OPENMP) && defined(FE_DOWNWARD) && !defined(__EMSCRIPTEN__)
        if (!ImageEngine::cuda_requested()) caller_rounding();
#endif
        auto other = std::async(std::launch::async, [&] {
            WorkerScope serial(1);
            check(batch.run(inputs));
        });
        check(batch.run(inputs));
        other.get();
        require(slimcv::detail::worker_limit() == std::min(2, configured), "a worker cap leaked to the caller");
    }
    require(slimcv::detail::worker_limit() == configured, "batch changed the process worker budget");
    slimcv::set_num_threads(previous);
}
} // namespace

int main() {
    ownership_and_order();
    graph_slot_shapes();
    array_adapter_channels(ChainPolicy::image);
    array_adapter_channels(ChainPolicy::guarded_image);
    typed_channels();
    input_and_output_guards();
    descriptor_aliases();
    common_prefix();
    shared_mask_thresholds();
    scoped_workers();
}
