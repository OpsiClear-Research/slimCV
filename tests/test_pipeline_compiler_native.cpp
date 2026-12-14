#include <slimcv/pipeline.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {
using namespace slimcv::pipeline;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F> void rejects(F&& fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("expected pipeline exception");
}

Image sample(float first = 0.25f) {
    const float pixels[]{first, 0.5f, 0.75f, 1.0f};
    return Image(View{pixels, 2, 2, 1, DType::f32});
}

float first(const Image& value) {
    require(value.view().dtype == DType::f32, "wrong output precision");
    return *static_cast<const float*>(value.data());
}

void folded_values_and_ordered_errors() {
    Pipeline<int> graph;
    const auto x = graph.input();
    const auto three = graph.constant(3);
    auto factor = std::make_shared<const int>(5);
    std::weak_ptr<const int> lifetime = factor;
    const auto a = graph.pure("multiply", {three}, [factor](auto args) { return *args.front() * *factor; });
    const auto b = graph.pure("sum", {a, three}, [](auto args) { return *args[0] + *args[1]; });
    const auto result = graph.pure("subtract", {b, x}, [](auto args) { return *args[0] - *args[1]; });
    const auto folded = graph.compile({result, b, b});
    factor.reset();
    graph = Pipeline<int>{};
    require(lifetime.expired(), "folded callback retained by executable plan");
    require(folded.run(std::array{4}) == std::vector{14, 18, 18}, "wrong folded result");
    require(folded.run(std::array{7}) == std::vector{11, 18, 18}, "dynamic value was folded");

    int effects = 0;
    const auto zero = graph.constant(0);
    graph.call("before", {}, [&](auto) { return ++effects; });
    const auto bad = graph.pure("reciprocal", {zero}, [](auto args) {
        if (!*args.front()) throw std::domain_error("zero");
        return 1 / *args.front();
    });
    graph.call("after", {}, [&](auto) { return effects += 100; });
    const auto plan = graph.compile({bad});
    require(!effects, "compile executed an effect");
    rejects<std::domain_error>([&] { plan.run({}); });
    require(effects == 1, "folding changed exception order");
}

void compact_folded_literals() {
    Pipeline<std::string> graph;
    const auto text = graph.constant(std::string(65536, 'Q'));
    const auto tail = graph.pure("tail", {text}, [](auto args) { return args.front()->substr(1); });
    const auto head = graph.pure("head", {tail}, [](auto args) { return args.front()->substr(0, 1); });
    const auto suffix = graph.constant("!");
    const auto x = graph.input();
    const auto word = graph.pure("join", {head, x, suffix}, [](auto args) {
        return *args[0] + *args[1] + *args[2];
    });
    const auto plan = graph.compile({head, word, head});
    std::vector<std::string_view> retained;
    plan.visit_constants([&](const auto& value) { retained.emplace_back(value); });
    require(retained == std::vector<std::string_view>{"Q", "!"}, "dead fold operands remained pinned");
    require(plan.run(std::array{std::string("uiz")}) == std::vector<std::string>{"Q", "Quiz!", "Q"},
            "literal compaction changed argument or output slots");
}

void classification_preserves_fp_flags() {
    Pipeline<Image> graph;
    volatile double sigma = 3.0;
    const auto blur = graph.transform(graph.input(), {Op::gaussian, sigma});
    const auto mask = graph.transform(blur, {Op::greater, 0.5});
    constexpr std::uint64_t signaling = 0x7ff0000000001234;
    const auto unordered = graph.transform(mask, {Op::greater, std::bit_cast<double>(signaling)});
    const auto constant = graph.transform(unordered, {Op::greater, 1});
    std::fenv_t original;
    require(std::feholdexcept(&original) == 0, "cannot save FP environment");
    std::feraiseexcept(FE_DIVBYZERO);
    const int before = std::fetestexcept(FE_ALL_EXCEPT);
    const auto plan = graph.compile({blur});
    const auto compared = graph.compile({constant});
    const int after = std::fetestexcept(FE_ALL_EXCEPT);
    std::fesetenv(&original);
    require(after == before && plan.image_chain().size() == 1 && plan.image_chain().front().parameter == sigma,
            "classification changed FP flags or Gaussian parameters");
    require(compared.image_chain().size() == 4 &&
            std::bit_cast<std::uint64_t>(compared.image_chain()[2].parameter) == signaling,
            "a signaling predicate was evaluated or dropped at compile time");
}

void direct_chain_and_distinct_results() {
    Pipeline<Image> graph;
    const auto x = graph.input();
    const auto a = graph.transform(x, {Op::cast_f32});
    const auto b = graph.transform(a, {Op::invert});
    const auto c = graph.transform(b, {Op::cast_f32});
    const auto d = graph.transform(c, {Op::add, 0.125});
    const auto direct = graph.compile({d});
    const auto ops = direct.image_chain();
    require(ops.size() == 3 && ops.front().op == Op::cast_f32 && ops.back().op == Op::add,
            "identity cast not eliminated, or input validation was removed");
    const std::array input{sample()};
    std::array<float, 4> out{};
    direct.image_engine().run_into(input[0].view(), ops, out.data());
    require(out.front() == 0.875f && out.back() == 0.125f && first(input[0]) == 0.25f,
            "direct chain overwrote its input or skipped an operation");

    const auto both = graph.compile({b, c, b});
    auto values = both.run(input);
    require(values[0].data() == values[2].data() && values[0].data() != values[1].data(),
            "a cast changed identity for distinct or repeated outputs");
    *static_cast<float*>(values[0].data()) = 0;
    require(first(values[1]) == 0.75f && first(values[2]) == 0, "cast result storage not independent");
    require(both.image_chain().empty(), "direct output admits a multi-result plan");

    int calls = 0;
    graph.call("retained", {}, [&](auto) { ++calls; return sample(); });
    const auto effect = graph.compile({d});
    require(effect.image_chain().empty(), "direct output would bypass an effect");
    rejects<std::invalid_argument>([&] { (void)effect.image_engine(); });
    require(first(effect.run(input).front()) == 0.875f && calls == 1, "retained effect skipped");
}

void fanout_and_bit_exact_keys() {
    Pipeline<Image> graph;
    const auto x = graph.input();
    const auto a = graph.transform(x, {Op::invert});
    const auto left = graph.transform(a, {Op::scale, 2});
    const auto b = graph.transform(x, {Op::invert});
    const auto right = graph.transform(b, {Op::add, 0.125});
    const auto fork = graph.compile({left, right});
    auto result = fork.run(std::array{sample()});
    require(first(result[0]) == 1.5f && first(result[1]) == 0.875f && result[0].data() != result[1].data(),
            "common prefix corrupted sibling output");
    const auto details = fork.explain();
    require(details.find("cse=1") != std::string::npos && details.find("automatic batch width=2") != std::string::npos,
            "private common expression did not feed a native fork");
    auto next = fork.run(std::array{sample(0.75f)});
    require(first(next[0]) == 0.5f && first(result[0]) == 1.5f, "fork retained pixels across runs");

    const auto positive = graph.transform(x, {Op::scale, 0.0});
    const auto negative = graph.transform(x, {Op::scale, -0.0});
    auto zeros = graph.compile({positive, negative}).run(std::array{sample()});
    require(!std::signbit(first(zeros[0])) && std::signbit(first(zeros[1])), "CSE merged signed zeros");
}

void simplified_gradient_mask() {
    Pipeline<Image> graph;
    const auto edge = graph.transform(graph.input(), {Op::sobel});
    const auto clipped = graph.transform(graph.transform(edge, {Op::clamp}), {Op::clamp});
    const auto wide = graph.transform(clipped, {Op::cast_f64});
    const auto mask = graph.transform(wide, {Op::greater, 0.5});
    const auto tested = graph.transform(mask, {Op::greater, -0.0});
    const auto inverse = graph.transform(tested, {Op::invert});
    const auto positive = graph.transform(inverse, {Op::greater, std::nextafter(1., 0.)});
    const auto result = graph.transform(positive, {Op::invert});
    const auto plan = graph.compile({result});
    const auto ops = plan.image_chain();
    require(ops.size() == 2 && ops.front().op == Op::sobel && ops.back().op == Op::greater &&
            ops.back().parameter == 0.5, "did not recover a direct gradient mask");
    const std::array input{sample(-1)};
    const auto gradient = graph.compile({edge}).run(input).front();
    const auto output = plan.run(input).front();
    for (std::size_t i = 0; i < 4; ++i)
        require(static_cast<const std::uint8_t*>(output.data())[i] ==
                (static_cast<const float*>(gradient.data())[i] > 0.5), "wrong simplified mask");
    const auto details = plan.explain();
    require(details.find("casts_removed=1") != std::string::npos &&
            details.find("clamps_removed=2") != std::string::npos &&
            details.find("predicates_removed=2") != std::string::npos &&
            details.find("inversions_removed=2") != std::string::npos,
            "explanation lost a transitively eliminated operation");

    // Gaussian-only fields do not change the comparison.
    const auto direct = graph.transform(edge, {Op::greater, 0.5, slimcv::Border::reflect, 3});
    const auto split = graph.compile({result, direct, clipped, wide});
    const auto visible = split.run(input);
    require(split.explain().find("cse=1") != std::string::npos &&
            visible[0].data() != visible[1].data() && visible[2].view().dtype == DType::f32 &&
            visible[3].view().dtype == DType::f64,
            "equivalent masks were not shared privately or a live clamp was lost");
    for (std::size_t i = 0; i < 4; ++i) {
        const auto x = static_cast<const float*>(gradient.data())[i];
        require(static_cast<const float*>(visible[2].data())[i] == std::clamp(x, 0.f, 1.f) &&
                static_cast<const double*>(visible[3].data())[i] == std::clamp(x, 0.f, 1.f) &&
                static_cast<const std::uint8_t*>(visible[0].data())[i] == (x > 0.5) &&
                static_cast<const std::uint8_t*>(visible[1].data())[i] == (x > 0.5),
                "predicate bypass changed an escaping sibling");
    }
}

void bounded_arithmetic() {
    Pipeline<Image> graph;
    const auto clipped = graph.transform(graph.input(), {Op::clamp});
    const auto half = graph.transform(clipped, {Op::scale, 0.5});
    const auto biased = graph.transform(half, {Op::add, 0.125});
    const auto again = graph.transform(biased, {Op::clamp});
    const auto inverse = graph.transform(again, {Op::invert});
    const auto shifted = graph.transform(inverse, {Op::add, -0.25});
    const auto result = graph.transform(shifted, {Op::clamp});
    const auto plan = graph.compile({result});
    require(plan.image_chain().size() == 5 && plan.explain().find("clamps_removed=2") != std::string::npos,
            "lost a range proof through rounded arithmetic");
    const std::array input{sample(-1)};
    const auto output = plan.run(input);
    const auto* pixels = static_cast<const float*>(output[0].data());
    require(pixels[0] == 0.625f && pixels[3] == 0.125f && first(input[0]) == -1,
            "range analysis removed a required clip or arithmetic instruction");

#if defined(FE_UPWARD) && !defined(__EMSCRIPTEN__)
    // At nearest-even the biased endpoint rounds to 1. Directed rounding
    // at invocation makes the final clamp necessary in both precisions.
    const auto high = graph.transform(half, {Op::add, std::nextafter(0.5, 1.)});
    const auto limit = graph.compile({graph.transform(high, {Op::clamp})});
    std::fenv_t saved;
    require(std::fegetenv(&saved) == 0 && std::fesetround(FE_UPWARD) == 0, "cannot set upward rounding");
    const auto limited = limit.run(input);
    const int restored = std::fesetenv(&saved);
    require(!restored && static_cast<const float*>(limited[0].data())[3] == 1.f,
            "a rounded-up endpoint escaped its clamp");
#endif
}

void constant_boolean_suffix() {
    Pipeline<Image> graph;
    const auto mask = graph.transform(graph.input(), {Op::greater, 0.5});
    const auto flipped = graph.transform(mask, {Op::invert});
    const auto empty = graph.transform(flipped, {Op::greater, 1});
    const auto full = graph.transform(empty, {Op::greater, -1});
    const auto other = graph.transform(mask, {Op::greater, -2});
    const auto direct = graph.compile({full});
    const auto ops = direct.image_chain();
    require(ops.size() == 2 && ops[0].op == Op::greater && ops[0].parameter == 0.5 &&
            ops[1].op == Op::greater && ops[1].parameter == -1,
            "constant suffix lost its first comparison or kept overwritten mask operations");
    const auto split = graph.compile({empty, full, other, full});
    const auto results = split.run(std::array{sample()});
    require(results[1].data() == results[3].data() && results[1].data() != results[2].data(),
            "equivalent constant masks changed output identity");
    for (std::size_t i = 0; i < 4; ++i)
        require(static_cast<const std::uint8_t*>(results[0].data())[i] == 0 &&
                static_cast<const std::uint8_t*>(results[1].data())[i] == 1 &&
                static_cast<const std::uint8_t*>(results[2].data())[i] == 1,
                "constant mask bypass changed a live sibling");
}

void mask_copies_and_mutation() {
    Pipeline<Image> graph;
    const auto mask = graph.transform(graph.input(), {Op::greater, 0.5});
    const auto inverse = graph.transform(mask, {Op::invert});
    const auto restored = graph.transform(inverse, {Op::invert});
    const auto again = graph.transform(restored, {Op::invert});
    graph.call("mutate", {mask, restored}, [](auto args) {
        require(args[0]->data() != args[1]->data(), "a cancelled inversion exposed an alias");
        auto edited = *args[0];
        *static_cast<std::uint8_t*>(edited.data()) = 7;
        return edited;
    });
    const auto normalized = graph.transform(mask, {Op::greater, 0.5});
    const auto plan = graph.compile({mask, inverse, restored, again, restored, normalized});
    const auto values = plan.run(std::array{sample()});
    const auto byte = [&](std::size_t i) { return *static_cast<const std::uint8_t*>(values[i].data()); };
    require(byte(0) == 7 && byte(1) == 1 && byte(2) == 0 && byte(3) == 1 && byte(5) == 1 &&
            values[2].data() == values[4].data() && values[1].data() != values[3].data(),
            "mask cancellation crossed a mutation, followed a copy as an invert, or changed root identity");
    const auto details = plan.explain();
    require(details.find("inversions_removed=1") != std::string::npos &&
            details.find("owning_copies=1") != std::string::npos, "a live inverse was counted as eliminated");
}

void opaque_observations_and_storage_reuse() {
    Pipeline<Image> graph;
    const auto x = graph.input();
    const auto a = graph.transform(x, {Op::invert});
    const auto b = graph.transform(x, {Op::invert});
    graph.call("mutate", {x, a, b}, [](auto args) {
        require(args[1]->data() != args[2]->data(), "CSE alias exposed to callback");
        auto original = *args[0], changed = *args[1];
        *static_cast<float*>(original.data()) = 0.5f;
        *static_cast<float*>(changed.data()) = 0.125f;
        return changed;
    });
    const auto c = graph.transform(x, {Op::invert});
    const auto after = graph.transform(b, {Op::invert});
    auto observed = graph.compile({a, b, c, after}).run(std::array{sample()});
    require(first(observed[0]) == 0.125f && first(observed[1]) == 0.75f && first(observed[2]) == 0.5f &&
            first(observed[3]) == 0.25f, "rewrite crossed a mutation barrier");

    Pipeline<Image> memory;
    const auto src = memory.input();
    const auto intermediate = memory.transform(src, {Op::invert});
    auto fence = [&] { memory.call("observe input", {src}, [](auto args) { return *args.front(); }); };
    fence();
    const auto final = memory.transform(intermediate, {Op::scale, 2});
    const auto inplace = memory.compile({final});
    const std::array input{sample()};
    require(first(inplace.run(input)[0]) == 1.5f && first(input[0]) == 0.25f &&
            inplace.explain().find("inplace_runs=1") != std::string::npos,
            "last private reader failed to reuse storage safely");

    const auto mask = memory.transform(intermediate, {Op::greater, 0.5});
    fence();
    const auto independent = memory.transform(src, {Op::add, 0.25});
    const auto recycled = memory.compile({mask, independent});
    auto first_run = recycled.run(input);
    auto second_run = recycled.run(std::array{sample(0.75f)});
    require(first_run[0].view().dtype == DType::boolean &&
            *static_cast<const std::uint8_t*>(first_run[0].data()) == 1 &&
            *static_cast<const std::uint8_t*>(second_run[0].data()) == 0 &&
            first(first_run[1]) == 0.5f && first(second_run[1]) == 1.0f && first(input[0]) == 0.25f &&
            recycled.explain().find("recycled_runs=2") != std::string::npos,
            "disjoint lifetimes leaked data or lost native buffer reuse");
}

void guarded_adapter_fallback() {
    Pipeline<int> opaque([](int value, std::span<const Transform> ops, ImageEngine&) {
        return value + static_cast<int>(ops.size());
    });
    auto custom = opaque.transform(opaque.input(), {Op::greater, 1});
    for (const auto op : {Op::greater, Op::invert, Op::invert, Op::clamp, Op::clamp})
        custom = opaque.transform(custom, {op});
    require(opaque.compile({custom}).run(std::array{2}).front() == 8, "simplified an opaque adapter");

    const auto caller = std::this_thread::get_id();
    bool accept = false;
    std::size_t reads = 0;
    Pipeline<Image> graph([&](const Image& value, std::span<const Transform> ops, ImageEngine& engine) {
        require(std::this_thread::get_id() == caller, "adapter called on worker");
        ++reads;
        return engine.run(value.view(), ops);
    }, ChainPolicy::guarded_image, [&](auto sources, const ImageBatch& batch) {
        require(std::this_thread::get_id() == caller, "bulk conversion called on worker");
        if (!accept) return std::vector<Image>{};
        std::vector<View> views;
        for (auto* source : sources) views.push_back(source->view());
        return batch.run(views);
    });
    const auto x = graph.input(), y = graph.input();
    const auto a = graph.transform(x, {Op::invert});
    const auto b = graph.transform(x, {Op::invert});
    const auto c = graph.transform(y, {Op::scale, 4});
    const auto plan = graph.compile({a, b, c});
    const std::array input{sample(), sample(0.5f)};
    auto declined = plan.run(input);
    require(reads == 3 && first(declined[0]) == 0.75f && first(declined[2]) == 2,
            "ordered fallback changed external reads");
    accept = true;
    auto accepted = plan.run(input);
    require(reads == 3 && first(accepted[1]) == 0.75f && first(accepted[2]) == 2 &&
            accepted[0].data() != accepted[1].data(), "bulk adapter mixed sources or shared outputs");

    const auto test = [&] {
        const auto mask = graph.transform(x, {Op::greater, 0.5});
        return graph.transform(mask, {Op::greater, 0.25});
    };
    const auto first_mask = test(), second_mask = test();
    accept = false;
    reads = 0;
    const auto masks = graph.compile({first_mask, second_mask}).run(input);
    require(reads == 2 && masks[0].data() != masks[1].data(),
            "simplifying a private predicate collapsed guarded external reads");

    const auto blur = graph.transform(x, {Op::gaussian, 1});
    const auto left = graph.transform(graph.transform(blur, {Op::scharr}), {Op::greater, -1});
    const auto right = graph.transform(graph.transform(blur, {Op::prewitt}), {Op::greater, 1});
    const auto pair = graph.compile({right, left, right});
    reads = 0;
    accept = false;
    auto ordered = pair.run(input);
    accept = true;
    auto batched = pair.run(input);
    for (const auto* values : {&ordered, &batched}) {
        require((*values)[0].data() == (*values)[2].data() && (*values)[0].data() != (*values)[1].data() &&
                *static_cast<const std::uint8_t*>((*values)[0].data()) == 0 &&
                *static_cast<const std::uint8_t*>((*values)[1].data()) == 1,
                "Gaussian fork changed output order or repeated roots");
    }
    require(reads == 3, "declining the batch replayed its Gaussian or accepting it read a separate prefix");
    const auto sobel = graph.transform(blur, {Op::sobel});
    const auto prewitt = graph.transform(blur, {Op::prewitt});
    const auto scharr = graph.transform(blur, {Op::scharr});
    const auto a_mask = graph.transform(prewitt, {Op::greater, 1});
    const auto b_mask = graph.transform(scharr, {Op::greater, -1});
    const auto c_mask = graph.transform(sobel, {Op::greater, 0});
    const auto grouped = graph.compile({c_mask, a_mask, b_mask});
    reads = 0;
    accept = false;
    const auto fallback = grouped.run(input);
    require(reads == 4 && *static_cast<const std::uint8_t*>(fallback[1].data()) == 0 &&
            *static_cast<const std::uint8_t*>(fallback[2].data()) == 1,
            "declined batch replayed a private blur or lost the order of nonadjacent masks");
    accept = true;
    const auto escaped = graph.compile({blur, right, left});
    const auto visible = escaped.run(input);
    const auto expected = slimcv::gaussian(static_cast<const float*>(input[0].data()), 2, 2, 1);
    require(visible[0].view().dtype == DType::f32 && first(visible[0]) == expected[0] &&
            visible[0].data() != visible[1].data() && visible[0].data() != visible[2].data(),
            "a shared mask slab escaped as the Gaussian result");
}

const CatalogEntry& entry(std::string_view name) {
    for (const auto& e : catalog_entries) if (e.name == name) return e;
    throw std::logic_error("missing registry entry");
}

#ifdef _OPENMP
void trained_plan_republishes() {
    const int previous = slimcv::get_num_threads();
    slimcv::set_num_threads(2);
    set_tuning_path("");
    Pipeline<Image> graph;
    const auto x = graph.input();
    const std::array ops{Transform{Op::prewitt}};
    ImageEngine engine;
    const auto y = graph.catalog(entry("filters.prewitt"), {x}, [&](auto args) {
        return engine.run(args.front()->view(), ops);
    }, [](auto args) -> GuardResult {
        const auto v = args.front()->view();
        if (v.channels != 1 || v.dtype != DType::f32) return {};
        return {"f32:" + std::to_string(v.height) + "x" + std::to_string(v.width),
                v.height * v.width, alignof(float)};
    });
    const auto plan = graph.compile({y});
    const std::array inputs{sample()};
    const float expected = first(engine.run(inputs[0].view(), ops));
    for (int trial = 0; trial < 6; ++trial)
        require(first(plan.run(inputs)[0]) == expected, "guarded trial changed the result");
    for (int reset = 0; reset < 3; ++reset) {
        set_tuning_path("");
        require(first(plan.run(inputs)[0]) == expected, "store switch changed the result");
        const auto fresh = graph.compile({y});
        require(first(fresh.run(inputs)[0]) == expected &&
                fresh.explain().find("learned_workers=") != std::string::npos,
                "a trained plan did not publish its choice into the new store");
    }
    slimcv::set_num_threads(previous);
}
#endif

void catalog_resources_and_identity() {
    Pipeline<int> graph;
    const auto x = graph.input();
    int builds = 0, opaque = 0;
    const auto& op = entry("transform.resize");
    // A registered non-default invocation has no worker guard, but may still
    // reuse parameter-only data in its own plan and never in the next plan.
    const auto value = graph.catalog(op, {x}, [&](auto args) {
        require(resource::active(), "registered call lacks resource scope");
        if (*args.front() < 0) throw std::domain_error("size");
        auto table = resource::get<int>([](int size) { return size == 3; },
            [&] { ++builds; return 3; }, [](int) { return sizeof(int); });
        return *table * *args.front();
    });
    const auto copy = op;
    graph.catalog(copy, {value}, [&](auto args) {
        require(!resource::active(), "copied registry name gained trusted privileges");
        return opaque = *args.front();
    }, [](auto) -> GuardResult { throw std::logic_error("unverified guard invoked"); });
    const auto plan = graph.compile({value});
    auto snapshot = plan;
    require(plan.run(std::array{4})[0] == 12 && snapshot.run(std::array{5})[0] == 15 &&
            builds == 1 && opaque == 15, "resource scope cached a value or missed a shared plan");
    rejects<std::domain_error>([&] { plan.run(std::array{-1}); });
    require(!resource::active() && opaque == 15, "throw leaked plan scope or crossed a call");
    require(graph.compile({value}).run(std::array{2})[0] == 6 && builds == 2, "resource escaped its snapshot");
}
} // namespace

int main() {
    folded_values_and_ordered_errors();
    compact_folded_literals();
    classification_preserves_fp_flags();
    direct_chain_and_distinct_results();
    fanout_and_bit_exact_keys();
    simplified_gradient_mask();
    bounded_arithmetic();
    constant_boolean_suffix();
    mask_copies_and_mutation();
    opaque_observations_and_storage_reuse();
    guarded_adapter_fallback();
    catalog_resources_and_identity();
#ifdef _OPENMP
    trained_plan_republishes();
#endif
}
