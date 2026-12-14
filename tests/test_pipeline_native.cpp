#include <slimcv/pipeline.hpp>
#include "native_worker_team.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace slimcv::pipeline;

template<class Error = std::invalid_argument, class F> void rejects(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    assert(false && "expected an exception");
}

void ownership_and_effects() {
    using Graph = Pipeline<int>;
    Graph p;
    auto x = p.input();
    auto stale = Graph().input();
    rejects([&] { p.compile({stale}); });
    rejects([&] { p.compile({}); });
    rejects([&] { p.call("foreign", {Graph().input()}, [](auto) { return 0; }); });
    rejects([&] { p.transform(x, {Op::invert}); });
    rejects([&] { p.pure("empty", {}, {}); });
    rejects([&] { p.variants("one", {}, {[](auto) { return 1; }}, [](auto) { return "key"; }); });
    auto graph = std::move(p);
    std::vector<int> effects;
    auto twice = graph.pure("twice", {x}, [](auto values) { return *values[0] * 2; });
    graph.call("first", {twice}, [&](auto values) { effects.push_back(*values[0]); return 0; });
    graph.pure("unreachable", {twice}, [](auto) -> int { throw std::logic_error("dead pure node"); });
    auto last = graph.call("last", {}, [&](auto values) {
        assert(values.empty());
        effects.push_back(-1);
        return 17;
    });
    const auto snapshot = graph.compile({last, x, last});
    auto copy = snapshot;
    graph.input(); // still counts toward arity, even when not used
    graph.call("later", {}, [&](auto) { effects.push_back(99); return 0; });
    const auto extended = graph.compile({x});
    graph = Graph{};
    rejects([&] { graph.compile({x}); });
    rejects([&] { snapshot.run({}); });
    rejects([&] { extended.run(std::array{1}); });
    assert(effects.empty());
    assert((copy.run(std::array{4}) == std::vector{17, 4, 17}));
    assert((snapshot.run(std::array{2}) == std::vector{17, 2, 17}));
    assert((extended.run(std::array{5, 6}) == std::vector{5}));
    assert((effects == std::vector{8, -1, 4, -1, 10, -1, 99}));
    auto explanation = snapshot.explain();
    assert(explanation.find("pruned=1") != std::string::npos);
    assert(explanation.find("twice") != std::string::npos);
    assert(explanation.find("deps=[#0]") != std::string::npos);
}

struct Value {
    explicit Value(int n) : data(std::make_shared<int>(n)) {}
    const std::shared_ptr<int> data; // no default construction or assignment
};

void fanout_and_lifetimes() {
    Pipeline<Value> p;
    auto x = p.input();
    std::array input{Value(5)};
    std::weak_ptr<int> temporary, discarded;
    auto t = p.call("temporary", {x}, [&](auto args) {
        assert(args[0] == input.data());
        Value value(*args[0]->data + 1);
        temporary = value.data;
        return value;
    });
    auto difference = p.pure("difference", {t, x}, [](auto args) {
        return Value(*args[0]->data - *args[1]->data);
    });
    p.call("discarded", {t, t}, [&](auto args) {
        assert(args[0] == args[1] && *args[0]->data == 6);
        Value value(7);
        discarded = value.data;
        return value;
    });
    auto next = p.call("after last use", {difference}, [&](auto args) {
        assert(temporary.expired() && discarded.expired());
        return Value(*args[0]->data + 9);
    });
    const auto result = p.compile({next, difference, next}).run(input);
    assert(*result[0].data == 10 && *result[1].data == 1 && *result[2].data == 10);
}

void fusion_boundaries() {
    std::vector<std::size_t> lengths;
    Pipeline<int> p([&](int value, std::span<const Transform> ops, ImageEngine&) {
        lengths.push_back(ops.size());
        for (auto op : ops) {
            assert(op.op == Op::invert);
            value = 255 - value;
        }
        return value;
    });
    const auto x = p.input();
    const auto a = p.transform(x, {Op::invert});
    p.pure("dead branch", {a}, [](auto args) { return *args.front(); });
    const auto b = p.transform(a, {Op::invert});
    const auto fused = p.compile({b});
    assert(fused.run(std::array{21}).front() == 21);
    assert((lengths == std::vector<std::size_t>{2}));
    lengths.clear();
    assert((p.compile({a, b}).run(std::array{21}) == std::vector{234, 21}));
    assert((lengths == std::vector<std::size_t>{1, 1}));
    lengths.clear();
    auto branch = p.transform(a, {Op::invert});
    assert((p.compile({b, branch}).run(std::array{19}) == std::vector{19, 19}));
    assert((lengths == std::vector<std::size_t>{1, 1, 1}));
    lengths.clear();
    p.call("barrier", {}, [&](auto) { lengths.push_back(0); return 0; });
    auto c = p.transform(b, {Op::invert});
    assert(p.compile({c}).run(std::array{21}).front() == 234);
    assert((lengths == std::vector<std::size_t>{2, 0, 1}));
}

void image_chain() {
    Pipeline<Image> p;
    auto y = p.transform(p.input(), {Op::invert});
    auto z = p.transform(y, {Op::greater, 127});
    const auto plan = p.compile({z});
    const std::uint8_t data[] = {0, 127, 128, 255};
    const auto run = [&](std::size_t width) {
        return plan.run(std::array{Image(View{data, 1, width, 1, DType::u8})});
    };
    auto first = run(4);
    auto second = run(2);
    assert(first[0].view().width == 4 && second[0].view().width == 2);
    const auto view = first[0].view();
    assert(view.dtype == DType::boolean);
    const auto* mask = static_cast<const unsigned char*>(view.data);
    assert(mask[0] && mask[1] && !mask[2] && !mask[3]);
}

std::vector<float> fast_reference(const std::vector<float>& pixels, std::size_t h, std::size_t w, Transform blur) {
    const auto r = int(blur.parameter*blur.truncate+0.5);
    std::vector<double> half(r+1,1.0);
    double sum = 0;
    for (int k = 1; k <= r; ++k) {
        const double x = k/blur.parameter;
        half[k] = std::exp(-0.5*x*x);
        sum += half[k];
    }
    std::vector<float> weights(half.size());
    for (int k = 0; k <= r; ++k) weights[k] = float(half[k]/(1+2*sum));
    const auto sample = [&](int i, int n) {
        if (blur.border == slimcv::Border::nearest) return std::clamp(i,0,n-1);
        while (i < 0 || i >= n) i = i < 0 ? -1-i : 2*n-1-i;
        return i;
    };
    const auto pass = [&](const std::vector<float>& src, int lines, int length, int step, int pitch) {
        std::vector<float> dst(pixels.size());
        for (int y = 0; y < lines; ++y) {
            const auto at = [&](int x) { return src[y*pitch + sample(x,length)*step]; };
            for (int x = 0; x < length; ++x) {
                float value = at(x)*weights[0];
                for (int k = 1; k <= r; ++k) value += at(x-k)*weights[k] + at(x+k)*weights[k];
                dst[y*pitch+x*step] = value;
            }
        }
        return dst;
    };
    return pass(pass(pixels,int(w),int(h),int(w),1),int(h),int(w),1,int(w));
}

void fast_gaussian() {
    using slimcv::Border;
    ImageEngine engine;
    for (const auto& [h,w] : {std::pair{1,1}, {3,7}, {9,35}, {5,4113}, {137,157}}) {
        const auto n = std::size_t(h*w);
        std::vector<float> data(n), dst(n+2,-3);
        for (std::size_t i = 0; i < n; ++i) data[i] = float((i*17+i/23)%193)/193;
        if (h == 1) data[0] = 0x1p-128f;
        const View input{data.data(),std::size_t(h),std::size_t(w),1,DType::f32};
        for (const auto border : {Border::nearest,Border::reflect}) {
            const Transform blur{Op::gaussian,w < 8 ? 5.25 : 1.0,border,4,GaussianPrecision::fast};
            const auto reference = fast_reference(data,h,w,blur);
            engine.run_into(input,{&blur,1},dst.data()+1);
            assert(dst.front() == -3 && dst.back() == -3);
            assert(!std::memcmp(dst.data()+1,reference.data(),n*sizeof(float)));
            assert(engine.explain().find("precision=fast") != std::string::npos);
            if (h != 137) continue;

            const Transform precise{Op::gaussian,blur.parameter,border};
            const auto exact = slimcv::gaussian(data.data(),h,w,blur.parameter,border);
            assert(std::memcmp(reference.data(),exact.data(),n*sizeof(float)));
            // Same layout and parameters: only precision distinguishes these
            // submissions in both the program and timing caches.
            engine.run_into(input,{&precise,1},dst.data()+1);
            assert(!std::memcmp(dst.data()+1,exact.data(),n*sizeof(float)));
            engine.run_into(input,{&blur,1},dst.data()+1);
            assert(!std::memcmp(dst.data()+1,reference.data(),n*sizeof(float)));
            const Transform mixed[]{blur,precise};
            const auto combined = slimcv::gaussian(reference.data(),h,w,blur.parameter,border);
            engine.run_into(input,mixed,dst.data()+1);
            assert(!std::memcmp(dst.data()+1,combined.data(),n*sizeof(float)));
            const std::span<const Transform> branches[] = {{&precise,1},{&blur,1}};
            auto results = engine.run_horizontal(input,branches);
            assert(!std::memcmp(results[0].data(),exact.data(),n*sizeof(float)));
            assert(!std::memcmp(results[1].data(),reference.data(),n*sizeof(float)));

            const auto edge = slimcv::sobel(reference.data(),h,w);
            const double threshold = edge[n/2];
            const Transform mask[]{blur,{Op::sobel},{Op::greater,threshold}};
            const Transform other[]{blur,{Op::sobel},{Op::greater,std::nextafter(threshold,-1.)}};
            const std::span<const Transform> fork[] = {mask,other};
            results = engine.run_horizontal(input,fork);
            for (std::size_t i = 0; i < n; ++i) {
                assert(static_cast<const std::uint8_t*>(results[0].view().data)[i] == (edge[i] > threshold));
                assert(static_cast<const std::uint8_t*>(results[1].view().data)[i] == (edge[i] > other[2].parameter));
            }
        }
    }

    std::array<float,33> large;
    large.fill(0.75f*std::numeric_limits<float>::max());
    const View plane{large.data(),1,large.size(),1,DType::f32};
    Transform blur{Op::gaussian,1,Border::reflect,4,GaussianPrecision::fast};
    const auto bounded = engine.run(plane,{&blur,1});
    for (std::size_t i = 0; i < large.size(); ++i)
        assert(std::isfinite(static_cast<const float*>(bounded.view().data)[i]));
    blur.parameter = 0;
    large[0] = -0.f;
    large[1] = std::numeric_limits<float>::signaling_NaN();
    const auto copy = engine.run(plane,{&blur,1});
    assert(!std::memcmp(copy.data(),large.data(),sizeof(large)));
    auto wrong = plane;
    wrong.dtype = DType::f64;
    rejects([&] { ImageEngine::infer_layout(wrong,{&blur,1}); });
    const Transform cast[] = {{Op::cast_f32},blur};
    assert(ImageEngine::infer_layout(wrong,cast).dtype == DType::f32);
    wrong = plane;
    wrong.spatial_rank = 1;
    rejects([&] { engine.run(wrong,{&blur,1}); });
    blur.op = Op::sobel;
    rejects([&] { engine.run(plane,{&blur,1}); });
    blur.op = Op::gaussian;
    blur.precision = static_cast<GaussianPrecision>(-1);
    rejects([&] { ImageEngine::infer_layout(plane,{&blur,1}); });
}

void measured_alternatives() {
    Pipeline<int> p;
    auto x = p.input();
    int trials[2]{};
    auto a = [&](auto args) { ++trials[0]; return *args.front() * 2; };
    auto b = [&](auto args) { ++trials[1]; return *args.front() + *args.front(); };
    auto node = p.variants("double", {x}, {a, b}, [](auto args) {
        return *args[0] < 0 ? "negative" : "nonnegative";
    });
    const auto plan = p.compile({node, node});
    for (int i = 0; i < 12; ++i) {
        assert((plan.run(std::array{i}) == std::vector{2 * i, 2 * i}));
        assert(trials[0] + trials[1] == i + 1);
    }
    assert(trials[0] && trials[1]);
    const auto before = trials[0];
    assert(plan.run(std::array{-1}).front() == -2);
    assert(plan.run(std::array{-2}).front() == -4);
    assert(trials[0] == before + 1 && trials[0] + trials[1] == 14);
    const auto explanation = plan.explain();
    assert(explanation.find("nonnegative") != std::string::npos);
    assert(explanation.find("samples=") != std::string::npos);
    assert(explanation.find("mean_ns=") != std::string::npos);
}

const CatalogEntry& entry(std::string_view name) {
    for (const auto& op : catalog_entries)
        if (op.name == name) return op;
    throw std::logic_error("missing pipeline catalog entry");
}

void catalog_dispatch() {
    const int previous = slimcv::get_num_threads();
#ifdef _OPENMP
    slimcv::set_num_threads(4);
#endif
    const int workers = slimcv::get_num_threads();
    std::vector<int> caps;
    int completed = 0;
    Pipeline<int> p;
    const auto x = p.input();
    const auto& prewitt = entry("filters.prewitt");
    // An unused result is still an observable call and must take the same
    // guarded route as a requested result, including on exceptions.
    p.catalog(prewitt, {x}, [&](auto args) {
        caps.push_back(slimcv::detail::worker_limit());
        const int n = *args.front();
        if (n == 2 || n == -2) throw std::domain_error("invalid image");
        return n;
    }, [](auto args) {
        const int n = *args.front();
        return n < 0 ? "" : n > 10 ? "gray:8x8" : "gray:4x4";
    });
    // A matching label alone must not enable dispatch on opaque functions.
    const auto result = p.call("filters.prewitt", {x}, [&](auto args) {
        assert(slimcv::detail::worker_limit() == workers);
        ++completed;
        return *args.front() + 1;
    });
    const auto plan = p.compile({result});
    const auto label = "catalog \"filters.prewitt\" effect=" + std::string(prewitt.effect) + " eligible=yes dispatch=";
    assert(plan.explain().find(label + "pending") != std::string::npos);
    assert(plan.run(std::array{-1}).front() == 0);
    assert(plan.explain().find(label + "ordered") != std::string::npos);
    assert(plan.explain().find("worker_budget") == std::string::npos);
    assert(plan.run(std::array{1}).front() == 2);
    assert(plan.explain().find(label + "adaptive") != std::string::npos);
    rejects<std::domain_error>([&] { plan.run(std::array{2}); });
    assert(slimcv::detail::worker_limit() == workers);
    rejects<std::domain_error>([&] { plan.run(std::array{-2}); });
    assert(plan.explain().find(label + "ordered") != std::string::npos);
    assert(completed == 2);
    assert(plan.run(std::array{3}).front() == 4);
    assert(plan.run(std::array{11}).front() == 12);
    assert(plan.run(std::array{4}).front() == 5);
    // The failed trial didn't count, fallback didn't consume a trial, and a
    // different runtime shape started with its own full-budget trial.
    assert((caps == std::vector{workers, workers, 1, workers, 1, workers, (workers + 1) / 2}));
    assert(completed == 5);
    assert((plan.explain().find("worker_budget") != std::string::npos) == (workers > 1));
    assert(slimcv::get_num_threads() == workers);
    slimcv::set_num_threads(previous);
}

void catalog_barriers() {
    int stage = 0;
    Pipeline<int> p([&](int n, std::span<const Transform> ops, ImageEngine&) {
        assert(ops.size() == 1);
        return 255 - n;
    });
    const auto x = p.input();
    const auto a = p.transform(x, {Op::invert});
    const auto before = p.parallel_pure("before", {x}, [&](auto) { return stage; });
    p.catalog(entry("draw.set_color"), {x}, [&](auto) { return ++stage; },
              [](auto) -> std::string { throw std::logic_error("guard on an ordered call"); });
    const auto after = p.parallel_pure("after", {x}, [&](auto) { return stage; });
    const auto b = p.transform(a, {Op::invert});
    const auto output = p.catalog(entry("morphology.erosion"), {b}, [](auto args) {
        return *args.front() + 1;
    }); // unsupported call form: no guard
    const auto plan = p.compile({before, after, output});
    assert((plan.run(std::array{5}) == std::vector{0, 1, 6}));
    const auto explanation = plan.explain();
    assert(explanation.find("eligible=no dispatch=ordered") != std::string::npos);
    assert(explanation.find("dispatch=adaptive") == std::string::npos);
    assert(explanation.find("worker_budget") == std::string::npos);
}

void native_branches() {
#ifdef _OPENMP
    slimcv::set_num_threads(2);
#endif
    const int workers = slimcv::get_num_threads();
    const auto caller = std::this_thread::get_id();
    Pipeline<int> p;
    auto x = p.input();
    auto branch = [&](Node input, int offset) {
        return p.parallel_pure("branch", {input}, [offset, workers](auto args) {
#ifdef _OPENMP
            assert(native_test::matches_worker_team(omp_get_num_threads(), workers));
#endif
            assert(slimcv::detail::worker_limit() == 1);
            if (*args[0] < 0) throw std::domain_error("negative");
            return *args[0] + offset;
        });
    };
    auto left = branch(branch(x, 1), 2);
    auto right = branch(branch(x, 3), 4);
    std::vector<int> caps;
    auto sum = p.pure("sum", {left, right}, [&](auto args) {
        assert(std::this_thread::get_id() == caller);
        caps.push_back(slimcv::detail::worker_limit());
        return *args[0] + *args[1];
    });
    int effects = 0;
    p.call("observe", {sum}, [&](auto) {
        assert(std::this_thread::get_id() == caller && slimcv::detail::worker_limit() == workers);
        return ++effects;
    });
    const auto plan = p.compile({sum});
    rejects<std::domain_error>([&] { plan.run(std::array{-1}); });
    assert(!effects && caps.empty());
    assert(plan.run(std::array{2}).front() == 14);
    assert(plan.run(std::array{3}).front() == 16);
    assert(effects == 2 && caps.size() == 2);
    assert(caps[0] == workers && caps[1] == 1);
    assert(slimcv::get_num_threads() == workers);
    slimcv::set_num_threads(1);
}
} // namespace

int main() {
    ownership_and_effects();
    fanout_and_lifetimes();
    fusion_boundaries();
    image_chain();
    fast_gaussian();
    measured_alternatives();
    catalog_dispatch();
    catalog_barriers();
    native_branches();
}
