#pragma once

#include "pipeline_batch.hpp"
#include "pipeline_cost.hpp"
#include "pipeline_resources.hpp"
#include "pipeline_tuning.hpp"
#include "worker_scope.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
#include <omp.h>
#endif

namespace slimcv::pipeline {

template<class V> using Fn = std::function<V(std::span<const V* const>)>;
template<class V> using Signature = std::function<std::string(std::span<const V* const>)>;
template<class V> using Chain = std::function<V(const V&, std::span<const Transform>, ImageEngine&)>;
template<class V> class Pipeline;
template<class V> class Plan;

// An image adapter promises ImageEngine semantics, including an owning copy
// for an empty chain. Both adapter callbacks run on the calling thread. A bulk
// callback may decline before converting inputs by returning an empty vector.
// For array adapters, rgb2gray starts a region: its last axis is channels,
// whereas other first operations see all axes as spatial. A shared value
// used both ways has two source indices, each with its own first operation.
// guarded_image additionally preserves repeated external reads (e.g. JS
// getters) unless the batch adapter has verified its inputs are ordinary data.
enum class ChainPolicy { opaque, image, guarded_image };
template<class V> using BatchChain = std::function<std::vector<V>(std::span<const V* const>, const ImageBatch&)>;

struct GuardResult {
    std::string key; // empty means ordered; otherwise include all semantic arguments
    std::size_t pixels = 0;
    std::size_t alignment = 1;
};
template<class V> using CatalogGuard = std::function<GuardResult(std::span<const V* const>)>;

// A handle pins only the identity of its builder, not its callbacks or values.
// IDs can only be minted for nodes already appended to that builder.
struct Node {
private:
    template<class> friend class Pipeline;
    struct Owner {};
    std::shared_ptr<const Owner> owner_;
    std::size_t id_;

    Node(const std::shared_ptr<const Owner>& owner, std::size_t id) : owner_(owner), id_(id) {}
};

namespace scheduler {

enum class Kind { input, constant, call, pure, parallel_pure, variants, transform };

inline const char* operation_name(Op op) {
    switch (op) {
    case Op::rgb2gray: return "rgb2gray";
    case Op::gaussian: return "gaussian";
    case Op::sobel: return "sobel";
    case Op::greater: return "greater";
    case Op::invert: return "invert";
    case Op::prewitt: return "prewitt";
    case Op::scharr: return "scharr";
    case Op::cast_f32: return "float32";
    case Op::cast_f64: return "float64";
    case Op::scale: return "scale";
    case Op::add: return "add";
    case Op::clamp: return "clamp";
    case Op::box_filter: return "box_filter";
    case Op::iir_gaussian: return "iir_gaussian";
    case Op::remap: return "remap";
    case Op::parabolic_envelope: return "parabolic_envelope";
    case Op::integral: return "integral";
    case Op::binary_pointwise: return "binary_pointwise";
    }
    throw std::invalid_argument("invalid pipeline transform");
}

inline OperatorInfo describe_op(Transform op) noexcept {
    if (!op.valid_precision()) return {};
    using P = Precision;
    auto native = [](Family family, double ops, double bytes, std::size_t halo = 0,
                     P precision = P::preserve, bool inplace = false,
                     Layout layout = Layout::preserve, bool tileable = true) {
        return OperatorInfo{family, ops, bytes, tileable, inplace, halo, Effect::pure, layout,
                            precision, ir::policy(family).schedule};
    };
    switch (op.op) {
    case Op::box_filter: {
        ir::Environment env;
        if (!env.held) return {};
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            !std::isfinite(op.parameter) || op.parameter < 0.0 || op.parameter > 100000.0)
            return {};
        const auto r = static_cast<std::size_t>(std::floor(op.parameter));
        return native(Family::separable, 8.0, 16.0, r, P::normalized, false, Layout::preserve, true);
    }
    case Op::iir_gaussian: {
        ir::Environment env;
        if (!env.held) return {};
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            !std::isfinite(op.parameter) || op.parameter < 0.0)
            return {};
        return native(Family::separable, 28.0, 16.0, 0, P::normalized, false, Layout::preserve, false);
    }
    case Op::remap:
        if ((op.border != Border::nearest && op.border != Border::reflect) ||
            (op.aux_dtype != DType::f32 && op.aux_dtype != DType::f64) ||
            op.aux_order < 0 || op.aux_order > 6)
            return {};
        return native(Family::geometric, 22.0, 20.0, 0, P::preserve, false, Layout::resampled, false);
    case Op::parabolic_envelope: {
        ir::Environment env;
        if (!env.held) return {};
        if (!std::isfinite(op.parameter) || op.parameter < 0.0)
            return {};
        return native(Family::separable, 20.0, 16.0, 0, P::preserve, false, Layout::preserve, false);
    }
    case Op::integral:
        return native(Family::separable, 4.0, 16.0, 0, P::f64, false, Layout::preserve, false);
    case Op::binary_pointwise:
        return native(Family::pointwise, 2.0, 12.0, 0,
                      op.aux_dtype == DType::f64 ? P::f64 : P::preserve, true, Layout::preserve, true);
    default:
        return describe(op);
    }
}

struct Ref {
    std::size_t id;
    std::size_t slot = 0;
};

// Catalog calls are still Kind::call: even a successful guard must not let
// pruning, fusion or native branch batching cross an ordinary call.
using Label = std::variant<std::string, CatalogEntry>;

template<class V> struct Record {
    Kind kind;
    Label label;
    std::vector<Ref> deps;
    Fn<V> fn;
    std::variant<Signature<V>, CatalogGuard<V>, V> metadata;
    std::vector<Fn<V>> choices;
    Transform transform{};

    Record(Kind kind, Label label = {}, std::vector<Ref> deps = {})
        : kind(kind), label(std::move(label)), deps(std::move(deps)) {}

    const CatalogEntry* catalog() const { return std::get_if<CatalogEntry>(&label); }

    bool guarded() const {
        if (const auto* guard = std::get_if<CatalogGuard<V>>(&metadata)) return bool(*guard);
        return bool(std::get<Signature<V>>(metadata));
    }

    template<class Visitor> void visit_functions(Visitor& visit) const {
        if (fn) visit(fn);
        for (const auto& choice : choices) visit(choice);
    }
};

inline const char* simd() {
#ifdef __wasm_simd128__
    return "wasm128";
#else
    return has_avx2() ? "avx2" : "scalar";
#endif
}

// The available SIMD backend is fixed for the lifetime of a process. Include it
// and the effective worker cap in every profile, even for a custom signature.
inline int worker_choice(int limit, std::size_t choice) {
    return choice == 0 ? limit : choice == 1 ? 1 : limit / 2 + limit % 2;
}

class Feedback {
    struct Timing {
        std::size_t samples = 0;
        double mean_ns = 0;
        WarmWindow::Reading warm;
    };
    struct WarmTrials {
        WarmWindow window;
        std::size_t completed = 0, consecutive = 0;
        bool streaming = false;

        void observe(Timing& timing, bool same_team, bool parallel, double elapsed) {
            ++completed;
            if (!same_team) consecutive = 0;
            const auto reading = window.observe(++consecutive, elapsed, streaming && parallel);
            if (reading.median >= 0) timing.warm = reading;
        }
    };
    struct Profile {
        GuardResult guard;
        int limit;
        std::string_view backend;
        std::vector<Timing> timings;
        std::size_t last = 0, preferred = 0;
        int model = 0;
        std::string stable_key;
        std::optional<std::size_t> hint, saved;
        std::size_t saved_generation = 0;
        std::optional<WarmTrials> warm;

        Profile(GuardResult args, int limit, std::string_view backend, std::size_t count,
                const CatalogEntry* trusted)
            : guard(std::move(args)), limit(limit), backend(backend), timings(count) {
            if (!trusted) return;
            const auto info = describe(*trusted);
            model = preferred_workers(info, guard.pixels, limit, guard.alignment);
            // Reductions also pay a fork and merge. Alternating teams on
            // each observation would time pool startup instead of the sum.
            if (guard.pixels >= slimcv::detail::parallel_min &&
                (info.ops_per_pixel > info.bytes_per_pixel || info.family == Family::reduction)) {
                warm = WarmTrials{};
                warm->streaming = model == 1 && info.ops_per_pixel <= info.bytes_per_pixel;
            }
            while (preferred < count && worker_choice(limit, preferred) != model) ++preferred;
            if (preferred == count) timings.emplace_back();
            stable_key = "catalog:" + std::string(trusted->name) + ":" + std::string(backend) + ":" +
                std::to_string(limit) + ":" + std::to_string(model) + ":" + std::to_string(guard.pixels) +
                ":" + std::to_string(guard.alignment) + ":" + guard.key;
            hint = load_choice(stable_key, timings.size());
        }

        int workers(std::size_t i) const { return i < 3 ? worker_choice(limit, i) : model; }

        bool trained(const Timing& t) const { return warm ? t.warm.median >= 0 : t.samples >= 3; }

        std::size_t best() const {
            const auto it = std::min_element(timings.begin(), timings.end(), [&](const auto& a, const auto& b) {
                return warm ? a.warm.score < b.warm.score : a.mean_ns < b.mean_ns;
            });
            // On a coarse clock a short parallel and serial call may both
            // measure zero. A tie isn't evidence for starting a team.
            if (warm && warm->streaming && timings[preferred].warm.score == it->warm.score) return preferred;
            return static_cast<std::size_t>(it - timings.begin());
        }

        std::size_t next() const {
            // A hint seeds the first trial, never locks in a budget. Retain
            // full/serial trials even when the model predicts little work.
            if (saved) {
                // Revisit one team per 64 groups, not one isolated cold run.
                constexpr auto period = 64 * WarmWindow::group;
                if (warm && warm->completed % period < WarmWindow::group)
                    return (warm->completed / period) % timings.size();
                return *saved;
            }
            if (warm) {
                if (hint && !trained(timings[*hint])) return *hint;
                if (!trained(timings[preferred])) return preferred;
                for (std::size_t i = 0; i < timings.size(); ++i)
                    if (!trained(timings[i])) return i;
            } else {
                if (hint && !timings[*hint].samples) return *hint;
                const auto least = std::min_element(timings.begin(), timings.end(), [](const auto& a, const auto& b) {
                    return a.samples < b.samples;
                });
                if (!trained(*least)) {
                    if (model && timings[preferred].samples == least->samples) return preferred;
                    return static_cast<std::size_t>(least - timings.begin());
                }
            }
            return best();
        }

        void observe(std::size_t choice, double elapsed) {
            auto& timing = timings[choice];
            timing.mean_ns += (elapsed - timing.mean_ns) / static_cast<double>(++timing.samples);
            if (warm) warm->observe(timing, choice == last, workers(choice) > 1, elapsed);
            last = choice;
            if (!model || !trained(timing)) return;
            if (!saved && !std::all_of(timings.begin(), timings.end(), [&](const auto& t) { return trained(t); }))
                return;
            const auto winner = best(); // never publish a scheduled challenger
            // A trained plan can outlive the store it was trained against.
            // Sample before saving so a racing switch cannot hide a missed write.
            const auto generation = tuning_generation();
            if (saved != winner || saved_generation != generation) {
                save_choice(stable_key, winner, timings.size());
                saved = winner;
                saved_generation = generation;
            }
        }
    };
    static constexpr std::size_t max_profiles = 16;
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<Profile>> profiles_; // most recently used first

public:
    // Plan copies share this observation, including attempts that threw.
    std::atomic<const char*> dispatch{"pending"};

    // Never hold a scheduler lock over user code, or repeat a call to time it.
    // An in-flight run may still safely complete after its profile is evicted.
    template<class Guard, class F> auto measure(Guard guard, int limit, std::size_t count,
                                               const CatalogEntry* trusted, F&& evaluate) {
        const auto backend = simd();
        std::shared_ptr<Profile> profile;
        std::size_t choice;
        {
            std::lock_guard lock(mutex_);
            auto it = std::find_if(profiles_.begin(), profiles_.end(), [&](const auto& p) {
                return p->limit == limit && p->backend == backend && p->guard.pixels == guard.pixels &&
                       p->guard.alignment == guard.alignment && p->guard.key == guard.key;
            });
            if (it == profiles_.end()) {
                // A direct adapter can lend a stack signature for lookup.
                // Own it only on insertion; move already-owned guard strings.
                GuardResult owned{std::string(std::move(guard.key)), guard.pixels, guard.alignment};
                profile = std::make_shared<Profile>(std::move(owned), limit, backend, count, trusted);
                if (profiles_.size() == max_profiles) profiles_.pop_back();
                profiles_.insert(profiles_.begin(), profile);
            } else {
                profile = *it;
                std::rotate(profiles_.begin(), it, it + 1);
            }
            choice = profile->next();
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto result = evaluate(choice, profile->workers(choice));
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        {
            std::lock_guard lock(mutex_);
            profile->observe(choice, elapsed);
        }
        return result;
    }

    void explain(std::ostream& out, bool tune_workers) const {
        std::lock_guard lock(mutex_);
        out << " profiles=" << profiles_.size();
        for (const auto& p : profiles_) {
            const auto label = [&](std::size_t index) {
                return tune_workers ? static_cast<std::size_t>(p->workers(index)) : index;
            };
            out << "\n    signature=" << std::quoted(p->guard.key) << " workers=" << p->limit
                << " simd=" << p->backend << (tune_workers ? " worker_budget" : " variant")
                << " selected=" << label(p->last) << " next=" << label(p->next());
            for (std::size_t i = 0; i < p->timings.size(); ++i) {
                const auto& timing = p->timings[i];
                out << " [" << label(i) << " samples=" << timing.samples
                    << " mean_ns=" << timing.mean_ns;
                if (timing.warm.median >= 0) out << " warm_median_ns=" << timing.warm.median;
                out << ']';
            }
            if (p->model) {
                out << " model_workers=" << p->model << " pixels=" << p->guard.pixels
                    << " alignment=" << p->guard.alignment;
                if (p->hint) out << " learned_workers=" << p->workers(*p->hint);
            }
        }
    }
};

struct Region {
    std::vector<std::size_t> ids;
    std::vector<Transform> ops;
    ImageEngine engine;
    Precision precision = Precision::unknown;
    std::atomic<std::size_t> in_place{0}, recycled{0};

    void append(std::size_t id, Transform transform, Precision output) {
        ids.push_back(id);
        ops.push_back(transform);
        precision = output;
    }

    void explain(std::ostream& out, std::size_t source) const {
        if (ops.empty()) out << "owning copy";
        else out << "chain length=" << ops.size();
        for (std::size_t i = 0; i < ops.size(); ++i) {
            const auto& op = ops[i];
            out << " [#" << ids[i] << ' ' << operation_name(op.op) << " deps=[#" << source << ']';
            if (op.op == Op::gaussian) {
                out << " sigma=" << op.parameter << " truncate=" << op.truncate
                    << " border=" << (op.border == Border::nearest ? "nearest" : "reflect")
                    << " precision=" << (op.precision == GaussianPrecision::fast ? "fast" : "precise");
            } else if (op.op == Op::greater) {
                out << " threshold=" << op.parameter;
            } else if (op.op == Op::scale || op.op == Op::add) {
                out << " value=" << op.parameter;
            } else if (op.op == Op::box_filter) {
                out << " radius=" << op.parameter
                    << " border=" << (op.border == Border::nearest ? "nearest" : "reflect");
            } else if (op.op == Op::iir_gaussian) {
                out << " sigma=" << op.parameter
                    << " border=" << (op.border == Border::nearest ? "nearest" : "reflect");
            } else if (op.op == Op::remap) {
                out << " order=" << op.aux_order
                    << " border=" << (op.border == Border::nearest ? "nearest" : "reflect")
                    << " cval=" << op.aux_cval;
            } else if (op.op == Op::parabolic_envelope) {
                out << " scale=" << op.parameter;
            } else if (op.op == Op::binary_pointwise) {
                const char* bname = op.binary_op == BinaryOp::sub ? "sub" : op.binary_op == BinaryOp::mul ? "mul"
                    : op.binary_op == BinaryOp::div ? "div" : op.binary_op == BinaryOp::min ? "min" : "max";
                out << " binary=" << bname;
            }
            out << " family=" << family_name(describe_op(op).family) << ']';
            source = ids[i];
        }
        out << " layout=spatial/" << (precision == Precision::f32 ? "f32" : precision == Precision::f64 ? "f64" :
              precision == Precision::boolean ? "bool" : precision == Precision::normalized ? "float" : "dynamic")
            << " inplace_runs=" << in_place.load(std::memory_order_relaxed)
            << " recycled_runs=" << recycled.load(std::memory_order_relaxed) << ' ' << engine.explain();
    }
};

// Only explicitly thread-safe native functions can share a batch. Exceptions
// must be caught inside the OpenMP region and propagated on its calling thread.
template<class F> void execute_batch(std::size_t size, const F& execute) {
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
    if (size > 1) {
        const int workers = static_cast<int>((std::min)(size, static_cast<std::size_t>(slimcv::detail::worker_limit())));
        if (workers > 1 && !omp_in_parallel()) {
            std::size_t first_failure = size;
            std::exception_ptr failure;
            const auto count = static_cast<std::ptrdiff_t>(size);
            #pragma omp parallel for num_threads(workers) schedule(static)
            for (std::ptrdiff_t i = 0; i < count; ++i) {
                try {
                    slimcv::detail::WorkerScope one_worker(1);
                    execute(static_cast<std::size_t>(i));
                } catch (...) {
                    #pragma omp critical(slimcv_pipeline_exception)
                    {
                        if (static_cast<std::size_t>(i) < first_failure) {
                            first_failure = static_cast<std::size_t>(i);
                            failure = std::current_exception();
                        }
                    }
                }
            }
            if (failure) std::rethrow_exception(failure);
            return;
        }
    }
#endif
    for (std::size_t i = 0; i < size; ++i) execute(i);
}

// A language adapter can return the single value without materializing a
// result vector. General plans still use the normal output collection path.
struct SingleInput {
    // A trusted adapter can check an owner once and pass the selected
    // budget straight to its native operation. Decline before acceptance.
    template<class V>
    static std::optional<V> try_catalog(const Plan<V>& plan, const V& input, auto execute) {
        const auto* step = plan.program_->unary;
        if (!step) return {};
        const auto* entry = step->record.catalog();
        if (!entry || !step->record.guarded()) return {};
        const auto limit = slimcv::detail::worker_limit();
        return execute(*entry, input, [&](auto signature, auto evaluate) {
            // Another invocation may start while the operation runs.
            step->feedback->dispatch.store("adaptive", std::memory_order_relaxed);
            if (limit == 1) return evaluate(1);
            return step->feedback->measure(signature(), limit, limit > 2 ? 3u : 2u, entry,
                [&](std::size_t, int workers) { return evaluate(workers); });
        });
    }

    template<class V>
    static V run(const Plan<V>& plan, const V& input, auto collect) {
        const auto& program = *plan.program_;
        if (program.unary) return program.invoke_unary(input);
        return collect(plan.run({std::addressof(input), 1}));
    }
};

} // namespace scheduler

template<class V> class Plan {
    friend class Pipeline<V>;
    friend struct scheduler::SingleInput;
    using Kind = scheduler::Kind;
    using Record = scheduler::Record<V>;
    using Ref = scheduler::Ref;
    using Args = std::span<const V* const>;

    struct Step {
        std::size_t id;
        Record record;
        std::size_t offset = 0, slot = 0, uses = 0;
        bool last_private_reader = false;
        std::unique_ptr<scheduler::Region> region;
        std::unique_ptr<scheduler::Feedback> feedback;

        Step(std::size_t id, const Record& source) : id(id), record(source) {
            if (record.kind == Kind::transform) region = std::make_unique<scheduler::Region>();
            else if (record.kind == Kind::pure || record.kind == Kind::variants || record.catalog())
                feedback = std::make_unique<scheduler::Feedback>();
        }

        V adaptive(Args args) const {
            const int limit = slimcv::detail::worker_limit();
            if (record.kind == Kind::pure && limit == 1) return record.fn(args);
            GuardResult guard;
            const CatalogEntry* trusted = nullptr;
            if (const auto* check = std::get_if<CatalogGuard<V>>(&record.metadata)) {
                if (*check) {
                    // Let adapters skip profiling work for a serial call using
                    // the same worker snapshot as the dispatch decision below.
                    slimcv::detail::WorkerScope scope(limit);
                    guard = (*check)(args);
                    trusted = record.catalog();
                }
            } else if (const auto& signature = std::get<Signature<V>>(record.metadata)) {
                guard.key = signature(args);
            }
            if (record.catalog()) {
                feedback->dispatch.store(guard.key.empty() ? "ordered" : "adaptive", std::memory_order_relaxed);
                if (guard.key.empty() || limit == 1) return record.fn(args);
            }
            const bool tune_workers = record.kind != Kind::variants;
            const auto choices = tune_workers ? (limit > 2 ? 3u : 2u) : record.choices.size();
            return feedback->measure(std::move(guard), limit, choices, trusted,
                                     [&](std::size_t choice, int workers) {
                if (!tune_workers) return record.choices[choice](args);
                slimcv::detail::WorkerScope scope(workers);
                return record.fn(args);
            });
        }

        V invoke(Args args, const Chain<V>& chain, resource::Store* resources) const {
            if (region) return chain(*args.front(), region->ops, region->engine);
            if (!feedback) return record.fn(args);
            if (!record.catalog()) return adaptive(args);
            // Even a non-default or ineligible registered call may reuse a
            // validated kernel resource. Its argument guard never elides it.
            resource::Scope scope(*resources);
            return adaptive(args);
        }
    };

    struct Batch {
        std::vector<Step> steps;
        std::size_t release_end = 0, sources = 0;
        std::unique_ptr<ImageBatch> images;
        std::unique_ptr<scheduler::Region> prefix;
    };
    struct Output {
        Ref source;
        bool move;
    };
    struct Release {
        std::size_t slot;
        bool retain = false;
    };
    struct Literal {
        std::size_t id;
        V value;
        bool folded;
    };
    struct AuxRecord {
        Transform transform;
        V owner;
    };
    struct Program {
        std::vector<std::size_t> inputs;
        std::vector<Literal> constants;
        std::vector<AuxRecord> aux_records;
        std::vector<Output> outputs;
        std::vector<Batch> batches;
        std::vector<Release> releases;
        Chain<V> chain;
        BatchChain<V> bulk;
        std::shared_ptr<resource::Store> resources;
        scheduler::Region* first_image = nullptr; // only for a single linear input-to-output path
        const Step* unary = nullptr;
        bool native = false, image_fanout = false;
        std::size_t pruned = 0, peak_slots = 0, max_args = 0, cse = 0, casts = 0, folded = 0;
        std::size_t clamps = 0, predicates = 0, inversions = 0, copies = 0;

        std::size_t fixed_slots() const { return inputs.size() + constants.size(); }
        scheduler::Region* direct() const noexcept { return unary ? unary->region.get() : nullptr; }
        scheduler::Region& image_region(std::size_t i) const { return *batches[i].steps.front().region; }

        V invoke_unary(const V& input) const {
            const V* arg = std::addressof(input);
            return unary->invoke({&arg, 1}, chain, resources.get());
        }
    };
    std::shared_ptr<const Program> program_;

    // Bounds on non-NaN pixels after a clamp. The grid endpoints are exact
    // in both image precisions. Round *out* after each instruction, so even
    // directed rounding at execution cannot invalidate a proof. The product
    // of two grid coordinates and its rounding bias fit in a signed int.
    struct UnitRange {
        static constexpr int shift = 15, one = 1 << shift;
        int low = 0, high = one + 1;

        bool bounded() const { return low >= 0 && high <= one; }

        UnitRange after(Op op, std::uint64_t bits) const {
            if (!bounded()) return op == Op::clamp ? UnitRange{0, one} : UnitRange{};
            switch (op) {
            case Op::clamp: case Op::cast_f32: case Op::cast_f64: return *this;
            case Op::invert: return {one - high, one - low};
            case Op::scale: case Op::add: break;
            default: return {};
            }

            // Enclose the magnitude of a gain or bias without evaluating
            // the literal (including signaling NaNs) or assuming an FP mode.
            constexpr auto sign = std::bit_cast<std::uint64_t>(-0.0);
            constexpr auto hidden = std::uint64_t{1} << 52;
            const auto magnitude = bits & ~sign;
            if (magnitude > std::bit_cast<std::uint64_t>(1.0)) return {};
            if (!magnitude) return op == Op::scale ? UnitRange{0, 0} : *this;
            const auto right = 52 + 1023 - shift - (magnitude >> 52);
            const auto significand = hidden | (magnitude & (hidden - 1));
            const int lo = right > 52 ? 0 : static_cast<int>(significand >> right);
            const int hi = right > 52 ? 1 : 1 + static_cast<int>((significand - 1) >> right);
            if (op == Op::add)
                return bits & sign ? UnitRange{low - hi, high - lo} : UnitRange{low + lo, high + hi};
            if (bits & sign) return {};
            return {low * lo / one, (high * hi + one - 1) / one};
        }
    };

    // Keep compilation metadata separate from the captured graph. In
    // particular, copying a plan must never re-capture a language callback.
    struct Value {
        std::size_t canonical = 0, source = std::dynamic_extent, uses = 0, last = 0, location = 0;
        Precision precision = Precision::unknown;
        bool observed = false, escapes = false, copy = false, constant = false;
        UnitRange range;
    };

    struct Compiler {
        Program& program;
        const std::vector<Record>& records;
        ChainPolicy policy;
        std::vector<Value> values;
        std::vector<const V*> arguments;

        Compiler(Program& p, const std::vector<Record>& nodes, ChainPolicy policy)
            : program(p), records(nodes), policy(policy), values(nodes.size()) {}

        bool adapter_rgb(const Transform& op) const {
            return !program.native && policy != ChainPolicy::opaque && op.op == Op::rgb2gray;
        }

        bool live(std::size_t id) const { return values[id].uses || records[id].kind == Kind::call; }

        // A value passed to any callback, or kept across a callback, must not
        // become an observable alias of another such expression.
        void mark(const std::vector<Ref>& outputs) {
            for (auto out : outputs) {
                values[out.id].observed = true;
                ++values[out.id].uses;
            }
            auto barrier = records.size();
            for (std::size_t i = records.size(); i-- > 0;) {
                auto& value = values[i];
                value.canonical = i;
                const auto& node = records[i];
                if (node.kind == Kind::input) continue;
                if (!live(i)) {
                    ++program.pruned;
                    continue;
                }
                value.escapes = value.observed || value.last >= barrier;
                if (node.kind == Kind::constant) continue;
                const bool callback = node.kind != Kind::transform;
                if (callback) barrier = i;
                for (auto dep : node.deps) {
                    auto& source = values[dep.id];
                    source.observed |= callback;
                    source.last = (std::max)(source.last, i);
                    ++source.uses;
                }
            }
        }

        void literal(std::size_t id, V value, bool folded) {
            values[id].constant = true;
            values[id].location = program.constants.size();
            program.constants.push_back({id, std::move(value), folded});
            if (folded) ++program.folded;
        }

        bool fold(std::size_t id, const Record& node) {
            // Unknown objects (in particular Python/JS results) may be mutable
            // even for a pure function. A zero-argument callback isn't a literal.
            if constexpr (std::is_arithmetic_v<V> || std::is_enum_v<V> || std::is_same_v<V, std::string>) {
                if (node.kind != Kind::pure || node.deps.empty() || node.guarded()) return false;
                arguments.clear();
                for (auto dep : node.deps) {
                    const auto& value = values[dep.id];
                    if (!value.constant) return false;
                    arguments.push_back(std::addressof(program.constants[value.location].value));
                }
                std::optional<V> result;
                try {
                    result.emplace(node.fn(arguments));
                } catch (...) {
                    // Speculation must not move a throw ahead of effects or
                    // freeze a transient failure. Leave its ordered evaluation.
                    return false;
                }
                literal(id, std::move(*result), true);
                return true;
            }
            return false;
        }

        static bool floating(Precision precision) {
            return precision == Precision::f32 || precision == Precision::f64 || precision == Precision::normalized;
        }

        static std::uint64_t parameter_key(const Transform& op) {
            // Compare encodings, never floats: even probing a signaling NaN
            // during compilation could trap. Only a comparison treats both
            // signs of zero alike; arithmetic keeps the exact parameter.
            const auto bits = std::bit_cast<std::uint64_t>(op.parameter);
            switch (op.op) {
            case Op::greater: return bits == std::bit_cast<std::uint64_t>(-0.0) ? 0 : bits;
            case Op::gaussian: case Op::scale: case Op::add:
            case Op::box_filter: case Op::iir_gaussian: case Op::parabolic_envelope: return bits;
            case Op::remap: return std::bit_cast<std::uint64_t>(op.aux_cval);
            default: return 0;
            }
        }

        // On Boolean pixels only, t >= 1 is always false and t < 0 is
        // always true. Exclude unordered comparisons and negative subnormals:
        // the latter may compare as -0 under denormals-are-zero controls.
        static bool constant_predicate(std::uint64_t bits) {
            constexpr auto sign = std::bit_cast<std::uint64_t>(-0.0);
            constexpr auto minimum = std::bit_cast<std::uint64_t>((std::numeric_limits<double>::min)());
            constexpr auto infinity = std::bit_cast<std::uint64_t>(std::numeric_limits<double>::infinity());
            const auto magnitude = bits & ~sign;
            return magnitude <= infinity && magnitude >= (bits & sign ? minimum : std::bit_cast<std::uint64_t>(1.0));
        }

        // Bypass only this edge. Other readers may still need the original
        // pixels. Never bypass the first validation or follow an owning copy
        // as though it still represented its builder's operation.
        std::size_t predicate_source(std::size_t id, std::size_t barrier, bool unit, bool constant) const {
            while (!values[id].copy && values[id].source >= barrier) {
                const auto source = values[id].source;
                const auto input = values[source].precision;
                const auto& op = records[id].transform;
                if (floating(input)) {
                    // The comparison already promotes to double. Narrowing,
                    // unlike widening, can change which side of t a pixel is on.
                    if (op.op != Op::cast_f64 && !(unit && op.op == Op::clamp)) break;
                } else if (!constant || input != Precision::boolean ||
                           (op.op != Op::invert && !(op.op == Op::greater && constant_predicate(parameter_key(op))))) {
                    break;
                }
                id = source;
            }
            return id;
        }

        void rewrite() {
            using Key = std::tuple<std::size_t, Op, Border, GaussianPrecision, std::uint64_t, std::uint64_t,
                                   BinaryOp, const void*, const void*, DType, int>;
            std::map<Key, std::size_t> expressions;
            std::size_t barrier = 0;
            for (std::size_t i = 0; i < records.size(); ++i) {
                const auto& node = records[i];
                auto& value = values[i];
                if (node.kind == Kind::input) {
                    value.location = program.inputs.size();
                    program.inputs.push_back(i);
                    continue;
                }
                if (!live(i)) continue;
                if (node.kind == Kind::constant) {
                    literal(i, std::get<V>(node.metadata), false);
                    continue;
                }
                if (node.kind != Kind::transform) {
                    if (fold(i, node)) continue;
                    expressions.clear();
                    barrier = i + 1;
                    continue;
                }

                const auto source = values[node.deps.front().id].canonical;
                value.source = source;
                if (policy == ChainPolicy::opaque) continue;
                const auto& parent = values[source];
                const bool local = source >= barrier && records[source].kind == Kind::transform;
                const auto input = local ? parent.precision : Precision::unknown;
                const auto& op = node.transform;
                const auto info = scheduler::describe_op(op);
                if (info.effect != Effect::pure ||
                    (op.precision == GaussianPrecision::fast && input == Precision::f64) ||
                    (input == Precision::boolean && op.op != Op::greater && op.op != Op::invert &&
                     op.op != Op::integral && op.op != Op::remap)) {
                    expressions.clear();
                    barrier = i + 1;
                    continue;
                }
                value.precision = info.precision;
                if (value.precision == Precision::preserve ||
                    (value.precision == Precision::normalized && (input == Precision::f32 || input == Precision::f64)))
                    value.precision = input;
                // A successful float-only operation proves its output type,
                // not its input type. The first validation must still run.
                if (value.precision == Precision::unknown &&
                    (op.op == Op::clamp || op.op == Op::scale || op.op == Op::add))
                    value.precision = Precision::normalized;
                auto parameter = parameter_key(op);
                const auto range = local ? parent.range : UnitRange{};
                value.range = range.after(op.op, parameter);

                if (policy == ChainPolicy::guarded_image && !local) continue;
                // For 0 <= t < 1, (mask > t) == mask and (clamp(x) > t) == (x > t),
                // including unordered x. Negative and NaN encodings sort above 1.
                const bool unit_threshold = op.op == Op::greater && parameter < std::bit_cast<std::uint64_t>(1.0);
                std::size_t equivalent;
                if ((op.op == Op::cast_f32 && input == Precision::f32) ||
                    (op.op == Op::cast_f64 && input == Precision::f64) ||
                    (op.op == Op::clamp && range.bounded()) || (unit_threshold && input == Precision::boolean)) {
                    equivalent = source;
                } else if (op.op == Op::invert && input == Precision::boolean && !parent.copy &&
                           parent.source >= barrier && records[source].transform.op == Op::invert) {
                    equivalent = parent.source;
                } else {
                    if (op.op == Op::greater && local) {
                        const bool constant = input == Precision::boolean && constant_predicate(parameter);
                        value.source = predicate_source(source, barrier, unit_threshold, constant);
                        // Canonicalize only the CSE key, not the executable threshold.
                        if (constant) parameter = (parameter & std::bit_cast<std::uint64_t>(-0.0)) |
                                                  std::bit_cast<std::uint64_t>(1.0);
                    }
                    const bool gaussian = op.op == Op::gaussian;
                    const bool has_border = gaussian || op.op == Op::box_filter || op.op == Op::iir_gaussian || op.op == Op::remap;
                    const bool has_aux = op.op == Op::remap || op.op == Op::binary_pointwise;
                    const auto [it, fresh] = expressions.try_emplace(
                        Key{value.source, op.op, has_border ? op.border : Border::nearest, op.precision,
                            parameter, gaussian ? std::bit_cast<std::uint64_t>(op.truncate) : 0,
                            op.op == Op::binary_pointwise ? op.binary_op : BinaryOp::sub,
                            has_aux ? op.aux_a : nullptr, op.op == Op::remap ? op.aux_b : nullptr,
                            has_aux ? op.aux_dtype : DType::f64, op.op == Op::remap ? op.aux_order : 1}, i);
                    if (fresh) continue;
                    equivalent = it->second;
                    ++program.cse;
                }
                auto& shared = values[equivalent];
                if (value.escapes && shared.escapes) {
                    value.copy = true;
                    value.source = equivalent;
                } else {
                    value.canonical = equivalent;
                    shared.escapes |= value.escapes;
                    shared.observed |= value.observed;
                }
            }
        }

        // Recount after aliases, copies and folding. Duplicate arguments and
        // repeated roots are separate readers of one physical value.
        void recount(const std::vector<Ref>& outputs) {
            for (auto& value : values) value.uses = 0;
            for (auto out : outputs) ++values[values[out.id].canonical].uses;
            for (std::size_t i = records.size(); i-- > 0;) {
                const auto& node = records[i];
                const auto& value = values[i];
                // Only originally reachable transforms have a source. Count
                // removed operations, not matches: a shared inner invert or
                // clamp may survive, and an escaping alias still needs a copy.
                if (value.source != std::dynamic_extent && (!value.uses || value.copy)) {
                    if (node.transform.op == Op::cast_f32 || node.transform.op == Op::cast_f64) ++program.casts;
                    if (node.transform.op == Op::clamp) ++program.clamps;
                    if (node.transform.op == Op::greater) ++program.predicates;
                    if (node.transform.op == Op::invert) ++program.inversions;
                    if (value.uses) ++program.copies;
                }
                if (value.constant || !live(i)) continue;
                if (node.kind == Kind::transform) ++values[value.source].uses;
                else for (auto dep : node.deps) ++values[values[dep.id].canonical].uses;
            }

            // Fold operands can dwarf the surviving result. Rebuild just the
            // borrowed literal slots, moving values without requiring assignment.
            if (!program.folded) return;
            auto& constants = program.constants;
            const auto kept = static_cast<std::size_t>(std::count_if(constants.begin(), constants.end(),
                [&](const Literal& literal) { return values[literal.id].uses != 0; }));
            if (kept == constants.size()) return;
            std::vector<Literal> active;
            active.reserve(kept);
            for (auto& literal : constants) {
                auto& value = values[literal.id];
                if (!value.uses) {
                    value.constant = false;
                    continue;
                }
                value.location = active.size();
                active.push_back(std::move(literal));
            }
            constants = std::move(active);
        }

        static bool blur_prefix(std::span<const Transform> ops) {
            if (!ops.empty() && ops.front().op == Op::rgb2gray) ops = ops.subspan(1);
            return ops.size() == 1 && ops.front().op == Op::gaussian && describe(ops.front()).halo;
        }

        // A builder may declare all the gradients before any thresholds.
        // Pair them by dependency, not capture adjacency, only within a closed
        // group of private, single-use derivatives of the same validated blur.
        // A repeated derivative must not be replayed on a batch fallback.
        std::size_t mask_group_end(std::size_t blur, std::size_t first) const {
            auto remaining = values[blur].uses;
            for (auto i = first; i < records.size(); ++i) {
                const auto& node = records[i];
                const auto& value = values[i];
                if (node.kind == Kind::input || value.constant || !live(i)) continue;
                if (node.kind != Kind::transform || value.copy) break;
                if (value.source == blur && !value.escapes && value.uses == 1 &&
                    describe(node.transform).family == Family::stencil) continue;
                if (node.transform.op != Op::greater || value.source < first ||
                    values[value.source].source != blur) break;
                if (!--remaining) return i + 1;
            }
            return 0;
        }

        void schedule(const Chain<V>& chain, const BatchChain<V>& bulk) {
            auto& batches = program.batches;
            std::vector<std::size_t> manual;
            std::size_t previous = records.size(), mask_end = 0;
            for (std::size_t i = 0; i < records.size(); ++i) {
                const auto& node = records[i];
                auto& value = values[i];
                if (value.constant) value.location += program.inputs.size();
                if (node.kind == Kind::input || value.constant || !live(i)) continue;
                const bool image = node.kind == Kind::transform;
                if (image) {
                    if (const auto* aux = std::get_if<V>(&node.metadata))
                        program.aux_records.push_back({node.transform, *aux});
                }
                if (image && bulk && i >= mask_end && previous == value.source && values[previous].uses > 1 &&
                    !values[previous].escapes && records[previous].kind == Kind::transform &&
                    records[previous].transform.op == Op::gaussian && batches.back().steps.size() == 1 &&
                    blur_prefix(batches.back().steps.front().region->ops))
                    mask_end = mask_group_end(previous, i);
                const bool pair_gradient = i < mask_end;
                if (pair_gradient && node.transform.op != Op::greater) continue;
                const auto source = pair_gradient ? values[value.source].source : value.source;
                // Outside a proven mask group, fuse only consecutive operations:
                // a failed branch must not jump ahead of an earlier validation.
                if (image && !adapter_rgb(node.transform) && previous == source && values[previous].uses == 1 &&
                    records[previous].kind == Kind::transform && !values[previous].copy && !value.copy) {
                    auto& step = batches.back().steps.back();
                    step.region->append(i, node.transform, value.precision);
                    step.id = i;
                    value.location = batches.size() - 1;
                    previous = i;
                    continue;
                }

                auto batch = batches.size();
                if (node.kind == Kind::parallel_pure) {
                    std::size_t ready = 0;
                    for (auto dep : node.deps) {
                        const auto id = values[dep.id].canonical;
                        if (records[id].kind != Kind::input && !values[id].constant)
                            ready = (std::max)(ready, values[id].location + 1);
                    }
                    auto it = std::lower_bound(manual.begin(), manual.end(), ready);
                    if (it == manual.end()) manual.push_back(batch);
                    else batch = *it;
                } else {
                    manual.clear();
                    if (image && bulk && !value.copy && !batches.empty()) {
                        const auto& last = batches.back().steps.back();
                        if (last.region && !last.region->ops.empty() &&
                            (records[source].kind == Kind::input || values[source].constant ||
                             values[source].location < batch - 1)) --batch;
                    }
                }
                if (batch == batches.size()) batches.emplace_back();
                auto& step = batches[batch].steps.emplace_back(i, node);
                if (image) {
                    if (!program.chain) program.chain = chain;
                    step.record.deps.front().id = source;
                    if (pair_gradient)
                        step.region->append(value.source, records[value.source].transform, values[value.source].precision);
                    if (!value.copy) step.region->append(i, node.transform, value.precision);
                    else step.region->precision = value.precision;
                } else {
                    for (auto& dep : step.record.deps) dep.id = values[dep.id].canonical;
                    if (node.catalog() && !program.resources)
                        program.resources = std::make_shared<resource::Store>();
                }
                value.location = batch;
                previous = i;
            }
        }

        void branches(const BatchChain<V>& bulk) {
            auto& batches = program.batches;
            for (std::size_t b = 0; b < batches.size(); ++b) {
                auto& batch = batches[b];
                if (batch.steps.size() < 2 || !batch.steps.front().region) continue;
                if (!program.bulk) program.bulk = bulk;
                batch.images = std::make_unique<ImageBatch>();
                const auto first = batch.steps.front().record.deps.front().id;
                // A private Gaussian (optionally RGB and/or one shared
                // derivative) may stream into masks or materialize once.
                if (b && batches[b-1].steps.size() == 1 && values[first].uses == batch.steps.size() &&
                    std::all_of(batch.steps.begin(), batch.steps.end(), [&](const auto& step) {
                        // An RGB tail must consume the shape *after* the prefix.
                        return step.record.deps.front().id == first && !adapter_rgb(step.region->ops.front());
                    })) {
                    auto& parent = batches[b-1].steps.front();
                    const auto shareable = [&](std::span<const Transform> ops) {
                        const bool derivative = !ops.empty() && describe(ops.back()).family == Family::stencil;
                        if (blur_prefix(derivative ? ops.first(ops.size() - 1) : ops)) {
                            return !values[first].escapes &&
                                std::all_of(batch.steps.begin(), batch.steps.end(), [derivative](const auto& step) {
                                    const auto& tail = step.region->ops;
                                    return tail.back().op == Op::greater && (derivative ? tail.size() == 1 :
                                        tail.size() == 2 && describe(tail.front()).family == Family::stencil);
                                });
                        }
                        return !ops.empty() && ops.size() <= 8 && std::all_of(ops.begin(), ops.end(), [](Transform op) {
                            return describe(op).family == Family::pointwise;
                        });
                    };
                    if (parent.id == first && parent.region && shareable(parent.region->ops)) {
                        batch.prefix = std::move(parent.region);
                        batch.images->set_prefix(batch.prefix->ops, batch.prefix->engine);
                        const auto root = parent.record.deps.front().id;
                        for (auto& step : batch.steps) step.record.deps.front().id = root;
                        values[root].uses += batch.steps.size() - 1;
                        batches[b-1].steps.clear();
                    }
                }
                std::map<std::pair<std::size_t, bool>, std::size_t> sources;
                for (auto& step : batch.steps) {
                    const auto id = step.record.deps.front().id;
                    const auto& ops = batch.prefix ? batch.prefix->ops : step.region->ops;
                    const auto key = std::pair{id, adapter_rgb(ops.front())};
                    step.offset = sources.try_emplace(key, sources.size()).first->second;
                    batch.images->append(step.offset, step.region->ops, step.region->engine);
                }
                batch.sources = sources.size();
            }
            std::erase_if(batches, [](const Batch& batch) { return batch.steps.empty(); });
        }

        void image_path() {
            if (policy == ChainPolicy::opaque || program.inputs.size() != 1 || program.batches.empty()) return;
            if (program.outputs.size() != 1) {
                // Every live step must be a transform rooted in the sole input.
                // Immutable backends cannot reinterpret spatial axes as RGB.
                if (!program.constants.empty() || std::ranges::any_of(program.outputs,
                        [](const Output& out) { return out.source.slot == 0; })) return;
                for (const auto& batch : program.batches) {
                    for (const auto& step : batch.steps) {
                        if (!step.region) return;
                        const auto& ops = batch.prefix ? batch.prefix->ops : step.region->ops;
                        if (step.record.deps.front().slot && !ops.empty() && adapter_rgb(ops.front())) return;
                    }
                }
                program.image_fanout = true;
                return;
            }
            // A rank-changing adapter boundary can interrupt an otherwise direct
            // chain. No calls, side branches or additional roots may be bypassed.
            std::size_t slot = 0;
            for (const auto& batch : program.batches) {
                if (batch.steps.size() != 1) return;
                const auto& step = batch.steps.front();
                if (!step.region || step.region->ops.empty() || step.record.deps.front().slot != slot ||
                    (slot && !adapter_rgb(step.region->ops.front()))) return;
                slot = step.slot;
            }
            if (program.outputs.front().source.slot == slot)
                program.first_image = &program.image_region(0);
        }

        void allocate(const std::vector<Ref>& outputs) {
            const auto fixed = program.fixed_slots();
            std::vector<std::size_t> free;
            for (auto& batch : program.batches) {
                std::size_t offset = 0;
                const auto begin = program.releases.size();
                for (auto& step : batch.steps) {
                    if (!batch.images) {
                        step.offset = offset;
                        offset += step.record.deps.size();
                    }
                    const bool native = program.native && step.region && !batch.images;
                    for (auto& dep : step.record.deps) {
                        auto& parent = values[dep.id];
                        dep.slot = parent.location;
                        if (--parent.uses || dep.slot < fixed) continue;
                        const bool private_image = program.native && !parent.observed &&
                                                   records[dep.id].kind == Kind::transform;
                        step.last_private_reader = native && private_image;
                        program.releases.push_back({dep.slot, private_image});
                    }
                    step.uses = values[step.id].uses;
                    if (step.uses) {
                        if (free.empty()) {
                            step.slot = fixed + program.peak_slots++;
                        } else {
                            auto& previous = program.releases[free.back()];
                            free.pop_back();
                            previous.retain &= native;
                            step.slot = previous.slot;
                        }
                        values[step.id].location = step.slot;
                    }
                }
                batch.release_end = program.releases.size();
                for (auto i = begin; i < batch.release_end; ++i) free.push_back(i);
                program.max_args = (std::max)(program.max_args, batch.images ? batch.sources : offset);
            }
            for (auto i : free) program.releases[i].retain = false;
            program.outputs.reserve(outputs.size());
            for (auto out : outputs) {
                auto& value = values[values[out.id].canonical];
                out.slot = value.location;
                const bool last = --value.uses == 0;
                program.outputs.push_back({out, last && out.slot >= fixed});
            }
        }
    };

    Plan(const std::vector<Record>& records, const std::vector<Ref>& outputs,
         const Chain<V>& chain, const BatchChain<V>& bulk, ChainPolicy policy, bool native) {
        auto program = std::make_shared<Program>();
        program->native = native;
        Compiler compiler(*program, records, policy);
        compiler.mark(outputs);
        compiler.rewrite();
        compiler.recount(outputs);
        compiler.schedule(chain, bulk);
        if (bulk) compiler.branches(bulk);
        compiler.allocate(outputs);
        compiler.image_path();
        // Only the sole live step may bypass the slot frame. A catalog call
        // can also be live for its effects with the input as the actual output.
        if (program->inputs.size() == 1 && program->outputs.size() == 1 &&
            program->batches.size() == 1 && program->batches.front().steps.size() == 1) {
            const auto& step = program->batches.front().steps.front();
            const auto& deps = step.record.deps;
            if (program->first_image ||
                (step.record.catalog() && step.uses && deps.size() == 1 && deps.front().slot == 0))
                program->unary = &step;
        }
        program_ = std::move(program);
    }

    static void native_step(const Step& step, const Image& input, std::span<std::optional<Image>> slots,
                            std::size_t fixed) requires std::is_same_v<V, Image> {
        auto& region = *step.region;
        auto& output = slots[step.slot - fixed];
        const auto view = input.view();
        if (step.last_private_reader && !region.ops.empty() && input.unique() &&
            ImageEngine::can_run_inplace(view, region.ops)) {
            auto& source = slots[step.record.deps.front().slot - fixed];
            region.engine.run_inplace(view, region.ops, source->data());
            output.emplace(std::move(*source));
            source.reset();
            region.in_place.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (output) {
            const auto want = ImageEngine::infer_layout(view, region.ops);
            const auto have = output->view();
            if (have.dtype == want.dtype && have.channels == want.channels &&
                have.rank() == want.rank() && have.shape() == want.shape()) {
                region.engine.run_into(view, region.ops, output->data());
                region.recycled.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            output.reset();
        }
        output.emplace(region.engine.run(view, region.ops));
    }

public:
    // The raw engine API is only valid for an uninterrupted chain.
    std::span<const Transform> image_chain() const noexcept {
        if (const auto* direct = program_->direct()) return direct->ops;
        return {};
    }

    // Borrow the compiled schedule without invoking its language adapters.
    // Slot zero is the input. Visit each shared prefix once, then its consumers;
    // an empty span denotes a copy (an alias for immutable images).
    class ImageChains {
        friend class Plan;
        const Program& program_;
        explicit ImageChains(const Program& program) : program_(program) {}

    public:
        std::size_t slot_count() const { return program_.peak_slots + 2; } // input and batch prefix
        std::size_t size() const { return program_.outputs.size(); }
        std::size_t output_slot(std::size_t i) const { return program_.outputs.at(i).source.slot; }

        void visit(auto&& chain, auto&& release) const {
            const auto prefix = program_.peak_slots + 1;
            std::size_t released = 0;
            for (const auto& batch : program_.batches) {
                if (batch.prefix)
                    chain(batch.steps.front().record.deps.front().slot, prefix,
                          std::span<const Transform>(batch.prefix->ops));
                for (const auto& step : batch.steps)
                    chain(batch.prefix ? prefix : step.record.deps.front().slot, step.slot,
                          std::span<const Transform>(step.region->ops));
                if (batch.prefix) release(prefix);
                while (released < batch.release_end) release(program_.releases[released++].slot);
            }
        }
    };

    ImageChains image_chains() const {
        if (!program_->image_fanout && !program_->direct())
            throw std::invalid_argument("expected one input and only explicit image transform outputs");
        return ImageChains(*program_);
    }

    ImageEngine& image_engine() const {
        if (auto* direct = program_->direct()) return direct->engine;
        throw std::invalid_argument("expected a single input-to-output image chain");
    }

    // A direct array adapter classifies its input by the first region, but
    // must qualify and write the destination against the entire linear path.
    std::span<const Transform> image_input_ops() const noexcept {
        if (const auto* first = program_->first_image) return first->ops;
        return {};
    }

    View image_output_spec(View input) const {
        const auto ops = image_input_ops();
        if (ops.empty()) throw std::invalid_argument("expected a single input-to-output image chain");
        auto spec = ImageEngine::output_spec(input, ops);
        for (std::size_t i = 1; i < program_->batches.size(); ++i)
            spec = ImageEngine::infer_layout(as_rgb(spec), program_->image_region(i).ops);
        return spec;
    }

    void run_image_into(View input, void* output) const {
        if (auto* direct = program_->direct()) {
            if (input.data == output) direct->engine.run_inplace(input, direct->ops, output);
            else direct->engine.run_into(input, direct->ops, output);
            return;
        }

        // Later engines only see the intermediate, not the original input.
        // Reject even partial aliases before materializing the first region.
        auto target = image_output_spec(input);
        target.data = output;
        ImageEngine::output_spec(target, {});
        const auto dst = reinterpret_cast<std::uintptr_t>(output);
        const auto bytes = ImageEngine::byte_size(target);
        const auto overlaps = [&](const void* data, std::size_t size) {
            const auto src = reinterpret_cast<std::uintptr_t>(data);
            return src <= dst ? dst - src < size : src - dst < bytes;
        };
        if (overlaps(input.data, ImageEngine::byte_size(input)))
            throw std::invalid_argument("image output must not overlap the input");
        const auto ops = image_input_ops();
        if (overlaps(ops.data(), ops.size_bytes()))
            throw std::invalid_argument("image output must not overwrite execution descriptors");

        auto& first = *program_->first_image;
        auto intermediate = first.engine.run(input, first.ops);
        for (std::size_t i = 1; i < program_->batches.size(); ++i) {
            auto& region = program_->image_region(i);
            const auto rgb = as_rgb(intermediate.view());
            if (i + 1 == program_->batches.size()) region.engine.run_into(rgb, region.ops, output);
            else intermediate = region.engine.run(rgb, region.ops);
        }
    }

    // Copies share immutable instructions, immutable literals, measurements
    // and resources. All pointers, writable images and lifetimes are run-local.
    std::vector<V> run(std::span<const V> inputs) const {
        const auto& program = *program_;
        if (inputs.size() != program.inputs.size())
            throw std::invalid_argument("pipeline input count mismatch");
        std::vector<V> results;
        results.reserve(program.outputs.size());
        if (program.unary) {
            results.emplace_back(program.invoke_unary(inputs.front()));
            return results;
        }
        const auto fixed = program.fixed_slots();
        std::vector<std::optional<V>> slots(program.peak_slots);
        std::vector<const V*> args(program.max_args);
        const auto read = [&](std::size_t slot) -> const V* {
            if (slot < inputs.size()) return inputs.data() + slot;
            if (slot < fixed) return std::addressof(program.constants[slot - inputs.size()].value);
            return std::addressof(*slots[slot - fixed]);
        };
        std::size_t released = 0;
        for (const auto& batch : program.batches) {
            for (const auto& step : batch.steps) {
                auto offset = step.offset;
                for (auto dep : step.record.deps) args[offset++] = read(dep.slot);
            }
            if (batch.images) {
                auto images = program.bulk(Args(args).first(batch.sources), *batch.images);
                if (!images.empty() && images.size() != batch.steps.size())
                    throw std::invalid_argument("pipeline image batch returned wrong number of outputs");
                std::optional<V> prefix;
                if (images.empty() && batch.prefix)
                    prefix.emplace(program.chain(*args.front(), batch.prefix->ops, batch.prefix->engine));
                for (std::size_t i = 0; i < batch.steps.size(); ++i) {
                    const auto& step = batch.steps[i];
                    auto& output = slots[step.slot - fixed];
                    if (!images.empty()) output.emplace(std::move(images[i]));
                    else output.emplace(program.chain(prefix ? *prefix : *args[step.offset],
                                                      step.region->ops, step.region->engine));
                }
            } else {
                scheduler::execute_batch(batch.steps.size(), [&](std::size_t index) {
                    const auto& step = batch.steps[index];
                    const auto params = Args(args).subspan(step.offset, step.record.deps.size());
                    if constexpr (std::is_same_v<V, Image>) {
                        if (program.native && step.region) {
                            native_step(step, *params.front(), slots, fixed);
                            return;
                        }
                    }
                    if (step.uses) {
                        slots[step.slot - fixed].emplace(step.invoke(params, program.chain, program.resources.get()));
                    } else {
                        step.invoke(params, program.chain, program.resources.get());
                    }
                });
            }
            while (released < batch.release_end) {
                const auto release = program.releases[released++];
                auto& slot = slots[release.slot - fixed];
                if constexpr (std::is_same_v<V, Image>) {
                    if (release.retain && slot && slot->unique()) continue;
                }
                slot.reset();
            }
        }
        for (auto output : program.outputs) {
            const auto slot = output.source.slot;
            if (output.move) results.emplace_back(std::move(*slots[slot - fixed]));
            else results.emplace_back(*read(slot));
        }
        return results;
    }

    std::string explain() const {
        const auto& program = *program_;
        std::ostringstream out;
        out << "pipeline inputs=" << program.inputs.size() << " outputs=[";
        for (std::size_t i = 0; i < program.outputs.size(); ++i)
            out << (i ? ",#" : "#") << program.outputs[i].source.id;
        out << "] pruned=" << program.pruned << " peak_slots=" << program.peak_slots
            << " workers=" << slimcv::detail::worker_limit() << " simd=" << scheduler::simd()
            << " cse=" << program.cse << " casts_removed=" << program.casts << " folded=" << program.folded
            << " clamps_removed=" << program.clamps << " predicates_removed=" << program.predicates
            << " inversions_removed=" << program.inversions << " owning_copies=" << program.copies;
        if (program.resources) out << '\n' << program.resources->report();
        for (std::size_t i = 0; i < program.inputs.size(); ++i)
            out << "\n#" << program.inputs[i] << " input slot=" << i;
        for (const auto& literal : program.constants)
            out << "\n#" << literal.id << (literal.folded ? " folded constant" : " constant");
        for (const auto& batch : program.batches) {
            if (batch.images) {
                if (batch.prefix) {
                    out << "\nfanout prefix ";
                    batch.prefix->explain(out, batch.steps.front().record.deps.front().id);
                }
                out << "\nautomatic batch width=" << batch.steps.size() << ' ' << batch.images->explain();
            } else if (batch.steps.size() > 1) out << "\nparallel batch width=" << batch.steps.size();
            for (const auto& step : batch.steps) {
                const auto& node = step.record;
                out << "\n#" << step.id << ' ';
                switch (node.kind) {
                case Kind::call:
                    if (const auto* entry = node.catalog()) {
                        out << "catalog " << std::quoted(entry->name) << " effect=" << entry->effect
                            << " eligible=" << (node.guarded() ? "yes" : "no")
                            << " dispatch=" << step.feedback->dispatch.load(std::memory_order_relaxed)
                            << " family=" << family_name(describe(*entry).family);
                    } else {
                        out << "call effect";
                    }
                    break;
                case Kind::pure: out << "pure"; break;
                case Kind::parallel_pure: out << "parallel_pure"; break;
                case Kind::variants: out << "variants choices=" << node.choices.size(); break;
                case Kind::transform:
                    step.region->explain(out, batch.prefix ? batch.prefix->ids.back() : node.deps.front().id);
                    break;
                case Kind::constant: case Kind::input: break;
                }
                if (const auto* name = std::get_if<std::string>(&node.label); name && !name->empty())
                    out << ' ' << std::quoted(*name);
                out << " deps=[";
                for (std::size_t i = 0; i < node.deps.size(); ++i)
                    out << (i ? ",#" : "#") << node.deps[i].id;
                out << "] uses=" << step.uses;
                if (step.uses) out << " slot=" << step.slot;
                if (step.feedback) step.feedback->explain(out, node.kind != Kind::variants);
            }
        }
        return out.str();
    }

    template<class Visitor> void visit_functions(Visitor&& visit) const {
        for (const auto& batch : program_->batches)
            for (const auto& step : batch.steps) step.record.visit_functions(visit);
    }

    template<class Visitor> void visit_constants(Visitor&& visit) const {
        for (const auto& literal : program_->constants) visit(literal.value);
        for (const auto& aux : program_->aux_records) visit(aux.owner);
    }

    template<class Visitor> void visit_transform_metadata(Visitor&& visit) const {
        for (const auto& aux : program_->aux_records) visit(aux.transform, aux.owner);
    }
};

template<class V> class Pipeline {
    using Kind = scheduler::Kind;
    using Record = scheduler::Record<V>;
    std::shared_ptr<const Node::Owner> owner_;
    std::vector<Record> records_;
    Chain<V> chain_;
    BatchChain<V> bulk_;
    ChainPolicy policy_;
    bool native_ = false;

    std::size_t check(const Node& node) const {
        if (!node.owner_ || node.owner_ != owner_)
            throw std::invalid_argument("node belongs to a different pipeline");
        return node.id_;
    }

    std::vector<scheduler::Ref> refs(const std::vector<Node>& nodes) const {
        std::vector<scheduler::Ref> result;
        result.reserve(nodes.size());
        for (const auto& node : nodes) result.push_back({check(node)});
        return result;
    }

    Node append(Record record) {
        if (!owner_) owner_ = std::make_shared<Node::Owner>();
        records_.push_back(std::move(record));
        return Node(owner_, records_.size() - 1);
    }

    Node function(Kind kind, scheduler::Label label, const std::vector<Node>& deps, Fn<V> fn, Signature<V> signature = {}) {
        if (!fn) throw std::invalid_argument("pipeline function is empty");
        Record record(kind, std::move(label), refs(deps));
        record.fn = std::move(fn);
        record.metadata.template emplace<Signature<V>>(std::move(signature));
        return append(std::move(record));
    }

public:
    explicit Pipeline(Chain<V> chain = {}, ChainPolicy policy = ChainPolicy::opaque, BatchChain<V> bulk = {})
        : chain_(std::move(chain)), bulk_(std::move(bulk)), policy_(policy) {
        if constexpr (std::is_same_v<V, Image>) {
            if (!chain_) {
                native_ = true;
                policy_ = ChainPolicy::image;
                chain_ = [](const Image& value, std::span<const Transform> ops, ImageEngine& engine) {
                    return engine.run(value.view(), ops);
                };
                bulk_ = [](auto sources, const ImageBatch& batch) {
                    std::vector<View> views;
                    views.reserve(sources.size());
                    for (auto* source : sources) views.push_back(source->view());
                    return batch.run(views);
                };
            }
        }
        if (bulk_ && policy_ == ChainPolicy::opaque)
            throw std::invalid_argument("pipeline image batching requires image semantics");
    }
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&) = default;
    Pipeline& operator=(Pipeline&&) = default;

    Node input() { return append(Record(Kind::input)); }

    // The caller guarantees deep immutability for the lifetime of the graph
    // and its plans. Language adapters admit only immutable primitive values.
    Node constant(V value) {
        Record record(Kind::constant);
        record.metadata.template emplace<V>(std::move(value));
        return append(std::move(record));
    }

    // Calls are opaque effects, retained even if their result is unused.
    Node call(std::string name, std::vector<Node> deps, Fn<V> fn) {
        return function(Kind::call, std::move(name), deps, std::move(fn));
    }

    // Trusted adapters supply an entry from the static registry and, only for
    // supported call forms, a side-effect-free guard. An empty key opts out
    // for this invocation without changing the captured function or its order.
    Node catalog(const CatalogEntry& entry, std::vector<Node> deps, Fn<V> fn, Signature<V> eligibility = {}) {
        if (!is_catalog_entry(entry)) return call(std::string(entry.name), std::move(deps), std::move(fn));
        if (!valid_arity(entry.rule, deps.size())) eligibility = {};
        return function(Kind::call, entry, deps, std::move(fn), std::move(eligibility));
    }

    // A verified adapter supplies a stable complete signature, not a function
    // label. Legacy string guards and arbitrary variants never persist choices.
    template<class G> requires std::is_invocable_r_v<GuardResult, G&, std::span<const V* const>>
    Node catalog(const CatalogEntry& entry, std::vector<Node> deps, Fn<V> fn, G&& guard,
                 std::size_t arity = std::dynamic_extent) {
        if (!is_catalog_entry(entry)) return call(std::string(entry.name), std::move(deps), std::move(fn));
        if (!fn) throw std::invalid_argument("pipeline function is empty");
        Record record(Kind::call, entry, refs(deps));
        record.fn = std::move(fn);
        if (valid_arity(entry.rule, arity == std::dynamic_extent ? deps.size() : arity))
            record.metadata.template emplace<CatalogGuard<V>>(std::forward<G>(guard));
        return append(std::move(record));
    }

    // Pure functions must be independent of identity, effects and worker count.
    // A signature separates measurements for different runtime shapes and types.
    Node pure(std::string name, std::vector<Node> deps, Fn<V> fn, Signature<V> signature = {}) {
        return function(Kind::pure, std::move(name), deps, std::move(fn), std::move(signature));
    }

    // Native opt-in: the function and its values must also be safe to execute
    // on worker threads concurrently with other independent parallel_pure nodes.
    Node parallel_pure(std::string name, std::vector<Node> deps, Fn<V> fn) {
        return function(Kind::parallel_pure, std::move(name), deps, std::move(fn));
    }

    Node variants(std::string name, std::vector<Node> deps, std::vector<Fn<V>> choices, Signature<V> signature) {
        if (choices.size() < 2 || !signature)
            throw std::invalid_argument("pipeline variants require at least two alternatives and a signature");
        for (const auto& fn : choices)
            if (!fn) throw std::invalid_argument("pipeline variant function is empty");
        Record record(Kind::variants, std::move(name), refs(deps));
        record.choices = std::move(choices);
        record.metadata.template emplace<Signature<V>>(std::move(signature));
        return append(std::move(record));
    }

    Node transform(Node input, Transform transform) {
        if (!chain_) throw std::invalid_argument("pipeline transforms require an image chain executor");
        scheduler::operation_name(transform.op);
        if (!transform.valid_precision()) throw std::invalid_argument("invalid Gaussian precision for transform");
        Record record(Kind::transform, {}, {{check(input)}});
        record.transform = transform;
        return append(std::move(record));
    }

    Node transform(Node input, Transform transform, V aux_owner) {
        if (!chain_) throw std::invalid_argument("pipeline transforms require an image chain executor");
        scheduler::operation_name(transform.op);
        if (!transform.valid_precision()) throw std::invalid_argument("invalid Gaussian precision for transform");
        Record record(Kind::transform, {}, {{check(input)}});
        record.transform = transform;
        record.metadata.template emplace<V>(std::move(aux_owner));
        return append(std::move(record));
    }

    Plan<V> compile(std::vector<Node> outputs) const {
        if (outputs.empty()) throw std::invalid_argument("pipeline requires at least one output");
        return Plan<V>(records_, refs(outputs), chain_, bulk_, policy_, native_);
    }

    template<class Visitor> void visit_functions(Visitor&& visit) const {
        for (const auto& node : records_) node.visit_functions(visit);
    }

    template<class Visitor> void visit_constants(Visitor&& visit) const {
        for (const auto& node : records_)
            if (node.kind == Kind::constant || node.kind == Kind::transform)
                if (const auto* aux = std::get_if<V>(&node.metadata)) visit(*aux);
    }
};

} // namespace slimcv::pipeline
