#include "slimcv/pipeline_batch.hpp"
#include "slimcv/worker_scope.hpp"
#include "execution.hpp"
#include "pipeline_cost_detail.hpp"
#include "pipeline_fp.hpp"
#include "pipeline_gaussian.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
#include <omp.h>
#endif

namespace slimcv::pipeline {
namespace {
using std::size_t;
using Ops = std::span<const Transform>;
using Inputs = std::span<const View>;
using Outputs = std::span<void* const>;
constexpr size_t model_min_pixels = 16384;

const View& source(Inputs inputs, size_t i) {
    if (i >= inputs.size()) throw std::invalid_argument("missing image batch input");
    return inputs[i];
}

struct Range {
    std::uintptr_t first, last;
    bool write;

    // output_spec has already checked alignment and address arithmetic.
    Range(const View& v, bool output) : first(reinterpret_cast<std::uintptr_t>(v.data)),
        last(first + (ImageEngine::byte_size(v) - 1)), write(output) {}

    template<class T> bool overlaps(std::span<T> descriptors) const {
        const auto start = reinterpret_cast<std::uintptr_t>(descriptors.data());
        return start <= last && (first <= start || first - start < descriptors.size_bytes());
    }
};

void check_disjoint(std::vector<Range>& ranges) {
    std::sort(ranges.begin(), ranges.end(), [](Range a, Range b) { return a.first < b.first; });
    std::uintptr_t last_read = 0, last_write = 0;
    for (const auto& r : ranges) {
        if (r.first <= last_write || (r.write && r.first <= last_read))
            throw std::invalid_argument("image batch outputs must be disjoint from all inputs and other outputs");
        if (r.write) last_write = r.last;
        else last_read = std::max(last_read, r.last);
    }
}

// Only native calls are submitted. A serial outer loop leaves the budget to
// the image executor; each member of an outer team must use serial kernels.
template<class F> void dispatch(size_t count, int workers, const F& execute) {
    if (workers == 1) {
        for (size_t i = 0; i < count; ++i) execute(i);
        return;
    }
    const fp::Controls controls;
    std::atomic<size_t> next{0};
    std::mutex lock;
    std::exception_ptr failure;
    size_t first = count;
    slimcv::detail::partition(count, workers, [&](size_t, size_t, size_t) {
        auto i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= count) return;
        try {
            slimcv::detail::WorkerScope serial(1);
            do {
                execute(i);
                i = next.fetch_add(1, std::memory_order_relaxed);
            } while (i < count);
        } catch (...) {
            std::lock_guard guard(lock);
            if (i < first) {
                first = i;
                failure = std::current_exception();
            }
        }
    });
    if (failure) std::rethrow_exception(failure);
}

OperatorInfo describe_op(const Transform& op) noexcept {
    if (!op.valid_precision()) return {};
    using P = Precision;
    auto native = [](Family family, double ops, double bytes, size_t halo = 0,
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
        const auto r = static_cast<size_t>(std::floor(op.parameter));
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

struct Cost {
    double ops = 0, bytes = 0;
    bool neighborhood = false;

    void add(Ops chain) {
        // A pointwise run has a single input and output stream. Neighborhood
        // and whole-frame passes have their own traffic, even when their scratch is tiled.
        double streams = 0;
        for (auto t : chain) {
            const auto info = describe_op(t);
            ops += info.ops_per_pixel;
            if (info.halo || info.family != Family::pointwise) {
                neighborhood = true;
                bytes += streams + info.bytes_per_pixel;
                streams = 0;
            } else {
                streams = std::max(streams, info.bytes_per_pixel);
            }
        }
        bytes += streams;
    }
};

} // namespace

View as_rgb(View spatial) {
    ImageEngine::infer_layout(spatial, {});
    if (spatial.channels != 1 || spatial.rank() < 2 || spatial.width != 3)
        throw std::invalid_argument("rgb2gray requires a trailing channel axis of size three");
    const auto shape = spatial.shape();
    return View::from_shape(spatial.data, {shape.data(), spatial.rank() - 1}, spatial.dtype, 3);
}

struct ImageBatch::Program {
    struct Branch {
        size_t input;
        std::vector<Transform> ops;
        ImageEngine engine;
        Cost cost;
    };
    struct Group {
        std::vector<size_t> ids;
        std::vector<Ops> chains;
        Cost cost;
    };
    std::optional<Branch> prefix;
    std::vector<Ops> tails;
    std::vector<Branch> branches;
    std::vector<Group> groups; // first-use order, not hash or input order
    std::unordered_map<size_t, size_t> group_for;

    std::mutex report_lock;
    int last_workers = 0;
    const char* last_prefix = "pending";
    bool last_split = false;

    Program() = default;
    // Only appending to a copied batch detaches it. Rebuild the spans into
    // the new immutable vectors; ordinary plan copies share the whole program.
    Program(const Program& other) : prefix(other.prefix) {
        for (const auto& b : other.branches)
            append(b.input, Ops(b.ops).subspan(prefix ? prefix->ops.size() : 0), b.engine);
    }

    void append(size_t input, Ops ops, const ImageEngine& engine) {
        const auto skip = prefix ? prefix->ops.size() : 0;
        Branch branch{input, {}, engine, {}};
        branch.ops.reserve(skip + ops.size());
        if (prefix) branch.ops.insert(branch.ops.end(), prefix->ops.begin(), prefix->ops.end());
        branch.ops.insert(branch.ops.end(), ops.begin(), ops.end());
        branch.cost.add(branch.ops);
        const auto [it, added] = group_for.try_emplace(input, groups.size());
        if (added) groups.emplace_back();
        auto& group = groups[it->second];
        group.ids.push_back(branches.size());
        group.cost.ops += branch.cost.ops;
        group.cost.bytes += branch.cost.bytes;
        group.cost.neighborhood |= branch.cost.neighborhood;
        // Moving a vector transfers its allocation; chains and tails do not
        // depend on the address of Branch or on any caller-owned storage.
        branches.push_back(std::move(branch));
        group.chains.emplace_back(branches.back().ops);
        if (prefix) tails.push_back(group.chains.back().subspan(skip));
        last_workers = 0;
        last_prefix = "pending";
        last_split = false;
    }

    // Check the original program order before regrouping interleaved sources.
    // An engine only sees its own outputs, so cross-group aliases must also
    // be rejected here, before publishing even the first direct write.
    void validate(Inputs inputs, Outputs outputs, bool cross_group) const {
        std::vector<Range> ranges;
        if (cross_group && !outputs.empty()) ranges.reserve(branches.size() + groups.size());
        for (size_t i = 0; i < branches.size(); ++i) {
            const auto& b = branches[i];
            const auto& v = source(inputs, b.input);
            auto spec = ImageEngine::output_spec(v, b.ops);
            if (outputs.empty()) continue;
            spec.data = outputs[i];
            ImageEngine::output_spec(spec, {});
            const Range target(spec, true);
            // Even a single group can overwrite a later source descriptor
            // or redirect the next output pointer before it is consumed.
            if (target.overlaps(inputs) || target.overlaps(outputs))
                throw std::invalid_argument("image batch output overlaps a descriptor array");
            if (cross_group) ranges.push_back(target);
        }
        if (!ranges.empty()) {
            for (const auto& g : groups) ranges.emplace_back(inputs[branches[g.ids.front()].input], false);
            check_disjoint(ranges);
        }
    }

    int budget(Inputs inputs, bool split, size_t jobs, int limit) const {
        const int cap = static_cast<int>(std::min(jobs, size_t(limit)));
        if (cap == 1) return 1;
        size_t pixels = 0;
        auto address = std::uintptr_t(alignof(std::max_align_t));
        double ops = 0, bytes = 0, peak_ops = 0, peak_bytes = 0;
        for (size_t i = 0; i < jobs; ++i) {
            const auto& b = branches[split ? i : groups[i].ids.front()];
            const auto& cost = split ? b.cost : groups[i].cost;
            const auto& v = inputs[b.input];
            const auto n = v.height * v.width;
            pixels += std::min(n, std::numeric_limits<size_t>::max() - pixels);
            address |= reinterpret_cast<std::uintptr_t>(v.data);
            const double work = cost.ops * n;
            const double traffic = std::max(cost.bytes * n, 2.0 * ImageEngine::byte_size(v));
            ops += work;
            bytes += traffic;
            peak_ops = std::max(peak_ops, work);
            peak_bytes = std::max(peak_bytes, traffic);
        }
        if (pixels < model_min_pixels) return 1;
        // Independent jobs incur one fork/join, not one per internal pass.
        OperatorInfo aggregate{};
        aggregate.family = Family::pointwise;
        aggregate.schedule = Schedule::rows;
        aggregate.effect = Effect::pure;
        aggregate.ops_per_pixel = ops / pixels;
        aggregate.bytes_per_pixel = bytes / pixels;
        const auto workers = preferred_workers(aggregate, pixels, cap, size_t{1} << std::countr_zero(address));
        if (workers == 1) return 1;
        // With one dominant job, let it use tile parallelism instead of
        // pinning it to a single worker while a much smaller sibling finishes.
        const auto& h = cost::planning_profile();
        const auto total = std::max(ops / h.vector_gops, bytes / h.bandwidth_gbps);
        const auto longest = std::max(peak_ops / h.vector_gops, peak_bytes / h.bandwidth_gbps);
        return static_cast<int>(std::min<double>(workers, total / longest + 0.5));
    }

    struct PrefixMode {
        const char* label;
        bool materialize = false;
    };

    PrefixMode prefix_mode(const View& input, bool split, bool cuda) const {
        if (!prefix) return {"none"};
        if (branches.size() == 1) return {"inline"};
        // Keep a private prefix inside the same horizontal submission.
        // Materializing it here would download and then re-upload it.
        if (cuda && !split) return {"grouped"};
        if (!split && !groups.front().cost.neighborhood) return {"shared"};
        if (prefix->cost.neighborhood) {
            const auto first = prefix->ops.front().op;
            if (!split && (first == Op::gaussian || first == Op::rgb2gray) &&
                can_stream_gaussian_masks(input, groups.front().chains))
                return {"streamed"};
            return {"materialize", true};
        }
        // A mixed tile loop cannot hoist an expression through a stencil.
        // Price its extra evaluations against writing and rereading a plane.
        const auto layout = ImageEngine::output_spec(input, prefix->ops);
        const auto bytes = ImageEngine::byte_size(layout);
        const auto n = input.height * input.width;
        const HardwareProfile defaults;
        const auto& hw = n < model_min_pixels ? defaults : cost::planning_profile();
        const double repeat = prefix->cost.ops * (branches.size() - 1) * n / hw.vector_gops;
        const double stream = bytes * (bytes <= hw.l2_bytes ? 1.0 : 2.0) / hw.bandwidth_gbps;
        return repeat <= stream ? PrefixMode{"recompute"} : PrefixMode{"materialize", true};
    }

    std::vector<Image> run(Inputs inputs, Outputs outputs) {
        int limit = slimcv::detail::worker_limit();
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
        if (omp_in_parallel()) limit = 1;
#endif
        slimcv::detail::WorkerScope scope(limit);
        // One stream and one upload per source. An identity-only branch is
        // still a host copy; let its siblings retain their CUDA eligibility.
        const bool cuda = groups.size() < branches.size() && ImageEngine::cuda_requested();
        const bool split = cuda && std::any_of(branches.begin(), branches.end(),
            [](const Branch& b) { return b.ops.empty(); });
        const size_t jobs = split ? branches.size() : groups.size();
        const auto mode = prefix_mode(source(inputs, branches.front().input), split, cuda);
        const bool materialize = mode.materialize;
        const bool cross_group = jobs > 1 || materialize;
        if (cross_group || !outputs.empty()) validate(inputs, outputs, cross_group);
        const int workers = budget(inputs, split, jobs, limit);
        std::optional<Image> intermediate;
        View cached{};
        if (materialize) {
            intermediate.emplace(prefix->engine.run(inputs[0], prefix->ops));
            cached = intermediate->view();
            inputs = {&cached, 1};
        }

        const bool direct = !outputs.empty();
        std::vector<Image> result;
        // One horizontal call already returns the requested order. Serial
        // singleton jobs can append directly. Other jobs fill disjoint slots.
        const bool ordered = workers == 1 && jobs == branches.size();
        if (!direct && ordered) result.reserve(branches.size());
        std::vector<std::optional<Image>> slots(!direct && jobs > 1 && !ordered ? branches.size() : 0);
        dispatch(jobs, workers, [&](size_t job) {
            const auto id = split ? job : groups[job].ids.front();
            auto& branch = branches[id];
            const auto& input = inputs[branch.input];
            if (split || groups[job].ids.size() == 1) {
                const Ops chain = materialize ? tails[id] : Ops(branch.ops);
                if (direct) branch.engine.run_into(input, chain, outputs[id]);
                else if (ordered) result.push_back(branch.engine.run(input, chain));
                else slots[id].emplace(branch.engine.run(input, chain));
                return;
            }
            const auto& group = groups[job];
            const auto& chains = materialize ? tails : group.chains;
            if (direct) {
                if (group.ids.back() - id + 1 == group.ids.size()) {
                    branch.engine.run_horizontal_into(input, chains, outputs.subspan(id, group.ids.size()));
                } else {
                    std::vector<void*> targets;
                    targets.reserve(group.ids.size());
                    for (auto k : group.ids) targets.push_back(outputs[k]);
                    branch.engine.run_horizontal_into(input, chains, targets);
                }
            } else {
                auto images = branch.engine.run_horizontal(input, chains);
                if (jobs == 1) result = std::move(images);
                else for (size_t k = 0; k < images.size(); ++k)
                    slots[group.ids[k]].emplace(std::move(images[k]));
            }
        });
        if (!slots.empty()) {
            result.reserve(slots.size());
            for (auto& slot : slots) result.push_back(std::move(*slot));
        }
        std::lock_guard guard(report_lock);
        last_workers = workers;
        last_prefix = mode.label;
        last_split = split;
        return result;
    }
};

ImageBatch::Program& ImageBatch::edit() {
    if (!program_) program_ = std::make_shared<Program>();
    else if (program_.use_count() > 1) program_ = std::make_shared<Program>(*program_);
    return *program_;
}

void ImageBatch::set_prefix(Ops ops, ImageEngine& engine) {
    if (program_ && (program_->prefix || size()))
        throw std::invalid_argument("an image batch prefix must precede all branches");
    if (ops.empty()) return;
    auto& p = edit();
    p.prefix.emplace(Program::Branch{0, {ops.begin(), ops.end()}, engine, {}});
    p.prefix->cost.add(ops);
}

void ImageBatch::append(size_t source_index, Ops ops, ImageEngine& engine) {
    if (source_index && program_ && program_->prefix)
        throw std::invalid_argument("an image batch prefix requires source zero");
    edit().append(source_index, ops, engine);
}

size_t ImageBatch::size() const noexcept { return program_ ? program_->branches.size() : 0; }

size_t ImageBatch::source_index(size_t i) const {
    if (i >= size()) throw std::out_of_range("image batch branch index");
    return program_->branches[i].input;
}

Ops ImageBatch::ops(size_t i) const {
    if (i >= size()) throw std::out_of_range("image batch branch index");
    return program_->branches[i].ops;
}

std::vector<Image> ImageBatch::run(Inputs inputs) const {
    return size() ? program_->run(inputs, {}) : std::vector<Image>{};
}

void ImageBatch::run_into(Inputs inputs, Outputs outputs) const {
    if (outputs.size() != size()) throw std::invalid_argument("image batch output count mismatch");
    if (size()) program_->run(inputs, outputs);
}

std::string ImageBatch::explain() const {
    if (!size()) return "empty image batch";
    const auto& p = *program_;
    std::lock_guard guard(program_->report_lock);
    size_t horizontal = 0;
    if (!p.last_split) for (const auto& g : p.groups)
        if (g.ids.size() > 1) horizontal += g.ids.size();
    std::ostringstream out;
    out << "sources=" << p.groups.size() << " horizontal=" << horizontal << " branch_workers=";
    if (p.last_workers) out << p.last_workers;
    else out << "pending";
    out << " prefix=" << (p.prefix ? p.last_prefix : "none");
    return out.str();
}

} // namespace slimcv::pipeline
