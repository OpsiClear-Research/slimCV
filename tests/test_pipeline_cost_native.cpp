#include "slimcv/image.hpp"
#include "slimcv/pipeline_batch.hpp"
#include "slimcv/pipeline_cost.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/worker_scope.hpp"
#include "../src/pipeline_cost_detail.hpp"
#include "native_worker_team.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace slimcv::pipeline;
using slimcv::detail::WorkerScope;
using std::size_t;

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

const HardwareProfile& concurrent_first_use(const HardwareProfile& (*profile)()) {
    std::barrier start(4);
    auto probe = [&] {
        start.arrive_and_wait();
        return &profile();
    };
    std::array<std::future<const HardwareProfile*>, 3> callers;
    for (auto& caller : callers) caller = std::async(std::launch::async, probe);
    const auto* hw = probe();
    for (auto& caller : callers) require(caller.get() == hw, "concurrent callers did not share a hardware snapshot");
    return *hw;
}

void check_cold_batches() {
    // Price both independent branch jobs and a shared pointwise prefix
    // feeding a stencil. Neither should require a machine benchmark.
    std::vector<float> data(128 * 128, 0.25f);
    const View v{data.data(), 128, 128, 1, DType::f32};
    const View inputs[]{v, v};
    const Transform prefix[]{{Op::scale, 2}}, stencil[]{{Op::sobel}}, invert[]{{Op::invert}};
    for (bool shared : {false, true}) {
        ImageBatch batch;
        ImageEngine engine;
        if (shared) batch.set_prefix(prefix, engine);
        batch.append(0, stencil, engine);
        batch.append(shared ? 0 : 1, invert, engine);
        const auto result = batch.run(inputs);
        require(*static_cast<const float*>(result[0].data()) == 0 &&
                *static_cast<const float*>(result[1].data()) == (shared ? 0.5f : 0.75f),
                "cold scheduling changed a batch result");
    }
}

void check_cold_stencils() {
    // At the same stream traffic, both a larger image and a wider
    // filter can justify starting more workers.
    constexpr size_t medium = 5 * slimcv::detail::parallel_min / 4;
    const auto hint = [](Transform op, size_t pixels, size_t element) {
        auto info = describe(op);
        info.bytes_per_pixel = 2 * element;
        return cost::sdk_stencil_workers(info, pixels, 4, element);
    };
    for (Transform op : {Transform{Op::scharr}, Transform{Op::gaussian, 1.0}}) {
        const int first = hint(op, medium, sizeof(float));
        require(first > 1 && first < 4, "medium stencil did not start with a smaller parallel team");
        require(hint(op, 2 * medium, sizeof(float)) > first && hint(op, medium, sizeof(double)) > first,
                "cold stencil team did not grow with stream traffic");
    }
    require(hint({Op::gaussian, 3.0}, medium, sizeof(float)) == 4,
            "wide Gaussian inherited a narrow filter's worker budget");

    if (native_test::available_workers(slimcv::get_num_threads()) < 2 ||
        ImageEngine::cuda_requested() || !resource::standard_fp()) return;
    set_tuning_path("");
    WorkerScope two(2);
    constexpr size_t n = 3 * slimcv::detail::parallel_min / 2;
    std::vector<float> data(n), result(n);
    for (size_t i = 0; i < n; ++i) data[i] = float(n - i);
    ImageEngine engine;
    const Transform edge[]{{Op::scharr}};
    const View line{data.data(), 1, n, 1, DType::f32, 1};
    bool tried_team = false;
    for (int trial = 0; trial < 4; ++trial) {
        engine.run_into(line, edge, result.data());
        require(result[1] == -2, "worker choice changed the signed derivative");
        const auto report = engine.explain();
        const auto team = native_test::image_team(report);
        if (trial == 0) require(team == 1, "signed derivative did not start serially");
        tried_team |= team == 2;
    }
    require(tried_team, "serial first choice prevented a parallel trial");
    // The same number of sites now requires two derivatives and a magnitude.
    engine.run_into({data.data(), n/512, 512, 1, DType::f32}, edge, result.data());
    require(result[1] > 0 && native_test::image_team(engine.explain()) == 2,
            "image magnitude inherited the cheap line's worker budget");
    // A one-row image still computes magnitudes, but a row partition
    // cannot share that work with another worker.
    engine.run_into({data.data(), 1, n, 1, DType::f32}, edge, result.data());
    const auto row = engine.explain();
    require(result[1] > 0 && native_test::image_team(row) == 1 && row.find(" candidates=1 ") != std::string::npos,
            "a single image row trained idle row workers");

    // Both the team split and the final strip cut through a reflected
    // neighborhood. The overlapping SDK path materializes the whole pass.
    constexpr size_t h = 513, w = 521;
    data[w-1] = std::numeric_limits<float>::quiet_NaN();
    data[h/2*w] = -std::numeric_limits<float>::infinity();
    std::vector<float> expected(data.begin(), data.begin()+h*w);
    {
        WorkerScope serial(1);
        slimcv::gaussian_into(expected.data(), expected.data(), h, w, 1.0, slimcv::Border::reflect, 4.0);
    }
    const Transform blur[]{{Op::gaussian, 1.0, slimcv::Border::reflect, 4.0}};
    engine.run_into({data.data(), h, w, 1, DType::f32}, blur, result.data());
    require(std::memcmp(expected.data(), result.data(), h*w*sizeof(float)) == 0,
            "partitioned Gaussian changed a border, strip seam or exceptional sample");
}

void check_signed_packets() {
    if (!slimcv::has_avx2() || !resource::standard_fp()) return;
    std::fenv_t saved;
    require(std::fegetenv(&saved) == 0, "cannot save derivative FP environment");
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    constexpr float large = std::numeric_limits<float>::max();
    // Two packets, then a tail. The lanes surrounding each center are
    // the signed operands, including midpoint ties on both sides of 1.
    std::array<float, 21> data{0.f, -0.f, -0.f, 0.f, tiny, -tiny, 2*tiny, 1.f, 1.f, 0x1p-25f, -0x1p-24f,
                               0x1.000002p0f, -1.f, -0x1p-24f, 0x1p-100f, 1.f, -1.f, 0.f, tiny, -0.f, 0.f};
    decltype(data) expected, actual;
    const auto check = [&](size_t n) {
        const size_t shape[]{n};
        std::feclearexcept(FE_ALL_EXCEPT);
        for (size_t i = 0; i < n; ++i) {
            volatile double a = data[i ? i-1 : 0], b = data[std::min(i+1, n-1)];
            volatile double first = 0. + a * -1.;
            expected[i] = float(first + b);
        }
        const int flags = std::fetestexcept(FE_ALL_EXCEPT);
        std::feclearexcept(FE_ALL_EXCEPT);
        slimcv::sobel_into(data.data(), actual.data(), shape);
        require(std::fetestexcept(FE_ALL_EXCEPT) == flags && !std::memcmp(expected.data(), actual.data(), n*sizeof(float)),
                "signed packets changed a sample, zero sign or FP exception");
    };
    check(data.size());
    require(std::fesetround(FE_DOWNWARD) == 0, "cannot select directed derivative rounding");
    check(data.size());
    require(std::fesetround(FE_TONEAREST) == 0, "cannot resume nearest derivative rounding");
    data[2] = large;
    data[4] = -large;
    check(data.size());
    data.fill(tiny);
    check(data.size()); // Exact cancellation must not set inexact or underflow.
    data[17] = std::bit_cast<float>(std::uint32_t{0x7f800123});
    check(18); // A signaling right operand in the last packet.
    require(std::fesetenv(&saved) == 0, "cannot restore derivative FP environment");
}

void check_noisy_streams() {
    const auto rank = [](bool team, double a, double b, double c) {
        scheduler::WarmWindow window;
        window.observe(1, 10000, team); // cold fork
        window.observe(2, a, team);
        window.observe(3, b, team);
        return window.observe(4, c, team);
    };
    const auto serial = rank(false, 100, 101, 99);
    const auto noisy = rank(true, 70, 95, 125);
    const auto fast = rank(true, 49, 10000, 50);
    require(noisy.median < serial.median && noisy.score > serial.score,
            "a noisy marginal gain displaced a stable serial stream");
    require(fast.score < serial.score, "one late wakeup hid a consistent parallel gain");
}

template<size_t n> void check_cold_replay() {
    if (native_test::available_workers(slimcv::get_num_threads()) < 2 ||
        ImageEngine::cuda_requested() || !resource::standard_fp()) return;
    WorkerScope two(2);
    set_tuning_path("");
    // Train before any export needs the full host identity. Import must
    // reconstruct exactly the same ordered set of tile and worker choices.
    struct alignas(64) Buffer { float data[n+16]; };
    auto input = std::make_unique_for_overwrite<Buffer>();
    auto output = std::make_unique_for_overwrite<Buffer>();
    std::fill_n(input->data, n, 0.5f);
    const View frame{input->data, 1, n, 1, DType::f32};
    const Transform stream[]{{Op::scale, 2.0}, {Op::add, 0.25}};
    ImageEngine trainer;
    // Allocators may alternate between cache-line and ordinary alignment.
    // One span must still converge within the two teams' warm windows.
    int samples[2]{};
    for (int i = 0; i < 8; ++i) {
        auto* dst = output->data + (i%2)*4;
        trainer.run_into(frame, stream, dst);
        require(dst[0] == 1.25f && dst[n-1] == 1.25f, "worker trial lost a stream endpoint");
        const auto report = trainer.explain();
        const bool team = native_test::image_team(report) == 2;
        require(report.find(team ? " tiles=2 " : " tiles=1 ") != std::string::npos &&
                report.find(" samples=" + std::to_string(++samples[team]) + " ") != std::string::npos,
                "a coalesced worker span was reported or timed as separate tiles");
    }
    require(samples[0] == 4 && samples[1] == 4, "flat pass skipped a warm team comparison");
    const auto snapshot = export_tuning();
    set_tuning_path("");
    import_tuning(snapshot);
    ImageEngine replay;
    replay.run_into(frame, stream, output->data);
    require(tuning_report().find(" hits=1 ") != std::string::npos,
            "reading the hardware identity invalidated a trained cold plan");
}

void check_device_crossover() {
    cost::DeviceHistory history;
    constexpr size_t n = 512*512 + 1;
    cost::DeviceTraffic floats{4*n}, doubles{8*n}, packed_mask{n}, grayscale{n};
    require(floats.add(DType::f32, 4*n, 4*n) && doubles.add(DType::f64, 8*n, 8*n) &&
            packed_mask.add(DType::boolean, n, (n+255)/256*32) && grayscale.add(DType::u8, n, n),
            "valid device transfer overflowed");
    const auto blur = cost::device_cost(DType::f32, floats, 36.*n, 1);
    const auto wide = cost::device_cost(DType::f64, doubles, 36.*n, 1);
    const auto mask = cost::device_cost(DType::u8, packed_mask, 2.*n, 1);
    const auto bytes = cost::device_cost(DType::u8, grayscale, 2.*n, 1);
    const auto chain = cost::device_cost(DType::f32, floats, 2000.*n, 3);
    require(mask.payload == n+(n+7)/8 && blur.payload == 8*n && chain.payload == blur.payload,
            "device estimate lost a partial mask byte or uploaded intermediates");
    cost::DeviceTraffic narrow{n};
    require(narrow.add(DType::boolean, n, 4*(n/5)), "five-pixel rows rejected");
    const auto padded = cost::device_cost(DType::u8, narrow, 2.*n, 1);
    require(padded.payload == mask.payload && padded.transfer == n+4*(n/5) &&
            history.estimate(padded) > history.estimate(mask),
            "word-padded rows were priced as a contiguous bitstream");
    require(floats.add(DType::boolean, n, (n+255)/256*32), "mixed device output rejected");
    const auto group = cost::device_cost(DType::f32, floats, 36.*n, 2);
    const auto group_estimate = history.estimate(group);
    require(group.payload == 8*n+(n+7)/8 && group.transfer == 8*n+(n+255)/256*32 &&
            group_estimate > history.estimate(blur), "fan-out lost an output or charged a second upload");
    cost::DeviceTraffic overflow{std::numeric_limits<size_t>::max()-n/2};
    require(!overflow.add(DType::boolean, n, 4*(n/5)), "device transfer size wrapped");
    const auto base = history.estimate(blur);
    const auto packed = history.estimate(mask);
    require(packed < history.estimate(bytes) && history.estimate(bytes) < base &&
            base < history.estimate(wide) && base < history.estimate(chain),
            "crossover ignored endpoint types or device work");
    require(!history.probe(blur, 10*base, 1) && history.probe(blur, 2*base, 4) &&
            !history.probe(blur, 0.9*base, 4) && history.probe(blur, 0.9*base, 16),
            "cold or marginal calls did not account for reuse");
    history.observe(blur, 3*base);
    require(!history.probe(blur, 2*base, 4) && history.estimate(mask) == packed &&
            history.estimate(group) == group_estimate,
            "slow floating results failed to move the crossover or penalized packed masks");
    for (int i = 0; i < 8; ++i) history.observe(blur, base/2);
    require(history.probe(blur, base, 4), "device crossover never recovered from contention");
}

void check_measurements(const HardwareProfile& h) {
    require(h.physical_cores >= 1 && h.logical_cores >= h.physical_cores, "inconsistent CPU topology");
    require(h.l1d_bytes && h.l2_bytes && h.cache_line_bytes && h.vector_bytes, "missing memory hierarchy");
    require(cache_target_bytes() > 0 && cache_target_bytes() <= std::max(h.l1d_bytes, h.l2_bytes),
            "per-worker working set exceeds private cache");
    require(h.stream_bytes > 0 && h.stream_bytes <= 4 * 1024 * 1024, "unbounded calibration storage");
    require(h.bandwidth_measured && std::isfinite(h.bandwidth_gbps) && h.bandwidth_gbps > 0,
            "native streaming calibration produced no usable rate");
    require(h.vector_measured && std::isfinite(h.vector_gops) && h.vector_gops > 0,
            "native compute calibration produced no usable rate");
    require(std::isfinite(h.parallel_startup_ns) && h.parallel_startup_ns > 0, "invalid team startup cost");
    require(!h.parallel_measured, "serial caller started a calibration team");
}

void check_model(const HardwareProfile& h) {
    auto point = describe(Transform{Op::invert});
    auto heavy = point;
    heavy.ops_per_pixel = 100000;
    constexpr auto huge = std::numeric_limits<size_t>::max();
    require(preferred_workers(heavy, 0, 4) == 1 && preferred_workers(heavy, 63, 4) == 1,
            "tiny work requested a team");
    require(preferred_workers(heavy, huge, 1) == 1, "explicit serial limit was ignored");
    auto ordered = heavy;
    ordered.effect = Effect::ordered;
    ordered.schedule = Schedule::serial;
    require(preferred_workers(ordered, huge, 4) == 1, "resource estimates overrode ordered execution");

    const int cap = std::min(h.logical_cores, native_test::available_workers(slimcv::get_num_threads()));
    for (const auto& entry : catalog_entries) {
        const auto info = describe(entry);
        const int n = preferred_workers(info, huge, 3, 64);
        require(n >= 1 && n <= std::min(3, cap),
                "family recommendation exceeded the available team");
        if (entry.behavior != Effect::guarded) require(n == 1, "ordered catalog entry requested workers");
    }

    if (!h.vector_measured && h.vector_bytes > sizeof(float) && h.physical_cores >= 2 && cap > h.physical_cores) {
        auto packed = point;
        packed.bytes_per_pixel = packed.ops_per_pixel = 2;
        const auto streaming = cost::initial_workers(packed, huge, cap, 1, {1, 0});
        const auto disjoint = cost::initial_workers(packed, huge, cap, 1, {1, 1});
        if (!h.physical_cores_detected)
            require(disjoint > streaming, "guessed SMT topology capped independent page faults");
        packed.ops_per_pixel = heavy.ops_per_pixel;
        require(streaming > 1 && streaming < cost::initial_workers(packed, huge, cap, 1, {1, 0}),
                "packet traffic and heavy arithmetic received the same SMT scaling");
    }

    WorkerScope two(2);
    const int available = std::min(2, cap);
    require(preferred_workers(heavy, huge, 1024) == available, "large compute job overflowed or ignored scope");
    // Make startup negligible even on a slow runtime, so only grain and cap matter.
    heavy.ops_per_pixel = 1e30;
    require(preferred_workers(heavy, 16383, 2) == 1 && preferred_workers(heavy, 16384, 2) == available,
            "two-worker grain boundary ignored work size or runtime limits");
    if (available < 2 || h.physical_cores < 2) return;

    if (!h.vector_measured) {
        const auto reduction = [](std::string_view name) {
            return describe(*std::ranges::find(catalog_entries, name, &CatalogEntry::name));
        };
        const auto mean = reduction("filters.threshold_mean");
        constexpr size_t n = 3 * slimcv::detail::parallel_min / 2;
        require(preferred_workers(mean, n, 2) == 1 && preferred_workers(mean, 16*n, 2) == 2,
                "byte sum did not distinguish a short stream from a large one");
        require(preferred_workers(reduction("metrics.structural_similarity"), n, 2) == 2,
                "costly reduction inherited a byte sum's serial hint");
    }

    // Sweep through the break-even point rather than assuming a particular
    // machine speed. An additional pass cannot lower the dispatch cost.
    auto passes = describe(Transform{Op::gaussian, 1.0});
    point.bytes_per_pixel = passes.bytes_per_pixel = 0;
    bool different = false;
    for (double work = 1e-8; work < 1e9; work *= 1.25) {
        point.ops_per_pixel = passes.ops_per_pixel = work;
        const int direct = preferred_workers(point, 65536, 2);
        const int staged = preferred_workers(passes, 65536, 2);
        require(staged <= direct, "multi-pass scheduling understated parallel overhead");
        different |= staged < direct;
    }
    require(different, "family policy did not affect scheduling at any work level");

    // At fixed dispatch cost, split loads should reach the memory-bound
    // parallel crossover earlier than a packet-aligned stream.
    point.ops_per_pixel = 0;
    auto crossover = [&](size_t alignment) {
        double low = 0, high = 8 * h.bandwidth_gbps * h.parallel_startup_ns / 65536;
        for (int i = 0; i < 24; ++i) {
            point.bytes_per_pixel = (low + high) / 2;
            if (preferred_workers(point, 65536, 2, alignment) == 1) low = point.bytes_per_pixel;
            else high = point.bytes_per_pixel;
        }
        return high;
    };
    const double aligned = crossover(h.vector_bytes);
    require(crossover(1) < aligned, "split loads did not affect memory scheduling");
    require(crossover(h.vector_bytes * 2) == aligned, "larger compatible alignment changed scheduling");
}
} // namespace

int main() {
    const int saved = slimcv::get_num_threads();
#ifdef _OPENMP
    slimcv::set_num_threads(4);
#endif
    check_model(concurrent_first_use(cost::planning_profile));
    check_cold_batches();
    check_cold_stencils();
    check_signed_packets();
    check_noisy_streams();
    check_device_crossover();
    check_cold_replay<slimcv::detail::parallel_min + 17>();
    check_cold_replay<cost::short_stream_bytes / (2*sizeof(float)) + 17>();
    const auto& cold = cost::planning_profile();
    require(!cold.bandwidth_measured && !cold.vector_measured && !cold.parallel_measured && !cold.stream_bytes,
            "planning triggered hardware calibration");

    slimcv::set_num_threads(1);
    const auto& single = concurrent_first_use(hardware_profile);
    check_measurements(single);
    const auto& rates = cost::planning_profile();
    require(rates.bandwidth_gbps == single.bandwidth_gbps && rates.vector_gops == single.vector_gops,
            "planning ignored explicit single-worker calibration");
    const auto key = hardware_key();
    require(hardware_report().find("\"key\":\"" + key + '"') != std::string::npos, "profile and tuning key disagree");
#ifdef _OPENMP
    slimcv::set_num_threads(4);
#endif
    {
        WorkerScope serial(1);
        require(!hardware_profile().parallel_measured, "calibration bypassed worker scope");
        require(preferred_workers(describe(Transform{Op::sobel}), 1u << 28, 32) == 1, "nested serial scope widened");
    }
    std::fenv_t original;
    const bool saved_env = std::feholdexcept(&original) == 0;
    if (saved_env) {
        std::fesetround(FE_DOWNWARD);
        std::feraiseexcept(FE_INVALID);
    }
    const auto flags = std::fetestexcept(FE_ALL_EXCEPT);
    const auto mode = std::fegetround();
    const auto& team = hardware_profile();
    preferred_workers(describe(Transform{Op::sobel}), 1000003, 3, 1);
    const bool preserved = mode == std::fegetround() && flags == std::fetestexcept(FE_ALL_EXCEPT);
    if (saved_env) std::fesetenv(&original);
    require(preserved, "scheduling changed the kernel's floating-point environment");
    require(std::isfinite(team.parallel_startup_ns) && team.parallel_startup_ns > 0, "invalid dispatch timing");
#ifdef _OPENMP
    if (team.logical_cores > 1 && !omp_get_dynamic()) {
        int observed = 0;
        #pragma omp parallel num_threads(2) reduction(+:observed)
        { observed += 1; }
        if (observed == 2) require(team.parallel_measured, "usable native team was never timed");
    }
#endif
    require(team.vector_gops == single.vector_gops && team.bandwidth_gbps == single.bandwidth_gbps,
            "lifting worker cap repeated single-core calibration");
    {
        WorkerScope serial(1);
        require(!hardware_profile().parallel_measured, "team calibration leaked into a serial report");
    }
    const auto& latest = cost::planning_profile();
    require(latest.parallel_measured == team.parallel_measured && latest.parallel_startup_ns == team.parallel_startup_ns,
            "serial report displaced the calibrated team cost");
    check_model(team);
    require(key == hardware_key(), "runtime policy or calibration changed the hardware fingerprint");
    slimcv::set_num_threads(saved);
}
