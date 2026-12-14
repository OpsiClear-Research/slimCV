#include "pipeline_cost_detail.hpp"
#include "slimcv/pipeline_vector.hpp"
#include "slimcv/worker_scope.hpp"
#include "checked_math.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <locale>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <thread>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#include <emscripten/threading.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace slimcv::pipeline {
namespace {
using std::size_t;
constexpr size_t KiB = 1024;

// Only stable host properties enter persistent keys. In particular neither
// clock speed, timings, process/thread IDs nor the current worker cap belong here.
struct Machine {
    HardwareProfile hw;
    std::uint64_t fingerprint = UINT64_C(14695981039346656037);

    void mix(std::string_view text) {
        for (unsigned char c : text) fingerprint = (fingerprint ^ c) * UINT64_C(1099511628211);
        fingerprint *= UINT64_C(1099511628211);
    }
    void mix(std::uint64_t value) {
        mix({reinterpret_cast<const char*>(&value), sizeof(value)});
    }
};

#if defined(__EMSCRIPTEN__)
constexpr auto platform = "wasm";
void discover_host(Machine& m, bool full) {
    m.hw.logical_cores = emscripten_num_logical_cores();
    if (!full) return;
    // Only coarse platform and concurrency are exposed by a browser. Keep
    // Node and web tuning separate without persisting a user agent string.
    m.mix(EM_ASM_INT({
        const platform = typeof process === 'object' && process.versions && process.versions.node
            ? process.platform + '/' + process.arch : 'web/' + (typeof navigator === 'object' ? navigator.platform : '');
        let hash = 0;
        for (let i = 0; i < platform.length; ++i) hash = Math.imul(hash, 31) + platform.charCodeAt(i);
        return hash | 0;
    }));
#ifdef __EMSCRIPTEN_PTHREADS__
    m.mix("pthreads");
#endif
}
#elif defined(_WIN32)
constexpr auto platform = "windows";
void discover_host(Machine& m, bool full) {
    USHORT groups = 1, group = 0;
    DWORD_PTR mask = 0, system_mask = 0;
    const bool restricted = GetProcessGroupAffinity(GetCurrentProcess(), &groups, &group)
        && GetProcessAffinityMask(GetCurrentProcess(), &mask, &system_mask) && mask;
    if (!full) {
        m.hw.logical_cores = restricted ? std::popcount(mask) : static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
        return;
    }
    SYSTEM_INFO system{};
    GetNativeSystemInfo(&system);
    m.mix(system.wProcessorArchitecture);
    m.mix(system.wProcessorLevel);
    m.mix(system.wProcessorRevision);
#if defined(_M_X64) || defined(_M_IX86)
    int regs[4];
    __cpuid(regs, 0);
    m.mix({reinterpret_cast<const char*>(regs), sizeof(regs)});
    __cpuid(regs, 1);
    m.mix(regs[0]); // family, model, stepping (not EBX's per-core APIC ID)
    m.mix(regs[2]);
    m.mix(regs[3]);
    __cpuid(regs, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
        for (unsigned i = 2; i <= 4; ++i) {
            __cpuid(regs, static_cast<int>(0x80000000u + i));
            m.mix({reinterpret_cast<const char*>(regs), sizeof(regs)});
        }
    }
#endif
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
    if (!bytes) return;
    std::unique_ptr<std::byte[]> data(new (std::nothrow) std::byte[bytes]);
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    if (!data || !GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<Record*>(data.get()), &bytes)) return;
    int physical = 0, logical = 0;
    auto& h = m.hw;
    for (DWORD pos = 0; pos < bytes;) {
        const auto& record = *reinterpret_cast<const Record*>(data.get() + pos);
        pos += record.Size;
        if (record.Relationship == RelationProcessorCore) {
            int count = 0;
            for (WORD i = 0; i < record.Processor.GroupCount; ++i) {
                const auto& g = record.Processor.GroupMask[i];
                if (!restricted || g.Group == group) count += std::popcount(restricted ? g.Mask & mask : g.Mask);
            }
            logical += count;
            physical += count != 0;
        } else if (record.Relationship == RelationCache) {
            const auto& c = record.Cache;
            if (c.Type != CacheData && c.Type != CacheUnified) continue;
            if (c.Level == 1) {
                h.l1d_bytes = c.CacheSize;
                h.cache_line_bytes = c.LineSize;
            }
            if (c.Level == 2 && (!h.l2_bytes || c.CacheSize < h.l2_bytes)) h.l2_bytes = c.CacheSize;
            if (c.Level == 3) h.l3_bytes = std::max<size_t>(h.l3_bytes, c.CacheSize);
        }
    }
    if (logical) {
        h.logical_cores = logical;
        h.physical_cores = physical;
        h.physical_cores_detected = true;
    }
}
#elif defined(__linux__)
constexpr auto platform = "linux";

// Count each sibling set once, including when affinity excludes its first CPU.
int physical_count(cpu_set_t available) {
    int count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &available)) continue;
        char path[128], list[256];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        auto* file = std::fopen(path, "r");
        if (!file) return 0;
        const auto* first = std::fgets(list, sizeof(list), file);
        std::fclose(file);
        if (!first) return 0;
        const auto* end = first + std::strlen(first);
        while (first < end && *first != '\n') {
            int a, b;
            auto part = std::from_chars(first, end, a);
            if (part.ec != std::errc{} || a < 0) return 0;
            b = a;
            if (part.ptr < end && *part.ptr == '-') {
                part = std::from_chars(part.ptr + 1, end, b);
                if (part.ec != std::errc{} || b < a) return 0;
            }
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_CLR(i, &available);
            first = part.ptr;
            if (first < end && *first == ',') ++first;
        }
        ++count;
    }
    return count;
}

// libc cache queries are optional, notably on ARM and musl.
void sysfs_caches(HardwareProfile& h) {
    const int cpu = std::max(0, sched_getcpu());
    for (int i = 0; i < 8; ++i) {
        char value[32];
        auto read = [&](const char* field) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/%s", cpu, i, field);
            auto* f = std::fopen(path, "r");
            if (!f) return false;
            const bool ok = std::fgets(value, sizeof(value), f) != nullptr;
            std::fclose(f);
            return ok;
        };
        if (!read("type")) break;
        if (value[0] == 'I' || !read("level")) continue;
        const char level = value[0];
        auto capacity = [&](const char* field) -> size_t {
            if (!read(field)) return 0;
            size_t n = 0;
            const auto parsed = std::from_chars(value, value + std::strlen(value), n);
            return n * (*parsed.ptr == 'K' ? KiB : *parsed.ptr == 'M' ? KiB * KiB : 1);
        };
        if (level == '1') {
            h.l1d_bytes = capacity("size");
            h.cache_line_bytes = capacity("coherency_line_size");
        } else if (level == '2') h.l2_bytes = capacity("size");
        else if (level == '3') h.l3_bytes = capacity("size");
    }
}

void discover_host(Machine& m, bool full) {
    auto& h = m.hw;
    cpu_set_t available;
    if (!sched_getaffinity(0, sizeof(available), &available)) {
        h.logical_cores = CPU_COUNT(&available);
        if (full) {
            h.physical_cores = physical_count(available);
            h.physical_cores_detected = h.physical_cores > 0;
        }
    }
#ifdef _SC_LEVEL1_DCACHE_SIZE
    h.l1d_bytes = std::max(0L, sysconf(_SC_LEVEL1_DCACHE_SIZE));
    h.l2_bytes = std::max(0L, sysconf(_SC_LEVEL2_CACHE_SIZE));
    h.l3_bytes = std::max(0L, sysconf(_SC_LEVEL3_CACHE_SIZE));
    const auto line = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    if (line > 0) h.cache_line_bytes = static_cast<size_t>(line);
#endif
    if (!full) return;
    if (!h.l1d_bytes || !h.l2_bytes) sysfs_caches(h);
    if (auto* file = std::fopen("/proc/cpuinfo", "r")) {
        char line[1024];
        for (int i = 0; i < 64 && std::fgets(line, sizeof(line), file) && line[0] != '\n'; ++i) {
            const std::string_view field(line);
            if (field.starts_with("vendor_id") || field.starts_with("model") || field.starts_with("cpu family")
                || field.starts_with("stepping") || field.starts_with("flags") || field.starts_with("Features")
                || field.starts_with("CPU ") || field.starts_with("Hardware") || field.starts_with("isa\t")) m.mix(field);
        }
        std::fclose(file);
    }
}
#elif defined(__APPLE__)
constexpr auto platform = "apple";
void discover_host(Machine& m, bool full) {
    auto read = [](const char* name) {
        std::uint64_t value = 0;
        size_t bytes = sizeof(value);
        return sysctlbyname(name, &value, &bytes, nullptr, 0) == 0 ? value : 0;
    };
    auto& h = m.hw;
    const int logical = static_cast<int>(read("hw.logicalcpu"));
    if (logical) h.logical_cores = logical;
    h.physical_cores = static_cast<int>(read("hw.physicalcpu"));
    h.physical_cores_detected = h.physical_cores > 0;
    h.l1d_bytes = read("hw.l1dcachesize");
    h.l2_bytes = read("hw.l2cachesize");
    h.l3_bytes = read("hw.l3cachesize");
    h.cache_line_bytes = read("hw.cachelinesize");
    if (!full) return;
    m.mix(read("hw.cpufamily"));
    char brand[256];
    size_t bytes = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &bytes, nullptr, 0) == 0) m.mix({brand, bytes});
}
#else
constexpr auto platform = "native";
void discover_host(Machine& m, bool) { m.hw.logical_cores = std::thread::hardware_concurrency(); }
#endif

Machine detect(bool full) {
    Machine m;
    auto& h = m.hw;
    h.logical_cores = 0;
    discover_host(m, full);
    if (h.logical_cores < 1) h.logical_cores = std::max(1u, std::thread::hardware_concurrency());
    if (!h.physical_cores_detected) h.physical_cores = (h.logical_cores + 1) / 2;
    h.physical_cores = std::clamp(h.physical_cores, 1, h.logical_cores);
    h.l1d_detected = h.l1d_bytes != 0;
    h.l2_detected = h.l2_bytes != 0;
    if (!h.l1d_bytes) h.l1d_bytes = 32 * KiB;
    if (!h.l2_bytes) h.l2_bytes = 256 * KiB;
    if (!h.cache_line_bytes) h.cache_line_bytes = 64;
#ifdef __wasm_simd128__
    h.simd = "wasm128";
#else
    h.simd = backend::vector_backend();
    if (h.simd == "scalar" && has_avx2()) h.simd = "avx2";
#endif
    h.vector_bytes = h.simd == "avx512" ? 64 : h.simd == "avx2" ? 32 : h.simd == "scalar" ? sizeof(float) : 16;
    return m;
}

// Reading or exporting a tuning file must not change the candidate ordering
// used to train it. Only explicit calibration supersedes this cheap snapshot.
const HardwareProfile& estimate() {
    static const auto profile = detect(false).hw;
    return profile;
}

const Machine& machine() {
    static const auto detected = [] {
        auto m = detect(true);
        const auto& h = m.hw;
        m.mix(platform);
#if defined(__x86_64__) || defined(_M_X64)
        m.mix("x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
        m.mix("aarch64");
#elif defined(__arm__) || defined(_M_ARM)
        m.mix("arm");
#elif defined(__i386__) || defined(_M_IX86)
        m.mix("x86");
#endif
#ifdef _OPENMP
        m.mix(_OPENMP);
#endif
#ifdef _MSC_VER
        m.mix(_MSC_FULL_VER);
#elif defined(__VERSION__)
        m.mix(__VERSION__);
#endif
        m.mix(sizeof(void*));
        m.mix(h.simd);
        m.mix(has_avx2()); // AVX2 image kernels can coexist with a wider pointwise backend.
        m.mix(h.logical_cores);
        m.mix(h.physical_cores);
        m.mix(h.l1d_bytes);
        m.mix(h.l2_bytes);
        m.mix(h.l3_bytes);
        m.mix(h.cache_line_bytes);
        return m;
    }();
    return detected;
}

using ir::Environment;

template<class F> double median_ns(F run) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 3> samples{};
    const auto stop = Clock::now() + std::chrono::milliseconds(1);
    size_t n = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto start = Clock::now();
        run();
        const auto end = Clock::now();
        if (end > start) samples[n++] = std::chrono::duration<double, std::nano>(end - start).count();
        if (end >= stop) break;
    }
    std::sort(samples.begin(), samples.begin() + n);
    return samples[n / 2]; // zero if the timer never advanced
}

HardwareProfile calibrate(HardwareProfile h) {
    Environment env;
    if (!env.held) return h;
    // Pre-touch both buffers, reuse them for compute, then release. Bound the
    // footprint even on machines with very large shared caches. This measures
    // streaming bandwidth at the reported working set, not peak DRAM bandwidth.
    const size_t count = std::clamp(h.l2_bytes, 512 * KiB, 2048 * KiB) / sizeof(float);
    std::unique_ptr<float[]> storage(new (std::nothrow) float[2 * count]);
    if (!storage) return h;
    auto* data = storage.get();
    h.stream_bytes = 2 * count * sizeof(float);
    std::fill_n(data, 2 * count, 0.75f);
    // Indirect calls keep the complete probes observable even under LTO.
    auto* volatile copy = +[](float* p, size_t n) { std::memcpy(p + n, p, n * sizeof(float)); };
    const double transfer = median_ns([&] { copy(data, count); });
    if (transfer > 0) {
        h.bandwidth_gbps = static_cast<double>(h.stream_bytes) / transfer;
        h.bandwidth_measured = true;
    }

    // Exercise the actual packet implementation; AVX2 and portable builds
    // use the existing three-multiply/two-add RGB kernel, not a peak ISA table.
    constexpr size_t pixels = 1024, repeats = 32;
    constexpr Transform ops[] = {{Op::scale, 0.5}, {Op::add, 0.25}, {Op::scale, 0.5}, {Op::add, 0.25}};
    const View input{data, 1, pixels, 1, DType::f32};
    auto* volatile pointwise = &backend::vector_pointwise;
    void (*volatile gray)(const float*, float*, size_t, size_t) = &rgb2gray_into<float>;
    const std::span<const Transform> probe{ops};
    const bool packets = pointwise(input, probe, data);
    const double arithmetic = median_ns([&] {
        for (size_t i = 0; i < repeats; ++i) {
            if (packets) pointwise(input, probe, data);
            else gray(data, data + 3 * pixels, 1, pixels);
        }
    });
    if (arithmetic > 0) {
        h.vector_gops = double(repeats * pixels * (packets ? std::size(ops) : 5)) / arithmetic;
        h.vector_measured = true;
    }
    return h;
}

HardwareProfile calibrate_team(HardwareProfile h) {
    Environment env;
    if (!env.held) return h;
    bool second = false;
    auto dispatch = [&] {
        second = false;
        slimcv::detail::partition(2, 2, [&](size_t, size_t, size_t id) { if (id == 1) second = true; });
    };
    dispatch(); // do not charge creation of the process pool to every fork
    if (!second) return h;
    // Browser clocks may be coarser than a single warm pool dispatch.
#ifdef __EMSCRIPTEN__
    constexpr int repeats = 8;
#else
    constexpr int repeats = 1;
#endif
    const double startup = median_ns([&] {
        for (int i = 0; i < repeats; ++i) dispatch();
    }) / repeats;
    if (second && startup > 0) {
        h.parallel_startup_ns = startup;
        h.parallel_measured = true;
    }
    return h;
}

// Only explicit profile requests run probes. The two function-local statics
// below publish in order, once each, so a later serial caller cannot replace
// team timings. Planners can keep using the prior snapshot during a probe.
std::atomic<const HardwareProfile*> measured{nullptr};
struct Calibration {
    const HardwareProfile profile;

    Calibration(const HardwareProfile& base, HardwareProfile (*probe)(HardwareProfile))
        : profile(probe(base)) {
        measured.store(&profile, std::memory_order_release);
    }
};

size_t cache_target(const HardwareProfile& h) {
    // Leave room for input, halos and other live intermediates. A shared
    // last-level cache may be tighter than the sum of private caches.
    size_t share = h.l2_bytes;
    if (h.l3_bytes) share = std::min(share, h.l3_bytes / h.physical_cores);
    return std::min<size_t>(2048 * KiB, std::max(h.l1d_bytes, share / 2));
}

// Before calibration, try a single span first if splitting it in two
// would leave each worker at most two simple operations and one float
// read/write per site at the SDK's parallel cutoff. This prices the work,
// not the shape, and does not remove the larger teams from tuning.
bool short_stream(const OperatorInfo& info, size_t pixels) {
    return double(pixels) * info.ops_per_pixel <= cost::short_stream_bytes / sizeof(float) &&
           double(pixels) * info.bytes_per_pixel <= cost::short_stream_bytes;
}

// A whole stencil has no alternate tile layout. Before calibration, size
// its first team by SDK grains of float traffic or stencil arithmetic.
// Callers have already bounded the team by runtime and available jobs.
int cold_stencil_workers(const OperatorInfo& info, size_t pixels, int limit) {
    if (short_stream(info, pixels)) return 1;
    if (limit == 2) return limit;
    constexpr double stencil_ops = ir::policy(Family::stencil).ops;
    const double load = std::max(info.bytes_per_pixel / sizeof(float), info.ops_per_pixel / stencil_ops);
    const double grains = double(pixels) * load / slimcv::detail::parallel_min;
    return static_cast<int>(std::min(double(limit), std::max(2.0, grains)));
}

// Dispatch phases and access patterns, not permissions. The IR decides
// legality; reductions retain their original partition and merge order.
struct Policy { int phases; bool indirect, merge; };
Policy policy(Family family) {
    switch (family) {
    case Family::pointwise:
    case Family::stencil:   return {1, false, false};
    case Family::reduction: return {1, false, true};
    case Family::separable: return {2, false, false};
    case Family::geometric: return {1, true, false};
    case Family::sparse:    return {2, true, false};
    case Family::iterative: return {2, false, true};
    case Family::frontier:  return {2, true, true};
    case Family::spectral:  return {2, false, true};
    case Family::opaque:    break;
    }
    return {0, false, false};
}
} // namespace

const HardwareProfile& cost::planning_profile() {
    if (const auto* profile = measured.load(std::memory_order_acquire)) return *profile;
    return estimate();
}

int cost::team_limit(int limit) {
    if (limit <= 1) return 1;
#if defined(__EMSCRIPTEN__) && defined(_OPENMP)
    return std::min(limit, omp_get_max_threads());
#elif defined(_OPENMP)
    // An explicit num_threads clause overrides OMP_NUM_THREADS, not the
    // runtime's thread limit. Do not start nested teams inside another job.
    if (omp_in_parallel()) return 1;
#if _OPENMP >= 200805
    limit = std::min(limit, omp_get_thread_limit());
#endif
    return limit > 1 ? std::min(limit, omp_get_num_procs()) : 1;
#else
    return 1;
#endif
}

const HardwareProfile& hardware_profile() {
    static const Calibration single(machine().hw, calibrate);
    if (single.profile.logical_cores < 2 || cost::team_limit(slimcv::detail::worker_limit()) < 2) return single.profile;
#if defined(__EMSCRIPTEN__)
    // Pool workers must not wait for a caller holding the dispatch mutex.
    if (!emscripten_is_main_runtime_thread()) return single.profile;
#endif
    static const Calibration team(single.profile, calibrate_team);
    return team.profile;
}

std::string hardware_key() {
    auto bits = machine().fingerprint;
    std::string key(16, '0');
    for (size_t i = key.size(); i != 0; bits >>= 4) key[--i] = "0123456789abcdef"[bits & 15];
    return key;
}

size_t cache_target_bytes() {
    return cache_target(cost::planning_profile());
}

int cost::sdk_stencil_workers(OperatorInfo info, size_t pixels, int limit, size_t alignment) {
    if (limit < 2) return 1;
    if (measured.load(std::memory_order_acquire)) return preferred_workers(info, pixels, limit, alignment);
    Environment env;
    return env.held ? cold_stencil_workers(info, pixels, limit) : 1;
}

int preferred_workers(OperatorInfo info, size_t pixels, int limit, size_t alignment) {
    return cost::initial_workers(info, pixels, limit, alignment, {});
}

int cost::initial_workers(OperatorInfo info, size_t pixels, int limit, size_t alignment, Stream stream) {
    const size_t grains = pixels / 8192;
    if (limit < 2 || grains < 2 || !info.adaptive()) return 1;
    limit = team_limit(std::min(limit, slimcv::detail::worker_limit()));
    const auto family = policy(info.family);
    if (limit < 2 || !family.phases) return 1;
    Environment env;
    if (!env.held) return 1;
    const auto* profile = measured.load(std::memory_order_acquire);
    // Fixed row rings and guarded SDK passes (including volume filters)
    // don't need a cache/topology query to pick a cold team either.
    if (!profile && !info.tileable && pixels >= slimcv::detail::parallel_min &&
        (info.family == Family::separable || info.family == Family::stencil))
        return cold_stencil_workers(info, pixels, static_cast<int>(std::min(size_t(limit), grains)));
    if (!profile && (info.family == Family::reduction || stream.lane_bytes) && short_stream(info, pixels)) return 1;
    const auto& h = profile ? *profile : estimate();
    limit = std::min(limit, h.logical_cores);
    if (limit < 2) return 1;
    limit = static_cast<int>(std::min(size_t(limit), grains));
    // A roofline in ns. For misaligned streams, estimate the fraction of
    // packets crossing a cache line; gathers also lose contiguous lane reuse.
    const auto last_cache = std::max(h.l2_bytes, h.l3_bytes);
    double bytes = double(pixels) * info.bytes_per_pixel;
    double first_write = 0;
    if (stream.lane_bytes && bytes > short_stream_bytes && info.ops_per_pixel <= info.bytes_per_pixel) {
        // A disjoint temporal store can fetch a line before writing it
        // back. Once traffic spills, price both transfers and account for
        // the number of lanes per packet relative to the FP32 probe.
        const double traffic = bytes + double(pixels) * stream.write_allocate;
        if (traffic > last_cache) {
            // With no topology probe, half the visible CPUs are assumed
            // to be SMT siblings. Do not cap independent first-touch work
            // at that guess: workers can fault in disjoint output pages.
            if (!h.physical_cores_detected && !h.bandwidth_measured)
                first_write = (traffic - bytes) / h.bandwidth_gbps;
            else
                bytes = traffic;
            if (h.vector_bytes > sizeof(float))
                info.ops_per_pixel *= double(stream.lane_bytes) / sizeof(float);
        }
    }
    const auto guaranteed = std::gcd(std::max<size_t>(1, alignment), h.vector_bytes);
    const double split = double(h.vector_bytes - guaranteed) / double(h.cache_line_bytes);
    // Credit only the resident fraction, avoiding a cost jump when one
    // additional row spills beyond L1 or L2.
    const double resident = std::min<double>(bytes, h.l1d_bytes) + std::min<double>(bytes, h.l2_bytes);
    double memory = (bytes - 0.25 * resident) * (1 + split) / h.bandwidth_gbps;
    double compute = double(pixels) * info.ops_per_pixel / h.vector_gops;
    if (family.indirect) {
        memory *= 1 + double(h.cache_line_bytes) / (h.cache_line_bytes + info.bytes_per_pixel);
        compute *= std::sqrt(double(h.vector_bytes) / sizeof(float));
    }
    if (info.tileable && info.halo && info.bytes_per_pixel > 0) {
        const double side = std::sqrt(double(cache_target(h)) / info.bytes_per_pixel);
        memory *= 1 + std::min(1.0, 2.0 * double(info.halo) / side);
    }
    // Beyond the shared cache, bandwidth scales sublinearly. SMT can hide
    // latency but cannot supply a second vector unit or memory controller.
    const double bandwidth_cap = bytes <= last_cache
        ? h.physical_cores : std::min<double>(h.physical_cores, 1 + std::sqrt(h.physical_cores));
    double best = std::max(compute, memory) + first_write;
    int workers = 1;
    for (int n = 2; n <= limit; ++n) {
        const double cores = std::min(n, h.physical_cores) + 0.25 * std::max(0, n - h.physical_cores);
        const double work = std::max(compute / cores, memory / std::min<double>(n, bandwidth_cap)) + first_write / n;
        const double overhead = h.parallel_startup_ns * (family.phases * (1 + 0.25 * (n - 2))
            + (family.merge ? 0.5 * (n - 1) : 0.0));
        if (work + overhead < best) {
            best = work + overhead;
            workers = n;
        }
    }
    return workers;
}

bool cost::DeviceTraffic::add(DType output, size_t bytes, size_t transferred) {
    const size_t logical = output == DType::boolean ? bytes/8 + (bytes%8 != 0) : bytes;
    const size_t limit = std::numeric_limits<size_t>::max() - upload;
    if (!slimcv::detail::try_add(payload, logical, limit, payload) ||
        !slimcv::detail::try_add(download, transferred, limit, download) ||
        !slimcv::detail::try_add(result, bytes, limit, result)) return false;
    if (widest == DType::boolean || (output != DType::boolean && output > widest)) widest = output;
    ++outputs;
    return true;
}

cost::DeviceCost cost::device_cost(DType input, const DeviceTraffic& traffic, double operations, size_t launches) {
    Environment env;
    if (!env.held || !traffic.outputs) return {};
    const auto* host = measured.load(std::memory_order_acquire);
    const double copy_gbps = host && host->bandwidth_measured ? host->bandwidth_gbps : 20;
    // Cold priors, not measurements: one synchronization, actual launches,
    // pageable DMA and publication of every result. Do not train a single
    // output's crossover with a fan-out's different transfer/compute ratio.
    const size_t wire = traffic.upload + traffic.download;
    const double transfer = double(wire)/16000 + (double(traffic.payload)+traffic.result)/(1000*copy_gbps);
    const double kernel = operations / (input == DType::f64 || traffic.widest == DType::f64 ? 500000 : 1000000);
    const size_t bucket = 4*(4*size_t(input)+size_t(traffic.widest)) + 2*(traffic.outputs > 1) + (kernel > transfer);
    return {traffic.upload+traffic.payload, wire, bucket, 24 + 6*double(launches) + transfer + kernel};
}

double cost::DeviceHistory::estimate(const DeviceCost& work) const {
    const auto factor = factors_[work.bucket].load(std::memory_order_relaxed);
    return work.prior_us * (factor ? factor : 1);
}

bool cost::DeviceHistory::probe(const DeviceCost& work, double cpu_us, size_t samples) const {
    // Never start CUDA for a one-off call. A frequently reused CPU plan
    // near the estimated crossover merits an actual device comparison.
    if (!work || samples < 4) return false;
    return cpu_us > estimate(work) * (samples >= 16 ? 0.75 : 1.0);
}

void cost::DeviceHistory::observe(const DeviceCost& work, double warm_us) {
    if (warm_us <= 0 || !work) return;
    // Learn the end-to-end correction, not a fictitious PCIe rate inferred
    // from kernel time. Bound the impact of contention on unrelated plans.
    const float ratio = static_cast<float>(std::clamp(warm_us / work.prior_us, 0.25, 4.0));
    auto& slot = factors_[work.bucket];
    auto previous = slot.load(std::memory_order_relaxed);
    while (!slot.compare_exchange_weak(previous, previous ? 0.75f*previous + 0.25f*ratio : ratio,
                                       std::memory_order_relaxed)) {}
}

std::string hardware_report() {
    const auto& h = hardware_profile();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << "{\"key\":\"" << hardware_key() << "\",\"platform\":\"" << platform
        << "\",\"simd\":\"" << h.simd << "\",\"logical_cores\":" << h.logical_cores
        << ",\"physical_cores\":" << h.physical_cores << ",\"physical_cores_detected\":" << h.physical_cores_detected
        << ",\"l1d_bytes\":" << h.l1d_bytes << ",\"l2_bytes\":" << h.l2_bytes << ",\"l3_bytes\":" << h.l3_bytes
        << ",\"l1d_detected\":" << h.l1d_detected << ",\"l2_detected\":" << h.l2_detected
        << ",\"cache_line_bytes\":" << h.cache_line_bytes << ",\"cache_target_bytes\":" << cache_target_bytes()
        << ",\"vector_bytes\":" << h.vector_bytes << ",\"stream_bytes\":" << h.stream_bytes
        << ",\"bandwidth_gbps\":" << h.bandwidth_gbps << ",\"bandwidth_measured\":" << h.bandwidth_measured
        << ",\"vector_gops\":" << h.vector_gops << ",\"vector_measured\":" << h.vector_measured
        << ",\"parallel_startup_ns\":" << h.parallel_startup_ns << ",\"parallel_measured\":" << h.parallel_measured << '}';
    return out.str();
}
} // namespace slimcv::pipeline
